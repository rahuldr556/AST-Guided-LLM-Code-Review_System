# -*- coding: utf-8 -*-
"""Test suite for AST-Guided LLM Code Review v2."""

import sys, os, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.analysis.parser import parse_source
from src.analysis.detectors import run_all_detectors
from src.slicing import compute_slice
from src.agents import get_agent_for_category
from src.tools import ReviewTools
from src.aggregation import aggregate_verdicts
from src.rag import KnowledgeBase
from src.models import BugCategory, Verdict, Severity, AgentVerdict, Suspicion, Location
from src.pipeline import review_source


class TestParser(unittest.TestCase):
    def test_basic_parse(self):
        ctx = parse_source("x = 1\ny = x + 2", "test.py")
        self.assertEqual(ctx.line_count, 2)
        self.assertIn("x", ctx.symbols)

    def test_none_tracking(self):
        ctx = parse_source('val = d.get("key")\nresult = val.strip()', "test.py")
        self.assertTrue(ctx.symbols["val"][0].could_be_none)

    def test_none_with_default_safe(self):
        ctx = parse_source('val = d.get("key", "default")\nresult = val.strip()', "test.py")
        self.assertFalse(ctx.symbols["val"][0].could_be_none)

    def test_ml_import(self):
        ctx = parse_source("from sklearn.preprocessing import StandardScaler", "t.py")
        self.assertTrue(ctx.has_ml_imports)

    def test_dl_import(self):
        ctx = parse_source("import torch", "t.py")
        self.assertTrue(ctx.has_dl_imports)

    def test_os_getenv_none(self):
        ctx = parse_source('import os\nval = os.getenv("HOME")', "t.py")
        self.assertTrue(ctx.symbols["val"][0].could_be_none)

    def test_boolop_none(self):
        ctx = parse_source('val = x or os.environ.get("KEY")', "t.py")
        self.assertTrue(ctx.symbols["val"][0].could_be_none)

    def test_self_attr(self):
        ctx = parse_source('self.url = os.environ.get("URL")', "t.py")
        self.assertIn("self.url", ctx.symbols)
        self.assertTrue(ctx.symbols["self.url"][0].could_be_none)


class TestNoneDeref(unittest.TestCase):
    def _detect(self, code):
        ctx = parse_source(code, "t.py")
        return [s for s in run_all_detectors(ctx) if s.category == BugCategory.NONE_DEREF]

    def test_basic(self):
        self.assertTrue(len(self._detect('val = d.get("key")\nval.strip()')) >= 1)

    def test_guarded(self):
        self.assertEqual(len(self._detect('val = d.get("key")\nif val is not None:\n    val.strip()')), 0)

    def test_binop(self):
        self.assertTrue(len(self._detect('import os\nhome = os.getenv("HOME")\npath = home + "/.config"')) >= 1)

    def test_func_arg(self):
        self.assertTrue(len(self._detect('import os\nval = os.environ.get("X")\nresult = int(val)')) >= 1)

    def test_safe_default(self):
        self.assertEqual(len(self._detect('val = config.get("host", "localhost")\nprint(val.upper())')), 0)


class TestDivByZero(unittest.TestCase):
    def _detect(self, code):
        ctx = parse_source(code, "t.py")
        return [s for s in run_all_detectors(ctx) if s.category == BugCategory.DIV_BY_ZERO]

    def test_basic(self):
        self.assertTrue(len(self._detect("items = []\navg = sum(items) / len(items)")) >= 1)

    def test_max_guard(self):
        self.assertEqual(len(self._detect("avg = sum(items) / max(len(items), 1)")), 0)

    def test_if_guard(self):
        self.assertEqual(len(self._detect("if items:\n    avg = sum(items) / len(items)")), 0)


class TestIndexOOB(unittest.TestCase):
    def _detect(self, code):
        ctx = parse_source(code, "t.py")
        return [s for s in run_all_detectors(ctx) if s.category == BugCategory.INDEX_OOB]

    def test_split_unpack(self):
        self.assertTrue(len(self._detect('host, port = url.split(":")')) >= 1)

    def test_hardcoded(self):
        self.assertTrue(len(self._detect('parts = line.split(",")\nfourth = parts[3]')) >= 1)

    def test_negative(self):
        self.assertTrue(len(self._detect("results = search(query)\nlast = results[-1]")) >= 1)


class TestDataLeakage(unittest.TestCase):
    def _detect(self, code):
        ctx = parse_source(code, "t.py")
        return [s for s in run_all_detectors(ctx) if s.category == BugCategory.DATA_LEAKAGE]

    def test_fit_before_split(self):
        code = ("from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.model_selection import train_test_split\n"
                "scaler = StandardScaler()\nX_scaled = scaler.fit_transform(X)\n"
                "X_train, X_test = train_test_split(X_scaled)\n")
        self.assertTrue(len(self._detect(code)) >= 1)

    def test_safe_pipeline(self):
        code = ("from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.model_selection import train_test_split\n"
                "X_train, X_test = train_test_split(X)\n"
                "scaler = StandardScaler()\nX_train = scaler.fit_transform(X_train)\n")
        self.assertEqual(len(self._detect(code)), 0)

    def test_target_leakage(self):
        code = ("import pandas as pd\nfrom sklearn.model_selection import train_test_split\n"
                'df["target_mean"] = df.groupby("city")["target"].transform("mean")\n'
                "X_train, X_test = train_test_split(df)\n")
        sus = self._detect(code)
        self.assertTrue(len(sus) >= 1)
        self.assertTrue(any(s.pattern == "target_leakage" for s in sus))


class TestResourceLeak(unittest.TestCase):
    def _detect(self, code):
        ctx = parse_source(code, "t.py")
        return [s for s in run_all_detectors(ctx) if s.category == BugCategory.RESOURCE_LEAK]

    def test_basic(self):
        self.assertTrue(len(self._detect('f = open("file.txt")\ndata = f.read()')) >= 1)

    def test_with_safe(self):
        self.assertEqual(len(self._detect('with open("file.txt") as f:\n    data = f.read()')), 0)

    def test_anonymous(self):
        self.assertTrue(len(self._detect('import csv\nreader = csv.DictReader(open("data.csv"))')) >= 1)


class TestSlicer(unittest.TestCase):
    def test_basic(self):
        ctx = parse_source("x = get_val()\ny = x + 1\nz = y * 2", "t.py")
        sus = run_all_detectors(ctx)
        if sus:
            sl = compute_slice(ctx, sus[0], depth=1)
            self.assertIn(sus[0].location.line, sl.lines)

    def test_depth(self):
        ctx = parse_source("a = 1\nb = a + 1\nc = b / 0", "t.py")
        sus = run_all_detectors(ctx)
        if sus:
            sl1 = compute_slice(ctx, sus[0], depth=1)
            sl3 = compute_slice(ctx, sus[0], depth=3)
            self.assertGreaterEqual(len(sl3.lines), len(sl1.lines))


class TestAgents(unittest.TestCase):
    def test_routing(self):
        for cat in BugCategory:
            self.assertIsNotNone(get_agent_for_category(cat))

    def test_simulation(self):
        ctx = parse_source('val = d.get("key")\nval.strip()', "t.py")
        sus = run_all_detectors(ctx)
        self.assertTrue(len(sus) >= 1)
        s = sus[0]
        sl = compute_slice(ctx, s)
        tools = ReviewTools(ctx)
        agent = get_agent_for_category(s.category)
        v = agent.review(s, sl, tools)
        self.assertIn(v.verdict, [Verdict.LIKELY_BUG, Verdict.UNCERTAIN, Verdict.FALSE_POSITIVE])


class TestAggregation(unittest.TestCase):
    def test_filters_fp(self):
        verdicts = [AgentVerdict(suspicion_id="1", agent_name="t", category=BugCategory.NONE_DEREF,
                                  verdict=Verdict.FALSE_POSITIVE, raw_confidence=0.2)]
        self.assertEqual(len(aggregate_verdicts(verdicts)), 0)

    def test_keeps_bugs(self):
        verdicts = [AgentVerdict(suspicion_id="1", agent_name="t", category=BugCategory.NONE_DEREF,
                                  verdict=Verdict.LIKELY_BUG, raw_confidence=0.8)]
        sus_map = {"1": Suspicion(id="1", category=BugCategory.NONE_DEREF, location=Location("t.py", 5))}
        self.assertTrue(len(aggregate_verdicts(verdicts, sus_map)) >= 1)


class TestPipeline(unittest.TestCase):
    def test_none_deref(self):
        r = review_source('val = d.get("key")\nresult = val.strip()', "t.py")
        self.assertTrue(len(r.findings) >= 1)
        self.assertEqual(r.findings[0].category, BugCategory.NONE_DEREF)

    def test_clean(self):
        r = review_source('val = d.get("key", "")\nresult = val.strip()', "t.py")
        none_f = [f for f in r.findings if f.category == BugCategory.NONE_DEREF]
        self.assertEqual(len(none_f), 0)

    def test_data_leakage(self):
        code = ("from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.model_selection import train_test_split\n"
                "scaler = StandardScaler()\nX_scaled = scaler.fit_transform(X)\n"
                "X_train, X_test = train_test_split(X_scaled)\n")
        r = review_source(code, "t.py")
        self.assertTrue(any(f.category == BugCategory.DATA_LEAKAGE for f in r.findings))

    def test_resource_leak(self):
        r = review_source('f = open("data.txt")\ndata = f.read()', "t.py")
        self.assertTrue(any(f.category == BugCategory.RESOURCE_LEAK for f in r.findings))

    def test_division(self):
        r = review_source("items = get_items()\navg = sum(items) / len(items)", "t.py")
        self.assertTrue(any(f.category == BugCategory.DIV_BY_ZERO for f in r.findings))

    def test_index(self):
        r = review_source('parts = line.split(",")\nval = parts[3]', "t.py")
        self.assertTrue(any(f.category == BugCategory.INDEX_OOB for f in r.findings))


class TestRAG(unittest.TestCase):
    def test_builtin(self):
        kb = KnowledgeBase("nonexistent.json")
        self.assertTrue(len(kb.entries) > 0)

    def test_query(self):
        kb = KnowledgeBase("nonexistent.json")
        self.assertTrue(len(kb.query("none_dereference")) >= 1)


if __name__ == "__main__":
    results = unittest.main(exit=False, verbosity=0)
    total = results.result.testsRun
    failures = len(results.result.failures) + len(results.result.errors)
    passed = total - failures
    print(f"\n  Results: {passed} passed, {failures} failed, {total} total")
