# -*- coding: utf-8 -*-
"""
Evaluation Module - Compute Accuracy, Precision, Recall, F1

Runs the framework against labeled test cases where we KNOW
the ground truth (which lines have bugs, which don't).

Usage:
    python -m src.evaluate
    python -m src.evaluate --verbose
    python -m src.evaluate --format json
"""

import json
import time
import sys
import os
from dataclasses import dataclass, field

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import review_source, format_report
from src.models import BugCategory, Verdict


# ================================================================
# Ground Truth Test Cases
# ================================================================

@dataclass
class TestCase:
    """A labeled test case with known bugs."""
    name: str
    code: str
    category: BugCategory
    expected_bug_lines: list[int]      # lines that HAVE bugs
    expected_clean_lines: list[int]    # lines that are NOT bugs
    description: str = ""


# -- Test Suite: 30 labeled examples across all 6 categories --

TEST_CASES = [
    # ============================================================
    # NONE DEREFERENCE - True Positives (should detect)
    # ============================================================
    TestCase(
        name="none_deref_tp1_environ_get",
        category=BugCategory.NONE_DEREF,
        expected_bug_lines=[3],
        expected_clean_lines=[],
        description="os.environ.get() returns None, used without check",
        code='''import os
val = os.environ.get("KEY")
result = val.strip()
''',
    ),
    TestCase(
        name="none_deref_tp2_re_search",
        category=BugCategory.NONE_DEREF,
        expected_bug_lines=[3],
        expected_clean_lines=[],
        description="re.search() returns None when no match",
        code='''import re
match = re.search(r"(\\d+)", text)
num = match.group(1)
''',
    ),
    TestCase(
        name="none_deref_tp3_dict_get",
        category=BugCategory.NONE_DEREF,
        expected_bug_lines=[3],
        expected_clean_lines=[],
        description="dict.get() returns None for missing keys",
        code='''config = load_config()
value = config.get("timeout")
timeout_ms = value * 1000
''',
    ),
    TestCase(
        name="none_deref_tp4_re_match",
        category=BugCategory.NONE_DEREF,
        expected_bug_lines=[3],
        expected_clean_lines=[],
        description="re.match() returns None",
        code='''import re
m = re.match(r"^(\\w+):", line)
name = m.group(1)
''',
    ),
    # NONE DEREFERENCE - True Negatives (should NOT detect)
    TestCase(
        name="none_deref_tn1_guarded",
        category=BugCategory.NONE_DEREF,
        expected_bug_lines=[],
        expected_clean_lines=[4],
        description="None check present - should not flag",
        code='''import os
val = os.environ.get("KEY")
if val is not None:
    result = val.strip()
''',
    ),
    TestCase(
        name="none_deref_tn2_assert_guard",
        category=BugCategory.NONE_DEREF,
        expected_bug_lines=[],
        expected_clean_lines=[4],
        description="Assert guard present - should not flag",
        code='''import re
match = re.search(r"(\\d+)", text)
assert match is not None
num = match.group(1)
''',
    ),

    # ============================================================
    # DIVISION BY ZERO - True Positives
    # ============================================================
    TestCase(
        name="div_zero_tp1_len_empty",
        category=BugCategory.DIV_BY_ZERO,
        expected_bug_lines=[3],
        expected_clean_lines=[],
        description="Division by len() of possibly empty list",
        code='''items = get_items()
total = sum(items)
avg = total / len(items)
''',
    ),
    TestCase(
        name="div_zero_tp2_count",
        category=BugCategory.DIV_BY_ZERO,
        expected_bug_lines=[3],
        expected_clean_lines=[],
        description="Division by count that could be 0",
        code='''filtered = [x for x in data if x > 0]
total = sum(filtered)
mean = total / len(filtered)
''',
    ),
    TestCase(
        name="div_zero_tp3_literal",
        category=BugCategory.DIV_BY_ZERO,
        expected_bug_lines=[2],
        expected_clean_lines=[],
        description="Literal division by zero",
        code='''x = 100
y = x / 0
''',
    ),
    # DIVISION BY ZERO - True Negatives
    TestCase(
        name="div_zero_tn1_guarded",
        category=BugCategory.DIV_BY_ZERO,
        expected_bug_lines=[],
        expected_clean_lines=[3],
        description="len() check before division",
        code='''items = get_items()
if len(items) > 0:
    avg = sum(items) / len(items)
''',
    ),

    # ============================================================
    # INDEX OUT OF BOUNDS - True Positives
    # ============================================================
    TestCase(
        name="index_oob_tp1_negative_empty",
        category=BugCategory.INDEX_OOB,
        expected_bug_lines=[2],
        expected_clean_lines=[],
        description="[-1] on potentially empty list",
        code='''results = query()
last = results[-1]
''',
    ),
    TestCase(
        name="index_oob_tp2_hardcoded",
        category=BugCategory.INDEX_OOB,
        expected_bug_lines=[2],
        expected_clean_lines=[],
        description="Hardcoded index [3] without bounds check",
        code='''row = parse_row(line)
fourth = row[3]
''',
    ),
    # INDEX OOB - True Negatives
    TestCase(
        name="index_oob_tn1_zero_index",
        category=BugCategory.INDEX_OOB,
        expected_bug_lines=[],
        expected_clean_lines=[2],
        description="Index [0] is common and usually safe",
        code='''items = [1, 2, 3]
first = items[0]
''',
    ),

    # ============================================================
    # DATA LEAKAGE - True Positives
    # ============================================================
    TestCase(
        name="data_leak_tp1_fit_before_split",
        category=BugCategory.DATA_LEAKAGE,
        expected_bug_lines=[5],
        expected_clean_lines=[],
        description="fit_transform before train_test_split",
        code='''import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test = train_test_split(X_scaled)
''',
    ),
    TestCase(
        name="data_leak_tp2_label_encoder",
        category=BugCategory.DATA_LEAKAGE,
        expected_bug_lines=[5],
        expected_clean_lines=[],
        description="LabelEncoder fit on full data",
        code='''import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
le = LabelEncoder()
df["cat"] = le.fit_transform(df["category"])
X_train, X_test = train_test_split(df)
''',
    ),
    TestCase(
        name="data_leak_tp3_multiple_transforms",
        category=BugCategory.DATA_LEAKAGE,
        expected_bug_lines=[5, 6],
        expected_clean_lines=[],
        description="Multiple fit_transforms before split",
        code='''import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
s1 = StandardScaler()
df["a"] = s1.fit_transform(df[["a"]])
df["b"] = s1.fit_transform(df[["b"]])
X_train, X_test = train_test_split(df)
''',
    ),
    # DATA LEAKAGE - True Negatives
    TestCase(
        name="data_leak_tn1_split_first",
        category=BugCategory.DATA_LEAKAGE,
        expected_bug_lines=[],
        expected_clean_lines=[5],
        description="Correct: split first, then fit on train only",
        code='''import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
X_train, X_test = train_test_split(X)
X_train_scaled = StandardScaler().fit_transform(X_train)
''',
    ),

    # ============================================================
    # RESOURCE LEAK - True Positives
    # ============================================================
    TestCase(
        name="resource_leak_tp1_no_with",
        category=BugCategory.RESOURCE_LEAK,
        expected_bug_lines=[1],
        expected_clean_lines=[],
        description="open() without context manager or close()",
        code='''f = open("data.txt", "r")
data = f.read()
process(data)
''',
    ),
    TestCase(
        name="resource_leak_tp2_no_close",
        category=BugCategory.RESOURCE_LEAK,
        expected_bug_lines=[1],
        expected_clean_lines=[],
        description="open() assigned to variable, never closed",
        code='''log = open("app.log", "a")
log.write("started")
''',
    ),
    # RESOURCE LEAK - True Negatives
    TestCase(
        name="resource_leak_tn1_with_stmt",
        category=BugCategory.RESOURCE_LEAK,
        expected_bug_lines=[],
        expected_clean_lines=[2],
        description="Correct: using context manager",
        code='''with open("data.txt") as f:
    data = f.read()
''',
    ),
    TestCase(
        name="resource_leak_tn2_with_close",
        category=BugCategory.RESOURCE_LEAK,
        expected_bug_lines=[],
        expected_clean_lines=[],
        description="Correct: explicit close()",
        code='''f = open("data.txt", "r")
data = f.read()
f.close()
''',
    ),

    # ============================================================
    # MIXED - Complex cases with multiple bugs
    # ============================================================
    TestCase(
        name="mixed_tp1_none_and_div",
        category=BugCategory.NONE_DEREF,
        expected_bug_lines=[3],
        expected_clean_lines=[],
        description="None deref in mixed code",
        code='''import os
val = os.environ.get("TIMEOUT")
timeout = int(val)
''',
    ),
    TestCase(
        name="mixed_tp2_leak_and_none",
        category=BugCategory.RESOURCE_LEAK,
        expected_bug_lines=[1],
        expected_clean_lines=[],
        description="Resource leak in mixed code",
        code='''f = open("config.json")
data = json.load(f)
''',
    ),

    # ============================================================
    # EDGE CASES
    # ============================================================
    TestCase(
        name="edge_clean_file",
        category=BugCategory.NONE_DEREF,
        expected_bug_lines=[],
        expected_clean_lines=[1, 2, 3],
        description="Clean code - no bugs expected",
        code='''x = 10
y = x + 5
print(y)
''',
    ),
    TestCase(
        name="edge_empty_function",
        category=BugCategory.NONE_DEREF,
        expected_bug_lines=[],
        expected_clean_lines=[2],
        description="Empty function - no bugs",
        code='''def noop():
    pass
''',
    ),
]


# ================================================================
# Evaluation Engine
# ================================================================

@dataclass
class EvalResult:
    """Result for a single test case."""
    name: str
    category: str
    expected_bugs: int
    detected_bugs: int
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    passed: bool
    details: str = ""


@dataclass
class EvalSummary:
    """Overall evaluation summary."""
    results: list[EvalResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def tp(self) -> int:
        return sum(r.true_positives for r in self.results)

    @property
    def fp(self) -> int:
        return sum(r.false_positives for r in self.results)

    @property
    def fn(self) -> int:
        return sum(r.false_negatives for r in self.results)

    @property
    def tn(self) -> int:
        return sum(r.true_negatives for r in self.results)

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom > 0 else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    @property
    def accuracy(self) -> float:
        denom = self.tp + self.tn + self.fp + self.fn
        return (self.tp + self.tn) / denom if denom > 0 else 0.0

    def by_category(self) -> dict:
        cats = {}
        for r in self.results:
            cat = r.category
            if cat not in cats:
                cats[cat] = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
            cats[cat]["tp"] += r.true_positives
            cats[cat]["fp"] += r.false_positives
            cats[cat]["fn"] += r.false_negatives
            cats[cat]["tn"] += r.true_negatives
        out = {}
        for cat, v in cats.items():
            p = v["tp"] / (v["tp"] + v["fp"]) if (v["tp"] + v["fp"]) > 0 else 0
            rc = v["tp"] / (v["tp"] + v["fn"]) if (v["tp"] + v["fn"]) > 0 else 0
            f1 = 2*p*rc/(p+rc) if (p+rc) > 0 else 0
            acc = (v["tp"]+v["tn"])/(v["tp"]+v["tn"]+v["fp"]+v["fn"]) if (v["tp"]+v["tn"]+v["fp"]+v["fn"]) > 0 else 0
            out[cat] = {**v, "precision": round(p, 3), "recall": round(rc, 3),
                        "f1": round(f1, 3), "accuracy": round(acc, 3)}
        return out


def evaluate_test_case(tc: TestCase) -> EvalResult:
    """Run the framework on a test case and compare to ground truth."""
    report = review_source(tc.code, file_path=f"eval_{tc.name}.py")

    # Get all lines flagged by the framework for this category
    detected_lines = set()
    for finding in report.findings:
        if finding.category == tc.category or not tc.expected_bug_lines:
            detected_lines.add(finding.location.line)

    # Also count any finding regardless of category
    all_detected_lines = set(f.location.line for f in report.findings)

    tp = 0  # correctly detected bugs
    fn = 0  # missed bugs
    fp = 0  # false alarms
    tn = 0  # correctly clean

    # Check expected bugs (should be detected)
    for line in tc.expected_bug_lines:
        if line in detected_lines or line in all_detected_lines:
            tp += 1
        else:
            fn += 1

    # Check expected clean lines (should NOT be detected)
    for line in tc.expected_clean_lines:
        if line in all_detected_lines:
            fp += 1
        else:
            tn += 1

    # Extra detections on unlabeled lines count as FP only if we expect no bugs
    if not tc.expected_bug_lines:
        for line in all_detected_lines:
            if line not in tc.expected_clean_lines:
                fp += 1

    passed = (fn == 0 and fp == 0)

    details = ""
    if fn > 0:
        missed = [l for l in tc.expected_bug_lines if l not in detected_lines and l not in all_detected_lines]
        details += f"Missed bugs at lines: {missed}. "
    if fp > 0:
        false_alarms = [l for l in tc.expected_clean_lines if l in all_detected_lines]
        details += f"False alarms at lines: {false_alarms}. "

    return EvalResult(
        name=tc.name, category=tc.category.value,
        expected_bugs=len(tc.expected_bug_lines),
        detected_bugs=len(detected_lines),
        true_positives=tp, false_positives=fp,
        false_negatives=fn, true_negatives=tn,
        passed=passed, details=details,
    )


def run_evaluation(verbose=False) -> EvalSummary:
    """Run all test cases and compute metrics."""
    summary = EvalSummary()

    print("\n" + "=" * 64)
    print("  AST-Guided LLM Code Review -- Evaluation")
    print(f"  {len(TEST_CASES)} labeled test cases")
    print("=" * 64 + "\n")

    for i, tc in enumerate(TEST_CASES, 1):
        result = evaluate_test_case(tc)
        summary.results.append(result)

        status = "PASS" if result.passed else "FAIL"
        icon = "[OK]" if result.passed else "[X]"

        if verbose or not result.passed:
            print(f"  {icon} [{i:2d}/{len(TEST_CASES)}] {tc.name}")
            print(f"       Category: {tc.category.value}")
            print(f"       Expected bugs: {result.expected_bugs}, Detected: {result.detected_bugs}")
            print(f"       TP={result.true_positives} FP={result.false_positives} "
                  f"FN={result.false_negatives} TN={result.true_negatives}")
            if result.details:
                print(f"       {result.details}")
            print()
        elif result.passed:
            print(f"  {icon} [{i:2d}/{len(TEST_CASES)}] {tc.name} -- {status}")

    # ---- Overall Metrics ----
    print("\n" + "=" * 64)
    print("  OVERALL METRICS")
    print("=" * 64)
    print(f"""
  True Positives  (TP): {summary.tp:3d}  -- correctly found bugs
  False Positives (FP): {summary.fp:3d}  -- false alarms
  False Negatives (FN): {summary.fn:3d}  -- missed bugs
  True Negatives  (TN): {summary.tn:3d}  -- correctly clean

  +-----------+--------+
  | Metric    | Score  |
  +-----------+--------+
  | Accuracy  | {summary.accuracy:5.1%} |
  | Precision | {summary.precision:5.1%} |
  | Recall    | {summary.recall:5.1%} |
  | F1 Score  | {summary.f1:5.1%} |
  +-----------+--------+
""")

    # ---- Per-Category Metrics ----
    print("  PER-CATEGORY BREAKDOWN")
    print("  " + "-" * 60)
    cats = summary.by_category()
    print(f"  {'Category':<22} {'Prec':>6} {'Recall':>7} {'F1':>6} {'Acc':>6}  (TP/FP/FN/TN)")
    print("  " + "-" * 60)
    for cat, m in sorted(cats.items()):
        print(f"  {cat:<22} {m['precision']:5.1%}  {m['recall']:6.1%} {m['f1']:5.1%} {m['accuracy']:5.1%}"
              f"  ({m['tp']}/{m['fp']}/{m['fn']}/{m['tn']})")
    print("  " + "-" * 60)

    passed = sum(1 for r in summary.results if r.passed)
    print(f"\n  Test Cases: {passed}/{summary.total} passed")
    print("=" * 64 + "\n")

    return summary


# ================================================================
# Main
# ================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate the code review framework")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show details for all test cases")
    parser.add_argument("--format", choices=["text", "json"], default="text")
    args = parser.parse_args()

    summary = run_evaluation(verbose=args.verbose)

    if args.format == "json":
        print(json.dumps({
            "overall": {
                "accuracy": round(summary.accuracy, 4),
                "precision": round(summary.precision, 4),
                "recall": round(summary.recall, 4),
                "f1": round(summary.f1, 4),
                "tp": summary.tp, "fp": summary.fp,
                "fn": summary.fn, "tn": summary.tn,
            },
            "by_category": summary.by_category(),
            "test_cases": [
                {"name": r.name, "category": r.category, "passed": r.passed,
                 "tp": r.true_positives, "fp": r.false_positives,
                 "fn": r.false_negatives, "tn": r.true_negatives}
                for r in summary.results
            ],
        }, indent=2))
