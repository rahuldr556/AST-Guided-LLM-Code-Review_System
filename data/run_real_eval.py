# -*- coding: utf-8 -*-
"""
Real Benchmark Evaluation

Runs the framework against real-world bug cases and produces
paper-ready metrics with proper statistical reporting.

Usage:
    python -m data.run_real_eval                          # curated cases (no internet)
    python -m data.run_real_eval --use-llm                # with GPT-4
    python -m data.run_real_eval --ablation --use-llm     # ablation study
    python -m data.run_real_eval --benchmark data/real_benchmark.json  # from built benchmark
    python -m data.run_real_eval --format json             # JSON output for paper
"""

import os
import sys
import json
import time
import argparse
import logging
from dataclasses import dataclass, field
from collections import defaultdict
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import review_source
from src.models import BugCategory, Verdict
from src.config import config

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("RealEval")


# ================================================================
# Metrics with Confidence Intervals
# ================================================================

@dataclass
class Metrics:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    total_llm_calls: int = 0
    total_tokens: int = 0
    total_time: float = 0.0
    total_cost_usd: float = 0.0

    @property
    def precision(self):
        d = self.tp + self.fp
        return self.tp / d if d > 0 else 0.0

    @property
    def recall(self):
        d = self.tp + self.fn
        return self.tp / d if d > 0 else 0.0

    @property
    def f1(self):
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    @property
    def accuracy(self):
        d = self.tp + self.tn + self.fp + self.fn
        return (self.tp + self.tn) / d if d > 0 else 0.0

    def wilson_ci(self, metric_val, n, z=1.96):
        """Wilson score confidence interval (better for small samples)."""
        if n == 0:
            return (0.0, 0.0)
        p = metric_val
        denom = 1 + z**2 / n
        center = (p + z**2 / (2 * n)) / denom
        spread = z * ((p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5) / denom
        return (max(0, center - spread), min(1, center + spread))

    @property
    def precision_ci(self):
        n = self.tp + self.fp
        return self.wilson_ci(self.precision, n)

    @property
    def recall_ci(self):
        n = self.tp + self.fn
        return self.wilson_ci(self.recall, n)

    @property
    def f1_ci(self):
        # Approximate: average of precision and recall CIs
        p_lo, p_hi = self.precision_ci
        r_lo, r_hi = self.recall_ci
        f1_lo = 2 * p_lo * r_lo / (p_lo + r_lo) if (p_lo + r_lo) > 0 else 0
        f1_hi = 2 * p_hi * r_hi / (p_hi + r_hi) if (p_hi + r_hi) > 0 else 0
        return (f1_lo, f1_hi)

    def to_dict(self):
        return {
            "accuracy": round(self.accuracy, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "precision_ci": [round(x, 4) for x in self.precision_ci],
            "recall_ci": [round(x, 4) for x in self.recall_ci],
            "f1_ci": [round(x, 4) for x in self.f1_ci],
            "tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn,
            "llm_calls": self.total_llm_calls,
            "time_s": round(self.total_time, 2),
            "cost_usd": round(self.total_cost_usd, 4),
        }


# ================================================================
# Evaluation Engine
# ================================================================

CATEGORY_MAP = {
    "none_dereference": BugCategory.NONE_DEREF,
    "division_by_zero": BugCategory.DIV_BY_ZERO,
    "index_out_of_bounds": BugCategory.INDEX_OOB,
    "data_leakage": BugCategory.DATA_LEAKAGE,
    "shape_mismatch": BugCategory.SHAPE_MISMATCH,
    "resource_leak": BugCategory.RESOURCE_LEAK,
}


def evaluate_case(case: dict, llm_client=None) -> tuple:
    """Run framework on one real case and compute metrics."""
    code = case.get("buggy_code", "")
    if not code.strip():
        return 0, 0, 0, 0, 0, 0.0

    name = case.get("id", case.get("name", "unknown"))
    start = time.time()

    try:
        report = review_source(code, f"eval_{name}.py", llm_client=llm_client)
    except Exception as e:
        logger.warning(f"Error evaluating {name}: {e}")
        return 0, 0, len(case.get("bug_lines", [])), 0, 0, time.time() - start

    elapsed = time.time() - start

    # Map category string to enum
    cat_str = case.get("category", "")
    cat_enum = CATEGORY_MAP.get(cat_str)

    all_detected = set(f.location.line for f in report.findings)
    cat_detected = set(
        f.location.line for f in report.findings
        if cat_enum and f.category == cat_enum
    )

    tp = fn = fp = tn = 0
    bug_lines = case.get("bug_lines", [])
    clean_lines = case.get("clean_lines", [])

    # Use +/- 2 line tolerance (standard in SE research for line-level eval)
    TOLERANCE = 2

    matched = set()
    for line in bug_lines:
        found = False
        for det in all_detected:
            if abs(det - line) <= TOLERANCE:
                found = True
                matched.add(det)
                break
        if found:
            tp += 1
        else:
            fn += 1

    for line in clean_lines:
        near_det = any(abs(d - line) <= TOLERANCE for d in all_detected)
        if near_det:
            fp += 1
        else:
            tn += 1

    # Extra detections on unlabeled lines for TN cases
    if not bug_lines:
        labeled = set(clean_lines)
        for line in all_detected:
            near_labeled = any(abs(line - cl) <= TOLERANCE for cl in labeled)
            if not near_labeled:
                fp += 1

    return tp, fp, fn, tn, report.total_llm_calls, elapsed


def run_evaluation(label, cases, llm_client=None, verbose=False):
    """Run evaluation over all cases."""
    m = Metrics()
    per_cat = defaultdict(lambda: Metrics())
    per_source = defaultdict(lambda: Metrics())
    per_difficulty = defaultdict(lambda: Metrics())
    failures = []
    case_results = []

    for i, case in enumerate(cases, 1):
        tp, fp, fn, tn, calls, elapsed = evaluate_case(case, llm_client)
        m.tp += tp; m.fp += fp; m.fn += fn; m.tn += tn
        m.total_llm_calls += calls; m.total_time += elapsed

        cat = case.get("category", "unknown")
        per_cat[cat].tp += tp; per_cat[cat].fp += fp
        per_cat[cat].fn += fn; per_cat[cat].tn += tn

        source = case.get("source", "unknown")
        per_source[source].tp += tp; per_source[source].fp += fp
        per_source[source].fn += fn; per_source[source].tn += tn

        diff = case.get("difficulty", "medium")
        per_difficulty[diff].tp += tp; per_difficulty[diff].fp += fp
        per_difficulty[diff].fn += fn; per_difficulty[diff].tn += tn

        passed = (fn == 0 and fp == 0)
        name = case.get("id", case.get("name", f"case_{i}"))
        if not passed:
            failures.append(name)

        case_results.append({
            "name": name, "category": cat, "passed": passed,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "loc": case.get("lines_of_code", len(case.get("buggy_code", "").split("\\n"))),
        })

        if verbose:
            status = "PASS" if passed else "FAIL"
            print(f"  [{i:3d}/{len(cases)}] {name:45s} {status}  TP={tp} FP={fp} FN={fn} TN={tn}")

    return m, dict(per_cat), dict(per_source), dict(per_difficulty), failures, case_results


def print_results(label, m, per_cat, per_source, per_difficulty, failures, total, case_results):
    """Print paper-ready results."""
    passed = total - len(failures)

    print(f"\n{'=' * 70}")
    print(f"  {label}")
    print(f"  {total} test cases | {passed} passed | {len(failures)} failed")
    print(f"{'=' * 70}")

    p_lo, p_hi = m.precision_ci
    r_lo, r_hi = m.recall_ci
    f_lo, f_hi = m.f1_ci

    print(f"""
  Confusion Matrix:
    Predicted Bug    TP={m.tp:3d}  FP={m.fp:3d}
    Predicted Clean  FN={m.fn:3d}  TN={m.tn:3d}

  +------------+--------+------------------+
  | Metric     | Score  | 95% CI           |
  +------------+--------+------------------+
  | Accuracy   | {m.accuracy:5.1%} |                  |
  | Precision  | {m.precision:5.1%} | [{p_lo:.1%}, {p_hi:.1%}] |
  | Recall     | {m.recall:5.1%} | [{r_lo:.1%}, {r_hi:.1%}] |
  | F1 Score   | {m.f1:5.1%} | [{f_lo:.1%}, {f_hi:.1%}] |
  +------------+--------+------------------+
  | LLM Calls  | {m.total_llm_calls:6d} |                  |
  | Time (s)   | {m.total_time:6.1f} |                  |
  +------------+--------+------------------+
""")

    # Per-category
    print("  Per-Category Breakdown:")
    print("  " + "-" * 66)
    print(f"  {'Category':<22} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Acc':>6}  (TP/FP/FN/TN)")
    print("  " + "-" * 66)
    for cat in sorted(per_cat.keys()):
        cm = per_cat[cat]
        print(f"  {cat:<22} {cm.precision:5.1%} {cm.recall:5.1%} {cm.f1:5.1%} {cm.accuracy:5.1%}"
              f"  ({cm.tp}/{cm.fp}/{cm.fn}/{cm.tn})")
    print("  " + "-" * 66)

    # Per-source
    if len(per_source) > 1:
        print(f"\n  By Source:")
        print("  " + "-" * 50)
        for src in sorted(per_source.keys()):
            sm = per_source[src]
            n = sm.tp + sm.fp + sm.fn + sm.tn
            print(f"    {src:<20} F1={sm.f1:5.1%}  (n={n})")
        print("  " + "-" * 50)

    # Per-difficulty
    if len(per_difficulty) > 1:
        print(f"\n  By Difficulty:")
        print("  " + "-" * 50)
        for diff in ["easy", "medium", "hard"]:
            if diff in per_difficulty:
                dm = per_difficulty[diff]
                n = dm.tp + dm.fp + dm.fn + dm.tn
                print(f"    {diff:<20} F1={dm.f1:5.1%}  (n={n})")
        print("  " + "-" * 50)

    if failures:
        print(f"\n  Failed cases ({len(failures)}):")
        for f in failures[:15]:
            print(f"    - {f}")
        if len(failures) > 15:
            print(f"    ... and {len(failures) - 15} more")

    return m


# ================================================================
# Ablation Study
# ================================================================

def run_ablation(cases, llm_client=None, verbose=False):
    """Ablation study for paper."""
    print("\n" + "=" * 70)
    print("  ABLATION STUDY -- Real Benchmark")
    print("=" * 70)

    results = {}
    configs = [
        ("Full System", True, True, True),
        ("w/o Calibration (Novel #1)", False, True, True),
        ("w/o Adaptive Slicing (Novel #2)", True, False, True),
        ("w/o RAG Knowledge Base", True, True, False),
        ("Minimal (all OFF)", False, False, False),
    ]

    for label, cal, adapt, rag in configs:
        config.calibration_enabled = cal
        config.adaptive_slicing = adapt
        config.rag_enabled = rag

        m, cats, srcs, diffs, fails, cr = run_evaluation(label, cases, llm_client, verbose)
        results[label] = m
        print(f"\n  {label}: P={m.precision:.1%} R={m.recall:.1%} F1={m.f1:.1%} Acc={m.accuracy:.1%}")

    # Reset
    config.calibration_enabled = True
    config.adaptive_slicing = True
    config.rag_enabled = True

    # Summary table
    print(f"\n{'=' * 70}")
    print("  ABLATION SUMMARY")
    print("  " + "-" * 62)
    print(f"  {'Configuration':<35} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Acc':>6}")
    print("  " + "-" * 62)
    for label, _, _, _ in configs:
        r = results[label]
        print(f"  {label:<35} {r.precision:5.1%} {r.recall:5.1%} {r.f1:5.1%} {r.accuracy:5.1%}")
    print("  " + "-" * 62)

    # F1 contribution
    full_f1 = results["Full System"].f1
    print(f"\n  Contribution of each feature (F1 drop when removed):")
    for label, _, _, _ in configs[1:4]:
        drop = full_f1 - results[label].f1
        sign = "+" if drop > 0 else ""
        print(f"    {label:<35} {sign}{drop:.1%} F1")
    total_drop = full_f1 - results["Minimal (all OFF)"].f1
    print(f"    {'All features combined':<35} +{total_drop:.1%} F1")
    print("=" * 70)

    return results


# ================================================================
# Comparison Table
# ================================================================

def print_comparison(m):
    """Print comparison with published systems."""
    print(f"\n{'=' * 70}")
    print("  COMPARISON WITH PUBLISHED SYSTEMS (Table for Paper)")
    print("  " + "-" * 65)
    print(f"  {'System':<20} {'Venue':<14} {'Lang':<8} {'Prec':>6} {'Rec':>6} {'F1':>6}  {'Bug Types'}")
    print("  " + "-" * 65)
    print(f"  {'Ours':<20} {'--':<14} {'Python':<8} {m.precision:5.1%} {m.recall:5.1%} {m.f1:5.1%}  6 (incl ML)")
    print(f"  {'LLift':<20} {'OOPSLA 24':<14} {'C':<8} {'~94%':>6} {'~94%':>6} {'~94%':>6}  1 (UBI)")
    print(f"  {'GPTScan':<20} {'ICSE 24':<14} {'Solidity':<8} {'90%+':>6} {'70%+':>6} {'~79%':>6}  Logic")
    print(f"  {'CORE':<20} {'FSE 24':<14} {'Py/Java':<8} {'~76%':>6} {'59%':>6} {'~66%':>6}  Quality")
    print(f"  {'LLM4FPM':<20} {'arXiv 24':<14} {'C/C++':<8} {'~99%':>6} {'~99%':>6} {'~99%':>6}  Critical")
    print(f"  {'Naive GPT-4':<20} {'baseline':<14} {'Any':<8} {'~52%':>6} {'--':>6} {'--':>6}  Any")
    print("  " + "-" * 65)
    print("=" * 70)


# ================================================================
# Main
# ================================================================

def load_cases(benchmark_path=None, curated_only=False):
    """Load benchmark cases from file or curated set."""
    if curated_only or not benchmark_path:
        from data.build_benchmark import get_curated_ml_cases
        cases = get_curated_ml_cases()
        # Convert RealBugCase to dict
        return [c.to_dict() if hasattr(c, 'to_dict') else c.__dict__ for c in cases]

    if benchmark_path and os.path.exists(benchmark_path):
        with open(benchmark_path) as f:
            data = json.load(f)
        return data.get("cases", [])

    # Fallback to curated
    from data.build_benchmark import get_curated_ml_cases
    cases = get_curated_ml_cases()
    return [c.to_dict() if hasattr(c, 'to_dict') else c.__dict__ for c in cases]


def main():
    parser = argparse.ArgumentParser(description="Run real benchmark evaluation")
    parser.add_argument("--benchmark", default=None, help="Path to benchmark JSON")
    parser.add_argument("--curated-only", action="store_true", help="Use only curated cases")
    parser.add_argument("--use-llm", action="store_true", help="Use real GPT-4")
    parser.add_argument("--ablation", action="store_true", help="Run ablation study")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--format", choices=["text", "json"], default="text")
    parser.add_argument("--max-cases", type=int, default=0, help="Limit cases")
    args = parser.parse_args()

    # Setup LLM
    llm_client = None
    if args.use_llm:
        try:
            from openai import OpenAI
            llm_client = OpenAI(api_key=config.openai_api_key)
            print(f"[*] Using OpenAI: {config.openai_model}")
        except Exception as e:
            print(f"[!] OpenAI init failed: {e}. Running simulation.")

    # Load cases
    cases = load_cases(args.benchmark, args.curated_only)
    if args.max_cases > 0:
        cases = cases[:args.max_cases]

    mode = "GPT-4" if llm_client else "Simulation"
    print(f"\n{'#' * 70}")
    print(f"  Real-World Benchmark Evaluation")
    print(f"  Mode: {mode} | Cases: {len(cases)} | Ablation: {args.ablation}")
    print(f"{'#' * 70}")

    if args.ablation:
        results = run_ablation(cases, llm_client, args.verbose)
        our_m = results["Full System"]
    else:
        m, cats, srcs, diffs, fails, cr = run_evaluation(
            "Main", cases, llm_client, args.verbose
        )
        our_m = print_results(
            f"REAL-WORLD BENCHMARK ({mode}, {len(cases)} cases)",
            m, cats, srcs, diffs, fails, len(cases), cr
        )

    print_comparison(our_m)

    if args.format == "json":
        output = {
            "mode": mode,
            "cases": len(cases),
            "metrics": our_m.to_dict(),
        }
        if args.ablation:
            output["ablation"] = {k: v.to_dict() for k, v in results.items()}
        print("\n" + json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
