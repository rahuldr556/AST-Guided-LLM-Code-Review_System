# -*- coding: utf-8 -*-
"""
BugsInPy Detailed Diagnostic Evaluator

Shows EXACTLY what happens for each case:
  - The buggy code with line numbers
  - Expected bug lines (from patch)
  - What our detectors found
  - What the agent verdict was
  - Whether each detection matched
  - WHY misses happened

RUN:
    python data/bugsinpy_detailed.py --bugsinpy-dir bugsinpy_data
    python data/bugsinpy_detailed.py --bugsinpy-dir bugsinpy_data --use-llm
    python data/bugsinpy_detailed.py --bugsinpy-dir bugsinpy_data --case bugsinpy_pandas_002
    python data/bugsinpy_detailed.py --bugsinpy-dir bugsinpy_data --project pandas
    python data/bugsinpy_detailed.py --bugsinpy-dir bugsinpy_data --export results.json

OUTPUT:
    Detailed per-case analysis showing every step of detection.
"""

import os
import sys
import re
import json
import time
import ast
import argparse
import logging
import textwrap
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.analysis.parser import parse_source
from src.analysis.detectors import run_all_detectors
from src.slicing import compute_slice
from src.agents import get_agent_for_category
from src.tools import ReviewTools
from src.aggregation import aggregate_verdicts
from src.pipeline import review_source
from src.models import BugCategory, Verdict
from src.config import config

logging.basicConfig(level=logging.WARNING)

# ================================================================
# Category classification (same as bugsinpy_eval.py)
# ================================================================

CATEGORY_KEYWORDS = {
    "none_dereference": [
        "NoneType", "AttributeError", "'NoneType' object",
        "has no attribute", "is None", "None is not",
        "TypeError: unsupported operand type(s)",
        "TypeError: argument of type 'NoneType'",
        "TypeError: expected str", "TypeError: expected string",
        "TypeError: cannot unpack", "TypeError: 'NoneType'",
        "TypeError:", "cannot be None",
    ],
    "division_by_zero": [
        "ZeroDivisionError", "division by zero", "divide by zero",
        "divided by zero", "zero division", "division error",
        "float division by zero", "integer division",
    ],
    "index_out_of_bounds": [
        "IndexError", "list index out of range", "index out of",
        "tuple index", "string index", "KeyError",
        "ValueError: not enough values to unpack",
        "ValueError: too many values to unpack",
        "StopIteration", "pop from empty",
    ],
    "data_leakage": [
        "fit_transform", "data leakage", "train_test_split",
        "cross_val", "overfitting due to",
    ],
    "shape_mismatch": [
        "shape mismatch", "incompatible shapes", "dimension mismatch",
        "size mismatch", "ValueError: shapes", "broadcast",
        "ValueError: operands could not be broadcast",
        "reshape", "matmul",
    ],
    "resource_leak": [
        "ResourceWarning", "unclosed file", "file descriptor",
        "not closed", "resource leak", "FileNotFoundError",
        "PermissionError", "IOError", "OSError",
    ],
}

PATCH_PATTERNS = {
    "none_dereference": [
        r"is not None", r"is None", r"if .+ is None",
        r"\.get\(.+,\s*.+\)", r"if .+:",
        r"except.*AttributeError", r"except.*TypeError",
        r"Optional\[",
    ],
    "division_by_zero": [
        r"!= 0", r"> 0", r"== 0",
        r"max\(.+,\s*1\)", r"or 1",
        r"except.*ZeroDivision", r"if.*len\(",
    ],
    "index_out_of_bounds": [
        r"if len\(", r"if .+ <", r"if .+ >",
        r"except.*IndexError", r"except.*KeyError",
        r"\.get\(", r"try:", r"if .+ in ",
    ],
    "resource_leak": [
        r"with open", r"\.close\(\)",
        r"finally:", r"context.manager",
    ],
}

LINE_TOLERANCE = 3


# ================================================================
# Data Models
# ================================================================

@dataclass
class BugsInPyCase:
    id: str
    project: str
    bug_id: int
    category: str
    file_path: str
    buggy_code: str
    bug_lines: list
    description: str
    patch_preview: str = ""


@dataclass
class DetectionDetail:
    """Detail of a single detection by our tool."""
    line: int
    category: str
    pattern: str
    confidence: float
    description: str
    verdict: str = ""
    matched_bug_line: int = -1  # -1 if no match (FP)


@dataclass
class CaseResult:
    """Full diagnostic result for one case."""
    case_id: str
    project: str
    category: str
    buggy_code: str
    expected_bug_lines: list
    detections: list  # list of DetectionDetail
    findings: list    # list of final findings after aggregation
    tp: int = 0
    fp: int = 0
    fn: int = 0
    status: str = ""
    miss_reason: str = ""
    time_seconds: float = 0.0


# ================================================================
# Extract bugs (reused from bugsinpy_eval.py)
# ================================================================

def extract_bugs(bugsinpy_dir, project_filter=None, max_per_project=50):
    projects_dir = os.path.join(bugsinpy_dir, "projects")
    if not os.path.isdir(projects_dir):
        print(f"ERROR: {projects_dir} not found.")
        print(f"Run: git clone https://github.com/soarsmu/BugsInPy.git {bugsinpy_dir}")
        return []

    cases = []
    for project_name in sorted(os.listdir(projects_dir)):
        if project_filter and project_name != project_filter:
            continue
        project_dir = os.path.join(projects_dir, project_name)
        bugs_dir = os.path.join(project_dir, "bugs")
        if not os.path.isdir(bugs_dir):
            continue

        project_count = 0
        bug_ids = sorted([int(d) for d in os.listdir(bugs_dir) if d.isdigit()])

        for bug_id in bug_ids:
            if project_count >= max_per_project:
                break

            bug_dir = os.path.join(bugs_dir, str(bug_id))
            info = _read_bug_info(os.path.join(bug_dir, "bug.info"))
            if not info:
                continue

            patch_path = os.path.join(bug_dir, "bug_patch.txt")
            if not os.path.exists(patch_path):
                continue
            with open(patch_path, "r", encoding="utf-8", errors="replace") as f:
                patch = f.read()

            category = _classify_bug(info, patch)
            if not category:
                continue

            extracted = _extract_buggy_code_from_patch(patch)
            if not extracted:
                continue

            file_path, buggy_code, bug_lines = extracted
            try:
                ast.parse(buggy_code)
            except SyntaxError:
                continue

            if buggy_code.count("\n") > 500 or buggy_code.count("\n") < 3:
                continue

            cases.append(BugsInPyCase(
                id=f"bugsinpy_{project_name}_{bug_id:03d}",
                project=project_name,
                bug_id=bug_id,
                category=category,
                file_path=file_path,
                buggy_code=buggy_code,
                bug_lines=bug_lines,
                description=info.get("bug_description", ""),
                patch_preview=patch[:500],
            ))
            project_count += 1

    return cases


def _read_bug_info(path):
    if not os.path.exists(path):
        return None
    info = {}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if "=" in line:
                    key, _, val = line.partition("=")
                    info[key.strip()] = val.strip().strip('"')
    except Exception:
        return None
    return info


def _classify_bug(info, patch):
    text = " ".join([
        info.get("bug_description", ""),
        info.get("test_description", ""),
        info.get("python_version", ""),
    ]).lower()

    scores = defaultdict(int)
    for category, keywords in CATEGORY_KEYWORDS.items():
        for kw in keywords:
            if kw.lower() in text:
                scores[category] += 3

    added_lines = "\n".join(
        line[1:] for line in patch.split("\n") if line.startswith("+") and not line.startswith("+++")
    ).lower()
    for category, patterns in PATCH_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, added_lines, re.IGNORECASE):
                scores[category] += 2

    removed_lines = "\n".join(
        line[1:] for line in patch.split("\n") if line.startswith("-") and not line.startswith("---")
    ).lower()
    if ".get(" in removed_lines and "is not none" not in removed_lines:
        scores["none_dereference"] += 1
    if "/ " in removed_lines or "// " in removed_lines:
        scores["division_by_zero"] += 1
    if "[" in removed_lines and "]" in removed_lines:
        scores["index_out_of_bounds"] += 1

    if not scores:
        return None
    return max(scores, key=scores.get)


def _extract_buggy_code_from_patch(patch):
    current_file = None
    hunks = []
    for line in patch.split("\n"):
        if line.startswith("--- a/"):
            current_file = line[6:]
        elif line.startswith("+++ b/"):
            pass
        elif line.startswith("@@"):
            match = re.search(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)", line)
            if match:
                hunks.append({
                    "old_start": int(match.group(1)),
                    "old_count": int(match.group(2) or 1),
                    "lines": [],
                })
        elif hunks:
            hunks[-1]["lines"].append(line)

    if not current_file or not current_file.endswith(".py"):
        return None
    if not hunks:
        return None

    buggy_lines = []
    bug_line_numbers = []
    for hunk in hunks:
        for raw_line in hunk["lines"]:
            if raw_line.startswith("+"):
                continue
            elif raw_line.startswith("-"):
                buggy_lines.append(raw_line[1:])
                bug_line_numbers.append(len(buggy_lines))
            elif raw_line.startswith(" "):
                buggy_lines.append(raw_line[1:])
            else:
                buggy_lines.append(raw_line)

    if not buggy_lines:
        return None

    buggy_code = textwrap.dedent("\n".join(buggy_lines))

    def try_parse(code):
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    if not try_parse(buggy_code):
        code_with_pass = buggy_code.rstrip() + "\n        pass\n"
        if try_parse(code_with_pass):
            buggy_code = code_with_pass
        else:
            wrapped = "def _extracted():\n" + textwrap.indent(buggy_code, "    ")
            if try_parse(wrapped):
                buggy_code = wrapped
                bug_line_numbers = [n + 1 for n in bug_line_numbers]
            else:
                wrapped_pass = wrapped.rstrip() + "\n        pass\n"
                if try_parse(wrapped_pass):
                    buggy_code = wrapped_pass
                    bug_line_numbers = [n + 1 for n in bug_line_numbers]
                else:
                    lines_list = buggy_code.split("\n")
                    while lines_list and not try_parse("\n".join(lines_list)):
                        lines_list.pop()
                    buggy_code = "\n".join(lines_list) if lines_list else buggy_code

    return current_file, buggy_code, bug_line_numbers


# ================================================================
# Detailed evaluation -- the core diagnostic function
# ================================================================

def evaluate_case_detailed(case: BugsInPyCase, llm_client=None) -> CaseResult:
    """
    Run full pipeline on one case and collect EVERY detail.
    """
    start = time.time()

    result = CaseResult(
        case_id=case.id,
        project=case.project,
        category=case.category,
        buggy_code=case.buggy_code,
        expected_bug_lines=case.bug_lines,
        detections=[],
        findings=[],
    )

    try:
        # Stage 1: Parse
        ctx = parse_source(case.buggy_code, f"{case.id}.py")

        # Stage 2: Detect -- get ALL raw suspicions
        suspicions = run_all_detectors(ctx)

        # Record every detection
        for s in suspicions:
            result.detections.append(DetectionDetail(
                line=s.location.line,
                category=s.category.value,
                pattern=s.pattern,
                confidence=s.detector_confidence,
                description=s.description,
            ))

        # Stage 3+4: Slice and Review
        tools = ReviewTools(ctx)
        suspicion_map = {s.id: s for s in suspicions}
        verdicts = []

        for s in suspicions:
            code_slice = compute_slice(ctx, s, depth=1)
            agent = get_agent_for_category(s.category)
            verdict = agent.review(s, code_slice, tools, llm_client)
            verdicts.append(verdict)

            # Update detection with verdict info
            for d in result.detections:
                if d.line == s.location.line and d.category == s.category.value:
                    d.verdict = verdict.verdict.value
                    d.confidence = verdict.raw_confidence
                    break

        # Stage 5: Aggregate
        findings = aggregate_verdicts(verdicts, suspicion_map)

        for f in findings:
            result.findings.append({
                "line": f.location.line,
                "category": f.category.value,
                "confidence": round(f.final_confidence, 3),
                "verdict": f.verdict.value,
                "description": f.description[:100],
            })

        # Match findings to expected bug lines
        detected_lines = set(f.location.line for f in findings)
        matched_detections = set()
        matched_bugs = set()

        for bug_line in case.bug_lines:
            for det_line in detected_lines:
                if abs(det_line - bug_line) <= LINE_TOLERANCE:
                    result.tp += 1
                    matched_detections.add(det_line)
                    matched_bugs.add(bug_line)
                    # Mark which detection matched
                    for d in result.detections:
                        if d.line == det_line:
                            d.matched_bug_line = bug_line
                    break

        result.fn = len(case.bug_lines) - len(matched_bugs)
        result.fp = len(detected_lines - matched_detections)

        # Determine status and miss reason
        if result.fn == 0 and result.fp == 0:
            result.status = "PASS"
        elif result.fn > 0 and result.fp == 0:
            result.status = "MISS"
            result.miss_reason = _diagnose_miss(ctx, case, suspicions, verdicts)
        elif result.fp > 0 and result.fn == 0:
            result.status = "FP"
            result.miss_reason = "False positive detections on non-bug lines"
        else:
            result.status = "PARTIAL"
            result.miss_reason = _diagnose_miss(ctx, case, suspicions, verdicts)

    except Exception as e:
        result.status = "ERROR"
        result.miss_reason = str(e)

    result.time_seconds = time.time() - start
    return result


def _diagnose_miss(ctx, case, suspicions, verdicts):
    """Figure out WHY a bug was missed."""
    if not suspicions:
        return "DETECTOR_MISS: No suspicions generated -- AST detectors did not recognize the bug pattern"

    # Check if suspicion was generated but filtered
    sus_lines = set(s.location.line for s in suspicions)
    for bug_line in case.bug_lines:
        near_sus = [s for s in suspicions if abs(s.location.line - bug_line) <= LINE_TOLERANCE]
        if near_sus:
            # Suspicion was found but filtered by agent
            for s in near_sus:
                for v in verdicts:
                    if v.suspicion_id == s.id:
                        if v.verdict == Verdict.FALSE_POSITIVE:
                            return (f"AGENT_DISMISSED: Detector found suspicion at line {s.location.line} "
                                    f"but agent marked it as false_positive (conf={v.raw_confidence:.2f})")
                        elif v.verdict == Verdict.UNCERTAIN:
                            return (f"LOW_CONFIDENCE: Detector found suspicion at line {s.location.line} "
                                    f"but confidence too low ({v.raw_confidence:.2f})")

    return "DETECTOR_MISS: Detectors found patterns at other lines but not near the expected bug lines"


# ================================================================
# Display
# ================================================================

def print_case_detail(r: CaseResult, show_code=True):
    """Print detailed analysis for one case."""
    status_icon = {"PASS": "✓", "MISS": "✗", "FP": "⚠", "PARTIAL": "◐", "ERROR": "!"}.get(r.status, "?")

    print(f"\n{'='*80}")
    print(f"  [{status_icon}] {r.case_id}  ({r.project}, {r.category})")
    print(f"  TP={r.tp}  FP={r.fp}  FN={r.fn}  | Time: {r.time_seconds:.1f}s")
    print(f"{'='*80}")

    if show_code:
        print(f"\n  BUGGY CODE ({r.buggy_code.count(chr(10))+1} lines):")
        print(f"  {'-'*60}")
        for i, line in enumerate(r.buggy_code.split("\n"), 1):
            marker = ""
            if i in r.expected_bug_lines:
                marker = " ◄── EXPECTED BUG"
            det_match = [d for d in r.detections if d.line == i]
            if det_match:
                marker += f" ◄── DETECTED ({det_match[0].category}, {det_match[0].pattern})"
            print(f"  {i:4d} | {line}{marker}")
        print(f"  {'-'*60}")

    # Expected vs Detected
    print(f"\n  EXPECTED BUG LINES: {r.expected_bug_lines}")

    if r.detections:
        print(f"  RAW DETECTIONS ({len(r.detections)}):")
        for d in r.detections:
            match_str = f"→ matches bug@{d.matched_bug_line}" if d.matched_bug_line >= 0 else "→ no match"
            print(f"    Line {d.line:3d}: [{d.category}] {d.pattern} "
                  f"conf={d.confidence:.2f} verdict={d.verdict} {match_str}")
    else:
        print(f"  RAW DETECTIONS: NONE")

    if r.findings:
        print(f"  FINAL FINDINGS ({len(r.findings)}):")
        for f in r.findings:
            print(f"    Line {f['line']:3d}: [{f['category']}] conf={f['confidence']:.2f}")
    else:
        print(f"  FINAL FINDINGS: NONE")

    if r.miss_reason:
        print(f"\n  DIAGNOSIS: {r.miss_reason}")


def print_summary(results: list[CaseResult]):
    """Print aggregate summary."""
    total_tp = sum(r.tp for r in results)
    total_fp = sum(r.fp for r in results)
    total_fn = sum(r.fn for r in results)

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    passed = sum(1 for r in results if r.status == "PASS")
    missed = sum(1 for r in results if r.status == "MISS")
    fp_cases = sum(1 for r in results if r.status == "FP")
    partial = sum(1 for r in results if r.status == "PARTIAL")
    errors = sum(1 for r in results if r.status == "ERROR")

    # Count miss reasons
    miss_reasons = defaultdict(int)
    for r in results:
        if r.miss_reason:
            reason_type = r.miss_reason.split(":")[0] if ":" in r.miss_reason else r.miss_reason
            miss_reasons[reason_type] += 1

    # Per category
    per_cat = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "total": 0})
    for r in results:
        cat = r.category
        per_cat[cat]["tp"] += r.tp
        per_cat[cat]["fp"] += r.fp
        per_cat[cat]["fn"] += r.fn
        per_cat[cat]["total"] += 1

    print(f"\n{'='*80}")
    print(f"  SUMMARY: {len(results)} cases")
    print(f"{'='*80}")
    print(f"  PASS={passed}  MISS={missed}  FP={fp_cases}  PARTIAL={partial}  ERROR={errors}")
    print(f"\n  Precision: {precision:.1%}  Recall: {recall:.1%}  F1: {f1:.1%}")
    print(f"  TP={total_tp}  FP={total_fp}  FN={total_fn}")

    print(f"\n  PER-CATEGORY:")
    print(f"  {'Category':<25s} {'Cases':>5s} {'Prec':>7s} {'Rec':>7s} {'F1':>7s} {'TP':>4s} {'FP':>4s} {'FN':>4s}")
    print(f"  {'-'*70}")
    for cat in sorted(per_cat.keys()):
        m = per_cat[cat]
        p = m["tp"] / (m["tp"] + m["fp"]) if (m["tp"] + m["fp"]) > 0 else 0
        r = m["tp"] / (m["tp"] + m["fn"]) if (m["tp"] + m["fn"]) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0
        print(f"  {cat:<25s} {m['total']:>5d} {p:>6.1%} {r:>6.1%} {f:>6.1%} {m['tp']:>4d} {m['fp']:>4d} {m['fn']:>4d}")

    print(f"\n  MISS REASONS:")
    for reason, count in sorted(miss_reasons.items(), key=lambda x: -x[1]):
        print(f"    {reason}: {count} cases")

    print(f"{'='*80}")


def export_results(results: list[CaseResult], path: str):
    """Export detailed results to JSON."""
    data = []
    for r in results:
        data.append({
            "case_id": r.case_id,
            "project": r.project,
            "category": r.category,
            "status": r.status,
            "tp": r.tp, "fp": r.fp, "fn": r.fn,
            "expected_bug_lines": r.expected_bug_lines,
            "detections": [asdict(d) for d in r.detections],
            "findings": r.findings,
            "miss_reason": r.miss_reason,
            "buggy_code": r.buggy_code,
            "time": r.time_seconds,
        })
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\n  Exported {len(data)} results to {path}")


# ================================================================
# Main
# ================================================================

def main():
    parser = argparse.ArgumentParser(description="BugsInPy Detailed Diagnostic Evaluator")
    parser.add_argument("--bugsinpy-dir", default="bugsinpy_data")
    parser.add_argument("--project", default=None, help="Filter to one project")
    parser.add_argument("--case", default=None, help="Run single case by ID")
    parser.add_argument("--max-per-project", type=int, default=50)
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--no-code", action="store_true", help="Hide code in output")
    parser.add_argument("--only-fails", action="store_true", help="Only show failed cases")
    parser.add_argument("--only-pass", action="store_true", help="Only show passed cases")
    parser.add_argument("--export", default=None, help="Export results to JSON")
    args = parser.parse_args()

    # Extract
    print(f"\nExtracting bugs from BugsInPy...")
    cases = extract_bugs(args.bugsinpy_dir, args.project, args.max_per_project)
    if not cases:
        print("No cases found. Run: git clone https://github.com/soarsmu/BugsInPy.git bugsinpy_data")
        return

    # Filter to single case if requested
    if args.case:
        cases = [c for c in cases if c.id == args.case]
        if not cases:
            print(f"Case '{args.case}' not found.")
            return

    print(f"  {len(cases)} cases extracted")

    # Setup LLM
    llm_client = None
    if args.use_llm:
        try:
            from openai import OpenAI
            llm_client = OpenAI()
            config.use_llm = True
            print(f"  Using GPT-4")
        except ImportError:
            print("  openai not installed, using simulation")

    # Evaluate each case
    results = []
    for i, case in enumerate(cases, 1):
        print(f"\n  Processing [{i}/{len(cases)}] {case.id}...", end="", flush=True)
        r = evaluate_case_detailed(case, llm_client)
        results.append(r)
        print(f" {r.status} (TP={r.tp} FP={r.fp} FN={r.fn})", flush=True)

    # Display results
    print("\n\n" + "=" * 80)
    print("  DETAILED RESULTS")
    print("=" * 80)

    for r in results:
        if args.only_fails and r.status == "PASS":
            continue
        if args.only_pass and r.status != "PASS":
            continue
        print_case_detail(r, show_code=not args.no_code)

    # Summary
    print_summary(results)

    # Export
    if args.export:
        export_results(results, args.export)


if __name__ == "__main__":
    main()
