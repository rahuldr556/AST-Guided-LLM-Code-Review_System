# -*- coding: utf-8 -*-
"""
BugsInPy Evaluation Script

Processes real bugs from the BugsInPy dataset (FSE 2020, 493 bugs, 17 projects)
and evaluates our AST-Guided LLM Code Review framework against them.

SETUP:
    git clone https://github.com/soarsmu/BugsInPy.git bugsinpy_data

RUN:
    python -m data.bugsinpy_eval                           # simulation mode
    python -m data.bugsinpy_eval --use-llm                 # with GPT-4
    python -m data.bugsinpy_eval --project pandas          # single project
    python -m data.bugsinpy_eval --stats                   # show dataset stats only
    python -m data.bugsinpy_eval --verbose                 # show per-case results

OUTPUT:
    Per-case and per-category precision/recall/F1 on real bugs.
"""

import os
import sys
import re
import json
import time
import ast
import argparse
import logging
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import review_source
from src.models import BugCategory
from src.config import config

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# ================================================================
# Category classification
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

# PATCH-BASED classification: classify by what the fix changes
PATCH_PATTERNS = {
    "none_dereference": [
        r"is not None", r"is None", r"if .+ is None",
        r"\.get\(.+,\s*.+\)",   # adding default to .get()
        r"if .+:",              # adding None check
        r"except.*AttributeError", r"except.*TypeError",
        r"Optional\[",
    ],
    "division_by_zero": [
        r"!= 0", r"> 0", r"== 0",
        r"max\(.+,\s*1\)", r"or 1",
        r"except.*ZeroDivision",
        r"if.*len\(",
    ],
    "index_out_of_bounds": [
        r"if len\(", r"if .+ <", r"if .+ >",
        r"except.*IndexError", r"except.*KeyError",
        r"\.get\(", r"try:",
        r"if .+ in ",
    ],
    "resource_leak": [
        r"with open", r"\.close\(\)",
        r"finally:", r"context.manager",
    ],
}

PRIORITY_PROJECTS = [
    "pandas", "scikit-learn", "numpy", "keras", "tornado",
    "flask", "requests", "httpie", "black", "youtube-dl",
    "luigi", "PySnooper", "cookiecutter", "fastapi", "thefuck",
    "sanic", "tqdm",
]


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
    difficulty: str = "medium"


# ================================================================
# Parse BugsInPy
# ================================================================

def extract_bugs(bugsinpy_dir: str, project_filter: str = None,
                 max_per_project: int = 20) -> list[BugsInPyCase]:
    """
    Extract and classify all bugs from BugsInPy.
    
    BugsInPy structure:
      projects/<name>/bugs/<N>/
        bug.info         - description, commit hash, error type
        bug_patch.txt    - unified diff of the fix
        run_test.sh      - test reproduction
    """
    projects_dir = os.path.join(bugsinpy_dir, "projects")
    if not os.path.isdir(projects_dir):
        print(f"ERROR: {projects_dir} not found.")
        print(f"Run: git clone https://github.com/soarsmu/BugsInPy.git {bugsinpy_dir}")
        return []

    cases = []
    stats = defaultdict(int)

    for project_name in sorted(os.listdir(projects_dir)):
        if project_filter and project_name != project_filter:
            continue

        project_dir = os.path.join(projects_dir, project_name)
        bugs_dir = os.path.join(project_dir, "bugs")
        if not os.path.isdir(bugs_dir):
            continue

        project_count = 0
        bug_ids = sorted([
            int(d) for d in os.listdir(bugs_dir) if d.isdigit()
        ])

        for bug_id in bug_ids:
            if project_count >= max_per_project:
                break

            bug_dir = os.path.join(bugs_dir, str(bug_id))

            # Read bug.info
            info = _read_bug_info(os.path.join(bug_dir, "bug.info"))
            if not info:
                continue

            # Read patch
            patch_path = os.path.join(bug_dir, "bug_patch.txt")
            if not os.path.exists(patch_path):
                continue
            with open(patch_path, "r", encoding="utf-8", errors="replace") as f:
                patch = f.read()

            # Classify bug
            category = _classify_bug(info, patch)
            if not category:
                stats["unclassified"] += 1
                continue

            # Extract buggy code from patch
            extracted = _extract_buggy_code_from_patch(patch)
            if not extracted:
                stats["no_code"] += 1
                continue

            file_path, buggy_code, bug_lines = extracted

            # Validate it's parseable Python
            try:
                ast.parse(buggy_code)
            except SyntaxError:
                stats["syntax_error"] += 1
                continue

            # Skip very large files (> 500 lines) -- too noisy for line-level eval
            if buggy_code.count("\n") > 500:
                stats["too_large"] += 1
                continue

            # Skip very small files (< 3 lines) -- not enough context
            if buggy_code.count("\n") < 3:
                stats["too_small"] += 1
                continue

            case = BugsInPyCase(
                id=f"bugsinpy_{project_name}_{bug_id:03d}",
                project=project_name,
                bug_id=bug_id,
                category=category,
                file_path=file_path,
                buggy_code=buggy_code,
                bug_lines=bug_lines,
                description=info.get("bug_description", ""),
                patch_preview=patch[:300],
            )
            cases.append(case)
            project_count += 1
            stats[category] += 1
            stats["total"] += 1

    return cases


def _read_bug_info(path: str) -> Optional[dict]:
    """Parse bug.info file."""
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


def _classify_bug(info: dict, patch: str) -> Optional[str]:
    """Classify bug into one of our 6 categories using keywords + patch patterns."""
    text = " ".join([
        info.get("bug_description", ""),
        info.get("test_description", ""),
        info.get("python_version", ""),
    ]).lower()

    scores = defaultdict(int)

    # Score by error/description keywords (high weight)
    for category, keywords in CATEGORY_KEYWORDS.items():
        for kw in keywords:
            if kw.lower() in text:
                scores[category] += 3

    # Score by patch content patterns (medium weight)
    # Only look at ADDED lines (the fix) to understand what was missing
    added_lines = "\n".join(
        line[1:] for line in patch.split("\n") if line.startswith("+") and not line.startswith("+++")
    ).lower()

    for category, patterns in PATCH_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, added_lines, re.IGNORECASE):
                scores[category] += 2

    # Score by removed lines (the bug) - lower weight
    removed_lines = "\n".join(
        line[1:] for line in patch.split("\n") if line.startswith("-") and not line.startswith("---")
    ).lower()

    # None-deref hints in removed code
    if ".get(" in removed_lines and "is not none" not in removed_lines:
        scores["none_dereference"] += 1
    if "/ " in removed_lines or "// " in removed_lines:
        scores["division_by_zero"] += 1
    if "[" in removed_lines and "]" in removed_lines:
        scores["index_out_of_bounds"] += 1

    if not scores:
        return None

    return max(scores, key=scores.get)


def _extract_buggy_code_from_patch(patch: str) -> Optional[tuple]:
    """
    Extract the buggy code (before fix) from a unified diff.
    
    Returns: (file_path, buggy_code, bug_lines) or None
    
    Strategy: reconstruct the original file from the diff context + removed lines.
    We focus on the function/region around the bug, not the entire file.
    """
    files = []
    current_file = None
    hunks = []

    for line in patch.split("\n"):
        if line.startswith("--- a/"):
            current_file = line[6:]
        elif line.startswith("+++ b/"):
            pass  # keep --- filename
        elif line.startswith("@@"):
            match = re.search(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)", line)
            if match:
                hunks.append({
                    "old_start": int(match.group(1)),
                    "old_count": int(match.group(2) or 1),
                    "new_start": int(match.group(3)),
                    "new_count": int(match.group(4) or 1),
                    "header": match.group(5).strip(),
                    "lines": [],
                })
        elif hunks:
            hunks[-1]["lines"].append(line)

    if not current_file or not current_file.endswith(".py"):
        return None
    if not hunks:
        return None

    # Reconstruct the buggy region (context + removed lines, skip added lines)
    buggy_lines = []
    bug_line_numbers = []
    line_num = hunks[0]["old_start"]

    for hunk in hunks:
        line_num = hunk["old_start"]
        for raw_line in hunk["lines"]:
            if raw_line.startswith("+"):
                # Added in fix = NOT in buggy version, skip
                continue
            elif raw_line.startswith("-"):
                # Removed in fix = WAS in buggy version = BUG LINE
                buggy_lines.append(raw_line[1:])
                bug_line_numbers.append(len(buggy_lines))
                line_num += 1
            elif raw_line.startswith(" "):
                # Context line -- in both versions
                buggy_lines.append(raw_line[1:])
                line_num += 1
            else:
                # No prefix = context
                buggy_lines.append(raw_line)
                line_num += 1

    if not buggy_lines:
        return None

    # Dedent the code (patches often extract indented function bodies)
    import textwrap
    buggy_code = textwrap.dedent("\n".join(buggy_lines))

    # Try to make it parseable
    def try_parse(code):
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    if not try_parse(buggy_code):
        # Try adding pass at the end (truncated blocks)
        code_with_pass = buggy_code.rstrip() + "\n        pass\n"
        if try_parse(code_with_pass):
            buggy_code = code_with_pass
        else:
            # Try wrapping in a function
            wrapped = "def _extracted():\n" + textwrap.indent(buggy_code, "    ")
            if try_parse(wrapped):
                buggy_code = wrapped
                bug_line_numbers = [n + 1 for n in bug_line_numbers]
            else:
                # Try wrapped + pass
                wrapped_pass = wrapped.rstrip() + "\n        pass\n"
                if try_parse(wrapped_pass):
                    buggy_code = wrapped_pass
                    bug_line_numbers = [n + 1 for n in bug_line_numbers]
                else:
                    # Strip trailing incomplete lines and retry
                    lines_list = buggy_code.split("\n")
                    while lines_list and not try_parse("\n".join(lines_list)):
                        removed = lines_list.pop()
                        # Adjust bug_line_numbers
                        if len(lines_list) + 1 in bug_line_numbers:
                            bug_line_numbers = [n for n in bug_line_numbers if n <= len(lines_list)]
                    buggy_code = "\n".join(lines_list) if lines_list else buggy_code

    return current_file, buggy_code, bug_line_numbers


# ================================================================
# Evaluation
# ================================================================

LINE_TOLERANCE = 3  # +/- 3 lines for matching (broader for real-world code)


def evaluate_case(case: BugsInPyCase, llm_client=None) -> dict:
    """Run framework on one BugsInPy case."""
    start = time.time()

    try:
        report = review_source(case.buggy_code, f"bugsinpy_{case.id}.py",
                               llm_client=llm_client)
    except Exception as e:
        logger.warning(f"Error on {case.id}: {e}")
        return {
            "id": case.id, "tp": 0, "fp": 0, "fn": len(case.bug_lines),
            "tn": 0, "time": time.time() - start, "error": str(e),
        }

    elapsed = time.time() - start
    detected_lines = set(f.location.line for f in report.findings)

    # Match with tolerance
    tp = 0
    matched = set()
    for bug_line in case.bug_lines:
        for det_line in detected_lines:
            if abs(det_line - bug_line) <= LINE_TOLERANCE:
                tp += 1
                matched.add(det_line)
                break

    fn = len(case.bug_lines) - tp
    fp = len(detected_lines - matched)  # detections not near any bug line

    return {
        "id": case.id,
        "project": case.project,
        "category": case.category,
        "tp": tp, "fp": fp, "fn": fn, "tn": 0,
        "detected": sorted(detected_lines),
        "expected": case.bug_lines,
        "time": elapsed,
        "loc": case.buggy_code.count("\n") + 1,
    }


def run_evaluation(cases: list[BugsInPyCase], llm_client=None,
                   verbose=False) -> dict:
    """Run evaluation on all cases and compute aggregate metrics."""
    results = []
    total_tp = total_fp = total_fn = total_tn = 0
    per_cat = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
    per_project = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    llm_calls = 0

    print(f"\n{'='*70}")
    print(f"  BUGSINPY EVALUATION ({len(cases)} cases)")
    print(f"{'='*70}")

    for i, case in enumerate(cases, 1):
        result = evaluate_case(case, llm_client)
        results.append(result)

        tp, fp, fn = result["tp"], result["fp"], result["fn"]
        total_tp += tp
        total_fp += fp
        total_fn += fn

        cat = case.category
        per_cat[cat]["tp"] += tp
        per_cat[cat]["fp"] += fp
        per_cat[cat]["fn"] += fn

        per_project[case.project]["tp"] += tp
        per_project[case.project]["fp"] += fp
        per_project[case.project]["fn"] += fn

        status = "PASS" if (tp > 0 or (tp == 0 and fn == 0)) and fp == 0 else "FAIL"

        if verbose:
            print(f"  [{i:3d}/{len(cases)}] {case.id:40s} {status}  "
                  f"TP={tp} FP={fp} FN={fn}  ({result['loc']} LOC, {result['time']:.1f}s)")

    # Compute metrics
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    passed = sum(1 for r in results if r["tp"] > 0 or (r["tp"] == 0 and r["fn"] == 0 and r["fp"] == 0))
    failed = len(results) - passed

    print(f"\n  {len(cases)} cases | {passed} passed | {failed} failed")
    print(f"  {'='*50}")
    print(f"  | {'Metric':<12s} | {'Score':>8s} |")
    print(f"  |{'-'*14}|{'-'*10}|")
    print(f"  | {'Precision':<12s} | {precision:>7.1%} |")
    print(f"  | {'Recall':<12s} | {recall:>7.1%} |")
    print(f"  | {'F1 Score':<12s} | {f1:>7.1%} |")
    print(f"  | {'TP':<12s} | {total_tp:>8d} |")
    print(f"  | {'FP':<12s} | {total_fp:>8d} |")
    print(f"  | {'FN':<12s} | {total_fn:>8d} |")
    print(f"  {'='*50}")

    # Per-category
    print(f"\n  Per-Category Breakdown:")
    print(f"  {'-'*66}")
    print(f"  {'Category':<25s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s}  (TP/FP/FN)")
    print(f"  {'-'*66}")
    for cat in sorted(per_cat.keys()):
        m = per_cat[cat]
        p = m["tp"] / (m["tp"] + m["fp"]) if (m["tp"] + m["fp"]) > 0 else 0
        r = m["tp"] / (m["tp"] + m["fn"]) if (m["tp"] + m["fn"]) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0
        print(f"  {cat:<25s} {p:>5.1%} {r:>5.1%} {f:>5.1%}  ({m['tp']}/{m['fp']}/{m['fn']})")
    print(f"  {'-'*66}")

    # Per-project
    print(f"\n  Per-Project Breakdown:")
    print(f"  {'-'*50}")
    for proj in sorted(per_project.keys()):
        m = per_project[proj]
        total = m["tp"] + m["fn"]
        r = m["tp"] / total if total > 0 else 0
        print(f"  {proj:<20s} {m['tp']}/{total} bugs found ({r:.0%})")
    print(f"  {'-'*50}")

    return {
        "precision": precision, "recall": recall, "f1": f1,
        "tp": total_tp, "fp": total_fp, "fn": total_fn,
        "per_category": dict(per_cat),
        "per_project": dict(per_project),
        "results": results,
    }


# ================================================================
# Main
# ================================================================

def main():
    parser = argparse.ArgumentParser(description="BugsInPy Evaluation")
    parser.add_argument("--bugsinpy-dir", default="bugsinpy_data",
                        help="Path to cloned BugsInPy repo")
    parser.add_argument("--project", default=None,
                        help="Filter to a single project (e.g., pandas)")
    parser.add_argument("--max-per-project", type=int, default=50,
                        help="Max bugs per project")
    parser.add_argument("--use-llm", action="store_true",
                        help="Use GPT-4 for review (requires OPENAI_API_KEY)")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--stats", action="store_true",
                        help="Show dataset stats only, don't evaluate")
    parser.add_argument("--output", default=None,
                        help="Save results to JSON file")
    args = parser.parse_args()

    # Extract cases
    print(f"\nExtracting bugs from BugsInPy ({args.bugsinpy_dir})...")
    cases = extract_bugs(
        args.bugsinpy_dir,
        project_filter=args.project,
        max_per_project=args.max_per_project,
    )

    if not cases:
        print("No cases extracted. Make sure BugsInPy is cloned:")
        print(f"  git clone https://github.com/soarsmu/BugsInPy.git {args.bugsinpy_dir}")
        return

    # Show stats
    cat_counts = defaultdict(int)
    proj_counts = defaultdict(int)
    for c in cases:
        cat_counts[c.category] += 1
        proj_counts[c.project] += 1

    print(f"\n  Extracted {len(cases)} cases:")
    print(f"  By category: {dict(cat_counts)}")
    print(f"  By project:  {dict(proj_counts)}")

    if args.stats:
        return

    # Setup LLM
    llm_client = None
    if args.use_llm:
        try:
            from openai import OpenAI
            llm_client = OpenAI()
            config.use_llm = True
            print(f"  Using GPT-4 for review")
        except ImportError:
            print("  [!] openai not installed, using simulation mode")

    # Run evaluation
    metrics = run_evaluation(cases, llm_client=llm_client, verbose=args.verbose)

    # Save results
    if args.output:
        with open(args.output, "w") as f:
            json.dump(metrics, f, indent=2, default=str)
        print(f"\n  Results saved to {args.output}")


if __name__ == "__main__":
    main()
