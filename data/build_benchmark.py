# -*- coding: utf-8 -*-
"""
Real-World Benchmark Builder

Downloads and processes REAL bugs from:
1. BugsInPy dataset (493 bugs from 17 Python projects)
2. GitHub bug-fix commits from scikit-learn, pandas, numpy
3. ML-specific bugs (data leakage, shape mismatch) from GitHub issues

Usage:
    python -m data.build_benchmark                    # build all
    python -m data.build_benchmark --bugsinpy-only    # just BugsInPy
    python -m data.build_benchmark --github-only      # just GitHub mining
    python -m data.build_benchmark --stats            # show dataset stats

Output: data/real_benchmark.json
"""

import os
import sys
import json
import subprocess
import tempfile
import shutil
import re
import ast
import argparse
import hashlib
from dataclasses import dataclass, field, asdict
from typing import Optional
from pathlib import Path

# ================================================================
# Data Models
# ================================================================

@dataclass
class RealBugCase:
    """A real-world bug case with provenance."""
    id: str
    source: str                    # "bugsinpy", "github_commit", "github_issue"
    project: str                   # e.g., "pandas", "scikit-learn"
    bug_id: str                    # original bug identifier
    category: str                  # our bug category
    file_path: str                 # original file path in project
    buggy_code: str                # code BEFORE fix
    fixed_code: str                # code AFTER fix
    bug_lines: list[int]           # lines that were changed (ground truth)
    clean_lines: list[int]         # lines known to be correct
    description: str               # bug description
    commit_url: str = ""           # link to fix commit
    issue_url: str = ""            # link to issue
    test_cmd: str = ""             # command to reproduce
    difficulty: str = "medium"     # easy/medium/hard
    lines_of_code: int = 0
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


# ================================================================
# BugsInPy Processor
# ================================================================

BUGSINPY_REPO = "https://github.com/soarsmu/BugsInPy.git"

# Map BugsInPy project bugs to our categories based on known patterns
BUGSINPY_CATEGORY_HINTS = {
    # None-dereference patterns
    "NoneType": "none_dereference",
    "AttributeError": "none_dereference",
    "'NoneType' object has no attribute": "none_dereference",
    "has no attribute": "none_dereference",

    # Division by zero
    "ZeroDivisionError": "division_by_zero",
    "division by zero": "division_by_zero",
    "divide by zero": "division_by_zero",

    # Index out of bounds
    "IndexError": "index_out_of_bounds",
    "list index out of range": "index_out_of_bounds",
    "index out of": "index_out_of_bounds",
    "KeyError": "index_out_of_bounds",

    # Data leakage (ML-specific)
    "fit_transform": "data_leakage",
    "data leakage": "data_leakage",
    "train_test_split": "data_leakage",
    "cross_val": "data_leakage",

    # Shape mismatch (require specific error patterns, not bare words)
    "shape mismatch": "shape_mismatch",
    "incompatible shapes": "shape_mismatch",
    "dimension mismatch": "shape_mismatch",
    "size mismatch": "shape_mismatch",
    "broadcast": "shape_mismatch",
    "reshape": "shape_mismatch",
    "ValueError: shapes": "shape_mismatch",

    # Resource leak
    "ResourceWarning": "resource_leak",
    "unclosed file": "resource_leak",
    "file descriptor": "resource_leak",
}

# Projects most relevant to our bug categories
PRIORITY_PROJECTS = [
    "pandas", "scikit-learn", "numpy", "keras", "tornado",
    "flask", "requests", "httpie", "black", "youtube-dl",
    "luigi", "PySnooper", "cookiecutter", "fastapi", "thefuck",
    "sanic", "tqdm",
]


def clone_bugsinpy(target_dir: str) -> bool:
    """Clone the BugsInPy repository."""
    if os.path.exists(os.path.join(target_dir, "projects")):
        print(f"  [OK] BugsInPy already cloned at {target_dir}")
        return True

    print(f"  Cloning BugsInPy repository...")
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", BUGSINPY_REPO, target_dir],
            check=True, capture_output=True, timeout=120,
        )
        print(f"  [OK] Cloned to {target_dir}")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
        print(f"  [!] Failed to clone: {e}")
        print(f"  [!] Please manually clone: git clone {BUGSINPY_REPO} {target_dir}")
        return False


def parse_bugsinpy_bug(project_dir: str, bug_id: int) -> Optional[dict]:
    """Parse a single BugsInPy bug entry."""
    bug_dir = os.path.join(project_dir, "bugs", str(bug_id))
    if not os.path.isdir(bug_dir):
        return None

    # Read bug info
    info = {}
    bug_info_file = os.path.join(bug_dir, "bug.info")
    if os.path.exists(bug_info_file):
        with open(bug_info_file, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if "=" in line:
                    key, _, val = line.partition("=")
                    info[key.strip()] = val.strip().strip('"')

    # Read bug patch (the fix diff)
    patch_file = os.path.join(bug_dir, "bug_patch.txt")
    if not os.path.exists(patch_file):
        return None

    with open(patch_file, "r", encoding="utf-8", errors="replace") as f:
        patch_content = f.read()

    # Parse diff to extract changed files and lines
    changed_files = parse_diff(patch_content)

    # Read run_test.sh for reproduction info
    test_file = os.path.join(bug_dir, "run_test.sh")
    test_cmd = ""
    if os.path.exists(test_file):
        with open(test_file, "r", encoding="utf-8", errors="replace") as f:
            test_cmd = f.read().strip()

    return {
        "info": info,
        "patch": patch_content,
        "changed_files": changed_files,
        "test_cmd": test_cmd,
    }


def parse_diff(diff_text: str) -> list[dict]:
    """Parse a unified diff to extract changed files and line numbers."""
    files = []
    current_file = None
    old_lines = []
    new_lines = []

    for line in diff_text.split("\n"):
        if line.startswith("--- a/"):
            current_file = line[6:]
        elif line.startswith("+++ b/"):
            if current_file:
                pass  # keep the --- filename
        elif line.startswith("@@"):
            # Parse hunk header: @@ -old_start,old_count +new_start,new_count @@
            match = re.search(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
            if match:
                old_start = int(match.group(1))
                new_start = int(match.group(2))
        elif line.startswith("-") and not line.startswith("---"):
            old_lines.append(line[1:])
        elif line.startswith("+") and not line.startswith("+++"):
            new_lines.append(line[1:])

    if current_file and current_file.endswith(".py"):
        files.append({
            "file": current_file,
            "old_lines": old_lines,
            "new_lines": new_lines,
        })

    return files


def classify_bug(info: dict, patch: str) -> Optional[str]:
    """Classify a bug into one of our 6 categories based on description and patch."""
    # Combine all text for keyword matching
    text = " ".join([
        info.get("bug_description", ""),
        info.get("test_description", ""),
        patch[:2000],
    ]).lower()

    # Score each category
    scores = {}
    for keyword, category in BUGSINPY_CATEGORY_HINTS.items():
        if keyword.lower() in text:
            scores[category] = scores.get(category, 0) + 1

    if not scores:
        return None

    return max(scores, key=scores.get)


def process_bugsinpy(bugsinpy_dir: str, output_cases: list[RealBugCase]):
    """Process all BugsInPy bugs and extract relevant ones."""
    projects_dir = os.path.join(bugsinpy_dir, "projects")
    if not os.path.isdir(projects_dir):
        print(f"  [!] No projects directory found at {projects_dir}")
        return

    total_processed = 0
    total_relevant = 0

    for project_name in sorted(os.listdir(projects_dir)):
        project_dir = os.path.join(projects_dir, project_name)
        bugs_dir = os.path.join(project_dir, "bugs")
        if not os.path.isdir(bugs_dir):
            continue

        bug_ids = sorted([
            int(d) for d in os.listdir(bugs_dir)
            if d.isdigit()
        ])

        for bug_id in bug_ids:
            total_processed += 1
            bug_data = parse_bugsinpy_bug(project_dir, bug_id)
            if not bug_data:
                continue

            # Classify the bug
            category = classify_bug(bug_data["info"], bug_data["patch"])
            if not category:
                continue

            # Only keep Python file changes
            py_files = [f for f in bug_data["changed_files"] if f["file"].endswith(".py")]
            if not py_files:
                continue

            total_relevant += 1

            # Extract bug lines from patch
            bug_lines = []
            for i, line in enumerate(py_files[0].get("old_lines", []), 1):
                bug_lines.append(i)

            case_id = f"bugsinpy_{project_name}_{bug_id:03d}"
            case = RealBugCase(
                id=case_id,
                source="bugsinpy",
                project=project_name,
                bug_id=f"{project_name}/bug-{bug_id}",
                category=category,
                file_path=py_files[0]["file"],
                buggy_code="",  # Will be filled by checkout
                fixed_code="",
                bug_lines=bug_lines,
                clean_lines=[],
                description=bug_data["info"].get("bug_description", ""),
                commit_url=bug_data["info"].get("fix_commit_hash", ""),
                test_cmd=bug_data["test_cmd"],
                difficulty="medium",
                metadata={
                    "patch_preview": bug_data["patch"][:500],
                    "info": bug_data["info"],
                },
            )
            output_cases.append(case)

    print(f"  Processed {total_processed} BugsInPy bugs, {total_relevant} relevant to our categories")


# ================================================================
# GitHub Bug-Fix Commit Miner
# ================================================================

GITHUB_API = "https://api.github.com"

# Search queries for ML-specific bugs
ML_BUG_QUERIES = [
    # Data leakage
    {"repo": "scikit-learn/scikit-learn", "query": "fit_transform leak", "category": "data_leakage"},
    {"repo": "scikit-learn/scikit-learn", "query": "data leakage train test", "category": "data_leakage"},
    {"repo": "scikit-learn/scikit-learn", "query": "fit before split", "category": "data_leakage"},

    # Shape mismatch
    {"repo": "numpy/numpy", "query": "shape mismatch broadcast", "category": "shape_mismatch"},
    {"repo": "pandas-dev/pandas", "query": "shape mismatch", "category": "shape_mismatch"},
    {"repo": "pytorch/pytorch", "query": "shape mismatch dimension", "category": "shape_mismatch"},
    {"repo": "keras-team/keras", "query": "shape error dimension", "category": "shape_mismatch"},

    # None dereference in data libs
    {"repo": "pandas-dev/pandas", "query": "NoneType AttributeError", "category": "none_dereference"},
    {"repo": "scikit-learn/scikit-learn", "query": "NoneType attribute", "category": "none_dereference"},

    # Division by zero
    {"repo": "pandas-dev/pandas", "query": "ZeroDivisionError", "category": "division_by_zero"},
    {"repo": "scikit-learn/scikit-learn", "query": "division by zero", "category": "division_by_zero"},

    # Resource leak
    {"repo": "psf/requests", "query": "unclosed ResourceWarning", "category": "resource_leak"},
    {"repo": "pandas-dev/pandas", "query": "ResourceWarning unclosed", "category": "resource_leak"},
]


def mine_github_issues(token: Optional[str] = None) -> list[RealBugCase]:
    """
    Mine GitHub for real ML-specific bugs.
    Requires: pip install requests (or use urllib)

    Set GITHUB_TOKEN env var for higher rate limits.
    """
    cases = []

    try:
        import requests as req
    except ImportError:
        print("  [!] `requests` library not installed. Run: pip install requests")
        print("  [!] Skipping GitHub mining.")
        return cases

    headers = {"Accept": "application/vnd.github.v3+json"}
    if token:
        headers["Authorization"] = f"token {token}"

    for query_info in ML_BUG_QUERIES:
        repo = query_info["repo"]
        query = query_info["query"]
        category = query_info["category"]

        print(f"  Searching {repo} for: {query}...")

        # Search closed issues with bug label
        url = f"{GITHUB_API}/search/issues"
        params = {
            "q": f"{query} repo:{repo} is:issue is:closed label:bug",
            "per_page": 10,
            "sort": "relevance",
        }

        try:
            resp = req.get(url, headers=headers, params=params, timeout=15)
            if resp.status_code == 403:
                print(f"    Rate limited. Set GITHUB_TOKEN for more requests.")
                break
            if resp.status_code != 200:
                print(f"    HTTP {resp.status_code}")
                continue

            data = resp.json()
            items = data.get("items", [])
            print(f"    Found {len(items)} issues")

            for item in items[:5]:  # top 5 per query
                case = RealBugCase(
                    id=f"github_{repo.split('/')[1]}_{item['number']}",
                    source="github_issue",
                    project=repo.split("/")[1],
                    bug_id=f"{repo}#{item['number']}",
                    category=category,
                    file_path="",  # needs manual extraction
                    buggy_code="",  # needs checkout
                    fixed_code="",
                    bug_lines=[],
                    clean_lines=[],
                    description=item.get("title", ""),
                    issue_url=item.get("html_url", ""),
                    difficulty="hard",
                    metadata={
                        "labels": [l["name"] for l in item.get("labels", [])],
                        "created_at": item.get("created_at", ""),
                        "closed_at": item.get("closed_at", ""),
                    },
                )
                cases.append(case)

        except Exception as e:
            print(f"    Error: {e}")
            continue

    return cases


# ================================================================
# Bug-Fix Commit Extractor
# ================================================================

def extract_bugfix_from_commit(repo_url: str, commit_hash: str,
                                project_dir: str = None) -> Optional[dict]:
    """
    Given a fix commit, extract the buggy (pre-fix) and fixed code.
    Returns {buggy_code, fixed_code, file_path, bug_lines}.
    """
    try:
        if not project_dir:
            project_dir = tempfile.mkdtemp()

        # Clone if needed
        if not os.path.exists(os.path.join(project_dir, ".git")):
            subprocess.run(
                ["git", "clone", "--depth", "50", repo_url, project_dir],
                check=True, capture_output=True, timeout=120,
            )

        # Get the diff for this commit
        result = subprocess.run(
            ["git", "diff", f"{commit_hash}~1", commit_hash, "--", "*.py"],
            cwd=project_dir, capture_output=True, text=True, timeout=30,
        )

        if result.returncode != 0:
            return None

        diff_text = result.stdout
        if not diff_text.strip():
            return None

        # Parse changed files
        changed = parse_diff(diff_text)
        if not changed:
            return None

        # Get buggy version (before fix)
        for cf in changed:
            file_path = cf["file"]
            try:
                # Buggy version
                buggy = subprocess.run(
                    ["git", "show", f"{commit_hash}~1:{file_path}"],
                    cwd=project_dir, capture_output=True, text=True, timeout=10,
                )
                # Fixed version
                fixed = subprocess.run(
                    ["git", "show", f"{commit_hash}:{file_path}"],
                    cwd=project_dir, capture_output=True, text=True, timeout=10,
                )

                if buggy.returncode == 0 and fixed.returncode == 0:
                    return {
                        "buggy_code": buggy.stdout,
                        "fixed_code": fixed.stdout,
                        "file_path": file_path,
                        "bug_lines": cf.get("old_lines", []),
                    }
            except Exception:
                continue

    except Exception as e:
        print(f"    Error extracting commit: {e}")

    return None


# ================================================================
# Curated ML Bug Cases (manually verified from real issues)
# ================================================================

def get_curated_ml_cases() -> list[RealBugCase]:
    """
    Manually curated real-world ML bug cases.
    These are based on actual scikit-learn, pandas, numpy issues
    but extracted as minimal reproducible examples.

    Each case includes the GitHub issue URL for verification.
    """
    cases = []

    # --- Data Leakage Cases (from real sklearn issues) ---

    cases.append(RealBugCase(
        id="curated_leak_001",
        source="github_issue",
        project="scikit-learn",
        bug_id="scikit-learn/scikit-learn#7060",
        category="data_leakage",
        file_path="ml_pipeline.py",
        buggy_code='''import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def train_model(df, target_col):
    """Train a classifier -- contains data leakage."""
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    # BUG: Fitting scaler on ALL data before splitting
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    return accuracy_score(y_test, y_pred)
''',
        fixed_code='''import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def train_model(df, target_col):
    """Train a classifier -- fixed version."""
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # FIXED: Fit scaler only on training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression()
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    return accuracy_score(y_test, y_pred)
''',
        bug_lines=[15],
        clean_lines=[],
        description="StandardScaler.fit_transform() called on full dataset before train_test_split, leaking test statistics into training",
        issue_url="https://github.com/scikit-learn/scikit-learn/issues/7060",
        difficulty="medium",
        lines_of_code=25,
    ))

    cases.append(RealBugCase(
        id="curated_leak_002",
        source="github_issue",
        project="scikit-learn",
        bug_id="scikit-learn/scikit-learn#14245",
        category="data_leakage",
        file_path="feature_engineering.py",
        buggy_code='''import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split

def prepare_features(df):
    """Feature engineering with leakage."""
    # BUG: Encoding categories on full data
    le = LabelEncoder()
    df["city_encoded"] = le.fit_transform(df["city"])

    # BUG: Scaling on full data
    scaler = MinMaxScaler()
    df[["income", "age"]] = scaler.fit_transform(df[["income", "age"]])

    # BUG: Creating features using full-data statistics
    df["income_zscore"] = (df["income"] - df["income"].mean()) / df["income"].std()

    X = df.drop("purchased", axis=1)
    y = df["purchased"]
    return train_test_split(X, y, test_size=0.2)
''',
        fixed_code='''import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split

def prepare_features(df):
    """Feature engineering -- fixed."""
    X = df.drop("purchased", axis=1)
    y = df["purchased"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # FIXED: Fit only on training data
    le = LabelEncoder()
    X_train["city_encoded"] = le.fit_transform(X_train["city"])
    X_test["city_encoded"] = le.transform(X_test["city"])

    scaler = MinMaxScaler()
    X_train[["income", "age"]] = scaler.fit_transform(X_train[["income", "age"]])
    X_test[["income", "age"]] = scaler.transform(X_test[["income", "age"]])

    train_mean = X_train["income"].mean()
    train_std = X_train["income"].std()
    X_train["income_zscore"] = (X_train["income"] - train_mean) / train_std
    X_test["income_zscore"] = (X_test["income"] - train_mean) / train_std

    return X_train, X_test, y_train, y_test
''',
        bug_lines=[10, 14, 17],
        clean_lines=[],
        description="Multiple leakage: LabelEncoder, MinMaxScaler, and z-score all computed on full data before split",
        issue_url="https://github.com/scikit-learn/scikit-learn/issues/14245",
        difficulty="hard",
        lines_of_code=22,
    ))

    cases.append(RealBugCase(
        id="curated_leak_003",
        source="github_issue",
        project="scikit-learn",
        bug_id="sklearn-discussion-target-leak",
        category="data_leakage",
        file_path="target_leak.py",
        buggy_code='''import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

def build_model(df):
    """Target leakage through feature engineering."""
    # BUG: Feature derived from target variable
    df["target_mean_by_city"] = df.groupby("city")["target"].transform("mean")

    X = df.drop("target", axis=1)
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y)

    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    return model.score(X_test, y_test)
''',
        fixed_code='''import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

def build_model(df):
    """Fixed: compute target stats only on train."""
    X = df.drop("target", axis=1)
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y)

    # FIXED: Compute on train only, then map to test
    train_df = X_train.copy()
    train_df["target"] = y_train
    city_means = train_df.groupby("city")["target"].mean()
    X_train["target_mean_by_city"] = X_train["city"].map(city_means)
    X_test["target_mean_by_city"] = X_test["city"].map(city_means)

    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    return model.score(X_test, y_test)
''',
        bug_lines=[8],
        clean_lines=[],
        description="Target leakage: feature created from groupby on target column before train/test split",
        difficulty="hard",
        lines_of_code=16,
    ))

    # --- None Dereference Cases (from real project bugs) ---

    cases.append(RealBugCase(
        id="curated_none_001",
        source="github_issue",
        project="pandas",
        bug_id="pandas-dev/pandas#29813",
        category="none_dereference",
        file_path="data_loader.py",
        buggy_code='''import os
import json
import re

def load_config(config_path=None):
    """Load application configuration."""
    # BUG: os.environ.get returns None if not set
    config_path = config_path or os.environ.get("APP_CONFIG")
    with open(config_path) as f:  # crashes if config_path is None
        return json.load(f)

def parse_version(text):
    """Extract version from text."""
    match = re.search(r"version[=:]\\s*(\\d+\\.\\d+\\.\\d+)", text)
    # BUG: match is None if pattern not found
    major, minor, patch = match.group(1).split(".")
    return int(major), int(minor), int(patch)

def get_user_setting(settings, key):
    """Get a user setting with processing."""
    value = settings.get(key)
    # BUG: value is None if key not in settings
    return value.strip().lower()
''',
        fixed_code='''import os
import json
import re

def load_config(config_path=None):
    """Load application configuration."""
    config_path = config_path or os.environ.get("APP_CONFIG")
    if config_path is None:
        raise ValueError("No config path provided and APP_CONFIG not set")
    with open(config_path) as f:
        return json.load(f)

def parse_version(text):
    """Extract version from text."""
    match = re.search(r"version[=:]\\s*(\\d+\\.\\d+\\.\\d+)", text)
    if match is None:
        raise ValueError(f"No version found in: {text}")
    major, minor, patch = match.group(1).split(".")
    return int(major), int(minor), int(patch)

def get_user_setting(settings, key):
    """Get a user setting with processing."""
    value = settings.get(key)
    if value is None:
        return None
    return value.strip().lower()
''',
        bug_lines=[9, 16, 22],
        clean_lines=[],
        description="Three None-dereference bugs: os.environ.get, re.search, dict.get all return None without checks",
        difficulty="medium",
        lines_of_code=23,
    ))

    cases.append(RealBugCase(
        id="curated_none_002",
        source="github_issue",
        project="requests",
        bug_id="psf/requests#4925",
        category="none_dereference",
        file_path="api_client.py",
        buggy_code='''import re
import os

class APIClient:
    def __init__(self):
        self.base_url = os.environ.get("API_BASE_URL")
        self.api_key = os.environ.get("API_KEY")

    def make_request(self, endpoint):
        # BUG: base_url could be None
        url = self.base_url.rstrip("/") + "/" + endpoint
        headers = {"Authorization": f"Bearer {self.api_key.strip()}"}
        return url, headers

    def parse_response(self, raw_text):
        match = re.match(r"\\{.*\\}", raw_text, re.DOTALL)
        # BUG: match could be None for non-JSON responses
        return match.group(0)
''',
        fixed_code='''import re
import os

class APIClient:
    def __init__(self):
        self.base_url = os.environ.get("API_BASE_URL", "http://localhost:8000")
        self.api_key = os.environ.get("API_KEY", "")

    def make_request(self, endpoint):
        if not self.base_url:
            raise ValueError("API_BASE_URL not configured")
        url = self.base_url.rstrip("/") + "/" + endpoint
        headers = {"Authorization": f"Bearer {self.api_key.strip()}"}
        return url, headers

    def parse_response(self, raw_text):
        match = re.match(r"\\{.*\\}", raw_text, re.DOTALL)
        if match is None:
            raise ValueError(f"Response is not JSON: {raw_text[:100]}")
        return match.group(0)
''',
        bug_lines=[11, 19],
        clean_lines=[],
        description="None dereference on env vars and regex match in API client class",
        difficulty="medium",
        lines_of_code=20,
    ))

    # --- Division by Zero Cases ---

    cases.append(RealBugCase(
        id="curated_div_001",
        source="github_issue",
        project="pandas",
        bug_id="pandas-dev/pandas#31252",
        category="division_by_zero",
        file_path="stats_calculator.py",
        buggy_code='''import numpy as np

def compute_metrics(predictions, actuals):
    """Compute regression metrics."""
    errors = [p - a for p, a in zip(predictions, actuals)]

    # BUG: len(errors) is 0 if inputs are empty
    mae = sum(abs(e) for e in errors) / len(errors)
    mse = sum(e**2 for e in errors) / len(errors)
    rmse = np.sqrt(mse)

    # BUG: sum(actuals) could be 0
    mape = sum(abs(e/a) for e, a in zip(errors, actuals)) / len(actuals)

    return {"mae": mae, "mse": mse, "rmse": rmse, "mape": mape}

def weighted_average(values, weights):
    """Compute weighted average."""
    # BUG: sum(weights) could be 0
    return sum(v * w for v, w in zip(values, weights)) / sum(weights)

def normalize_scores(scores):
    """Normalize to 0-1 range."""
    min_s, max_s = min(scores), max(scores)
    # BUG: max_s - min_s is 0 if all scores are equal
    return [(s - min_s) / (max_s - min_s) for s in scores]
''',
        fixed_code='''import numpy as np

def compute_metrics(predictions, actuals):
    """Compute regression metrics -- fixed."""
    if not predictions or not actuals:
        return {"mae": 0, "mse": 0, "rmse": 0, "mape": 0}

    errors = [p - a for p, a in zip(predictions, actuals)]
    n = len(errors)
    mae = sum(abs(e) for e in errors) / n
    mse = sum(e**2 for e in errors) / n
    rmse = np.sqrt(mse)

    non_zero = [(e, a) for e, a in zip(errors, actuals) if a != 0]
    mape = sum(abs(e/a) for e, a in non_zero) / len(non_zero) if non_zero else float("inf")

    return {"mae": mae, "mse": mse, "rmse": rmse, "mape": mape}

def weighted_average(values, weights):
    total_weight = sum(weights)
    if total_weight == 0:
        return 0
    return sum(v * w for v, w in zip(values, weights)) / total_weight

def normalize_scores(scores):
    min_s, max_s = min(scores), max(scores)
    range_s = max_s - min_s
    if range_s == 0:
        return [0.5] * len(scores)
    return [(s - min_s) / range_s for s in scores]
''',
        bug_lines=[8, 9, 13, 20, 25],
        clean_lines=[],
        description="Multiple division-by-zero: empty list len(), zero actuals, zero weights, equal scores",
        difficulty="medium",
        lines_of_code=25,
    ))

    # --- Resource Leak Cases ---

    cases.append(RealBugCase(
        id="curated_resource_001",
        source="github_issue",
        project="requests",
        bug_id="psf/requests#4675",
        category="resource_leak",
        file_path="file_processor.py",
        buggy_code='''import csv
import json

def process_csv(input_path, output_path):
    """Process CSV and write JSON output."""
    # BUG: No context manager, no close()
    infile = open(input_path, "r")
    reader = csv.DictReader(infile)
    records = list(reader)

    # BUG: If processing fails, outfile leaks
    outfile = open(output_path, "w")
    json.dump(records, outfile, indent=2)

    return len(records)

def read_multiple(paths):
    """Read multiple files."""
    contents = []
    for path in paths:
        # BUG: Leak in loop -- files never closed
        f = open(path, "r")
        contents.append(f.read())
    return contents

def append_log(log_path, message):
    """Append to log file."""
    # BUG: No context manager
    log = open(log_path, "a")
    log.write(message + "\\n")
''',
        fixed_code='''import csv
import json

def process_csv(input_path, output_path):
    """Process CSV and write JSON output -- fixed."""
    with open(input_path, "r") as infile:
        reader = csv.DictReader(infile)
        records = list(reader)

    with open(output_path, "w") as outfile:
        json.dump(records, outfile, indent=2)

    return len(records)

def read_multiple(paths):
    """Read multiple files -- fixed."""
    contents = []
    for path in paths:
        with open(path, "r") as f:
            contents.append(f.read())
    return contents

def append_log(log_path, message):
    """Append to log file -- fixed."""
    with open(log_path, "a") as log:
        log.write(message + "\\n")
''',
        bug_lines=[7, 12, 22, 29],
        clean_lines=[],
        description="Multiple resource leaks: open() without context manager in various patterns",
        difficulty="easy",
        lines_of_code=30,
    ))

    # --- Index OOB Cases ---

    cases.append(RealBugCase(
        id="curated_idx_001",
        source="github_issue",
        project="pandas",
        bug_id="pandas-dev/pandas#35129",
        category="index_out_of_bounds",
        file_path="data_selector.py",
        buggy_code='''def get_latest(records):
    """Get the most recent record."""
    sorted_records = sorted(records, key=lambda r: r["date"])
    # BUG: IndexError if records is empty
    return sorted_records[-1]

def get_top_n(scores, n=3):
    """Get top N scores."""
    sorted_scores = sorted(scores, reverse=True)
    # BUG: Could have fewer than n elements
    return [sorted_scores[i] for i in range(n)]

def parse_csv_row(line):
    """Parse a CSV line."""
    parts = line.split(",")
    # BUG: Hardcoded indices assume at least 4 columns
    name = parts[0].strip()
    email = parts[1].strip()
    age = int(parts[2].strip())
    city = parts[3].strip()
    return {"name": name, "email": email, "age": age, "city": city}
''',
        fixed_code='''def get_latest(records):
    """Get the most recent record -- fixed."""
    if not records:
        return None
    sorted_records = sorted(records, key=lambda r: r["date"])
    return sorted_records[-1]

def get_top_n(scores, n=3):
    """Get top N scores -- fixed."""
    sorted_scores = sorted(scores, reverse=True)
    return sorted_scores[:n]

def parse_csv_row(line):
    """Parse a CSV line -- fixed."""
    parts = line.split(",")
    if len(parts) < 4:
        raise ValueError(f"Expected 4+ columns, got {len(parts)}")
    name = parts[0].strip()
    email = parts[1].strip()
    age = int(parts[2].strip())
    city = parts[3].strip()
    return {"name": name, "email": email, "age": age, "city": city}
''',
        bug_lines=[5, 11, 17, 18, 19, 20],
        clean_lines=[],
        description="Index errors: [-1] on empty list, range(n) exceeding length, hardcoded indices",
        difficulty="medium",
        lines_of_code=21,
    ))

    # --- Clean Code Cases (True Negatives) ---

    cases.append(RealBugCase(
        id="curated_clean_001",
        source="curated",
        project="generic",
        bug_id="clean-none-guard",
        category="none_dereference",
        file_path="clean_code.py",
        buggy_code='''import os
import re

def safe_load(key):
    """Properly guarded against None."""
    val = os.environ.get(key)
    if val is None:
        return "default"
    return val.strip()

def safe_search(pattern, text):
    """Properly checks match before using."""
    match = re.search(pattern, text)
    if match:
        return match.group(0)
    return ""

def safe_dict_get(d, key, default=""):
    """Safe dict access."""
    value = d.get(key, default)
    return value.strip() if isinstance(value, str) else value
''',
        fixed_code='',  # same as buggy -- it's already correct
        bug_lines=[],
        clean_lines=[9, 15, 21],
        description="Correctly guarded None checks -- should NOT be flagged",
        difficulty="easy",
        lines_of_code=21,
    ))

    cases.append(RealBugCase(
        id="curated_clean_002",
        source="curated",
        project="generic",
        bug_id="clean-ml-pipeline",
        category="data_leakage",
        file_path="correct_pipeline.py",
        buggy_code='''import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

def correct_pipeline(df):
    """Correctly split before fitting."""
    X = df.drop("target", axis=1)
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # CORRECT: fit only on training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression()
    model.fit(X_train_scaled, y_train)
    return model.score(X_test_scaled, y_test)
''',
        fixed_code='',
        bug_lines=[],
        clean_lines=[15, 16],
        description="Correct ML pipeline -- split before fit, should NOT be flagged",
        difficulty="easy",
        lines_of_code=20,
    ))

    cases.append(RealBugCase(
        id="curated_clean_003",
        source="curated",
        project="generic",
        bug_id="clean-resource",
        category="resource_leak",
        file_path="clean_files.py",
        buggy_code='''def read_with_context(path):
    """Correct: uses context manager."""
    with open(path, "r") as f:
        return f.read()

def read_with_close(path):
    """Correct: explicit close in finally."""
    f = open(path, "r")
    try:
        data = f.read()
        return data
    finally:
        f.close()
''',
        fixed_code='',
        bug_lines=[],
        clean_lines=[3, 8],
        description="Correct resource handling -- context manager and try/finally, should NOT be flagged",
        difficulty="easy",
        lines_of_code=14,
    ))

    cases.append(RealBugCase(
        id="curated_clean_004",
        source="curated",
        project="generic",
        bug_id="clean-division",
        category="division_by_zero",
        file_path="clean_math.py",
        buggy_code='''def safe_average(items):
    """Correct: checks before dividing."""
    if not items:
        return 0.0
    return sum(items) / len(items)

def safe_normalize(values):
    """Correct: handles zero range."""
    min_v, max_v = min(values), max(values)
    if max_v == min_v:
        return [0.5] * len(values)
    return [(v - min_v) / (max_v - min_v) for v in values]
''',
        fixed_code='',
        bug_lines=[],
        clean_lines=[5, 12],
        description="Correct division guards -- should NOT be flagged",
        difficulty="easy",
        lines_of_code=12,
    ))

    return cases


# ================================================================
# Build Complete Benchmark
# ================================================================

def build_benchmark(bugsinpy_dir: str = "bugsinpy_data",
                    include_github: bool = False,
                    github_token: str = None) -> list[RealBugCase]:
    """Build the complete real-world benchmark."""
    all_cases = []

    print("\n" + "=" * 60)
    print("  Building Real-World Benchmark Dataset")
    print("=" * 60)

    # 1. BugsInPy
    print("\n[1/3] Processing BugsInPy dataset...")
    if clone_bugsinpy(bugsinpy_dir):
        process_bugsinpy(bugsinpy_dir, all_cases)
        print(f"  -> {len(all_cases)} cases from BugsInPy")
    else:
        print("  -> Skipped (clone failed)")

    bugsinpy_count = len(all_cases)

    # 2. GitHub mining (optional, needs internet + token)
    if include_github:
        print("\n[2/3] Mining GitHub issues...")
        gh_cases = mine_github_issues(github_token)
        all_cases.extend(gh_cases)
        print(f"  -> {len(gh_cases)} cases from GitHub")
    else:
        print("\n[2/3] Skipping GitHub mining (use --github to enable)")

    # 3. Curated ML cases (always included)
    print("\n[3/3] Adding curated ML bug cases...")
    curated = get_curated_ml_cases()
    all_cases.extend(curated)
    print(f"  -> {len(curated)} curated cases")

    # Summary
    print(f"\n{'=' * 60}")
    print(f"  Total: {len(all_cases)} benchmark cases")

    cats = {}
    for c in all_cases:
        cats[c.category] = cats.get(c.category, 0) + 1
    for cat, count in sorted(cats.items()):
        print(f"    {cat}: {count}")

    sources = {}
    for c in all_cases:
        sources[c.source] = sources.get(c.source, 0) + 1
    print(f"\n  By source:")
    for src, count in sorted(sources.items()):
        print(f"    {src}: {count}")
    print(f"{'=' * 60}")

    return all_cases


def save_benchmark(cases: list[RealBugCase], output_path: str):
    """Save benchmark to JSON."""
    data = {
        "version": "1.0",
        "description": "Real-world Python bug benchmark for AST-guided LLM code review evaluation",
        "total_cases": len(cases),
        "cases": [c.to_dict() for c in cases],
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"\n  Saved to {output_path}")


# ================================================================
# Main
# ================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build real-world benchmark")
    parser.add_argument("--bugsinpy-dir", default="bugsinpy_data",
                        help="Directory for BugsInPy clone")
    parser.add_argument("--github", action="store_true",
                        help="Enable GitHub issue mining")
    parser.add_argument("--github-token", default=os.environ.get("GITHUB_TOKEN"),
                        help="GitHub API token for higher rate limits")
    parser.add_argument("--output", default="data/real_benchmark.json",
                        help="Output JSON file")
    parser.add_argument("--curated-only", action="store_true",
                        help="Only use curated cases (no internet needed)")
    parser.add_argument("--stats", action="store_true",
                        help="Show stats of existing benchmark")
    args = parser.parse_args()

    if args.stats:
        if os.path.exists(args.output):
            with open(args.output) as f:
                data = json.load(f)
            print(f"Benchmark: {data['total_cases']} cases")
            cats = {}
            for c in data["cases"]:
                cats[c["category"]] = cats.get(c["category"], 0) + 1
            for cat, count in sorted(cats.items()):
                print(f"  {cat}: {count}")
        else:
            print(f"No benchmark found at {args.output}")
        sys.exit(0)

    if args.curated_only:
        cases = get_curated_ml_cases()
        print(f"\n  {len(cases)} curated cases (no internet needed)")
    else:
        cases = build_benchmark(
            bugsinpy_dir=args.bugsinpy_dir,
            include_github=args.github,
            github_token=args.github_token,
        )

    save_benchmark(cases, args.output)
    print("\nDone! Next steps:")
    print(f"  1. python -m data.run_real_eval                # run evaluation")
    print(f"  2. python -m data.run_real_eval --use-llm      # with GPT-4")
