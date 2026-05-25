# -*- coding: utf-8 -*-
"""
Persistent Memory -- learns from past reviews to improve future accuracy.
Stores: FP corrections, confirmed bugs, pattern frequencies.
"""

from __future__ import annotations
import json
import os
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


class ReviewMemory:
    """Persistent memory for cross-session learning."""

    def __init__(self, memory_dir: str = "data/memory"):
        self.memory_dir = memory_dir
        self.fp_patterns: list[dict] = []
        self.confirmed_bugs: list[dict] = []
        self.pattern_stats: dict[str, dict] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
        self._load()

    def _load(self):
        os.makedirs(self.memory_dir, exist_ok=True)
        fp_path = os.path.join(self.memory_dir, "fp_patterns.json")
        if os.path.exists(fp_path):
            try:
                with open(fp_path) as f:
                    self.fp_patterns = json.load(f)
            except Exception:
                pass

        stats_path = os.path.join(self.memory_dir, "pattern_stats.json")
        if os.path.exists(stats_path):
            try:
                with open(stats_path) as f:
                    self.pattern_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0},
                                                     json.load(f))
            except Exception:
                pass

    def save(self):
        os.makedirs(self.memory_dir, exist_ok=True)
        with open(os.path.join(self.memory_dir, "fp_patterns.json"), "w") as f:
            json.dump(self.fp_patterns, f, indent=2)
        with open(os.path.join(self.memory_dir, "pattern_stats.json"), "w") as f:
            json.dump(dict(self.pattern_stats), f, indent=2)

    def record_fp(self, category: str, pattern: str, code_snippet: str):
        self.fp_patterns.append({"category": category, "pattern": pattern, "code": code_snippet})
        self.pattern_stats[f"{category}:{pattern}"]["fp"] += 1
        self.save()

    def record_tp(self, category: str, pattern: str):
        self.pattern_stats[f"{category}:{pattern}"]["tp"] += 1
        self.save()

    def is_known_fp(self, category: str, pattern: str, code: str) -> bool:
        for fp in self.fp_patterns:
            if fp["category"] == category and fp["pattern"] == pattern:
                if fp["code"] in code or code in fp["code"]:
                    return True
        return False

    def get_precision(self, category: str, pattern: str) -> float:
        key = f"{category}:{pattern}"
        stats = self.pattern_stats.get(key, {"tp": 0, "fp": 0})
        total = stats["tp"] + stats["fp"]
        if total == 0:
            return 0.5
        return stats["tp"] / total
