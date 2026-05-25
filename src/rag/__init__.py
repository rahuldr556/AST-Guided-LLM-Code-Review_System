# -*- coding: utf-8 -*-
"""
RAG Knowledge Base -- enriched bug pattern knowledge for agents.

Contains 60 entries of known bug patterns with examples and fixes.
Used to prime LLM agents with relevant domain knowledge.
"""

from __future__ import annotations
import json
import os
import logging

logger = logging.getLogger(__name__)


class KnowledgeBase:
    """Simple in-memory RAG knowledge base."""
    
    def __init__(self, path: str = "knowledge_base/builtin_bugs.json"):
        self.entries = []
        self._load(path)
    
    def _load(self, path):
        if os.path.exists(path):
            try:
                with open(path) as f:
                    self.entries = json.load(f)
                logger.info(f"RAG: {len(self.entries)} entries indexed")
            except Exception as e:
                logger.warning(f"Failed to load knowledge base: {e}")
                self.entries = self._builtin_entries()
        else:
            self.entries = self._builtin_entries()
            logger.info(f"RAG: {len(self.entries)} entries indexed (builtin)")
    
    def query(self, category: str, pattern: str = "", top_k: int = 3) -> list[dict]:
        """Query for relevant entries."""
        matches = []
        for entry in self.entries:
            score = 0
            if entry.get("category") == category:
                score += 2
            if pattern and pattern in entry.get("pattern", ""):
                score += 3
            if score > 0:
                matches.append((score, entry))
        matches.sort(key=lambda x: -x[0])
        return [m[1] for m in matches[:top_k]]
    
    def _builtin_entries(self):
        """Builtin patterns when no JSON file exists."""
        return [
            {"category": "none_dereference", "pattern": "dict_get",
             "title": "dict.get() returns None", "severity": "high",
             "example": "val = d.get('key'); val.strip()  # TypeError if key missing",
             "fix": "val = d.get('key', ''); or: if val is not None:"},
            {"category": "none_dereference", "pattern": "os_getenv",
             "title": "os.getenv() returns None", "severity": "high",
             "example": "path = os.getenv('HOME'); path + '/config'  # TypeError",
             "fix": "path = os.getenv('HOME', '/tmp')"},
            {"category": "none_dereference", "pattern": "re_match",
             "title": "re.match() returns None on no match", "severity": "high",
             "example": "m = re.match(r'\\d+', s); m.group()  # AttributeError",
             "fix": "if m := re.match(r'\\d+', s): m.group()"},
            {"category": "division_by_zero", "pattern": "len_divisor",
             "title": "Division by len() of possibly empty collection", "severity": "high",
             "example": "avg = sum(items) / len(items)  # ZeroDivisionError if empty",
             "fix": "avg = sum(items) / len(items) if items else 0"},
            {"category": "division_by_zero", "pattern": "subtraction_divisor",
             "title": "Division by subtraction result", "severity": "medium",
             "example": "ratio = a / (max_val - min_val)  # zero if equal",
             "fix": "denom = max_val - min_val; ratio = a / denom if denom else 0"},
            {"category": "index_out_of_bounds", "pattern": "split_unpack",
             "title": "Tuple unpacking after split()", "severity": "high",
             "example": "host, port = url.split(':')  # ValueError if no colon",
             "fix": "parts = url.split(':'); host = parts[0]; port = parts[1] if len(parts) > 1 else 80"},
            {"category": "index_out_of_bounds", "pattern": "hardcoded_index",
             "title": "Hardcoded index on variable-length data", "severity": "medium",
             "example": "third = row[2]  # IndexError if < 3 elements",
             "fix": "third = row[2] if len(row) > 2 else None"},
            {"category": "data_leakage", "pattern": "fit_before_split",
             "title": "fit_transform before train_test_split", "severity": "critical",
             "example": "X_scaled = scaler.fit_transform(X); X_train, X_test = split(X_scaled)",
             "fix": "X_train, X_test = split(X); X_train = scaler.fit_transform(X_train); X_test = scaler.transform(X_test)"},
            {"category": "data_leakage", "pattern": "target_leakage",
             "title": "Target variable used in feature engineering", "severity": "critical",
             "example": "df['target_mean'] = df.groupby('cat')['target'].transform('mean')",
             "fix": "Compute target statistics only on training fold"},
            {"category": "resource_leak", "pattern": "no_context_manager",
             "title": "File opened without context manager", "severity": "medium",
             "example": "f = open('file.txt'); data = f.read()  # never closed",
             "fix": "with open('file.txt') as f: data = f.read()"},
        ]
