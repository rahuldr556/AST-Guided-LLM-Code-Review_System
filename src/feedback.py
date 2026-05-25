# -*- coding: utf-8 -*-
"""User Feedback Loop -- allows marking findings as FP/TP to improve memory."""

from __future__ import annotations
from .memory import ReviewMemory
from .models import Finding


class FeedbackLoop:
    """Accept user feedback on findings to improve future accuracy."""

    def __init__(self, memory: ReviewMemory):
        self.memory = memory

    def mark_false_positive(self, finding: Finding, code_snippet: str = ""):
        self.memory.record_fp(
            finding.category.value,
            "",  # pattern not stored on Finding
            code_snippet or finding.description,
        )

    def mark_true_positive(self, finding: Finding):
        self.memory.record_tp(finding.category.value, "")

    def get_accuracy_stats(self) -> dict:
        return dict(self.memory.pattern_stats)
