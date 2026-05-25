# -*- coding: utf-8 -*-
"""
Chain-of-Thought Verification

Validates agent reasoning by checking logical consistency
of the evidence chain before accepting a verdict.
"""

from __future__ import annotations
from .models import AgentVerdict, Verdict


def verify_cot(verdict: AgentVerdict) -> AgentVerdict:
    """
    Verify chain-of-thought consistency.
    Adjusts confidence if reasoning has gaps.
    """
    if not verdict.reasoning:
        verdict.raw_confidence *= 0.8
        return verdict

    # Check for contradictions
    reasoning_lower = verdict.reasoning.lower()

    if verdict.verdict == Verdict.LIKELY_BUG:
        # Bug verdict should not contain safety language
        safety_words = ["safe", "protected", "guarded", "handled"]
        contradiction_count = sum(1 for w in safety_words if w in reasoning_lower)
        if contradiction_count >= 2:
            verdict.raw_confidence *= 0.7

    if verdict.verdict == Verdict.FALSE_POSITIVE:
        # FP verdict should not contain danger language
        danger_words = ["dangerous", "crash", "error", "fail", "vulnerable"]
        contradiction_count = sum(1 for w in danger_words if w in reasoning_lower)
        if contradiction_count >= 2:
            verdict.raw_confidence *= 0.7

    return verdict
