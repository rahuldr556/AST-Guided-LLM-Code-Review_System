# -*- coding: utf-8 -*-
"""
Stage 5: Aggregation with Calibration + Correlation

Novel Contribution #2: Confidence Calibration
  - Platt scaling based on historical accuracy per category
  
Novel Contribution #3: Cross-Detector Correlation
  - When multiple detectors flag the same region, confidence increases
"""

from __future__ import annotations
import logging
from collections import defaultdict

from ..models import (
    AgentVerdict, Finding, BugCategory, Verdict, Severity, Location,
)
from ..config import config

logger = logging.getLogger(__name__)

# Calibration parameters (Platt scaling per category)
CALIBRATION = {
    BugCategory.NONE_DEREF:     {"a": 1.2, "b": -0.1},
    BugCategory.DIV_BY_ZERO:    {"a": 1.1, "b": -0.05},
    BugCategory.INDEX_OOB:      {"a": 1.15, "b": -0.08},
    BugCategory.DATA_LEAKAGE:   {"a": 1.3, "b": -0.15},
    BugCategory.SHAPE_MISMATCH: {"a": 0.8, "b": 0.0},
    BugCategory.RESOURCE_LEAK:  {"a": 1.1, "b": -0.05},
}

CORRELATION_BOOST = 0.1  # Boost when multiple detectors flag same region


def aggregate_verdicts(verdicts: list[AgentVerdict],
                       suspicion_map: dict = None) -> list[Finding]:
    """
    Aggregate agent verdicts into final findings.
    
    Pipeline:
    1. Filter: keep likely_bug verdicts
    2. Calibrate: Platt scaling per category
    3. Correlate: boost overlapping detections
    4. Threshold: remove low-confidence after calibration
    """
    # Step 1: Filter
    bug_verdicts = [v for v in verdicts if v.verdict == Verdict.LIKELY_BUG]
    
    if not bug_verdicts:
        return []
    
    # Step 2: Calibrate
    findings = []
    for v in bug_verdicts:
        cal = _calibrate(v.category, v.raw_confidence)
        
        loc = Location(file="", line=0)
        if suspicion_map and v.suspicion_id in suspicion_map:
            s = suspicion_map[v.suspicion_id]
            loc = s.location
        
        findings.append(Finding(
            category=v.category,
            location=loc,
            severity=v.severity,
            verdict=v.verdict,
            final_confidence=cal,
            description=v.reasoning,
            suggested_fix=v.suggested_fix,
            reasoning=v.reasoning,
            raw_confidence=v.raw_confidence,
            calibrated_confidence=cal,
        ))
    
    # Step 3: Cross-detector correlation
    if config.correlation_enabled:
        _apply_correlation(findings)
    
    # Step 4: Threshold
    findings = [f for f in findings if f.final_confidence >= config.min_confidence_threshold]
    
    # Deduplicate by (category, line)
    seen = set()
    unique = []
    for f in findings:
        key = (f.category, f.location.line)
        if key not in seen:
            seen.add(key)
            unique.append(f)
    
    return unique


def _calibrate(category: BugCategory, raw_conf: float) -> float:
    """Apply Platt scaling calibration."""
    if not config.calibration_enabled:
        return raw_conf
    
    params = CALIBRATION.get(category, {"a": 1.0, "b": 0.0})
    calibrated = params["a"] * raw_conf + params["b"]
    return max(0.0, min(1.0, calibrated))


def _apply_correlation(findings: list[Finding]):
    """Boost confidence when multiple findings in same region."""
    # Group by line proximity (within 3 lines)
    for i, f1 in enumerate(findings):
        for j, f2 in enumerate(findings):
            if i >= j:
                continue
            if f1.category != f2.category and abs(f1.location.line - f2.location.line) <= 3:
                boost = CORRELATION_BOOST
                f1.final_confidence = min(1.0, f1.final_confidence + boost)
                f1.correlation_boost += boost
                f2.final_confidence = min(1.0, f2.final_confidence + boost)
                f2.correlation_boost += boost
