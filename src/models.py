# -*- coding: utf-8 -*-
"""
Core data models for the AST-Guided LLM Code Review framework.

All types flow through a 5-stage pipeline:
  Parse → Detect → Slice → Review → Aggregate
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
import uuid


# ================================================================
# Enumerations
# ================================================================

class BugCategory(Enum):
    """The 6 bug categories this system detects."""
    NONE_DEREF = "none_dereference"
    DIV_BY_ZERO = "division_by_zero"
    INDEX_OOB = "index_out_of_bounds"
    DATA_LEAKAGE = "data_leakage"
    SHAPE_MISMATCH = "shape_mismatch"
    RESOURCE_LEAK = "resource_leak"


class Verdict(Enum):
    """Agent verdict on a suspicion."""
    LIKELY_BUG = "likely_bug"
    FALSE_POSITIVE = "false_positive"
    UNCERTAIN = "uncertain"


class Severity(Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


# ================================================================
# Stage 1: Parser output
# ================================================================

@dataclass
class Location:
    """Source location."""
    file: str
    line: int
    col: int = 0
    end_line: Optional[int] = None


@dataclass
class SymbolInfo:
    """Tracked variable/symbol metadata."""
    name: str
    line: int
    assigned_from: str = ""
    could_be_none: bool = False
    scope: str = "local"


@dataclass
class AnalysisContext:
    """Complete parsed representation of a source file."""
    filename: str
    source: str
    source_lines: list[str]
    tree: Any  # ast.Module
    line_count: int
    symbols: dict[str, list[SymbolInfo]] = field(default_factory=dict)
    functions: dict[str, Any] = field(default_factory=dict)
    classes: dict[str, Any] = field(default_factory=dict)
    imports: set[str] = field(default_factory=set)
    has_ml_imports: bool = False
    has_dl_imports: bool = False
    control_flow: list[Any] = field(default_factory=list)


# ================================================================
# Stage 2: Detector output
# ================================================================

@dataclass
class Suspicion:
    """A potential bug found by a detector."""
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    category: BugCategory = BugCategory.NONE_DEREF
    location: Location = field(default_factory=lambda: Location("", 0))
    description: str = ""
    code_snippet: str = ""
    variable: str = ""
    detector_confidence: float = 0.5
    pattern: str = ""
    context_hint: str = ""
    extra: dict = field(default_factory=dict)


# ================================================================
# Stage 3: Slicer output
# ================================================================

@dataclass
class CodeSlice:
    """A focused slice of code relevant to a suspicion."""
    suspicion_id: str
    lines: dict[int, str]  # line_number -> source_line
    depth: int = 1
    raw_code: str = ""
    entry_points: list[int] = field(default_factory=list)


# ================================================================
# Stage 4: Agent output
# ================================================================

@dataclass
class AgentVerdict:
    """Result of an agent reviewing a suspicion."""
    suspicion_id: str
    agent_name: str
    category: BugCategory
    verdict: Verdict
    raw_confidence: float
    severity: Severity = Severity.MEDIUM
    reasoning: str = ""
    suggested_fix: str = ""
    evidence: list[str] = field(default_factory=list)
    slice_depth_used: int = 1
    tool_calls_made: int = 0
    cot_steps: list[str] = field(default_factory=list)


# ================================================================
# Stage 5: Aggregation output
# ================================================================

@dataclass
class Finding:
    """A confirmed finding after calibration and correlation."""
    category: BugCategory
    location: Location
    severity: Severity
    verdict: Verdict
    final_confidence: float
    description: str
    suggested_fix: str
    reasoning: str
    raw_confidence: float
    calibrated_confidence: float
    correlation_boost: float = 0.0


@dataclass
class ReviewReport:
    """Final output of the pipeline."""
    filename: str
    findings: list[Finding]
    total_suspicions: int
    total_llm_calls: int = 0
    elapsed_seconds: float = 0.0
    metadata: dict = field(default_factory=dict)
