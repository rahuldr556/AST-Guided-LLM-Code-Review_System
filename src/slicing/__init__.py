# -*- coding: utf-8 -*-
"""
Stage 3: Adaptive Code Slicer (Novel Contribution #1)

Given a suspicion, extracts the minimal code slice needed for
LLM review. Uses backward slicing from the suspicious line,
following data dependencies through the AST.

Adaptivity: starts with depth-1 (immediate context), expands
to depth-2 or depth-3 if the agent requests more context.
"""

from __future__ import annotations
import ast

from ..models import AnalysisContext, Suspicion, CodeSlice


def compute_slice(ctx: AnalysisContext, suspicion: Suspicion,
                  depth: int = 1) -> CodeSlice:
    """
    Compute a backward slice from the suspicion location.

    depth=1: suspicious line + immediate dependencies
    depth=2: + transitive dependencies
    depth=3: + full function body
    """
    target_line = suspicion.location.line
    relevant_lines = set()

    if depth >= 1:
        for ln in range(max(1, target_line - 2), min(ctx.line_count + 1, target_line + 3)):
            relevant_lines.add(ln)
        var = suspicion.variable
        if var and var in ctx.symbols:
            for sym in ctx.symbols[var]:
                relevant_lines.add(sym.line)
                for ln in range(max(1, sym.line - 1), sym.line + 2):
                    relevant_lines.add(ln)

    if depth >= 2:
        for sym_name, sym_list in ctx.symbols.items():
            for sym in sym_list:
                if sym.line in relevant_lines:
                    for other_name, other_list in ctx.symbols.items():
                        for other_sym in other_list:
                            if other_name in sym.assigned_from:
                                relevant_lines.add(other_sym.line)
        for cf in ctx.control_flow:
            cf_line = cf["line"]
            cf_end = cf.get("end_line", cf_line)
            for ln in relevant_lines.copy():
                if cf_line <= ln <= (cf_end or ln):
                    relevant_lines.add(cf_line)

    if depth >= 3:
        for fname, finfo in ctx.functions.items():
            start = finfo["line"]
            end = finfo.get("end_line", start + 50)
            if start <= target_line <= end:
                for ln in range(start, end + 1):
                    relevant_lines.add(ln)
                break

    lines_dict = {}
    for ln in sorted(relevant_lines):
        if 1 <= ln <= ctx.line_count:
            lines_dict[ln] = ctx.source_lines[ln - 1]

    raw_code = "\n".join(
        ctx.source_lines[ln - 1]
        for ln in sorted(relevant_lines)
        if 1 <= ln <= ctx.line_count
    )

    return CodeSlice(
        suspicion_id=suspicion.id,
        lines=lines_dict,
        depth=depth,
        raw_code=raw_code,
        entry_points=[target_line],
    )
