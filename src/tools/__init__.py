# -*- coding: utf-8 -*-
"""
Review Tools -- callable functions available to agents during review.

These provide structured evidence gathering without raw AST access.
The LLM agents call these as tools to gather evidence before making verdicts.
"""

from __future__ import annotations
from ..models import AnalysisContext


class ReviewTools:
    """Tool interface for agents."""

    def __init__(self, ctx: AnalysisContext):
        self.ctx = ctx
        self.call_count = 0

    def get_variable_definitions(self, var_name: str) -> str:
        """Get all definitions of a variable."""
        self.call_count += 1
        sym_list = self.ctx.symbols.get(var_name, [])
        if not sym_list:
            return f"Variable `{var_name}` not found in symbol table"
        parts = []
        for sym in sym_list:
            parts.append(
                f"  line {sym.line}: {var_name} = {sym.assigned_from} "
                f"(could_be_none={sym.could_be_none})"
            )
        return f"Variable `{var_name}` definitions:\n" + "\n".join(parts)

    def check_none_guard(self, var_name: str, use_line: int) -> str:
        """Check if there's a None guard before a given line."""
        self.call_count += 1
        for ln in range(max(0, use_line - 10), use_line):
            if ln >= len(self.ctx.source_lines):
                continue
            src = self.ctx.source_lines[ln].strip()
            guards = [
                f"if {var_name} is not None",
                f"if {var_name}:",
                f"if {var_name} is None",
                f"assert {var_name}",
            ]
            for g in guards:
                if g in src:
                    return f"None guard found at line {ln + 1}: `{src}`"
            if "except" in src and ("AttributeError" in src or "TypeError" in src):
                return f"Exception handler at line {ln + 1}: `{src}`"
        return f"NO None guard found for `{var_name}` before line {use_line}"

    def get_code_slice(self, start: int, end: int) -> str:
        """Get source code between two line numbers."""
        self.call_count += 1
        lines = []
        for ln in range(max(0, start - 1), min(len(self.ctx.source_lines), end)):
            lines.append(f"{ln + 1}: {self.ctx.source_lines[ln]}")
        return "\n".join(lines)

    def get_control_flow_path(self, line: int) -> str:
        """Get control flow context around a line."""
        self.call_count += 1
        enclosing = []
        for cf in self.ctx.control_flow:
            cf_end = cf.get("end_line", cf["line"] + 100)
            if cf["line"] <= line <= cf_end:
                enclosing.append(f"{cf['type']} at line {cf['line']}")
        if enclosing:
            return f"Line {line} is inside: {', '.join(enclosing)}"
        return f"Line {line} is at module level (no enclosing control flow)"

    def get_imports(self) -> str:
        """Get all imports."""
        self.call_count += 1
        return f"Imports: {', '.join(sorted(self.ctx.imports))}"
