# -*- coding: utf-8 -*-
"""
Cross-File Analysis -- tracks types and None sources across files.
"""

from __future__ import annotations
from ..models import AnalysisContext


class CrossFileAnalyzer:
    """Analyzes relationships between multiple source files."""

    def __init__(self):
        self.contexts: dict[str, AnalysisContext] = {}
        self.global_symbols: dict[str, list] = {}

    def add_file(self, ctx: AnalysisContext):
        self.contexts[ctx.filename] = ctx
        for name, syms in ctx.symbols.items():
            self.global_symbols.setdefault(name, []).extend(syms)

    def find_none_sources(self, var_name: str) -> list[dict]:
        """Find all assignments to var_name across files."""
        results = []
        for filename, ctx in self.contexts.items():
            for sym in ctx.symbols.get(var_name, []):
                if sym.could_be_none:
                    results.append({
                        "file": filename,
                        "line": sym.line,
                        "source": sym.assigned_from,
                    })
        return results
