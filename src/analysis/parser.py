# -*- coding: utf-8 -*-
"""
Stage 1: AST Parser

Parses Python source into AnalysisContext with:
- Symbol table (variables, their sources, could_be_none tracking)
- Control flow graph (if/else/try/for/while)
- Import analysis (ML/DL framework detection)
- Function/class inventory
"""

from __future__ import annotations
import ast
import logging
from typing import Optional

from ..models import AnalysisContext, SymbolInfo

logger = logging.getLogger(__name__)

# ================================================================
# Patterns that return None
# ================================================================

NONE_RETURNING_PATTERNS = [
    # Standard library
    "dict.get(", ".get(", "os.environ.get(", "os.getenv(",
    "re.match(", "re.search(", "re.fullmatch(",
    ".find(", ".rfind(",
    # Collections
    ".pop(", "next(",
    # Web/HTTP
    "requests.get(", "requests.post(", "requests.put(",
    "response.json(", ".json(",
    # ORM/DB
    ".first(", ".one_or_none(", ".fetchone(",
    # BeautifulSoup
    ".find(", "soup.find(",
    # Config
    "configparser", ".get_config(",
]

ML_IMPORTS = {
    "sklearn", "scikit-learn", "pandas", "numpy",
    "xgboost", "lightgbm", "catboost", "scipy",
}

DL_IMPORTS = {
    "torch", "tensorflow", "tf", "keras", "jax",
    "flax", "pytorch_lightning",
}


# ================================================================
# Parser
# ================================================================

def parse_source(source: str, filename: str = "<stdin>") -> AnalysisContext:
    """Parse Python source into an AnalysisContext."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as e:
        logger.warning(f"Syntax error in {filename}: {e}")
        tree = ast.Module(body=[], type_ignores=[])

    lines = source.split("\n")
    ctx = AnalysisContext(
        filename=filename,
        source=source,
        source_lines=lines,
        tree=tree,
        line_count=len(lines),
    )

    _extract_imports(ctx)
    _extract_symbols(ctx)
    _extract_functions(ctx)
    _extract_classes(ctx)
    _extract_control_flow(ctx)

    return ctx


def _extract_imports(ctx: AnalysisContext):
    """Extract imports and detect ML/DL frameworks."""
    for node in ast.walk(ctx.tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                ctx.imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                ctx.imports.add(node.module.split(".")[0])

    ctx.has_ml_imports = bool(ctx.imports & ML_IMPORTS)
    ctx.has_dl_imports = bool(ctx.imports & DL_IMPORTS)


def _extract_symbols(ctx: AnalysisContext):
    """Build symbol table with None-tracking."""
    for node in ast.walk(ctx.tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                _process_assignment(ctx, target, node.value, node.lineno)
        elif isinstance(node, ast.AnnAssign) and node.value:
            if isinstance(node.target, ast.Name):
                _process_assignment(ctx, node.target, node.value, node.lineno)


def _process_assignment(ctx: AnalysisContext, target, value, lineno: int):
    """Process a single assignment target."""
    if isinstance(target, ast.Name):
        var_name = target.id
        try:
            assigned_from = ast.unparse(value)
        except Exception:
            assigned_from = "?"

        sym = SymbolInfo(
            name=var_name,
            line=lineno,
            assigned_from=assigned_from,
            could_be_none=_could_assign_none(value),
        )
        ctx.symbols.setdefault(var_name, []).append(sym)

    elif isinstance(target, ast.Tuple):
        # Tuple unpacking: a, b = expr
        for elt in target.elts:
            if isinstance(elt, ast.Name):
                try:
                    assigned_from = ast.unparse(value)
                except Exception:
                    assigned_from = "?"
                sym = SymbolInfo(
                    name=elt.id,
                    line=lineno,
                    assigned_from=assigned_from,
                    could_be_none=False,
                )
                ctx.symbols.setdefault(elt.id, []).append(sym)

    elif isinstance(target, ast.Attribute):
        # self.attr = value
        if isinstance(target.value, ast.Name) and target.value.id == "self":
            attr_name = f"self.{target.attr}"
            try:
                assigned_from = ast.unparse(value)
            except Exception:
                assigned_from = "?"
            sym = SymbolInfo(
                name=attr_name,
                line=lineno,
                assigned_from=assigned_from,
                could_be_none=_could_assign_none(value),
            )
            ctx.symbols.setdefault(attr_name, []).append(sym)


def _could_assign_none(value) -> bool:
    """Check if an assignment RHS could produce None."""
    if value is None:
        return True
    if isinstance(value, ast.Constant) and value.value is None:
        return True

    # PRIORITY: Check specific Call patterns FIRST
    if isinstance(value, ast.Call):
        # .get() with default is SAFE
        if isinstance(value.func, ast.Attribute) and value.func.attr == "get":
            if len(value.args) >= 2 or value.keywords:
                return False  # has default
            return True  # no default -> returns None

        # .pop() with default is safe
        if isinstance(value.func, ast.Attribute) and value.func.attr == "pop":
            if len(value.args) >= 2 or value.keywords:
                return False
            return True

        # next() builtin
        if isinstance(value.func, ast.Name) and value.func.id == "next":
            return True

        # Check function name against known patterns
        try:
            func_str = ast.unparse(value.func)
            for pat in NONE_RETURNING_PATTERNS:
                if pat in func_str:
                    return True
        except Exception:
            pass

    # Check full expression for patterns (but skip .get with default, handled above)
    if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
            and value.func.attr == "get"):
        try:
            full_str = ast.unparse(value)
            for pat in NONE_RETURNING_PATTERNS:
                if pat in full_str:
                    return True
        except Exception:
            pass

    # Ternary: x if cond else y
    if isinstance(value, ast.IfExp):
        return True

    # BoolOp: x or os.environ.get(...)
    if isinstance(value, ast.BoolOp):
        for operand in value.values:
            if _could_assign_none(operand):
                return True

    return False


def _extract_functions(ctx: AnalysisContext):
    """Extract function definitions."""
    for node in ast.walk(ctx.tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            ctx.functions[node.name] = {
                "line": node.lineno,
                "end_line": node.end_lineno,
                "args": [a.arg for a in node.args.args],
                "decorators": [ast.unparse(d) for d in node.decorator_list],
            }


def _extract_classes(ctx: AnalysisContext):
    """Extract class definitions."""
    for node in ast.walk(ctx.tree):
        if isinstance(node, ast.ClassDef):
            methods = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods.append(item.name)
            ctx.classes[node.name] = {
                "line": node.lineno,
                "end_line": node.end_lineno,
                "methods": methods,
                "bases": [ast.unparse(b) for b in node.bases],
            }


def _extract_control_flow(ctx: AnalysisContext):
    """Extract control flow nodes (if/for/while/try/with)."""
    for node in ast.walk(ctx.tree):
        if isinstance(node, (ast.If, ast.For, ast.While, ast.Try, ast.With)):
            ctx.control_flow.append({
                "type": type(node).__name__,
                "line": node.lineno,
                "end_line": getattr(node, "end_lineno", None),
            })
