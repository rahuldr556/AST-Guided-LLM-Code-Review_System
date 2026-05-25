# -*- coding: utf-8 -*-
"""
Stage 2: Bug Pattern Detectors

Six specialized detectors, each using AST analysis:
1. NoneDereferenceDetector - None-safety violations
2. DivisionByZeroDetector - Unguarded divisions
3. IndexOutOfBoundsDetector - Unsafe indexing
4. DataLeakageDetector - ML train/test leakage
5. ShapeMismatchDetector - Tensor dimension errors
6. ResourceLeakDetector - Unclosed file handles

Each detector yields Suspicion objects with confidence scores.
"""

from __future__ import annotations
import ast
import logging
from abc import ABC, abstractmethod
from typing import Generator

from ..models import (
    AnalysisContext, Suspicion, BugCategory, Location
)

logger = logging.getLogger(__name__)


# ================================================================
# Base Detector
# ================================================================

class BaseDetector(ABC):
    category: BugCategory
    name: str = "base"

    @abstractmethod
    def detect(self, ctx: AnalysisContext) -> Generator[Suspicion, None, None]:
        ...

    def _make_suspicion(self, ctx, line, code_snippet, description,
                        confidence=0.5, pattern="", variable="",
                        context_hint="", **extra) -> Suspicion:
        return Suspicion(
            category=self.category,
            location=Location(ctx.filename, line),
            description=description,
            code_snippet=code_snippet,
            variable=variable,
            detector_confidence=confidence,
            pattern=pattern,
            context_hint=context_hint,
            extra=extra,
        )


# ================================================================
# 1. None Dereference Detector
# ================================================================

class NoneDereferenceDetector(BaseDetector):
    category = BugCategory.NONE_DEREF
    name = "NoneDeref"

    def detect(self, ctx: AnalysisContext) -> Generator[Suspicion, None, None]:
        for node in ast.walk(ctx.tree):
            # Pattern 1: obj.attr where obj could be None
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                yield from self._check_none_unsafe(
                    ctx, node.value.id, node.lineno, f".{node.attr}")

            # Pattern 2: obj[key] where obj could be None
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                yield from self._check_none_unsafe(
                    ctx, node.value.id, node.lineno, "[...]")

            # Pattern 3: obj.method() where obj could be None
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name):
                    yield from self._check_none_unsafe(
                        ctx, node.func.value.id, node.lineno,
                        f".{node.func.attr}()")

            # Pattern 4: None + "string", None * 1000 (BinOp)
            if isinstance(node, ast.BinOp):
                for operand in (node.left, node.right):
                    if isinstance(operand, ast.Name):
                        op_str = type(node.op).__name__
                        yield from self._check_none_unsafe(
                            ctx, operand.id, node.lineno,
                            f" in `{operand.id} {op_str} ...` (TypeError if None)")

            # Pattern 5: int(val), len(val) where val could be None
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                func_name = node.func.id
                if func_name in ("int", "float", "str", "len", "open", "bool",
                                 "list", "dict", "tuple", "set", "sorted",
                                 "min", "max"):
                    for arg in node.args:
                        if isinstance(arg, ast.Name):
                            yield from self._check_none_unsafe(
                                ctx, arg.id, node.lineno,
                                f" as argument to `{func_name}()` (TypeError if None)")

        # Pattern 6: self.attr from os.environ.get() then self.attr.method()
        yield from self._check_self_attr_none(ctx)

    def _check_none_unsafe(self, ctx, var_name, line, access_desc):
        """Check if var_name could be None at the given line."""
        sym_list = ctx.symbols.get(var_name, [])
        for sym in sym_list:
            if sym.could_be_none and sym.line < line:
                # Check for None guard between assignment and use
                if self._has_none_guard(ctx, var_name, sym.line, line):
                    continue
                yield self._make_suspicion(
                    ctx, line, f"{var_name}{access_desc}",
                    f"Variable `{var_name}` may be None when accessed via "
                    f"`{var_name}{access_desc}` (assigned from `{sym.assigned_from}`)",
                    confidence=0.75,
                    pattern="attribute_access_on_optional",
                    variable=var_name,
                    context_hint=f"Check if `{var_name}` has a None guard before line {line}",
                )

    def _has_none_guard(self, ctx, var_name, assign_line, use_line):
        """Check if there's a None guard between assignment and use."""
        for ln in range(assign_line, min(use_line, len(ctx.source_lines))):
            src = ctx.source_lines[ln].strip() if ln < len(ctx.source_lines) else ""
            guards = [
                f"if {var_name} is not None",
                f"if {var_name}:",
                f"if {var_name} is None",
                f"assert {var_name}",
                f"{var_name} or ",
            ]
            for g in guards:
                if g in src:
                    return True
            if "except" in src and ("AttributeError" in src or "TypeError" in src):
                return True
        return False

    def _check_self_attr_none(self, ctx):
        """Check self.attr patterns in classes."""
        for attr_name, sym_list in ctx.symbols.items():
            if not attr_name.startswith("self."):
                continue
            for sym in sym_list:
                if not sym.could_be_none:
                    continue
                bare = attr_name  # "self.base_url"
                for node in ast.walk(ctx.tree):
                    if isinstance(node, ast.Attribute):
                        try:
                            obj_str = ast.unparse(node.value)
                        except Exception:
                            continue
                        if obj_str == bare and node.lineno > sym.line:
                            yield self._make_suspicion(
                                ctx, node.lineno, f"{bare}.{node.attr}",
                                f"`{bare}` may be None (assigned from `{sym.assigned_from}` "
                                f"at line {sym.line}), then accessed via `.{node.attr}`",
                                confidence=0.7,
                                pattern="self_attr_none",
                                variable=bare,
                            )


# ================================================================
# 2. Division by Zero Detector
# ================================================================

class DivisionByZeroDetector(BaseDetector):
    category = BugCategory.DIV_BY_ZERO
    name = "DivByZero"

    def detect(self, ctx: AnalysisContext) -> Generator[Suspicion, None, None]:
        for node in ast.walk(ctx.tree):
            # Division: x / y, x // y, x % y
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                divisor = node.right
                yield from self._check_divisor(ctx, divisor, node.lineno)

            # Augmented: x /= y
            if isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                yield from self._check_divisor(ctx, node.value, node.lineno)

    def _check_divisor(self, ctx, divisor, line):
        """Check if a divisor could be zero."""
        try:
            divisor_str = ast.unparse(divisor)
        except Exception:
            return

        # Safe: max(x, 1), max(len(...), 1)
        if isinstance(divisor, ast.Call) and isinstance(divisor.func, ast.Name):
            if divisor.func.id == "max" and len(divisor.args) >= 2:
                for a in divisor.args:
                    if isinstance(a, ast.Constant) and a.value and a.value > 0:
                        return  # max(x, positive) is safe

        # Check if division is guarded
        if self._is_guarded(ctx, divisor_str, line):
            return

        conf = 0.5
        pattern = "unknown_divisor"

        # LITERAL ZERO: x / 0 is always a bug
        if isinstance(divisor, ast.Constant) and divisor.value == 0:
            conf = 0.95
            pattern = "literal_zero"

        # len() could be zero on empty collection
        elif isinstance(divisor, ast.Call):
            if isinstance(divisor.func, ast.Name) and divisor.func.id == "len":
                conf = 0.75
                pattern = "len_divisor"
            elif isinstance(divisor.func, ast.Attribute):
                if divisor.func.attr in ("count", "size", "sum"):
                    conf = 0.7
                    pattern = f"{divisor.func.attr}_divisor"

        # Subtraction result: (a - b) could be zero
        elif isinstance(divisor, ast.BinOp) and isinstance(divisor.op, ast.Sub):
            conf = 0.6
            pattern = "subtraction_divisor"

        # Variable: check origin
        elif isinstance(divisor, ast.Name):
            sym_list = ctx.symbols.get(divisor.id, [])
            for sym in sym_list:
                if "len(" in sym.assigned_from:
                    conf = 0.75
                    pattern = "len_divisor"
                elif any(kw in sym.assigned_from for kw in ("count", "size", "sum")):
                    conf = 0.7
                    pattern = "count_divisor"
                else:
                    conf = 0.5
                    pattern = "variable_divisor"

        # Subscript: counts["views"]
        elif isinstance(divisor, ast.Subscript):
            conf = 0.55
            pattern = "subscript_divisor"

        # len(x) - 1 pattern
        if isinstance(divisor, ast.BinOp) and isinstance(divisor.op, ast.Sub):
            left_str = ""
            try:
                left_str = ast.unparse(divisor.left)
            except Exception:
                pass
            if "len(" in left_str:
                conf = 0.7
                pattern = "len_minus_one_divisor"

        if conf >= 0.5:
            code = ctx.source_lines[line - 1].strip() if line <= len(ctx.source_lines) else ""
            yield self._make_suspicion(
                ctx, line, code,
                f"Division by `{divisor_str}` which could be zero",
                confidence=conf,
                pattern=pattern,
                variable=divisor_str,
                context_hint=f"Check if `{divisor_str}` can be zero at line {line}",
            )

    def _is_guarded(self, ctx, divisor_str, line):
        """Check if division has a zero guard in preceding lines."""
        collection_name = ""
        if divisor_str.startswith("len(") and divisor_str.endswith(")"):
            collection_name = divisor_str[4:-1]

        for ln in range(max(0, line - 6), line):
            if ln >= len(ctx.source_lines):
                continue
            src = ctx.source_lines[ln].strip()

            # Must be a control flow statement, not just any line
            is_guard_line = (src.startswith("if ") or src.startswith("elif ")
                            or "except" in src)

            if is_guard_line:
                # Exact divisor check
                if divisor_str in src and ("!= 0" in src or "> 0" in src or "== 0" in src):
                    return True
                # len() check
                if "len(" in src and ("!= 0" in src or "> 0" in src):
                    return True
                # Collection truthiness: if items:
                if collection_name and (f"if {collection_name}:" in src
                                        or f"if {collection_name} " in src
                                        or f"if not {collection_name}" in src):
                    return True
                # Subtraction guard: if a == b then a - b == 0
                # Catches: if max_v == min_v: ... (a-b)/... 
                if " == " in src and "-" in divisor_str:
                    parts = divisor_str.replace(" ", "").split("-")
                    if len(parts) == 2:
                        a, b = parts
                        if (a in src and b in src) or (b in src and a in src):
                            return True
                # except ZeroDivisionError
                if "ZeroDivisionError" in src:
                    return True

            # max(x, 1) anywhere on the same line as division
            if "max(" in src and ", 1)" in src and ln == line - 1:
                return True

        return False


# ================================================================
# 3. Index Out of Bounds Detector
# ================================================================

class IndexOutOfBoundsDetector(BaseDetector):
    category = BugCategory.INDEX_OOB
    name = "IndexOOB"

    COULD_BE_EMPTY_SOURCES = {
        "split", "rsplit", "splitlines",
        "filter", "fetchall", "fetchmany",
        "findall", "readlines", "all",
        "search", "query", "sorted",
    }

    def detect(self, ctx: AnalysisContext) -> Generator[Suspicion, None, None]:
        for node in ast.walk(ctx.tree):
            # Subscript: arr[idx]
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                yield from self._check_index(ctx, node)

            # Tuple unpacking: a, b = x.split(":")
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple):
                if isinstance(node.value, ast.Call):
                    yield from self._check_unpack(ctx, node)

    def _check_index(self, ctx, node):
        """Check if subscript access is safe."""
        var_name = node.value.id
        idx = node.slice

        # Skip string-key subscripts: df["target"], config["key"] (dict/DataFrame access)
        if isinstance(idx, ast.Constant) and isinstance(idx.value, str):
            return

        # Skip if inside a safe loop pattern: enumerate(var) or range(len(var))
        if self._is_inside_safe_loop(ctx, var_name, node.lineno):
            return

        # Get the index value
        idx_val = None
        if isinstance(idx, ast.Constant) and isinstance(idx.value, int):
            idx_val = idx.value
        elif isinstance(idx, ast.UnaryOp) and isinstance(idx.op, ast.USub):
            if isinstance(idx.operand, ast.Constant):
                idx_val = -idx.operand.value

        if idx_val is None:
            # Variable index on possibly-empty collection
            if self._could_be_empty(ctx, var_name):
                yield self._make_suspicion(
                    ctx, node.lineno, f"{var_name}[...]",
                    f"Variable index on `{var_name}` which could be empty",
                    confidence=0.5,
                    pattern="variable_index",
                    variable=var_name,
                )
            return

        # Check if collection could be empty
        if not self._could_be_empty(ctx, var_name):
            return

        # Hardcoded index on possibly-empty
        if abs(idx_val) <= 1:
            conf = 0.55
        else:
            conf = 0.6

        yield self._make_suspicion(
            ctx, node.lineno, f"{var_name}[{idx_val}]",
            f"Index `{var_name}[{idx_val}]` could fail -- `{var_name}` may be empty or too short",
            confidence=conf,
            pattern="index_on_possibly_empty" if abs(idx_val) <= 1 else "hardcoded_index",
            variable=var_name,
            context_hint=f"Verify `{var_name}` has at least {abs(idx_val) + 1} elements",
        )

    def _check_unpack(self, ctx, node):
        """Check tuple unpacking: a, b = x.split(sep)"""
        call = node.value
        if isinstance(call.func, ast.Attribute):
            method = call.func.attr
            if method in ("split", "rsplit"):
                n_targets = len(node.targets[0].elts)
                if n_targets >= 2:
                    try:
                        code = ast.unparse(node)
                    except Exception:
                        code = ""
                    yield self._make_suspicion(
                        ctx, node.lineno, code,
                        f"Tuple unpacking expects {n_targets} parts from "
                        f"`.{method}()` but input may have fewer separators",
                        confidence=0.65,
                        pattern="split_unpack",
                        variable=ast.unparse(call) if call else "",
                    )

    def _could_be_empty(self, ctx, var_name):
        """Check if a variable could be an empty collection."""
        sym_list = ctx.symbols.get(var_name, [])
        for sym in sym_list:
            src = sym.assigned_from.lower()
            for pattern in self.COULD_BE_EMPTY_SOURCES:
                if pattern in src:
                    return True
            if "[" in src and "for" in src:
                return True
            if "(" in src:
                return True
        if not sym_list:
            return True
        return False

    def _is_inside_safe_loop(self, ctx, var_name, line):
        """
        Check if var[i] is inside a safe loop like:
          for i, item in enumerate(var):  -> var[i] safe
          for i in range(len(var)):       -> var[i] safe
        """
        for ln in range(max(0, line - 10), line):
            if ln >= len(ctx.source_lines):
                continue
            src = ctx.source_lines[ln].strip()
            # enumerate(var)
            if f"enumerate({var_name})" in src and src.startswith("for "):
                return True
            # range(len(var))
            if f"range(len({var_name}))" in src and src.startswith("for "):
                return True
            # for item in var: (then var[anything] inside is still valid)
            if src.startswith("for ") and f" in {var_name}:" in src:
                return True
        return False


# ================================================================
# 4. Data Leakage Detector
# ================================================================

class DataLeakageDetector(BaseDetector):
    category = BugCategory.DATA_LEAKAGE
    name = "DataLeakage"

    FIT_METHODS = {"fit_transform", "fit", "fit_predict"}
    SPLIT_FUNCTIONS = {"train_test_split", "KFold", "StratifiedKFold", "cross_val_score"}

    # Full-data statistics that leak if computed before split
    STAT_METHODS = {"mean", "std", "var", "median", "min", "max", "describe",
                    "value_counts", "nunique", "quantile", "corr", "cov"}

    def detect(self, ctx: AnalysisContext) -> Generator[Suspicion, None, None]:
        if not ctx.has_ml_imports:
            return

        split_line = None
        fit_calls = []
        stat_leak_lines = []
        target_leak_lines = []

        for node in ast.walk(ctx.tree):
            if not isinstance(node, ast.Call):
                continue

            call_name = ""
            if isinstance(node.func, ast.Name):
                call_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                call_name = node.func.attr

            # Detect split
            if call_name in self.SPLIT_FUNCTIONS:
                split_line = node.lineno

            # Detect fit/fit_transform
            if call_name in self.FIT_METHODS:
                fit_calls.append((node.lineno, call_name, ast.unparse(node)))

            # Detect full-data statistics used in feature engineering
            if call_name in self.STAT_METHODS and isinstance(node.func, ast.Attribute):
                try:
                    obj = ast.unparse(node.func.value)
                except Exception:
                    obj = ""
                if any(kw in obj for kw in ("df", "X", "data", "features")):
                    stat_leak_lines.append((node.lineno, call_name, obj))

            # Detect target leakage: groupby(...)[target].transform(...)
            if call_name == "transform" and isinstance(node.func, ast.Attribute):
                try:
                    chain = ast.unparse(node.func.value)
                except Exception:
                    chain = ""
                if "groupby" in chain and "target" in chain.lower():
                    target_leak_lines.append((node.lineno, chain))

        # Pattern 1: fit_transform before split
        if split_line:
            for ft_line, ft_method, ft_code in fit_calls:
                if ft_line < split_line:
                    yield self._make_suspicion(
                        ctx, ft_line, ft_code,
                        f"`{ft_method}()` called at line {ft_line} BEFORE "
                        f"train/test split at line {split_line} -- data leakage!",
                        confidence=0.9,
                        pattern="fit_before_split",
                        variable=ft_code,
                        context_hint=f"Move {ft_method} after split, fit only on training data",
                        split_line=split_line,
                    )

        # Pattern 2: Full-data statistics before split
        if split_line:
            for stat_line, stat_method, obj in stat_leak_lines:
                if stat_line < split_line:
                    yield self._make_suspicion(
                        ctx, stat_line,
                        ctx.source_lines[stat_line - 1].strip() if stat_line <= len(ctx.source_lines) else "",
                        f"`.{stat_method}()` on `{obj}` computed at line {stat_line} "
                        f"BEFORE split at line {split_line} -- statistics leak test data info",
                        confidence=0.75,
                        pattern="stat_before_split",
                        variable=obj,
                    )

        # Pattern 3: Target leakage through groupby transform
        for tl_line, chain in target_leak_lines:
            yield self._make_suspicion(
                ctx, tl_line,
                ctx.source_lines[tl_line - 1].strip() if tl_line <= len(ctx.source_lines) else "",
                f"Target variable used in feature engineering via `{chain}` -- target leakage!",
                confidence=0.85,
                pattern="target_leakage",
                variable=chain,
                context_hint="Features derived from target variable leak future information",
            )

        # Pattern 4: fit on full dataset with no visible split
        if split_line is None and fit_calls:
            for ft_line, ft_method, ft_code in fit_calls:
                # Skip Pipeline.fit() -- Pipeline handles fit properly
                if "Pipeline" in ft_code or "pipeline" in ft_code:
                    continue
                # Skip if args contain "train" -- already split
                if "train" in ft_code.lower():
                    continue
                for kw in ("X", "data", "df", "features", "dataset"):
                    if kw in ft_code:
                        yield self._make_suspicion(
                            ctx, ft_line, ft_code,
                            f"`{ft_method}()` on full dataset with no visible split -- possible leakage",
                            confidence=0.6,
                            pattern="fit_no_split_visible",
                        )
                        break


# ================================================================
# 5. Shape Mismatch Detector
# ================================================================

class ShapeMismatchDetector(BaseDetector):
    category = BugCategory.SHAPE_MISMATCH
    name = "ShapeMismatch"

    SHAPE_OPS = {"reshape", "view", "permute", "transpose", "unsqueeze", "squeeze", "expand"}
    MATMUL_OPS = {"matmul", "mm", "bmm", "dot", "einsum"}

    def detect(self, ctx: AnalysisContext) -> Generator[Suspicion, None, None]:
        if not ctx.has_dl_imports:
            return

        for node in ast.walk(ctx.tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue

            method = node.func.attr

            if method in self.SHAPE_OPS:
                args_str = ", ".join(ast.unparse(a) for a in node.args)
                yield self._make_suspicion(
                    ctx, node.lineno, ast.unparse(node),
                    f"Shape operation `{method}({args_str})` -- verify dimensions",
                    confidence=0.5,
                    pattern="shape_operation",
                )

            if method in self.MATMUL_OPS:
                yield self._make_suspicion(
                    ctx, node.lineno, ast.unparse(node),
                    f"Matrix operation `{method}()` -- verify inner dimensions match",
                    confidence=0.5,
                    pattern="matmul_operation",
                )

        # @ operator
        for node in ast.walk(ctx.tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                yield self._make_suspicion(
                    ctx, node.lineno, ast.unparse(node),
                    "Matrix multiply via @ -- verify dimensions",
                    confidence=0.5,
                    pattern="matmul_operator",
                )


# ================================================================
# 6. Resource Leak Detector
# ================================================================

class ResourceLeakDetector(BaseDetector):
    category = BugCategory.RESOURCE_LEAK
    name = "ResourceLeak"

    RESOURCE_OPENERS = {
        "open", "io.open",
        "gzip.open", "bz2.open",
        "zipfile.ZipFile", "tarfile.open",
        "tempfile.NamedTemporaryFile", "tempfile.TemporaryFile",
        "sqlite3.connect", "psycopg2.connect",
        "socket.socket", "urllib.request.urlopen",
        "paramiko.SSHClient", "ftplib.FTP",
    }

    def detect(self, ctx: AnalysisContext) -> Generator[Suspicion, None, None]:
        # Track which variables are opened resources
        with_targets = set()

        # Find all `with` targets -- these are properly managed
        for node in ast.walk(ctx.tree):
            if isinstance(node, ast.With):
                for item in node.items:
                    if item.optional_vars and isinstance(item.optional_vars, ast.Name):
                        with_targets.add(item.optional_vars.id)

        for node in ast.walk(ctx.tree):
            if not isinstance(node, ast.Assign):
                continue
            if not isinstance(node.value, ast.Call):
                continue

            call = node.value
            func_name = self._get_func_name(call)
            if not func_name:
                continue

            # Check if this is a resource opener
            is_opener = False
            for opener in self.RESOURCE_OPENERS:
                if func_name == opener or func_name.endswith(f".{opener}"):
                    is_opener = True
                    break
                # Also match: csv.DictReader(open(...))
                if opener == "open" and func_name == "open":
                    is_opener = True
                    break

            if not is_opener:
                continue

            # Get variable name
            target = node.targets[0]
            if isinstance(target, ast.Name):
                var_name = target.id
                if var_name in with_targets:
                    continue
                if self._has_close_call(ctx, var_name, node.lineno):
                    continue

                code = ctx.source_lines[node.lineno - 1].strip() if node.lineno <= len(ctx.source_lines) else ""
                yield self._make_suspicion(
                    ctx, node.lineno, code,
                    f"Resource `{var_name}` opened but never closed -- use `with` statement",
                    confidence=0.75,
                    pattern="no_context_manager",
                    variable=var_name,
                )

        # Pattern 2: Anonymous resources: csv.DictReader(open("file.csv"))
        for node in ast.walk(ctx.tree):
            if not isinstance(node, ast.Call):
                continue
            for arg in node.args:
                if isinstance(arg, ast.Call):
                    inner_name = self._get_func_name(arg)
                    if inner_name == "open":
                        # Check if this is inside a `with`
                        if not self._is_inside_with(ctx, node.lineno):
                            code = ctx.source_lines[node.lineno - 1].strip() if node.lineno <= len(ctx.source_lines) else ""
                            yield self._make_suspicion(
                                ctx, node.lineno, code,
                                f"Anonymous `open()` passed as argument -- file handle is never closed",
                                confidence=0.8,
                                pattern="anonymous_resource",
                                variable="open()",
                            )

    def _get_func_name(self, call):
        if isinstance(call.func, ast.Name):
            return call.func.id
        if isinstance(call.func, ast.Attribute):
            try:
                return ast.unparse(call.func)
            except Exception:
                return call.func.attr
        return ""

    def _has_close_call(self, ctx, var_name, assign_line):
        """Check if .close() is called on var_name after assignment."""
        for ln in range(assign_line, len(ctx.source_lines)):
            src = ctx.source_lines[ln].strip()
            if f"{var_name}.close()" in src:
                return True
        return False

    def _is_inside_with(self, ctx, line):
        """Check if a line is inside a with block."""
        for cf in ctx.control_flow:
            if cf["type"] == "With":
                if cf["line"] <= line <= (cf.get("end_line") or line):
                    return True
        return False


# ================================================================
# Detector Registry
# ================================================================

ALL_DETECTORS = [
    NoneDereferenceDetector(),
    DivisionByZeroDetector(),
    IndexOutOfBoundsDetector(),
    DataLeakageDetector(),
    ShapeMismatchDetector(),
    ResourceLeakDetector(),
]


def run_all_detectors(ctx: AnalysisContext) -> list[Suspicion]:
    """Run all detectors and return combined suspicions."""
    suspicions = []
    for detector in ALL_DETECTORS:
        try:
            for s in detector.detect(ctx):
                suspicions.append(s)
        except Exception as e:
            logger.warning(f"Detector {detector.name} failed: {e}")
    # Deduplicate by (category, line)
    seen = set()
    unique = []
    for s in suspicions:
        key = (s.category, s.location.line, s.variable)
        if key not in seen:
            seen.add(key)
            unique.append(s)
    return unique
