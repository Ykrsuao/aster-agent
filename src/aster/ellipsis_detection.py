# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ellipsis detection utilities for agent method bodies.

This module provides functions to detect and extract code from functions
that use `...` as a marker for LLM code generation.

Functions:
    has_ellipsis_body: Check if function body ENDS with `...`
    has_ellipsis_marker: Check if a function body contains a generation ellipsis
    get_pre_ellipsis_code: Extract setup code before `...`
"""

import ast
import dis
import inspect
import textwrap
import tokenize
from collections.abc import Callable
from typing import Any


def _get_function_ast(func: Callable[..., Any]) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    """Get the AST node for a function.

    Handles both regular source-based functions and dynamically-generated ones
    that have _generated_source attached.

    Returns:
        The FunctionDef or AsyncFunctionDef node, or None if not found.
    """
    source = None

    # Try to get source from inspect
    try:
        source = inspect.getsource(func)
        source = textwrap.dedent(source)
    except (OSError, IndentationError, SyntaxError, tokenize.TokenError):
        # Fall back to _generated_source for dynamically generated functions
        if hasattr(func, "_generated_source"):
            source = getattr(func, "_generated_source")  # noqa: B009

    if source is None:
        return None

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    # Find the function definition in the AST
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == func.__name__:
                return node

    return None


def _get_body_without_docstring(
    body: list[ast.stmt],
) -> list[ast.stmt]:
    """Return function body with docstring removed if present."""
    if (
        len(body) > 0
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def _is_ellipsis_stmt(stmt: ast.stmt) -> bool:
    """Check if a statement is an ellipsis expression."""
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is ...
    )


def has_ellipsis_body(func: Callable[..., Any]) -> bool:
    """Check if a function body ends with `...` (ellipsis).

    This returns True if the function ends with ellipsis, even if there's
    other setup code before it (e.g., variable initialization).

    Args:
        func: Function to check

    Returns:
        True if body ends with ellipsis (may have code before it)
    """
    func_def = _get_function_ast(func)

    if func_def is not None:
        body = _get_body_without_docstring(func_def.body)

        if len(body) == 0:
            return False

        # Check if last statement is ellipsis
        return _is_ellipsis_stmt(body[-1])

    # For dynamically generated functions without source, check bytecode.
    # A body of just `...` (or docstring + `...`) returns None with no other
    # operations: RESUME -> LOAD_(COMMON_CONSTANT|CONST)(None) -> RETURN_VALUE
    # (wrapped with RETURN_GENERATOR/POP_TOP and StopIteration epilogue for async).
    try:
        ops = [(ins.opname, ins.argval) for ins in dis.get_instructions(func)]
        if len(ops) >= 2 and ops[0][0] == "RETURN_GENERATOR" and ops[1][0] == "POP_TOP":
            ops = ops[2:]
        if len(ops) >= 2 and ops[-2][0] == "CALL_INTRINSIC_1" and ops[-1][0] == "RERAISE":
            ops = ops[:-2]
        if len(ops) == 3 and ops[0][0] == "RESUME":
            load_op, load_val = ops[1]
            if (
                load_op in {"LOAD_CONST", "LOAD_COMMON_CONSTANT"}
                and load_val is None
                and ops[2][0] == "RETURN_VALUE"
            ):
                return True
        if len(ops) == 2 and ops[0][0] == "RESUME" and ops[1] == ("RETURN_CONST", None):
            return True
    except Exception:
        pass

    # If we can't determine, assume it's not ellipsis (safer default)
    return False


def has_ellipsis_marker(func: Callable[..., Any]) -> bool:
    """Return whether *func* contains an ellipsis generation marker.

    Generator functions need a broader check than :func:`has_ellipsis_body`:
    ``yield ...`` and ``yield from ...`` are natural spellings of an attempted
    generated stream. Ellipses used as values in annotations, indexing, or
    other expressions remain ordinary Python and are not markers.

    Ellipses inside nested functions or classes belong to those definitions,
    not to the outer function.
    """
    func_def = _get_function_ast(func)
    if func_def is not None:

        class _MarkerVisitor(ast.NodeVisitor):
            found = False

            def visit_Expr(self, node: ast.Expr) -> None:
                if _is_ellipsis_stmt(node):
                    self.found = True
                    return
                self.generic_visit(node)

            def visit_Yield(self, node: ast.Yield) -> None:
                if isinstance(node.value, ast.Constant) and node.value.value is ...:
                    self.found = True
                self.generic_visit(node)

            def visit_YieldFrom(self, node: ast.YieldFrom) -> None:
                if isinstance(node.value, ast.Constant) and node.value.value is ...:
                    self.found = True
                self.generic_visit(node)

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                return

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                return

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                return

            def visit_Lambda(self, node: ast.Lambda) -> None:
                return

        visitor = _MarkerVisitor()
        for stmt in _get_body_without_docstring(func_def.body):
            visitor.visit(stmt)
        return visitor.found

    # Dynamically created functions may not have source. Match only the direct
    # bytecode shapes for yielding Ellipsis, not uses such as ``items[...]``.
    try:
        instructions = list(dis.get_instructions(func))
        for index, current in enumerate(instructions):
            if current.opname != "LOAD_CONST" or current.argval is not ...:
                continue
            following = instructions[index + 1 : index + 5]
            if following and following[0].opname == "GET_YIELD_FROM_ITER":
                return True
            # Python 3.15 compiles `yield from ...` to GET_ITER -> LOAD_COMMON_CONSTANT(None) -> SEND -> YIELD_VALUE.
            if (
                len(following) >= 4
                and following[0].opname == "GET_ITER"
                and following[2].opname == "SEND"
                and following[3].opname == "YIELD_VALUE"
            ):
                return True
            for instruction in following[:2]:
                if instruction.opname == "YIELD_VALUE":
                    return True
                if instruction.opname not in {"ASYNC_GEN_WRAP", "CALL_INTRINSIC_1"}:
                    break
    except Exception:
        pass
    return has_ellipsis_body(func)


def get_pre_ellipsis_code(func: Callable[..., Any]) -> str | None:
    """Extract code before the `...` marker in a function body.

    Returns the setup code that appears between docstring and ellipsis,
    formatted as executable Python code.

    Args:
        func: Function to extract code from

    Returns:
        Python code string, or None if no pre-ellipsis code exists
    """
    func_def = _get_function_ast(func)
    if func_def is None:
        return None

    body = _get_body_without_docstring(func_def.body)

    if len(body) == 0:
        return None

    # Check if last statement is ellipsis
    if not _is_ellipsis_stmt(body[-1]):
        return None

    # Get statements before ellipsis
    pre_ellipsis = body[:-1]

    if len(pre_ellipsis) == 0:
        return None

    # Convert AST back to source code
    code_lines = [ast.unparse(stmt) for stmt in pre_ellipsis]
    return "\n".join(code_lines)
