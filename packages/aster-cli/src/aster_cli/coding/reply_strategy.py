# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep definite prose-only completions out of executable Python.

This is a routing check, not a Python interpreter or security boundary. Only
straight-line literals and simple bindings in this cell are recognized. Runtime
values and conditional/helper bodies retain normal CodeAct behavior.
"""

from __future__ import annotations

import ast
import copy
import json
from typing import TYPE_CHECKING, Any

from aster.context_blocks.models import CONTEXT_MANAGEMENT_GUIDANCE
from aster.events import ExecutionResult
from aster.strategies.codeact import CodeActStrategy
from aster.task_budget import current_task_budget, task_budget_activity
from aster_cli.coding.recovery import finish_action, require_recovery
from aster_cli.coding.steering import current_steering
from aster_cli.coding.verification import begin_verification, require_verification

if TYPE_CHECKING:
    from aster.strategies.base import RuntimeServices
    from aster.strategies.codeact import CodeActSession
    from aster.unifiedllm import Tool

_UNKNOWN = sentinel("_UNKNOWN")
_REPLY_GUIDANCE = (
    "Ordinary written answers must use the separate return_result tool, with "
    'JSON {"result": {"message": "...", "explanation": "..."}}; put message first. '
    "This Python cell was not executed. Run necessary work in execute_python first, "
    "then write your answer through the reply tool. Do not put a literal final answer "
    "in Python or send it with self.message immediately before finishing. "
    "Already computed values may still be returned directly from Python."
)


def _literal(node: ast.AST | None, bindings: dict[str, Any]) -> Any:
    """Recognize data syntax without evaluating expressions or reading runtime locals."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return bindings.get(node.id, _UNKNOWN)
    if isinstance(node, (ast.List, ast.Tuple)):
        values = [_literal(item, bindings) for item in node.elts]
        return _UNKNOWN if any(item is _UNKNOWN for item in values) else values
    if isinstance(node, ast.Dict):
        result = {}
        for key, value in zip(node.keys, node.values, strict=True):
            # Unpacking and non-string keys are outside the reply envelope.
            if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                return _UNKNOWN
            result[key.value] = _literal(value, bindings)
        return result
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"Done", "Waiting"}
        and not node.args
    ):
        return _keywords(node.keywords, bindings)
    return _UNKNOWN


def _keywords(keywords: list[ast.keyword], bindings: dict[str, Any]) -> Any:
    result = {}
    for item in keywords:
        value = _literal(item.value, bindings)
        if item.arg is None:
            return _UNKNOWN
        result[item.arg] = value
    return result


def _completion(node: ast.stmt, bindings: dict[str, Any]) -> Any:
    if isinstance(node, ast.Return):
        return _literal(node.value, bindings)
    if not (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "return_result"
    ):
        return _UNKNOWN
    call = node.value
    if len(call.args) == 1 and not call.keywords:
        return _literal(call.args[0], bindings)
    if call.args:
        return _UNKNOWN
    fields = _keywords(call.keywords, bindings)
    if isinstance(fields, dict) and set(fields) == {"result"}:
        return fields["result"]
    return fields


def _literal_message(node: ast.stmt, bindings: dict[str, Any]) -> bool:
    if not (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and isinstance(node.value.func.value, ast.Name)
        and node.value.func.value.id == "self"
        and node.value.func.attr == "message"
    ):
        return False
    call = node.value
    text = (
        _literal(call.args[0], bindings)
        if len(call.args) == 1
        else _keywords(call.keywords, bindings)
    )
    if isinstance(text, dict):
        text = text.get("text")
    return isinstance(text, str) and bool(text.strip())


def _has_plain_final_reply(code: str) -> bool:
    try:
        statements = ast.parse(code).body
    except SyntaxError, ValueError, RecursionError:
        # The regular code validator owns malformed or excessively nested code.
        return False
    bindings: dict[str, Any] = {}
    preceding_message = False
    try:
        for statement in statements:
            result = _completion(statement, bindings)
            if isinstance(result, dict):
                message = result.get("message")
                if isinstance(message, str) and message.strip():
                    return True
                # Only treat self.message as the final answer when completion has
                # no body. An unknown message may be a computed value, preceded
                # by an ordinary progress update.
                if (
                    preceding_message
                    and (message is None or isinstance(message, str) and not message.strip())
                    and isinstance(result.get("explanation"), str)
                ):
                    return True
            if isinstance(statement, ast.Assign) and all(
                isinstance(target, ast.Name) for target in statement.targets
            ):
                value = _literal(statement.value, bindings)
                if value is _UNKNOWN:
                    bindings.clear()
                for target in statement.targets:
                    assert isinstance(target, ast.Name)
                    bindings[target.id] = value
                preceding_message = False
            elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
                value = _literal(statement.value, bindings)
                if value is _UNKNOWN:
                    bindings.clear()
                bindings[statement.target.id] = value
                preceding_message = False
            elif _literal_message(statement, bindings):
                preceding_message = True
                # A message call may have host hooks; don't carry alias assumptions across calls.
                bindings.clear()
            else:
                # No branch analysis, helper evaluation, mutation tracking or cross-cell inference.
                bindings.clear()
                preceding_message = False
    except RecursionError:
        return False
    return False


class CodingReplyStrategy(CodeActStrategy):
    """CodeAct with a dedicated route for newly written final-answer prose."""

    def __init__(self, config=None, **kwargs):
        from aster.config import CodeActConfig

        config = config or CodeActConfig()
        config = config.model_copy(
            update={
                "preconditions": (
                    config.preconditions
                    if any(item is begin_verification for item in config.preconditions)
                    else (*config.preconditions, begin_verification)
                ),
                "postconditions": (
                    *(
                        item
                        for item in config.postconditions
                        if item is not require_recovery and item is not require_verification
                    ),
                    require_recovery,
                    require_verification,
                ),
            }
        )
        super().__init__(config=config, **kwargs)

    def get_block_order(self) -> list[str]:
        """Keep the shared coding prompt ahead of workspace-specific details."""
        return [
            *(key for key in super().get_block_order() or () if key != "sandbox"),
            "python_tools",
            "host_shell",
            "sandbox",
        ]

    async def execute(self, runtime: RuntimeServices, call: Any) -> Any:
        # An explicitly selected child model is still work for the parent's task.
        budget = current_task_budget() or getattr(runtime.agent, "_task_budget", None)
        async with task_budget_activity(budget):
            return await super().execute(runtime, call)

    def _tool_boundary_feedback(self, runtime: RuntimeServices) -> str | None:
        control = current_steering(runtime)
        if control is not None and control.pending:
            return (
                "Not executed: new user steering arrived. Read the new user message before "
                "choosing the next tool or final answer."
            )
        return None

    def _on_completion(self, runtime: RuntimeServices, value: Any) -> None:
        if (control := current_steering(runtime)) is not None:
            control.completed(value)

    def _handle_return_result(
        self,
        runtime: RuntimeServices,
        args: dict[str, Any],
        return_type: Any,
        session: CodeActSession,
        call: Any,
    ) -> tuple[Any, str | None]:
        # Also covers inline completion after an awaited Python/sandbox cell.
        if feedback := self._tool_boundary_feedback(runtime):
            return None, feedback
        value = args.get("result")
        if (
            getattr(runtime.agent, "_execution_control", None) is not None
            and isinstance(value, str)
            and return_type is not str
            and not (value.isidentifier() and value in session.session_locals)
        ):
            try:
                parsed = json.loads(value)
            except ValueError, TypeError:
                parsed = None
            if not isinstance(parsed, (dict, list)):
                return None, (
                    "Controlled sessions require return_result JSON data or an existing result "
                    "variable. Constructor expressions are not evaluated; use execute_python "
                    "for computation."
                )
        return super()._handle_return_result(runtime, args, return_type, session, call)

    async def strategy_instructions(self, runtime: RuntimeServices) -> str:
        method = getattr(getattr(runtime, "_current_method", None), "__name__", "")
        if method != "handle":
            return await super().strategy_instructions(runtime)
        return (
            "## Choose the next action\n\n"
            "For greetings, thanks, and general conversation, answer directly with the separate "
            "return_result JSON tool. Do not inspect the workspace or execute Python merely to "
            "prepare, ground, or personalize such a reply. Use tools when the user requests work "
            "or when the answer requires information not already available in the conversation. "
            "If a message combines a greeting with a task, complete the requested task; the "
            "greeting does not cancel it.\n\n"
            "## Strategy\n\n"
            "Use execute_python for repository work, tools, calculations and persistent locals. "
            "Use await directly, print/pprint to inspect results, and doc(obj) for capabilities. "
            "When a request needs tools, work until it is complete or genuinely needs user input. "
            "Use small execution cells and inspect each result before proceeding. "
            "Never claim a check passed without running it. For multi-step work, create todos "
            "and keep the active step and completed steps up to date. Begin substantial "
            "execution cells with a public first line `# Progress: <action and purpose>` "
            "in the user's language (one short line, up to 120 characters). The user can see "
            "this before execution. For longer tasks, share significant findings and next steps "
            "as you go. Use self.message() for standalone updates when appropriate. Keep "
            "progress factual and omit private reasoning and sensitive details.\n\n"
            "Finish with a tool call: return_result is itself a tool and can be your first call; "
            "execute_python is not a prerequisite. Plain text does not finish the task.\n\n"
            "## Final replies\n\n"
            "Use the separate return_result tool for every ordinary written final answer. "
            'Pass JSON {"result": {"message": "...", "explanation": "..."}} with message '
            "first so the host can display it while it is generated. Keep executable work in "
            "execute_python. Do not wrap a newly written answer in a Python string, Done(...) "
            "construction, or self.message(...) followed by completion.\n\n"
            "Already computed Python data can be returned directly with return_result(value); "
            "do not retype computed objects or make another model call just to rewrite them. "
            "Inspect tool results before writing your final answer.\n\n"
            "End the turn with exactly one return_result(...) using one of these result types:\n"
            "- Done(message=..., explanation=...): the request or user-requested stage is complete. "
            "message is the reply the host shows the user; explanation is a short status line. "
            "Add evidence=[...] for checks you ran.\n"
            "- NeedInput(question=...): you cannot continue without an answer. The host shows "
            "the question, so do not also send it with self.message(). Add options=[...] for a "
            "single choice, or a Python answer_type for structured input.\n"
            "- Waiting(message=..., explanation=..., on=[...]): a background job is still running; "
            "on names the job or channel. Do not use this to wait for the user's next message.\n\n"
            "## Helpers and delegation\n\n"
            "Define small helpers at cell level. Locals and imports persist across execute_python "
            "calls and live steering within the current task. A new task starts a fresh REPL; "
            "use self.vars or self.v to keep data across tasks. Use agent methods "
            "and bounded subagents when appropriate. For language tasks use model reasoning or "
            "a PredictStrategy helper, not keyword matching. Delegated tasks must be simpler "
            "than the current request.\n\n"
            f"{CONTEXT_MANAGEMENT_GUIDANCE}\n\n"
            f"## Restrictions\n\n{self._restrictions_text()}"
        )

    def _build_return_result_tool(self, return_type: Any, method_name: str) -> Tool:
        tool = super()._build_return_result_tool(return_type, method_name)
        if method_name == "handle":
            tool.description = (
                "Submit the completed turn using the result schema. For ordinary written replies, "
                "use this separate return_result tool and put result.message first so the host "
                "can display the text while it is generated. You can call this directly without "
                "first executing Python, including for greetings. Use execute_python for actual "
                "work; already computed Python objects may still be returned inline."
            )
        return tool

    async def _execute_code(
        self,
        runtime: RuntimeServices,
        code: str,
        builtins: dict[str, Any],
        session: CodeActSession,
        target_method_name: str,
        tool_call_id: str | None = None,
        output_metadata: dict[str, Any] | None = None,
    ) -> Any:
        if (
            target_method_name == "handle"
            and not (output_metadata or {}).get("prefill")
            and _has_plain_final_reply(code)
        ):
            return ExecutionResult(error=ValueError(_REPLY_GUIDANCE))
        file_executor = None
        control = getattr(runtime.agent, "_execution_control", None)
        if control is not None and not (output_metadata or {}).get("prefill"):
            prepare_file_edit = getattr(control, "file_edit_executor", None)
            host_path = getattr(session.sandbox_executor, "host_path", None)
            file_executor = (
                prepare_file_edit(code, timeout=self.config.cell_timeout, host_path=host_path)
                if callable(prepare_file_edit)
                and (session.sandbox_executor is None or callable(host_path))
                else None
            )
            if file_executor is None:
                reason = await control.authorize(code, tool_call_id=tool_call_id)
                if reason:
                    return ExecutionResult(error=PermissionError(reason))
            if feedback := self._tool_boundary_feedback(runtime):
                return ExecutionResult(error=RuntimeError(feedback))
            if file_executor is not None:
                # Keep the runtime's validation, middleware, hooks, and outputs.
                # This executor handles parsed file operations without evaluating
                # Python or reading the native/guest REPL's mutable bindings.
                session = copy.copy(session)
                session.sandbox_executor = file_executor
        journal = getattr(runtime.agent, "_action_journal", None)
        if (
            target_method_name != "handle"
            or (output_metadata or {}).get("prefill")
            or file_executor is not None
        ):
            # Trusted file adapters journal writes themselves and keep bounded
            # inspection available while recovery is pending.
            journal = None
        action_id = (
            journal.begin(
                "python.execute", "Generated Python cell", str(getattr(runtime.agent, "cwd", "."))
            )
            if journal is not None
            else None
        )
        try:
            result = await super()._execute_code(
                runtime,
                code,
                builtins,
                session,
                target_method_name,
                tool_call_id=tool_call_id,
                output_metadata=output_metadata,
            )
        except BaseException as error:
            finish_action(journal, action_id, error)
            raise
        finish_action(journal, action_id, result.error, requires_review=result.cancelled)
        return result
