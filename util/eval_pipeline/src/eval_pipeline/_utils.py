# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared utilities for the evaluation pipeline."""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import quote


def model_key(model_id: str | None) -> str:
    """Keep the provider in IDs and escape file separators, including literal percent signs."""
    return quote(model_id or "default", safe="")


def trace_session_id(
    agent_class: str, model: str | None, method: str, sample_id: str, experiment: str | None
) -> str:
    """Keep trace paths bounded and distinct even on case-insensitive filesystems."""
    identity = json.dumps([agent_class, model, method, sample_id, experiment])
    suffix = hashlib.sha256(identity.encode()).hexdigest()[:16]
    prefix = f"{agent_class}_{model_key(model)}_{method}_{sample_id}"
    return f"{quote(prefix, safe='%')[:150]}_{suffix}"


def validate_run_options(
    *, parallel: int, runs: int, batch_size: int | None, limit: int | None
) -> None:
    for name, value in (("parallel", parallel), ("runs", runs), ("batch_size", batch_size)):
        if value is not None and value < 1:
            raise ValueError(f"{name} must be at least 1")
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")


def sync_trace_backend(base_url: str) -> None:
    """Require an explicit commit acknowledgement before scoring a sample."""
    request = urllib.request.Request(f"{base_url.rstrip('/')}/v1/sync", method="POST")
    try:
        with urllib.request.urlopen(request, timeout=35) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        with error:
            detail = error.read(2048).decode("utf-8", errors="replace")
        raise RuntimeError(f"Trace sync failed (HTTP {error.code}): {detail}") from error
    if not isinstance(result, dict) or result.get("synced") is not True:
        raise RuntimeError(f"Trace sync failed: {result}")


def classify_error_type(error_msg: str | None) -> str | None:
    """Classify error type from error message string.

    Since we only have the error message (not the original exception),
    we classify based on common patterns.
    """
    if not error_msg:
        return None

    error_lower = error_msg.lower()

    if "memory soft limit" in error_lower:
        return "MemoryWarning"
    if "memoryerror" in error_lower or ("memory" in error_lower and "limit" in error_lower):
        return "MemoryError"
    if "timeout" in error_lower:
        return "TimeoutError"
    if "connection" in error_lower or "network" in error_lower:
        return "ConnectionError"
    if "permission" in error_lower or "access denied" in error_lower:
        return "PermissionError"
    if "not found" in error_lower or "does not exist" in error_lower:
        return "NotFoundError"
    if "validation" in error_lower or "invalid" in error_lower:
        return "ValidationError"
    if "syntax" in error_lower or "parse" in error_lower:
        return "SyntaxError"
    if "import" in error_lower or "module" in error_lower:
        return "ImportError"
    if "type" in error_lower and "error" in error_lower:
        return "TypeError"
    if "attribute" in error_lower:
        return "AttributeError"
    if "key" in error_lower and "error" in error_lower:
        return "KeyError"
    if "index" in error_lower and ("error" in error_lower or "out of" in error_lower):
        return "IndexError"

    return "ExecutionError"


def merge_eval_metadata(
    config_test_meta: dict[str, str | int | float | bool] | None,
    task_meta: dict[str, Any] | None,
) -> dict[str, str | int | float | bool]:
    """Merge eval metadata from config+test level with task-level metadata.

    Merge order: config+test < task (task-level overrides).
    Only scalar values (str, int, float, bool) from task metadata are included.
    """
    merged: dict[str, str | int | float | bool] = {}
    if config_test_meta:
        merged |= config_test_meta
    if task_meta:
        for k, v in task_meta.items():
            if isinstance(v, (str, int, float, bool)):
                merged[k] = v
    return merged


def sanitize_for_json(value: Any) -> Any:
    """Sanitize a value for JSON serialization.

    Converts non-serializable types (like coroutines) to string representations.
    This prevents serialization errors when the agent returns un-awaited coroutines.
    """
    import inspect

    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(v) for v in value]
    if isinstance(value, dict):
        return {k: sanitize_for_json(v) for k, v in value.items()}
    if inspect.iscoroutine(value):
        value.close()
        return (
            f"<unawaited coroutine: {value.__name__ if hasattr(value, '__name__') else 'unknown'}>"
        )
    if inspect.isgenerator(value) or inspect.isasyncgen(value):
        return f"<generator: {type(value).__name__}>"

    try:
        import json

        json.dumps(value)
        return value
    except TypeError, ValueError:
        return str(value)
