# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trace viewer API routes.

Uses otlp_store for trace storage/retrieval (OTLP JSON in SQLite).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import os
import tempfile
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

if TYPE_CHECKING:
    import litellm

import yaml
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from aster.unifiedllm.registry import resolve_api_key_from_config

from . import otlp_store
from .trace_models import TraceGroup

log = logging.getLogger(__name__)

router = APIRouter()

# Models config: look in cwd or env-provided path
_MODELS_CONFIG_ENV = os.environ.get("ASTER_MODELS_CONFIG")
if _MODELS_CONFIG_ENV is None:
    # Deprecated: AGENT006_MODELS_CONFIG carried the internal codename into the
    # public config surface. Honored for one release; prefer ASTER_MODELS_CONFIG.
    _legacy_models_config_env = os.environ.get("AGENT006_MODELS_CONFIG")
    if _legacy_models_config_env is not None:
        log.warning(
            "AGENT006_MODELS_CONFIG is deprecated and will be removed; "
            "use ASTER_MODELS_CONFIG instead."
        )
        _MODELS_CONFIG_ENV = _legacy_models_config_env
MODELS_CONFIG_FILE = Path(_MODELS_CONFIG_ENV) if _MODELS_CONFIG_ENV else Path.cwd() / "models.yaml"

CUSTOM_MODELS_FILE = Path.cwd() / "custom_models.json"
_CUSTOM_MODELS_LOCK = threading.Lock()

# Log requests that take longer than this threshold (ms).
_SLOW_REQUEST_MS = 200


def _log_timing(operation: str, elapsed_ms: float, details: str = ""):
    if elapsed_ms >= _SLOW_REQUEST_MS:
        log.warning("[slow] %s  %.0fms  %s", operation, elapsed_ms, details)
    else:
        log.info("%s  %.0fms  %s", operation, elapsed_ms, details)


# ============================================================================
# Playground Models and Configuration
# ============================================================================


_PLAYGROUND_MAX_BODY_BYTES = 4 * 1024 * 1024
_DEFAULT_PLAYGROUND_INFERENCE_TIMEOUT = 120.0


class InferenceRequest(BaseModel):
    """Request model for LLM inference."""

    messages: list[dict[str, Any]] = Field(min_length=1, max_length=500)
    model: str = Field(min_length=1, max_length=256)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=1, le=32768)


async def _enforce_playground_body_limit(request: Request) -> None:
    """Reject oversized playground inference payloads before buffering them."""
    raw_length = request.headers.get("content-length")
    if raw_length and raw_length.isdecimal() and int(raw_length) > _PLAYGROUND_MAX_BODY_BYTES:
        raise HTTPException(status_code=413, detail="Playground request payload too large")
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > _PLAYGROUND_MAX_BODY_BYTES:
            raise HTTPException(status_code=413, detail="Playground request payload too large")
        chunks.append(chunk)
    # Cache on Starlette Request so FastAPI body parsing reuses the already-read bytes.
    request._body = b"".join(chunks)


def _playground_inference_timeout() -> float:
    raw = os.environ.get("ASTER_VIEWER_INFERENCE_TIMEOUT", "").strip()
    if raw:
        try:
            value = float(raw)
            if math.isfinite(value) and value > 0:
                return value
        except ValueError:
            pass
    return _DEFAULT_PLAYGROUND_INFERENCE_TIMEOUT


class CustomModel(BaseModel):
    """Custom model configuration."""

    name: str
    model_id: str
    endpoint: str | None = None
    api_key_env: str | None = None


def load_models_config() -> dict:
    """Load models configuration from YAML file."""
    if MODELS_CONFIG_FILE.exists():
        with open(MODELS_CONFIG_FILE) as f:
            return yaml.safe_load(f) or {}
    return {}


def get_builtin_models() -> list[dict]:
    """Get built-in models from config."""
    config = load_models_config()
    models = []

    for model_id, model_info in config.get("models", {}).items():
        models.append(
            {
                "id": model_id,
                "name": model_info.get("name", model_id),
                "provider": model_info.get("provider", "unknown"),
                "endpoint": model_info.get("endpoint"),
                "api_key_env": model_info.get("api_key_env"),
            }
        )

    return models


def get_known_api_key_patterns() -> list[str]:
    """Get known API key patterns from config."""
    config = load_models_config()
    api_keys = set()

    for model_info in config.get("models", {}).values():
        if model_info.get("api_key_env"):
            api_keys.add(model_info["api_key_env"])

    api_keys.update(
        [
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "NVIDIA_API_KEY",
            "GOOGLE_API_KEY",
            "AZURE_OPENAI_API_KEY",
            "TOGETHER_API_KEY",
            "GROQ_API_KEY",
            "MISTRAL_API_KEY",
            "COHERE_API_KEY",
        ]
    )

    return sorted(api_keys)


# ============================================================================
# Playground Helper Functions
# ============================================================================


def load_custom_models() -> list[dict]:
    """Load custom models from file."""
    if CUSTOM_MODELS_FILE.exists():
        with open(CUSTOM_MODELS_FILE, encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return [model for model in data if isinstance(model, dict)]
    return []


def save_custom_models(models: list[dict]):
    """Atomically save custom models to file."""
    target = Path(CUSTOM_MODELS_FILE)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".custom_models.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(models, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _normalize_model_pair(model: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """Return a normalized ``(endpoint, api_key_env)`` pair from model config."""
    endpoint = model.get("endpoint")
    api_key_env = model.get("api_key_env")
    return (
        endpoint.strip() if isinstance(endpoint, str) and endpoint.strip() else None,
        api_key_env.strip() if isinstance(api_key_env, str) and api_key_env.strip() else None,
    )


def _trusted_playground_pairs() -> set[tuple[str | None, str | None]]:
    """Pairs declared by the server-side models file are trusted for playground use.

    Custom models are browser-controlled state. They may alias a pair already
    approved by the local operator in ``models.yaml`` or use provider defaults,
    but they must not invent a destination or env-var name.
    """
    pairs: set[tuple[str | None, str | None]] = {(None, None)}
    config = load_models_config()
    for model_info in config.get("models", {}).values():
        if isinstance(model_info, Mapping):
            pairs.add(_normalize_model_pair(model_info))
    return pairs


def _sanitize_custom_model(model: Mapping[str, Any]) -> dict[str, Any]:
    """Drop untrusted endpoint/key pairs from persisted browser-controlled models."""
    sanitized = dict(model)
    pair = _normalize_model_pair(model)
    if pair not in _trusted_playground_pairs():
        log.warning(
            "Ignoring untrusted playground model endpoint/api_key_env pair for model %r.",
            model.get("model_id"),
        )
        sanitized["endpoint"] = None
        sanitized["api_key_env"] = None
    else:
        sanitized["endpoint"], sanitized["api_key_env"] = pair
    return sanitized


def _validate_custom_model_pair(model: Mapping[str, Any]) -> None:
    pair = _normalize_model_pair(model)
    if pair not in _trusted_playground_pairs():
        raise HTTPException(
            status_code=400,
            detail=(
                "Custom models may only use endpoint/api_key_env pairs already declared "
                "in the server-side models config."
            ),
        )


# ============================================================================
# Trace API Endpoints (backed by otlp_store)
# ============================================================================


@router.get("/api/version")
async def get_version():
    """Get API version information."""
    return {
        "version": "3.0.0",
        "api_format": "otlp",
        "description": "OTLP JSON trace storage",
    }


class PaginatedTraceResponse(BaseModel):
    """Paginated response for trace groups."""

    traces: list[TraceGroup]
    total: int
    page: int
    limit: int
    has_more: bool


_TRACE_SORT_KEYS: dict[str, str] = {
    "name": "name",
    "event_count": "event_count",
    "size": "size",
    "modified": "modified",
}


@router.get("/api/traces")
def list_traces(
    page: int = 1,
    limit: int = 100,
    search: str | None = None,
    experiment: str | None = None,
    batch_id: str | None = None,
    sort_by: str | None = None,
    sort_dir: str = "desc",
) -> PaginatedTraceResponse:
    """List trace sessions with pagination."""
    overall_start = time.time()
    try:
        limit = max(1, min(limit, 500))
        page = max(1, page)

        sessions = otlp_store.list_sessions(experiment=experiment, batch_id=batch_id)
        sizes = otlp_store.get_session_sizes()

        groups = [
            TraceGroup(
                id=s["id"],
                name=s["name"],
                modified=s["modified"],
                size=sizes.get(s["id"], 0),
                event_count=s["span_count"],
                batch_id=s.get("batch_id"),
            )
            for s in sessions
        ]

        sort_field = _TRACE_SORT_KEYS.get(sort_by or "", "modified")
        reverse = sort_dir != "asc"

        def _sort_key(g: TraceGroup):
            val = getattr(g, sort_field)
            if sort_field == "modified":
                try:
                    return float(val)
                except TypeError, ValueError:
                    return 0.0
            if isinstance(val, (int, float)):
                return val
            return str(val).lower()

        groups.sort(key=_sort_key, reverse=reverse)

        if search:
            search_lower = search.lower()
            groups = [g for g in groups if search_lower in g.name.lower()]

        total = len(groups)
        start_idx = (page - 1) * limit
        end_idx = start_idx + limit
        paginated = groups[start_idx:end_idx]

        _log_timing(
            "/api/traces TOTAL",
            (time.time() - overall_start) * 1000,
            f"{len(paginated)}/{total} groups (page {page})",
        )
        return PaginatedTraceResponse(
            traces=paginated,
            total=total,
            page=page,
            limit=limit,
            has_more=end_idx < total,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error listing traces: {str(e)}") from e


@router.delete("/api/traces/{session_id:path}", status_code=204)
def delete_trace(session_id: str):
    """Delete a single trace (session) and its spans and annotations."""
    deleted = otlp_store.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Trace not found: {session_id}")


@router.delete("/api/traces", status_code=200)
def delete_all_traces(confirm: bool = False, batch_id: str | None = None):
    """Delete traces. Use ?batch_id=X to delete a batch, or ?confirm=true to delete all."""
    if batch_id:
        count = otlp_store.delete_sessions_by_batch(batch_id)
        return {"deleted": count, "batch_id": batch_id}
    if not confirm:
        raise HTTPException(
            status_code=400,
            detail="Must pass confirm=true to delete all traces (e.g. DELETE /api/traces?confirm=true)",
        )
    stats = otlp_store.delete_all_sessions()
    return {"deleted": stats}


@router.get("/api/experiments")
def list_experiments_api() -> list[str]:
    """List known experiment names."""
    return otlp_store.list_experiments()


@router.get("/api/trace-count")
def get_trace_count(session_id: str) -> dict:
    """Get span count for a specific session."""
    try:
        span_count = otlp_store.get_session_span_count(session_id)
        return {"path": session_id, "event_count": span_count}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}") from e


@router.get("/api/trace")
def get_trace(session_id: str, limit: int | None = None, offset: int = 0) -> dict:
    """Load a specific session's OTLP spans."""
    overall_start = time.time()
    if offset < 0:
        raise HTTPException(status_code=422, detail="offset must be >= 0")
    if limit is not None and limit < 1:
        raise HTTPException(status_code=422, detail="limit must be >= 1")
    try:
        spans, total_count = otlp_store.get_session_spans_page(
            session_id, limit=limit, offset=offset
        )
        has_more = (offset + len(spans) < total_count) if limit is not None else False

        result = {
            "format": "otlp",
            "path": session_id,
            "events": spans,
            "total_count": total_count,
            "has_more": has_more,
        }

        _log_timing(
            "/api/trace TOTAL",
            (time.time() - overall_start) * 1000,
            f"session={session_id}, returned={len(spans)}/{total_count}",
        )
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}") from e
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error loading session: {str(e)}") from e


@router.get("/api/trace/export")
def export_trace(session_id: str):
    """Export a trace as a downloadable .jsonl file (OTLP format + annotations)."""
    try:
        bodies = otlp_store.export_session_otlp(session_id)
        annotations = otlp_store.list_annotations(session_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e

    def generate():
        for body in bodies:
            yield json.dumps(body, separators=(",", ":")) + "\n"
        if annotations:
            yield json.dumps({"annotations": annotations}, separators=(",", ":")) + "\n"

    safe_name = (
        session_id.replace("/", "_")
        .replace("\\", "_")
        .replace('"', "_")
        .replace("\r", "")
        .replace("\n", "")
    )
    filename = f"{safe_name}.jsonl"
    disposition = f'attachment; filename="{filename}"'
    if not filename.isascii():
        disposition = (
            f"attachment; filename=\"trace.jsonl\"; filename*=UTF-8''{quote(filename, safe='')}"
        )
    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": disposition},
    )


@router.get("/api/trace/resource")
def get_trace_resource(session_id: str) -> dict:
    """Get OTLP resource attributes for a session."""
    try:
        resource = otlp_store.get_session_resource(session_id)
        return resource
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}") from e


@router.get("/api/experiment/{experiment_id}/traces")
def get_experiment_traces(experiment_id: str, limit: int = 200, offset: int = 0) -> dict:
    """Return spans for sessions in an experiment, bounded by limit/offset."""
    sessions = otlp_store.list_sessions(experiment=experiment_id)
    if not sessions:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")

    bounded_limit = max(1, min(limit, 500))
    bounded_offset = max(0, offset)
    page_sessions = sessions[bounded_offset : bounded_offset + bounded_limit]

    result_sessions = []
    for s in page_sessions:
        spans = otlp_store.get_session_spans(s["id"])
        result_sessions.append(
            {
                "session_id": s["id"],
                "span_count": s["span_count"],
                "spans": spans,
            }
        )

    return {
        "experiment": experiment_id,
        "sessions": result_sessions,
        "total_sessions": len(sessions),
        "has_more": bounded_offset + bounded_limit < len(sessions),
    }


@router.get("/api/config")
def get_config() -> dict:
    """Get current configuration."""
    stats = otlp_store.get_stats()
    return {
        "provider": "otlp_sqlite",
        "db_path": str(otlp_store.database_path()),
        "experiments": otlp_store.list_experiments(),
        "stats": stats,
    }


@router.get("/api/provider/status")
def get_provider_status() -> dict[str, Any]:
    """Get current provider status."""
    stats = otlp_store.get_stats()
    return {
        "provider_type": "otlp_sqlite",
        "sources": ["otlp"],
        "db_path": str(otlp_store.database_path()),
        "stats": stats,
    }


@router.get("/api/config/discovered")
def get_discovered_directories():
    """Get store info (legacy compat endpoint)."""
    return {
        "db_path": str(otlp_store.database_path()),
        "experiments": otlp_store.list_experiments(),
    }


# ============================================================================
# Playground API Endpoints
# ============================================================================


@router.get("/api/playground/models")
def get_playground_models():
    """Get available models for playground."""
    known_keys = get_known_api_key_patterns()
    available_keys = [key for key in known_keys if os.environ.get(key)]

    custom_models = [_sanitize_custom_model(model) for model in load_custom_models()]
    builtin_models = get_builtin_models()

    return {
        "builtin": builtin_models,
        "custom": custom_models,
        "available_api_keys": available_keys,
    }


@router.post("/api/playground/models")
def add_custom_model(model: CustomModel):
    """Add a custom model configuration."""
    _validate_custom_model_pair(model.model_dump())
    sanitized = _sanitize_custom_model(model.model_dump())

    with _CUSTOM_MODELS_LOCK:
        models = load_custom_models()
        if any(m["model_id"] == model.model_id for m in models):
            raise HTTPException(status_code=400, detail="Model with this ID already exists")
        models.append(sanitized)
        save_custom_models(models)

    return {"status": "success", "message": f"Model '{model.name}' added"}


@router.delete("/api/playground/models/{model_id:path}")
def delete_custom_model(model_id: str):
    """Delete a custom model configuration."""
    with _CUSTOM_MODELS_LOCK:
        models = load_custom_models()
        original_count = len(models)
        models = [m for m in models if m["model_id"] != model_id]
        if len(models) == original_count:
            raise HTTPException(status_code=404, detail="Model not found")
        save_custom_models(models)

    return {"status": "success", "message": "Model deleted"}


def get_model_config(model_id: str) -> dict | None:
    """Look up model configuration by ID."""
    config = load_models_config()
    if model_id in config.get("models", {}):
        model_info = config["models"][model_id]
        return {
            "endpoint": model_info.get("endpoint"),
            "api_key_env": model_info.get("api_key_env"),
        }

    custom_models = load_custom_models()
    for model in custom_models:
        if model.get("model_id") == model_id:
            model = _sanitize_custom_model(model)
            return {
                "endpoint": model.get("endpoint"),
                "api_key_env": model.get("api_key_env"),
            }

    return None


DEFAULT_SANDBOX_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "execute_python",
            "description": "Execute Python code and return the result",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The Python code to execute",
                    }
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "return_result",
            "description": "Return the final result to the user",
            "parameters": {
                "type": "object",
                "properties": {
                    "result": {
                        "type": "string",
                        "description": "The result to return",
                    }
                },
                "required": ["result"],
            },
        },
    },
]


def normalize_messages_for_api(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Transform messages to the format expected by OpenAI/litellm API."""
    normalized = []
    for msg in messages:
        new_msg = {"role": msg.get("role", "user")}

        content = msg.get("content")
        if content is not None:
            new_msg["content"] = content
        elif msg.get("role") == "assistant" and msg.get("tool_calls"):
            new_msg["content"] = None

        if msg.get("tool_calls") and msg.get("role") == "assistant":
            api_tool_calls = []
            for tc in msg["tool_calls"]:
                if "function" in tc and "type" in tc:
                    api_tool_calls.append(tc)
                else:
                    args = tc.get("arguments", {})
                    if isinstance(args, dict):
                        args_str = json.dumps(args)
                    else:
                        args_str = str(args)

                    api_tool_calls.append(
                        {
                            "id": tc.get("id", f"call_{len(api_tool_calls)}"),
                            "type": "function",
                            "function": {
                                "name": tc.get("name", "unknown"),
                                "arguments": args_str,
                            },
                        }
                    )
            new_msg["tool_calls"] = api_tool_calls

        if msg.get("tool_call_id"):
            new_msg["tool_call_id"] = msg["tool_call_id"]

        normalized.append(new_msg)

    return normalized


async def _close_stream_best_effort(stream: Any) -> None:
    close = getattr(stream, "aclose", None)
    if not callable(close):
        return
    try:
        res = close()
        if inspect.isawaitable(res):
            await asyncio.wait_for(asyncio.shield(res), timeout=2.0)
    except BaseException:
        log.debug("Failed to close playground response stream", exc_info=True)


async def _collect(
    response: litellm.ModelResponse | litellm.CustomStreamWrapper,
) -> litellm.ModelResponse:
    """Consume a streaming or non-streaming litellm response, always returning ModelResponse."""
    import litellm

    if isinstance(response, litellm.CustomStreamWrapper):
        try:
            chunks = [chunk async for chunk in response]  # type: ignore
        finally:
            await _close_stream_best_effort(response)
        result = litellm.stream_chunk_builder(chunks)
        if result is None:
            raise ValueError("stream_chunk_builder returned None for empty stream")
        if not isinstance(result, litellm.ModelResponse):
            raise TypeError(f"Expected ModelResponse, got {type(result)}")
        return result
    return response


@router.post(
    "/api/playground/inference",
    dependencies=[Depends(_enforce_playground_body_limit)],
)
async def run_inference(request: InferenceRequest):
    """Run LLM inference with the specified model and messages."""
    try:
        import litellm

        model_config = get_model_config(request.model)
        auth_enabled = bool(os.environ.get("ASTER_VIEWER_AUTH_TOKEN", "").strip())
        allow_unconfigured = os.environ.get(
            "ASTER_VIEWER_PLAYGROUND_ALLOW_UNCONFIGURED_MODELS", ""
        ).strip().lower() in {"1", "true", "yes"}
        if auth_enabled and not allow_unconfigured:
            server_models = load_models_config().get("models", {})
            is_server_configured = (
                isinstance(server_models, Mapping) and request.model in server_models
            )
            if not is_server_configured:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Model {request.model!r} is not configured on this viewer. "
                        "Add it to the server-side models config or set "
                        "ASTER_VIEWER_PLAYGROUND_ALLOW_UNCONFIGURED_MODELS=1."
                    ),
                )
        normalized_messages = normalize_messages_for_api(request.messages)
        timeout = _playground_inference_timeout()

        kwargs: dict[str, Any] = {
            "model": request.model,
            "messages": normalized_messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "timeout": timeout,
        }

        has_tool_calls = any(
            msg.get("tool_calls") for msg in normalized_messages if isinstance(msg, dict)
        )
        if has_tool_calls:
            kwargs["tools"] = list(DEFAULT_SANDBOX_TOOLS)
            if any(
                call["function"]["name"] == "python_cell"
                for message in normalized_messages
                for call in message.get("tool_calls", [])
            ):
                kwargs["tools"].append(
                    {
                        "type": "function",
                        "function": {**DEFAULT_SANDBOX_TOOLS[0]["function"], "name": "python_cell"},
                    }
                )

        if model_config and model_config.get("endpoint"):
            kwargs["api_base"] = model_config["endpoint"]
            kwargs["custom_llm_provider"] = "openai"

        if model_config:
            api_key = resolve_api_key_from_config(
                request.model,
                model_config,
                allowed_env_vars=get_known_api_key_patterns(),
            )
            if api_key:
                kwargs["api_key"] = api_key

        hard_timeout = timeout + min(5.0, timeout)
        deadline = time.monotonic() + hard_timeout
        response = await asyncio.wait_for(litellm.acompletion(**kwargs), timeout=hard_timeout)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            await _close_stream_best_effort(response)
            raise TimeoutError("Playground inference exceeded hard timeout")
        raw_response = await asyncio.wait_for(_collect(response), timeout=remaining)  # type: ignore[arg-type]

        choice = raw_response.choices[0]
        if not isinstance(choice, litellm.Choices):
            raise TypeError(f"Expected Choices, got {type(choice)}")
        message = choice.message
        reasoning_content = getattr(message, "reasoning_content", None)
        usage = getattr(raw_response, "usage", None)
        return {
            "status": "success",
            "response": {
                "role": message.role,
                "content": message.content,
                "tool_calls": (
                    [tc.model_dump() for tc in message.tool_calls] if message.tool_calls else None
                ),
                "reasoning_content": reasoning_content,
            },
            "usage": {
                "prompt_tokens": usage.prompt_tokens if usage is not None else None,
                "completion_tokens": usage.completion_tokens if usage is not None else None,
                "total_tokens": usage.total_tokens if usage is not None else None,
            },
            "model": raw_response.model,
        }
    except HTTPException:
        raise
    except TimeoutError as e:
        log.warning("Playground inference timed out for model %r", request.model)
        raise HTTPException(status_code=504, detail="Inference request timed out.") from e
    except ImportError as e:
        raise HTTPException(
            status_code=500,
            detail="litellm not installed. "
            "Install it in the environment running ASTER with: uv pip install litellm",
        ) from e
    except Exception as e:
        log.exception("Playground inference failed for model %r", request.model)
        raise HTTPException(
            status_code=500,
            detail="Inference failed; check viewer server logs for details.",
        ) from e
