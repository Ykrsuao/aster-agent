# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""JSON extraction, Tool wrapper, and provider JSON schema sanitization helpers."""

import annotationlib
import copy
import inspect
import json
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, RootModel

from aster.llm_types import CacheBoundary, LLMResponse

from ._http_client import _record_llm_metric

logger = logging.getLogger(__name__)

def extract_and_parse_json(text: str) -> dict[str, Any]:
    """Extract and parse JSON from text, with multiple fallback strategies"""
    original_text = text
    text = text.strip()

    markdown_pattern = r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n?```"
    markdown_match = re.fullmatch(markdown_pattern, text, re.DOTALL)
    if markdown_match:
        _record_llm_metric("json_fence_removed")
        text = markdown_match.group(1).strip()

    # Strip leading/trailing markdown bold/italic markers (* or **)
    text_before = text
    text = re.sub(r"^\*{1,3}\s*", "", text)
    text = re.sub(r"\s*\*{1,3}$", "", text)
    if text != text_before:
        _record_llm_metric("json_markdown_bold_stripped")

    if not text:
        raise json.JSONDecodeError(
            f"Empty text after processing. Original: `{original_text[:200]}` ...", original_text, 0
        )

    try:
        return json.loads(text)
    except json.JSONDecodeError as first_error:
        if "[...]" in text or '"..."' in text or ": ..." in text:
            raise json.JSONDecodeError(
                "JSON contains abbreviations/ellipsis ([...] or \"...\" or ': ...'). "
                "You MUST provide the complete, unabbreviated JSON. Do not truncate or use placeholders. "
                "Write out ALL values in full.",
                text,
                first_error.pos,
            ) from first_error

    json_match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.DOTALL)
    if json_match:
        try:
            result = json.loads(json_match.group(0))
            _record_llm_metric("json_nested_extraction")
            return result
        except json.JSONDecodeError:
            pass

    text_before = text
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", text)
    if text != text_before:
        _record_llm_metric("json_control_chars_removed")
    text_before = text
    text = re.sub(r'\\(?!["\\/bfnrt]|u[0-9a-fA-F]{4})', r"\\\\", text)
    if text != text_before:
        _record_llm_metric("json_escape_fixed")

    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        preview = text[:500] if len(text) > 500 else text
        raise json.JSONDecodeError(
            f"Failed to parse JSON after multiple cleanup attempts. Text preview: {preview}",
            text,
            e.pos,
        ) from e


def _resolve_schema_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve $ref references by inlining $defs definitions.

    Pydantic generates $ref/$defs for nested models. LLM APIs need
    flat schemas with type on every property. This inlines all
    references and removes $defs.
    """
    defs = schema.get("$defs", {})
    if not defs:
        return schema

    def _inline(node, _resolving=frozenset()):
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref_path = node["$ref"]
            if ref_path.startswith("#/$defs/"):
                def_name = ref_path[len("#/$defs/") :]
                if def_name in _resolving:
                    return {"type": "object"}  # break cycle for recursive models
                if def_name in defs:
                    return _inline(dict(defs[def_name]), _resolving | {def_name})
            # Unresolvable $ref (not in $defs or non-local) — replace with generic object
            # since LLM providers don't support $ref in tool schemas
            return {"type": "object"}
        result = {}
        for k, v in node.items():
            if k == "$defs":
                continue
            elif k == "properties" and isinstance(v, dict):
                result[k] = {pk: _inline(pv, _resolving) for pk, pv in v.items()}
            elif k in ("items", "additionalProperties") and isinstance(v, dict):
                result[k] = _inline(v, _resolving)
            elif k in ("anyOf", "oneOf", "allOf") and isinstance(v, list):
                result[k] = [_inline(i, _resolving) if isinstance(i, dict) else i for i in v]
            else:
                result[k] = v
        # Unwrap single-item allOf (Pydantic wraps $ref in allOf when Field has description)
        if "allOf" in result and len(result["allOf"]) == 1:
            merged = dict(result["allOf"][0])
            del result["allOf"]
            # Preserve sibling keys (e.g., description) alongside the unwrapped schema
            for k, v in result.items():
                if k not in merged:
                    merged[k] = v
            result = merged
        return result

    return _inline(schema)


def _strip_schema_noise(schema: dict[str, Any], *, strict: bool = False) -> dict[str, Any]:
    """Strip Pydantic noise (title, default) from a JSON schema recursively.

    These fields are auto-generated by Pydantic but add no value for LLM APIs
    and cause strict-mode rejections on some providers.

    When ``strict=True`` (OpenAI Responses API / Chat Completions strict mode):
    - Forces ``additionalProperties: false`` on every object type
    - Ensures every object has ``properties`` and ``required`` keys
    - Strips extra keys not in the strict-mode allowlist
    """
    STRIP_KEYS = frozenset({"title", "default"})
    # Strict mode only allows these keys (OpenAI spec)
    STRICT_ALLOWED = frozenset(
        {
            "type",
            "description",
            "enum",
            "const",
            "properties",
            "required",
            "items",
            "additionalProperties",
            "anyOf",
            "oneOf",
            "allOf",
        }
    )

    def _strip(node):
        if not isinstance(node, dict):
            return node
        if strict:
            cleaned = {k: v for k, v in node.items() if k in STRICT_ALLOWED}
        else:
            cleaned = {k: v for k, v in node.items() if k not in STRIP_KEYS}
        if "properties" in cleaned:
            cleaned["properties"] = {k: _strip(v) for k, v in cleaned["properties"].items()}
        if "items" in cleaned and isinstance(cleaned["items"], dict):
            cleaned["items"] = _strip(cleaned["items"])
        if "additionalProperties" in cleaned and isinstance(cleaned["additionalProperties"], dict):
            cleaned["additionalProperties"] = _strip(cleaned["additionalProperties"])
        for key in ("anyOf", "oneOf", "allOf"):
            if key in cleaned and isinstance(cleaned[key], list):
                cleaned[key] = [_strip(i) if isinstance(i, dict) else i for i in cleaned[key]]
        if strict and cleaned.get("type") == "object":
            cleaned["additionalProperties"] = False
            cleaned.setdefault("properties", {})
            cleaned["required"] = list(cleaned["properties"].keys())
        return cleaned

    return _strip(schema)


def _clean_schema(schema: dict[str, Any], *, strict: bool = False) -> dict[str, Any]:
    """Clean a Pydantic-generated JSON schema for LLM tool use.

    1. Resolves $ref/$defs inline (providers need flat schemas)
    2. Strips title/default noise (Pydantic artifacts, no LLM value)
    3. Ensures top-level structure has type/properties/required
    4. When ``strict=True``: enforces OpenAI strict-mode constraints
       (additionalProperties: false everywhere, properties+required on all objects)
    """
    resolved = _resolve_schema_refs(schema)
    cleaned = _strip_schema_noise(resolved, strict=strict)
    # Ensure standard top-level structure
    result = {
        "type": cleaned.get("type", "object"),
        "properties": cleaned.get("properties", {}),
        "required": cleaned.get("required", []),
    }
    if strict:
        result["additionalProperties"] = False
    return result


def _strict_schema_valid(schema: dict[str, Any]) -> bool:
    """Check whether a schema satisfies OpenAI strict-mode requirements.

    Every property node must have a ``type`` key (or ``anyOf``/``oneOf``),
    and every object must have ``required`` listing ALL property keys.
    Returns False if any node violates these constraints.
    """

    def _check(node: dict[str, Any]) -> bool:
        if not isinstance(node, dict):
            return True
        # A property node needs type or a union discriminator
        if (
            "type" not in node
            and "anyOf" not in node
            and "oneOf" not in node
            and "allOf" not in node
        ):
            return False
        # Object nodes: required must list every property key
        if (
            node.get("type") == "object"
            and "properties" in node
            and set(node.get("required", [])) != set(node["properties"].keys())
        ):
            return False
        # Array nodes: strict mode requires typed `items`. Strict cleaning drops
        # prefixItems (tuples) and other non-allowlisted array keywords, which can
        # leave an array with no usable `items` — the Responses API then rejects
        # "array schema missing items". Treat such arrays as strict-invalid so the
        # caller falls back to a Responses-safe non-strict schema. See issue 232.
        if node.get("type") == "array":
            items = node.get("items")
            if not isinstance(items, dict) or not any(
                k in items for k in ("type", "anyOf", "oneOf", "allOf", "enum", "const")
            ):
                return False
        for v in node.get("properties", {}).values():
            if isinstance(v, dict) and not _check(v):
                return False
        if isinstance(node.get("items"), dict) and not _check(node["items"]):
            return False
        for key in ("anyOf", "oneOf", "allOf"):
            for item in node.get(key, []):
                if isinstance(item, dict) and not _check(item):
                    return False
        return True

    return _check(schema)


@dataclass
class Tool:
    """Standardized tool representation across all LLM APIs

    Clean design: Either provide parameters_model (Pydantic) or it's auto-generated from callable.

    - parameters_model: Pydantic model defining parameter schema (recommended)
    - If None, auto-generates from callable's signature
    - Preserves all type information (Union, nested models, TypedDict, etc.)
    """

    name: str
    description: str
    callable: Callable
    parameters_model: type[BaseModel] | None = None  # Pydantic model for parameters

    def get_parameter_schema(self, *, strict: bool = False) -> dict[str, Any]:
        """Get the JSON schema for parameters.

        If parameters_model is provided, use its schema.
        Otherwise, auto-generate from callable signature.

        The returned schema has $ref resolved inline and Pydantic noise
        (title, default) stripped — clean for any LLM provider.

        Args:
            strict: When True, enforce OpenAI strict-mode constraints
                (additionalProperties: false everywhere, all objects need
                properties+required).
        """
        if self.parameters_model is not None:
            schema = self.parameters_model.model_json_schema()
        else:
            schema = self._auto_generate_raw_schema()

        return _clean_schema(schema, strict=strict)

    def _auto_generate_raw_schema(self) -> dict[str, Any]:
        """Auto-generate parameter schema from callable signature."""
        from pydantic import create_model

        sig = inspect.signature(self.callable, annotation_format=annotationlib.Format.FORWARDREF)
        field_definitions = {}

        for param_name, param in sig.parameters.items():
            if param_name == "self":
                continue

            param_type = param.annotation if param.annotation != inspect.Parameter.empty else str
            default = ... if param.default == inspect.Parameter.empty else param.default

            field_definitions[param_name] = (param_type, default)

        if not field_definitions:
            # No parameters
            return {"type": "object", "properties": {}, "required": []}

        # Create temporary Pydantic model
        TempModel = create_model(f"{self.name}_params", **field_definitions)
        return TempModel.model_json_schema()


def create_tool_from_callable(tool_callable: Callable) -> Tool:
    """Extract Tool metadata from a Python function

    Creates a Tool with auto-generated parameter schema from the callable's signature.
    """
    docstring = tool_callable.__doc__ or f"Call the {tool_callable.__name__} function"

    # Let Tool auto-generate the schema from the callable
    return Tool(
        name=tool_callable.__name__,
        description=docstring,
        callable=tool_callable,
        parameters_model=None,  # Will auto-generate from signature
    )


# --- Bedrock JSON schema sanitization (gl-134) ---
# Bedrock Claude rejects schemas with certain JSON schema keywords.
# We strip/fix these for Bedrock models and rely on Pydantic's client-side
# validation instead.
#
# Source of truth: AWS ML Blog "Structured outputs on Amazon Bedrock"
# https://aws.amazon.com/blogs/machine-learning/structured-outputs-on-amazon-bedrock-schema-compliant-ai-responses/
# The blog lists numerical constraints, string constraints, and
# additionalProperties != false as "Not supported". As of 2025-04-21,
# numerical + maxItems actively 400; string constraints are silently
# accepted today but could be tightened at any time (like the numerical
# constraints were on Apr 20), so we strip them defensively.

_BEDROCK_STRIP_KEYWORDS = frozenset(
    {
        # Numerical — actively rejected (HTTP 400)
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        # Array — actively rejected (HTTP 400). maxItems, plus prefixItems
        # (heterogeneous tuples) and uniqueItems (sets): Bedrock's
        # output_config.format.schema reports these "not supported". Stripping
        # them degrades the schema to a plain array; PredictStrategy still
        # validates the exact tuple/set type client-side. See issue 232.
        "maxItems",
        "prefixItems",
        "uniqueItems",
        # String — blog says unsupported; currently accepted but stripped
        # defensively to avoid the next silent enforcement tightening.
        "minLength",
        "maxLength",
        "pattern",
    }
)


def _is_bedrock_model(model: str) -> bool:
    """Return True if the model string routes to AWS Bedrock."""
    m = model.lower()
    return "bedrock" in m or "/aws/" in m or m.startswith("aws/")


def _is_anthropic_model(model: str) -> bool:
    """Return True if the model is served by Anthropic (direct or via Bedrock).

    Used to gate features that are only meaningful for Anthropic's API,
    such as the explicit ``cache_control`` markers that don't affect
    OpenAI's automatic byte-prefix cache.

    Bedrock routes are only counted as Anthropic when the model id
    actually mentions Anthropic or Claude — otherwise we'd over-match
    Bedrock-hosted Titan/Cohere/Llama, which don't use the marker.
    """
    m = model.lower()
    if "anthropic" in m or m.startswith(("claude/", "claude-")):
        return True
    return _is_bedrock_model(model) and "claude" in m


def _sanitize_schema_for_bedrock(schema: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy *schema* and strip/fix keywords unsupported by Bedrock.

    Bedrock Claude rejects:
    - Numerical: minimum, maximum, exclusiveMinimum, exclusiveMaximum, multipleOf
    - String: minLength, maxLength, pattern (docs say unsupported; stripped defensively)
    - Array: maxItems (rejected), minItems > 1 (only 0 and 1 allowed)
    - Object: additionalProperties set to anything other than false

    Assumes Pydantic v2 schema output shapes. Does not recurse into
    prefixItems, patternProperties, or dependentSchemas (Pydantic v2
    does not emit these for typical models).
    """
    schema = copy.deepcopy(schema)
    _strip_unsupported_keys(schema)
    return schema


def _strip_unsupported_keys(node: Any) -> None:
    """Recursively fix unsupported Bedrock keywords in a schema node in-place."""
    if not isinstance(node, dict):
        return

    # Strip keywords that Bedrock rejects outright
    for key in list(node.keys()):
        if key in _BEDROCK_STRIP_KEYWORDS:
            del node[key]

    # minItems: Bedrock only accepts 0 or 1; clamp higher values to 1
    if "minItems" in node and isinstance(node["minItems"], int) and node["minItems"] > 1:
        node["minItems"] = 1

    # additionalProperties: Bedrock only accepts false
    if "additionalProperties" in node and node["additionalProperties"] is not False:
        node["additionalProperties"] = False

    # Recurse into sub-schemas
    for key in ("properties", "$defs", "definitions"):
        if key in node and isinstance(node[key], dict):
            for v in node[key].values():
                _strip_unsupported_keys(v)
    if "items" in node and isinstance(node["items"], dict):
        _strip_unsupported_keys(node["items"])
    for key in ("allOf", "anyOf", "oneOf"):
        if key in node and isinstance(node[key], list):
            for item in node[key]:
                _strip_unsupported_keys(item)
    if "not" in node and isinstance(node["not"], dict):
        _strip_unsupported_keys(node["not"])


# OpenAI structured-output (json_schema) supports only this keyword subset. Anything
# else (uniqueItems, prefixItems, minItems/maxItems, pattern, format, numeric bounds, …)
# is rejected outright — even in non-strict mode. We strip to this set when sending a
# non-strict schema for return types that cannot satisfy strict mode.
_RESPONSE_SCHEMA_ALLOWED_KEYS = frozenset(
    {
        "type",
        "description",
        "enum",
        "const",
        "properties",
        "required",
        "items",
        "additionalProperties",
        "anyOf",
        "oneOf",
        "allOf",
    }
)


def _schema_strict_compatible(schema: dict[str, Any]) -> bool:
    """Return True if *schema* can be expressed under OpenAI strict structured outputs.

    Strict mode cannot represent several JSON Schema shapes that Pydantic emits for
    perfectly valid Python return types:

    - **free-form objects** (``dict[str, T]`` / bare ``dict``) — strict requires
      ``additionalProperties: false`` and every key declared in ``properties``;
    - **untyped arrays** (bare ``list``) — strict requires ``items`` with a type;
    - **heterogeneous tuples** (``tuple[int, str]``) — emitted as ``prefixItems``;
    - **unique arrays** (``set[T]``) — emitted with ``uniqueItems``.

    When this returns False the caller falls back to a non-strict json_schema so the
    request is accepted; PredictStrategy still validates the parsed output against the
    real Pydantic model (with retries) client-side.

    Note: callers pass the ``_resolve_schema_refs`` output, whose cycle-breaking turns
    recursive models into a property-less ``{"type": "object"}``. Such models therefore
    classify as incompatible and take the (safe) non-strict path — the request still
    succeeds and the value is validated client-side; only the schema hint is loosened.
    """

    def _has_type(node: Any) -> bool:
        # A schema node is "typed" (expressible in strict mode) if it declares a type
        # or a union/enum discriminator. Pydantic emits an empty ``{}`` for untyped
        # members (bare ``list`` items, ``Any``), which strict mode rejects.
        return isinstance(node, dict) and any(
            k in node for k in ("type", "anyOf", "oneOf", "allOf", "enum", "const")
        )

    def _check(node: Any) -> bool:
        if not isinstance(node, dict):
            return True
        # Untyped node (Pydantic emits ``{}`` for ``Any`` / untyped members). Strict
        # mode requires a type on every node, so route these to the non-strict path.
        if not _has_type(node):
            return False
        node_type = node.get("type")
        if node_type == "object":
            extra = node.get("additionalProperties")
            if isinstance(extra, dict) or extra is True:
                return False  # free-form dict
            if "properties" not in node:
                return False  # free-form object with no declared keys
        if node_type == "array":
            if "prefixItems" in node:
                return False  # heterogeneous tuple
            if node.get("uniqueItems"):
                return False  # set
            if not _has_type(node.get("items")):
                return False  # untyped / bare list
        for value in node.get("properties", {}).values():
            if not _check(value):
                return False
        if isinstance(node.get("items"), dict) and not _check(node["items"]):
            return False
        if isinstance(node.get("additionalProperties"), dict) and not _check(
            node["additionalProperties"]
        ):
            return False
        for key in ("anyOf", "oneOf", "allOf"):
            for item in node.get(key, []):
                if isinstance(item, dict) and not _check(item):
                    return False
        return True

    return _check(schema)


def _loose_response_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Reduce *schema* to the OpenAI-supported keyword subset for a non-strict request.

    Resolves ``$ref``/``$defs`` and recursively drops keywords OpenAI rejects
    (``uniqueItems``, ``prefixItems``, ``minItems``/``maxItems``, ``pattern``, numeric
    bounds, Pydantic ``title``/``default`` noise, …). The result is intentionally loose:
    it guides the model, while PredictStrategy enforces the exact type client-side.
    """
    resolved = _resolve_schema_refs(schema)

    def _strip(node: Any) -> Any:
        if not isinstance(node, dict):
            return node
        out = {k: v for k, v in node.items() if k in _RESPONSE_SCHEMA_ALLOWED_KEYS}
        if "properties" in out and isinstance(out["properties"], dict):
            out["properties"] = {k: _strip(v) for k, v in out["properties"].items()}
        if isinstance(out.get("items"), dict):
            out["items"] = _strip(out["items"])
        if isinstance(out.get("additionalProperties"), dict):
            out["additionalProperties"] = _strip(out["additionalProperties"])
        for key in ("anyOf", "oneOf", "allOf"):
            if isinstance(out.get(key), list):
                out[key] = [_strip(i) if isinstance(i, dict) else i for i in out[key]]
        # The Azure Responses endpoint rejects "object schema missing properties" and
        # "array schema missing items" even in non-strict mode. Supply empty defaults so
        # free-form dicts and tuples (which legitimately omit these) are accepted; an
        # empty schema means "any", matching the loose intent.
        if out.get("type") == "object" and "properties" not in out:
            out["properties"] = {}
        if out.get("type") == "array" and "items" not in out:
            out["items"] = {}
        return out

    return _strip(resolved)


def _maybe_sanitize_response_format(
    model: str, output_model: type[BaseModel]
) -> type[BaseModel] | dict[str, Any]:
    """Choose the response_format payload for *output_model* per provider.

    - **Bedrock**: always a sanitized strict json_schema dict (unchanged).
    - **Other providers** (OpenAI/Azure/NIM chat completions): return the Pydantic model
      as-is so litellm builds a strict json_schema — UNLESS the schema cannot satisfy
      strict mode (free-form dict, bare/untyped list, tuple, set), in which case we send
      a non-strict json_schema so the request is accepted. See issue 232.
    """
    if _is_bedrock_model(model):
        schema = _sanitize_schema_for_bedrock(output_model.model_json_schema())
        return {
            "type": "json_schema",
            "json_schema": {
                "name": output_model.__name__,
                "strict": True,
                "schema": schema,
            },
        }

    raw_schema = output_model.model_json_schema()
    if _schema_strict_compatible(_resolve_schema_refs(raw_schema)):
        return output_model

    return {
        "type": "json_schema",
        "json_schema": {
            "name": output_model.__name__,
            "strict": False,
            "schema": _loose_response_schema(raw_schema),
        },
    }


def _responses_output_params(output_model: type[BaseModel]) -> dict[str, Any]:
    """Structured-output params for the Responses API (``litellm.responses``).

    The Responses API is the strict-mode counterpart of chat completions'
    ``_maybe_sanitize_response_format``. litellm's ``text_format`` convenience builds a
    *strict* ``text.format`` json_schema from the Pydantic model, which the API rejects
    for free-form dicts, bare/untyped lists, tuples, and sets (see issue 232).

    - strict-compatible schema → ``{"text_format": output_model}`` (litellm builds strict);
    - otherwise → an explicit non-strict ``text.format`` so the request is accepted.
      litellm passes a provided ``text`` through verbatim (``text_format`` is then ignored).
      PredictStrategy still validates the parsed output against the real model client-side.
    """
    raw_schema = output_model.model_json_schema()
    if _schema_strict_compatible(_resolve_schema_refs(raw_schema)):
        return {"text_format": output_model}
    return {
        "text": {
            "format": {
                "type": "json_schema",
                "name": output_model.__name__,
                "strict": False,
                "schema": _loose_response_schema(raw_schema),
            }
        }
    }


# Bedrock/Anthropic reject messages containing tool_call blocks when no tools= param
# is set. litellm.modify_params=True should add a dummy tool, but doesn't work in all
# code paths (e.g. litellm router). We detect and handle this ourselves.
_DUMMY_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "_placeholder",
        "description": "Placeholder tool (not callable).",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}


def _needs_dummy_tool(model: str) -> bool:
    """Return True if the model's provider requires tools= when tool_calls are present."""
    model_lower = model.lower()
    # Bedrock models come in many prefix forms: "bedrock/", "aws/anthropic/bedrock-...", etc.
    if _is_bedrock_model(model):
        return True
    # Direct Anthropic API calls
    return model_lower.startswith(("anthropic/", "anthropic."))


def _messages_have_tool_calls(
    messages: Sequence[dict[str, Any] | LLMResponse | CacheBoundary],
) -> bool:
    """Return True if any message contains tool_call blocks."""
    for msg in messages:
        if msg.get("role") == "assistant":
            if msg.get("tool_calls"):
                return True
            # Anthropic-style: content list with tool_use blocks
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        return True
    return False


def _instantiate_output_model(output_model: type[BaseModel], json_data: Any) -> BaseModel:
    """Instantiate a Pydantic model from parsed JSON data.

    Handles both regular BaseModel (kwargs) and RootModel (positional arg).
    RootModel is used for dict/list return types where the value is returned directly.
    """
    if issubclass(output_model, RootModel):
        # RootModel takes the value directly as a positional argument
        return output_model(json_data)
    else:
        # Regular BaseModel takes kwargs
        return output_model(**json_data)


