# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpenAI Responses API UnifiedLLM client implementation."""

import copy
import logging
from collections.abc import Mapping
from typing import Any, Literal, cast

from pydantic import BaseModel

from aster.llm_types import (
    CacheBoundary,
    LLMResponse,
)
from aster.unifiedllm.cache_policy import (
    add_session_affinity_header,
    enable_openai_cache_breakpoints,
    reject_boundary_dict,
    wrap_responses_text,
)
from aster.unifiedllm.media_inputs import MediaInput, attachment_kind

from . import replay_state, response_parts
from . import unifiedllm as _unifiedllm_mod
from ._http_client import _ClientHttp, _track_llm_call
from ._provider_helpers import (
    _collect_responses_async,
    _finish_reason_for_tool_calls,
    _map_responses_finish_reason,
    _run_async_provider_call,
    _run_sync_provider_call,
    _validate_budget_retries,
)
from ._schema_tools import (
    Tool,
    _instantiate_output_model,
    _loose_response_schema,
    _responses_output_params,
    _strict_schema_valid,
    extract_and_parse_json,
)
from .errors import ProviderResponseError
from .http_config import HttpConfig
from .limits import REPLY_CAP_KEYS
from .retry import sync_retry, with_retry
from .retry_config import RetryConfig
from .streaming import emit_stream, stream_observed
from .unifiedllm import UnifiedLLM

logger = logging.getLogger(__name__)


class ResponsesClient(UnifiedLLM):
    def __init__(
        self,
        model: str,
        retry_config: RetryConfig | None = None,
        http_config: HttpConfig | None = None,
        cache_breakpoint: Literal["auto", "openai"] | None = "auto",
        *,
        media_inputs: list[MediaInput] | tuple[MediaInput, ...] | None = None,
        context_window: int | None = None,
        **config,
    ):
        """
        Initialize ResponsesClient.

        Mirrors CompletionClient so the Responses API path gets the same retry,
        HTTP, and cache-control behaviour. Accepting these as named parameters
        also keeps them out of ``self.config`` — otherwise they would leak into
        ``litellm.responses()`` as bogus API params.

        Args:
            model: The model identifier (e.g., "openai/gpt-5.3-codex").
            retry_config: Optional retry configuration for API-level retries.
                          Defaults to RetryConfig(), which retries transient endpoint
                          failures such as rate limits, server errors, timeouts,
                          disconnects, and unreachable endpoints. Pass
                          RetryConfig(max_retries=0, rate_limit_extra_retries=0) to
                          disable endpoint retries.
            http_config: Optional per-client HTTP connection-pool and timeout
                         settings. Applied only to THIS client's requests (its
                         own httpx client is passed to litellm per call). No
                         global state and no monkey-patching of httpx.
            cache_breakpoint: Default ``"auto"`` maps a rendered boundary with
                eligible stable input to checkpoints on supported model routes,
                retaining provider implicit caching. Caller cache options win.
                Without a usable boundary, leaves provider-default caching unchanged.
                ``None`` disables ASTER markers, not the provider's implicit cache.
                Anthropic cache mapping is supported by CompletionClient only.
                ``"openai"`` defaults to explicit-only mode; without eligible
                stable input it warns and sends no checkpoint. Caller mode wins.
            media_inputs: Explicit allowed inputs: image, audio, video, pdf.
                Absent/empty is text-only. PDF means application/pdf only.
            context_window: Optional model context-window metadata used for local
                context budgeting. It is never sent to the inference API.
            **config: Additional configuration passed to litellm (api_key, api_base, etc.)
        """
        if cache_breakpoint not in {None, "auto", "openai"}:
            raise ValueError("ResponsesClient cache_breakpoint must be 'auto', 'openai', or None")
        super().__init__(model, media_inputs=media_inputs, context_window=context_window, **config)
        self.retry_config = retry_config or RetryConfig()
        self.cache_breakpoint = cache_breakpoint
        self._init_http(_ClientHttp.for_responses, http_config)

    def _prepare_call_config(self, overrides: dict[str, Any]) -> dict[str, Any]:
        params = super()._prepare_call_config(overrides)
        caps = REPLY_CAP_KEYS & params.keys()
        if caps:
            params["max_output_tokens"] = params.pop(next(iter(caps)))
        return params

    def _convert_tool_to_schema(self, tool: Tool) -> dict[str, Any]:
        """Convert Tool object to Responses API schema format."""
        schema_loose = tool.get_parameter_schema()
        required = schema_loose.get("required", [])
        properties = schema_loose.get("properties", {})
        use_strict = len(required) >= len(properties)

        if use_strict:
            schema = tool.get_parameter_schema(strict=True)
            if not _strict_schema_valid(schema):
                logger.warning(
                    "[ResponsesClient] Tool '%s' has parameters that cannot satisfy "
                    "strict-mode schema requirements (e.g. Any type, untyped properties). "
                    "Falling back to non-strict mode.",
                    tool.name,
                )
                schema = _loose_response_schema(schema_loose)
                use_strict = False
        else:
            schema = _loose_response_schema(schema_loose)

        return {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": schema,
            "strict": use_strict,
        }

    def call(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Sync version: Call LLM and parse response.

        Accepts public message dictionaries and LLMResponse objects. Stored turns
        are projected here. Leading system messages become `instructions` unless
        the cache policy keeps them in the input for a reusable checkpoint.
        """
        from ._litellm import litellm

        call_config = self._prepare_call_config(kwargs)
        self._validate_request_config("input", call_config)
        effective_model = self._effective_model(call_config)
        self._validate_cache_breakpoint_model(effective_model)
        state_scope = replay_state.replay_scope(effective_model, "responses", call_config)
        native_encrypted_reasoning = replay_state.native_encrypted_reasoning_expected(
            call_config, state_scope
        )
        input_messages, instructions, openai_checkpoints = self._prepare_input(
            self._prepare_media_messages(messages, call_config),
            state_scope,
            effective_model,
            native_encrypted_reasoning,
            media_inputs=self._request_media_inputs(call_config),
            call_config=call_config,
        )

        self._validate_implemented_media(input_messages, call_config)

        api_params = {
            "model": self.model,
            "truncation": "disabled",
            **call_config,
            "input": input_messages,
        }
        if openai_checkpoints:
            enable_openai_cache_breakpoints(
                api_params,
                default_mode="explicit" if self.cache_breakpoint == "openai" else "implicit",
            )

        if instructions:
            api_params["instructions"] = instructions

        if "base_url" in api_params:
            api_params["api_base"] = api_params.pop("base_url")

        if tools:
            api_params["tools"] = [self._convert_tool_to_schema(tool) for tool in tools]
            api_params["tool_choice"] = "auto"
            api_params["parallel_tool_calls"] = False

        if output_model is not None:
            api_params.update(_responses_output_params(output_model))

        replay_state.add_encrypted_reasoning_include(
            api_params, state_scope, native_encrypted_reasoning=native_encrypted_reasoning
        )
        add_session_affinity_header(api_params)

        http_client = self._http
        assert http_client is not None
        if http_client.sync_client is not None:
            api_params.setdefault("client", http_client.sync_client)
        _validate_budget_retries(api_params)

        def _make_call():
            raw_response = _run_sync_provider_call(
                lambda: cast("litellm.ResponsesAPIResponse", litellm.responses(**api_params))
            )
            self._raise_failed_response(raw_response)
            return raw_response

        # Track LLM call for debugging (visible via SIGUSR2 if aster debug handler installed)
        with _track_llm_call(model=effective_model, endpoint=self.config.get("api_base")):
            raw_response = (
                sync_retry(_make_call, config=self.retry_config)
                if self.retry_config
                else _make_call()
            )

        usage = _unifiedllm_mod._extract_usage(raw_response)
        if usage:
            _unifiedllm_mod._record_llm_metric("token_usage", usage)
            _unifiedllm_mod._update_token_calibration(
                effective_model,
                input_messages,
                usage,
                tools=api_params.get("tools"),
                instructions=api_params.get("instructions"),
            )

        return self._response_from_output(
            raw_response, state_scope, usage, output_model, native_encrypted_reasoning
        )

    async def acall(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Async version: Call LLM and parse response.

        Accepts public message dictionaries and LLMResponse objects. Stored turns
        are projected here. Leading system messages become `instructions` unless
        the cache policy keeps them in the input for a reusable checkpoint.
        """
        from ._litellm import litellm

        call_config = self._prepare_call_config(kwargs)
        self._validate_request_config("input", call_config)
        effective_model = self._effective_model(call_config)
        self._validate_cache_breakpoint_model(effective_model)
        state_scope = replay_state.replay_scope(effective_model, "responses", call_config)
        native_encrypted_reasoning = replay_state.native_encrypted_reasoning_expected(
            call_config, state_scope
        )
        input_messages, instructions, openai_checkpoints = self._prepare_input(
            self._prepare_media_messages(messages, call_config),
            state_scope,
            effective_model,
            native_encrypted_reasoning,
            media_inputs=self._request_media_inputs(call_config),
            call_config=call_config,
        )

        self._validate_implemented_media(input_messages, call_config)

        api_params = {
            "model": self.model,
            "truncation": "disabled",
            **call_config,
            "input": input_messages,
        }
        if openai_checkpoints:
            enable_openai_cache_breakpoints(
                api_params,
                default_mode="explicit" if self.cache_breakpoint == "openai" else "implicit",
            )

        if instructions:
            api_params["instructions"] = instructions

        if "base_url" in api_params:
            api_params["api_base"] = api_params.pop("base_url")

        if tools:
            api_params["tools"] = [self._convert_tool_to_schema(tool) for tool in tools]
            api_params["tool_choice"] = "auto"
            api_params["parallel_tool_calls"] = False

        if output_model is not None:
            api_params.update(_responses_output_params(output_model))

        replay_state.add_encrypted_reasoning_include(
            api_params, state_scope, native_encrypted_reasoning=native_encrypted_reasoning
        )
        add_session_affinity_header(api_params)

        http_client = self._http
        assert http_client is not None
        if http_client.async_client is not None:
            api_params.setdefault("client", http_client.async_client)
        _validate_budget_retries(api_params)

        async def _make_call():
            async def call_provider():
                emit_stream("reset")
                if stream_observed():
                    api_params.setdefault("stream", True)
                return await _collect_responses_async(await litellm.aresponses(**api_params))

            raw_response = await _run_async_provider_call(
                call_provider,
                request_timeout=self._http_config.request_timeout,
            )
            # Settle reported usage before turning a failed response into a retryable error.
            self._raise_failed_response(raw_response)
            return raw_response

        # Track LLM call for debugging (visible via SIGUSR2 if aster debug handler installed)
        with _track_llm_call(model=effective_model, endpoint=self.config.get("api_base")):
            raw_response = (
                await with_retry(_make_call, config=self.retry_config)
                if self.retry_config
                else await _make_call()
            )

        usage = _unifiedllm_mod._extract_usage(raw_response)
        if usage:
            _unifiedllm_mod._record_llm_metric("token_usage", usage)
            _unifiedllm_mod._update_token_calibration(
                effective_model,
                input_messages,
                usage,
                tools=api_params.get("tools"),
                instructions=api_params.get("instructions"),
            )

        return self._response_from_output(
            raw_response, state_scope, usage, output_model, native_encrypted_reasoning
        )

    def _prepare_input(
        self,
        messages,
        state_scope,
        model,
        native_encrypted_reasoning=False,
        *,
        media_inputs=None,
        call_config=None,
    ):
        """Choose cache markers only after canonical turn projection."""
        input_messages, instructions = self._transform_messages(
            messages, state_scope, native_encrypted_reasoning, media_inputs=media_inputs
        )
        return self._prepare_cache_boundary(
            input_messages,
            responses=True,
            model=model,
            instructions=instructions,
            call_config=call_config,
        )

    def _response_from_output(
        self, raw_response, scope, usage, output_model, native_encrypted_reasoning=False
    ):
        parts = response_parts.capture_parts(
            raw_response.output, scope, native_encrypted_reasoning=native_encrypted_reasoning
        )
        response = LLMResponse(
            raw_response=raw_response,
            parts=parts,
            replay_scope=scope if any(part.native for part in parts) else None,
            usage=usage,
            finish_reason=_map_responses_finish_reason(raw_response),
        )
        if response.tool_calls:
            response.finish_reason = _finish_reason_for_tool_calls(response.finish_reason)
        elif output_model:
            try:
                response.parsed = _instantiate_output_model(
                    output_model, extract_and_parse_json(response.content)
                )
            except Exception as exc:
                try:
                    exc._aster_raw_response = response  # type: ignore[attr-defined]
                except AttributeError, TypeError:
                    pass
                raise
        return response

    @staticmethod
    def _raise_failed_response(raw_response) -> None:
        if getattr(raw_response, "status", None) == "failed":
            error = getattr(raw_response, "error", None)
            message = (
                error.get("message")
                if isinstance(error, Mapping)
                else getattr(error, "message", None)
            )
            code = error.get("code") if isinstance(error, Mapping) else getattr(error, "code", None)
            raise ProviderResponseError(code, message)

    @staticmethod
    def _transform_content_blocks(blocks, text_kind="input_text"):
        """Project documented public slots, preserving request-owned metadata."""
        result = copy.deepcopy(blocks)
        for block in result:
            if block.get("type") == "text":
                block["type"] = text_kind
            elif block.get("type") == "image_url":
                image = block["image_url"]
                if isinstance(image, dict):
                    if not image.get("url"):
                        raise ValueError("image_url dict has no 'url'")
                    block["image_url"] = image["url"]
                    if image.get("detail"):
                        block["detail"] = image["detail"]
                block["type"] = "input_image"
            elif block.get("type") == "file":
                file = block.get("file")
                if not isinstance(file, Mapping):
                    raise ValueError(
                        "Responses file content requires a nested 'file' mapping; "
                        "use {'type': 'file', 'file': {...}} or a native "
                        "{'type': 'input_file', ...} block."
                    )
                if not any(file.get(key) for key in ("file_data", "file_id", "file_url")):
                    raise ValueError(
                        "Responses file mapping requires file_data, file_id or file_url."
                    )
                block.pop("file")
                block.update(
                    {
                        key: value
                        for key, value in file.items()
                        if key in {"detail", "file_data", "file_id", "file_url", "filename"}
                    }
                )
                block["type"] = "input_file"
            elif block.get("type") == "input_file":
                # A MIME hint only tells the media check that a file_id is a PDF;
                # input_file has no such field, so strict endpoints reject it.
                for key in ("mime_type", "media_type", "format"):
                    block.pop(key, None)
        return result

    def _transform_messages(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        state_scope: str | None = None,
        native_encrypted_reasoning: bool = False,
        *,
        media_inputs=None,
    ) -> tuple[list[dict[str, Any] | CacheBoundary], str | None]:
        """Expand turns at dispatch; only leading system messages become instructions."""
        instructions: list[str] = []
        transformed: list[dict[str, Any] | CacheBoundary] = []
        leading_system = True
        for original in messages:
            if not isinstance(original, Mapping):
                raise TypeError("Each message must be a mapping or LLMResponse.")
            # Moving a later system message to instructions would reorder history.
            leading_system = leading_system and original.get("role") == "system"
            if isinstance(original, LLMResponse):
                transformed.extend(
                    response_parts.project_turn(
                        original,
                        state_scope,
                        native_encrypted_reasoning=native_encrypted_reasoning,
                        media_inputs=media_inputs,
                    )
                )
                continue
            if isinstance(original, CacheBoundary):
                transformed.append(original)
                continue
            msg = dict(original)
            reject_boundary_dict(msg)
            replay_state.reject_native_message(msg, state_scope)
            if isinstance(msg.get("content"), list) and any(
                not isinstance(block, dict) for block in msg["content"]
            ):
                raise TypeError("Message content blocks must be dictionaries.")
            if leading_system:
                content = msg.get("content")
                if isinstance(content, list):
                    if any(
                        block.get("type") not in {"text", "input_text"}
                        or not isinstance(block.get("text"), str)
                        for block in content
                    ):
                        raise ValueError(
                            "Leading system content requires text blocks with string text."
                        )
                    content = "".join(block["text"] for block in content)
                if content:
                    instructions.append(content)
            elif msg.get("role") == "tool":
                if not isinstance(msg.get("tool_call_id"), str):
                    raise ValueError("Tool result requires a string 'tool_call_id'.")
                content = msg.get("content", "")
                cache_control = msg.get("cache_control")
                if isinstance(content, list):
                    cache_control = next(
                        (block["cache_control"] for block in content if "cache_control" in block),
                        cache_control,
                    )
                    if any(attachment_kind(block) for block in content):
                        output = self._transform_content_blocks(content)
                    else:
                        output = [
                            wrap_responses_text("".join(block.get("text", "") for block in content))
                        ]
                else:
                    output = [wrap_responses_text(content)]
                # Same stability rationale as the input_text wrapping below --
                # a plain string here (including "") would render differently
                # than its cache-marked list form once this tool result
                # becomes history; apply_cache_policy's marker wraps a string
                # unconditionally, so this must too.
                item = {
                    "type": "function_call_output",
                    "call_id": msg["tool_call_id"],
                    "output": output,
                }
                if cache_control:
                    # This is caller-owned mutable metadata, not retained native
                    # state. Keep request mutations isolated from future sends.
                    item["cache_control"] = copy.deepcopy(cache_control)
                transformed.append(item)
            elif msg.get("role") == "assistant" and (
                msg.get("tool_calls") or msg.get("reasoning_content")
            ):
                # Public input accepts content blocks, unlike normalized Chat
                # output. Preserve those blocks directly rather than passing
                # them through the provider-response capture contract.
                reasoning = msg.get("reasoning_content")
                if reasoning is not None and not isinstance(reasoning, str):
                    raise ValueError("Assistant reasoning_content must be a string.")
                if reasoning:
                    transformed.append({"role": "assistant", "content": reasoning})
                content = msg.get("content")
                if content is not None and not isinstance(content, (str, list)):
                    raise ValueError("Assistant content must be a string or list of blocks.")
                if content:
                    content = copy.deepcopy(content)
                    if isinstance(content, list):
                        for block in content:
                            if block.get("type") == "text":
                                block["type"] = "output_text"
                    transformed.append({"role": "assistant", "content": content})
                for call in msg.get("tool_calls") or []:
                    function = call["function"]  # Shape checked by reject_native_message.
                    if not all(
                        isinstance(value, str)
                        for value in (
                            call.get("id"),
                            function.get("name"),
                            function.get("arguments"),
                        )
                    ):
                        raise ValueError("Tool call id, name and arguments must be strings.")
                    transformed.append(
                        {
                            "type": "function_call",
                            "call_id": call["id"],
                            "name": function["name"],
                            "arguments": function["arguments"],
                        }
                    )
            else:
                # Raw dictionaries are mutable caller input. We rewrite nested
                # block types here and the SDK may mutate them again; detach the
                # containers once. deepcopy shares immutable strings (including
                # encoded images). LLMResponse took the projection path above,
                # so this does not copy its retained reasoning blobs.
                item = copy.deepcopy(msg)
                if isinstance(item.get("content"), str):
                    # Always emit input_text/output_text blocks in list form so a
                    # message's wire shape is stable whether or not it happens to
                    # be the one apply_cache_policy marks with a cache breakpoint
                    # this turn. A plain string (including "") would flip to a
                    # marked block on the turn it's cached and back to a bare
                    # string the next turn, breaking the provider's
                    # stable-prefix cache match -- apply_cache_policy's marker
                    # wraps a string unconditionally, so this must too.
                    kind = "output_text" if item.get("role") == "assistant" else "input_text"
                    item["content"] = [wrap_responses_text(item["content"], kind)]
                for slot in ("content", "output"):
                    if isinstance(item.get(slot), list):
                        item[slot] = self._transform_content_blocks(
                            item[slot],
                            "output_text" if item.get("role") == "assistant" else "input_text",
                        )
                if item.get("type") == "function_call_output" and isinstance(
                    item.get("output"), str
                ):
                    # Same stability rationale as the tool-message conversion
                    # branch above -- an already-native function_call_output
                    # (not converted from a role="tool" message) took this
                    # generic path unwrapped, so it still flipped shape
                    # (including "", per apply_cache_policy's unconditional
                    # string wrap) whenever apply_cache_policy marked it.
                    item["output"] = [wrap_responses_text(item["output"])]
                transformed.append(item)
        return transformed, "\n\n".join(instructions) or None

    def _extract_text_from_output(self, response: Any) -> str:
        if hasattr(response, "output_text") and response.output_text:
            return response.output_text
        if hasattr(response, "output"):
            return replay_state.responses_output_text(response.output)
        return ""
