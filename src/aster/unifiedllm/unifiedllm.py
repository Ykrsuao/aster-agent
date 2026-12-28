# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import copy
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from functools import partial
from importlib import import_module
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from aster.llm_types import (
    AssistantReasoning,
    AssistantText,
    CacheBoundary,
    LLMResponse,
)
from aster.llm_types import (
    LLMUsage as LLMUsage,
)
from aster.llm_types import (
    ToolCall as ToolCall,
)
from aster.task_budget import (
    TaskBudgetError,
    current_task_budget,
)
from aster.task_budget import (
    task_budget_activity as task_budget_activity,
)
from aster.unifiedllm.cache_policy import (
    add_session_affinity_header,
    apply_cache_policy,
    enable_openai_cache_breakpoints,
    reject_legacy_cache_config,
)
from aster.unifiedllm.cache_policy import (
    reject_boundary_dict as reject_boundary_dict,
)
from aster.unifiedllm.cache_policy import (
    wrap_responses_text as wrap_responses_text,
)
from aster.unifiedllm.media_inputs import (
    MediaInput,
    filter_media_messages,
    validate_media_inputs,
)
from aster.unifiedllm.media_inputs import (
    attachment_kind as attachment_kind,
)

from . import replay_state
from . import response_parts as response_parts
from ._http_client import (
    _HAS_DEBUG_HANDLER as _HAS_DEBUG_HANDLER,
)
from ._http_client import (
    _ClientHttp as _ClientHttp,
)
from ._http_client import _defer_http
from ._http_client import (
    _llm_call_context as _llm_call_context,
)
from ._http_client import (
    _llm_metrics_callback as _llm_metrics_callback,
)
from ._http_client import (
    _record_admission_observation as _record_admission_observation,
)
from ._http_client import (
    _record_llm_metric as _record_llm_metric,
)
from ._http_client import (
    _track_llm_call as _track_llm_call,
)
from ._provider_helpers import (
    _NATIVE_OUTPUT_CONTRACT as _NATIVE_OUTPUT_CONTRACT,
)
from ._provider_helpers import (
    _USAGE_COUNTERS as _USAGE_COUNTERS,
)
from ._provider_helpers import (
    _acheck_native_output_request as _acheck_native_output_request,
)
from ._provider_helpers import (
    _await_provider_task as _await_provider_task,
)
from ._provider_helpers import (
    _budget_usage as _budget_usage,
)
from ._provider_helpers import (
    _check_native_output_request as _check_native_output_request,
)
from ._provider_helpers import (
    _collect_async as _collect_async,
)
from ._provider_helpers import (
    _collect_responses_async as _collect_responses_async,
)
from ._provider_helpers import (
    _collect_sync as _collect_sync,
)
from ._provider_helpers import (
    _complete_stream_usage as _complete_stream_usage,
)
from ._provider_helpers import (
    _consume_async_provider_result as _consume_async_provider_result,
)
from ._provider_helpers import (
    _current_admission_controller as _current_admission_controller,
)
from ._provider_helpers import (
    _extract_reasoning_and_usage as _extract_reasoning_and_usage,
)
from ._provider_helpers import (
    _extract_think_tags as _extract_think_tags,
)
from ._provider_helpers import (
    _extract_usage as _extract_usage,
)
from ._provider_helpers import (
    _extract_xml_tool_calls as _extract_xml_tool_calls,
)
from ._provider_helpers import (
    _finish_reason_for_tool_calls as _finish_reason_for_tool_calls,
)
from ._provider_helpers import (
    _item_field as _item_field,
)
from ._provider_helpers import (
    _map_completion_finish_reason as _map_completion_finish_reason,
)
from ._provider_helpers import (
    _map_responses_finish_reason as _map_responses_finish_reason,
)
from ._provider_helpers import (
    _reported_stream_tokens as _reported_stream_tokens,
)
from ._provider_helpers import (
    _ResponseUsageObservation as _ResponseUsageObservation,
)
from ._provider_helpers import (
    _run_admitted_attempt as _run_admitted_attempt,
)
from ._provider_helpers import (
    _run_async_provider_call as _run_async_provider_call,
)
from ._provider_helpers import (
    _run_budgeted_async_provider_call as _run_budgeted_async_provider_call,
)
from ._provider_helpers import (
    _run_sync_provider_call as _run_sync_provider_call,
)
from ._provider_helpers import (
    _validate_budget_retries as _validate_budget_retries,
)
from ._provider_helpers import (
    _with_sdk_retries as _with_sdk_retries,
)
from ._registry_context import RegistryContext, resolve_context_window
from ._schema_tools import (
    _BEDROCK_STRIP_KEYWORDS as _BEDROCK_STRIP_KEYWORDS,
)
from ._schema_tools import (
    _DUMMY_TOOL_SCHEMA as _DUMMY_TOOL_SCHEMA,
)
from ._schema_tools import (
    _RESPONSE_SCHEMA_ALLOWED_KEYS as _RESPONSE_SCHEMA_ALLOWED_KEYS,
)
from ._schema_tools import (
    Tool as Tool,
)
from ._schema_tools import (
    _clean_schema as _clean_schema,
)
from ._schema_tools import (
    _instantiate_output_model as _instantiate_output_model,
)
from ._schema_tools import (
    _is_anthropic_model as _is_anthropic_model,
)
from ._schema_tools import (
    _is_bedrock_model as _is_bedrock_model,
)
from ._schema_tools import (
    _loose_response_schema as _loose_response_schema,
)
from ._schema_tools import (
    _maybe_sanitize_response_format as _maybe_sanitize_response_format,
)
from ._schema_tools import (
    _messages_have_tool_calls as _messages_have_tool_calls,
)
from ._schema_tools import (
    _needs_dummy_tool as _needs_dummy_tool,
)
from ._schema_tools import (
    _resolve_schema_refs as _resolve_schema_refs,
)
from ._schema_tools import (
    _responses_output_params as _responses_output_params,
)
from ._schema_tools import (
    _sanitize_schema_for_bedrock as _sanitize_schema_for_bedrock,
)
from ._schema_tools import (
    _schema_strict_compatible as _schema_strict_compatible,
)
from ._schema_tools import (
    _strict_schema_valid as _strict_schema_valid,
)
from ._schema_tools import (
    _strip_schema_noise as _strip_schema_noise,
)
from ._schema_tools import (
    _strip_unsupported_keys as _strip_unsupported_keys,
)
from ._schema_tools import (
    create_tool_from_callable as create_tool_from_callable,
)
from ._schema_tools import (
    extract_and_parse_json as extract_and_parse_json,
)
from ._token_calibration import (
    TokenCalibration as TokenCalibration,
)
from ._token_calibration import (
    _token_calibration as _token_calibration,
)
from ._token_calibration import (
    _token_counter_block as _token_counter_block,
)
from ._token_calibration import (
    _token_counter_messages as _token_counter_messages,
)
from ._token_calibration import (
    _update_token_calibration as _update_token_calibration,
)
from ._token_calibration import (
    _wrapped_block_text as _wrapped_block_text,
)
from .errors import EmptyContentError
from .http_config import HttpConfig
from .limits import REPLY_CAP_KEYS, ContextLimits
from .reasoning import ReasoningConfig, apply_reasoning_level
from .retry import sync_retry, with_retry
from .retry_config import RetryConfig
from .streaming import emit_stream, stream_observed
from .structured_output import (
    StructuredOutputMode,
    anthropic_output_format,
    validate_structured_output_mode,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    pass


class UnifiedLLM(ABC):
    _registry_context: RegistryContext | None
    cache_breakpoint: Literal["auto", "openai", "anthropic"] | None

    def __getstate__(self) -> Any:
        if current_task_budget() is not None:
            raise TaskBudgetError(
                "Task budgets cannot serialize model clients into independent workers. "
                "Keep clients on the owning host and invoke them through self.*."
            )
        return super().__getstate__()

    def __init__(
        self,
        model: str,
        *,
        structured_output_mode: StructuredOutputMode = None,
        reasoning_levels: dict[str, dict[str, Any]] | None = None,
        reasoning_default: str | None = None,
        reasoning_level: str | None = None,
        media_inputs: list[MediaInput] | tuple[MediaInput, ...] | None = None,
        context_window: int | None = None,
        usage_source: Literal["response", "magpie"] = "response",
        **config,
    ):
        if usage_source not in ("response", "magpie"):
            raise ValueError("usage_source must be 'response' or 'magpie'")
        self.usage_source = usage_source
        self.structured_output_mode = validate_structured_output_mode(structured_output_mode)
        if self.structured_output_mode == "anthropic" and not isinstance(self, CompletionClient):
            raise ValueError(
                "structured_output_mode='anthropic' requires CompletionClient, not Responses"
            )
        reject_legacy_cache_config(config)
        # Freeze prevents field assignment, not mutations inside nested Any
        # settings. Detach this small configuration once, never the history.
        self._reasoning_config = ReasoningConfig(
            levels=reasoning_levels, default=reasoning_default
        ).model_copy(deep=True)
        if reasoning_level is not None:
            self._reasoning_config.settings(reasoning_level)
        self.reasoning_level = reasoning_level
        self.media_inputs = validate_media_inputs(media_inputs)
        self.model = model
        self.config = config
        self._context_window = context_window
        self._registry_context = None
        self._endpoint_model_info: tuple[str, dict[str, Any], str, dict[str, int]] | None = None
        self._model_info_revision = 0
        self.cache_breakpoint = None
        # Per-client HTTP transport (httpx clients + litellm wrappers). Set by
        # concrete subclasses; guarded here so base helpers stay safe.
        self._http: _ClientHttp | None = None
        self._pending_http: Callable[[], _ClientHttp] | None = None

    def _init_http(
        self,
        factory: Callable[[str, dict[str, Any], HttpConfig], _ClientHttp],
        http_config: HttpConfig | None,
    ) -> None:
        self._http_config = http_config or HttpConfig()
        if _defer_http.get():
            self._pending_http = partial(factory, self.model, self.config, self._http_config)
        else:
            self._http = factory(self.model, self.config, self._http_config)

    @property
    def reasoning_levels(self) -> tuple[str, ...] | None:
        """Selectable levels; None means unknown, () means unsupported."""
        levels = self._reasoning_config.levels
        return None if levels is None else tuple(levels)

    @property
    def reasoning_default(self) -> str | None:
        """Documented route default; not a request override."""
        return self._reasoning_config.default

    def set_reasoning_level(self, level: str | None) -> None:
        """Select declared settings for subsequent calls; None restores request defaults."""
        if level is not None:
            self._reasoning_config.settings(level)
        self.reasoning_level = level

    def _prepare_call_config(self, overrides: dict[str, Any]) -> dict[str, Any]:
        """Merge the client configuration with per-call ``overrides`` for one request.

        ``api_base`` and ``base_url`` are two spellings of the same endpoint:

        - An endpoint override of ``None``, ``""`` or only whitespace counts as no
          override. Clearing the
          configured endpoint would send the request, with its credentials, to
          the provider's default endpoint instead of the configured gateway.
        - A non-None override of one spelling also replaces the other spelling if
          the client configuration sets it. Leaving the old value would give
          LiteLLM two different endpoints, and Responses requests copy
          ``base_url`` over ``api_base``. Both spellings are kept (rather than
          dropping one) because LiteLLM's async provider detection reads
          ``base_url``, and because an override equal to the configured URL must
          leave the route, and therefore the media permissions, unchanged.
        """
        from aster.unifiedllm.route_identity import no_endpoint_override

        extra = overrides.get("extra_body")
        if "usage_source" in overrides or (isinstance(extra, Mapping) and "usage_source" in extra):
            raise ValueError("Configure usage_source on the client, not in a model request")

        overrides = {
            key: value
            for key, value in overrides.items()
            if not (key in ("api_base", "base_url") and no_endpoint_override(value))
        }
        params = apply_reasoning_level(
            self._reasoning_config, self.model, self.config, overrides, self.reasoning_level
        )
        for alias, other in (("api_base", "base_url"), ("base_url", "api_base")):
            if alias in overrides and other not in overrides and other in params:
                params[other] = overrides[alias]
        return params

    def _request_media_inputs(self, call_config: dict[str, Any]) -> tuple[MediaInput, ...]:
        """A replacement route never inherits permissions from this connection.

        ``api_base`` and ``base_url`` are compared as one endpoint, so the
        configured URL under the other spelling keeps the permissions. URLs are
        normalized by route_identity.endpoint_changed, like context windows.
        """
        from aster.unifiedllm.route_identity import endpoint_changed

        if (
            self._effective_model(call_config) != self.model
            or endpoint_changed(self.config, call_config)
            # A request with no endpoint goes to the provider default.
            or (
                any(self.config.get(key) for key in ("api_base", "base_url"))
                and not any(call_config.get(key) for key in ("api_base", "base_url"))
            )
            or any(
                call_config.get(key) != self.config.get(key)
                for key in ("custom_llm_provider", "client")
            )
        ):
            return ()
        return validate_media_inputs(self.media_inputs)

    def _prepare_media_messages(self, messages, call_config):
        enabled = self._request_media_inputs(call_config)
        # Media the interface cannot send is rejected after projection, by
        # _validate_implemented_media: only the projected request also shows the
        # native content of replayed assistant turns.
        return filter_media_messages(messages, enabled)

    def _validate_implemented_media(self, messages, call_config):
        from aster.media_policy import reject_unsupported_media
        from aster.request_interface import resolved_input_interface

        interface = resolved_input_interface(
            self._effective_model(call_config),
            call_config,
            client_type="responses" if isinstance(self, ResponsesClient) else "completion",
        )
        reject_unsupported_media(messages, interface)

    def get_context_limits(
        self, overrides: dict[str, Any] | None = None, *, fallback_reserve: int = 0
    ) -> ContextLimits:
        """Resolve context limits using the same settings as the next request.

        Includes selected reasoning levels, per-call caps and extra_body. Does
        not infer a reply cap from model metadata. ``fallback_reserve`` is only
        a planning allowance when no cap is configured. For a per-call route
        switch, never reuse the original endpoint's window; pass an explicit
        context_window or use a separately configured client for that model.
        """
        params = self._prepare_call_config(overrides or {})
        body = {**params, **(params.get("extra_body") or {})}
        caps = [body[k] for k in REPLY_CAP_KEYS if body.get(k) is not None]
        if len(caps) > 1:
            raise ValueError("Use only one reply token limit field")
        cap = caps[0] if caps else None
        if cap is not None and (type(cap) is not int or cap <= 0):
            raise ValueError("Reply token limit must be a positive integer")
        from aster.unifiedllm.route_identity import same_context_route

        client_type = "responses" if isinstance(self, ResponsesClient) else "completion"
        same_route = same_context_route(
            self.model,
            self.config,
            client_type,
            self._effective_model(params),
            params,
            client_type,
        )
        window = (overrides or {}).get("context_window")
        if window is None and same_route:
            window = self.context_window
        if not isinstance(window, int) or window <= 0:
            window = None
        return ContextLimits(window, cap if cap is not None else fallback_reserve, cap is None)

    def _with_reduced_reply_limit(self, overrides: dict[str, Any], limit: int) -> dict[str, Any]:
        """Recovery keeps resolved effort settings, but lowers its reply cap."""
        params = self._prepare_call_config(overrides)
        extra = params.get("extra_body") or {}
        key = next((k for k in REPLY_CAP_KEYS if k in extra or k in params), "max_tokens")
        for alias in REPLY_CAP_KEYS:
            params.pop(alias, None)
        if extra:
            params["extra_body"] = {k: v for k, v in extra.items() if k not in REPLY_CAP_KEYS}
        params[key] = limit
        # Do not re-apply a selected level's original cap on the retry.
        params["reasoning_level"] = None
        return params

    def _effective_model(self, call_config: dict[str, Any]) -> str:
        """Return the model this individual request will actually dispatch."""
        model = call_config.get("model", self.model)
        if not isinstance(model, str) or not model:
            raise ValueError("model must be a non-empty string")
        return model

    def _validate_cache_breakpoint_model(self, effective_model: str) -> None:
        """Reject applying a model-declared cache mapping to a call override."""
        if self.cache_breakpoint not in {None, "auto"} and effective_model != self.model:
            raise ValueError(
                "cache_breakpoint is declared for the client model and cannot be used "
                "with a per-call model override"
            )

    @staticmethod
    def _validate_request_config(name: str, call_config: dict[str, Any]) -> None:
        """Keep provider payloads and routing on their validated top-level paths."""
        reject_legacy_cache_config(call_config)
        if "structured_output_mode" in call_config or (
            isinstance(call_config.get("extra_body"), Mapping)
            and "structured_output_mode" in call_config["extra_body"]
        ):
            raise ValueError("structured_output_mode is a framework-only profile setting")
        if "media_inputs" in call_config or (
            isinstance(call_config.get("extra_body"), Mapping)
            and "media_inputs" in call_config["extra_body"]
        ):
            raise ValueError("media_inputs is a client setting, not a provider request parameter")
        if name in call_config:
            raise ValueError(
                f"{name!r} is managed by UnifiedLLM; pass conversation data through "
                "the messages argument"
            )
        extra_body = call_config.get("extra_body")
        if extra_body is not None and not isinstance(extra_body, Mapping):
            raise ValueError("extra_body must be a mapping")
        if "cache_breakpoint" in call_config or (
            isinstance(extra_body, Mapping) and "cache_breakpoint" in extra_body
        ):
            raise ValueError(
                "cache_breakpoint is a client setting; pass it to the client constructor, "
                "not call/acall or extra_body"
            )
        if isinstance(extra_body, Mapping) and (reserved := {name, "model"} & set(extra_body)):
            fields = ", ".join(repr(field) for field in sorted(reserved))
            raise ValueError(
                f"extra_body may not override reserved field(s) {fields}; pass model at "
                "the top level and conversation data through the messages argument"
            )

    def close(self) -> None:
        """Release this client's sync HTTP resources (its own httpx clients)."""
        if self._http is not None:
            self._http.close()

    async def aclose(self) -> None:
        """Release this client's sync + async HTTP resources."""
        if self._http is not None:
            await self._http.aclose()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        await self.aclose()

    def _resolve_cache_mapping(
        self, model: str | None = None, *, responses: bool, call_config=None
    ) -> Literal["auto", "anthropic", "openai"] | None:
        """The single source of truth for which cache_control mapping applies.

        Both the marking decision here and the rendering decision in
        call()/acall() (whether content is pre-wrapped so marking doesn't
        change a message's wire shape) must agree, or the exact class of bug
        this stability fix exists to prevent reappears -- silently desynced
        between two copies of the same logic.
        """
        mapping = self.cache_breakpoint
        if mapping == "auto":
            model = model or self.model
            if not responses and _is_anthropic_model(model):
                return "anthropic"
            from litellm.exceptions import BadRequestError

            from ._litellm import litellm

            try:
                from litellm.integrations.anthropic_cache_control_hook import (
                    AnthropicCacheControlHook,
                )
            except ImportError:
                return None  # Older supported LiteLLM releases only support implicit GPT caching.
            config = self.config if call_config is None else call_config
            try:
                _, provider, _, _ = litellm.get_llm_provider(
                    model=model,
                    custom_llm_provider=config.get("custom_llm_provider"),
                    api_base=config.get("api_base") or config.get("base_url"),
                )
            except BadRequestError:
                return None
            supports = getattr(
                AnthropicCacheControlHook, "targets_openai_prompt_cache_breakpoint", None
            )
            if supports is None or not supports(
                model,
                provider,
                config.get("api_base") or config.get("base_url"),
                {"mode": "implicit"},
            ):
                return None
        return mapping

    def _prepare_cache_boundary(
        self, messages, *, responses, model=None, instructions=None, call_config=None
    ):
        from aster.request_interface import resolved_input_interface

        mapping = self._resolve_cache_mapping(model, responses=responses, call_config=call_config)
        config = self.config if call_config is None else call_config
        return apply_cache_policy(
            messages,
            mapping,
            responses=responses,
            instructions=instructions,
            request_config=config,
            native_anthropic=mapping == "anthropic"
            and resolved_input_interface(model or self.model, config) == "anthropic",
        )

    def count_tokens(self, text: str) -> int:
        """Count tokens using model-appropriate tokenizer.

        Uses litellm's token_counter with a calibration correction derived
        from API-reported usage.  Before the first LLM call completes the
        raw litellm estimate is returned unchanged (ratio = 1.0).

        Args:
            text: The text to count tokens for.

        Returns:
            Calibrated number of tokens in the text.
        """
        from ._litellm import litellm

        raw = litellm.token_counter(model=self.model, text=text)
        return _token_calibration.calibrate(self.model, raw)

    def _model_info_route_config(self) -> dict[str, Any]:
        """Snapshot only routing/authentication fields, without logging their values."""
        route = {}
        for key in (
            "api_base",
            "base_url",
            "custom_llm_provider",
            "api_key",
            "api_key_env",
            "client",
            "headers",
            "extra_headers",
            "default_headers",
            "organization",
            "project",
            "api_version",
        ):
            if key in self.config:
                value = self.config[key]
                route[key] = dict(value) if isinstance(value, Mapping) else value
        return route

    def _model_info_route_matches(
        self, model: str, config: dict[str, Any], client_type: str
    ) -> bool:
        from aster.unifiedllm.model_metadata import is_metadata_scope_safe
        from aster.unifiedllm.route_identity import same_context_route

        current = self._model_info_route_config()
        if not is_metadata_scope_safe(
            current,
            client_type=client_type,
            sdk_clients=self._http._openai_clients if self._http is not None else (),
        ):
            return False
        return same_context_route(
            self.model,
            current,
            "responses" if isinstance(self, ResponsesClient) else "completion",
            model,
            config,
            client_type,
        ) and all(
            current.get(key) == config.get(key)
            for key in (
                "headers",
                "extra_headers",
                "default_headers",
                "organization",
                "project",
                "api_version",
            )
        )

    def _endpoint_model_info_for_route(self) -> dict[str, int] | None:
        snapshot = self._endpoint_model_info
        if snapshot is None:
            return None
        model, config, client_type, info = snapshot
        return dict(info) if self._model_info_route_matches(model, config, client_type) else None

    async def refresh_model_info(self) -> None:
        """Read optional endpoint metadata once, independently of inference.

        ACP calls this before the first prompt or adopting a replacement model.
        Only the current client's exact route can use the result. A failed refresh
        falls back to configured or LiteLLM metadata; cancellation still propagates.
        """
        from aster.unifiedllm.model_metadata import fetch_endpoint_model_info

        if self._pending_http is not None:
            # Only import in a worker. The owning event loop constructs the
            # clients, so cancellation during import cannot orphan a transport.
            await asyncio.to_thread(import_module, "aster.unifiedllm._litellm")
            if self._pending_http is not None:
                self._http = self._pending_http()
                self._pending_http = None

        self._model_info_revision += 1
        revision = self._model_info_revision
        self._endpoint_model_info = None
        if self._http is None:
            return
        model = self.model
        config = self._model_info_route_config()
        client_type = "responses" if isinstance(self, ResponsesClient) else "completion"
        if not self._model_info_route_matches(model, config, client_type):
            return
        info = await fetch_endpoint_model_info(
            model, config, self._http.httpx_async, client_type=client_type
        )
        if (
            info is not None
            and revision == self._model_info_revision
            and self._model_info_route_matches(model, config, client_type)
        ):
            self._endpoint_model_info = (model, config, client_type, dict(info))

    def get_model_info(self) -> Any:
        """Get LiteLLM metadata and current endpoint limits for this model route.

        Returns:
            Dict with model info (max_input_tokens, max_output_tokens, etc.)
            or None if neither source has metadata for this route.
        """
        info = None
        try:
            from ._litellm import litellm

            lookup: dict[str, Any] = {}
            provider = self.config.get("custom_llm_provider")
            if provider is not None:
                lookup["custom_llm_provider"] = provider
            api_base = self.config.get("api_base") or self.config.get("base_url")
            if isinstance(self, ResponsesClient) and "base_url" in self.config:
                # Responses translates base_url to api_base before dispatch.
                api_base = self.config["base_url"]
            if api_base is not None:
                lookup["api_base"] = api_base
            info = litellm.get_model_info(self.model, **lookup)
        except Exception as exc:
            # SDK errors can contain route URLs or credentials. Keep metadata
            # optional without copying those values into diagnostics.
            logger.debug("Model metadata lookup unavailable (%s)", type(exc).__name__)
        endpoint_info = self._endpoint_model_info_for_route()
        if endpoint_info is not None:
            return {**(info or {}), **endpoint_info}
        return info

    @property
    def context_window(self) -> int | None:
        """Get context window size (max input tokens).

        Resolution order:
        1. Explicit ``context_window`` passed to the client constructor
        2. Registry config (if created via get_llm_client())
        3. Unambiguous registry lookup by compatible route (direct clients only)
        4. Refreshed endpoint metadata for this exact route
        5. Provider-aware LiteLLM model info (for known models)
        6. None (unknown model)

        Returns:
            Maximum input tokens for this model, or None if unknown.
        """
        # Keep local context-budget metadata out of provider API requests.
        if self._context_window is not None:
            return self._context_window

        client_type = "responses" if isinstance(self, ResponsesClient) else "completion"
        window = resolve_context_window(
            self.model, self.config, client_type, self._registry_context
        )
        # During startup only local settings are available. Looking up the
        # fallback here would wait on the background SDK import lock.
        if window is not None or self._pending_http is not None:
            return window

        info = self.get_model_info()
        return info.get("max_input_tokens") if info else None

    @abstractmethod
    def call(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Single method that:
        1. Transforms messages to API-specific format (if needed)
        2. Calls the LLM API
        3. Extracts tool calls (if any) and returns early
        4. If no tool calls, parses structured output (if requested)
        5. Returns everything in standardized LLMResponse

        Pass prior LLMResponse objects directly in messages to retain compatible state.

        Raises:
        - ValidationError: if output_model validation fails
        - json.JSONDecodeError: if JSON parsing fails
        - Other exceptions for API errors
        """
        pass

    @abstractmethod
    async def acall(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """Async version of call"""
        pass


class CompletionClient(UnifiedLLM):
    def _prepare_call_config(self, overrides: dict[str, Any]) -> dict[str, Any]:
        """Validate and remove a per-call ``structured_output_mode`` before the base logic.

        The mode is ASTER's own setting, so it must not reach the provider
        parameters; ``_native_output_for_call`` reads it from the overrides.
        """
        overrides = dict(overrides)
        if "structured_output_mode" in overrides:
            validate_structured_output_mode(overrides.pop("structured_output_mode"))
        return super()._prepare_call_config(overrides)

    def _with_reduced_reply_limit(self, overrides: dict[str, Any], limit: int) -> dict[str, Any]:
        params = super()._with_reduced_reply_limit(overrides, limit)
        # _prepare_call_config removed structured_output_mode because it is a
        # ASTER setting, not a provider parameter. Put an explicit per-call value
        # (including None) back so the retry with a smaller reply limit uses it.
        if "structured_output_mode" in overrides:
            params["structured_output_mode"] = validate_structured_output_mode(
                overrides["structured_output_mode"]
            )
        return params

    def _call_endpoint_changed(self, call_config) -> bool:
        """Whether this call sends to a different endpoint than the constructor's.

        ``api_base`` and ``base_url`` are two spellings of one endpoint (the
        same comparison as ``_request_media_inputs``); a call with no endpoint
        while one is configured goes to the provider default, a change.
        """
        from aster.unifiedllm.route_identity import endpoint_changed

        return endpoint_changed(self.config, call_config) or (
            any(self.config.get(key) for key in ("api_base", "base_url"))
            and not any(call_config.get(key) for key in ("api_base", "base_url"))
        )

    def _native_output_for_call(self, overrides, call_config) -> bool:
        """Return whether this call sends its output schema as ``output_config.format``.

        The per-call ``structured_output_mode`` wins over the client's. The
        client's ``"anthropic"`` mode is not applied when the call overrides the
        model, base URL, provider or client: the endpoint is then different,
        and the call must set ``structured_output_mode`` itself (else
        ``ValueError``).
        """
        mode = validate_structured_output_mode(
            overrides.get("structured_output_mode", self.structured_output_mode)
        )
        route_changed = (
            self._effective_model(call_config) != self.model
            or self._call_endpoint_changed(call_config)
            or any(
                call_config.get(key) != self.config.get(key)
                for key in ("custom_llm_provider", "client")
            )
        )
        if mode == "anthropic" and route_changed and "structured_output_mode" not in overrides:
            raise ValueError(
                "Route override cannot inherit structured_output_mode='anthropic'; "
                "declare the replacement route's profile explicitly"
            )
        return mode == "anthropic"

    @staticmethod
    def _normalize_session_affinity(api_params: dict[str, Any], effective_model: str) -> None:
        """Keep the affinity hint in fields supported by the dispatched provider."""
        add_session_affinity_header(api_params)
        if "prompt_cache_key" not in api_params:
            return
        from litellm.exceptions import BadRequestError

        from ._litellm import litellm

        try:
            _, provider, _, _ = litellm.get_llm_provider(
                model=effective_model,
                custom_llm_provider=api_params.get("custom_llm_provider"),
                api_base=api_params.get("api_base") or api_params.get("base_url"),
            )
        except BadRequestError:
            # Affinity normalization leaves unresolved routes to the transport
            # so it does not preempt the dispatcher's model validation.
            return
        if provider == "anthropic":
            # Messages has no OpenAI prompt_cache_key body field. The header
            # still carries the conversation's routing hint through proxies.
            api_params.pop("prompt_cache_key")

    @staticmethod
    def _normalize_chat_extensions(api_params, effective_model):
        """Move ``thinking`` and ``output_config`` into ``extra_body`` for OpenAI-SDK requests.

        LiteLLM sends OpenAI and OpenAI-compatible providers through the OpenAI
        Python SDK, which does not accept these fields as keyword arguments but
        copies ``extra_body`` into the request JSON. Providers that LiteLLM
        handles with its own HTTP code (such as Anthropic's Messages API) read
        these fields as top-level parameters, so they are left unchanged.

        This applies to any model and does not depend on ``output_model``. The
        provider is resolved the same way LiteLLM resolves it, because a call
        that overrides the endpoint may not use the SDK client ASTER created.

        Raises:
            ValueError: If a field is set both top-level and in ``extra_body``
                with different values.
        """
        fields = ("thinking", "output_config")
        if not any(key in api_params for key in fields):
            return
        from ._litellm import litellm

        _, provider, _, _ = litellm.get_llm_provider(
            model=effective_model,
            custom_llm_provider=api_params.get("custom_llm_provider"),
            api_base=api_params.get("api_base") or api_params.get("base_url"),
        )
        if provider != "openai" and provider not in getattr(
            litellm, "openai_compatible_providers", []
        ):
            return
        # These OpenAI-compatible providers have their own LiteLLM HTTP
        # handlers and do not go through the OpenAI SDK, so leave them alone.
        if (
            provider
            in {
                "deepseek",
                "azure_ai",
                "fireworks_ai",
                "ragflow",
                "xai",
                "groq",
                "cometapi",
                "hosted_vllm",
            }
            or api_params.get("text_completion") is True
        ):
            return
        from litellm.secret_managers.main import get_secret_bool

        # With this LiteLLM setting, OpenAI requests use LiteLLM's own HTTP
        # handler instead of the SDK; check it the same way LiteLLM does.
        if get_secret_bool("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER"):
            return
        extra = copy.deepcopy(dict(api_params.get("extra_body") or {}))
        # Check every field for conflicts before moving any of them. Each
        # field is moved as a whole; a conflicting extra_body value is an
        # error rather than being merged or overwritten.
        for key in fields:
            if key in api_params and key in extra and api_params[key] != extra[key]:
                raise ValueError(f"Conflicting {key} settings in extra_body")
        for key in fields:
            if key in api_params:
                extra[key] = copy.deepcopy(api_params.pop(key))
        api_params["extra_body"] = extra

    @staticmethod
    def _set_output_format(api_params, output_model, effective_model, native_output):
        """Add the output schema of ``output_model`` to the request parameters.

        Without native output this sets ``response_format``. With native
        output (``structured_output_mode="anthropic"``) it sets
        ``output_config.format``, merged with any other ``output_config``
        settings, either as a top-level parameter (Anthropic provider) or in
        ``extra_body`` (OpenAI-compatible gateways).

        Raises:
            ValueError: If native output is combined with another output
                format, tools or a conflicting ``output_config``, or the
                provider is neither Anthropic nor OpenAI-compatible.
        """
        if output_model is None:
            return
        if not native_output:
            api_params["response_format"] = _maybe_sanitize_response_format(
                effective_model, output_model
            )
            return
        extra = dict(api_params.get("extra_body") or {})
        for settings in (api_params, extra):
            if any(
                key in settings
                for key in (
                    "response_format",
                    "text_format",
                    "text",
                    "output_format",
                    "tools",
                    "tool_choice",
                )
            ):
                raise ValueError(
                    "Native output_model conflicts with explicit structured format settings"
                )
            output_config = settings.get("output_config")
            if output_config is not None and not isinstance(output_config, Mapping):
                raise ValueError("output_config must be a mapping")
            if isinstance(output_config, Mapping) and "format" in output_config:
                raise ValueError("output_model conflicts with explicit output_config.format")
        output_config = dict(api_params.pop("output_config", {}) or {})
        for key, value in (extra.get("output_config") or {}).items():
            if key in output_config and output_config[key] != value:
                raise ValueError("Conflicting output_config settings")
            output_config[key] = value
        output_config["format"] = anthropic_output_format(output_model)
        # The mode decides that output_config.format is sent; the provider
        # only decides where it goes. The OpenAI SDK copies extra_body into
        # the request JSON, while LiteLLM's Anthropic Messages handler expects
        # a top-level parameter (it would nest an extra_body value).
        from ._litellm import litellm

        _, provider, _, _ = litellm.get_llm_provider(
            model=effective_model,
            custom_llm_provider=api_params.get("custom_llm_provider"),
            api_base=api_params.get("api_base") or api_params.get("base_url"),
        )
        if provider == "anthropic":
            extra.pop("output_config", None)
            api_params["output_config"] = output_config
            if extra:
                api_params["extra_body"] = extra
            else:
                api_params.pop("extra_body", None)
        elif provider in {"openai", "azure"} or provider in getattr(
            litellm, "openai_compatible_providers", []
        ):
            extra["output_config"] = output_config
            api_params["extra_body"] = extra
        else:
            raise ValueError(
                "Native Anthropic carrier requires Anthropic Messages or a Chat-compatible gateway"
            )

    @contextmanager
    def _native_output_request_scope(self, api_params, output_model, native_output, *, is_async):
        """Check the HTTP request LiteLLM sends during a native-output call.

        Installs the request hook on the httpx client of this call's SDK client
        and records the expected schema for the duration of the ``with``
        block. Does nothing when the call does not use native output.

        Raises:
            ValueError: If the call has no per-client httpx client to hook.
        """
        if not native_output or output_model is None:
            yield
            return
        import httpx

        # Check the request body that is actually sent, not only the
        # parameters given to LiteLLM, which could still drop or rewrite the
        # schema. The hook is added to this call's httpx client, never to a
        # global one. It is a module-level function, added once per httpx
        # client, so a caller-owned client shared by several CompletionClients
        # holds no reference to them; concurrent calls each see their own
        # expected schema through the ContextVar.
        client = api_params.get("client")
        http = getattr(client, "_client", None)
        if http is None:
            http = getattr(client, "client", None)
        expected_type = httpx.AsyncClient if is_async else httpx.Client
        if not isinstance(http, expected_type):
            raise ValueError(
                "Native structured output requires a verifiable per-client HTTP transport; "
                "construct a separate CompletionClient for a replacement route"
            )
        hook = _acheck_native_output_request if is_async else _check_native_output_request
        hooks = http.event_hooks.setdefault("request", [])
        if hook not in hooks:
            hooks.append(hook)
        # Build the expected schema again from output_model instead of reusing
        # the dict in api_params, which LiteLLM could modify in place.
        token = _NATIVE_OUTPUT_CONTRACT.set(anthropic_output_format(output_model))
        try:
            yield
        finally:
            _NATIVE_OUTPUT_CONTRACT.reset(token)

    @staticmethod
    def _response_from_chat(raw_response, scope, tools, output_model, *, native_output=False):
        from .chat_parts import capture_chat_parts

        reasoning, usage = _extract_reasoning_and_usage(raw_response)
        turn = LLMResponse(
            raw_response=raw_response,
            parts=capture_chat_parts(raw_response.choices[0].message, scope),
            replay_scope=scope,
            finish_reason=_map_completion_finish_reason(raw_response),
            usage=usage,
        )
        if native_output and output_model is not None:
            if turn.finish_reason != "stop" or turn.tool_calls or not turn.content.strip():
                raise ValueError(
                    "Native structured output requires a complete final stop with JSON text, not tools or reasoning alone"
                )
            # Parse the whole reply as JSON for output_model; unlike the default
            # path, there is no fallback that extracts JSON from fenced or
            # surrounding text.
            turn.parsed = output_model.model_validate_json(turn.content)
            return turn
        if turn.tool_calls:
            turn.finish_reason = _finish_reason_for_tool_calls(turn.finish_reason)
            return turn

        # A parsed XML fallback is an edit of the model turn, so native state
        # is deliberately discarded through the same replacement API.
        if tools and "<tool_call>" in turn.content:
            if calls := _extract_xml_tool_calls(turn.content):
                from aster.llm_types import AssistantReasoning

                turn = turn.replace_parts(
                    (
                        *(part for part in turn.parts if isinstance(part, AssistantReasoning)),
                        *calls,
                    )
                )
                turn.finish_reason = _finish_reason_for_tool_calls(turn.finish_reason)
                return turn
        if output_model:
            parseable_content = turn.content or reasoning or ""
            if not turn.content and reasoning:
                _record_llm_metric("reasoning_as_structured_output")
            try:
                turn.parsed = _instantiate_output_model(
                    output_model, extract_and_parse_json(parseable_content)
                )
            except Exception as exc:
                try:
                    exc._aster_raw_response = turn  # type: ignore[attr-defined]
                except AttributeError, TypeError:
                    pass
                raise
        return turn

    def __init__(
        self,
        model: str,
        retry_config: RetryConfig | None = None,
        http_config: HttpConfig | None = None,
        cache_breakpoint: Literal["auto", "anthropic", "openai"] | None = "auto",
        *,
        structured_output_mode: StructuredOutputMode = None,
        media_inputs: list[MediaInput] | tuple[MediaInput, ...] | None = None,
        context_window: int | None = None,
        **config,
    ):
        """
        Initialize CompletionClient.

        Args:
            model: The model identifier (e.g., "gpt-4o-mini", "nvidia_nim/...").
            retry_config: Optional retry configuration for API-level retries.
                         Defaults to RetryConfig(), which retries transient endpoint
                         failures such as rate limits, server errors, timeouts,
                         disconnects, and unreachable endpoints. Pass
                         RetryConfig(max_retries=0, rate_limit_extra_retries=0) to disable endpoint retries. Set
                         retry_on_empty_content=True to also retry when reasoning
                         models return empty content. The OpenAI SDK's own
                         retries are disabled unless ``max_retries`` is passed
                         in ``**config``.
            http_config: Optional per-client HTTP connection-pool and timeout
                         settings. Applied only to THIS client's requests: the
                         client builds its own httpx client from these values and
                         passes it to litellm per call. No global state and no
                         monkey-patching of httpx — two clients with different
                         http_configs are fully independent.
            cache_breakpoint: Default ``"auto"`` maps the renderer's stable
                boundary to native markers for Anthropic and supported OpenAI
                routes, preserving OpenAI implicit caching. Caller cache options
                win. ``"anthropic"`` or ``"openai"`` selects that dialect
                explicitly; ``None`` disables ASTER markers. Without a boundary,
                automatic GPT caching stays implicit; Anthropic and explicit
                mappings mark only leading instructions. ``"openai"`` defaults
                to explicit-only mode unless the caller specifies a mode.
            structured_output_mode: Request field that carries the output
                schema of ``output_model`` calls. ``'anthropic'`` sends
                ``output_config.format``; ``None`` and ``'auto'`` send the
                default ``response_format``. Applies only to this client's own
                model and endpoint and is never chosen from the model name.
            media_inputs: Explicit allowed inputs: image, audio, video, pdf.
                Absent/empty is text-only. PDF means application/pdf only.
            context_window: Optional model context-window metadata used for local
                context budgeting. It is never sent to the inference API.
            **config: Additional configuration passed to litellm (api_key, api_base, etc.)
        """
        if cache_breakpoint not in {None, "auto", "anthropic", "openai"}:
            raise ValueError(
                "CompletionClient cache_breakpoint must be 'auto', 'anthropic', 'openai', or None"
            )
        super().__init__(
            model,
            structured_output_mode=structured_output_mode,
            media_inputs=media_inputs,
            context_window=context_window,
            **config,
        )
        self.retry_config = retry_config or RetryConfig()
        self.cache_breakpoint = cache_breakpoint
        self._init_http(_ClientHttp.for_completion, http_config)

    def _convert_tool_to_schema(self, tool: Tool) -> dict[str, Any]:
        """Convert Tool object to Completion API schema format"""
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.get_parameter_schema(),
            },
        }

    def _completion_http_client(
        self, call_config: dict[str, Any], *, is_async: bool, max_retries: int
    ) -> Any:
        """Reuse the owned transport only while its constructor routing still applies.

        The endpoint is compared with route_identity.endpoint_changed, like media
        permissions, reasoning levels and context windows: the configured URL
        under the other spelling, with a trailing slash or a different host case
        is the same route and keeps the owned transport.
        """
        from aster.unifiedllm.route_identity import endpoint_changed

        if (
            self._effective_model(call_config) != self.model
            or endpoint_changed(self.config, call_config)
            or any(
                call_config.get(key) != self.config.get(key)
                for key in ("api_key", "custom_llm_provider")
            )
        ):
            # LiteLLM uses a supplied OpenAI SDK client's bound URL/key, ignoring
            # the corresponding call parameters. Let it build the correct client
            # for overrides; these calls use LiteLLM's default HTTP pool settings.
            return None
        assert self._http is not None
        client = self._http.async_client if is_async else self._http.sync_client
        return _with_sdk_retries(client, max_retries)

    def call(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Sync version: Completion API uses standard message format, so no transformation needed.
        Messages are passed directly to the API.

        If retry_config.retry_on_empty_content is True, will retry when the model
        returns empty content but has reasoning_content (common with some reasoning models).
        """
        from ._litellm import litellm

        call_config = self._prepare_call_config(kwargs)
        self._validate_request_config("messages", call_config)
        native_output = self._native_output_for_call(kwargs, call_config)
        effective_model = self._effective_model(call_config)
        self._validate_cache_breakpoint_model(effective_model)
        state_scope = replay_state.replay_scope(effective_model, "chat", call_config)
        # Scope's resolved provider (from litellm) and _resolve_cache_mapping
        # can disagree for gateway-routed models; the latter -- not scope --
        # decides whether Anthropic-style cache_control marking is applied.
        cache_mapping = self._resolve_cache_mapping(
            effective_model, responses=False, call_config=call_config
        )
        prepared_messages = replay_state.prepare_chat_messages(
            self._prepare_media_messages(messages, call_config),
            state_scope,
            anthropic_cache_marking=cache_mapping == "anthropic",
            media_inputs=self._request_media_inputs(call_config),
        )

        self._validate_implemented_media(prepared_messages, call_config)

        # Choose the stable-prefix breakpoint on projected provider messages.
        prepared_messages, _, openai_checkpoints = self._prepare_cache_boundary(
            prepared_messages, responses=False, model=effective_model, call_config=call_config
        )

        api_params = {
            "model": self.model,
            **call_config,
            "messages": prepared_messages,
        }
        if openai_checkpoints:
            enable_openai_cache_breakpoints(
                api_params,
                default_mode="explicit" if self.cache_breakpoint == "openai" else "implicit",
            )

        if tools:
            api_params["tools"] = [self._convert_tool_to_schema(tool) for tool in tools]
            api_params["parallel_tool_calls"] = False

        self._normalize_chat_extensions(api_params, effective_model)
        self._set_output_format(api_params, output_model, effective_model, native_output)

        # Bedrock/Anthropic reject messages with tool_call blocks when tools= is absent.
        if (
            "tools" not in api_params
            and not (native_output and output_model is not None)
            and _needs_dummy_tool(effective_model)
            and _messages_have_tool_calls(prepared_messages)
        ):
            api_params["tools"] = [_DUMMY_TOOL_SCHEMA]

        # tool_choice/parallel_tool_calls are meaningless without tools — strip to avoid
        # provider rejections (e.g. Bedrock) when kwargs leak from CodeAct to PredictStrategy.
        if "tools" not in api_params:
            api_params.pop("tool_choice", None)
            api_params.pop("parallel_tool_calls", None)
        elif api_params.get("tool_choice") == "auto":
            # Auto is the default with tools; sending it alongside parallel=False
            # can create conflicting tool-choice settings in compatible servers.
            api_params.pop("tool_choice")

        self._normalize_session_affinity(api_params, effective_model)
        # RetryConfig owns endpoint retries. LiteLLM otherwise has the OpenAI SDK
        # retry each attempt twice more, tripling the configured budget. An
        # explicit max_retries passthrough still opts into SDK retries.
        api_params.setdefault("max_retries", 0)
        _validate_budget_retries(api_params)

        retry_on_empty = self.retry_config.retry_on_empty_content if self.retry_config else False

        if "client" in api_params:
            api_params["client"] = _with_sdk_retries(
                api_params["client"], api_params["max_retries"]
            )
        else:
            http_client = self._completion_http_client(
                call_config, is_async=False, max_retries=api_params["max_retries"]
            )
            if http_client is not None:
                api_params["client"] = http_client

        def _make_call():
            def provider_call():
                observed = _ResponseUsageObservation(api_params.get("logger_fn"))
                attempt_params = {**api_params, "logger_fn": observed}
                with self._native_output_request_scope(
                    attempt_params, output_model, native_output, is_async=False
                ):
                    response = _collect_sync(
                        litellm.completion(**attempt_params), messages=prepared_messages
                    )
                observed.apply(response)
                return response

            raw_response = _run_sync_provider_call(provider_call)
            reasoning, _ = _extract_reasoning_and_usage(raw_response)
            text_content = raw_response.choices[0].message.content or ""  # type: ignore[union-attr]

            # Raise EmptyContentError to trigger retry if configured
            if not text_content and reasoning and retry_on_empty:
                raise EmptyContentError(reasoning)

            return raw_response

        # Track LLM call for debugging (visible via SIGUSR2 if aster debug handler installed)
        with _track_llm_call(model=effective_model, endpoint=self.config.get("api_base")):
            raw_response = (
                sync_retry(_make_call, config=self.retry_config)
                if self.retry_config
                else _make_call()
            )

        reasoning, usage = _extract_reasoning_and_usage(raw_response)
        if usage:
            _record_llm_metric("token_usage", usage)
            _update_token_calibration(
                effective_model, prepared_messages, usage, tools=api_params.get("tools")
            )
        return self._response_from_chat(
            raw_response, state_scope, tools, output_model, native_output=native_output
        )

    async def acall(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Async version: Completion API uses standard message format, so no transformation needed.
        Messages are passed directly to the API.

        If retry_config.retry_on_empty_content is True, will retry when the model
        returns empty content but has reasoning_content (common with some reasoning models).
        """
        from ._litellm import litellm

        call_config = self._prepare_call_config(kwargs)
        self._validate_request_config("messages", call_config)
        native_output = self._native_output_for_call(kwargs, call_config)
        effective_model = self._effective_model(call_config)
        self._validate_cache_breakpoint_model(effective_model)
        state_scope = replay_state.replay_scope(effective_model, "chat", call_config)
        # Scope's resolved provider (from litellm) and _resolve_cache_mapping
        # can disagree for gateway-routed models; the latter -- not scope --
        # decides whether Anthropic-style cache_control marking is applied.
        cache_mapping = self._resolve_cache_mapping(
            effective_model, responses=False, call_config=call_config
        )
        prepared_messages = replay_state.prepare_chat_messages(
            self._prepare_media_messages(messages, call_config),
            state_scope,
            anthropic_cache_marking=cache_mapping == "anthropic",
            media_inputs=self._request_media_inputs(call_config),
        )

        self._validate_implemented_media(prepared_messages, call_config)

        # Choose the stable-prefix breakpoint on projected provider messages.
        prepared_messages, _, openai_checkpoints = self._prepare_cache_boundary(
            prepared_messages, responses=False, model=effective_model, call_config=call_config
        )

        api_params = {
            "model": self.model,
            **call_config,
            "messages": prepared_messages,
        }
        if openai_checkpoints:
            enable_openai_cache_breakpoints(
                api_params,
                default_mode="explicit" if self.cache_breakpoint == "openai" else "implicit",
            )

        if tools:
            api_params["tools"] = [self._convert_tool_to_schema(tool) for tool in tools]
            api_params["parallel_tool_calls"] = False

        self._normalize_chat_extensions(api_params, effective_model)
        self._set_output_format(api_params, output_model, effective_model, native_output)

        # Bedrock/Anthropic reject messages with tool_call blocks when tools= is absent.
        if (
            "tools" not in api_params
            and not (native_output and output_model is not None)
            and _needs_dummy_tool(effective_model)
            and _messages_have_tool_calls(prepared_messages)
        ):
            api_params["tools"] = [_DUMMY_TOOL_SCHEMA]

        # tool_choice/parallel_tool_calls are meaningless without tools — strip to avoid
        # provider rejections (e.g. Bedrock) when kwargs leak from CodeAct to PredictStrategy.
        if "tools" not in api_params:
            api_params.pop("tool_choice", None)
            api_params.pop("parallel_tool_calls", None)
        elif api_params.get("tool_choice") == "auto":
            # Auto is the default with tools; sending it alongside parallel=False
            # can create conflicting tool-choice settings in compatible servers.
            api_params.pop("tool_choice")

        self._normalize_session_affinity(api_params, effective_model)
        # RetryConfig owns endpoint retries. LiteLLM otherwise has the OpenAI SDK
        # retry each attempt twice more, tripling the configured budget. An
        # explicit max_retries passthrough still opts into SDK retries.
        api_params.setdefault("max_retries", 0)
        _validate_budget_retries(api_params)

        retry_on_empty = self.retry_config.retry_on_empty_content if self.retry_config else False

        if "client" in api_params:
            api_params["client"] = _with_sdk_retries(
                api_params["client"], api_params["max_retries"]
            )
        else:
            http_client = self._completion_http_client(
                call_config, is_async=True, max_retries=api_params["max_retries"]
            )
            if http_client is not None:
                api_params["client"] = http_client

        async def _make_call():
            async def provider_call():
                emit_stream("reset")
                if stream_observed():
                    api_params.setdefault("stream", True)
                    if api_params["stream"] is True:
                        # LiteLLM otherwise strips streamed usage on some routes.
                        # Keep provider options and explicit include_usage=False;
                        # copy before adding defaults to avoid mutating config.
                        stream_options = api_params.get("stream_options")
                        if stream_options is None or isinstance(stream_options, dict):
                            stream_options = dict(stream_options or {})
                            stream_options.setdefault("include_usage", True)
                            api_params["stream_options"] = stream_options
                observed = _ResponseUsageObservation(api_params.get("logger_fn"))
                attempt_params = {**api_params, "logger_fn": observed}
                with self._native_output_request_scope(
                    attempt_params, output_model, native_output, is_async=True
                ):
                    response = await _collect_async(
                        await litellm.acompletion(**attempt_params), messages=prepared_messages
                    )
                observed.apply(response)
                return response

            raw_response = await _run_async_provider_call(
                provider_call,
                request_timeout=self._http_config.request_timeout,
            )
            reasoning, _ = _extract_reasoning_and_usage(raw_response)
            text_content = raw_response.choices[0].message.content or ""  # type: ignore[union-attr]

            # Raise EmptyContentError to trigger retry if configured
            if not text_content and reasoning and retry_on_empty:
                raise EmptyContentError(reasoning)

            return raw_response

        # Track LLM call for debugging (visible via SIGUSR2 if aster debug handler installed)
        with _track_llm_call(model=effective_model, endpoint=self.config.get("api_base")):
            raw_response = (
                await with_retry(_make_call, config=self.retry_config)
                if self.retry_config
                else await _make_call()
            )

        reasoning, usage = _extract_reasoning_and_usage(raw_response)
        if usage:
            _record_llm_metric("token_usage", usage)
            _update_token_calibration(
                effective_model, prepared_messages, usage, tools=api_params.get("tools")
            )
        return self._response_from_chat(
            raw_response, state_scope, tools, output_model, native_output=native_output
        )


class ReasoningCompletionClient(CompletionClient):
    """
    CompletionClient for reasoning models that output <think>...</think> tags.

    This client:
    1. Extracts reasoning from <think>...</think> tags in the content
    2. Handles litellm's bug where opening <think> tag is stripped
    3. Returns clean content with reasoning in the `reasoning` field

    Use this for models like:
    - nvidia/Nemotron-3-Nano-30B-A3B
    - nvidia/llama-3.3-nemotron-super-49b-v1.5
    - Any other model that outputs <think> tags

    Example:
        client = ReasoningCompletionClient(
            model="nvidia_nim/nvidia/llama-3.3-nemotron-super-49b-v1.5",
            api_base="https://integrate.api.nvidia.com/v1",
            api_key=os.getenv("NVIDIA_API_KEY"),
            temperature=0.6,
            top_p=0.95,
        )
        response = await client.acall(messages)
        print(response.content)    # Clean content without think tags
        print(response.reasoning)  # Extracted reasoning
    """

    def call(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """Call with <think> tag extraction."""
        response = super().call(messages, tools, output_model, **kwargs)

        # Extract think tags from content
        if isinstance(response.content, str) and response.content:
            cleaned_content, think_reasoning = _extract_think_tags(response.content)

            # Combine extracted reasoning with any existing reasoning
            if think_reasoning:
                existing_reasoning = response.reasoning or ""
                combined_reasoning = (
                    f"{existing_reasoning}\n\n{think_reasoning}".strip()
                    if existing_reasoning
                    else think_reasoning
                )

                parsed = response.parsed
                response = response.replace_parts(
                    (
                        AssistantReasoning(text=combined_reasoning),
                        AssistantText(text=cleaned_content),
                        *response.tool_calls,
                    )
                )
                # Separating think tags does not change the validated answer.
                response.parsed = parsed

        return response

    async def acall(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs,
    ) -> LLMResponse:
        """Async call with <think> tag extraction."""
        response = await super().acall(messages, tools, output_model, **kwargs)

        # Extract think tags from content
        if isinstance(response.content, str) and response.content:
            cleaned_content, think_reasoning = _extract_think_tags(response.content)

            # Combine extracted reasoning with any existing reasoning
            if think_reasoning:
                existing_reasoning = response.reasoning or ""
                combined_reasoning = (
                    f"{existing_reasoning}\n\n{think_reasoning}".strip()
                    if existing_reasoning
                    else think_reasoning
                )

                parsed = response.parsed
                response = response.replace_parts(
                    (
                        AssistantReasoning(text=combined_reasoning),
                        AssistantText(text=cleaned_content),
                        *response.tool_calls,
                    )
                )
                # Separating think tags does not change the validated answer.
                response.parsed = parsed

        return response


from ._responses_client import ResponsesClient as ResponsesClient  # noqa: E402
