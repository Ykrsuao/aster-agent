# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-client HTTP transport and LLM call instrumentation hooks."""

import inspect
import logging
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from .http_config import HttpConfig

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# A prepared ACP session can display local model settings before loading the
# provider SDK. Only clients constructed inside its factory defer transport.
_defer_http: ContextVar[bool] = ContextVar("aster_defer_http", default=False)


@contextmanager
def defer_http_client_init() -> Iterator[None]:
    """Delay provider HTTP client creation inside the current context."""
    token = _defer_http.set(True)
    try:
        yield
    finally:
        _defer_http.reset(token)


# Optional integration with aster debug handler for LLM call tracking
# This allows the debug signal handler to show pending LLM calls
try:
    from aster.runtime.debug_handler import llm_call_context as _llm_call_context

    _HAS_DEBUG_HANDLER = True
except ImportError:
    _HAS_DEBUG_HANDLER = False
    _llm_call_context = None


# Optional harness metrics callback — set by the agent framework via ContextVar.
# No reverse import needed: the callback is injected by actor.py at session start.
_llm_metrics_callback: ContextVar[Callable[[str, Any], None] | None] = ContextVar(
    "llm_metrics_callback", default=None
)


def _record_llm_metric(event: str, detail: Any = None) -> None:
    """Fire-and-forget metric recording. No-op if no callback is set.

    Swallows any exception from the callback — instrumentation must never
    break the LLM call flow.
    """
    cb = _llm_metrics_callback.get()
    if cb is not None:
        try:
            cb(event, detail)
        except Exception as e:  # noqa: BLE001
            logger.debug("Metric callback failed for event %r: %s", event, e)


def _record_admission_observation(detail: dict[str, Any]) -> None:
    """Record one admission outcome on the generation span and harness metrics."""
    _record_llm_metric("llm_queue", detail)
    try:
        from opentelemetry import trace as otel_trace

        span = otel_trace.get_current_span()
        if span and span.is_recording():
            span.add_event("llm.queue", attributes=detail)
    except Exception as e:  # noqa: BLE001
        logger.debug("Could not record LLM admission event: %s", e)


@contextmanager
def _track_llm_call(model: str, endpoint: str | None = None, prompt_tokens: int | None = None):
    """Track LLM call for debug purposes (if aster debug handler is available)."""
    if _HAS_DEBUG_HANDLER and _llm_call_context:
        with _llm_call_context(model=model, endpoint=endpoint, prompt_tokens=prompt_tokens):
            yield
    else:
        yield


# Suppress harmless warning about litellm's async callback not being awaited
# (occurs during shutdown when async logging callbacks aren't fully cleaned up)
warnings.filterwarnings(
    "ignore",
    message="coroutine 'Logging.async_success_handler' was never awaited",
    category=RuntimeWarning,
)
# LiteLLM's Responses API bridge occasionally attaches a plain dict where
# OpenAI's Pydantic schema expects ResponseAPIUsage, emitting noisy warnings
# on every Responses API turn.
warnings.filterwarnings(
    "ignore",
    message=r"Pydantic serializer warnings:\s+PydanticSerializationUnexpectedValue\(Expected `ResponseAPIUsage`",
    category=UserWarning,
)


# ============================================================================
# Per-client HTTP transport
# ============================================================================
# Previously this module monkey-patched httpx.AsyncClient globally at import
# time to force max_keepalive_connections=0 (prevents CLOSE_WAIT hangs). That
# affected *every* httpx client in the host process — user code and unrelated
# libraries included — and its config lived in a module global, so the most
# recently constructed client silently won (see GitLab #329).
#
# Instead, each UnifiedLLM client now owns its own httpx client(s), built from
# its HttpConfig, and passes them to litellm per call via litellm's
# caller-provided-client support. No global state, no monkey-patch, and two
# clients with different HttpConfigs stay fully independent.


class _ClientHttp:
    """Per-client HTTP transport: owns httpx clients + litellm wrappers.

    Builds one ``httpx.AsyncClient`` and one ``httpx.Client`` from the given
    ``HttpConfig`` (so the configured connection-pool limits — notably
    ``max_keepalive_connections`` — and timeouts apply to exactly this client's
    requests) and wraps them in the object litellm expects for the target
    provider:

    * The Responses API always routes through litellm's ``base_llm_http_handler``,
      which accepts an ``AsyncHTTPHandler`` / ``HTTPHandler`` for any provider, so
      responses clients always use those wrappers.
    * Chat Completions is provider-specific: OpenAI and OpenAI-compatible
      providers go through the OpenAI SDK path (``client=`` must be an
      ``AsyncOpenAI`` / ``OpenAI``), while anthropic/bedrock/etc. accept the
      ``AsyncHTTPHandler`` / ``HTTPHandler`` wrappers.

    If the correct wrapper can't be built (e.g. provider detection fails or the
    OpenAI SDK client can't be constructed) the corresponding wrapper is left as
    ``None`` and litellm falls back to building its own default client — the call
    still succeeds, it just doesn't get this client's custom pool/timeout.
    """

    def __init__(self, model: str, config: dict[str, Any], http_config: HttpConfig):
        import httpx

        self.http_config = http_config
        self._sync_closed = False
        self._async_closed = False
        self._timeout = http_config.to_httpx_timeout()
        self.limits = http_config.to_httpx_limits()

        # Mirror the SSL / redirect / default-header hardening litellm applies to
        # its own httpx clients, so handing litellm our client only changes the
        # connection-pool limits + timeout — not TLS verification, client certs,
        # or redirect handling (see GitLab #329 review). Falls back to plain
        # limits+timeout if litellm's internals move.
        hardening = self._httpx_hardening()

        # The per-client httpx clients. These are what carry this client's
        # connection-pool limits (incl. max_keepalive_connections) + timeouts.
        # transport is left as httpx's default so ``limits`` actually applies.
        self.httpx_async: httpx.AsyncClient = httpx.AsyncClient(
            limits=self.limits, timeout=self._timeout, **hardening
        )
        self.httpx_sync: httpx.Client = httpx.Client(
            limits=self.limits, timeout=self._timeout, **hardening
        )

        # litellm wrappers, filled in by _build_* below.
        self.async_client: Any = None
        self.sync_client: Any = None
        self._openai_clients: list[Any] = []

    @staticmethod
    def _httpx_hardening() -> dict[str, Any]:
        """Transport kwargs mirroring litellm's own httpx client construction.

        litellm builds its clients with SSL verification (``litellm.ssl_verify`` /
        ``SSL_VERIFY``), an optional client cert (``SSL_CERTIFICATE`` /
        ``litellm.ssl_certificate``), ``follow_redirects=True``, and a default
        User-Agent. We replicate that here so a client that supplies its own
        HttpConfig doesn't silently lose TLS/redirect behaviour.
        """
        try:
            import os

            from litellm.llms.custom_httpx.http_handler import (
                get_default_headers,
                get_ssl_configuration,
            )

            from ._litellm import litellm

            return {
                "verify": get_ssl_configuration(),
                "cert": os.getenv("SSL_CERTIFICATE", getattr(litellm, "ssl_certificate", None)),
                "follow_redirects": True,
                "headers": get_default_headers(),
            }
        except Exception as e:  # noqa: BLE001
            logger.debug("Falling back to minimal httpx transport config: %s", e)
            return {"follow_redirects": True}

    def _build_handler_wrappers(self) -> None:
        """Wrap the httpx clients in litellm's AsyncHTTPHandler / HTTPHandler."""
        from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler

        # AsyncHTTPHandler eagerly creates an httpx.AsyncClient in __init__.
        # Build the wrapper object directly so there is no throwaway async client
        # to leak before replacing it with this _ClientHttp's managed client.
        async_handler = AsyncHTTPHandler.__new__(AsyncHTTPHandler)
        async_handler.timeout = self._timeout
        async_handler.event_hooks = None
        async_handler.client = self.httpx_async
        async_handler.client_alias = None
        self.async_client = async_handler

        sync_handler = HTTPHandler(timeout=self._timeout)
        try:
            sync_handler.client.close()  # close the throwaway sync client
        except Exception:  # noqa: BLE001
            pass
        sync_handler.client = self.httpx_sync
        self.sync_client = sync_handler

    def _build_completion_wrappers(self, model: str, config: dict[str, Any]) -> None:
        """Pick the right litellm client type for a Chat Completions provider."""
        from ._litellm import litellm

        try:
            _, provider, dynamic_api_key, dynamic_api_base = litellm.get_llm_provider(
                model,
                api_key=config.get("api_key"),
                api_base=config.get("api_base") or config.get("base_url"),
                custom_llm_provider=config.get("custom_llm_provider"),
            )
        except Exception as e:  # noqa: BLE001
            # Unknown/ambiguous model — don't risk handing an incompatible client
            # to a handler we can't identify. Let litellm build its own.
            logger.debug(
                "Could not detect provider for %r (%s); using litellm's default HTTP client.",
                model,
                e,
            )
            return

        openai_family = provider == "openai" or provider in getattr(
            litellm, "openai_compatible_providers", []
        )
        if not openai_family:
            # anthropic / bedrock / vertex / ... accept AsyncHTTPHandler|HTTPHandler
            # (guarded by isinstance in their handlers).
            self._build_handler_wrappers()
            return

        # OpenAI SDK path: client= must be an AsyncOpenAI / OpenAI wrapping httpx.
        api_key = config.get("api_key") or dynamic_api_key
        api_base = config.get("api_base") or config.get("base_url") or dynamic_api_base
        # CompletionClient's RetryConfig owns retries; calls set their own value.
        common: dict[str, Any] = {"timeout": self._timeout, "max_retries": 0}
        if api_key:
            common["api_key"] = api_key
        if api_base:
            common["base_url"] = api_base
        try:
            from openai import AsyncOpenAI, OpenAI

            self.async_client = AsyncOpenAI(http_client=self.httpx_async, **common)
            self.sync_client = OpenAI(http_client=self.httpx_sync, **common)
            self._openai_clients = [self.async_client, self.sync_client]
        except Exception as e:  # noqa: BLE001
            # e.g. no API key resolvable — fall back to litellm's own client so
            # auth/behaviour is preserved (this client just loses its custom pool).
            logger.debug(
                "Could not build OpenAI client for %r (%s); using litellm's default HTTP client.",
                model,
                e,
            )
            self.async_client = None
            self.sync_client = None

    @classmethod
    def for_completion(cls, model: str, config: dict[str, Any], http_config: HttpConfig):
        inst = cls(model, config, http_config)
        inst._build_completion_wrappers(model, config)
        return inst

    @classmethod
    def for_responses(cls, model: str, config: dict[str, Any], http_config: HttpConfig):
        inst = cls(model, config, http_config)
        # The Responses API always accepts the handler wrappers, regardless of
        # provider.
        inst._build_handler_wrappers()
        return inst

    def close(self) -> None:
        """Close the sync HTTP resources owned by this client."""
        if self._sync_closed:
            return
        self._sync_closed = True
        for oc in self._openai_clients:
            close = getattr(oc, "close", None)
            if close is not None and not inspect.iscoroutinefunction(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
        try:
            self.httpx_sync.close()
        except Exception:  # noqa: BLE001
            pass

    async def aclose(self) -> None:
        """Close both the sync and async HTTP resources owned by this client."""
        if not self._async_closed:
            self._async_closed = True
            for oc in self._openai_clients:
                close = getattr(oc, "close", None)
                if close is None or not inspect.iscoroutinefunction(close):
                    continue
                try:
                    await close()
                except Exception:  # noqa: BLE001
                    pass
            try:
                await self.httpx_async.aclose()
            except Exception:  # noqa: BLE001
                pass
        self.close()


# ── Response cleanup: JSON parsing ────────────────────────────────────
# Intercept point: JSON extraction and cleanup for structured output.
# Handles fence removal, control char cleanup, escape fixing, nested
# extraction. Consider making this an extensible pipeline in the future.
