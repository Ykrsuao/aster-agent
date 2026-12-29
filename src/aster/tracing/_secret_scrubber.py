# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Secret scrubbing for telemetry spans.

Intercepts OpenTelemetry spans before export and redacts detected secrets
from attributes, names, error statuses, and events.

Core string/value redaction lives in ``aster._redaction`` and is re-exported
here for backwards compatibility.

Usage::

    from aster.tracing._secret_scrubber import SecretScrubSpanProcessor

    provider.add_span_processor(SecretScrubSpanProcessor(inner_processor))
"""

import logging
from copy import copy
from typing import Any

from aster._redaction import (
    _OPAQUE_PROVIDER_STATE_KEYS as _OPAQUE_PROVIDER_STATE_KEYS,
)
from aster._redaction import (
    _SECRET_PATTERNS as _SECRET_PATTERNS,
)
from aster._redaction import (
    _SENSITIVE_KEYS as _SENSITIVE_KEYS,
)
from aster._redaction import (
    REDACTED as REDACTED,
)
from aster._redaction import (
    ScrubStats as ScrubStats,
)
from aster._redaction import (
    _is_opaque_provider_state_key as _is_opaque_provider_state_key,
)
from aster._redaction import (
    _is_sensitive_key as _is_sensitive_key,
)
from aster._redaction import (
    _redact_key as _redact_key,
)
from aster._redaction import (
    _scrub_value as _scrub_value,
)
from aster._redaction import (
    scrub_string as scrub_string,
)
from aster._redaction import (
    scrub_value as scrub_value,
)
from aster._redaction import (
    stats as stats,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# OpenTelemetry SpanProcessor
# ---------------------------------------------------------------------------
try:
    from opentelemetry.attributes import BoundedAttributes
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
    from opentelemetry.sdk.util import BoundedList
    from opentelemetry.trace import Status

    def _scrub_span(span: ReadableSpan) -> ReadableSpan:
        attributes, redacted_count = scrub_value(dict(span.attributes or {}))
        name, count = scrub_value(span.name)
        redacted_count += count

        status = span.status
        if status.description:
            description, count = scrub_value(status.description)
            if count:
                status = Status(status.status_code, description)
                redacted_count += count

        events = []
        events_redacted = 0
        for event in span.events:
            event_name, name_count = scrub_value(event.name)
            event_attributes, attribute_count = scrub_value(dict(event.attributes or {}))
            if name_count or attribute_count:
                scrubbed_event = copy(event)
                scrubbed_event._name = event_name
                if attribute_count:
                    scrubbed_event._attributes = BoundedAttributes(attributes=event_attributes)
                    scrubbed_event._attributes.dropped = event.dropped_attributes
                event = scrubbed_event
                events_redacted += name_count + attribute_count
            events.append(event)
        redacted_count += events_redacted

        if not redacted_count:
            return span

        # Exporters can run concurrently; never mutate their shared ReadableSpan.
        scrubbed = copy(span)
        scrubbed._name = name
        scrubbed._status = status
        attributes["secrets.redacted_count"] = redacted_count
        scrubbed._attributes = BoundedAttributes(attributes=attributes)
        scrubbed._attributes.dropped = span.dropped_attributes
        if events_redacted:
            scrubbed._events = BoundedList.from_seq(None, events)
            scrubbed._events.dropped = span.dropped_events
        stats.record_span()
        logger.debug("Scrubbed %d secrets from span %s", redacted_count, name)
        return scrubbed

    class SecretScrubSpanProcessor(SpanProcessor):
        """Scrub span content before passing it to another SpanProcessor.

        Also adds ``secrets.redacted_count`` to each span that had secrets,
        for observability into how often scrubbing fires.
        """

        def __init__(self, inner: SpanProcessor, *, resource: Resource | None = None) -> None:
            self._resource = resource
            self._inner = inner

        @property
        def inner(self) -> SpanProcessor:
            """The wrapped span processor (e.g. Batch/Simple)."""
            return self._inner

        def on_start(self, span: Span, parent_context: Any = None) -> None:
            self._inner.on_start(span, parent_context)

        def on_end(self, span: ReadableSpan) -> None:
            try:
                scrubbed = _scrub_span(span)
                if self._resource is not None:
                    if scrubbed is span:
                        scrubbed = copy(span)
                    scrubbed._resource = self._resource
            except Exception:
                # Neither the raw span nor an exception containing it may leave this boundary.
                logger.warning("Dropped telemetry span because secret scrubbing failed")
                return
            self._inner.on_end(scrubbed)

        def shutdown(self) -> None:
            self._inner.shutdown()

        def force_flush(self, timeout_millis: int = 30000) -> bool:
            return self._inner.force_flush(timeout_millis)

except ImportError as exc:  # pragma: no cover - opentelemetry always installed in tests
    logger.warning("opentelemetry.sdk not available; SecretScrubSpanProcessor disabled: %s", exc)
