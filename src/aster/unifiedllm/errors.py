# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""UnifiedLLM failures callers may handle independently of the transport.

Malformed replay state is terminal: retrying must not silently drop it.
EmptyContentError participates in the existing empty-output retry policy.
"""


class ReasoningReplayError(RuntimeError):
    """A provider response or replay input violates the assistant-turn contract."""


class ProviderResponseError(RuntimeError):
    """A provider failure returned as a Responses API response object."""

    def __init__(self, code: str | None, message: str | None):
        code = code if isinstance(code, str) else None
        message = message if isinstance(message, str) else None
        self.code = code
        status_codes: dict[str, int] = {
            "server_error": 500,
            "internal_server_error": 500,
            "rate_limit_exceeded": 429,
            "overloaded_error": 529,
        }
        self.status_code = status_codes.get(code, 400) if code is not None else 400
        detail = message or code or "unknown provider error"
        super().__init__(f"Responses API request failed: {detail}")


class EmptyContentError(Exception):
    """A model returned reasoning without the requested final content."""

    def __init__(self, reasoning: str | None = None):
        self.reasoning = reasoning
        super().__init__(
            f"Empty content with reasoning: {reasoning[:100]}..." if reasoning else "Empty content"
        )
