# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import math
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RetryConfig(BaseModel):
    """Retry behaviour for LLM API calls."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    max_retries: int = Field(default=3, ge=0)
    base_delay: float = Field(default=1.0, ge=0.0)
    max_delay: float = Field(default=60.0, ge=0.0)
    exponential_base: float = Field(default=2.0, ge=1.0)
    jitter_factor: float = Field(default=0.3, ge=0.0, le=1.0)
    rate_limit_extra_retries: int = Field(default=3, ge=0)
    rate_limit_base_delay: float = Field(default=3.0, ge=0.0)
    rate_limit_backoff_base: float = Field(default=3.0, ge=1.0)
    retryable_status_codes: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504, 529})
    retryable_exceptions: tuple[type[Exception], ...] = (
        asyncio.TimeoutError,
        TimeoutError,
        ConnectionError,
    )
    retry_on_empty_content: bool = False
    total_timeout: float | None = Field(default=None, gt=0.0)
    on_retry: Callable[[int, Exception, float], None] | None = None

    @field_validator(
        "base_delay",
        "max_delay",
        "exponential_base",
        "jitter_factor",
        "rate_limit_base_delay",
        "rate_limit_backoff_base",
        "total_timeout",
    )
    @classmethod
    def _validate_finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("Retry timing values must be finite numbers")
        return value
