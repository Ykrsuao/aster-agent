# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Backwards-compatible shim for ``aster.platform``."""

from aster.platform import (
    PosixOnlyFeatureError as PosixOnlyFeatureError,
)
from aster.platform import (
    is_native_windows as is_native_windows,
)

__all__ = [
    "PosixOnlyFeatureError",
    "is_native_windows",
]
