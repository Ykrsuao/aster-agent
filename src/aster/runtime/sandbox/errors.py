# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exceptions raised by the sandboxed cell-execution backend.

Defined in ``aster.errors.sandbox`` and re-exported here so existing imports
keep working without introducing a dependency from ``aster.errors`` to
``aster.runtime``.
"""

from __future__ import annotations

from aster.errors.sandbox import (
    CellMemoryError as CellMemoryError,
)
from aster.errors.sandbox import (
    CellSerializationError as CellSerializationError,
)
from aster.errors.sandbox import (
    CellTimeoutError as CellTimeoutError,
)
from aster.errors.sandbox import (
    SandboxError as SandboxError,
)
from aster.errors.sandbox import (
    SandboxExecutionError as SandboxExecutionError,
)
from aster.errors.sandbox import (
    SandboxUnavailable as SandboxUnavailable,
)
from aster.errors.sandbox import (
    WorkerDiedError as WorkerDiedError,
)

__all__ = [
    "CellMemoryError",
    "CellSerializationError",
    "CellTimeoutError",
    "SandboxError",
    "SandboxExecutionError",
    "SandboxUnavailable",
    "WorkerDiedError",
]
