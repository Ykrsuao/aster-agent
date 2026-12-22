# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve marker annotations containing TYPE_CHECKING-only names."""

from __future__ import annotations

import builtins
from typing import Any


class _UnresolvedRef:
    """Placeholder for TYPE_CHECKING-only names when resolving Annotated markers."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attr: str) -> _UnresolvedRef:
        return _UnresolvedRef(f"{self._name}.{attr}")

    def __getitem__(self, _item: Any) -> _UnresolvedRef:
        return _UnresolvedRef(f"{self._name}[...]")

    def __or__(self, other: Any) -> _UnresolvedRef:
        return _UnresolvedRef(f"{self._name} | {other}")

    def __ror__(self, other: Any) -> _UnresolvedRef:
        return _UnresolvedRef(f"{other} | {self._name}")


class _ForwardRefNS(dict):
    def __missing__(self, key: str) -> Any:
        if hasattr(builtins, key):
            return getattr(builtins, key)
        return _UnresolvedRef(key)
