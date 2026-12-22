# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dict-like context manager for agent context blocks.

Provides a simple dict-like API for LLM-generated code to manage
what information appears in the system prompt.

Usage:
    self.context["notes"] = "Here are my notes..."              # static
    self.context.set_dynamic("status", "self.format_status()")  # dynamic
    value = self.context["notes"]                                # read
    del self.context["notes"]                                    # remove
    "notes" in self.context                                      # check

Cache lifecycle for DynamicContext blocks:
    set_dynamic("key", "expr")  → stores DynamicContext in _blocks, invalidates cache
    _prepare_context() runs     → evaluates expr, calls _update_resolved({"key": value})
    self.context["key"]         → returns cached value from _dynamic_cache
"""

from __future__ import annotations

from collections.abc import ItemsView, Iterator, KeysView
from dataclasses import dataclass
from typing import Any

from aster.context_blocks import Context, DynamicContext
from aster.context_blocks.exceptions import DynamicNotResolvedError, ProtectedBlockError

_SENTINEL = sentinel("_SENTINEL")


@dataclass(frozen=True)
class ContextDeclaration:
    """One persistent or override block, without resolution or suppression state."""

    value: Any
    prefix: bool = False
    optional: bool = False
    protected: bool = False

    @property
    def expr(self) -> str | None:
        """Expression to evaluate, or None for an arbitrary literal value."""
        return self.value.expr if isinstance(self.value, DynamicContext) else None


class ContextManager:
    """Dict-like API for managing context blocks.

    Stores context blocks as key -> value mappings. Values are either static
    values (any type) or DynamicContext markers (for expressions re-evaluated each turn).

    Single source of truth:
    - Static blocks: value lives in _blocks only. __getitem__ reads from _blocks.
    - DynamicContext blocks: DynamicContext marker in _blocks, resolved value in _dynamic_cache.
      Cache is populated by _update_resolved() after each _prepare_context() run,
      and invalidated on set_dynamic() or __setitem__().

    Protected blocks (system_prompt, self, state) are registered via
    set_protected() / set_dynamic_protected() and cannot be overwritten
    by the LLM-facing API (set / set_dynamic / __setitem__ / __delitem__).
    """

    def __init__(self) -> None:
        self._blocks: dict[str, Any | DynamicContext] = {}
        self.protected_keys: set[str] = set()
        self._dynamic_cache: dict[str, Any] = {}
        self._static: dict[str, bool] = {}
        self._optional: set[str] = set()
        self.disabled_keys: set[str] = set()

    def __setitem__(self, key: str, value: Any) -> None:
        """Set a context block via dict syntax.

        Accepts the same value types as declarative ``context={}`` dicts:
        - ``str``: Literal text, placed in volatile suffix.
        - ``Context(value=...|expr=..., prefix=bool)``: Full control over content and placement.
        - ``DynamicContext("expr")``: Expression block (deprecated, use Context(expr=...)).
        - ``None``: Suppress the block from prompt rendering.

        Args:
            key: Block key (unique identifier).
            value: Block value (str, Context, DynamicContext, None, or any pformat-able object).

        Raises:
            ProtectedBlockError: If key is protected and value is not None/Context.
        """
        if value is None:
            self.disable(key)
            self._optional.discard(key)
            if key in self._blocks and not self.is_protected(key):
                del self._blocks[key]
                self._static.pop(key, None)
            return
        if self.is_protected(key) and not isinstance(value, (Context, DynamicContext)):
            raise ProtectedBlockError(key, "modify")
        self.replace_declaration(key, self.normalize(value))

    @staticmethod
    def normalize(value: Any, *, prefix: bool = False) -> ContextDeclaration:
        """Interpret an input declaration using the caller's implicit placement.

        An explicit Context always supplies its own placement and optional flag.
        Bare values and legacy DynamicContext markers use the supplied default.
        None remains a literal here; each input API owns suppression semantics.
        """
        if isinstance(value, Context):
            raw = DynamicContext(value.expr) if value.expr is not None else value.value
            return ContextDeclaration(raw, prefix=value.prefix, optional=value.optional)
        return ContextDeclaration(value, prefix=prefix)

    def declaration(self, key: str) -> ContextDeclaration:
        """Read a complete block declaration without evaluating its expression."""
        return ContextDeclaration(
            self._blocks[key],
            prefix=self.is_static(key),
            optional=self.is_optional(key),
            protected=self.is_protected(key),
        )

    def declarations(self) -> Iterator[tuple[str, ContextDeclaration]]:
        """Iterate declarations, including suppressed blocks, in insertion order."""
        for key in self._blocks:
            yield key, self.declaration(key)

    def replace_declaration(self, key: str, declaration: ContextDeclaration) -> None:
        """Install a complete declaration through the trusted framework API.

        Existing protection is retained. None is stored as a literal; callers
        adapting declarations or old snapshot formats handle suppression first.
        Resolution caches and suppression are reset together with the declaration.
        """
        self._blocks[key] = declaration.value
        self._static[key] = declaration.prefix
        self.set_optional(key, declaration.optional)
        if declaration.protected:
            self.protected_keys.add(key)
        self.disabled_keys.discard(key)
        self._invalidate(key)

    def is_protected(self, key: object) -> bool:
        """Return whether mutations through the user API are guarded."""
        return key in self.protected_keys

    def user_keys(self) -> set[str]:
        """Return the declared block keys visible in the user-facing mapping."""
        return self._blocks.keys() - self.protected_keys

    def set(
        self,
        key: str,
        value: str | None = None,
        *,
        expr: str | None = None,
        prefix: bool = False,
        optional: bool = False,
    ) -> None:
        """Set a context block — convenience method with keyword arguments.

        Equivalent to ``context_manager[key] = Context(value, expr=expr, prefix=prefix)``
        but friendlier for callers who prefer explicit keyword args.

        Args:
            key: Block key.
            value: Literal text content (mutually exclusive with expr).
            expr: Python expression re-evaluated each LLM turn.
            prefix: Place in cacheable prefix if True, volatile suffix if False.
            optional: Evict this block first when over the context budget.
        """
        if value is not None and expr is not None:
            raise TypeError("set() takes value or expr, not both")
        if value is None and expr is None:
            self[key] = None
            return
        if expr is not None or prefix or optional:
            self[key] = Context(value, expr=expr, prefix=prefix, optional=optional)
        else:
            self[key] = value

    def set_static(self, key: str, value: Any = _SENTINEL, *, expr: str | None = None) -> None:
        """Set a static context block (placed in the cacheable prefix).

        Static blocks live in the stable, cacheable prefix of the prompt. The
        ``static`` partition and the value *kind* are independent axes: a static
        block can hold a plain value OR a re-evaluated expression. Pass
        ``value`` for a plain, unchanging value. Pass ``expr`` to register a
        block that is re-evaluated every turn yet still rendered in the cacheable
        prefix (the same shape framework blocks like ``<self>`` use).

        Args:
            key: Block key (unique identifier).
            value: Plain value to store (mutually exclusive with ``expr``).
            expr: Python expression re-evaluated each turn (keyword-only,
                mutually exclusive with ``value``).

        Raises:
            ProtectedBlockError: If key is protected.
            TypeError: If both ``value`` and ``expr`` are given, neither is
                given, or ``value`` is a DynamicContext (use ``expr=`` instead).
        """
        if key in self.protected_keys:
            raise ProtectedBlockError(key, "modify")

        if expr is not None and _SENTINEL is not value:
            raise TypeError("Cannot specify both value and expr=")

        if expr is not None:
            value = DynamicContext(expr)
        elif _SENTINEL is not value:
            if isinstance(value, DynamicContext):
                raise TypeError(
                    f"Use self.context.set_static({key!r}, expr={value.expr!r}) "
                    f"instead of passing a DynamicContext as value"
                )
        else:
            raise TypeError("set_static() requires either value or expr=")

        self.replace_declaration(key, ContextDeclaration(value, prefix=True))

    def set_dynamic(self, key: str, expr: str | None = None, *, value: Any = _SENTINEL) -> None:
        """Set a dynamic context block (placed in the volatile suffix).

        Accepts either an expression string (positional, re-evaluated each turn)
        or a plain value (keyword-only ``value=``).

        Args:
            key: Block key (unique identifier).
            expr: Python expression to evaluate each turn.
            value: Plain value to store in the dynamic partition (keyword-only).

        Raises:
            ProtectedBlockError: If key is protected.
            TypeError: If both expr and value= are provided.
        """
        if key in self.protected_keys:
            raise ProtectedBlockError(key, "modify")

        if expr is not None and _SENTINEL is not value:
            raise TypeError("Cannot specify both expr and value=")

        if expr is not None:
            value = DynamicContext(expr)
        elif _SENTINEL is value:
            raise TypeError("set_dynamic() requires either expr or value=")
        self.replace_declaration(key, ContextDeclaration(value))

    def is_static(self, key: str) -> bool:
        """Return True if the block is in the static (cacheable) partition."""
        return self._static.get(key, False)

    def is_optional(self, key: str) -> bool:
        """Return whether the block is evicted first when the context is over budget."""
        return key in self._optional

    def set_optional(self, key: str, optional: bool) -> None:
        """Set eviction metadata for an existing block without changing its value."""
        if key not in self._blocks:
            raise KeyError(key)
        if optional:
            self._optional.add(key)
        else:
            self._optional.discard(key)

    def __getitem__(self, key: str) -> Any:
        """Get the value of a context block.

        Static blocks: Returns the original value directly from _blocks.
        DynamicContext blocks: Returns the last resolved value from _dynamic_cache.

        Raises:
            KeyError: If key not found.
            DynamicNotResolvedError: If accessing a DynamicContext block before the
                first LLM turn (expression hasn't been evaluated yet).
        """
        if key not in self._blocks:
            raise KeyError(key)

        value = self._blocks[key]

        # Static block: return directly (single source of truth)
        if not isinstance(value, DynamicContext):
            return value

        # DynamicContext block: return from cache, or raise if not yet resolved
        if key not in self._dynamic_cache:
            raise DynamicNotResolvedError(key, value.expr)
        return self._dynamic_cache[key]

    def __delitem__(self, key: str) -> None:
        """Remove a context block.

        Raises:
            KeyError: If key not found.
            ProtectedBlockError: If key is protected.
        """
        if key not in self._blocks:
            raise KeyError(key)
        if key in self.protected_keys:
            raise ProtectedBlockError(key, "remove")
        del self._blocks[key]
        self._static.pop(key, None)
        self._optional.discard(key)
        self.disabled_keys.discard(key)
        self._invalidate(key)

    def __contains__(self, key: object) -> bool:
        """Check if a context block exists."""
        return key in self._blocks

    def __len__(self) -> int:
        return len(self._blocks)

    def __iter__(self) -> Iterator[str]:
        return iter(self._blocks)

    def keys(self) -> KeysView[str]:
        """Return block keys."""
        return self._blocks.keys()

    def disable(self, *keys: str) -> None:
        """Suppress named blocks from prompt construction without deleting them.

        Disabled keys are omitted no matter which source would provide them:
        framework defaults (``system_prompt``, ``self``, ``state``), strategy
        blocks (``strategy_prompt``, ``execution_context``), user blocks,
        decorator/scoped context, or skill-registered blocks. Disabling is
        reversible with :meth:`enable` and is allowed for protected blocks.
        """
        self.disabled_keys.update(keys)
        for key in keys:
            self._invalidate(key)

    def enable(self, *keys: str) -> None:
        """Re-enable named blocks previously suppressed with :meth:`disable`."""
        for key in keys:
            self.disabled_keys.discard(key)

    def is_enabled(self, key: str) -> bool:
        """Return True if a block key is eligible for rendering."""
        return key not in self.disabled_keys

    def is_disabled(self, key: str) -> bool:
        """Return True if a block key is currently suppressed."""
        return key in self.disabled_keys

    def disabled(self) -> set[str]:
        """Return a copy of currently suppressed block keys."""
        return set(self.disabled_keys)

    def _raw_items(self) -> ItemsView[str, Any]:
        """Return raw key-value pairs including DynamicContext markers.

        Legacy inspection helper. Framework consumers use declarations() to
        read placement, optionality and protection together with the raw value.
        """
        return self._blocks.items()

    def get(self, key: str, default: Any = None) -> Any:
        """Get a block value, returning default if not found.

        Like dict.get() — returns default instead of raising KeyError.
        """
        try:
            return self[key]
        except KeyError:
            return default

    def pop(self, key: str, *args: Any) -> Any:
        """Remove and return a block value.

        Like dict.pop() — returns default if provided, raises KeyError otherwise.
        """
        if key not in self._blocks:
            if args:
                return args[0]
            raise KeyError(key)
        if key in self.protected_keys:
            raise ProtectedBlockError(key, "remove")

        # Get value before removal
        raw = self._blocks[key]
        if isinstance(raw, DynamicContext):
            value = self._dynamic_cache.get(key, raw)
        else:
            value = raw

        del self._blocks[key]
        self._static.pop(key, None)
        self._optional.discard(key)
        self.disabled_keys.discard(key)
        self._invalidate(key)
        return value

    def _invalidate(self, key: str) -> None:
        """Invalidate cached resolved value for a dynamic block.

        Called on set, set_dynamic, delete, and pop to ensure
        stale cache entries are cleared.
        """
        self._dynamic_cache.pop(key, None)

    def apply_override(self, key: str, value: Any | DynamicContext | None) -> None:
        """Apply a single context block override, routing through the correct API.

        Handles both protected and unprotected keys. Used by Agent._apply_context_dict
        to apply class-level and instance-level context overrides at init time.

        Plain overrides preserve placement only for protected framework blocks.
        Explicit Context declarations supply their own placement; ordinary user
        overrides use the suffix, matching __setitem__.
        """
        if value is None or isinstance(value, Context) or not self.is_protected(key):
            self[key] = value
        else:
            self.replace_declaration(key, self.normalize(value, prefix=self.is_static(key)))

    def _update_resolved(self, resolved: dict[str, Any]) -> None:
        """Cache resolved DynamicContext block values.

        Called by _prepare_context() after evaluating all DynamicContext expressions.
        Only DynamicContext block values should be cached — static blocks are read
        directly from _blocks.
        """
        self._dynamic_cache.update(resolved)

    # ------------------------------------------------------------------
    # Internal protected-block API (used by Agent.__init__, not by LLMs)
    # ------------------------------------------------------------------

    def set_static_protected(self, key: str, value: Any = None, *, expr: str | None = None) -> None:
        """Register a protected block in the static (cacheable) partition.

        Protected blocks cannot be modified by the LLM-facing API.

        Args:
            key: Block key.
            value: Plain value to store.
            expr: Python expression to evaluate each turn (keyword-only).
        """
        if expr is not None:
            value = DynamicContext(expr)
        self.replace_declaration(key, ContextDeclaration(value, prefix=True, protected=True))

    def set_dynamic_protected(
        self, key: str, expr: str | None = None, *, value: Any = _SENTINEL
    ) -> None:
        """Register a protected block in the dynamic (volatile) partition.

        Protected blocks cannot be modified by the LLM-facing API.
        Expressions are re-evaluated each LLM turn.

        Args:
            key: Block key.
            expr: Python expression to evaluate each turn.
            value: Plain value to store (keyword-only).
        """
        if expr is not None:
            value = DynamicContext(expr)
        elif _SENTINEL is value:
            raise TypeError("set_dynamic_protected() requires either expr or value=")
        self.replace_declaration(key, ContextDeclaration(value, protected=True))

    def remove_protected(self, key: str) -> None:
        """Remove a protected block (used by _apply_context_dict with value=None).

        Args:
            key: Block key to remove.

        Raises:
            KeyError: If key not found.
        """
        if key not in self._blocks:
            raise KeyError(key)
        del self._blocks[key]
        self.protected_keys.discard(key)
        self._static.pop(key, None)
        self._optional.discard(key)
        self.disabled_keys.discard(key)
        self._invalidate(key)
