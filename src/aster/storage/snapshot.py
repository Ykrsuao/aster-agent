# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent snapshot — intermediate representation of serializable agent state.

``AgentSnapshot`` captures everything needed to save/restore an agent.
Pydantic models provide validation and JSON serialization out of the box.
"""

import logging
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, field_serializer, field_validator

from aster.context_blocks import DynamicContext
from aster.errors.storage import DeserializationError, SerializationError
from aster.runtime.context_manager import ContextDeclaration
from aster.storage.markers import is_nosnapshot_field, is_nosnapshot_value
from aster.storage.serialization import SKIP, deserialize, serialize

SNAPSHOT_VERSION: Final = 2

logger = logging.getLogger(__name__)


class StaticContextBlock(BaseModel):
    """A static context block with a JSON-serializable value."""

    key: str
    type: Literal["static"] = "static"
    value: Any = None
    prefix: bool | None = None
    optional: bool = False


class DynamicContextBlock(BaseModel):
    """A dynamic context block with a Python expression string."""

    key: str
    type: Literal["dynamic"] = "dynamic"
    expr: str
    prefix: bool = False
    optional: bool = False


class AgentSnapshot(BaseModel):
    """Intermediate representation of serializable agent state.

    Captures everything needed to restore an agent to a prior state.
    Uses Pydantic for validation and JSON serialization.
    """

    # Match json.dumps and preserve non-finite values when restoring untyped state.
    model_config = ConfigDict(ser_json_inf_nan="constants")

    version: int = SNAPSHOT_VERSION
    context: list[StaticContextBlock | DynamicContextBlock] = []
    disabled_context: list[str] = []
    attributes: dict[str, Any] = {}
    type_allowlist: set[str] = set()

    @field_serializer("type_allowlist")
    @classmethod
    def _serialize_allowlist(cls, v: set[str]) -> list[str]:
        return sorted(v)

    @field_validator("type_allowlist", mode="before")
    @classmethod
    def _validate_allowlist(cls, v: Any) -> set[str]:
        if isinstance(v, (list, tuple)):
            return set(v)
        return v

    @staticmethod
    def from_agent(agent: Any, *, strict: bool = False) -> AgentSnapshot:
        """Extract serializable state from an agent.

        Args:
            agent: An Agent instance.
            strict: Reject unsupported user attributes and nested state instead
                of skipping them, including entries in ``SnapshotVars``.
                Conversation checkpoints use this to avoid offering partial state.

        Returns:
            An AgentSnapshot capturing the agent's current state.

        Raises:
            SerializationError: If a context block value or user attribute is
                not JSON-serializable.
        """
        all_allowlist: set[str] = set()

        context_blocks: list[StaticContextBlock | DynamicContextBlock] = []
        for key, declaration in agent.context_manager.declarations():
            if declaration.protected:
                continue  # Framework blocks are recreated by __init__
            if declaration.expr is not None:
                context_blocks.append(
                    DynamicContextBlock(
                        key=key,
                        expr=declaration.expr,
                        prefix=declaration.prefix,
                        optional=declaration.optional,
                    )
                )
            else:
                try:
                    serialized, allowlist = serialize(declaration.value, strict=strict)
                    all_allowlist |= allowlist
                except SerializationError as exc:
                    raise SerializationError(
                        f"Context block {key!r} is not serializable: {exc}"
                    ) from exc
                context_blocks.append(
                    StaticContextBlock(
                        key=key,
                        value=serialized,
                        prefix=declaration.prefix,
                        optional=declaration.optional,
                    )
                )

        attributes: dict[str, Any] = {}
        agent_cls = type(agent)
        for attr_name, attr_value in agent.__dict__.items():
            if attr_name.startswith("_agentdoc_"):
                continue
            if is_nosnapshot_field(agent_cls, attr_name):
                continue
            if is_nosnapshot_value(attr_value):
                continue
            if callable(attr_value):
                continue
            try:
                serialized, allowlist = serialize(attr_value, strict=strict)
            except SerializationError as exc:
                if strict:
                    raise SerializationError(
                        f"Attribute {attr_name!r} cannot be checkpointed: {exc}"
                    ) from exc
                # A single non-serializable attribute must not abort the whole
                # snapshot — that silently loses ALL durable state (vars, todos,
                # ...). Skip it and warn so the failure is visible but recoverable.
                logger.warning(
                    "Snapshot: skipping non-serializable attribute %r (%s): %s",
                    attr_name,
                    type(attr_value).__name__,
                    exc,
                )
                continue
            all_allowlist |= allowlist
            if serialized is SKIP:
                continue
            attributes[attr_name] = serialized

        return AgentSnapshot(
            version=SNAPSHOT_VERSION,
            context=context_blocks,
            disabled_context=sorted(agent.context_manager.disabled()),
            attributes=attributes,
            type_allowlist=all_allowlist,
        )

    def restore(self, agent: Any, *, strict: bool = False) -> None:
        """Restore this snapshot's state into an agent, mutating it in place.

        Note: this performs additive restoration — it does not clear
        pre-existing context blocks or attributes on the target agent.
        The expected usage is with a freshly constructed agent (via
        ``StorageManager.restore_snapshot()``), not an agent with
        in-progress state.

        Args:
            agent: A freshly constructed Agent instance to restore into.
            strict: Raise if any saved attribute cannot be restored.

        By default, an attribute that fails to deserialize is skipped with a
        warning. Strict restoration raises instead so a host cannot report an
        incomplete conversation checkpoint as successfully restored.

        Raises:
            SerializationError: If the snapshot version doesn't match.
            DeserializationError: If a static context block can't be restored.
        """
        if self.version != SNAPSHOT_VERSION:
            raise SerializationError(
                f"Snapshot version mismatch: expected {SNAPSHOT_VERSION}, got {self.version}"
            )

        for block in self.context:
            manager = agent.context_manager
            if isinstance(block, DynamicContextBlock):
                value = DynamicContext(block.expr)
                prefix = block.prefix
            else:
                value = deserialize(block.value, self.type_allowlist)
                # The legacy literal format has no placement field. User
                # literals restore to the suffix; external snapshots containing
                # framework keys retain the protected literal prefix behavior.
                prefix = (
                    block.prefix if block.prefix is not None else manager.is_protected(block.key)
                )
                if block.prefix is None and not prefix:
                    if value is None:
                        manager[block.key] = None
                        continue
                    # Legacy user literals went through __setitem__, which
                    # interprets a serialized Context object as a declaration.
                    declaration = manager.normalize(value)
                    value, prefix = declaration.value, declaration.prefix
            manager.replace_declaration(
                block.key,
                ContextDeclaration(value, prefix=prefix, optional=block.optional),
            )

        if self.disabled_context:
            agent.context_manager.disable(*self.disabled_context)

        for attr_name, attr_value in self.attributes.items():
            try:
                value = deserialize(attr_value, self.type_allowlist)
            except DeserializationError as exc:
                if strict:
                    raise
                # Mirror ``from_agent``: one unrestorable attribute (e.g. nested
                # deeper than ``MAX_SNAPSHOT_DEPTH`` in an older checkpoint) must
                # not abort the whole restore. Skip it and warn.
                logger.warning("Snapshot: skipping non-restorable attribute %r: %s", attr_name, exc)
                continue
            setattr(agent, attr_name, value)
