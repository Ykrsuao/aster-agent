# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cached renderer: partitions blocks by ``metadata.static`` for prefix caching.

Structure produced:

    (SYSTEM)    static blocks, stable across turns — cacheable prefix
    (events)    the full event history, including each response's sent context
    (METADATA)  standalone cache boundary, translated by the provider formatter
    (USER)      trailing message wrapping dynamic blocks in a ``<context>``
                envelope (always emitted as its own message — never merged
                into a historical event — so the bytes of every prior
                message stay stable across consecutive renders, which is
                what enables provider-side prompt caching to hit on the
                event tail)

Implemented as a single :class:`CachedBlockFormatter`. Pair with the stock
``OpenAIProviderFormatter``; no paired provider formatter is needed.

Decoration is minimal by design: no "you are an agent" prose. The format
description mirrors XMLBlockFormatter since the wire format is the same XML
envelope.
"""

from collections.abc import Sequence
from typing import Any
from xml.sax.saxutils import quoteattr

from aster.context_blocks.formatter import (
    FORMAT_XML,
    BlockFormatter,
    FormatType,
    _event_blocks_to_messages,
    _xml_system_block,
)
from aster.context_blocks.models import (
    BlockPart,
    MessagePart,
    RenderedMessage,
    ResolvedBlock,
    Role,
    TextPart,
)
from aster.llm_types import CacheBoundary, ContextUpdate, LLMResponse


def _context_update_message(update: ContextUpdate) -> RenderedMessage:
    instruction = (
        "Current dynamic context: replace all previous dynamic blocks."
        if update.reset
        else "Dynamic context update: replace only listed blocks; retain the others."
    )
    parts: list[MessagePart] = [TextPart(text=f"<context>\n{instruction}\n")]
    for key, content in update.blocks.items():
        if content is None:
            content = f"<removed_context name={quoteattr(key)} />"
        parts.extend([BlockPart(key=key, content=content), TextPart(text="\n")])
    parts.append(TextPart(text="</context>"))
    content = "".join(part.content if isinstance(part, BlockPart) else part.text for part in parts)
    return RenderedMessage(role=Role.USER, content=content, parts=parts)


def compact_dynamic_context(
    messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
    rendered_messages: Sequence[RenderedMessage],
) -> tuple[ContextUpdate | None, Sequence[RenderedMessage], int]:
    """Diff the full suffix against context still visible after middleware.

    Mutate only the terminal suffix. Unrecognized or edited envelopes pass
    through unchanged; their original block metadata must not become a baseline.
    """
    if (
        len(messages) < 2
        or not isinstance(messages[-2], CacheBoundary)
        or len(rendered_messages) < 2
        or not isinstance(rendered_messages[-2].replay_message, CacheBoundary)
    ):
        return None, rendered_messages, 0
    source = rendered_messages[-1]
    if (
        source.role != Role.USER
        or source.parts is None
        or not isinstance(source.content, str)
        or messages[-1] != {"role": "user", "content": source.content}
        or not source.content.startswith("<context>\n")
        or "".join(p.content if isinstance(p, BlockPart) else p.text for p in source.parts)
        != source.content
    ):
        return None, rendered_messages, 0

    known: dict[str, str] = {}
    complete = False
    for index, response in enumerate(messages[:-2]):
        if isinstance(response, dict) and response.get("role") == "user":
            text = response.get("content")
            following = messages[index + 1]
            if (
                isinstance(text, str)
                and text.startswith("<context>")
                and not (
                    isinstance(following, LLMResponse)
                    and following.replay_dynamic_context
                    and following.context_update is not None
                    and following.dynamic_context == text
                )
            ):
                known.clear()
                complete = False
        if not isinstance(response, LLMResponse) or not response.replay_dynamic_context:
            continue
        update = response.context_update
        if (
            update is None
            or index == 0
            or messages[index - 1] != {"role": "user", "content": response.dynamic_context}
            or _context_update_message(update).content != response.dynamic_context
        ):
            known.clear()
            complete = False
            continue
        if update.reset:
            known.clear()
            complete = True
        for key, value in update.blocks.items():
            if value is None:
                known.pop(key, None)
            else:
                known[key] = value

    current = {p.key: p.content for p in source.parts if isinstance(p, BlockPart)}
    changed: dict[str, str | None] = {
        key: value for key, value in current.items() if known.get(key) != value
    }
    if complete:
        changed.update({key: None for key in known if key not in current})
    else:
        changed = dict(current)
    if complete and not changed:
        messages.pop()
        return None, rendered_messages[:-1], -len(source.content)

    update = ContextUpdate(reset=not complete, blocks=changed)
    replacement = _context_update_message(update)
    replacement_content = replacement.content or ""
    messages[-1] = {"role": "user", "content": replacement_content}
    rendered = (*rendered_messages[:-1], replacement)
    return update, rendered, len(replacement_content) - len(source.content)


def _partition(
    system_blocks: list[ResolvedBlock],
) -> tuple[list[ResolvedBlock], list[ResolvedBlock]]:
    """Split SYSTEM-role blocks into (static, dynamic) by metadata flag."""
    static: list[ResolvedBlock] = []
    dynamic: list[ResolvedBlock] = []
    for b in system_blocks:
        (static if b.metadata.static else dynamic).append(b)
    return static, dynamic


def _xml_concat(blocks: list[ResolvedBlock], separator: str = "\n\n") -> str:
    return separator.join(_xml_system_block(b) for b in blocks)


def _concat_parts(
    blocks: list[ResolvedBlock], separator: str = "\n\n"
) -> tuple[str, list[MessagePart]]:
    """Render ``blocks`` as XML and return (joined_content, parts) for journaling."""
    pieces = [_xml_system_block(b) for b in blocks]
    parts: list[MessagePart] = []
    for i, (block, rendered) in enumerate(zip(blocks, pieces, strict=True)):
        if i > 0:
            parts.append(TextPart(text=separator))
        parts.append(BlockPart(key=block.key, content=rendered))
    return separator.join(pieces), parts


class CachedBlockFormatter(BlockFormatter):
    """Partitions system blocks into a static prefix and a dynamic suffix.

    The static half becomes a SYSTEM message at the head of the output. The
    dynamic half, if any, is wrapped in a ``<context>`` envelope and emitted
    as its own trailing USER message — always appended, never merged into a
    historical event. Merging would mutate the bytes of a prior event message
    when a later turn becomes the new trailing event, which breaks
    provider-side prompt caching for the entire event tail (see issue #208).

    Both the SYSTEM message and the trailing ``<context>`` USER message carry
    ``parts`` with per-block references so the journal publisher can
    content-address each block individually.

    Sent suffixes are retained before their responses so the next request can
    reuse the complete prior input. Removing a response also removes its suffix.

    A standalone CacheBoundary separates history from live context. Its position
    is decided here; the provider formatter passes the object through unchanged.
    Only UnifiedLLM interprets it when preparing the provider request.
    """

    @property
    def format_type(self) -> FormatType:
        return FORMAT_XML

    def format_description(self) -> str:
        return (
            "Your prompt is organized in XML context blocks: `<name>CONTENT</name>`.\n"
            "Blocks produced by `self.context.set_dynamic()` carry an "
            '`expr="..."` attribute whose value is the Python expression '
            "re-evaluated each turn.\n"
            "Dynamic context updates replace listed blocks; "
            '`<removed_context name="..." />` removes that block.\n'
            'Event history: system entries in `<sys tag="N">`; '
            'reference via `self.events["N"]`.'
        )

    def format(self, blocks: list[ResolvedBlock]) -> list[RenderedMessage]:
        system_blocks = [b for b in blocks if b.role == Role.SYSTEM]
        message_blocks = [b for b in blocks if b.role != Role.SYSTEM]

        static_blocks, dynamic_blocks = _partition(system_blocks)

        # When no blocks are marked static, fall back to XMLBlockFormatter-style:
        # put everything in SYSTEM. The caching partition only activates when at
        # least one block is explicitly marked static.
        if not static_blocks:
            static_blocks = dynamic_blocks
            dynamic_blocks = []

        messages: list[RenderedMessage] = []
        if static_blocks:
            content, parts = _concat_parts(static_blocks)
            messages.append(RenderedMessage(role=Role.SYSTEM, content=content, parts=parts))

        for message in _event_blocks_to_messages(
            message_blocks, wrap_content=_xml_message_content_shim
        ):
            response = message.replay_message
            if isinstance(response, LLMResponse) and response.replay_dynamic_context:
                # Retain what the model saw, not a fresh evaluation of old state.
                messages.append(RenderedMessage(role=Role.USER, content=response.dynamic_context))
            messages.append(message)

        if dynamic_blocks or any(
            isinstance(m.replay_message, LLMResponse) and m.replay_message.replay_dynamic_context
            for m in messages
        ):
            dynamic_rendered = [_xml_system_block(b) for b in dynamic_blocks]
            suffix_inner = "\n".join(dynamic_rendered)
            suffix = f"<context>\n{suffix_inner}\n</context>"
            # Build parts for the <context>...</context> envelope.
            envelope_parts: list[MessagePart] = [TextPart(text="<context>\n")]
            for i, (block, rendered) in enumerate(
                zip(dynamic_blocks, dynamic_rendered, strict=True)
            ):
                if i > 0:
                    envelope_parts.append(TextPart(text="\n"))
                envelope_parts.append(BlockPart(key=block.key, content=rendered))
            envelope_parts.append(TextPart(text="\n</context>"))

            # Always append; never merge into a trailing event. Merging would
            # mutate the bytes of a historical event message whenever a later
            # turn becomes the new trailing event, breaking provider prompt
            # caching for the entire event tail (issue #208).
            messages.append(RenderedMessage(role=Role.METADATA, replay_message=CacheBoundary()))
            messages.append(
                RenderedMessage(
                    role=Role.USER,
                    content=suffix,
                    parts=envelope_parts,
                )
            )

        return messages


def _xml_message_content_shim(block: ResolvedBlock) -> str:
    """Small indirection so ToolCallEvent fan-out still works via the shared helper."""
    from aster.context_blocks.formatter import _xml_message_content

    return _xml_message_content(block)
