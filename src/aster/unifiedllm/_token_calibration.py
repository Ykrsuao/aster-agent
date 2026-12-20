# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Token estimation calibration and message block token counting helpers."""

import logging
import sys
from collections.abc import Sequence
from typing import Any, cast

from aster.llm_types import CacheBoundary, LLMResponse, LLMUsage

logger = logging.getLogger(__name__)

class TokenCalibration:
    """Per-model EMA calibration of token estimates against API-reported usage.

    litellm's token_counter uses OpenAI's cl100k_base tokenizer for all models
    and ignores chat-template overhead, under-counting by 1.4–2.4× depending on
    the model family.  After each LLM call we observe the *actual* prompt token
    count from ``response.usage`` and maintain a running ratio so that future
    estimates are corrected.

    The ratio is an exponential moving average (EMA) that adapts quickly —
    after ~10 observations the initial value's influence drops below 3%.
    Before any observation arrives, ``default_ratio`` (1.0) is used — callers
    who want a conservative first estimate can raise this.
    """

    __slots__ = ("_ratios", "_alpha", "_default_ratio")

    def __init__(self, *, alpha: float = 0.3, default_ratio: float = 1.0):
        self._ratios: dict[str, float] = {}
        self._alpha = alpha
        self._default_ratio = default_ratio

    def update(self, model: str, estimated: int, actual: int) -> None:
        """Record one observation after an LLM call."""
        if estimated <= 0 or actual <= 0:
            return
        observed = actual / estimated
        prev = self._ratios.get(model)
        if prev is None:
            self._ratios[model] = observed
        else:
            self._ratios[model] = self._alpha * observed + (1 - self._alpha) * prev

    def ratio(self, model: str) -> float:
        """Current calibration ratio for *model* (default if unseen)."""
        return self._ratios.get(model, self._default_ratio)

    def calibrate(self, model: str, estimated: int) -> int:
        """Apply the calibration ratio to a raw estimate."""
        return int(estimated * self.ratio(model))

    def __repr__(self) -> str:
        entries = ", ".join(f"{m}: {r:.3f}" for m, r in self._ratios.items())
        return f"TokenCalibration({{{entries}}})"


# Module-level singleton so all UnifiedLLM instances share calibration data.
_token_calibration = TokenCalibration()


def _wrapped_block_text(value: Any) -> str | None:
    """Join text from a list of input_text/output_text/text blocks, if any."""
    if not isinstance(value, list):
        return None
    texts = [
        block["text"]
        for block in value
        if isinstance(block, dict) and isinstance(block.get("text"), str)
    ]
    return "\n".join(texts) if texts else None


def _token_counter_block(block: Any) -> Any:
    """Retag one Responses content block into a shape litellm's token_counter
    recognizes (text/image_url/tool_use/tool_result/thinking/tool_reference).
    Anything else (e.g. an already-portable block) passes through unchanged."""
    if not isinstance(block, dict):
        return block
    if block.get("type") in {"input_text", "output_text"}:
        return {**block, "type": "text"}
    if block.get("type") == "input_image":
        return {"type": "image_url", "image_url": block.get("image_url")}
    return block


def _token_counter_messages(
    messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
) -> list[Any]:
    """Build a calibration-only view litellm.token_counter can actually count.

    litellm's token_counter only recognizes text/image_url/tool_use/
    tool_result/thinking/tool_reference block types and raises on
    ResponsesClient's input_text/output_text/input_image blocks (see
    _transform_messages), which would otherwise always fall through to the
    per-message fallback below and silently drop that content from the
    estimate -- collapsing it toward zero and inflating the calibration
    ratio by whatever multiple was missed. The fallback itself only sums
    "text" blocks, so an image billed real tokens by the API still counted
    as zero even after falling back.

    A native function_call_output item's wrapped `output` (see
    _transform_messages) is invisible to token_counter entirely -- confirmed
    against the real counter, a short and a very long tool result count
    identically -- so it never raises and never falls back to the
    per-message loop either; the text is just silently worth zero tokens.
    Representing it as an ordinary role/content message gives it the same
    real chat-template accounting every other message gets.
    """
    view = []
    for msg in messages:
        if not isinstance(msg, dict):
            view.append(msg)
            continue
        content = msg.get("content")
        if isinstance(content, list):
            msg = {
                **msg,
                "content": [_token_counter_block(block) for block in content],
            }
        elif msg.get("type") == "function_call_output":
            text = _wrapped_block_text(msg.get("output"))
            if text is None and isinstance(msg.get("output"), str):
                text = msg["output"]
            if text:
                msg = {"role": "tool", "content": text}
        view.append(msg)
    return view


def _update_token_calibration(
    model: str,
    messages: Sequence[dict[str, Any] | LLMResponse | CacheBoundary],
    usage: LLMUsage,
    tools: list[dict[str, Any]] | None = None,
    *,
    instructions: str | None = None,
) -> None:
    """Update token calibration from an API response's usage data.

    The recorded ratio is ``actual / estimated`` where ``actual`` is the API's
    reported ``prompt_tokens``. For the ratio to reflect the model tokenizer's
    real skew (and not a *coverage* gap), ``estimated`` must count the SAME
    request the API billed:

    * **messages-mode** ``token_counter`` (not a per-message text sum) so the
      chat-template / role framing the API charges is included, and
    * the **tool/function schemas** that were sent (``tools``) — for an agent
      with a large tool surface these are a big, fixed per-call cost that the
      API bills in ``prompt_tokens``. Omitting them (the old behavior, which
      summed only message text) made ``estimated`` far smaller than ``actual``
      and inflated the ratio (observed ~2.7x), which then scaled every
      displayed/triggering token count up by that bogus factor.
    """
    actual = usage.input_tokens
    if actual <= 0:
        return
    # Responses lifts the leading system prompt out of input. It is still
    # billed input, so include it in the estimate without copying history.
    message_list = list(messages)
    if instructions:
        message_list = [{"role": "system", "content": instructions}, *message_list]
    # Calibration is best-effort: it must NEVER raise out of the (already paid)
    # response path. The whole estimate — primary AND fallback — is guarded.
    try:
        from ._litellm import litellm

        counted = _token_counter_messages(message_list)
        try:
            estimated = litellm.token_counter(model=model, messages=counted)
            if tools:
                # Count the full messages+tools payload the way the API bills it,
                # then take the larger of the bare and with-tools counts
                # (with_tools is normally >= bare; max only guards a tokenizer
                # that returns less with tools attached).
                with_tools = litellm.token_counter(
                    model=model, messages=counted, tools=cast(Any, tools)
                )
                estimated = max(estimated, with_tools)
        except Exception:
            # token_counter can reject some message/tool shapes; fall back to the
            # per-message text sum rather than skip calibration entirely.
            estimated = 0
            for msg in counted:
                content = msg.get("content")
                if isinstance(content, str):
                    estimated += litellm.token_counter(model=model, text=content)
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            estimated += litellm.token_counter(
                                model=model, text=part.get("text", "")
                            )
        unifiedllm_mod = sys.modules.get("aster.unifiedllm.unifiedllm")
        calibration = getattr(unifiedllm_mod, "_token_calibration", _token_calibration)
        calibration.update(model, estimated, actual)
    except Exception:
        logger.debug("token calibration skipped (estimate failed)", exc_info=True)


