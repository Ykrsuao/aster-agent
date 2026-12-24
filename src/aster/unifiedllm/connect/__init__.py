# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Connect: set up and test a model entry, shared by the CLI and TUI.

This module holds the logic only; it never prompts the user or prints.

Terms used throughout:

- *Model entry*: one alias in the model registry file (``models.yaml``), a
  dict such as ``{"model_name": ..., "api_base": ..., "api_style": ...}``.
- *API style* (or interface): the request format used to talk to the
  endpoint: ``chat`` (Chat Completions), ``responses`` (OpenAI Responses),
  ``anthropic`` (Anthropic Messages), or a decision style (``systemone``,
  ``openai``) whose endpoint is a complete decisions URL.
- *Model listing*: the endpoint's ``GET /models`` response. The *catalogue* is
  the public OpenRouter model list, used for estimates.
- *Probe* or *test call*: one small, capped request that checks part of the
  configuration (``routing`` is the basic request; others test tools,
  reasoning levels, media, ...).
- *Provenance*: the ``entry["provenance"]`` dict that records where each
  configured value came from and the results of the test calls.
- *Reply cap*: the maximum number of reply tokens a request may use.

Main steps: ``discover`` lists models; ``plan`` builds the test calls for the
user to approve; ``run`` sends only the approved calls, each with a reply cap
and without retries on network errors; ``write`` saves one alias into a
registry file. Limits from catalogues are estimates and record their source.
A request being accepted does not prove a reasoning setting was applied. At
runtime ASTER reads only the saved entry, not the templates used here.
"""

from __future__ import annotations

import os as os
import sys as sys
import tempfile as tempfile

from aster.unifiedllm.limits import REPLY_CAP_KEYS as REPLY_CAP_KEYS

from ._advertised_media import (
    advertised_media_suggestions as advertised_media_suggestions,
)
from ._advertised_media import (
    media_metadata as media_metadata,
)
from ._context_limits import (
    apply_context_window as apply_context_window,
)
from ._context_limits import (
    bound_context_window as bound_context_window,
)
from ._context_limits import (
    scoped_endpoint_limits as scoped_endpoint_limits,
)
from ._diagnostics import (
    installation_context as installation_context,
)
from ._diagnostics import (
    scrub_report as scrub_report,
)
from ._discovery import (
    _FUZZY_MATCH_CUTOFF as _FUZZY_MATCH_CUTOFF,
)
from ._discovery import (
    _headers as _headers,
)
from ._discovery import (
    _normalized_model_id as _normalized_model_id,
)
from ._discovery import (
    catalogue as catalogue,
)
from ._discovery import (
    discover as discover,
)
from ._discovery import (
    fuzzy_match_models as fuzzy_match_models,
)
from ._discovery import (
    match_models as match_models,
)
from ._discovery import (
    normalize_endpoint as normalize_endpoint,
)
from ._discovery import (
    validate_models_url as validate_models_url,
)
from ._planning import (
    REASONING_SELECTION_UNSET as REASONING_SELECTION_UNSET,
)
from ._planning import (
    Verdict as Verdict,
)
from ._planning import (
    configure_entry as configure_entry,
)
from ._planning import (
    configured_reply_cap as configured_reply_cap,
)
from ._planning import (
    decision_metadata as decision_metadata,
)
from ._planning import (
    entry_warnings as entry_warnings,
)
from ._planning import (
    ignored_off_reasoning_levels as ignored_off_reasoning_levels,
)
from ._planning import (
    model_metadata as model_metadata,
)
from ._planning import (
    plan as plan,
)
from ._planning import (
    reasoning_disabled as reasoning_disabled,
)
from ._planning import (
    reasoning_settings as reasoning_settings,
)
from ._planning import (
    refresh_plan as refresh_plan,
)
from ._planning import (
    same_media_route as same_media_route,
)
from ._planning import (
    unobserved_reasoning_levels as unobserved_reasoning_levels,
)
from ._planning import (
    verdict as verdict,
)
from ._probes import (
    _run_decision_probe as _run_decision_probe,
)
from ._probes import (
    _run_decision_steps as _run_decision_steps,
)
from ._probes import (
    _run_probe as _run_probe,
)
from ._probes import (
    check_interfaces as check_interfaces,
)
from ._probes import (
    check_stage as check_stage,
)
from ._probes import (
    diagnostic_prompt as diagnostic_prompt,
)
from ._probes import (
    run as run,
)
from ._probes import (
    run_steps as run_steps,
)
from ._reasoning import (
    native_levels as native_levels,
)
from ._records import (
    TYPED_TEXT_BASELINE as TYPED_TEXT_BASELINE,
)
from ._records import (
    ProbeRecord as ProbeRecord,
)
from ._records import (
    check_status as check_status,
)
from ._records import (
    public_record as public_record,
)
from ._records import (
    text_baseline_passed as text_baseline_passed,
)
from ._records import (
    text_baseline_reason as text_baseline_reason,
)
from ._registry_write import (
    ALIAS_MISSING as ALIAS_MISSING,
)
from ._registry_write import (
    ALIAS_UNCONDITIONAL as ALIAS_UNCONDITIONAL,
)
from ._registry_write import (
    _write_entry as _write_entry,
)
from ._registry_write import (
    alias_target as alias_target,
)
from ._registry_write import (
    registry_write_lock as registry_write_lock,
)
from ._registry_write import (
    write as write,
)
from ._server_details import (
    ModelDetails as ModelDetails,
)
from ._server_details import (
    bounded_json as bounded_json,
)
from ._server_details import (
    listing_facts as listing_facts,
)
from ._server_details import (
    openrouter_facts as openrouter_facts,
)
from ._server_details import (
    positive_integer as positive_integer,
)
from ._server_details import (
    server_details as server_details,
)
from ._server_details import (
    token_limit as token_limit,
)
from ._types import (
    _PATHS as _PATHS,
)
from ._types import (
    _RESERVED as _RESERVED,
)
from ._types import (
    CACHE_PARAMS as CACHE_PARAMS,
)
from ._types import (
    CATALOGUE_URL as CATALOGUE_URL,
)
from ._types import (
    DECISION_API_STYLES as DECISION_API_STYLES,
)
from ._types import (
    DEFAULT_CHECK_BUDGET as DEFAULT_CHECK_BUDGET,
)
from ._types import (
    DEFAULT_REASONING_OUTPUT_TOKENS as DEFAULT_REASONING_OUTPUT_TOKENS,
)
from ._types import (
    DISCOVERY_OUTPUT_TOKENS as DISCOVERY_OUTPUT_TOKENS,
)
from ._types import (
    ENCRYPTED_REASONING_EXPLANATION as ENCRYPTED_REASONING_EXPLANATION,
)
from ._types import (
    INTERFACE_DISCOVERY_TIMEOUT as INTERFACE_DISCOVERY_TIMEOUT,
)
from ._types import (
    OPENROUTER_MODEL_OUTPUTS as OPENROUTER_MODEL_OUTPUTS,
)
from ._types import (
    PROVIDERS as PROVIDERS,
)
from ._types import (
    REASONING_CHECK_PROMPT as REASONING_CHECK_PROMPT,
)
from ._types import (
    REASONING_DISCOVERY_TIMEOUT as REASONING_DISCOVERY_TIMEOUT,
)
from ._types import (
    STRUCTURED_OUTPUT_UNSET as STRUCTURED_OUTPUT_UNSET,
)
from ._types import (
    ConnectPlan as ConnectPlan,
)
from ._types import (
    ConnectResult as ConnectResult,
)
from ._types import (
    Discovery as Discovery,
)
from ._types import (
    DiscoveryError as DiscoveryError,
)
from ._types import (
    InterfaceResult as InterfaceResult,
)
from ._types import (
    Probe as Probe,
)
from ._types import (
    ProbeUpdate as ProbeUpdate,
)
from ._types import (
    ProviderPreset as ProviderPreset,
)
from ._types import (
    _cache_options_rejected as _cache_options_rejected,
)
from ._types import (
    _disable_encrypted_reasoning as _disable_encrypted_reasoning,
)
from ._types import (
    _disable_explicit_cache as _disable_explicit_cache,
)
from ._types import (
    _include_rejected as _include_rejected,
)
from ._types import (
    _validate_structured_output as _validate_structured_output,
)
from ._verification import (
    effective_config_fingerprint as effective_config_fingerprint,
)
from ._verification import (
    effective_config_snapshot as effective_config_snapshot,
)
from ._verification import (
    effective_route_scope as effective_route_scope,
)
from ._verification import (
    invalidate_verification as invalidate_verification,
)
from ._verification import (
    routing_allows_save as routing_allows_save,
)
from ._verification import (
    save_verification as save_verification,
)
from ._verification import (
    stamp_verification as stamp_verification,
)
from ._verification import (
    verification_is_current as verification_is_current,
)
