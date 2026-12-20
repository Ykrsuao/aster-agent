# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The interactive ``aster connect`` wizard: guided setup of one model entry.

``run_wizard`` asks its questions in five numbered steps and then saves:

1. Connection: provider preset or endpoint, API key, and API style.
2. Model: pick the model from the model listing (or type its ID) and show
   its published details (server details, OpenRouter catalogue).
3. Settings: reply cap, reasoning levels, media inputs, context window.
4. Test: approve and run the test calls planned by
   ``aster.unifiedllm.connect.plan``.
5. Save model: review the entry and write it to the registry file.

Before testing, the user reviews a summary of the planned entry and can change
settings; after a failed test the user can start over. Options given on the
command line prefill the answers. With ``--yes`` the same steps run in a fixed
order without questions (missing required options are errors). The module is
imported only when the wizard runs, so ``aster --help`` does not load it.

Terms (see also ``aster.unifiedllm.connect``):

- *Route*: the endpoint, model and API style that requests are sent to.
  Settings and test results that depend on these are reset when they change.
- *Candidate*: the model entry being built, before it is saved.
- *Evidence*: the test call results stored in the entry's provenance.
"""


from aster import paths as paths
from aster.unifiedllm import connect as connect

from . import _connect_prompts as prompts
from . import _connect_view as view
from ._connect_registry import (
    credential_names as credential_names,
)
from ._connect_registry import (
    diagnostic_context as diagnostic_context,
)
from ._connect_registry import (
    entries as entries,
)
from ._connect_registry import (
    shadowing_source as shadowing_source,
)
from ._connect_wizard_checks import (
    baseline_allows_save as baseline_allows_save,
)
from ._connect_wizard_checks import (
    bound_simple_reasoning as bound_simple_reasoning,
)
from ._connect_wizard_checks import (
    choose_reasoning as choose_reasoning,
)
from ._connect_wizard_checks import (
    configure_checks as configure_checks,
)
from ._connect_wizard_checks import (
    discovered_effort_levels as discovered_effort_levels,
)
from ._connect_wizard_checks import (
    discovered_toggle_levels as discovered_toggle_levels,
)
from ._connect_wizard_checks import (
    media_cannot_apply as media_cannot_apply,
)
from ._connect_wizard_checks import (
    run_checks as run_checks,
)
from ._connect_wizard_checks import (
    save_model as save_model,
)
from ._connect_wizard_checks import (
    server_effort_levels as server_effort_levels,
)
from ._connect_wizard_checks import (
    structured_output_rows as structured_output_rows,
)
from ._connect_wizard_connection import (
    check_interfaces as check_interfaces,
)
from ._connect_wizard_connection import (
    discard_chat_limits as discard_chat_limits,
)
from ._connect_wizard_connection import (
    keep_untested_media as keep_untested_media,
)
from ._connect_wizard_connection import (
    select_connection as select_connection,
)
from ._connect_wizard_connection import (
    select_model as select_model,
)
from ._connect_wizard_connection import (
    select_request_interface as select_request_interface,
)
from ._connect_wizard_guided import (
    change_settings_options as change_settings_options,
)
from ._connect_wizard_guided import (
    edit_guided_decision_media as edit_guided_decision_media,
)
from ._connect_wizard_guided import (
    edit_guided_limits as edit_guided_limits,
)
from ._connect_wizard_guided import (
    edit_guided_media as edit_guided_media,
)
from ._connect_wizard_guided import (
    guided_setup as guided_setup,
)
from ._connect_wizard_guided import (
    new_state as new_state,
)
from ._connect_wizard_guided import (
    review_guided_proposal as review_guided_proposal,
)
from ._connect_wizard_guided import (
    run_wizard as run_wizard,
)
from ._connect_wizard_guided import (
    show_guided_proposal as show_guided_proposal,
)
from ._connect_wizard_metadata import (
    configure_media_inputs as configure_media_inputs,
)
from ._connect_wizard_metadata import (
    configure_metadata as configure_metadata,
)
from ._connect_wizard_metadata import (
    discard_catalogue_settings as discard_catalogue_settings,
)
from ._connect_wizard_metadata import (
    model_media_hints as model_media_hints,
)
from ._connect_wizard_metadata import (
    prepare_metadata as prepare_metadata,
)
from ._connect_wizard_metadata import (
    public_models_for_setup as public_models_for_setup,
)
from ._connect_wizard_metadata import (
    reject_decision_media as reject_decision_media,
)
from ._connect_wizard_metadata import (
    require_manual_limits as require_manual_limits,
)
from ._connect_wizard_metadata import (
    select_manual_media as select_manual_media,
)
from ._connect_wizard_metadata import (
    show_model_metadata as show_model_metadata,
)
from ._connect_wizard_metadata import (
    usable_server_metadata as usable_server_metadata,
)
from ._connect_wizard_state import (
    STEP_TITLES as STEP_TITLES,
)
from ._connect_wizard_state import (
    RestartSetup as RestartSetup,
)
from ._connect_wizard_state import (
    WizardState as WizardState,
)
from ._connect_wizard_state import (
    clear_reasoning_controls as clear_reasoning_controls,
)
from ._connect_wizard_state import (
    display_checks as display_checks,
)
from ._connect_wizard_state import (
    known_decision_model as known_decision_model,
)
from ._connect_wizard_state import (
    offer_restart as offer_restart,
)
from ._connect_wizard_state import (
    reasoning_disabled as reasoning_disabled,
)
from ._connect_wizard_state import (
    scrub_setup as scrub_setup,
)
from ._connect_wizard_state import (
    setup_diagnostic as setup_diagnostic,
)
from ._connect_wizard_state import (
    show_checks as show_checks,
)
from ._connect_wizard_state import (
    show_step as show_step,
)

__all__ = [
    "STEP_TITLES",
    "RestartSetup",
    "WizardState",
    "baseline_allows_save",
    "bound_simple_reasoning",
    "change_settings_options",
    "check_interfaces",
    "choose_reasoning",
    "clear_reasoning_controls",
    "configure_checks",
    "configure_media_inputs",
    "configure_metadata",
    "connect",
    "credential_names",
    "diagnostic_context",
    "discard_catalogue_settings",
    "discard_chat_limits",
    "discovered_effort_levels",
    "discovered_toggle_levels",
    "display_checks",
    "edit_guided_decision_media",
    "edit_guided_limits",
    "edit_guided_media",
    "entries",
    "guided_setup",
    "keep_untested_media",
    "known_decision_model",
    "media_cannot_apply",
    "model_media_hints",
    "new_state",
    "offer_restart",
    "paths",
    "prepare_metadata",
    "prompts",
    "public_models_for_setup",
    "reasoning_disabled",
    "reject_decision_media",
    "require_manual_limits",
    "review_guided_proposal",
    "run_checks",
    "run_wizard",
    "save_model",
    "scrub_setup",
    "select_connection",
    "select_manual_media",
    "select_model",
    "select_request_interface",
    "server_effort_levels",
    "setup_diagnostic",
    "shadowing_source",
    "show_checks",
    "show_guided_proposal",
    "show_model_metadata",
    "show_step",
    "structured_output_rows",
    "usable_server_metadata",
    "view",
]
