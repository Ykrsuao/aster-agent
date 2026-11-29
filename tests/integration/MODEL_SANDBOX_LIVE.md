# Saved model + real sandbox regression

`test_model_sandbox_live.py` contains offline guard checks and one opt-in test
using a saved model alias with a real microsandbox VM. The live test has both
`integration` and `sandbox` markers and is skipped unless
`ASTER_RUN_MODEL_SANDBOX_LIVE=1`.

Use an environment with Aster's sandbox dependencies and supported virtualization.
Set `ASTER_MODEL_SANDBOX_ALIAS` to an existing alias declaring `api_key_env`.
Its key may already be in the host environment or Aster's layered secrets file;
the test passes it directly to the host client and never exports it into guest
configuration. `ASTER_LLM_CONFIG` and `ASTER_SECRETS` can select existing files,
including Windows files accessible from WSL. Do not put key values in commands.

Set `MSB_HOME` to a dedicated, short runtime path, such as
`$env:TEMP\aster-model-live` on native Windows or `/tmp/aster-model-live` on Linux.
Long derived Unix socket paths can prevent VM startup.
Dependency preparation may use the network; the execution VM has networking
disabled and only an empty temporary workspace in addition to framework mounts.

Native Windows PowerShell:

```powershell
$env:ASTER_RUN_MODEL_SANDBOX_LIVE = "1"
$env:ASTER_MODEL_SANDBOX_ALIAS = "my-saved-alias"
$env:MSB_HOME = "$env:TEMP\aster-model-live"
uv run pytest tests/integration/test_model_sandbox_live.py -m "integration and sandbox" --junitxml=model-sandbox-live.xml
```

Linux or WSL:

```sh
ASTER_RUN_MODEL_SANDBOX_LIVE=1 ASTER_MODEL_SANDBOX_ALIAS=my-saved-alias \
MSB_HOME=/tmp/aster-model-live uv run pytest \
  tests/integration/test_model_sandbox_live.py -m 'integration and sandbox' \
  --junitxml=model-sandbox-live.xml
```

The probe allows exactly one fixed arithmetic cell followed by `return_result(42)`.
The cell calls the host helper through the guest broker. Limits are two model calls
and two HTTP POST attempts, no retries, a requested maximum of 4,096 output tokens
per call, 110 seconds per HTTP request, and 600 seconds for the generation.
The 20,000-token budget checks settled usage before later calls and after completion;
the test requires reported usage for both calls. It is not a hard spending cap:
the final response can cross the budget before the post-call assertion fails.
Cleanup is asserted. JUnit properties record token counts (`model_sandbox_usage`)
and a fixed diagnostic stage (`model_sandbox_stage`): `load_config`, `client`,
`model_1`, `execute_cell`, `model_2`, or `cleanup`. Failure output includes only the
stage and exception type, without responses, configuration, or credentials.
This verifies one synthetic round trip, not general containment or model capacity.

Run the offline checks without starting a VM or making provider requests:

```sh
uv run pytest tests/integration/test_model_sandbox_live.py -m 'not integration'
```
