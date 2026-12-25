# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``import aster`` does not load the strategies or LiteLLM; the names still resolve."""

import subprocess
import sys

import pytest

_HEAVY = ("litellm", "aster.strategies", "aster.unifiedllm")


@pytest.mark.parametrize("statement", ["import aster", "import aster.runtime"])
def test_package_import_does_not_load_the_llm_stack(statement):
    code = f"{statement}\nimport sys\nprint([m for m in {_HEAVY!r} if m in sys.modules])\n"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == "[]"


@pytest.mark.parametrize(
    "statement",
    [
        "from aster.unifiedllm import FakeLLMClient, LLMResponse, Tool",
        "from aster.strategies import CodeActStrategy, CodeActV2",
        "from aster.runtime.sandbox.guest import return_function; return_function(int)",
        "from aster.interactive import Done, InteractiveAgent",
    ],
)
def test_execution_imports_do_not_load_model_transport(statement):
    # Each sandbox worker starts a fresh interpreter. Importing the execution types
    # must not initialize the provider SDK before any generated code can run.
    code = f"{statement}\nimport sys\nassert 'litellm' not in sys.modules\n"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("client", ["CompletionClient", "ResponsesClient"])
def test_real_clients_initialize_provider_settings_on_first_use(client):
    code = f"""
import asyncio
import sys
from aster.unifiedllm import {client}
assert 'litellm' not in sys.modules
async def check():
    async with {client}('openai/gpt-4o-mini', api_key='test-key'):
        import litellm
        assert litellm.modify_params is True
        assert litellm.disable_aiohttp_transport is True
        from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
        config = OpenAIGPTConfig()
        messages = [{{'role': 'system', 'content': 'Hi', 'cache_control': {{'type': 'ephemeral'}}}}]
        result, _ = config.remove_cache_control_flag_from_messages_and_tools(
            model='openai/aws/anthropic/bedrock-claude-sonnet-4-5-v1', messages=messages,
        )
        assert result[0]['cache_control'] == {{'type': 'ephemeral'}}
asyncio.run(check())
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_lazy_names_resolve_to_the_defining_objects():
    import aster
    import aster.llm_config
    import aster.strategies
    import aster.unifiedllm
    from aster import CodeActStrategy, LLMResponse, llm_config_chain, set_default_strategy

    assert CodeActStrategy is aster.strategies.CodeActStrategy
    assert set_default_strategy is aster.strategies.set_default_strategy
    assert LLMResponse is aster.unifiedllm.LLMResponse
    assert llm_config_chain is aster.llm_config.llm_config_chain
    lazy_names = (
        "CodeActStrategy",
        "CodeActV2",
        "DecideStrategy",
        "GenerationStrategy",
        "InspectInputsPrefill",
        "PredictStrategy",
        "TextOnlyResponseAction",
        "TextOnlyResponseContext",
        "TextOnlyResponseHandler",
        "get_default_strategy",
        "retry_text_only_response",
        "return_text_as_result",
        "set_default_strategy",
        "LLMResponse",
        "llm_config_chain",
    )
    for name in lazy_names:
        assert name in aster.__all__
        assert getattr(aster, name) is not None


def test_unknown_attribute_still_raises():
    import aster

    with pytest.raises(AttributeError):
        aster.does_not_exist  # noqa: B018


def test_coding_package_uses_pep810_lazy_imports():
    code = (
        "import sys, aster_cli.coding\n"
        "assert 'aster_cli.coding.agent' not in sys.modules\n"
        "from aster_cli.coding import CodingAgent\n"
        "assert 'aster_cli.coding.agent' in sys.modules\n"
        "assert CodingAgent is not None\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_acp_server_import_defers_coding_agent_mcp_and_aster():
    code = (
        "import sys, aster_acp.server\n"
        "deferred = ('aster', 'aster_cli.coding.agent', 'aster.interactive', "
        "'aster.mcp', 'mcp', 'pandas', 'numpy')\n"
        "loaded = [m for m in deferred if m in sys.modules]\n"
        "assert loaded == [], loaded\n"
        "assert aster_acp.server.CodingACPAdapter is not None\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_mcp_config_and_acp_mcp_import_do_not_load_mcp_sdk():
    code = (
        "import sys\n"
        "from aster.mcp.config import load_mcp_config\n"
        "import aster_acp._mcp\n"
        "assert load_mcp_config is not None\n"
        "assert 'mcp' not in sys.modules\n"
        "assert 'aster.mcp.client' not in sys.modules\n"
        "assert 'aster.mcp.tool' not in sys.modules\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_interactive_import_defers_optional_data_science_libs():
    code = (
        "import importlib.util, sys, types, aster.interactive\n"
        "from aster.agentdoc.visibility import filter_module_globals, filter_mro_module_globals\n"
        "from aster_cli.coding.agent import CodingAgent\n"
        "assert 'pandas' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "coding_globals = filter_mro_module_globals(CodingAgent)\n"
        "assert 'pandas' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "assert '_has_module' not in coding_globals\n"
        "filtered = filter_module_globals(aster.interactive)\n"
        "assert '_importlib_util' not in filtered\n"
        "assert '_has_module' not in filtered\n"
        "assert '_sys' not in filtered\n"
        "if importlib.util.find_spec('pandas') is not None:\n"
        "    assert isinstance(filtered['pd'], types.ModuleType)\n"
        "    assert filtered['pd'].__name__ == 'pandas'\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_interactive_handles_synthetic_stub_in_sys_modules():
    code = (
        "import sys, types\n"
        "sys.modules['pandas'] = types.ModuleType('pandas')\n"
        "import aster.interactive\n"
        "assert aster.interactive.pd is sys.modules['pandas']\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_interactive_sandbox_bootstrap_and_blocked_modules_resolve_lazy_imports():
    code = (
        "import asyncio, importlib.util, sys, types\n"
        "if importlib.util.find_spec('pandas') is None:\n"
        "    raise SystemExit(0)\n"
        "from aster.interactive import InteractiveAgent\n"
        "from aster.runtime.restrictions import RestrictionsConfig\n"
        "from aster.runtime.sandbox.config import SandboxConfig\n"
        "from aster.runtime.sandbox.executor import SandboxedExecutor\n"
        "from aster.unifiedllm import FakeLLMClient\n"
        "agent = InteractiveAgent(llm=FakeLLMClient())\n"
        "ex = SandboxedExecutor(agent, SandboxConfig(), cell_timeout=10)\n"
        "bootstrap = ex._bootstrap()\n"
        "lazy_type = getattr(types, 'LazyImportType', None)\n"
        "if lazy_type is not None:\n"
        "    assert not any(isinstance(v, lazy_type) for v in bootstrap['globals'].values())\n"
        "if importlib.util.find_spec('cloudpickle') is not None:\n"
        "    ex._pack_namespace(bootstrap)\n"
        "res = asyncio.run(agent.runtime.execute_code(\n"
        "    'print(pd.__name__)',\n"
        "    restrictions=RestrictionsConfig(blocked_modules=frozenset({'pandas'})),\n"
        "))\n"
        "assert isinstance(res.error, NameError), res\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
