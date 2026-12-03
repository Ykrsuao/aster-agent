# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import pytest
from tiktoken import load

from aster.unifiedllm._litellm import litellm

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows LiteLLM wheel compatibility")

ENCODING_URL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
CACHE_KEY = "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"
RANKS_LF = b"YQ== 0\nYg== 1\n"
RANKS_CRLF = b"YQ== 0\r\nYg== 1\r\n"
EXPECTED_HASH = "2c0963e372087fb07b6c2d82640331995306884f7c8ca28dd13c572100ddcb3f"


@pytest.fixture
def bundled_cache(monkeypatch, tmp_path):
    package = tmp_path / "litellm"
    monkeypatch.setattr(litellm, "__file__", str(package / "__init__.py"))
    monkeypatch.delenv("CUSTOM_TIKTOKEN_CACHE_DIR", raising=False)
    cache = package / "litellm_core_utils" / "tokenizers"
    cache.mkdir(parents=True)
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache))
    return cache


def test_bundled_crlf_tokenizer_loads_without_downloading(monkeypatch, bundled_cache):
    def unexpected_download(url):
        pytest.fail(f"Unexpected tokenizer download: {url}")

    monkeypatch.setattr(load, "read_file", unexpected_download)
    cache_file = bundled_cache / CACHE_KEY
    cache_file.write_bytes(RANKS_CRLF)

    assert load.load_tiktoken_bpe(ENCODING_URL, EXPECTED_HASH) == {b"a": 0, b"b": 1}
    assert cache_file.read_bytes() == RANKS_CRLF


@pytest.mark.parametrize("cache_case", ["corrupt", "custom", "external"])
def test_other_tokenizer_cache_misses_are_refetched(
    monkeypatch, bundled_cache, tmp_path, cache_case
):
    cache = bundled_cache
    data = RANKS_CRLF
    if cache_case == "corrupt":
        data = b"YQ== 1\r\nYg== 0\r\n"
    elif cache_case == "custom":
        monkeypatch.setenv("CUSTOM_TIKTOKEN_CACHE_DIR", str(cache))
    else:
        cache = tmp_path / "external"
        cache.mkdir()
        monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache))

    monkeypatch.setattr(load, "read_file", lambda _url: RANKS_LF)
    cache_file = cache / CACHE_KEY
    cache_file.write_bytes(data)

    assert load.load_tiktoken_bpe(ENCODING_URL, EXPECTED_HASH) == {b"a": 0, b"b": 1}
    assert cache_file.read_bytes() == RANKS_LF
