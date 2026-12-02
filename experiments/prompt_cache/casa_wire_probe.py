# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare raw Chat cache usage with Aster's counters on synthetic prompts."""

import argparse
import asyncio
import json
import logging
import os
import secrets
import sys
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from unittest.mock import patch

import httpx

from aster.secrets import load_secrets_into_env
from aster.unifiedllm import CacheBoundary, RetryConfig, registry


def make_client(model, mode, credential):
    return registry.get_llm_client(
        model,
        api_key=credential,
        cache_breakpoint=mode,
        max_tokens=256,
        stream=False,
        timeout=60,
        num_retries=0,
        max_retries=0,
        retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
    )


def chat_endpoint(value):
    url = httpx.URL(value or "")
    if (
        url.scheme != "https"
        or not url.host
        or url.userinfo
        or url != url.copy_with(query=None, fragment=None)
    ):
        raise ValueError("Expected an HTTPS Chat endpoint without credentials, query or fragment")
    path = url.raw_path.rstrip(b"/")
    if not path.endswith(b"/chat/completions"):
        path += b"/chat/completions"
    return url.copy_with(raw_path=path)


def configured_route(model, expected_endpoint=None):
    expected = chat_endpoint(expected_endpoint) if expected_endpoint is not None else None
    config = registry.get_registry_config(model)
    native_deepseek = config.get("model_name") == f"deepseek/{model}"
    if native_deepseek:
        if expected != chat_endpoint("https://api.deepseek.com"):
            raise SystemExit("The native DeepSeek comparison requires its official endpoint")
    elif (
        config.get("model_name") not in (model, f"openai/{model}")
        or config.get("client_type", "completion") != "completion"
    ):
        raise SystemExit(f"Expected a Chat entry registered under the exact model ID {model}")
    endpoint = chat_endpoint(config.get("api_base") or config.get("base_url"))
    if expected is not None and endpoint != expected:
        raise SystemExit(f"The registered endpoint for {model} differs from --endpoint")
    key_name = config.get("api_key_env")
    if not isinstance(key_name, str) or not key_name:
        raise SystemExit(f"Missing api_key_env for {model}")
    if not os.getenv(key_name):
        load_secrets_into_env()
    if not (credential := os.getenv(key_name)):
        raise SystemExit(f"Missing the configured credential for {model}")
    return endpoint, credential, native_deepseek


def check_target(request, endpoint, credential, model):
    if (
        request.method != "POST"
        or request.url != endpoint
        or request.headers.get("authorization") != f"Bearer {credential}"
    ):
        raise ValueError("Expected an authenticated POST to the configured endpoint")
    body = json.loads(request.content)
    if body.get("model") != model:
        raise ValueError("Expected the original model ID in the Chat request")
    return body


async def record_raw(response, row):
    row["http"] = response.status_code
    row["request_id"] = response.headers.get("x-request-id")
    if not response.is_success:
        return {}
    raw = json.loads(await response.aread())
    usage = raw.get("usage") or {}
    row["raw"] = {k: v for k, v in usage.items() if k.endswith("_tokens") and type(v) is int}
    for name in ("input_tokens_details", "prompt_tokens_details"):
        if isinstance(details := usage.get(name), dict):
            row["raw"][name] = {
                k: v for k, v in details.items() if k.endswith("_tokens") and type(v) is int
            }
    row["request_id"] = row["request_id"] or raw.get("id")
    return raw


async def probe(
    model, modes, output, *, share_client=False, wire_replay=False, expected_endpoint=None
):
    endpoint, credential, native_deepseek = configured_route(model, expected_endpoint)
    key = secrets.token_hex(16)
    code = secrets.token_hex(6).upper()
    reference = f"Reference {key}.\n" + " amber" * 4096 + f"\nThe calibration code is {code}."
    send = httpx.AsyncClient.send
    previous = {}
    captured = []

    async def attempt(index, mode, shared):
        row = {"model": model, "attempt": index, "breakpoint": mode, "shared_client": share_client}
        question = "Return only the calibration code, or MISSING if unavailable."
        if len(set(modes)) == 1:
            question += f" Request {index}."

        async def observe(client, request, **kwargs):
            if "format" in row:
                raise ValueError("Expected only one Chat request per attempt")
            body = check_target(request, endpoint, credential, model)
            system, suffix = body["messages"]
            assert system["role"] == "system" and suffix["role"] == "user"
            content = system["content"]
            text = content if isinstance(content, str) else "".join(b["text"] for b in content)
            suffix_content = suffix["content"]
            suffix_text = (
                suffix_content if isinstance(suffix_content, str) else suffix_content[0]["text"]
            )
            assert text == reference and suffix_text == question and code not in suffix_text
            if mode == "auto" and not native_deepseek:
                assert content[-1]["prompt_cache_breakpoint"] == {"mode": "explicit"}
                assert body["prompt_cache_options"]["mode"] == "implicit"
            else:
                assert isinstance(content, str) and "prompt_cache_options" not in body
            assert body["prompt_cache_key"] == key
            assert request.headers.get("x-session-affinity") == key
            stable = {**body, "messages": [system]}
            assert previous.setdefault(mode, stable) == stable
            row.update(format=type(content).__name__, system_chars=len(text))
            if wire_replay:
                captured.append(
                    httpx.Request(
                        request.method,
                        request.url,
                        headers=request.headers.raw,
                        content=request.content,
                    )
                )
                return httpx.Response(
                    200,
                    request=request,
                    json={
                        "id": "local-capture",
                        "object": "chat.completion",
                        "created": 1,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "captured"},
                            }
                        ],
                    },
                )
            kwargs["follow_redirects"] = False
            response = await send(client, request, **kwargs)
            await record_raw(response, row)
            return response

        with patch.object(httpx.AsyncClient, "send", observe):
            async with (
                nullcontext(shared)
                if shared is not None
                else make_client(model, mode, credential) as client
            ):
                try:
                    reply = await client.acall(
                        [
                            {"role": "system", "content": reference},
                            CacheBoundary(),
                            {"role": "user", "content": question},
                        ],
                        prompt_cache_key=key,
                    )
                except Exception as exc:
                    row["error"] = type(exc).__name__
                    print(json.dumps(row), file=output, flush=True)
                    raise SystemExit(1) from None
        if wire_replay:
            return
        usage = reply.usage
        row["aster_input"] = usage.input_tokens if usage and usage.input_tokens_reported else None
        row["aster_cached"] = (
            usage.cached_input_tokens if usage and usage.cached_input_tokens_reported else None
        )
        answer = reply.content.strip().upper()
        row.update(
            code_seen=code in answer,
            replied_missing=answer == "MISSING",
            finish=reply.finish_reason,
        )
        print(json.dumps(row), file=output, flush=True)

    async with (
        make_client(model, modes[0], credential) if share_client else nullcontext() as shared
    ):
        for index, mode in enumerate(modes, 1):
            await attempt(index, mode, shared)

    if wire_replay:
        if len(captured) != len(modes):
            raise RuntimeError("Incomplete local request capture")
        limits = httpx.Limits(max_connections=1, max_keepalive_connections=1)
        async with httpx.AsyncClient(timeout=60, limits=limits, follow_redirects=False) as direct:
            for index, request in enumerate(captured, 1):
                row = {"model": model, "attempt": index}
                check_target(request, endpoint, credential, model)
                response = await direct.send(request)
                raw = await record_raw(response, row)
                if not response.is_success:
                    print(json.dumps(row), file=output, flush=True)
                    raise SystemExit(1)
                content = raw["choices"][0]["message"].get("content") or ""
                row["code_seen"] = code in content.upper()
                print(json.dumps(row), file=output, flush=True)


async def main(shared_sol, wire_replay, *, model=None, endpoint=None):
    output = sys.stdout
    with open(os.devnull, "w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
        if not (model or shared_sol or wire_replay):
            await probe("casa/gpt-6-astra", ("auto", None, "auto", None), output)
        await probe(
            "casa/gpt-6.1-sol" if model is None else model,
            ("auto",) * 4,
            output,
            share_client=shared_sol or (model is not None and not wire_replay),
            wire_replay=wire_replay,
            expected_endpoint=endpoint,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", required=True, action="store_true", help="Send real provider requests"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--shared-sol", action="store_true", help="Only run four Sol requests on one Aster client"
    )
    mode.add_argument(
        "--wire-replay",
        action="store_true",
        help="Send four original Aster request bodies and headers through one HTTP client",
    )
    parser.add_argument(
        "--model", help="Send four requests for this exact model ID and record its Chat usage"
    )
    parser.add_argument(
        "--endpoint", help="Expected registered HTTPS API base or full Chat URL for --model"
    )
    args = parser.parse_args()
    if (args.model is None) != (args.endpoint is None) or (args.model and args.shared_sol):
        parser.error("Use --model and --endpoint together, without --shared-sol")
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    logging.disable(logging.CRITICAL)
    try:
        asyncio.run(
            main(args.shared_sol, args.wire_replay, model=args.model, endpoint=args.endpoint)
        )
    except Exception as exc:
        raise SystemExit(f"Chat probe stopped with {type(exc).__name__}") from None
