# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Endpoint normalization, /models discovery, OpenRouter catalogue, and model matching."""

from __future__ import annotations

import asyncio
import difflib
import json
import re
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from ._advertised_media import media_metadata
from ._server_details import bounded_json, openrouter_facts, token_limit
from ._types import (
    _PATHS,
    CATALOGUE_URL,
    DECISION_API_STYLES,
    OPENROUTER_MODEL_OUTPUTS,
    Discovery,
    DiscoveryError,
)


def normalize_endpoint(endpoint: str) -> str:
    """Return the API base URL for ``endpoint`` (an API base or its ``/models`` URL).

    Trailing slashes and a trailing ``/models`` are removed. Raises ValueError
    unless it is an HTTP(S) URL without user info, query or fragment; plain
    HTTP is allowed only for localhost.
    """
    address = urlsplit(endpoint.strip().rstrip("/"))
    if (
        address.scheme not in {"http", "https"}
        or not address.netloc
        or address.username
        or address.password
        or address.query
        or address.fragment
    ):
        raise ValueError("Endpoint must be an HTTP(S) URL without credentials, query or fragment")
    if address.scheme == "http" and address.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Use HTTPS for a remote endpoint")
    path = address.path.removesuffix("/models")
    return urlunsplit((address.scheme, address.netloc, path, "", ""))


def _headers(style: str, key: str | None) -> dict[str, str]:
    """Return the auth headers for a model listing request in API ``style``."""
    if style == "anthropic":
        return {"anthropic-version": "2023-06-01", **({"x-api-key": key} if key else {})}
    return {"Authorization": f"Bearer {key}"} if key else {}


def validate_models_url(models_url: str) -> str:
    """Check a user-given model listing URL and return it, with its path unchanged.

    Applies the same rules as ``normalize_endpoint`` (raises ValueError).
    """
    normalize_endpoint(models_url)  # Same HTTPS/credential/query restrictions.
    return models_url.strip()


async def discover(
    endpoint: str,
    *,
    api_style: str = "chat",
    api_key: str | None = None,
    models_url: str | None = None,
    listing_style: str | None = None,
) -> Discovery:
    """Read the model listing of ``endpoint`` and return the models it lists.

    Sends only GET requests (no model calls) and stores no credentials.

    ``models_url`` is a full listing URL to use instead of
    ``<endpoint>/models``; it is required for decision API styles, does not
    change where requests are sent, and is not retried under ``/v1``.
    ``listing_style`` selects how the listing is authenticated and paged
    (chat, responses or anthropic); it does not affect requests. ``api_key``
    is used for the listing only; the caller decides which key that is.

    For a server root URL, ``/models`` is tried first and ``/v1/models`` only
    if that returns 404. Anthropic listings are read page by page (at most 50
    pages). Limits apply to the whole call: 30 seconds, 5 MiB and 5,000
    entries; redirects and automatic retries are disabled.

    Each model keeps only known, validated fields (ID, token limits, names,
    modality lists, media and reasoning capabilities, and for the OpenRouter
    catalogue a ``public_model`` record). Models are sorted by ID.

    Raises ValueError for invalid arguments and ``DiscoveryError`` for any
    listing failure, duplicate IDs, or an empty listing.
    """
    if api_style in DECISION_API_STYLES and models_url is None:
        raise ValueError(
            "Decision endpoints do not list decision models themselves; supply models_url "
            "for a shared catalogue or the exact decision model ID"
        )
    if api_style not in _PATHS:
        raise ValueError("Unknown api_style")
    style = listing_style or ("chat" if api_style in DECISION_API_STYLES else api_style)
    if style not in {"chat", "responses", "anthropic"}:
        raise ValueError("listing_style must be chat, responses or anthropic")
    base = normalize_endpoint(endpoint)
    url = validate_models_url(models_url) if models_url is not None else base + "/models"
    root = models_url is None and not urlsplit(base).path
    models: dict[str, dict] = {}
    cursors: set[str] = set()
    params = {"limit": "100"} if style == "anthropic" else {}
    if url == CATALOGUE_URL:
        params["output_modalities"] = OPENROUTER_MODEL_OUTPUTS
    size = 0
    count = 0
    request_count = 0
    try:
        async with (
            asyncio.timeout(30),
            httpx.AsyncClient(timeout=15, follow_redirects=False) as client,
        ):
            while True:
                request_count += 1
                async with client.stream(
                    "GET", url, headers=_headers(style, api_key), params=params
                ) as response:
                    if response.status_code == 404 and root:
                        base += "/v1"
                        url = base + "/models"
                        root = False
                        continue
                    if not response.is_success:
                        raise DiscoveryError(
                            f"Model discovery returned HTTP {response.status_code}",
                            status_code=response.status_code,
                            request_count=request_count,
                        )
                    chunks = []
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > 5 * 1024 * 1024:
                            raise DiscoveryError(
                                "Model discovery exceeds 5 MiB", request_count=request_count
                            )
                        chunks.append(chunk)
                payload = json.loads(b"".join(chunks))
                data = payload.get("data") if isinstance(payload, dict) else None
                if not isinstance(data, list):
                    raise DiscoveryError(
                        "Model discovery must contain a data list", request_count=request_count
                    )
                count += len(data)
                if count > 5000:
                    raise DiscoveryError(
                        "Model discovery exceeds 5,000 entries", request_count=request_count
                    )
                for item in data:
                    name = item.get("id") if isinstance(item, dict) else None
                    if (
                        not isinstance(name, str)
                        or not name.strip()
                        or len(name) > 500
                        or any(ord(c) < 32 for c in name)
                    ):
                        continue
                    model: dict[str, Any] = {"id": name}
                    for field, candidates in (
                        (
                            "context_window",
                            (
                                "context_window",
                                "context_length",
                                "max_model_len",
                            ),
                        ),
                        (
                            "max_output_tokens",
                            ("max_output_tokens", "max_completion_tokens", "max_tokens")
                            if style == "anthropic"
                            else ("max_output_tokens", "max_completion_tokens"),
                        ),
                        ("max_input_tokens", ("max_input_tokens",)),
                    ):
                        for candidate in candidates:
                            value = token_limit(item.get(candidate))
                            if value is not None:
                                model[field] = value
                                if field != candidate:
                                    model.setdefault("metadata_fields", {})[field] = (
                                        "data[]." + candidate
                                    )
                                break
                    # Kept as information only; these never enable an API
                    # style or media input.
                    for field in (
                        "name",
                        "display_name",
                        "description",
                        "client_type",
                        "model_type",
                    ):
                        value = item.get(field)
                        if (
                            isinstance(value, str)
                            and len(value) <= 4096
                            and not any(ord(c) < 32 and c not in "\n\t" for c in value)
                        ):
                            model[field] = value
                    for field in (
                        "supported_interfaces",
                        "input_modalities",
                        "output_modalities",
                        "supported_parameters",
                    ):
                        value = item.get(field)
                        if (
                            isinstance(value, list)
                            and len(value) <= 100
                            and all(
                                isinstance(v, str)
                                and len(v) <= 200
                                and not any(ord(c) < 32 for c in v)
                                for v in value
                            )
                        ):
                            model[field] = value
                    architecture = item.get("architecture")
                    if isinstance(architecture, dict):
                        hints = {
                            k: v
                            for k, v in architecture.items()
                            if k in {"input_modalities", "output_modalities"}
                            and isinstance(v, list)
                            and len(v) <= 100
                            and all(
                                isinstance(s, str)
                                and len(s) <= 200
                                and not any(ord(c) < 32 for c in s)
                                for s in v
                            )
                        }
                        if hints:
                            model["architecture"] = hints
                    # OpenRouter's top_provider limits can only lower the
                    # listed limits, never raise them.
                    top = item.get("top_provider")
                    if isinstance(top, dict):
                        for raw, field in (
                            ("context_length", "context_window"),
                            ("max_completion_tokens", "max_output_tokens"),
                        ):
                            value = token_limit(top.get(raw))
                            if value is not None:
                                old = model.get(field)
                                model[field] = min(old, value) if isinstance(old, int) else value
                                if old is None or value < old:
                                    model.setdefault("metadata_fields", {})[field] = (
                                        "data[].top_provider." + raw
                                    )
                    media = media_metadata(item)
                    if "architecture" in media:
                        media["architecture"] = {
                            **model.get("architecture", {}),
                            **media["architecture"],
                        }
                    model.update(media)
                    from ._reasoning import reasoning_metadata

                    reasoning_facts = reasoning_metadata(item)
                    if reasoning_facts:
                        model.setdefault("capabilities", {}).update(reasoning_facts["capabilities"])
                    if media:
                        model["media_source"] = url
                    if url == CATALOGUE_URL:
                        model["public_model"] = openrouter_facts(item)
                    if name in models:
                        raise DiscoveryError(
                            "Model listing contains duplicate model IDs",
                            request_count=request_count,
                        )
                    models[name] = model
                if style != "anthropic" or not payload.get("has_more"):
                    break
                cursor = payload.get("last_id")
                if (
                    not isinstance(cursor, str)
                    or not cursor
                    or cursor in cursors
                    or len(cursors) >= 50
                ):
                    raise DiscoveryError(
                        "Invalid or excessive model discovery pagination",
                        request_count=request_count,
                    )
                cursors.add(cursor)
                params["after_id"] = cursor
    except httpx.HTTPError, TimeoutError:
        raise DiscoveryError(
            "Model discovery connection failed or timed out", request_count=request_count
        ) from None
    except (ValueError, UnicodeDecodeError) as exc:
        if isinstance(exc, DiscoveryError):
            raise
        raise DiscoveryError(
            "Model discovery did not return valid JSON", request_count=request_count
        ) from None
    if not models:
        raise DiscoveryError(
            "Endpoint advertised no usable model IDs; supply a model explicitly",
            request_count=request_count,
        )
    return Discovery(base, tuple(models[name] for name in sorted(models)), url, request_count)


async def catalogue() -> list[dict]:
    """Fetch the public OpenRouter catalogue (no API key is sent).

    Returns the validated catalogue records (see ``openrouter_facts``). Raises
    ValueError or an httpx error if the catalogue cannot be read.
    """
    async with asyncio.timeout(30), httpx.AsyncClient(timeout=15, follow_redirects=False) as client:
        payload = await bounded_json(
            client, CATALOGUE_URL, params={"output_modalities": OPENROUTER_MODEL_OUTPUTS}
        )
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list) or any(not isinstance(item, dict) for item in data):
            raise ValueError("Catalogue response must contain a list of model objects")
        if len(data) > 5000:
            raise ValueError("Catalogue exceeds 5,000 entries")
        data = [openrouter_facts(item) for item in data]
        if len({item["id"] for item in data}) != len(data):
            raise ValueError("Catalogue contains duplicate model IDs")
        for item in data:
            if media_metadata(item):
                item["media_source"] = CATALOGUE_URL
        return data


def _normalized_model_id(value: str) -> str:
    """Lower-case a model ID and remove ``-``, ``_`` and ``.`` for comparison.

    Shared by ``match_models`` and ``fuzzy_match_models`` so both agree on
    which IDs count as the same.
    """
    return re.sub(r"[-_.]", "", value.lower())


def match_models(model: str, models: list[dict]) -> list[dict]:
    """Return up to three listed models whose IDs match ``model``, best first.

    A match is an equal normalised ID, an ID that ``model`` ends with after a
    ``/`` (``model`` has an extra prefix), or an equal last path segment. These
    are suggestions; the frontend must have the user confirm one.
    """
    normalized = _normalized_model_id
    target = normalized(model)
    matches = []
    for item in models:
        name = item.get("id")
        if not isinstance(name, str):
            continue
        candidate = normalized(name)
        if target == candidate or target.endswith("/" + candidate):
            matches.append((0, name, item))
        elif target.rsplit("/", 1)[-1] == candidate.rsplit("/", 1)[-1]:
            matches.append((1, name, item))
    return [item for _, _, item in sorted(matches, key=lambda item: item[:2])[:3]]


_FUZZY_MATCH_CUTOFF = 0.6


def fuzzy_match_models(model: str, models: list[dict]) -> list[dict]:
    """Return up to three similar model IDs ("did you mean"), most similar first.

    Used when ``match_models`` finds nothing. A model ID routed through a
    gateway (e.g. ``aws/anthropic/bedrock-claude-opus-5``) contains path parts
    the catalogue does not use, so exact matching can fail even though the
    model is listed under its own name. Similarity is measured on the whole ID
    and on its last path segment, with a cutoff of 0.6. The result is never
    selected automatically; the frontend must have the user confirm one.
    """
    normalized = _normalized_model_id
    target = normalized(model)
    target_tail = target.rsplit("/", 1)[-1]
    scored = []
    for item in models:
        name = item.get("id")
        if not isinstance(name, str):
            continue
        candidate = normalized(name)
        candidate_tail = candidate.rsplit("/", 1)[-1]
        ratio = max(
            difflib.SequenceMatcher(None, target, candidate).ratio(),
            difflib.SequenceMatcher(None, target_tail, candidate_tail).ratio(),
        )
        if ratio >= _FUZZY_MATCH_CUTOFF:
            scored.append((ratio, name, item))
    scored.sort(key=lambda entry: entry[0], reverse=True)
    return [item for _, _, item in scored[:3]]

