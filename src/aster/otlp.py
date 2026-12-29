# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode OpenTelemetry JSON values without loading the optional tracing SDK."""

from typing import Any


def extract_any_value(value_obj: dict[str, Any]) -> Any:
    """Extract a scalar from an OTLP AnyValue dict."""
    if "stringValue" in value_obj:
        return value_obj["stringValue"]
    if "intValue" in value_obj:
        return int(value_obj["intValue"])
    if "doubleValue" in value_obj:
        return float(value_obj["doubleValue"])
    if "boolValue" in value_obj:
        return value_obj["boolValue"]
    if "bytesValue" in value_obj:
        return value_obj["bytesValue"]
    if "arrayValue" in value_obj:
        return [extract_any_value(v) for v in value_obj["arrayValue"].get("values", [])]
    if "kvlistValue" in value_obj:
        return {
            kv["key"]: extract_any_value(kv.get("value", {}))
            for kv in value_obj["kvlistValue"].get("values", [])
        }
    return None


def otlp_attrs_to_dict(attrs: list[dict[str, Any]]) -> dict[str, Any]:
    """Decode a span's attributes, skipping unsupported top-level values."""
    result = {}
    for attr in attrs:
        value = extract_any_value(attr.get("value", {}))
        if value is not None:
            result[attr.get("key", "")] = value
    return result
