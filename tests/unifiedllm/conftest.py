# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resource ownership for broker tests that create convenience clients."""

import asyncio
from collections.abc import AsyncIterator

import pytest

from aster.unifiedllm import BrokerAdmissionConfig, BrokerAdmissionController


@pytest.fixture
async def close_broker_controllers(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    controllers: list[BrokerAdmissionController] = []
    original = BrokerAdmissionConfig.controller

    def tracked(config: BrokerAdmissionConfig) -> BrokerAdmissionController:
        controller = original(config)
        controllers.append(controller)
        return controller

    monkeypatch.setattr(BrokerAdmissionConfig, "controller", tracked)
    try:
        yield
    finally:
        writers = [
            connection.writer for controller in controllers for connection in controller._idle
        ]
        for controller in controllers:
            controller.close()
        await asyncio.wait_for(
            asyncio.gather(*(writer.wait_closed() for writer in writers), return_exceptions=True),
            timeout=5,
        )
        # Explicit close() calls in the test also need their scheduled callbacks to finish.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
