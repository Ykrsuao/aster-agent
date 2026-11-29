# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Event query limits agree at the public filtering boundaries."""

import pytest

from aster.events import Task
from aster.runtime.event_manager import EventManager
from aster.runtime.event_query import EventQuery


@pytest.mark.parametrize("limit", [None, 0, 1, 2, 3])
def test_event_limit_matches_maximum_count(limit):
    manager = EventManager()
    for prompt in ("old", "new"):
        manager.add(Task(prompt=prompt))
    expected = [] if limit == 0 else ["new"] if limit == 1 else ["old", "new"]
    assert [event.prompt for event in manager.filter(limit=limit)] == expected
    assert [
        event.prompt for event in EventQuery(limit=limit).apply(manager.all_events())
    ] == expected


def test_negative_event_limits_are_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        EventManager().filter(limit=-1)
    with pytest.raises(ValueError, match="non-negative"):
        EventQuery.last_n(-1)
