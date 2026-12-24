# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for pysh library — method-chaining, async-native."""

import asyncio
from pathlib import Path
from typing import Any

import pytest

from aster.tools._results import StreamDone, StreamEvent
from aster_cli.tools.pyp import sources
from aster_cli.tools.pyp.errors import PipeError, Result, make_pipe_error
from aster_cli.tools.pyp.sources import arun, cat, empty, find, glob, items, lines, rg, run, seq
from aster_cli.tools.pyp.stream import Stream

# ─── Stream basics ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_stream_from_iterable():
    s = Stream(iter(["a", "b", "c"]))
    assert await s.collect() == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_stream_chaining():
    s = items(["hello", "world", "help"]).grep("hel")
    assert await s.collect() == ["hello", "help"]


@pytest.mark.asyncio
async def test_stream_pipe_with_callable():
    async def upper(ait):
        async for x in ait:
            yield x.upper()

    s = items(["a", "b", "c"]) | upper
    assert await s.collect() == ["A", "B", "C"]


@pytest.mark.asyncio
async def test_stream_repr():
    s = items(["x"]).grep("x").head(1)
    r = repr(s)
    assert "grep" in r
    assert "head" in r


class TrackingIterator:
    def __init__(self, values=(), *, wait=False):
        self.values = iter(values)
        self.wait = wait
        self.started = asyncio.Event()
        self.requested = 0
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        self.requested += 1
        if self.wait:
            self.started.set()
            await asyncio.Event().wait()
        try:
            return next(self.values)
        except StopIteration:
            raise StopAsyncIteration from None

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("n", [-1, 0, 1, 2])
async def test_head_only_requests_selected_items(n):
    source = TrackingIterator(["a", "b", "c"])

    assert await Stream(source).head(n).collect() == ["a", "b"][: max(0, n)]
    assert source.requested == max(0, n)
    assert source.closed


async def test_head_does_not_wait_for_next_line():
    closed = False

    async def source():
        nonlocal closed
        try:
            yield "first"
            await asyncio.Event().wait()
        finally:
            closed = True

    assert await asyncio.wait_for(Stream(source()).head(1).collect(), 0.5) == ["first"]
    assert closed


@pytest.mark.parametrize(
    "transform",
    [
        lambda s: s.grep("."),
        lambda s: s.head(2),
        lambda s: s.uniq(),
        lambda s: s.uniq(all_unique=True),
        lambda s: s.cut([0]),
        lambda s: s.sed("a", "A"),
        lambda s: s.map(str.upper),
        lambda s: s.filter(bool),
        lambda s: s.skip(1),
        lambda s: s.flatten(),
        lambda s: s.strip(),
        lambda s: s.take_while(bool),
        lambda s: s.drop_while(lambda value: value == "a"),
        lambda s: s.xargs(str.upper),
        lambda s: s.pipe(lambda upstream: Stream(upstream).map(str.upper)),
    ],
)
async def test_transform_closes_upstream_on_consumer_close(transform):
    source = TrackingIterator(["a", "b", "c"])
    iterator = transform(Stream(source)).__aiter__()

    await anext(iterator)
    await iterator.aclose()

    assert source.closed


async def test_tee_closes_upstream_on_consumer_close(tmp_path):
    source = TrackingIterator(["a", "b"])
    output = tmp_path / "output.txt"
    iterator: Any = Stream(source).tee(str(output)).__aiter__()

    assert await anext(iterator) == "a"
    await iterator.aclose()

    assert source.closed
    assert output.read_text() == "a\n"


async def test_custom_transform_closes_upstream_when_it_stops():
    source = TrackingIterator(["a", "b"])

    async def first_only(upstream):
        async for item in upstream:
            yield item
            break

    assert await (Stream(source) | first_only).collect() == ["a"]
    assert source.closed


async def test_custom_transform_runs_on_construction_without_reading_source():
    source = TrackingIterator(["a", "b"])
    calls = []

    def upper(upstream):
        calls.append("called")
        return Stream(upstream).map(str.upper)

    pipeline = Stream(source) | upper

    assert calls == ["called"]
    assert source.requested == 0
    assert not source.closed
    assert await pipeline.head(1).collect() == ["A"]
    assert calls == ["called"]
    assert source.requested == 1
    assert source.closed


@pytest.mark.parametrize("transform", [lambda upstream: upstream, Stream])
async def test_identity_transform_closes_upstream_only_once(transform):
    class CloseOnce(TrackingIterator):
        async def aclose(self):
            assert not self.closed
            await super().aclose()

    source = CloseOnce(["a", "b"])
    pipeline = Stream(source) | transform

    assert await pipeline.head(1).collect() == ["a"]
    assert source.closed


@pytest.mark.parametrize(
    "transform",
    [
        lambda upstream: Stream(upstream).map(str.upper),
        lambda upstream: Stream(upstream).pipe(lambda nested: Stream(nested).map(str.upper)),
    ],
)
@pytest.mark.parametrize("finish", ["collect", "head", "close"])
async def test_nested_custom_transform_closes_upstream_only_once(transform, finish):
    class CloseOnce(TrackingIterator):
        async def aclose(self):
            assert not self.closed, "source closed twice"
            await super().aclose()

    source = CloseOnce(["a", "b"])
    pipeline = Stream(source) | transform

    if finish == "collect":
        assert await pipeline.collect() == ["A", "B"]
    elif finish == "head":
        assert await pipeline.head(1).collect() == ["A"]
        assert source.requested == 1
    else:
        iterator = aiter(pipeline)
        assert await anext(iterator) == "A"
        await iterator.aclose()
        assert source.requested == 1

    assert source.closed


@pytest.mark.parametrize("n", [-1, 0])
@pytest.mark.parametrize(
    "transform",
    [
        lambda stream: stream.map(str.upper),
        lambda stream: stream.map(str.upper).filter(bool),
        lambda stream: stream.pipe(lambda upstream: Stream(upstream).map(str.upper)),
    ],
)
async def test_empty_head_closes_started_source_through_unstarted_transforms(n, transform):
    closed = False
    requested = 0

    async def source():
        nonlocal closed, requested
        try:
            requested += 1
            yield "first"
            requested += 1
            await asyncio.Event().wait()
        finally:
            closed = True

    iterator = source()
    stream = Stream(iterator)
    try:
        assert await anext(aiter(stream)) == "first"
        pipeline = transform(stream)
        assert not closed
        assert requested == 1

        assert await asyncio.wait_for(pipeline.head(n).collect(), 0.5) == []
        assert closed
        assert requested == 1
    finally:
        await iterator.aclose()


async def test_transform_failure_closes_upstream():
    source = TrackingIterator(["a", "b"])

    def fail(value):
        raise ValueError("transform failed")

    with pytest.raises(ValueError, match="transform failed"):
        await Stream(source).map(fail).collect()

    assert source.closed


async def test_sink_failure_closes_upstream():
    source = TrackingIterator([["unhashable"]])

    with pytest.raises(TypeError):
        await Stream(source).to_set()

    assert source.closed


async def test_cancelled_collect_closes_upstream():
    source = TrackingIterator(wait=True)
    task = asyncio.create_task(Stream(source).grep(".").map(str.upper).collect())
    await source.started.wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert source.closed


async def test_stream_supports_async_iterables_without_close():
    class Iterator:
        def __init__(self):
            self.values = iter(["a", "b"])

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self.values)
            except StopIteration:
                raise StopAsyncIteration from None

    class Iterable:
        def __aiter__(self):
            return Iterator()

    assert await Stream(Iterable()).grep(".").map(str.upper).head(1).collect() == ["A"]


async def test_transform_construction_keeps_async_iterable_lazy():
    class Iterable:
        def __init__(self):
            self.iterators = []

        def __aiter__(self):
            iterator = TrackingIterator(["a", "b"])
            self.iterators.append(iterator)
            return iterator

    source = Iterable()
    stream = Stream(source)
    pipeline = stream.map(str.upper).pipe(lambda upstream: Stream(upstream).filter(bool))

    assert source.iterators == []
    assert await pipeline.head(1).collect() == ["A"]
    assert len(source.iterators) == 1
    assert source.iterators[0].requested == 1
    assert source.iterators[0].closed
    assert await stream.collect() == ["a", "b"]
    assert len(source.iterators) == 2
    assert source.iterators[1].closed


@pytest.mark.parametrize(
    "transform",
    [
        lambda stream: stream.map(str.upper).filter(bool),
        lambda stream: stream.pipe(lambda upstream: Stream(upstream).map(str.upper)),
    ],
)
async def test_abandoned_transform_finalizes_upstream(transform):
    import gc

    closed = asyncio.Event()

    class CloseOnce(TrackingIterator):
        async def aclose(self):
            assert not self.closed, "source closed twice"
            await super().aclose()
            closed.set()

    source = CloseOnce(["a", "b"])

    async for item in transform(Stream(source)):
        assert item == "A"
        break
    gc.collect()

    await asyncio.wait_for(closed.wait(), 0.5)
    assert source.requested == 1


async def test_empty_head_closes_unstarted_custom_transform_result():
    class CloseOnce(TrackingIterator):
        async def aclose(self):
            assert not self.closed, "iterator closed twice"
            await super().aclose()

    source = CloseOnce(["source"])
    transformed = CloseOnce(["result"])
    pipeline = Stream(source) | (lambda upstream: transformed)

    assert await pipeline.head(0).collect() == []
    assert source.requested == transformed.requested == 0
    assert source.closed
    assert transformed.closed


class TrackingAsyncIterable:
    """Allocate an independent closeable resource for every iteration."""

    def __init__(self, values=("a", "b")):
        self.values = tuple(values)
        self.iterators = []

    def __aiter__(self):
        class Iterator(TrackingIterator):
            async def __anext__(self):
                assert not self.closed, "read after resource was closed"
                return await super().__anext__()

            async def aclose(self):
                assert not self.closed, "resource closed twice"
                await super().aclose()

        iterator = Iterator(self.values)
        self.iterators.append(iterator)
        return iterator


def _forward_async_iterable(upstream):
    class Forward:
        def __aiter__(self):
            async def generate():
                async for value in upstream:
                    yield value

            return generate()

    return Forward()


@pytest.mark.parametrize("transform", [lambda upstream: upstream, Stream])
async def test_reiterable_identity_pipeline_can_be_collected_twice(transform):
    source = TrackingAsyncIterable()
    pipeline = Stream(source) | transform

    assert await pipeline.collect() == ["a", "b"]
    assert await pipeline.collect() == ["a", "b"]
    assert len(source.iterators) == 2
    assert all(iterator.closed for iterator in source.iterators)


@pytest.mark.parametrize("limit", [None, 0, 1])
async def test_reiterable_explicit_iterator_result_remains_single_use(limit):
    source = TrackingAsyncIterable()
    calls = []

    def transform(upstream):
        calls.append("called")
        return aiter(upstream)

    pipeline = Stream(source) | transform
    assert calls == ["called"]
    assert len(source.iterators) == 1
    resource = source.iterators[0]
    assert resource.requested == 0
    assert not resource.closed

    if limit is None:
        assert await pipeline.collect() == ["a", "b"]
    else:
        assert await pipeline.head(limit).collect() == ["a"][:limit]
        assert resource.requested == limit

    assert resource.closed
    assert await pipeline.collect() == []
    assert len(source.iterators) == 1
    assert calls == ["called"]


async def test_reiterable_custom_transform_can_iterate_upstream_twice():
    source = TrackingAsyncIterable()

    async def repeat(upstream):
        for _ in range(2):
            async for value in upstream:
                yield value

    assert await (Stream(source) | repeat).collect() == ["a", "b", "a", "b"]
    assert len(source.iterators) == 2
    assert all(iterator.closed for iterator in source.iterators)


async def test_reiterable_custom_result_can_be_collected_twice():
    source = TrackingAsyncIterable(["unused"])
    result = TrackingAsyncIterable(["result"])
    calls = []

    def transform(upstream):
        calls.append("called")
        return result

    pipeline = Stream(source) | transform
    assert calls == ["called"]
    assert source.iterators == result.iterators == []

    assert await pipeline.collect() == ["result"]
    assert await pipeline.collect() == ["result"]
    assert calls == ["called"]
    assert len(result.iterators) == 2
    assert all(iterator.closed for iterator in result.iterators)
    assert all(iterator.requested == 0 and iterator.closed for iterator in source.iterators)


async def test_reiterable_result_remains_repeatable_with_single_use_input():
    class CloseOnce(TrackingIterator):
        async def aclose(self):
            assert not self.closed, "input resource closed twice"
            await super().aclose()

    source = CloseOnce(["unused"])
    result = TrackingAsyncIterable(["result"])
    calls = []

    def transform(upstream):
        calls.append("called")
        return result

    pipeline = Stream(source) | transform
    assert calls == ["called"]
    assert source.requested == 0
    assert not source.closed
    assert result.iterators == []

    assert await pipeline.collect() == ["result"]
    assert source.closed
    assert await pipeline.collect() == ["result"]
    assert calls == ["called"]
    assert source.requested == 0
    assert len(result.iterators) == 2
    assert all(iterator.closed for iterator in result.iterators)


async def test_reiterable_custom_view_keeps_callback_eager_and_source_lazy():
    source = TrackingAsyncIterable()
    calls = []

    def transform(upstream):
        calls.append("called")

        class Uppercase:
            def __aiter__(self):
                async def generate():
                    async for value in upstream:
                        yield value.upper()

                return generate()

        return Uppercase()

    pipeline = Stream(source) | transform
    assert calls == ["called"]
    assert source.iterators == []

    assert await pipeline.collect() == ["A", "B"]
    assert await pipeline.collect() == ["A", "B"]
    assert calls == ["called"]
    assert len(source.iterators) == 2
    assert all(iterator.closed for iterator in source.iterators)


@pytest.mark.parametrize("transform", [lambda upstream: upstream, Stream, _forward_async_iterable])
async def test_reiterable_interleaved_consumers_close_independently(transform):
    source = TrackingAsyncIterable()
    pipeline = Stream(source) | transform
    first, second = aiter(pipeline), aiter(pipeline)
    try:
        assert await anext(first) == "a"
        assert await anext(second) == "a"
        assert len(source.iterators) == 2
        await first.aclose()

        assert source.iterators[0].closed
        assert not source.iterators[1].closed
        assert await anext(second) == "b"
    finally:
        await first.aclose()
        await second.aclose()

    assert all(iterator.closed for iterator in source.iterators)


@pytest.mark.parametrize("transform", [lambda upstream: upstream, Stream, _forward_async_iterable])
async def test_reiterable_consumers_in_different_tasks_close_independently(transform):
    source = TrackingAsyncIterable()
    pipeline = Stream(source) | transform
    first_ready = asyncio.Event()
    close_first = asyncio.Event()
    first_closed = asyncio.Event()

    async def consume_first():
        iterator = aiter(pipeline)
        try:
            assert await anext(iterator) == "a"
            first_ready.set()
            await close_first.wait()
        finally:
            await iterator.aclose()
            first_closed.set()

    async def consume_second():
        await first_ready.wait()
        iterator = aiter(pipeline)
        try:
            assert await anext(iterator) == "a"
            close_first.set()
            await first_closed.wait()
            assert not source.iterators[1].closed
            assert await anext(iterator) == "b"
        finally:
            close_first.set()
            await iterator.aclose()

    await asyncio.wait_for(asyncio.gather(consume_first(), consume_second()), 1)
    assert len(source.iterators) == 2
    assert all(iterator.closed for iterator in source.iterators)


@pytest.mark.parametrize("n", [0, 1])
async def test_reiterable_head_closes_only_its_iteration_without_extra_reads(n):
    source = TrackingAsyncIterable()
    pipeline = Stream(source) | (lambda upstream: upstream)

    assert await pipeline.head(n).collect() == ["a"][:n]
    assert sum(iterator.requested for iterator in source.iterators) == n
    assert all(iterator.closed for iterator in source.iterators)
    assert await pipeline.collect() == ["a", "b"]
    assert all(iterator.closed for iterator in source.iterators)


# ─── Error types ─────────────────────────────────────────────────────


def test_result_ok():
    r = Result(lines=["a", "b"], returncode=0)
    assert r.ok
    assert len(r) == 2
    assert r.text == "a\nb"
    assert bool(r) is True


def test_result_failure():
    r = Result(lines=[], returncode=1, stderr="oops")
    assert not r.ok
    assert bool(r) is False


def test_pipe_error_fields():
    e = make_pipe_error("failed", cmd="ls", returncode=2, stderr="no such file")
    assert e.cmd == "ls"
    assert e.returncode == 2
    assert "no such file" in e.stderr


# ─── Sources ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_cat(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("line1\nline2\nline3\n")
    result = await cat(str(f)).collect()
    assert result == ["line1", "line2", "line3"]


@pytest.mark.asyncio
async def test_cat_multiple(tmp_path):
    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.txt"
    f1.write_text("a\n")
    f2.write_text("b\n")
    result = await cat(str(f1), str(f2)).collect()
    assert result == ["a", "b"]


@pytest.mark.asyncio
async def test_run_success():
    result = await run("python -c \"import sys; sys.stdout.buffer.write(b'hello\\n')\"").collect()
    assert result == ["hello"]


@pytest.mark.asyncio
async def test_run_failure():
    with pytest.raises(PipeError):
        await run("false").collect()


@pytest.mark.asyncio
async def test_run_check_false():
    r = await run("false", check=False).result()
    assert not r.ok


@pytest.fixture
def session_events(monkeypatch):
    def install(events):
        class Session:
            streaming = False
            closed = False

            async def start(self):
                pass

            async def stream(self, command, *, timeout):
                self.streaming = True
                try:
                    for event in events:
                        yield event
                finally:
                    self.streaming = False

            async def close(self):
                assert not self.streaming
                self.closed = True

        session = Session()
        monkeypatch.setattr(sources, "BashSession", lambda **kwargs: session)
        return session

    return install


@pytest.mark.parametrize(
    "returncode,timed_out", [(0, False), (3, False), (124, False), (124, True)]
)
async def test_run_events_preserve_split_lines_and_status(session_events, returncode, timed_out):
    session = session_events(
        [
            StreamEvent(kind="stdout", text="fir"),
            StreamEvent(kind="stderr", text="err"),
            StreamEvent(kind="stdout", text="st\nlast"),
            StreamEvent(kind="stderr", text="or"),
            StreamDone(kind="done", returncode=returncode, timed_out=timed_out),
        ]
    )

    result = await run("command", check=False).result()

    assert result.lines == ["first", "last"]
    assert result.returncode == returncode
    assert result.stderr == "error"
    assert session.closed


@pytest.mark.parametrize("source", [run, rg])
async def test_command_source_flushes_tail_before_error(session_events, source):
    session = session_events(
        [
            StreamEvent(kind="stdout", text="first\nlast"),
            StreamEvent(kind="stderr", text="failure"),
            StreamDone(kind="done", returncode=2, timed_out=False),
        ]
    )
    iterator = source("command").__aiter__()

    assert await anext(iterator) == "first"
    assert await anext(iterator) == "last"
    with pytest.raises(PipeError) as raised:
        await anext(iterator)
    assert raised.value.returncode == 2
    assert raised.value.stderr == "failure"
    assert session.closed


async def test_rg_accepts_no_matches_completion(session_events):
    session = session_events([StreamDone(kind="done", returncode=1, timed_out=False)])

    assert await rg("missing").collect() == []
    assert session.closed


@pytest.mark.parametrize("source", [run, rg, find])
async def test_command_source_closes_session_stream_before_session(session_events, source):
    session = session_events([StreamEvent(kind="stdout", text="first\nsecond\n")])
    iterator = source("command").__aiter__()

    assert await anext(iterator) == "first"
    await iterator.aclose()

    assert session.closed


@pytest.mark.parametrize("finish", ["head", "first", "take_while", "close"])
async def test_early_completion_closes_command_through_transform_chain(session_events, finish):
    session = session_events([StreamEvent(kind="stdout", text="first\nsecond\n")])
    pipeline = run("command").grep(".").map(str.upper)

    if finish == "head":
        assert await pipeline.head(1).collect() == ["FIRST"]
    elif finish == "first":
        assert await pipeline.first() == "FIRST"
    elif finish == "take_while":
        assert await pipeline.take_while(lambda value: value == "FIRST").collect() == ["FIRST"]
    else:
        iterator: Any = pipeline.__aiter__()
        assert await anext(iterator) == "FIRST"
        await iterator.aclose()

    assert session.closed


async def test_arun_closes_output_iterator_without_owning_shell():
    closed = False

    class Shell:
        async def run_stream(self, command, *, timeout):
            nonlocal closed
            try:
                yield StreamEvent(kind="stdout", text="first\nsecond\n")
            finally:
                closed = True

    iterator: Any = arun(Shell(), "command").__aiter__()

    assert await anext(iterator) == "first"
    await iterator.aclose()

    assert closed


@pytest.mark.asyncio
async def test_find_files(tmp_path):
    (tmp_path / "a.py").write_text("")
    (tmp_path / "b.txt").write_text("")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "c.py").write_text("")
    result = await find(str(tmp_path), name="*.py").collect()
    assert len(result) == 2
    assert all(".py" in r for r in result)


@pytest.mark.asyncio
async def test_glob_files(tmp_path):
    (tmp_path / "a.py").write_text("")
    (tmp_path / "b.py").write_text("")
    (tmp_path / "c.txt").write_text("")
    result = await glob("*.py", root=str(tmp_path)).collect()
    assert len(result) == 2


@pytest.mark.asyncio
async def test_lines_source():
    text = "foo\nbar\nbaz"
    assert await lines(text).collect() == ["foo", "bar", "baz"]


@pytest.mark.asyncio
async def test_items_source():
    assert await items([1, 2, 3]).collect() == [1, 2, 3]


@pytest.mark.asyncio
async def test_empty_source():
    assert await empty().collect() == []


@pytest.mark.asyncio
async def test_seq():
    assert await seq(5).collect() == ["1", "2", "3", "4", "5"]
    assert await seq(2, 10, step=3).collect() == ["2", "5", "8"]


# ─── Transforms (method chaining) ───────────────────────────────────


@pytest.mark.asyncio
async def test_grep_basic():
    result = await items(["apple", "banana", "apricot"]).grep("ap").collect()
    assert result == ["apple", "apricot"]


@pytest.mark.asyncio
async def test_grep_invert():
    result = await items(["apple", "banana", "apricot"]).grep("ap", invert=True).collect()
    assert result == ["banana"]


@pytest.mark.asyncio
async def test_grep_ignore_case():
    result = await items(["Apple", "BANANA"]).grep("apple", ignore_case=True).collect()
    assert result == ["Apple"]


@pytest.mark.asyncio
async def test_grep_fixed():
    result = await items(["a.b", "axb", "a*b"]).grep("a.b", fixed=True).collect()
    assert result == ["a.b"]


@pytest.mark.asyncio
async def test_head():
    result = await items(range(100)).head(3).collect()
    assert result == [0, 1, 2]


@pytest.mark.asyncio
async def test_tail():
    result = await items(range(100)).tail(3).collect()
    assert result == [97, 98, 99]


@pytest.mark.asyncio
async def test_sort_basic():
    result = await items(["c", "a", "b"]).sort().collect()
    assert result == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_sort_reverse():
    result = await items(["a", "b", "c"]).sort(reverse=True).collect()
    assert result == ["c", "b", "a"]


@pytest.mark.asyncio
async def test_sort_numeric():
    result = await items(["10", "2", "1", "20"]).sort(numeric=True).collect()
    assert result == ["1", "2", "10", "20"]


@pytest.mark.asyncio
async def test_uniq_consecutive():
    result = await items(["a", "a", "b", "b", "a"]).uniq().collect()
    assert result == ["a", "b", "a"]


@pytest.mark.asyncio
async def test_uniq_all():
    result = await items(["a", "b", "a", "c", "b"]).uniq(all_unique=True).collect()
    assert result == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_cut_basic():
    data = ["Alice 30 NYC", "Bob 25 LA"]
    result = await items(data).cut(fields=[0, 2]).collect()
    assert result == ["Alice\tNYC", "Bob\tLA"]


@pytest.mark.asyncio
async def test_cut_with_sep():
    data = ["a,b,c", "d,e,f"]
    result = await items(data).cut(fields=[0, 2], sep=",", out_sep=",").collect()
    assert result == ["a,c", "d,f"]


@pytest.mark.asyncio
async def test_sed_basic():
    result = await items(["hello world", "hello python"]).sed("hello", "hi").collect()
    assert result == ["hi world", "hi python"]


@pytest.mark.asyncio
async def test_sed_regex():
    result = await items(["foo123bar"]).sed(r"(\d+)", "NUM").collect()
    assert result == ["fooNUMbar"]


@pytest.mark.asyncio
async def test_map():
    result = await items(["a", "b", "c"]).map(str.upper).collect()
    assert result == ["A", "B", "C"]


@pytest.mark.asyncio
async def test_filter():
    result = (
        await items(["short", "a very long line indeed"]).filter(lambda x: len(x) > 10).collect()
    )
    assert result == ["a very long line indeed"]


@pytest.mark.asyncio
async def test_wc():
    result = await items(["a", "b", "c"]).wc().collect()
    assert result == ["3"]


@pytest.mark.asyncio
async def test_wc_full():
    result = await items(["hello world", "foo"]).wc(lines_only=False).collect()
    parts = result[0].split()
    assert parts[0] == "2"


@pytest.mark.asyncio
async def test_tee(tmp_path):
    outfile = str(tmp_path / "tee_out.txt")
    result = await items(["a", "b", "c"]).tee(outfile).collect()
    assert result == ["a", "b", "c"]
    content = Path(outfile).read_text()
    assert "a\n" in content
    assert "c\n" in content


@pytest.mark.asyncio
async def test_skip():
    result = await items(["header", "row1", "row2"]).skip(1).collect()
    assert result == ["row1", "row2"]


@pytest.mark.asyncio
async def test_take_while():
    result = await items([1, 2, 3, 10, 4]).take_while(lambda x: x < 5).collect()
    assert result == [1, 2, 3]


@pytest.mark.asyncio
async def test_drop_while():
    result = await items([1, 2, 3, 10, 4]).drop_while(lambda x: x < 5).collect()
    assert result == [10, 4]


@pytest.mark.asyncio
async def test_flatten():
    result = await items(["a,b,c", "d,e"]).flatten(sep=",").collect()
    assert result == ["a", "b", "c", "d", "e"]


@pytest.mark.asyncio
async def test_strip():
    result = await items(["  hello  ", "  world  "]).strip().collect()
    assert result == ["hello", "world"]


# ─── Composition ─────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_chained_pipeline():
    result = (
        await items(["banana", "apple", "avocado", "cherry"]).grep("a").sort().head(2).collect()
    )
    assert result == ["apple", "avocado"]


@pytest.mark.asyncio
async def test_full_pipeline(tmp_path):
    f = tmp_path / "data.txt"
    f.write_text("ERROR: disk full\nINFO: ok\nERROR: timeout\nDEBUG: trace\n")
    result = await cat(str(f)).grep("ERROR").sed("ERROR: ", "").sort().collect()
    assert result == ["disk full", "timeout"]


@pytest.mark.asyncio
async def test_pipeline_with_run():
    result = (
        await run("python -c \"import sys; sys.stdout.buffer.write(b'foo\\nbar\\nbaz\\n')\"")
        .grep("ba")
        .sort()
        .collect()
    )
    assert "bar" in result
    assert "baz" in result


# ─── Sinks ───────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_first():
    assert await items(["a", "b", "c"]).first() == "a"
    assert await empty().first() is None


@pytest.mark.asyncio
async def test_last():
    assert await items(["a", "b", "c"]).last() == "c"
    assert await empty().last() is None


@pytest.mark.asyncio
async def test_count():
    assert await items(range(42)).count() == 42
    assert await empty().count() == 0


@pytest.mark.asyncio
async def test_write(tmp_path):
    out = tmp_path / "out.txt"
    n = await items(["x", "y", "z"]).write(str(out))
    assert n == 3
    assert out.read_text() == "x\ny\nz\n"


@pytest.mark.asyncio
async def test_to_set():
    assert await items(["a", "b", "a"]).to_set() == {"a", "b"}


@pytest.mark.asyncio
async def test_to_dict():
    assert await items(["k1=v1", "k2=v2"]).to_dict() == {"k1": "v1", "k2": "v2"}


@pytest.mark.asyncio
async def test_json():
    data = await items(['{"a": 1, "b": 2}']).json()
    assert data == {"a": 1, "b": 2}


@pytest.mark.asyncio
async def test_text():
    assert await items(["hello", "world"]).text() == "hello\nworld"


@pytest.mark.asyncio
async def test_table():
    table = await items(["Alice 30 NYC", "Bob 25 LA"]).table()
    assert "Alice" in table
    assert "Bob" in table
