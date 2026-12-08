// SPDX-FileCopyrightText: Copyright (c) 2026 Aster contributors
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

process.env.TZ = "UTC";

const bundle = await build({
  stdin: {
    contents: [
      "./src/utils/time.ts",
      "./src/utils/evalFilters.ts",
      "./src/api/http.ts",
      "./src/api/traces.ts",
      "./src/components/trace/tree_order.ts",
    ]
      .map((path) => `export * from ${JSON.stringify(path)};`)
      .join("\n"),
    resolveDir: fileURLToPath(new URL("..", import.meta.url)),
  },
  bundle: true,
  format: "esm",
  platform: "node",
  write: false,
});
const {
  formatDurationMs,
  formatRelativeTime,
  readFiltersFromParams,
  buildFilterParams,
  applyEvalFilters,
  ViewerAuthError,
  assertOk,
  onAuthFailure,
  annotateTreeOrder,
  otlpAttrsToDict,
  convertOtlpSpansToEvents,
  fetchTraces,
  fetchTrace,
  deleteTrace,
} = await import(
  `data:text/javascript;base64,${Buffer.from(bundle.outputFiles[0].text).toString("base64")}`
);

for (const [value, expected] of [
  [NaN, ""],
  [Infinity, ""],
  [-Infinity, ""],
  [-1, ""],
  [0, "0ms"],
  [0.25, "0.3ms"],
  [1, "1.0ms"],
  [9.94, "9.9ms"],
  [10, "10ms"],
  [10.5, "11ms"],
  [999.4, "999ms"],
  [999.6, "1.00s"],
  [1000, "1.00s"],
  [10_000, "10.0s"],
  [59_940, "59.9s"],
  [59_990, "1m 0s"],
  [60_000, "1m 0s"],
  [119_500, "2m 0s"],
  [3_600_000, "60m 0s"],
]) {
  test(`duration ${value} respects units and rounding boundaries`, () => {
    assert.equal(formatDurationMs(value), expected);
  });
}

const now = Date.UTC(2026, 11, 7, 12);
for (const [elapsed, expected] of [
  [-60_000, "just now"],
  [0, "just now"],
  [59_999, "just now"],
  [60_000, "1 minute ago"],
  [120_000, "2 minutes ago"],
  [3_599_999, "59 minutes ago"],
  [3_600_000, "1 hour ago"],
  [7_200_000, "2 hours ago"],
  [86_399_999, "23 hours ago"],
  [86_400_000, "1 day ago"],
  [172_800_000, "2 days ago"],
  [29 * 86_400_000, "29 days ago"],
  [30 * 86_400_000, "Nov 7, 2026"],
]) {
  test(`relative time at ${elapsed}ms uses the correct boundary`, (t) => {
    t.mock.method(Date, "now", () => now);
    assert.equal(
      formatRelativeTime(new Date(now - elapsed).toISOString()),
      expected,
    );
  });
}

for (const timestamp of [
  (now - 60_000) / 1000,
  String((now - 60_000) / 1000),
  now - 60_000,
  String(now - 60_000),
]) {
  test(`relative time accepts ${typeof timestamp} epoch value ${timestamp}`, (t) => {
    t.mock.method(Date, "now", () => now);
    assert.equal(formatRelativeTime(timestamp), "1 minute ago");
  });
}

test("relative time preserves dates before 2001 and invalid input", (t) => {
  t.mock.method(Date, "now", () => now);
  assert.equal(formatRelativeTime(946_728_000), "Jan 1, 2000");
  assert.equal(formatRelativeTime("not a date"), "not a date");
});

test("filter query parsing excludes navigation parameters and empty values", () => {
  const params = new URLSearchParams(
    "q=hello+world&page=2&sort=name&dir=asc&model=a&empty=&model=b&passed=false",
  );
  assert.deepEqual(readFiltersFromParams(params), {
    keyword: "hello world",
    meta: { model: "b", passed: "false" },
  });
  assert.deepEqual(readFiltersFromParams(new URLSearchParams()), {
    keyword: "",
    meta: {},
  });
});

test("filter URLs round trip Unicode and reserved characters", () => {
  const filters = {
    keyword: "中文 + & # /",
    meta: { model: "a/b?c=d", passed: "false" },
  };
  const query = buildFilterParams(filters);
  assert.ok(query.startsWith("?"));
  assert.deepEqual(readFiltersFromParams(new URLSearchParams(query)), filters);
  assert.equal(buildFilterParams({ keyword: "", meta: { empty: "" } }), "");
});

const results = Object.freeze([
  Object.freeze({
    test_id: "alpha",
    display_name: "中文 TEST",
    model: "a",
    score: 0,
    passed: false,
  }),
  Object.freeze({
    test_id: "test-beta",
    test_name: "Beta",
    model: "b",
    score: 1,
    passed: true,
  }),
  Object.freeze({
    test_id: "gamma",
    test_name: "TEST Gamma",
    model: "a",
    score: 1,
    passed: true,
  }),
  Object.freeze({ test_id: "missing", score: null }),
]);

for (const [filters, ids] of [
  [{ keyword: "tEsT", meta: {} }, ["alpha", "test-beta", "gamma"]],
  [{ keyword: "中文", meta: {} }, ["alpha"]],
  [{ keyword: "beta", meta: {} }, ["test-beta"]],
  [{ keyword: "TEST", meta: { model: "a", score: "1" } }, ["gamma"]],
  [{ keyword: "", meta: { passed: "false", score: "0" } }, ["alpha"]],
  [{ keyword: "", meta: { missing: "value" } }, []],
  [
    { keyword: "", meta: { model: "" } },
    ["alpha", "test-beta", "gamma", "missing"],
  ],
]) {
  test(`eval filters match ${JSON.stringify(filters)} without changing input`, () => {
    const filtered = applyEvalFilters(results, filters);
    assert.deepEqual(
      filtered.map((row) => row.test_id),
      ids,
    );
    for (const row of filtered) assert.ok(results.includes(row));
  });
}

for (const status of [401, 403]) {
  test(`HTTP ${status} publishes the same auth error that it throws`, (t) => {
    assertOk(new Response(null, { status: 204 }), "reset");
    const seen = [];
    t.after(onAuthFailure((error) => seen.push(error)));
    assert.deepEqual(seen, [null]);
    assert.throws(
      () => assertOk(new Response(null, { status }), "Fetch traces"),
      (error) => {
        assert.ok(error instanceof ViewerAuthError);
        assert.equal(error.name, "ViewerAuthError");
        assert.equal(error.status, status);
        assert.equal(error.message, `Fetch traces: not authorized (${status})`);
        assert.equal(seen.at(-1), error);
        return true;
      },
    );
    const late = [];
    const unsubscribe = onAuthFailure((error) => late.push(error));
    assert.equal(late[0], seen[1]);
    unsubscribe();
    assertOk(new Response(null, { status: 204 }), "recovered");
    assert.deepEqual(seen, [null, late[0], null]);
    assert.equal(late.length, 1);
    assertOk(new Response(null, { status: 200 }), "still healthy");
    assert.equal(seen.length, 3);
  });
}

test("ordinary HTTP failures preserve the current auth state", (t) => {
  assertOk(new Response(null, { status: 200 }), "reset");
  const seen = [];
  t.after(onAuthFailure((error) => seen.push(error)));
  assert.throws(
    () =>
      assertOk(
        new Response(null, { status: 503, statusText: "Unavailable" }),
        "Fetch",
      ),
    /^Error: Fetch: Unavailable$/,
  );
  assert.deepEqual(seen, [null]);
  assert.throws(
    () => assertOk(new Response(null, { status: 401 }), "Fetch"),
    ViewerAuthError,
  );
  assert.throws(
    () => assertOk(new Response(null, { status: 500 }), "Fetch"),
    Error,
  );
  assert.equal(seen.length, 2);
  assert.equal(seen[1].status, 401);
  assertOk(new Response(null, { status: 200 }), "reset");
});

function span(id, parent, start = 0) {
  return {
    ids: { span_id: id, parent_span_id: parent },
    _span_data: { start_time_ns: start },
  };
}

function treeOrder(events) {
  annotateTreeOrder(events);
  assert.deepEqual(
    events.map((event) => event._tree_rank).sort((a, b) => a - b),
    events.map((_, index) => index),
  );
  return [...events].sort((a, b) => a._tree_rank - b._tree_rank);
}

test("trace tree keeps concurrent subtrees contiguous without reordering the input", () => {
  const events = [
    span("b-child", "b", 4),
    span("root", null, 0),
    span("a-child", "a", 5),
    span("b", "root", 2),
    span("a", "root", 1),
  ];
  const before = [...events];
  assert.deepEqual(
    treeOrder(events).map((event) => event.ids.span_id),
    ["root", "a", "a-child", "b", "b-child"],
  );
  assert.deepEqual(events, before);
});

test("trace tree orders roots and equal-time siblings deterministically", () => {
  const events = [
    span("z", "external", 1),
    span("b", "root", 2),
    span("root", null, 0),
    span("a", "root", 2),
  ];
  assert.deepEqual(
    treeOrder(events).map((event) => event.ids.span_id),
    ["root", "a", "b", "z"],
  );
  assert.deepEqual(treeOrder([]), []);
});

test("span events belong to their owning span before its child spans", () => {
  const owner = span("owner", null, 0);
  const child = span("child", "owner", 1);
  const late = {
    ...span("owner", null, 3),
    _is_span_event: true,
    _parent_span_id: "owner",
  };
  const early = {
    ...span("owner", null, 2),
    _is_span_event: true,
    _parent_span_id: "owner",
  };
  assert.deepEqual(treeOrder([late, child, early, owner]), [
    owner,
    early,
    late,
    child,
  ]);
});

test("cycles, self parents, duplicate IDs and missing IDs still receive unique ranks", () => {
  const events = [
    span("a", "b"),
    span("b", "a"),
    span("self", "self"),
    span("duplicate", null),
    span("duplicate", null),
    { attributes: {} },
  ];
  treeOrder(events);
});

test("span events with missing owners still receive a tree rank", () => {
  treeOrder([
    span("root", null),
    { _is_span_event: true },
    { _is_span_event: true, _parent_span_id: "external" },
  ]);
});

test("OTLP values preserve false, zero, empty strings, arrays and nested objects", () => {
  const values = {
    text: { stringValue: "" },
    count: { intValue: "0" },
    ratio: { doubleValue: 0 },
    flag: { boolValue: false },
    list: { arrayValue: { values: [{ intValue: "42" }, { boolValue: true }] } },
    object: {
      kvlistValue: {
        values: [{ key: "nested", value: { stringValue: "中文" } }],
      },
    },
    unknown: {},
  };
  assert.deepEqual(
    otlpAttrsToDict(
      Object.entries(values).map(([key, value]) => ({ key, value })),
    ),
    {
      text: "",
      count: 0,
      ratio: 0,
      flag: false,
      list: [42, true],
      object: { nested: "中文" },
      unknown: null,
    },
  );
  assert.deepEqual(otlpAttrsToDict(undefined), {});
});

for (const [code, expected] of [
  [undefined, "UNSET"],
  [0, "UNSET"],
  [1, "OK"],
  [2, "ERROR"],
]) {
  test(`OTLP status ${code} preserves nanosecond duration and span events`, () => {
    const input = [
      {
        traceId: "trace",
        spanId: "span",
        name: "method.run",
        startTimeUnixNano: "1796644800000000000",
        endTimeUnixNano: "1796644800000000123",
        status: { code, message: "detail" },
        events: [
          {
            name: "notice",
            attributes: [{ key: "message", value: { stringValue: "hello" } }],
          },
        ],
      },
    ];
    const before = structuredClone(input);
    const [event, notice] = convertOtlpSpansToEvents(input);
    assert.equal(event.attributes.duration_ns, 123);
    assert.equal(event.attributes.status_code, expected);
    assert.equal(event.attributes.status_description, "detail");
    assert.equal(notice.body, "hello");
    assert.equal(notice.timestamp, event.timestamp);
    assert.equal(notice._parent_span_id, "span");
    assert.deepEqual([event._tree_rank, notice._tree_rank], [0, 1]);
    assert.deepEqual(input, before);
  });
}

test("trace API encodes query and path identifiers and returns response data", async (t) => {
  const calls = [];
  const payload = { traces: [], total: 0 };
  t.mock.method(globalThis, "fetch", async (url, options) => {
    calls.push({ url, options });
    return new Response(JSON.stringify(payload));
  });
  assert.deepEqual(
    await fetchTraces({
      page: 2,
      limit: 10,
      search: "中文 & x",
      experiment: "a/b",
      batch_id: "batch#1",
      sort_by: "modified",
      sort_dir: "desc",
    }),
    payload,
  );
  const params = new URL(calls[0].url, "http://viewer.invalid").searchParams;
  assert.deepEqual(Object.fromEntries(params), {
    page: "2",
    limit: "10",
    search: "中文 & x",
    experiment: "a/b",
    batch_id: "batch#1",
    sort_by: "modified",
    sort_dir: "desc",
  });
  assert.deepEqual(await fetchTrace("a/b?中文"), payload);
  assert.equal(
    calls[1].url,
    `/api/trace?session_id=${encodeURIComponent("a/b?中文")}`,
  );
  await deleteTrace("a/b?中文");
  assert.equal(calls[2].url, `/api/traces/${encodeURIComponent("a/b?中文")}`);
  assert.deepEqual(calls[2].options, { method: "DELETE" });
});

test("trace API propagates auth failures and network errors", async (t) => {
  t.mock.method(
    globalThis,
    "fetch",
    async () => new Response(null, { status: 403 }),
  );
  await assert.rejects(fetchTraces({}), ViewerAuthError);
  const networkError = new TypeError("connection lost");
  globalThis.fetch = async () => {
    throw networkError;
  };
  await assert.rejects(
    fetchTrace("session"),
    (error) => error === networkError,
  );
  assertOk(new Response(null, { status: 200 }), "reset");
});
