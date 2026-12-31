"""``network_intercept`` (§6)."""

import asyncio
import json
import os.path
import time

import pytest

from bedrock_agentcore.tools.integrations.playwright import _network
from bedrock_agentcore.tools.integrations.playwright.browser import PlaywrightBrowser

from .._harness import Gate, make_page, make_request, make_response, run_on, settle

pytest_plugins = ["tests.bedrock_agentcore.tools.integrations._harness"]

FIELDS = {
    "method",
    "url",
    "resource_type",
    "status",
    "status_text",
    "content_type",
    "tab_id",
    "started_at",
    "duration_ms",
    "failure",
    "request_body",
    "response_body",
    "truncated",
}


class Net:
    """Emits context events on the driver's loop thread."""

    def __init__(self, driver, fake):
        self.driver = driver
        self.fake = fake

    @property
    def context(self):
        return self.fake.browser.context

    def emit(self, event, arg):
        run_on(self.driver, lambda: self.context.emitter.emit(event, arg))

    def request(self, url, **kw):
        request = make_request(url, page=kw.pop("page", self.fake.page), **kw)
        self.emit("request", request)
        return request

    def finish(self, request, status=200, content_type="application/json", body=b"", headers=None):
        response = make_response(status, content_type)
        response.headers.update(headers or {})
        response.request = request
        if isinstance(body, Exception):
            response.body.side_effect = body
        else:
            response.body.return_value = body
        self.emit("response", response)
        self.emit("requestfinished", request)
        return response

    def fail(self, request, failure="net::ERR_FAILED"):
        request.failure = failure
        self.emit("requestfailed", request)


def make_page_for(context):
    return make_page(context)


@pytest.fixture
async def net(driver, fake):
    await driver.list_tabs()
    return Net(driver, fake)


async def test_start_read_stop(driver, net):
    assert await driver.network_intercept("start", "*/api/*") == {
        "pattern": "*/api/*",
        "message": "Recording requests matching */api/*",
    }
    ok = net.request("https://a.example/api/x?q=1")
    net.finish(ok)
    net.request("https://a.example/static/x.js")
    pending = net.request("https://a.example/api/slow")
    result = await driver.network_intercept("read")
    capture = result["captures"]["*/api/*"]
    assert capture["pending"] == 1 and capture["remaining"] == 0 and capture["dropped"] == 0
    assert capture["active"] is True
    [entry] = capture["requests"]
    assert set(entry) == FIELDS
    assert entry["url"] == "https://a.example/api/x?q=1"
    assert entry["status"] == 200 and entry["content_type"] == "application/json"
    assert entry["tab_id"] == "main" and entry["failure"] is None
    assert entry["request_body"] is None and entry["response_body"] is None and entry["truncated"] is False
    assert isinstance(entry["duration_ms"], int) and entry["started_at"].endswith("+00:00")
    assert (await driver.network_intercept("read"))["captures"]["*/api/*"]["requests"] == []

    stopped = (await driver.network_intercept("stop"))["captures"]["*/api/*"]
    assert stopped["active"] is False and stopped["pending"] == 0 and stopped["remaining"] == 0
    assert [e["failure"] for e in stopped["requests"]] == ["in flight at stop"]
    assert pending.url == stopped["requests"][0]["url"]
    assert await driver.network_intercept("read") == {"captures": {}}
    assert await driver.network_intercept("stop") == {"captures": {}}


async def test_failure_and_http_errors(driver, net):
    await driver.network_intercept("start", "*")
    failed = net.request("https://a/1")
    net.fail(failed)
    net.finish(net.request("https://a/2"), status=500)
    entries = (await driver.network_intercept("read"))["captures"]["*"]["requests"]
    assert [(e["failure"], e["status"]) for e in entries] == [("net::ERR_FAILED", None), (None, 500)]


async def test_later_events_are_ignored(driver, net):
    await driver.network_intercept("start", "*")
    request = net.request("https://a/1")
    net.fail(request)
    net.finish(request)
    entries = (await driver.network_intercept("read"))["captures"]["*"]["requests"]
    assert len(entries) == 1 and entries[0]["failure"] == "net::ERR_FAILED"


@pytest.mark.parametrize(
    ("pattern", "url", "matches"),
    [
        ("*/api/*", "https://h/v1/api/x", True),
        ("*.json*", "https://h/data.json?x=1", True),
        ("https://example.com/*", "https://example.com/a/b", True),
        ("https://example.com/*", "https://example.org/a", False),
        ("*/API/*", "https://h/api/x", False),
        ("https://h/?", "https://h/a", True),
        ("https://h/[ab]", "https://h/c", False),
    ],
    ids=["api-any-host", "json-with-query", "site-prefix", "other-site", "case-sensitive", "single-char", "char-class"],
)
async def test_matching(driver, net, monkeypatch, pattern, url, matches):
    monkeypatch.setattr(os.path, "normcase", str.lower)
    await driver.network_intercept("start", pattern)
    net.finish(net.request(url))
    entries = (await driver.network_intercept("read"))["captures"][pattern]["requests"]
    assert bool(entries) is matches


async def test_listeners_only_while_active(driver, net):
    emitter = net.context.emitter
    base = emitter.count()
    await driver.network_intercept("start", "a*")
    await driver.network_intercept("start", "b*")
    assert emitter.count() == base + 4
    await driver.network_intercept("stop", "a*")
    assert emitter.count() == base + 4
    await driver.network_intercept("stop", "b*")
    assert emitter.count() == base
    await driver.network_intercept("start", "a*")
    await driver.close_browser_session()
    assert emitter.count() == base


async def test_restart_updates_capture_bodies_and_keeps_buffer(driver, net):
    await driver.network_intercept("start", "*")
    net.finish(net.request("https://a/1"), body=b"{}")
    await driver.network_intercept("start", "*", capture_bodies=True)
    net.finish(net.request("https://a/2", size=8), body=b'{"a": 1}', content_type="application/json")
    await settle(driver)
    entries = (await driver.network_intercept("read"))["captures"]["*"]["requests"]
    assert [e["response_body"] for e in entries] == [None, '{"a": 1}']


async def test_redirect_hops(driver, net):
    await driver.network_intercept("start", "https://a/start*")
    first = net.request("https://a/start")
    net.finish(first, status=302, content_type=None)
    second = net.request("https://b/landing", redirected_from=first)
    net.finish(second)
    net.finish(net.request("https://b/other"))
    entries = (await driver.network_intercept("read"))["captures"]["https://a/start*"]["requests"]
    assert [(e["url"], e["status"]) for e in entries] == [("https://a/start", 302), ("https://b/landing", 200)]


async def test_tab_closing_finalises(driver, net, fake):
    await driver.new_tab("b")
    page = fake.browser.context.pages[1]
    await driver.network_intercept("start", "*")
    net.request("https://a/1", page=page)
    sw = net.request("https://a/sw", page=None)
    sw.frame.page = None
    run_on(driver, page.close)
    entries = (await driver.network_intercept("read"))["captures"]["*"]
    assert [(e["tab_id"], e["failure"]) for e in entries["requests"]] == [("b", "tab closed")]
    assert entries["pending"] == 1


@pytest.mark.parametrize(
    ("content_type", "body", "size", "expected"),
    [
        ("application/json; charset=utf-8", b'{"a":"\xc3\xa9"}', 10, '{"a":"é"}'),
        ("TEXT/HTML", b"\xff ok", 4, "\ufffd ok"),
        ("application/vnd.api+json", b"{}", 2, "{}"),
        ("image/svg+xml", b"<svg/>", 6, "<svg/>"),
        ("image/png", b"PNG", 1234, "<binary, 1234 bytes>"),
        ("text/plain", b"", 2 * 1024 * 1024, f"<text, {2 * 1024 * 1024} bytes>"),
        (None, b"", 0, None),
    ],
    ids=["json-utf8", "html-invalid-utf8", "vendor-json", "svg-xml", "binary", "text-over-limit", "no-type-no-body"],
)
async def test_response_bodies(driver, net, content_type, body, size, expected):
    await driver.network_intercept("start", "*", capture_bodies=True)
    request = net.request("https://a/1")
    request.sizes.return_value = {"responseBodySize": size}
    net.finish(request, content_type=content_type, body=body)
    await settle(driver)
    [entry] = (await driver.network_intercept("read"))["captures"]["*"]["requests"]
    assert entry["response_body"] == expected


MIB = 1024 * 1024


@pytest.mark.parametrize(
    ("headers", "size", "body", "expected"),
    [
        ({}, MIB + 1, None, f"<text, {MIB + 1} bytes>"),
        ({"content-encoding": "identity"}, 3, b"abc", "abc"),
        ({"content-encoding": "gzip"}, 64 * 1024 + 1, None, f"<text, compressed {64 * 1024 + 1} bytes>"),
        ({"content-encoding": "gzip"}, 100, b"x" * (MIB + 1), f"<text, {MIB + 1} bytes>"),
        ({"content-encoding": "br"}, 100, b"small", "small"),
        ({}, 0, None, "<text, size unknown>"),
        ({"content-length": str(MIB + 1)}, 0, None, f"<text, {MIB + 1} bytes>"),
        ({"content-length": "5"}, 0, b"hello", "hello"),
        ({"content-length": "70000", "content-encoding": "gzip"}, 0, None, "<text, compressed 70000 bytes>"),
    ],
    ids=[
        "plain-over-limit",
        "identity-read",
        "gzip-wire-over-limit",
        "gzip-decoded-over-limit",
        "br-small",
        "cached-no-length",
        "cached-length-over-limit",
        "cached-length-small",
        "cached-gzip-length-over-limit",
    ],
)
async def test_text_response_size_limits(driver, net, headers, size, body, expected):
    await driver.network_intercept("start", "*", capture_bodies=True)
    request = net.request("https://a/1")
    request.sizes.return_value = {"responseBodySize": size}
    response = net.finish(request, content_type="text/plain", body=body or b"", headers=headers)
    await settle(driver)
    [entry] = (await driver.network_intercept("read"))["captures"]["*"]["requests"]
    assert entry["response_body"] == expected
    assert response.body.called == (body is not None)


@pytest.mark.parametrize(
    ("content_type", "body", "expected"),
    [
        ("application/x-www-form-urlencoded", b"a=1", "a=1"),
        ("application/octet-stream", b"12345", "<binary, 5 bytes>"),
        (None, None, None),
    ],
    ids=["form", "binary", "none"],
)
async def test_request_bodies(driver, net, content_type, body, expected):
    await driver.network_intercept("start", "*", capture_bodies=True)
    net.finish(net.request("https://a/1", method="POST", body=body, content_type=content_type))
    await settle(driver)
    [entry] = (await driver.network_intercept("read"))["captures"]["*"]["requests"]
    assert entry["request_body"] == expected


async def test_unreadable_body_is_null(driver, net):
    await driver.network_intercept("start", "*", capture_bodies=True)
    request = net.request("https://a/1")
    request.sizes.return_value = {"responseBodySize": 3}
    net.finish(request, content_type="text/plain", body=Exception("gone"))
    await settle(driver)
    [entry] = (await driver.network_intercept("read"))["captures"]["*"]["requests"]
    assert entry["response_body"] is None


async def test_body_read_limited(driver, net):
    await driver.network_intercept("start", "*", capture_bodies=True)
    request = net.request("https://a/1")

    async def slow():
        await asyncio.sleep(3)

    request.sizes.side_effect = slow
    net.finish(request, content_type="text/plain")
    started = time.monotonic()
    while True:
        capture = (await driver.network_intercept("read"))["captures"]["*"]
        if capture["requests"]:
            break
        assert time.monotonic() - started < 2
        await settle(driver)
    assert capture["requests"][0]["response_body"] is None


async def test_duration_ends_at_requestfinished(driver, net):
    await driver.network_intercept("start", "*", capture_bodies=True)
    request = net.request("https://a/1")

    async def slow():
        await asyncio.sleep(0.1)  # within the harness's 0.15 s body limit
        return {"responseBodySize": 2}

    request.sizes.side_effect = slow
    net.finish(request, body=b"{}")
    while not (capture := (await driver.network_intercept("read"))["captures"]["*"])["requests"]:
        await settle(driver)
    assert capture["requests"][0]["response_body"] == "{}"
    assert capture["requests"][0]["duration_ms"] < 100


async def test_body_read_in_progress_while_stop_runs(driver, net):
    await driver.network_intercept("start", "*", capture_bodies=True)
    gate = Gate()
    request = net.request("https://a/1")

    async def blocked():
        await gate.wait()
        return {"responseBodySize": 1}

    request.sizes.side_effect = blocked
    net.finish(request, content_type="text/plain")
    await gate.reached_async()
    stopped = (await driver.network_intercept("stop"))["captures"]["*"]
    [entry] = stopped["requests"]
    assert entry["failure"] is None and entry["response_body"] is None
    gate.open()
    await settle(driver)
    assert await driver.network_intercept("read") == {"captures": {}}


async def test_entries_finishing_during_read(driver, net):
    await driver.network_intercept("start", "*")
    requests = [net.request(f"https://a/{i}") for i in range(3)]
    net.finish(requests[0])
    first = (await driver.network_intercept("read"))["captures"]["*"]
    net.finish(requests[1])
    second = (await driver.network_intercept("read"))["captures"]["*"]
    assert [len(first["requests"]), first["pending"]] == [1, 2]
    assert [len(second["requests"]), second["pending"]] == [1, 1]


async def test_field_limits(driver, net):
    await driver.network_intercept("start", "*", capture_bodies=True)
    url = "https://a/" + "x" * 3000
    request = net.request(url)
    request.sizes.return_value = {"responseBodySize": 5000}
    net.finish(request, content_type="text/plain", body=b"y" * 5000)
    await settle(driver)
    [entry] = (await driver.network_intercept("read"))["captures"]["*"]["requests"]
    assert entry["url"] == url[:2000] + f"... [truncated {len(url) - 2000} chars]"
    assert entry["response_body"] == "y" * 2000 + "... [truncated 3000 chars]"
    assert entry["truncated"] is True


async def test_entry_cap_and_dropped(driver, net, monkeypatch):
    monkeypatch.setattr(_network, "MAX_ENTRIES", 3)
    await driver.network_intercept("start", "*")
    for i in range(5):
        net.finish(net.request(f"https://a/{i}"))
    capture = (await driver.network_intercept("read"))["captures"]["*"]
    assert [e["url"] for e in capture["requests"]] == ["https://a/2", "https://a/3", "https://a/4"]
    assert capture["dropped"] == 2
    assert (await driver.network_intercept("read"))["captures"]["*"]["dropped"] == 0


async def test_budget_across_patterns(fake, tmp_path):
    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path, max_content_chars=700)
    try:
        await driver.list_tabs()
        net = Net(driver, fake)
        await driver.network_intercept("start", "https://a/*")
        await driver.network_intercept("start", "https://b/*")
        for i in range(3):
            net.finish(net.request(f"https://a/{i}"))
            net.finish(net.request(f"https://b/{i}"))
        captures = (await driver.network_intercept("read"))["captures"]
        a, b = captures["https://a/*"], captures["https://b/*"]
        returned = a["requests"] + b["requests"]
        assert sum(len(json.dumps(e, ensure_ascii=False)) for e in returned) <= 700
        assert len(a["requests"]) == 2 and a["remaining"] == 1 and b["requests"] == [] and b["remaining"] == 3
        stopped = (await driver.network_intercept("stop"))["captures"]
        assert len(stopped["https://a/*"]["requests"]) == 1
        assert stopped["https://b/*"]["dropped"] == 3 - len(stopped["https://b/*"]["requests"])
    finally:
        driver.close()


async def test_oversized_entry_is_cut_to_fit(fake, tmp_path):
    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path, max_content_chars=600)
    try:
        await driver.list_tabs()
        net = Net(driver, fake)
        await driver.network_intercept("start", "*", capture_bodies=True)
        request = net.request("https://a/1")
        request.sizes.return_value = {"responseBodySize": 1500}
        net.finish(request, content_type="text/plain", body=b"z" * 1500)
        await settle(driver)
        [entry] = (await driver.network_intercept("read"))["captures"]["*"]["requests"]
        assert len(json.dumps(entry, ensure_ascii=False)) <= 600
        assert entry["truncated"] is True and entry["response_body"].startswith("z")
    finally:
        driver.close()


async def test_read_is_linear(driver, net, monkeypatch):
    monkeypatch.setattr(_network, "MAX_ENTRIES", 5000)

    async def timed(n):
        await driver.network_intercept("start", "*")
        recorder = driver._core.registry["default"].network
        pattern = recorder._patterns["*"]
        entry = {"url": "x" * 100}
        for _ in range(n):
            pattern.add(entry, {})
        started = time.perf_counter()
        await driver.network_intercept("stop")
        return time.perf_counter() - started

    small = await timed(200)
    large = await timed(2000)
    assert large < small * 30 + 0.05


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda d: d.network_intercept("read", "nope"), "Pattern 'nope' is not active. Active patterns: a*."),
        (lambda d: d.network_intercept("stop", "nope"), "Pattern 'nope' is not active. Active patterns: a*."),
    ],
    ids=["read-inactive", "stop-inactive"],
)
async def test_errors(driver, net, call, message):
    await driver.network_intercept("start", "a*")
    with pytest.raises(RuntimeError) as e:
        await call(driver)
    assert str(e.value) == message


async def test_too_many_patterns(driver, net):
    for i in range(10):
        await driver.network_intercept("start", f"p{i}")
    await driver.network_intercept("start", "p0")
    with pytest.raises(RuntimeError) as e:
        await driver.network_intercept("start", "p10")
    assert str(e.value) == "Too many active patterns (max 10). Stop one first."


async def test_handlers_never_raise(driver, net):
    await driver.network_intercept("start", "*")
    broken = make_request("https://a/1")
    type(broken).url = property(lambda self: (_ for _ in ()).throw(ValueError("boom")))
    net.emit("request", broken)
    assert (await driver.network_intercept("read"))["captures"]["*"]["requests"] == []


async def test_closing_session_discards_buffers(driver, net):
    await driver.network_intercept("start", "*")
    net.finish(net.request("https://a/1"))
    await driver.close_browser_session()
    assert await driver.network_intercept("read") == {"captures": {}}


@pytest.mark.parametrize("pattern", [None, ""])
async def test_start_without_pattern_is_rejected_before_a_session_starts(driver, fake, pattern):
    with pytest.raises(ValueError) as e:
        await driver.network_intercept("start", pattern)
    assert str(e.value) == "pattern is required for action 'start'."
    assert fake.clients == []


async def test_tab_closing_during_body_read_keeps_the_finished_result(driver, net, fake):
    await driver.new_tab("b")
    page = fake.browser.context.pages[1]
    await driver.network_intercept("start", "*", capture_bodies=True)
    gate = Gate()

    async def blocked():
        await gate.wait()
        return {"responseBodySize": 1}

    request = net.request("https://a/1", page=page)
    request.sizes.side_effect = blocked
    net.finish(request, content_type="text/plain")
    await gate.reached_async()
    run_on(driver, page.close)
    [entry] = (await driver.network_intercept("read"))["captures"]["*"]["requests"]
    assert entry["failure"] is None and entry["status"] == 200
    gate.open()


async def test_tab_id_resolved_at_finalisation(driver, net, fake):
    await driver.network_intercept("start", "*")
    context = fake.browser.context
    popup = make_page_for(context)
    request = net.request("https://a/popup", page=popup)
    run_on(driver, lambda: (context.pages.append(popup), context.emitter.emit("page", popup)))
    net.finish(request)
    [entry] = (await driver.network_intercept("read"))["captures"]["*"]["requests"]
    assert entry["tab_id"] == "tab_2"


async def test_cut_to_fit_counts_from_the_original_body(fake, tmp_path):
    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path, max_content_chars=600)
    try:
        await driver.list_tabs()
        net = Net(driver, fake)
        await driver.network_intercept("start", "*", capture_bodies=True)
        request = net.request("https://a/1")
        request.sizes.return_value = {"responseBodySize": 5000}
        net.finish(request, content_type="text/plain", body=b"z" * 5000)
        await settle(driver)
        [entry] = (await driver.network_intercept("read"))["captures"]["*"]["requests"]
        kept = entry["response_body"].split("...")[0]
        assert entry["response_body"] == f"{kept}... [truncated {5000 - len(kept)} chars]"
    finally:
        driver.close()
