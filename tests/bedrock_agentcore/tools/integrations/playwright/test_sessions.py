"""Sessions, tabs, drops and time limits (§4.2-§4.4)."""

import asyncio
import threading
import time

import pytest

from bedrock_agentcore.tools.integrations.playwright import _limits

from .._harness import Gate, PlaywrightError, locator_of, make_cdp, run_on, short

pytest_plugins = ["tests.bedrock_agentcore.tools.integrations._harness"]

NAME = "my-session-1"
DROPPED_DEFAULT = (
    "Session 'default' lost its connection to the browser and was closed. The next call starts a new default session."
)
DROPPED_NAMED = (
    f"Session '{NAME}' lost its connection to the browser and was closed. "
    "Create a new session with init_browser_session."
)


def timeout_message(tool, n=0.2):
    return f"{tool} timed out after {n:g} s; the page may be unresponsive. Try close_tab or close_browser_session."


# ---------------------------------------------------------------------------- creation


async def test_creation_steps(fake, tmp_path):
    from bedrock_agentcore.tools.integrations.playwright.browser import PlaywrightBrowser

    viewport = {"width": 800, "height": 600}
    driver = PlaywrightBrowser(
        "eu-west-1",
        identifier="custom-browser",
        session_timeout_seconds=99,
        start_options={"viewport": viewport},
        screenshot_dir=tmp_path,
    )
    try:
        await driver.list_tabs()
        client = fake.clients[0]
        assert client.region == "eu-west-1" and client.integration_source == "strands"
        assert client.start_kwargs == {
            "identifier": "custom-browser",
            "name": "default",
            "session_timeout_seconds": 99,
            "viewport": viewport,
        }
        fake.playwright.chromium.connect_over_cdp.assert_awaited_once_with(
            "wss://example/session-1", headers={"Authorization": "secret-sigv4"}
        )
        browser = fake.browser
        browser.mock.new_browser_cdp_session.assert_awaited_once()
        assert len(browser.context.pages) == 1
        assert (await driver.list_browser_sessions()) == {
            "sessions": [
                {"session_name": "default", "description": "Default session", "tab_count": 1, "active_tab_id": "main"}
            ],
            "total_sessions": 1,
        }
    finally:
        driver.close()


async def test_existing_pages_are_registered_and_first_is_main(fake, driver):
    fake.initial_pages = 2
    tabs = (await driver.list_tabs())["tabs"]
    assert list(tabs) == ["main", "tab_2"]
    assert tabs["main"]["active"] and not tabs["tab_2"]["active"]
    fake.browser.context.mock.new_page.assert_not_awaited()


async def test_no_context_fails_and_cleans_up(fake, driver):
    fake.with_context = False
    with pytest.raises(RuntimeError) as e:
        await driver.navigate("https://a")
    assert str(e.value) == "The AgentCore browser session has no browser context."
    assert fake.browser.closed == 1
    await fake.stops_async()
    assert fake.clients[0].stops == 1
    assert (await driver.list_browser_sessions())["total_sessions"] == 0


async def test_failed_creation_then_next_call_retries(fake, driver):
    original = fake.playwright.chromium.connect_over_cdp.side_effect
    attempts = []

    async def connect(url, headers=None):
        attempts.append(url)
        if len(attempts) == 1:
            raise PlaywrightError("refused")
        return await original(url, headers=headers)

    fake.playwright.chromium.connect_over_cdp.side_effect = connect
    results = await asyncio.gather(driver.list_tabs(), driver.list_tabs(), return_exceptions=True)
    assert isinstance(results[0], PlaywrightError)
    assert "main" in results[1]["tabs"]
    assert len(fake.clients) == 2
    await fake.stops_async()
    assert fake.clients[0].stops == 1


async def test_default_name_is_the_default_session(driver, fake):
    await driver.navigate("https://a", session_name="default")
    await driver.navigate("https://b")
    assert len(fake.clients) == 1


async def test_init_named_session_and_duplicate(driver, fake):
    assert await driver.init_browser_session("work", session_name=NAME) == {"session_name": NAME, "description": "work"}
    assert fake.clients[0].start_kwargs["name"] == NAME
    with pytest.raises(RuntimeError) as e:
        await driver.init_browser_session("again", session_name=NAME)
    assert str(e.value) == f"Session '{NAME}' already exists."
    with pytest.raises(RuntimeError) as e:
        await driver.navigate("https://a", session_name="other-session")
    assert str(e.value) == (
        f"Session 'other-session' not found. Open sessions: {NAME}. Create it with init_browser_session."
    )


async def test_unknown_session_lists_none(driver):
    with pytest.raises(RuntimeError) as e:
        await driver.list_tabs(session_name="missing-one")
    assert str(e.value) == "Session 'missing-one' not found. Open sessions: none. Create it with init_browser_session."


async def test_start_and_stop_session(driver, fake):
    await driver.start_session()
    await driver.start_session(NAME, "named")
    with pytest.raises(ValueError, match="already exists"):
        await driver.start_session(NAME)
    await driver.stop_session(NAME)
    await driver.stop_session()
    assert [c.stops for c in fake.clients] == [1, 1]
    assert (await driver.list_browser_sessions())["total_sessions"] == 0


async def test_close_browser_session_order_and_missing(driver, fake):
    assert await driver.close_browser_session(session_name="never-created") == {
        "message": "Closed session never-created"
    }
    assert fake.clients == []
    await driver.list_tabs()
    order = []
    fake.browser.close_hook = lambda: _note(order, "browser")
    fake.stop_hook = lambda c: order.append("stop")
    assert await driver.close_browser_session() == {"message": "Closed session default"}
    assert order == ["browser", "stop"]


async def _note(order, what):
    order.append(what)


async def test_close_browser_session_returns_when_stop_hangs(driver, fake):
    await driver.list_tabs()
    release = threading.Event()
    fake.stop_hook = lambda c: release.wait(5)
    started = time.monotonic()
    await driver.close_browser_session()
    assert time.monotonic() - started < _limits.STOP_WAIT_SECONDS + 0.5
    release.set()


async def test_close_browser_session_browser_close_limited(driver, fake):
    await driver.list_tabs()

    async def hang():
        await asyncio.sleep(3)

    fake.browser.close_hook = hang
    started = time.monotonic()
    await driver.close_browser_session()
    assert time.monotonic() - started < _limits.CLOSE_SECONDS + 1
    await fake.stops_async()
    assert fake.clients[0].stops == 1


# ---------------------------------------------------------------------------- drops


async def test_drop_found_at_turn_start_default(driver, fake):
    await driver.list_tabs()
    fake.browser.connected = False
    with pytest.raises(RuntimeError) as e:
        await driver.navigate("https://a")
    assert str(e.value) == DROPPED_DEFAULT
    await fake.stops_async()
    assert fake.clients[0].stops == 1
    await driver.list_tabs()
    assert len(fake.clients) == 2


async def test_drop_named_is_remembered_until_init(driver, fake):
    await driver.init_browser_session("x", session_name=NAME)
    fake.browser.connected = False
    for _ in range(2):
        with pytest.raises(RuntimeError) as e:
            await driver.list_tabs(session_name=NAME)
        assert str(e.value) == DROPPED_NAMED
    await driver.init_browser_session("x", session_name=NAME)
    assert "main" in (await driver.list_tabs(session_name=NAME))["tabs"]


async def test_init_on_a_dead_registered_session_gives_the_drop(driver, fake):
    await driver.init_browser_session("x", session_name=NAME)
    fake.browser.connected = False
    with pytest.raises(RuntimeError) as e:
        await driver.init_browser_session("x", session_name=NAME)
    assert str(e.value) == DROPPED_NAMED
    assert len(fake.clients) == 1


async def test_drop_after_failure(driver, fake):
    await driver.list_tabs()

    async def fail(*_, **__):
        fake.browser.connected = False
        raise PlaywrightError("Target closed")

    fake.page.click.side_effect = fail
    with pytest.raises(RuntimeError) as e:
        await driver.click("#a")
    assert str(e.value) == DROPPED_DEFAULT


async def test_queued_calls_get_the_drop_and_background_close_doesnt_block(driver, fake):
    await driver.list_tabs()
    gate = Gate()
    close_gate = Gate()

    async def fail(*_, **__):
        await gate.wait()
        fake.browser.connected = False
        raise PlaywrightError("Target closed")

    fake.page.click.side_effect = fail
    fake.browser.close_hook = lambda: close_gate.wait()
    first = asyncio.ensure_future(driver.click("#a"))
    await gate.reached_async()
    queued = [asyncio.ensure_future(driver.get_html()), asyncio.ensure_future(driver.list_tabs())]
    await asyncio.sleep(0)  # let them submit
    gate.open()
    results = await asyncio.gather(first, *queued, return_exceptions=True)
    assert str(results[0]) == DROPPED_DEFAULT
    assert results[1]["html"] == "<html></html>" and "main" in results[2]["tabs"]
    assert len(fake.clients) == 2  # the queued calls share one new default session
    close_gate.open()


async def test_close_browser_session_on_dropped_session(driver, fake):
    await driver.init_browser_session("x", session_name=NAME)
    fake.browser.connected = False
    assert await driver.close_browser_session(session_name=NAME) == {"message": f"Closed session {NAME}"}
    assert fake.clients[0].stops == 1


async def test_closed_while_waiting(driver, fake):
    await driver.init_browser_session("x", session_name=NAME)
    gate = Gate()

    async def slow(*_, **__):
        await gate.wait()

    fake.page.click.side_effect = slow
    first = asyncio.ensure_future(driver.click("#a", session_name=NAME))
    await gate.reached_async()
    closing = asyncio.ensure_future(driver.close_browser_session(session_name=NAME))
    queued = asyncio.ensure_future(driver.get_text(session_name=NAME))
    await asyncio.sleep(0)  # let both submit
    gate.open()
    await first
    await closing
    with pytest.raises(RuntimeError) as e:
        await queued
    assert str(e.value) == f"Session '{NAME}' was closed."


# ---------------------------------------------------------------------------- tabs


async def test_one_entry_and_interrupt_session_per_page(driver, fake):
    await driver.new_tab("second")
    context = fake.browser.context
    assert list((await driver.list_tabs())["tabs"]) == ["main", "second"]
    interrupt_pages = [c.page for c in context.cdp_sessions]
    assert interrupt_pages == context.pages


async def test_tab_ids_never_repeat(driver, fake):
    await driver.new_tab("tab_2")
    await driver.close_tab("tab_2")
    result = await driver.new_tab()
    assert result["tab_id"] == "tab_4"  # tab_1 was renamed main, tab_2 was used, tab_3 renamed to tab_2
    await driver.close_tab()
    assert (await driver.new_tab())["tab_id"] == "tab_5"


async def test_popups_are_registered_inactive(driver, fake):
    await driver.list_tabs()
    run_on(driver, lambda: fake.browser.context.popup("https://popup"))
    tabs = (await driver.list_tabs())["tabs"]
    assert tabs["tab_2"] == {"url": "https://popup", "active": False, "title": "Title"}
    assert tabs["main"]["active"]


async def test_active_tab_after_close_is_latest_registered(driver, fake):
    await driver.new_tab("b")
    await driver.new_tab("c")
    await driver.switch_tab("b")
    await driver.close_tab("b")
    assert (await driver.list_browser_sessions())["sessions"][0]["active_tab_id"] == "c"
    run_on(driver, lambda: fake.browser.context.pages[-1].close())
    assert (await driver.list_browser_sessions())["sessions"][0]["active_tab_id"] == "main"


async def test_crashed_tab(driver, fake):
    await driver.new_tab("b")
    page = fake.browser.context.pages[1]
    run_on(driver, lambda: page.emitter.emit("crash", page))
    with pytest.raises(RuntimeError) as e:
        await driver.get_text()
    assert str(e.value) == "Tab 'b' crashed. Close it with close_tab."
    assert (await driver.list_tabs())["tabs"]["b"]["error"] == "tab crashed"
    await driver.close_tab("b")
    main = fake.browser.context.pages[0]
    run_on(driver, lambda: main.emitter.emit("crash", main))
    assert await driver.close_tab() == {"closed_tab_id": "main", "active_tab_id": None}
    assert await driver.list_tabs() == {"tabs": {}}
    await driver.navigate("https://a")
    assert list((await driver.list_tabs())["tabs"]) == ["main"]


async def test_popup_during_new_tab_doesnt_take_the_id(driver, fake):
    await driver.list_tabs()
    context = fake.browser.context

    async def popup_first():
        context.popup("https://popup")

    context.new_page_hook = popup_first
    assert (await driver.new_tab("tab_3"))["tab_id"] == "tab_3"
    tabs = (await driver.list_tabs())["tabs"]
    assert tabs["tab_2"]["url"] == "https://popup"
    assert tabs["tab_3"]["active"]


async def test_main_reused_only_when_no_tabs_remain(driver, fake):
    await driver.new_tab("b")
    await driver.switch_tab("main")
    await driver.close_tab("main")
    assert (await driver.new_tab())["tab_id"] == "tab_3"
    for page in list(fake.browser.context.pages):
        run_on(driver, page.close)
    await driver.navigate("https://a")
    assert list((await driver.list_tabs())["tabs"]) == ["main"]


async def test_outside_page_doesnt_become_active_after_the_last_tab_closed(driver, fake):
    await driver.list_tabs()
    context = fake.browser.context
    run_on(driver, context.pages[0].close)
    run_on(driver, lambda: context.popup("https://popup"))
    await driver.navigate("https://a")
    tabs = (await driver.list_tabs())["tabs"]
    assert tabs["main"]["active"] and tabs["main"]["url"] == "https://a"
    assert tabs["tab_2"] == {"url": "https://popup", "active": False, "title": "Title"}


async def test_interrupt_session_open_timeout_keeps_tab(driver, fake):
    async def hang(page):
        await asyncio.sleep(3)

    fake.connect_hook = None
    await driver.list_tabs()
    fake.browser.context.cdp_hook = hang
    await driver.new_tab("slow")
    assert "slow" in (await driver.list_tabs())["tabs"]


# ---------------------------------------------------------------------------- time limits


def _hang(gate):
    async def hang(*_, **__):
        await gate.wait()

    return hang


LIMITED = [
    ("navigate", lambda d: d.navigate("https://a"), lambda p: p.goto),
    ("back", lambda d: d.back(), lambda p: p.go_back),
    ("forward", lambda d: d.forward(), lambda p: p.go_forward),
    ("refresh", lambda d: d.refresh(), lambda p: p.reload),
    ("click", lambda d: d.click("#a"), lambda p: p.click),
    ("type", lambda d: d.type("#a", "x"), lambda p: locator_of(p).fill),
    ("press_key", lambda d: d.press_key("Enter"), lambda p: p.keyboard.press),
    ("get_text", lambda d: d.get_text(), lambda p: p.evaluate),
    ("get_html", lambda d: d.get_html(), lambda p: p.content),
    ("screenshot", lambda d: d.screenshot(), lambda p: p.screenshot),
    ("evaluate", lambda d: d.evaluate("1"), lambda p: p.evaluate),
    ("switch_tab", lambda d: d.switch_tab("main"), lambda p: p.bring_to_front),
    ("get_cookies", lambda d: d.get_cookies(), lambda p: p.context.cookies),
    ("set_cookies", lambda d: d.set_cookies([{"name": "a"}]), lambda p: p.context.add_cookies),
]


@pytest.mark.parametrize(("tool", "call", "target"), LIMITED, ids=[t[0] for t in LIMITED])
async def test_limited_tools_time_out_and_interrupt(fake, tmp_path, tool, call, target):
    from bedrock_agentcore.tools.integrations.playwright.browser import PlaywrightBrowser

    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path, action_timeout_seconds=None)
    try:
        await driver.new_tab("second")
        await driver.switch_tab("main")
        short(driver, 0.2)
        gate = Gate()
        target(fake.page).side_effect = _hang(gate)
        started = time.monotonic()
        with pytest.raises(RuntimeError) as e:
            await call(driver)
        assert str(e.value) == timeout_message(tool)
        assert time.monotonic() - started < 0.2 + _limits.CANCEL_SECONDS + _limits.INTERRUPT_SECONDS + 0.5
        interrupts = fake.browser.context.cdp_sessions[:2]
        for cdp in interrupts:
            cdp.send.assert_awaited_with("Runtime.terminateExecution")
        fake.browser.probe.send.assert_not_awaited()
        target(fake.page).side_effect = None
        assert list((await driver.list_tabs())["tabs"]) == ["main", "second"]
    finally:
        driver.close()


async def test_network_intercept_and_list_tabs_limited(fake, tmp_path):
    from bedrock_agentcore.tools.integrations.playwright.browser import PlaywrightBrowser

    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path, action_timeout_seconds=0.1)
    try:
        await driver.list_tabs()
        fake.page.title.side_effect = _hang(Gate())
        with pytest.raises(RuntimeError) as e:
            await driver.list_tabs()
        assert str(e.value) == timeout_message("list_tabs", 0.1)
    finally:
        driver.close()


async def test_execute_cdp_and_new_tab_limited(fake, driver):
    await driver.list_tabs()
    short(driver, 0.2)
    gate = Gate()
    fake.browser.context.cdp_hook = None
    original = fake.browser.context.mock.new_cdp_session.side_effect

    async def hanging(page):
        cdp = await original(page)
        cdp.send.side_effect = _hang(gate)
        return cdp

    fake.browser.context.mock.new_cdp_session.side_effect = hanging
    with pytest.raises(RuntimeError) as e:
        await driver.execute_cdp("X.y")
    assert str(e.value).startswith("execute_cdp timed out after 0.2 s")


async def test_execute_cdp_timeout_doesnt_wait_for_detach(fake, driver, monkeypatch):
    await driver.list_tabs()
    short(driver, 0.2)
    for limit in ("CANCEL_SECONDS", "CLOSE_SECONDS"):
        monkeypatch.setattr(_limits, limit, 2.0)
    gate = Gate()
    fake.browser.context.cdp_hook = None
    original = fake.browser.context.mock.new_cdp_session.side_effect

    async def hanging(page):
        cdp = await original(page)
        cdp.send.side_effect = cdp.detach.side_effect = _hang(gate)
        return cdp

    fake.browser.context.mock.new_cdp_session.side_effect = hanging
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="^execute_cdp timed out"):
        await driver.execute_cdp("X.y")
    assert time.monotonic() - started < 1.0
    gate.open()


async def test_new_tab_timeout_keeps_tab(fake, driver):
    await driver.list_tabs()
    short(driver, 0.5)
    context = fake.browser.context
    original = context.mock.new_page.side_effect

    async def slow_page(**kw):
        page = await original(**kw)
        page.goto.side_effect = _hang(Gate())
        return page

    context.mock.new_page.side_effect = slow_page
    with pytest.raises(RuntimeError) as e:
        await driver.new_tab("kept", "https://slow")
    assert str(e.value) == timeout_message("new_tab", 0.5) + " The new tab kept was kept."
    assert (await driver.list_tabs())["tabs"]["kept"]["active"]


async def test_new_tab_timeout_while_opening_its_interrupt_session_keeps_the_tab(fake, driver, monkeypatch):
    await driver.list_tabs()
    short(driver, 0.2)
    monkeypatch.setattr(_limits, "CDP_OPEN_SECONDS", 2.0)
    gate = Gate()
    fake.browser.context.cdp_hook = _hang(gate)
    with pytest.raises(RuntimeError) as e:
        await driver.new_tab("kept")
    assert str(e.value) == timeout_message("new_tab", 0.2) + " The new tab kept was kept."
    assert (await driver.list_tabs())["tabs"]["kept"]["active"]
    gate.open()


async def test_probe_runs_when_interrupt_times_out_and_detects_freeze(fake, driver):
    await driver.list_tabs()
    short(driver, 0.2)
    fake.page.click.side_effect = _hang(Gate())
    fake.browser.context.cdp_sessions[0].send.side_effect = _hang(Gate())
    fake.browser.probe.send.side_effect = _hang(Gate())
    started = time.monotonic()
    with pytest.raises(RuntimeError) as e:
        await driver.click("#a")
    assert str(e.value) == DROPPED_DEFAULT
    assert time.monotonic() - started < 0.2 + 15
    fake.browser.probe.send.assert_awaited_with("Browser.getVersion")


async def test_probe_passes_gives_timeout(fake, driver):
    await driver.list_tabs()
    short(driver, 0.2)
    fake.page.click.side_effect = _hang(Gate())
    fake.browser.context.cdp_sessions[0].send.side_effect = _hang(Gate())
    with pytest.raises(RuntimeError) as e:
        await driver.click("#a")
    assert str(e.value) == timeout_message("click")
    fake.browser.probe.send.assert_awaited_with("Browser.getVersion")


async def test_probe_opened_later_when_it_failed_at_connect(fake, driver):
    original = fake.playwright.chromium.connect_over_cdp.side_effect

    async def connect(url, headers=None):
        mock = await original(url, headers=headers)
        browser = fake.browser
        browser.mock.new_browser_cdp_session.side_effect = [PlaywrightError("no probe yet"), browser.probe]
        return mock

    fake.playwright.chromium.connect_over_cdp.side_effect = connect
    await driver.list_tabs()
    short(driver, 0.2)
    fake.browser.context.cdp_sessions.clear()
    fake.page.click.side_effect = _hang(Gate())
    run_on(driver, lambda: _drop_interrupts(driver))
    with pytest.raises(RuntimeError) as e:
        await driver.click("#a")
    assert str(e.value) == timeout_message("click")
    assert fake.browser.mock.new_browser_cdp_session.await_count == 2
    fake.browser.probe.send.assert_awaited_with("Browser.getVersion")


def _drop_interrupts(driver):
    for session in driver._core.registry.values():
        for tab in session.tabs.values():
            tab.interrupt = None


async def test_tab_without_interrupt_session_is_skipped(fake, driver):
    await driver.new_tab("b")
    short(driver, 0.2)
    run_on(driver, lambda: setattr(driver._core.registry["default"].tabs["main"], "interrupt", None))
    fake.browser.context.pages[1].click.side_effect = _hang(Gate())
    with pytest.raises(RuntimeError, match="timed out"):
        await driver.click("#a")
    assert fake.browser.context.cdp_sessions[1].send.await_count == 1
    fake.browser.probe.send.assert_not_awaited()


async def test_turn_released_after_timeout(fake, driver):
    await driver.list_tabs()
    short(driver, 0.2)
    fake.page.click.side_effect = _hang(Gate())
    results = await asyncio.gather(driver.click("#a"), driver.get_html(), return_exceptions=True)
    assert str(results[0]) == timeout_message("click")
    assert results[1] == {"html": "<html></html>", "truncated": False}


async def test_cancellation_swallowed_still_returns(fake, tmp_path, monkeypatch):
    from bedrock_agentcore.tools.integrations.playwright.browser import PlaywrightBrowser

    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path, action_timeout_seconds=0.2)
    bound = 0.2 + _limits.CANCEL_SECONDS + _limits.INTERRUPT_SECONDS + 0.5
    released = threading.Event()
    try:
        await driver.list_tabs()

        async def stubborn(*_, **__):  # outlasts the bound, so only the cancel-wait limit can return in time
            deadline = time.monotonic() + bound + 2
            while time.monotonic() < deadline and not released.is_set():
                try:
                    await asyncio.sleep(0.05)
                except asyncio.CancelledError:
                    pass

        fake.page.click.side_effect = stubborn
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="timed out"):
            await driver.click("#a")
        assert time.monotonic() - started < bound
    finally:
        released.set()
        driver.close()


async def test_waiting_and_creation_not_counted(fake, tmp_path):
    from bedrock_agentcore.tools.integrations.playwright.browser import PlaywrightBrowser

    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path, action_timeout_seconds=0.3)
    try:
        fake.start_hook = lambda c: time.sleep(0.4)
        await driver.list_tabs()
        gate = Gate()

        async def slow(*_, **__):
            await gate.wait()

        fake.page.click.side_effect = slow
        first = asyncio.ensure_future(driver.click("#a"))
        await gate.reached_async()
        second = asyncio.ensure_future(driver.get_html())
        await asyncio.sleep(0.2)
        fake.page.click.side_effect = None
        gate.open()
        await first
        await asyncio.sleep(0)
        assert await second == {"html": "<html></html>", "truncated": False}
    finally:
        driver.close()


async def test_exempt_tools_not_limited(fake, tmp_path):
    from bedrock_agentcore.tools.integrations.playwright.browser import PlaywrightBrowser

    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path, action_timeout_seconds=0.2)
    try:
        fake.connect_hook = lambda: asyncio.sleep(0.3)
        await driver.init_browser_session("slow start", session_name=NAME)
        short(driver, None)
        await driver.new_tab("b", session_name=NAME)
        short(driver, 0.2)
        page = fake.browser.context.pages[1]
        original = page.close.side_effect

        async def slow_close(**kw):
            await asyncio.sleep(0.25)
            await original(**kw)

        page.close.side_effect = slow_close
        assert (await driver.close_tab("b", session_name=NAME))["closed_tab_id"] == "b"
        fake.browser.close_hook = lambda: asyncio.sleep(0.25)
        await driver.close_browser_session(session_name=NAME)
    finally:
        driver.close()


async def test_no_limit_when_none(fake, tmp_path):
    from bedrock_agentcore.tools.integrations.playwright.browser import PlaywrightBrowser

    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path, action_timeout_seconds=None)
    try:
        await driver.list_tabs()

        async def slow(*_, **__):
            await asyncio.sleep(0.3)

        fake.page.click.side_effect = slow
        assert await driver.click("#a") == {"message": "Clicked element: #a"}
    finally:
        driver.close()


def test_real_limit_values():
    assert {
        name: getattr(_limits, name)
        for name in (
            "CANCEL_SECONDS",
            "INTERRUPT_SECONDS",
            "PROBE_SECONDS",
            "CDP_OPEN_SECONDS",
            "NETWORKIDLE_SECONDS",
            "SELECTOR_SECONDS",
            "TITLE_SECONDS",
            "CLOSE_SECONDS",
            "BODY_SECONDS",
            "STOP_WAIT_SECONDS",
            "CLEANUP_SECONDS",
            "PLAYWRIGHT_STOP_SECONDS",
            "LOOP_DRAIN_SECONDS",
        )
    } == {
        "CANCEL_SECONDS": 5.0,
        "INTERRUPT_SECONDS": 5.0,
        "PROBE_SECONDS": 5.0,
        "CDP_OPEN_SECONDS": 5.0,
        "NETWORKIDLE_SECONDS": 5.0,
        "SELECTOR_SECONDS": 5.0,
        "TITLE_SECONDS": 2.0,
        "CLOSE_SECONDS": 5.0,
        "BODY_SECONDS": 5.0,
        "STOP_WAIT_SECONDS": 10.0,
        "CLEANUP_SECONDS": 10.0,
        "PLAYWRIGHT_STOP_SECONDS": 2.0,
        "LOOP_DRAIN_SECONDS": 1.0,
    }


__all__ = ["make_cdp"]


# ---------------------------------------------------------------------------- review regressions


async def test_cancelled_close_still_stops_the_client(driver, fake):
    await driver.list_tabs()
    gate = Gate()
    fake.browser.close_hook = gate.wait
    closing = asyncio.ensure_future(driver.stop_session())
    await gate.reached_async()
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    await fake.stops_async()


async def test_calls_queued_before_the_session_existed_get_a_new_one_after_a_drop(driver, fake):
    gate = Gate()

    async def drop(*_, **__):
        await gate.wait()
        fake.browser.connected = False
        raise PlaywrightError("Target closed")

    original = fake.playwright.chromium.connect_over_cdp.side_effect

    async def connect(url, headers=None):
        mock = await original(url, headers=headers)
        new_page = fake.browser.context.mock.new_page.side_effect

        async def page_that_drops(**kw):
            page = await new_page(**kw)
            page.click.side_effect = drop
            return page

        fake.browser.context.mock.new_page.side_effect = page_that_drops
        return mock

    fake.playwright.chromium.connect_over_cdp.side_effect = connect
    clicking = asyncio.ensure_future(driver.click("#a"))
    waiting = asyncio.ensure_future(driver.get_html())
    await gate.reached_async()
    gate.open()
    results = await asyncio.gather(clicking, waiting, return_exceptions=True)
    assert str(results[0]) == DROPPED_DEFAULT
    assert results[1]["html"] == "<html></html>"
    assert len(fake.clients) == 2


async def _issue_in_order(driver, gate, calls):
    """Hold a slow first call at ``gate`` (if any) until the rest are submitted, in order."""
    futures = [asyncio.ensure_future(call) for call in calls]
    if gate is not None:
        await gate.reached_async()
        await asyncio.sleep(0)  # let the rest submit
        gate.open()
    return await asyncio.gather(*futures, return_exceptions=True)


@pytest.mark.parametrize("held", [True, False])
async def test_slow_close_init_navigate_uses_the_new_session(driver, fake, held):
    await driver.init_browser_session("x", session_name=NAME)
    gate = Gate() if held else None
    if gate is not None:

        async def slow(*_, **__):
            await gate.wait()

        fake.page.click.side_effect = slow
    results = await _issue_in_order(
        driver,
        gate,
        [
            driver.click("#a", session_name=NAME),
            driver.close_browser_session(session_name=NAME),
            driver.init_browser_session("y", session_name=NAME),
            driver.navigate("https://a/", session_name=NAME),
        ],
    )
    assert not [r for r in results if isinstance(r, BaseException)], results
    assert results[3]["url"] == "https://a/"
    assert len(fake.clients) == 2


def _hold(browser):
    gate = Gate()

    async def slow(*_, **__):
        await gate.wait()

    browser.context.pages[0].click.side_effect = slow
    return gate


@pytest.mark.parametrize("held", [True, False])
async def test_close_then_navigate(driver, fake, held):
    await driver.init_browser_session("x", session_name=NAME)
    await driver.list_tabs()
    named, default = fake.browsers
    calls = [driver.close_browser_session(session_name=NAME), driver.navigate("https://a/", session_name=NAME)]
    gate = _hold(named) if held else None
    results = await _issue_in_order(driver, gate, ([driver.click("#a", session_name=NAME)] if held else []) + calls)
    assert str(results[-1]) == f"Session '{NAME}' was closed."

    calls = [driver.close_browser_session(), driver.navigate("https://a/")]
    gate = _hold(default) if held else None
    results = await _issue_in_order(driver, gate, ([driver.click("#a")] if held else []) + calls)
    assert results[-1]["url"] == "https://a/"
    assert len(fake.clients) == 3


async def test_old_background_close_leaves_the_recreated_session(driver, fake):
    await driver.init_browser_session("x", session_name=NAME)
    close_gate = Gate()
    fake.browser.close_hook = close_gate.wait
    fake.browser.connected = False
    with pytest.raises(RuntimeError, match="lost its connection"):
        await driver.list_tabs(session_name=NAME)
    await driver.init_browser_session("y", session_name=NAME)
    close_gate.open()
    await fake.stops_async()
    assert (await driver.list_browser_sessions())["sessions"][0]["session_name"] == NAME
    assert "main" in (await driver.list_tabs(session_name=NAME))["tabs"]
    assert fake.clients[1].stops == 0


async def test_queued_named_calls_after_a_queued_close(driver, fake):
    results = await asyncio.gather(
        driver.init_browser_session("x", session_name=NAME),
        driver.close_browser_session(session_name=NAME),
        driver.get_text(session_name=NAME),
        return_exceptions=True,
    )
    assert str(results[2]) == f"Session '{NAME}' was closed."


async def test_caller_cancel_on_a_frozen_connection_drops_the_session(driver, fake):
    await driver.list_tabs()
    gate = Gate()

    async def hang(*_, **__):
        await gate.wait()

    fake.page.click.side_effect = hang
    fake.browser.context.cdp_sessions[0].send.side_effect = hang
    fake.browser.probe.send.side_effect = hang
    call = asyncio.ensure_future(driver.click("#a"))
    await gate.reached_async()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    for _ in range(3):
        await asyncio.to_thread(run_on, driver, lambda: asyncio.sleep(0.2))
        if (await driver.list_browser_sessions())["total_sessions"] == 0:
            break
    assert (await driver.list_browser_sessions())["total_sessions"] == 0


async def test_caller_cancel_during_the_timeout_steps_still_interrupts(driver, fake):
    await driver.list_tabs()
    short(driver, 0.2)
    started = Gate()

    async def stubborn(*_, **__):
        try:
            await started.wait()
        except asyncio.CancelledError:  # the timeout cancels it; ignore that for a while
            pass
        deadline = time.monotonic() + 0.6
        while time.monotonic() < deadline:
            try:
                await asyncio.sleep(deadline - time.monotonic())
            except asyncio.CancelledError:
                pass

    fake.page.click.side_effect = stubborn
    interrupt = fake.browser.context.cdp_sessions[0]
    call = asyncio.ensure_future(driver.click("#a"))
    await started.reached_async()
    await asyncio.sleep(0.27)  # past the limit, inside the cancel wait of the timeout steps
    call.cancel()
    with pytest.raises((asyncio.CancelledError, RuntimeError)):
        await call
    for _ in range(20):
        if interrupt.send.await_count:
            break
        await asyncio.to_thread(run_on, driver, lambda: asyncio.sleep(0.05))
    interrupt.send.assert_awaited_with("Runtime.terminateExecution")


async def test_close_tab_failure_on_a_dropped_connection_drops(driver, fake):
    await driver.new_tab("b")
    page = fake.browser.context.pages[1]

    async def fail(**_):
        fake.browser.connected = False
        raise PlaywrightError("Target closed")

    page.close.side_effect = fail
    with pytest.raises(RuntimeError) as e:
        await driver.close_tab("b")
    assert str(e.value) == DROPPED_DEFAULT


async def test_close_tab_with_no_tabs(driver, fake):
    await driver.list_tabs()
    main = fake.browser.context.pages[0]
    run_on(driver, lambda: main.emitter.emit("crash", main))
    await driver.close_tab()
    with pytest.raises(RuntimeError) as e:
        await driver.close_tab()
    assert str(e.value) == "No tab is open."


async def test_probe_open_and_send_share_one_limit(fake, driver, monkeypatch):
    monkeypatch.setattr(_limits, "PROBE_SECONDS", 0.5)
    monkeypatch.setattr(_limits, "CDP_OPEN_SECONDS", 0.5)
    original = fake.playwright.chromium.connect_over_cdp.side_effect

    async def connect(url, headers=None):
        mock = await original(url, headers=headers)
        browser = fake.browser

        opens = []

        async def open_probe():
            opens.append(1)
            if len(opens) == 1:
                raise PlaywrightError("no")
            await asyncio.sleep(_limits.PROBE_SECONDS * 0.8)
            return browser.probe

        async def hang(*_):
            await Gate().wait()

        browser.mock.new_browser_cdp_session.side_effect = open_probe
        browser.probe.send.side_effect = hang
        return mock

    fake.playwright.chromium.connect_over_cdp.side_effect = connect
    await driver.list_tabs()
    short(driver, 0.2)
    run_on(driver, lambda: _drop_interrupts(driver))

    async def hang_click(*_, **__):
        await Gate().wait()

    fake.page.click.side_effect = hang_click
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="lost its connection"):
        await asyncio.wait_for(driver.click("#a"), 2)
    assert time.monotonic() - started < 0.2 + _limits.CANCEL_SECONDS + _limits.PROBE_SECONDS + 0.25


async def test_network_intercept_is_limited(driver, fake, monkeypatch):
    await driver.list_tabs()
    short(driver, 0.2)

    async def hang(*_):
        await Gate().wait()

    monkeypatch.setattr(type(driver._core), "network_intercept", hang)
    with pytest.raises(RuntimeError) as e:
        await driver.network_intercept("read")
    assert str(e.value) == timeout_message("network_intercept")


async def test_cancelled_failed_creation_still_stops_the_client(driver, fake):
    fake.with_context = False  # attach fails after connect, so creation closes the browser
    gate = Gate()

    async def hang_close():
        await gate.wait()

    async def connect(url, headers=None):
        mock = await connect_original(url, headers=headers)
        fake.browser.close_hook = hang_close
        return mock

    connect_original = fake.playwright.chromium.connect_over_cdp.side_effect
    fake.playwright.chromium.connect_over_cdp.side_effect = connect
    call = asyncio.ensure_future(driver.list_tabs())
    await gate.reached_async()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    await fake.stops_async()


async def test_failed_playwright_start_is_retried(driver, fake, monkeypatch):
    from bedrock_agentcore.tools.integrations.playwright import browser as browser_module

    attempts = []

    async def flaky():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("driver spawn failed")
        return fake.playwright

    monkeypatch.setattr(browser_module, "start_playwright", flaky)
    with pytest.raises(RuntimeError, match="driver spawn failed"):
        await driver.list_tabs()
    assert "main" in (await driver.list_tabs())["tabs"]


async def test_playwright_started_by_a_cancelled_call_is_stopped(fake, tmp_path, monkeypatch):
    from bedrock_agentcore.tools.integrations.playwright import browser as browser_module
    from bedrock_agentcore.tools.integrations.playwright.browser import PlaywrightBrowser

    gate = Gate()

    async def slow_start():
        await gate.wait()
        return fake.playwright

    monkeypatch.setattr(browser_module, "start_playwright", slow_start)
    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path)
    call = asyncio.ensure_future(driver.list_tabs())
    await gate.reached_async()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    gate.open()
    await driver.aclose()
    fake.playwright.stop.assert_awaited_once()
