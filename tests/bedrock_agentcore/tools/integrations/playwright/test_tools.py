"""Each driver action: payloads, validation, the §5 rules and the §5.1 / §7 messages."""

import os
import sys
from pathlib import Path

import pytest

from bedrock_agentcore.tools.integrations.playwright import _limits
from bedrock_agentcore.tools.integrations.playwright import browser as browser_module
from bedrock_agentcore.tools.integrations.playwright.browser import PlaywrightBrowser

from .._harness import PlaywrightError, PlaywrightTimeoutError, locator_of

pytest_plugins = ["tests.bedrock_agentcore.tools.integrations._harness"]


async def test_navigate_payload_and_settle(driver, fake):
    result = await driver.navigate("https://example.com")
    page = fake.page
    assert result == {
        "message": "Navigated to https://example.com",
        "url": "https://example.com",
        "title": "Title",
        "status": 200,
        "settled": True,
    }
    page.goto.assert_awaited_once_with("https://example.com")
    page.wait_for_load_state.assert_awaited_with("networkidle", timeout=_limits.NETWORKIDLE_SECONDS * 1000)


async def test_navigate_not_settled_and_no_response(driver, fake):
    await driver.navigate("https://a.example")
    page = fake.page
    page.wait_for_load_state.side_effect = PlaywrightTimeoutError("idle")
    page.goto.side_effect = None
    page.goto.return_value = None
    result = await driver.navigate("https://b.example")
    assert result["settled"] is False and result["status"] is None


@pytest.mark.parametrize(
    ("code", "message"),
    [
        (
            "ERR_NAME_NOT_RESOLVED",
            "Could not resolve domain 'u'. The website might not exist or a network connectivity issue.",
        ),
        ("ERR_CONNECTION_REFUSED", "Connection refused for 'u'. The server might be down or blocking requests."),
        ("ERR_CONNECTION_TIMED_OUT", "Connection timed out for 'u'. The server might be slow or unreachable."),
        (
            "ERR_SSL_PROTOCOL_ERROR",
            "SSL/TLS error when connecting to 'u'. The site might have an invalid or expired certificate.",
        ),
        (
            "ERR_CERT_DATE_INVALID",
            "Certificate error when connecting to 'u'. The site's security certificate might be invalid.",
        ),
    ],
    ids=["name-not-resolved", "connection-refused", "connection-timed-out", "ssl-protocol", "cert"],
)
async def test_navigation_errors(driver, fake, code, message):
    await driver.list_tabs()
    fake.page.goto.side_effect = PlaywrightError(f"net::{code} at u")
    with pytest.raises(RuntimeError) as e:
        await driver.navigate("u")
    assert str(e.value) == message


async def test_navigation_error_first_code_wins_and_other_errors_pass_through(driver, fake):
    await driver.list_tabs()
    fake.page.goto.side_effect = PlaywrightError("net::ERR_CONNECTION_REFUSED ERR_NAME_NOT_RESOLVED")
    with pytest.raises(RuntimeError, match="^Could not resolve"):
        await driver.navigate("u")
    fake.page.goto.side_effect = PlaywrightError("boom")
    with pytest.raises(PlaywrightError, match="boom"):
        await driver.navigate("u")


async def test_back_forward_refresh(driver, fake):
    assert await driver.back() == {"message": "Navigated back", "url": "about:blank", "settled": True}
    assert await driver.forward() == {"message": "Navigated forward", "url": "about:blank", "settled": True}
    assert await driver.refresh() == {"message": "Page refreshed", "url": "about:blank", "settled": True}
    fake.page.go_back.assert_awaited_once_with(wait_until="commit")
    fake.page.go_forward.assert_awaited_once_with(wait_until="commit")
    fake.page.reload.assert_awaited_once_with()


async def test_click_passes_timeout_only_when_given(driver, fake):
    assert await driver.click("#a") == {"message": "Clicked element: #a"}
    fake.page.click.assert_awaited_with("#a")
    await driver.click("#a", 50)
    fake.page.click.assert_awaited_with("#a", timeout=50)


async def test_type_variants(driver, fake):
    assert await driver.type("#q", "secret") == {"message": "Typed text into #q"}
    locator = locator_of(fake.page)
    locator.fill.assert_awaited_once_with("secret")
    locator.press_sequentially.assert_not_awaited()

    locator.reset_mock()
    await driver.type("#q", "abc", delay=10, timeout=99)
    assert [c.args for c in locator.fill.await_args_list] == [("",)]
    assert locator.fill.await_args.kwargs == {"timeout": 99}
    locator.press_sequentially.assert_awaited_once_with("abc", delay=10, timeout=99)

    locator.reset_mock()
    await driver.type("#q", "abc", clear=False)
    locator.fill.assert_not_awaited()
    locator.press_sequentially.assert_awaited_once_with("abc")


async def test_press_key(driver, fake):
    assert await driver.press_key("Enter") == {"message": "Pressed key: Enter"}
    fake.page.keyboard.press.assert_awaited_once_with("Enter")


async def test_get_text_and_html(driver, fake):
    await driver.list_tabs()
    page = fake.page
    page.evaluate.return_value = ["body text", 0]
    assert await driver.get_text() == {"text": "body text", "truncated": False}
    assert page.evaluate.await_args.args[1] == 20_000
    assert await driver.get_text("#x") == {"text": "inner text", "truncated": False}
    page.locator.assert_called_with("#x")
    locator_of(page).inner_text.assert_awaited_with(timeout=_limits.SELECTOR_SECONDS * 1000)
    assert await driver.get_html() == {"html": "<html></html>", "truncated": False}
    assert await driver.get_html("#x") == {"html": "<b>inner</b>", "truncated": False}
    locator_of(page).inner_html.assert_awaited_with(timeout=_limits.SELECTOR_SECONDS * 1000)


async def test_get_text_truncated_inside_page(driver, fake):
    await driver.list_tabs()
    fake.page.evaluate.return_value = ["abc", 7]
    assert await driver.get_text() == {"text": "abc... [truncated 7 chars]", "truncated": True}


@pytest.mark.parametrize("method", ["get_text", "get_html"])
async def test_selector_not_found(driver, fake, method):
    await driver.list_tabs()
    locator = locator_of(fake.page)
    getattr(locator, "inner_text" if method == "get_text" else "inner_html").side_effect = PlaywrightTimeoutError("t")
    with pytest.raises(RuntimeError) as e:
        await getattr(driver, method)("#nope")
    assert str(e.value) == "Element with selector '#nope' not found on the page. Please verify the selector is correct."


async def test_truncation_of_html(fake, tmp_path):
    driver = PlaywrightBrowser("us-west-2", max_content_chars=3, screenshot_dir=tmp_path)
    try:
        await driver.list_tabs()
        fake.page.content.return_value = "a😀bcdef"
        assert await driver.get_html() == {"html": "a😀b... [truncated 4 chars]", "truncated": True}
        fake.page.content.return_value = "a😀b"
        assert await driver.get_html() == {"html": "a😀b", "truncated": False}
    finally:
        driver.close()


async def test_no_truncation_when_unlimited(fake, tmp_path):
    driver = PlaywrightBrowser("us-west-2", max_content_chars=None, screenshot_dir=tmp_path)
    try:
        await driver.list_tabs()
        fake.page.content.return_value = "x" * 50_000
        assert (await driver.get_html())["truncated"] is False
    finally:
        driver.close()


async def test_screenshot_generated_and_given(driver, fake, tmp_path):
    shots = tmp_path / "shots"
    result = await driver.screenshot()
    path = Path(result["path"])
    assert path.parent == shots and path.name.startswith("screenshot_") and path.suffix == ".png"
    assert result["message"] == f"Screenshot saved as {path}"
    assert path.read_bytes().startswith(b"\x89PNG")
    fake.page.screenshot.assert_awaited_with(type="png", full_page=False)

    result = await driver.screenshot("sub/dir/x.JPG", full_page=True)
    assert result["path"] == str(shots / "sub/dir/x.JPG")
    fake.page.screenshot.assert_awaited_with(type="jpeg", full_page=True)
    (shots / "sub/dir/x.JPG").write_bytes(b"old-and-longer")
    await driver.screenshot("sub/dir/x.JPG")
    assert (shots / "sub/dir/x.JPG").read_bytes() == b"\x89PNG\r\n\x1a\nfake"


@pytest.mark.parametrize(
    "path",
    ["/abs.png", "../x.png", "sub/../x.png", "x.gif", "x", "", "link/x.png"],
    ids=["absolute", "parent", "inner-parent", "gif", "no-suffix", "empty", "symlinked-dir"],
)
async def test_screenshot_rejects_bad_paths(driver, fake, tmp_path, path):
    shots = tmp_path / "shots"
    shots.mkdir()
    (tmp_path / "outside").mkdir()
    os.symlink(tmp_path / "outside", shots / "link")
    with pytest.raises(ValueError) as e:
        await driver.screenshot(path)
    assert str(e.value) == (
        "path must be relative, end in .png, .jpg or .jpeg, and stay inside the screenshot directory."
    )
    assert not list((tmp_path / "outside").iterdir())
    assert fake.clients == []


async def test_screenshot_checks_path_again_before_writing(driver, fake, tmp_path):
    shots = tmp_path / "shots"
    (tmp_path / "outside").mkdir()
    await driver.list_tabs()

    async def swap(**_):
        shots.mkdir(exist_ok=True)
        os.symlink(tmp_path / "outside", shots / "late")
        return b"img"

    fake.page.screenshot.side_effect = swap
    with pytest.raises(ValueError, match="^path must be relative"):
        await driver.screenshot("late/x.png")
    assert not list((tmp_path / "outside").iterdir())


async def test_screenshot_doesnt_follow_a_symlinked_file(driver, fake, tmp_path, monkeypatch):
    shots = tmp_path / "shots"
    shots.mkdir()
    target = tmp_path / "target.png"
    target.write_bytes(b"keep")
    await driver.list_tabs()
    check = browser_module._inside

    def swap_after_the_last_check(directory, path):
        check(directory, path)
        if sys._getframe(1).f_code.co_name == "_write_file":
            os.symlink(target, shots / "x.png")

    monkeypatch.setattr(browser_module, "_inside", swap_after_the_last_check)
    with pytest.raises(OSError):
        await driver.screenshot("x.png")
    assert target.read_bytes() == b"keep"


async def test_screenshot_dir_resolved_at_construction(fake, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    driver = PlaywrightBrowser("us-west-2", screenshot_dir="rel")
    try:
        monkeypatch.chdir("/")
        result = await driver.screenshot("a.png")
        assert result["path"] == str(tmp_path / "rel" / "a.png")
        assert (tmp_path / "rel" / "a.png").exists()
    finally:
        driver.close()


async def test_evaluate_value_arg_and_wrap(driver, fake):
    await driver.list_tabs()
    page = fake.page
    assert await driver.evaluate("1") == {"result": 42, "truncated": False}
    page.evaluate.assert_awaited_with("1")
    await driver.evaluate("(x) => x", [1])
    page.evaluate.assert_awaited_with("(x) => x", [1])

    page.evaluate.side_effect = [PlaywrightError("SyntaxError: Illegal return statement"), 7]
    assert await driver.evaluate("return 7", "ignored") == {"result": 7, "truncated": False, "wrapped": True}
    page.evaluate.assert_awaited_with("(function() {\nreturn 7\n})()")


async def test_evaluate_other_errors_raise(driver, fake):
    await driver.list_tabs()
    fake.page.evaluate.side_effect = PlaywrightError("ReferenceError: x")
    with pytest.raises(PlaywrightError):
        await driver.evaluate("x")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({"a": [1, "é"]}, {"a": [1, "é"]}),
        (("https://a.b/",), "('https://a.b/',)"),
        ({"u": ("x",)}, "{'u': ('x',)}"),
        (float("nan"), "nan"),
    ],
    ids=["json", "tuple", "nested-tuple", "nan"],
)
async def test_evaluate_serialisation(driver, fake, value, expected):
    await driver.list_tabs()
    fake.page.evaluate.return_value = value
    assert (await driver.evaluate("v"))["result"] == expected


async def test_evaluate_cyclic_value_uses_repr(driver, fake):
    await driver.list_tabs()
    cyclic: dict = {"a": 1}
    cyclic["self"] = cyclic
    fake.page.evaluate.return_value = cyclic
    assert (await driver.evaluate("v"))["result"] == "{'a': 1, 'self': {...}}"


async def test_evaluate_truncation_measures_json(fake, tmp_path):
    driver = PlaywrightBrowser("us-west-2", max_content_chars=5, screenshot_dir=tmp_path)
    try:
        await driver.list_tabs()
        fake.page.evaluate.return_value = ["éééé"]
        assert await driver.evaluate("v") == {"result": '["ééé... [truncated 3 chars]', "truncated": True}
        fake.page.evaluate.return_value = ("abcdef",)
        assert await driver.evaluate("v") == {"result": "('abc... [truncated 6 chars]", "truncated": True}
    finally:
        driver.close()


async def test_cookies(driver, fake):
    await driver.list_tabs()
    context = fake.browser.context.mock
    assert await driver.get_cookies() == {"cookies": [{"name": "a", "value": "1"}]}
    context.cookies.assert_awaited_with()
    await driver.get_cookies([])
    context.cookies.assert_awaited_with()
    await driver.get_cookies(["https://a"])
    context.cookies.assert_awaited_with(["https://a"])
    cookies = [{"name": "n", "value": "v", "url": "https://a"}]
    assert await driver.set_cookies(cookies) == {"message": "Set 1 cookie(s)"}
    context.add_cookies.assert_awaited_once_with(cookies)


async def test_execute_cdp(driver, fake):
    await driver.list_tabs()
    context = fake.browser.context
    before = len(context.cdp_sessions)
    assert await driver.execute_cdp("Page.getLayoutMetrics") == {"result": {}, "truncated": False}
    cdp = context.cdp_sessions[before]
    cdp.send.assert_awaited_once_with("Page.getLayoutMetrics", {})
    cdp.detach.assert_awaited_once()
    await driver.execute_cdp("X.y", {"a": 1})
    context.cdp_sessions[-1].send.assert_awaited_once_with("X.y", {"a": 1})


async def test_execute_cdp_detaches_on_error(driver, fake):
    await driver.list_tabs()
    context = fake.browser.context

    async def failing(page):
        pass

    context.cdp_hook = failing
    await driver.list_tabs()
    original = context.mock.new_cdp_session.side_effect

    async def broken(page):
        cdp = await original(page)
        cdp.send.side_effect = PlaywrightError("bad method")
        return cdp

    context.mock.new_cdp_session.side_effect = broken
    with pytest.raises(PlaywrightError):
        await driver.execute_cdp("Nope.nope")
    context.cdp_sessions[-1].detach.assert_awaited_once()


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda d: d.navigate(""), "url must be a non-empty string."),
        (lambda d: d.click("#a", 0), "timeout must be a positive integer (milliseconds)."),
        (lambda d: d.click("#a", True), "timeout must be a positive integer (milliseconds)."),
        (lambda d: d.type("#a", "x", delay=-1), "delay must be a positive integer (milliseconds)."),
        (lambda d: d.type("", "x"), "selector must be a non-empty string."),
        (lambda d: d.type("#a", None), "text must be a string."),
        (lambda d: d.press_key(""), "key must be a non-empty string."),
        (lambda d: d.evaluate(""), "script must be a non-empty string."),
        (lambda d: d.new_tab(tab_id=""), "tab_id must be a non-empty string."),
        (lambda d: d.new_tab(url=""), "url must be a non-empty string."),
        (lambda d: d.switch_tab(""), "tab_id must be a non-empty string."),
        (lambda d: d.set_cookies([]), "cookies must be a non-empty list of objects."),
        (lambda d: d.get_cookies("https://a"), "urls must be a list of non-empty strings."),
        (lambda d: d.network_intercept("pause"), "action must be one of start, read, stop."),
        (lambda d: d.execute_cdp("X.y", []), "params must be an object."),
        (
            lambda d: d.init_browser_session("d", session_name="Bad_Name"),
            "session_name must be 10-36 characters of lowercase letters, digits and hyphens.",
        ),
        (
            lambda d: d.init_browser_session("d", session_name="short"),
            "session_name must be 10-36 characters of lowercase letters, digits and hyphens.",
        ),
        (
            lambda d: d.init_browser_session("d", session_name="abcdefghij\n"),
            "session_name must be 10-36 characters of lowercase letters, digits and hyphens.",
        ),
    ],
    ids=[
        "navigate-empty-url",
        "click-zero-timeout",
        "click-bool-timeout",
        "type-negative-delay",
        "type-empty-selector",
        "type-none-text",
        "press-empty-key",
        "evaluate-empty-script",
        "new-tab-empty-id",
        "new-tab-empty-url",
        "switch-empty-id",
        "set-cookies-empty",
        "get-cookies-str",
        "intercept-bad-action",
        "cdp-list-params",
        "session-uppercase",
        "session-short",
        "session-newline",
    ],
)
async def test_validation(driver, fake, call, message):
    with pytest.raises(ValueError) as e:
        await call(driver)
    assert str(e.value) == message
    assert fake.clients == []


async def test_list_tabs_and_errors(driver, fake):
    await driver.new_tab("second", "https://b")
    tabs = (await driver.list_tabs())["tabs"]
    assert tabs == {
        "main": {"url": "about:blank", "active": False, "title": "Title"},
        "second": {"url": "https://b", "active": True, "title": "Title"},
    }
    with pytest.raises(RuntimeError) as e:
        await driver.switch_tab("nope")
    assert str(e.value) == "Tab 'nope' not found. Open tabs: main, second."
    with pytest.raises(RuntimeError) as e:
        await driver.new_tab("main")
    assert str(e.value) == "Tab 'main' already exists."


async def test_list_tabs_unresponsive_title(driver, fake):
    await driver.list_tabs()

    async def hang():
        import asyncio

        await asyncio.sleep(3)

    fake.page.title.side_effect = hang
    assert (await driver.list_tabs())["tabs"]["main"] == {
        "url": "about:blank",
        "active": True,
        "error": "tab is unresponsive",
    }


async def test_switch_tab_logs_bring_to_front_failure(driver, fake, caplog):
    await driver.new_tab("second")
    fake.browser.context.pages[0].bring_to_front.side_effect = PlaywrightError("gone")
    assert await driver.switch_tab("main") == {"tab_id": "main", "url": "about:blank"}
    assert "Failed to bring a tab to front: Error" in caplog.text


async def test_close_tab(driver, fake):
    await driver.new_tab("second")
    assert await driver.close_tab() == {"closed_tab_id": "second", "active_tab_id": "main"}
    with pytest.raises(RuntimeError) as e:
        await driver.close_tab()
    assert str(e.value) == "Cannot close the last tab 'main'. Use close_browser_session."


async def test_close_tab_timeout(driver, fake):
    import asyncio

    await driver.new_tab("second")
    page = fake.browser.context.pages[1]

    async def hang(**_):
        await asyncio.sleep(3)

    page.close.side_effect = hang
    with pytest.raises(RuntimeError) as e:
        await driver.close_tab("second")
    assert str(e.value) == "close_tab timed out; the page may be unresponsive. Try close_browser_session."


async def test_new_tab_navigation_error_closes_tab_and_restores_previous(driver, fake):
    await driver.list_tabs()
    context = fake.browser.context
    original = context.mock.new_page.side_effect

    async def failing_page(**kw):
        page = await original(**kw)
        page.goto.side_effect = PlaywrightError("net::ERR_NAME_NOT_RESOLVED")
        return page

    context.mock.new_page.side_effect = failing_page
    with pytest.raises(RuntimeError, match="^Could not resolve domain 'https://x'"):
        await driver.new_tab("second", "https://x")
    assert list((await driver.list_tabs())["tabs"]) == ["main"]
    assert (await driver.list_browser_sessions())["sessions"][0]["active_tab_id"] == "main"


async def test_new_tab_payload_includes_navigation(driver, fake):
    result = await driver.new_tab(url="https://b")
    assert result == {
        "tab_id": "tab_2",
        "message": "Created tab tab_2 and made it active",
        "url": "https://b",
        "title": "Title",
        "status": 200,
        "settled": True,
    }
