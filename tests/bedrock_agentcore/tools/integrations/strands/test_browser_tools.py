"""``BrowserTools``: tool specs, result shapes, options and an Agent driving the tools."""

import asyncio
import json
import logging
from typing import Any
from unittest.mock import patch

import pytest
from strands import Agent
from strands.models.model import Model
from strands.tools.executors import ConcurrentToolExecutor

from bedrock_agentcore.tools.integrations.playwright.browser import PlaywrightBrowser
from bedrock_agentcore.tools.integrations.strands import BrowserTools
from bedrock_agentcore.tools.integrations.strands.browser import TOOL_NAMES

from .._harness import Gate, PlaywrightError, locator_of, make_request, make_response, run_on, settle

pytest_plugins = ["tests.bedrock_agentcore.tools.integrations._harness"]

SPECS = {
    "init_browser_session": ({"session_name", "description"}, {"session_name", "description"}),
    "list_browser_sessions": (set(), set()),
    "close_browser_session": ({"session_name"}, set()),
    "navigate": ({"url", "session_name"}, {"url"}),
    "back": ({"session_name"}, set()),
    "forward": ({"session_name"}, set()),
    "refresh": ({"session_name"}, set()),
    "click": ({"selector", "timeout", "session_name"}, {"selector"}),
    "type": ({"selector", "text", "clear", "delay", "timeout", "session_name"}, {"selector", "text"}),
    "press_key": ({"key", "session_name"}, {"key"}),
    "get_text": ({"selector", "session_name"}, set()),
    "get_html": ({"selector", "session_name"}, set()),
    "screenshot": ({"path", "full_page", "session_name"}, set()),
    "evaluate": ({"script", "arg", "session_name"}, {"script"}),
    "new_tab": ({"tab_id", "url", "session_name"}, set()),
    "switch_tab": ({"tab_id", "session_name"}, {"tab_id"}),
    "close_tab": ({"tab_id", "session_name"}, set()),
    "list_tabs": ({"session_name"}, set()),
    "get_cookies": ({"urls", "session_name"}, set()),
    "set_cookies": ({"cookies", "session_name"}, {"cookies"}),
    "network_intercept": ({"action", "pattern", "capture_bodies", "session_name"}, set()),
    "execute_cdp": ({"method", "params", "session_name"}, {"method"}),
}


@pytest.fixture
def tools(fake, tmp_path):
    browser = BrowserTools("us-west-2", screenshot_dir=tmp_path, action_timeout_seconds=1)
    yield browser
    browser.close()


def test_tool_specs_and_order(tools):
    assert [t.tool_name for t in tools.tools] == list(SPECS) == list(TOOL_NAMES)
    for t in tools.tools:
        schema = t.tool_spec["inputSchema"]["json"]
        names, required = SPECS[t.tool_name]
        assert set(schema.get("properties", {})) == names, t.tool_name
        assert set(schema.get("required", [])) == required, t.tool_name
        assert getattr(tools, t.tool_name) is t


def test_descriptions_carry_the_required_rules(tools):
    cookies = tools.set_cookies.tool_spec["inputSchema"]["json"]["properties"]["cookies"]["description"]
    for word in ("name", "value", "url", "domain", "path", "expires", "httpOnly", "secure", "sameSite"):
        assert word in cookies
    intercept = tools.network_intercept.tool_spec["description"]
    for example in ("*/api/*", "*.json*", "https://example.com/*", "passive"):
        assert example in intercept


def test_include_and_exclude(fake, tmp_path):
    only = BrowserTools("us-west-2", include=["list_tabs", "navigate"])
    assert [t.tool_name for t in only.tools] == ["navigate", "list_tabs"]
    assert only.click.tool_name == "click"
    rest = BrowserTools("us-west-2", exclude=["execute_cdp", "evaluate"])
    assert [t.tool_name for t in rest.tools] == [n for n in TOOL_NAMES if n not in ("execute_cdp", "evaluate")]
    assert rest.execute_cdp.tool_name == "execute_cdp"
    only.close()
    rest.close()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"include": ["navigate"], "exclude": ["click"]},
        {"include": ["nope"]},
        {"exclude": ["nope"]},
        {"start_options": {"bogus": 1}},
        {"session_timeout_seconds": 0},
        {"session_timeout_seconds": 1.5},
        {"max_content_chars": 0},
        {"action_timeout_seconds": 0},
        {"action_timeout_seconds": -1},
    ],
)
def test_constructor_errors(fake, kwargs):
    with pytest.raises(ValueError):
        BrowserTools("us-west-2", **kwargs)


def test_region_fallback(fake):
    with patch("boto3.Session") as session:
        session.return_value.region_name = "ap-south-1"
        assert BrowserTools().get_client()._core.region == "ap-south-1"
        session.return_value.region_name = None
        with pytest.raises(ValueError):
            BrowserTools()


async def test_start_options_reach_start(fake, tmp_path):
    options = {key: {"k": key} for key in ("viewport", "proxy_configuration", "profile_configuration")}
    options.update({key: [{"k": key}] for key in ("extensions", "enterprise_policies", "certificates")})
    browser = BrowserTools("us-west-2", start_options=options)
    try:
        await browser.start_session()
        assert {k: fake.clients[0].start_kwargs[k] for k in options} == options
    finally:
        browser.close()


async def test_success_and_error_shapes(tools, fake):
    assert await tools.navigate("https://a") == {
        "status": "success",
        "content": [
            {
                "json": {
                    "message": "Navigated to https://a",
                    "url": "https://a",
                    "title": "Title",
                    "status": 200,
                    "settled": True,
                }
            }
        ],
    }
    assert await tools.navigate("") == {
        "status": "error",
        "content": [{"text": "Error: url must be a non-empty string."}],
    }
    assert await tools.switch_tab("x") == {
        "status": "error",
        "content": [{"text": "Error: Tab 'x' not found. Open tabs: main."}],
    }


async def test_every_tool_returns_a_result_and_never_raises(tools, fake):
    fake.playwright.chromium.connect_over_cdp.side_effect = PlaywrightError("x" * 5000)
    calls = {
        "init_browser_session": {"session_name": "abcdefghij", "description": "d"},
        "navigate": {"url": "https://a"},
        "click": {"selector": "#a"},
        "type": {"selector": "#a", "text": "t"},
        "press_key": {"key": "Enter"},
        "switch_tab": {"tab_id": "main"},
        "set_cookies": {"cookies": [{"name": "a"}]},
        "execute_cdp": {"method": "X.y"},
        "evaluate": {"script": "1"},
    }
    for t in tools.tools:
        result = await t._tool_func(**calls.get(t.tool_name, {}))
        assert result["status"] in ("success", "error"), t.tool_name
        if result["status"] == "error":
            text = result["content"][0]["text"]
            assert text.startswith("Error: "), t.tool_name
            if "xxx" in text:
                assert text == "Error: " + "x" * 2000 + "... [truncated 3000 chars]"


async def test_omitted_and_null_arguments(tools, fake):
    await tools.type._tool_func(selector="#a", text="t", clear=None, delay=None, timeout=None)
    locator_of(fake.page).fill.assert_awaited_once_with("t")
    await tools.screenshot._tool_func(full_page=None)
    fake.page.screenshot.assert_awaited_with(type="png", full_page=False)


async def test_lifecycle_methods(tools, fake):
    assert isinstance(tools.get_client(), PlaywrightBrowser)
    await tools.start_session("my-session-1", "named")
    await tools.stop_session("my-session-1")
    await tools.aclose()
    with pytest.raises(RuntimeError, match="^The browser tools have been closed.$"):
        await tools.start_session()
    with pytest.raises(RuntimeError, match="^The browser tools have been closed.$"):
        await tools.stop_session()
    assert await tools.list_tabs() == {
        "status": "error",
        "content": [{"text": "Error: The browser tools have been closed."}],
    }


def test_sync_context_manager(fake, tmp_path):
    with BrowserTools("us-west-2", screenshot_dir=tmp_path) as browser:
        asyncio.run(browser.start_session())
    assert fake.clients[0].stops == 1


async def test_logs_never_contain_sensitive_values(tools, fake, caplog):
    secret = "SENTINEL-1234"
    with caplog.at_level(logging.DEBUG):
        await tools.network_intercept(action="start", pattern="*", capture_bodies=True)
        await tools.navigate(f"https://{secret}.example")
        page = fake.page
        context = fake.browser.context
        page.evaluate.return_value = [f"text {secret}", 0]
        await tools.get_text()
        page.content.return_value = f"<p>{secret}</p>"
        await tools.get_html()
        await tools.type(selector="#a", text=secret)
        page.evaluate.return_value = {"v": secret}
        await tools.evaluate(script=f"'{secret}'")
        await tools.set_cookies(cookies=[{"name": secret, "value": secret, "url": "https://a"}])
        context.mock.cookies.return_value = [{"name": secret, "value": secret}]
        await tools.get_cookies()
        original = context.mock.new_cdp_session.side_effect

        async def cdp_with_secret(target):
            cdp = await original(target)
            cdp.send.return_value = {"result": secret}
            return cdp

        context.mock.new_cdp_session.side_effect = cdp_with_secret
        await tools.execute_cdp(method="X.y", params={"p": secret})
        request = make_request(f"https://{secret}/api", page=page, body=secret.encode(), content_type="text/plain")
        response = make_response(200, "text/plain")
        response.request = request
        response.body.return_value = secret.encode()
        request.sizes.return_value = {"responseBodySize": len(secret)}
        for event, arg in (("request", request), ("response", response), ("requestfinished", request)):
            run_on(tools.get_client(), lambda e=event, a=arg: context.emitter.emit(e, a))
        await settle(tools.get_client())
        page.click.side_effect = PlaywrightError(f"failed {secret}")
        await tools.click(selector="#a")
        await tools.network_intercept(action="stop")
        await tools.close_browser_session()
    assert secret not in caplog.text
    assert "wss://example" not in caplog.text and "secret-sigv4" not in caplog.text
    assert "Browser tool click failed: Error" in caplog.text


class ScriptedModel(Model):
    """Replies with the given tool calls, then with text."""

    def __init__(self, turns: list[list[tuple[str, dict[str, Any]]]]):
        self.turns = list(turns)

    def update_config(self, **model_config: Any) -> None:
        pass

    def get_config(self) -> Any:
        return {}

    async def structured_output(self, *args: Any, **kwargs: Any):  # pragma: no cover - unused
        raise NotImplementedError
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        yield {"messageStart": {"role": "assistant"}}
        calls = self.turns.pop(0) if self.turns else []
        for i, (name, args) in enumerate(calls):
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"t{len(self.turns)}-{i}", "name": name}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(args)}}}}
            yield {"contentBlockStop": {}}
        if not calls:
            yield {"contentBlockDelta": {"delta": {"text": "done"}}}
            yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use" if calls else "end_turn"}}


def test_readme_snippet_runs_with_sync_agent_calls(fake, tmp_path):
    model = ScriptedModel(
        [
            [("navigate", {"url": "https://example.com"})],
            [],
            [("new_tab", {"url": "https://example.org"})],
            [("list_tabs", {})],
            [],
        ]
    )
    with BrowserTools(region="us-west-2", screenshot_dir=tmp_path) as browser:
        agent = Agent(model=model, tools=browser.tools, callback_handler=None)
        agent("Open https://example.com and tell me the title")
        agent("Open https://example.org in a new tab, then list the tabs")
    results = [
        block["toolResult"] for message in agent.messages for block in message["content"] if "toolResult" in block
    ]
    assert [r["status"] for r in results] == ["success"] * 3
    assert list(results[-1]["content"][0]["json"]["tabs"]) == ["main", "tab_2"]


def test_agent_turn_keeps_issue_order_with_concurrent_executor(fake, tmp_path):
    order = []
    gate = Gate()

    model = ScriptedModel([[("click", {"selector": "#go"}), ("get_text", {})], []])
    with BrowserTools(region="us-west-2", screenshot_dir=tmp_path) as browser:
        asyncio.run(browser.start_session())
        page = fake.page

        async def click(selector, **_):
            await gate.wait()
            order.append("click")

        async def evaluate(*_):
            order.append("get_text")
            return ["text", 0]

        page.click.side_effect = click
        page.evaluate.side_effect = evaluate
        gate.open()
        agent = Agent(model=model, tools=browser.tools, tool_executor=ConcurrentToolExecutor(), callback_handler=None)
        agent("click then read")
    assert order == ["click", "get_text"]


def test_parallel_named_sessions_with_concurrent_executor(fake, tmp_path):
    model = ScriptedModel(
        [
            [
                ("init_browser_session", {"session_name": "session-one-1", "description": "a"}),
                ("init_browser_session", {"session_name": "session-two-2", "description": "b"}),
            ],
            [
                ("navigate", {"url": "https://a", "session_name": "session-one-1"}),
                ("navigate", {"url": "https://b", "session_name": "session-two-2"}),
            ],
            [],
        ]
    )
    with BrowserTools(region="us-west-2", screenshot_dir=tmp_path) as browser:
        agent = Agent(model=model, tools=browser.tools, tool_executor=ConcurrentToolExecutor(), callback_handler=None)
        agent("two sessions")
        sessions = asyncio.run(browser.get_client().list_browser_sessions())
    assert sessions["total_sessions"] == 2
