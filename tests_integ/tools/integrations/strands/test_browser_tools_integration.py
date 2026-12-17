"""AWS integration tier for the Strands browser tools: a real AgentCore Browser (and Bedrock for the Agent cases).

Run with: uv run pytest tests_integ/tools/integrations/strands -xvs
"""

import asyncio
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

pytest.importorskip("playwright")

import boto3  # noqa: E402
from strands import Agent  # noqa: E402
from strands.tools.executors import ConcurrentToolExecutor  # noqa: E402

from bedrock_agentcore.tools.browser_client import BrowserClient  # noqa: E402
from bedrock_agentcore.tools.integrations.strands import BrowserTools  # noqa: E402

REGION = os.environ.get("BEDROCK_TEST_REGION", "us-west-2")
IDENTIFIER = "aws.browser.v1"
ROOT = Path(__file__).parents[4]

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(boto3.Session().get_credentials() is None, reason="AWS credentials required"),
]


@pytest.fixture
def started(monkeypatch):
    """Session ids started during the test, recorded by wrapping ``BrowserClient.start``."""
    ids = []
    original = BrowserClient.start

    def start(self, *args, **kwargs):
        session_id = original(self, *args, **kwargs)
        ids.append(session_id)
        return session_id

    monkeypatch.setattr(BrowserClient, "start", start)
    yield ids
    assert ids, "no session was started"
    ready = _ready_session_ids()
    assert ready.isdisjoint(ids), f"sessions left running: {sorted(ready & set(ids))}"


@pytest.fixture
def browser(started, tmp_path):
    tools = BrowserTools(REGION, session_timeout_seconds=900, screenshot_dir=tmp_path)
    yield tools
    tools.close()


def _ready_session_ids():
    client, ids, token = BrowserClient(REGION), set(), None
    while True:
        kwargs = {"browser_id": IDENTIFIER, "status": "READY", "max_results": 100}
        if token:
            kwargs["next_token"] = token
        page = client.list_sessions(**kwargs)
        ids |= {item["sessionId"] for item in page.get("items", [])}
        token = page.get("nextToken")
        if not token:
            return ids


def _status(session_id):
    return BrowserClient(REGION).get_session(browser_id=IDENTIFIER, session_id=session_id)["status"]


def _ok(result):
    assert result["status"] == "success", result
    return result["content"][0]["json"]


def _tool_results(agent, name):
    uses = {
        block["toolUse"]["toolUseId"]: block["toolUse"]["name"]
        for message in agent.messages
        for block in message["content"]
        if "toolUse" in block
    }
    return [
        block["toolResult"]
        for message in agent.messages
        for block in message["content"]
        if "toolResult" in block and uses.get(block["toolResult"]["toolUseId"]) == name
    ]


def test_readme_snippet(started, tmp_path):
    with BrowserTools(region=REGION, session_timeout_seconds=900, screenshot_dir=tmp_path) as browser:
        agent = Agent(tools=browser.tools, callback_handler=None)
        agent("Open https://example.com and tell me the title")
        agent("Open https://example.org in a new tab, then list the tabs")
    assert any(r["status"] == "success" for r in _tool_results(agent, "navigate"))


def test_every_tool_directly(browser):
    asyncio.run(_test_every_tool_directly(browser))


async def _test_every_tool_directly(browser):
    session = "integ-every-tool"
    _ok(await browser.init_browser_session(session, "integration"))
    assert _ok(await browser.list_browser_sessions())["total_sessions"] == 1
    _ok(await browser.network_intercept(action="start", pattern="https://example.com/*", session_name=session))
    nav = _ok(await browser.navigate("https://example.com", session_name=session))
    assert nav["status"] == 200 and nav["title"]
    captured = _ok(await browser.network_intercept(action="read", session_name=session))
    urls = [e["url"] for e in captured["captures"]["https://example.com/*"]["requests"]]
    assert "https://example.com/" in urls
    _ok(await browser.network_intercept(action="stop", session_name=session))
    assert "documentation examples" in _ok(await browser.get_text(session_name=session))["text"]
    assert "documentation examples" in _ok(await browser.get_text(selector="p", session_name=session))["text"]
    assert "<p>" in _ok(await browser.get_html(session_name=session))["html"]
    _ok(await browser.get_html(selector="p", session_name=session))
    assert _ok(await browser.evaluate(script="document.title", session_name=session))["result"] == nav["title"]
    _ok(await browser.execute_cdp(method="Runtime.evaluate", params={"expression": "1+1"}, session_name=session))
    _ok(await browser.screenshot(path="example.png", session_name=session))
    _ok(await browser.press_key(key="Tab", session_name=session))
    _ok(
        await browser.evaluate(
            script="document.body.insertAdjacentHTML('beforeend', '<input id=q>')", session_name=session
        )
    )
    _ok(await browser.type(selector="#q", text="hello", session_name=session))
    _ok(await browser.click(selector="#q", session_name=session))
    _ok(
        await browser.set_cookies(
            cookies=[{"name": "k", "value": "v", "url": "https://example.com"}], session_name=session
        )
    )
    assert any(c["name"] == "k" for c in _ok(await browser.get_cookies(session_name=session))["cookies"])
    _ok(await browser.new_tab(tab_id="second", url="https://example.org", session_name=session))
    assert set(_ok(await browser.list_tabs(session_name=session))["tabs"]) >= {"main", "second"}
    _ok(await browser.switch_tab(tab_id="main", session_name=session))
    _ok(await browser.refresh(session_name=session))
    _ok(await browser.navigate("https://example.org", session_name=session))
    _ok(await browser.back(session_name=session))
    _ok(await browser.forward(session_name=session))
    _ok(await browser.close_tab(tab_id="second", session_name=session))
    _ok(await browser.close_browser_session(session_name=session))


def test_session_stopped_through_the_api(browser, started):
    asyncio.run(_test_session_stopped_through_the_api(browser, started))


async def _test_session_stopped_through_the_api(browser, started):
    _ok(await browser.navigate("https://example.com"))
    BrowserClient(REGION).data_plane_client.stop_browser_session(browserIdentifier=IDENTIFIER, sessionId=started[-1])
    for _ in range(30):
        result = await browser.get_text()
        if result["status"] == "error":
            break
        await asyncio.sleep(1)
    assert result["content"][0]["text"].startswith("Error: Session 'default' lost its connection")


def test_close_terminates_every_session(started, tmp_path):
    asyncio.run(_test_close_terminates_every_session(started, tmp_path))


async def _test_close_terminates_every_session(started, tmp_path):
    browser = BrowserTools(REGION, session_timeout_seconds=900, screenshot_dir=tmp_path)
    _ok(await browser.init_browser_session("integ-close-one", "a"))
    _ok(await browser.init_browser_session("integ-close-two", "b"))
    await browser.aclose()
    assert len(started) == 2
    for session_id in started:
        assert _status(session_id) == "TERMINATED"


def test_exit_without_close_stops_the_session():
    code = textwrap.dedent(
        f"""
        import asyncio
        from bedrock_agentcore.tools.browser_client import BrowserClient
        from bedrock_agentcore.tools.integrations.strands import BrowserTools
        original = BrowserClient.start
        def start(self, *a, **k):
            session_id = original(self, *a, **k)
            print("SESSION", session_id, flush=True)
            return session_id
        BrowserClient.start = start
        browser = BrowserTools({REGION!r}, session_timeout_seconds=900)
        asyncio.run(browser.navigate("https://example.com"))
        """
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=180).stdout
    session_id = next(line.split()[1] for line in out.splitlines() if line.startswith("SESSION"))
    for _ in range(30):
        if _status(session_id) == "TERMINATED":
            return
        time.sleep(1)
    raise AssertionError(f"{session_id} is still {_status(session_id)}")


def test_parallel_named_sessions_with_an_agent(started, tmp_path):
    with BrowserTools(REGION, session_timeout_seconds=900, screenshot_dir=tmp_path) as browser:
        agent = Agent(tools=browser.tools, tool_executor=ConcurrentToolExecutor(), callback_handler=None)
        agent(
            "Create two browser sessions named 'integ-par-one-1' and 'integ-par-two-2' in one step, then in one "
            "step navigate the first to https://example.com and the second to https://example.org, then tell me "
            "both page titles."
        )
        navigations = [r for r in _tool_results(agent, "navigate") if r["status"] == "success"]
    assert len(navigations) >= 2


def test_busy_remote_page_times_out_then_recovers(started, tmp_path):
    asyncio.run(_test_busy_remote_page_times_out_then_recovers(started, tmp_path))


async def _test_busy_remote_page_times_out_then_recovers(started, tmp_path):
    browser = BrowserTools(REGION, session_timeout_seconds=900, screenshot_dir=tmp_path, action_timeout_seconds=10)
    try:
        _ok(await browser.navigate("https://example.com"))
        result = await browser.evaluate(script="while(true){}")
        assert result["content"][0]["text"].startswith("Error: evaluate timed out after 10 s")
        assert "documentation examples" in _ok(await browser.get_text())["text"]
    finally:
        await browser.aclose()
