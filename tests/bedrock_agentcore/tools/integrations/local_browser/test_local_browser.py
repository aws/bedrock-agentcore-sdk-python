"""Local Chromium tier: the driver against a real headless Chromium over CDP (§8)."""

import asyncio
import functools
import http.server
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

import pytest

from bedrock_agentcore.tools.integrations.playwright import _limits
from bedrock_agentcore.tools.integrations.playwright import browser as browser_module
from bedrock_agentcore.tools.integrations.playwright.browser import PlaywrightBrowser

DROPPED = "Session 'default' lost its connection to the browser and was closed."


@functools.lru_cache(maxsize=1)
def chromium_path() -> Optional[str]:
    path = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE")
    if path and os.path.exists(path):
        return path
    code = (
        "from playwright.sync_api import sync_playwright\n"
        "p = sync_playwright().start()\n"
        "print(p.chromium.executable_path)"
    )
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        return None
    return out if out and os.path.exists(out) else None


pytestmark = pytest.mark.skipif(chromium_path() is None, reason="Chromium isn't installed")

PAGES = {
    "/a": "<title>A</title><p>page a</p>",
    "/b": "<title>B</title><p>page b</p>",
    "/poll": "<title>Poll</title><script>setInterval(() => fetch('/api/data?' + Math.random()), 200)</script>",
    "/late": (
        "<title>Late</title><script>window.clicked = false; setTimeout(() => {"
        " const b = document.createElement('button'); b.id = 'late'; b.onclick = () => window.clicked = true;"
        " document.body.appendChild(b); }, 2500)</script>"
    ),
    "/xhr": "<title>XHR</title>",
    "/busy-later": "<title>Busy later</title><script>setTimeout(() => { while (true) {} }, 1000)</script>",
    "/busy-now": "<title>Busy now</title><script>while (true) {}</script>",
    "/frameset": "<frameset cols='50%,50%'><frame src='/a'><frame src='/b'></frameset>",
    "/big": "<title>Big</title><pre>" + ("lorem ipsum " * 400_000) + "</pre>",
}


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:
        pass

    def _send(self, status: int, body: bytes, content_type: str, extra: Optional[dict] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/redirect":
            self._send(302, b"", "text/plain", {"Location": "/api/final"})
        elif path.startswith("/api/"):
            self._send(200, b'{"ok": true}', "application/json")
        elif path in PAGES:
            self._send(200, PAGES[path].encode(), "text/html")
        else:
            self._send(404, b"missing", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._send(200, b'{"posted": true}', "application/json")


@pytest.fixture(scope="module")
def server():
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


class ChromiumClient:
    """A ``BrowserClient`` stand-in that starts a local headless Chromium."""

    instances: list["ChromiumClient"] = []

    def __init__(self, region: str, integration_source: Optional[str] = None) -> None:
        self.proc: Optional[subprocess.Popen] = None
        self.profile = tempfile.mkdtemp()
        self.url = ""
        ChromiumClient.instances.append(self)

    def start(self, **_: Any) -> str:
        self.proc = subprocess.Popen(
            [
                chromium_path(),
                "--headless=new",
                "--remote-debugging-port=0",
                "--remote-debugging-address=127.0.0.1",
                f"--user-data-dir={self.profile}",
                "--no-sandbox",
                "--no-first-run",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        port_file = Path(self.profile) / "DevToolsActivePort"
        for _ in range(500):
            if port_file.exists() and len(port_file.read_text().split()) == 2:
                break
            time.sleep(0.02)
        port, path = port_file.read_text().split()
        self.url = f"ws://127.0.0.1:{port}{path}"
        return "local"

    def generate_ws_headers(self) -> tuple[str, dict[str, str]]:
        return self.url, {}

    def signal(self, sig: int) -> None:
        assert self.proc is not None
        self.proc.send_signal(sig)

    def stop(self) -> bool:
        if self.proc is not None:
            self.proc.send_signal(signal.SIGCONT)
            self.proc.kill()
            self.proc.wait(5)
        shutil.rmtree(self.profile, ignore_errors=True)
        return True


@pytest.fixture
def make(monkeypatch, tmp_path):
    monkeypatch.setattr(browser_module, "BrowserClient", ChromiumClient)
    for name in ("CANCEL_SECONDS", "INTERRUPT_SECONDS", "PROBE_SECONDS", "NETWORKIDLE_SECONDS"):
        monkeypatch.setattr(_limits, name, 1.0)
    drivers = []

    def build(**kwargs: Any) -> PlaywrightBrowser:
        kwargs.setdefault("action_timeout_seconds", 3)
        driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path / "shots", **kwargs)
        drivers.append(driver)
        return driver

    yield build
    for driver in drivers:
        driver.close()
    for client in ChromiumClient.instances:
        client.stop()
    ChromiumClient.instances.clear()


async def test_busy_script_times_out_then_tab_works(make, server):
    driver = make()
    await driver.navigate(f"{server}/a")
    with pytest.raises(RuntimeError, match="^evaluate timed out after 3 s"):
        await driver.evaluate("while(true){}")
    assert (await driver.get_text())["text"] == "page a"


async def test_back_and_forward(make, server):
    driver = make()
    await driver.navigate(f"{server}/a")
    await driver.navigate(f"{server}/b")
    assert (await driver.back())["url"] == f"{server}/a"
    assert (await driver.forward())["url"] == f"{server}/b"


async def test_evaluate_wraps_a_return_with_a_trailing_comment(make, server):
    driver = make()
    await driver.navigate(f"{server}/a")
    assert await driver.evaluate("return 7 // done") == {"result": 7, "truncated": False, "wrapped": True}


async def test_polling_page_doesnt_settle(make, server):
    driver = make()
    assert (await driver.navigate(f"{server}/poll"))["settled"] is False


async def test_crashed_tab(make, server):
    driver = make()
    await driver.navigate(f"{server}/a")
    try:
        await driver.navigate("chrome://crash")
    except Exception:
        pass
    for _ in range(50):
        tabs = (await driver.list_tabs())["tabs"]
        if tabs["main"].get("error") == "tab crashed":
            break
        await asyncio.sleep(0.1)
    assert tabs["main"]["error"] == "tab crashed"
    with pytest.raises(RuntimeError, match="^Tab 'main' crashed. Close it with close_tab.$"):
        await driver.get_text()


async def test_window_open_adds_inactive_tab(make, server):
    driver = make()
    await driver.navigate(f"{server}/a")
    await driver.evaluate(f"window.open('{server}/b'); 1")
    for _ in range(50):
        tabs = (await driver.list_tabs())["tabs"]
        if len(tabs) == 2:
            break
        await asyncio.sleep(0.1)
    assert tabs["main"]["active"] and tabs["tab_2"]["active"] is False


async def test_killed_browser_drops_the_session(make, server):
    driver = make()
    await driver.navigate(f"{server}/a")
    ChromiumClient.instances[-1].proc.kill()
    with pytest.raises(RuntimeError, match=f"^{DROPPED}"):
        for _ in range(20):
            await driver.get_text()
            await asyncio.sleep(0.1)


async def test_frozen_browser_drops_via_probe(make, server):
    driver = make(action_timeout_seconds=2)
    await driver.navigate(f"{server}/a")
    client = ChromiumClient.instances[-1]
    call = asyncio.ensure_future(driver.evaluate("new Promise(() => {})"))
    await asyncio.sleep(0.3)
    client.signal(signal.SIGSTOP)
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match=f"^{DROPPED}"):
            await call
        assert time.monotonic() - started < 2 + 15
    finally:
        client.signal(signal.SIGCONT)


async def test_calls_on_a_stuck_same_site_tab_return_within_the_limit(make, server):
    driver = make(action_timeout_seconds=2)
    await driver.navigate(f"{server}/a")
    await driver.evaluate("setTimeout(() => { while (true) {} }, 0); 1")
    for call in (lambda: driver.navigate(f"{server}/b"), driver.get_text, driver.refresh, driver.get_html):
        started = time.monotonic()
        with pytest.raises(Exception):  # noqa: B017 - a timeout or a protocol error, never a hang
            await call()
        assert time.monotonic() - started < 2 + 15
    await driver.new_tab("other")
    assert (await driver.close_tab("main"))["closed_tab_id"] == "main"


async def test_timed_out_click_is_never_performed(make, server):
    driver = make(action_timeout_seconds=1)
    await driver.navigate(f"{server}/late")
    with pytest.raises(RuntimeError, match="^click timed out"):
        await driver.click("#late")
    await asyncio.sleep(2.5)
    assert (await driver.evaluate("document.querySelector('#late') !== null"))["result"] is True
    assert (await driver.evaluate("window.clicked"))["result"] is False


async def test_screenshots(make, server, tmp_path, monkeypatch):
    driver = make()
    await driver.navigate(f"{server}/a")
    png = Path((await driver.screenshot("a.png"))["path"])
    jpg = Path((await driver.screenshot("b.jpg"))["path"])
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert jpg.read_bytes()[:3] == b"\xff\xd8\xff"
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"keep")
    check = browser_module._inside

    def swap_after_the_last_check(directory, path):
        check(directory, path)
        if sys._getframe(1).f_code.co_name == "_write_file":
            os.symlink(outside, tmp_path / "shots" / "swapped.png")

    monkeypatch.setattr(browser_module, "_inside", swap_after_the_last_check)
    with pytest.raises(OSError):
        await driver.screenshot("swapped.png")
    assert outside.read_bytes() == b"keep"


async def test_network_intercept_xhr_and_redirects(make, server):
    driver = make()
    await driver.navigate(f"{server}/xhr")
    await driver.network_intercept("start", "*/api/*", capture_bodies=True)
    await driver.network_intercept("start", "*/redirect*")
    await driver.evaluate(
        "async () => { await fetch('/api/data', {method: 'POST', body: JSON.stringify({q: 1}),"
        " headers: {'Content-Type': 'application/json'}}); await fetch('/redirect'); return 1 }"
    )
    api, redirects = [], []
    deadline = time.monotonic() + 10
    while len(redirects) < 2 or not any(e["method"] == "POST" for e in api):
        assert time.monotonic() < deadline, (api, redirects)
        captures = (await driver.network_intercept("read"))["captures"]
        api += captures["*/api/*"]["requests"]
        redirects += captures["*/redirect*"]["requests"]
    post = next(e for e in api if e["method"] == "POST")
    assert post["request_body"] == '{"q":1}' and post["response_body"] == '{"posted": true}'
    assert post["tab_id"] == "main"
    chain = [(e["url"].removeprefix(server), e["status"]) for e in redirects]
    assert chain == [("/redirect", 302), ("/api/final", 200)]


async def test_busy_popup_freed_by_next_timeout(make, server):
    driver = make(action_timeout_seconds=3)
    await driver.navigate(f"{server}/a")
    await driver.evaluate(f"window.open('{server}/busy-later'); 1")
    deadline = time.monotonic() + 15
    while (tabs := (await driver.list_tabs())["tabs"]).get("tab_2", {}).get("error") != "tab is unresponsive":
        assert time.monotonic() < deadline, tabs
        await asyncio.sleep(0.1)
    assert tabs["tab_2"] == {"url": f"{server}/busy-later", "active": False, "error": "tab is unresponsive"}
    with pytest.raises(RuntimeError, match="^evaluate timed out"):
        await driver.evaluate("new Promise(() => {})")
    assert (await driver.list_tabs())["tabs"]["tab_2"]["title"] == "Busy later"


async def test_popup_busy_at_open_can_be_closed(make, server):
    driver = make()
    await driver.navigate(f"{server}/a")
    await driver.evaluate(f"window.open('{server}/busy-now'); 1")
    for _ in range(50):
        if "tab_2" in (await driver.list_tabs())["tabs"]:
            break
        await asyncio.sleep(0.1)
    assert (await driver.close_tab("tab_2"))["closed_tab_id"] == "tab_2"


@pytest.mark.parametrize("path", ["/frameset", "/big"], ids=["frameset", "large-page"])
async def test_get_text_is_fast(make, server, path):
    driver = make(max_content_chars=1000)
    await driver.navigate(f"{server}{path}")
    started = time.monotonic()
    result = await driver.get_text()
    assert time.monotonic() - started < 2
    assert len(result["text"]) < 1100


async def test_close_with_frozen_browser_returns_in_time(make, server):
    driver = make()
    await driver.navigate(f"{server}/a")
    client = ChromiumClient.instances[-1]
    client.signal(signal.SIGSTOP)
    started = time.monotonic()
    try:
        await driver.aclose()
        assert time.monotonic() - started < _limits.CLEANUP_SECONDS + 0.5
    finally:
        client.signal(signal.SIGCONT)
