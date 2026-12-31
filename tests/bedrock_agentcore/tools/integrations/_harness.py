"""Fakes shared by the browser tools tests: autospecced Playwright objects and a fake BrowserClient."""

import asyncio
import inspect
import threading
from collections import defaultdict
from typing import Any, Callable, Optional
from unittest.mock import create_autospec

import pytest
from playwright.async_api import (
    Browser,
    BrowserContext,
    BrowserType,
    CDPSession,
    Frame,
    Keyboard,
    Locator,
    Page,
    Playwright,
    Request,
    Response,
)
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

from bedrock_agentcore.tools.integrations.playwright import _limits
from bedrock_agentcore.tools.integrations.playwright import browser as browser_module
from bedrock_agentcore.tools.integrations.playwright.browser import PlaywrightBrowser

WAIT = 5.0
FAST_LIMITS = {
    "CANCEL_SECONDS": 0.15,
    "INTERRUPT_SECONDS": 0.15,
    "PROBE_SECONDS": 0.15,
    "CDP_OPEN_SECONDS": 0.15,
    "NETWORKIDLE_SECONDS": 0.15,
    "SELECTOR_SECONDS": 0.15,
    "TITLE_SECONDS": 0.1,
    "CLOSE_SECONDS": 0.3,
    "BODY_SECONDS": 0.15,
    "STOP_WAIT_SECONDS": 0.3,
    "CLEANUP_SECONDS": 0.8,
    "PLAYWRIGHT_STOP_SECONDS": 0.15,
    "LOOP_DRAIN_SECONDS": 0.2,
}

__all__ = ["PlaywrightError", "PlaywrightTimeoutError"]


class Gate:
    """A barrier that code on any event loop can wait at and any thread can open. Waits cap at 5 s."""

    def __init__(self) -> None:
        self.reached = threading.Event()
        self._opened = threading.Event()
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
        self._arrived = threading.Condition()
        self.count = 0

    async def wait(self) -> None:
        """Signal ``reached`` and wait until opened or cancelled (5 s cap)."""
        event = asyncio.Event()
        with self._arrived:
            self.count += 1
            self._waiters.append((asyncio.get_running_loop(), event))
            if self._opened.is_set():
                event.set()
            self._arrived.notify_all()
        self.reached.set()
        await asyncio.wait_for(event.wait(), WAIT)

    def open(self) -> None:
        with self._arrived:
            self._opened.set()
            for loop, event in self._waiters:
                loop.call_soon_threadsafe(event.set)

    def wait_reached(self, count: int = 1) -> None:
        """Block the calling thread until ``count`` waiters arrived (5 s cap)."""
        with self._arrived:
            assert self._arrived.wait_for(lambda: self.count >= count, WAIT), f"gate reached {self.count} times"

    async def reached_async(self, count: int = 1) -> None:
        await asyncio.to_thread(self.wait_reached, count)


class Emitter:
    """A real event emitter: sync handlers run inline, async ones as tasks (like pyee)."""

    def __init__(self) -> None:
        self.handlers: dict[str, list[Callable[..., Any]]] = defaultdict(list)

    def on(self, event: str, handler: Callable[..., Any]) -> None:
        self.handlers[event].append(handler)

    def remove_listener(self, event: str, handler: Callable[..., Any]) -> None:
        self.handlers[event].remove(handler)

    def emit(self, event: str, *args: Any) -> None:
        for handler in list(self.handlers[event]):
            result = handler(*args)
            if inspect.isawaitable(result):
                asyncio.ensure_future(result)

    def count(self) -> int:
        return sum(len(h) for h in self.handlers.values())


def _emitting(mock: Any) -> Emitter:
    emitter = Emitter()
    mock.on.side_effect = emitter.on
    mock.remove_listener.side_effect = emitter.remove_listener
    mock.emitter = emitter
    return emitter


def make_cdp() -> Any:
    cdp = create_autospec(CDPSession, instance=True)
    cdp.send.return_value = {}
    return cdp


def make_response(status: int = 200, content_type: Optional[str] = "text/html", url: str = "") -> Any:
    response = create_autospec(Response, instance=True)
    response.status = status
    response.status_text = "OK"
    response.headers = {"content-type": content_type} if content_type else {}
    response.url = url
    return response


def make_request(url, page=None, method="GET", body=None, content_type=None, redirected_from=None, size=0):
    request = create_autospec(Request, instance=True)
    request.url = url
    request.method = method
    request.resource_type = "xhr"
    request.headers = {"content-type": content_type} if content_type else {}
    request.post_data_buffer = body
    request.redirected_from = redirected_from
    request.failure = None
    frame = create_autospec(Frame, instance=True)
    frame.page = page
    request.frame = frame
    request.sizes.return_value = {"responseBodySize": size}
    return request


def make_page(context: "FakeContext", url: str = "about:blank") -> Any:
    page = create_autospec(Page, instance=True)
    _emitting(page)
    page.url = url
    page.context = context.mock
    page.title.return_value = "Title"
    page.content.return_value = "<html></html>"
    page.screenshot.return_value = b"\x89PNG\r\n\x1a\nfake"
    page.evaluate.return_value = 42
    page.keyboard = create_autospec(Keyboard, instance=True)
    page.locator.side_effect = lambda *_, **__: locator_of(page)
    page.go_back.return_value = None
    page.go_forward.return_value = None

    async def goto(target: str, **_: Any) -> Any:
        page.url = target
        return make_response(url=target)

    async def close(**_: Any) -> None:
        if page in context.pages:
            context.pages.remove(page)
            page.emitter.emit("close", page)

    page.goto.side_effect = goto
    page.close.side_effect = close
    return page


def locator_of(page: Any) -> Any:
    """The page's one Locator fake, created on first use (autospeccing is slow)."""
    if not hasattr(page, "fake_locator"):
        locator = create_autospec(Locator, instance=True)
        locator.first = locator
        locator.inner_text.return_value = "inner text"
        locator.inner_html.return_value = "<b>inner</b>"
        page.fake_locator = locator
    return page.fake_locator


class FakeContext:
    def __init__(self, pages: int = 0) -> None:
        self.mock = create_autospec(BrowserContext, instance=True)
        self.emitter = _emitting(self.mock)
        self.pages: list[Any] = []
        self.mock.pages = self.pages
        self.cdp_sessions: list[Any] = []
        self.new_page_hook: Optional[Callable[[], Any]] = None
        self.cdp_hook: Optional[Callable[[Any], Any]] = None
        for _ in range(pages):
            self.pages.append(make_page(self))
        self.mock.new_page.side_effect = self._new_page
        self.mock.new_cdp_session.side_effect = self._new_cdp_session
        self.mock.cookies.return_value = [{"name": "a", "value": "1"}]

    def popup(self, url: str = "about:blank") -> Any:
        page = make_page(self, url)
        self.pages.append(page)
        self.emitter.emit("page", page)
        return page

    async def _new_page(self, **_: Any) -> Any:
        if self.new_page_hook is not None:
            await self.new_page_hook()
        page = make_page(self)
        self.pages.append(page)
        self.emitter.emit("page", page)  # fires before new_page() returns, with the same object
        return page

    async def _new_cdp_session(self, page: Any) -> Any:
        if self.cdp_hook is not None:
            await self.cdp_hook(page)
        cdp = make_cdp()
        cdp.page = page
        self.cdp_sessions.append(cdp)
        return cdp


class FakeBrowser:
    def __init__(self, env: "FakeEnv") -> None:
        self.mock = create_autospec(Browser, instance=True)
        self.context = FakeContext(pages=env.initial_pages)
        self.mock.contexts = [self.context.mock] if env.with_context else []
        self.connected = True
        self.mock.is_connected.side_effect = lambda: self.connected
        self.probe = make_cdp()
        self.probe_hook: Optional[Callable[[], Any]] = None
        self.mock.new_browser_cdp_session.side_effect = self._probe
        self.mock.close.side_effect = self._close
        self.close_hook: Optional[Callable[[], Any]] = None
        self.closed = 0

    async def _probe(self) -> Any:
        if self.probe_hook is not None:
            await self.probe_hook()
        return self.probe

    async def _close(self, **_: Any) -> None:
        self.closed += 1
        if self.close_hook is not None:
            await self.close_hook()
        self.connected = False


class FakeClient:
    """Stands in for ``BrowserClient``; records the threads its methods run on."""

    def __init__(self, env: "FakeEnv", region: str, integration_source: Optional[str] = None) -> None:
        self.env = env
        self.region = region
        self.integration_source = integration_source
        self.start_kwargs: Optional[dict[str, Any]] = None
        self.threads: dict[str, threading.Thread] = {"init": threading.current_thread()}
        self.session_id: Optional[str] = None
        env.clients.append(self)

    def start(self, **kwargs: Any) -> str:
        self.threads["start"] = threading.current_thread()
        self.start_kwargs = kwargs
        if self.env.start_hook is not None:
            self.env.start_hook(self)
        self.session_id = f"session-{len(self.env.clients)}"
        return self.session_id

    def generate_ws_headers(self) -> tuple[str, dict[str, str]]:
        self.threads["headers"] = threading.current_thread()
        return f"wss://example/{self.session_id}", {"Authorization": "secret-sigv4"}

    @property
    def stops(self) -> int:
        return self.env.stopped.count(self)

    def stop(self) -> bool:
        self.threads["stop"] = threading.current_thread()
        if self.env.stop_hook is not None:
            self.env.stop_hook(self)
        with self.env.stop_condition:
            self.env.stopped.append(self)
            self.env.stop_condition.notify_all()
        return True


class FakeEnv:
    def __init__(self) -> None:
        self.clients: list[FakeClient] = []
        self.stopped: list[FakeClient] = []
        self.stop_condition = threading.Condition()
        self.browsers: list[FakeBrowser] = []
        self.initial_pages = 0
        self.with_context = True
        self.start_hook: Optional[Callable[[FakeClient], Any]] = None
        self.stop_hook: Optional[Callable[[FakeClient], Any]] = None
        self.connect_hook: Optional[Callable[[], Any]] = None
        self.playwright = create_autospec(Playwright, instance=True)
        self.playwright.chromium = create_autospec(BrowserType, instance=True)
        self.playwright.chromium.connect_over_cdp.side_effect = self._connect
        self.playwright_starts = 0
        self.playwright_threads: list[threading.Thread] = []

    def client_factory(self, region: str, integration_source: Optional[str] = None) -> FakeClient:
        return FakeClient(self, region, integration_source)

    async def start_playwright(self) -> Any:
        self.playwright_starts += 1
        return self.playwright

    async def _connect(self, url: str, headers: Optional[dict[str, str]] = None, **_: Any) -> Any:
        self.playwright_threads.append(threading.current_thread())
        if self.connect_hook is not None:
            await self.connect_hook()
        browser = FakeBrowser(self)
        self.browsers.append(browser)
        return browser.mock

    def wait_stops(self, count: int = 1) -> None:
        """Block until ``count`` stop() calls returned (5 s cap)."""
        with self.stop_condition:
            assert self.stop_condition.wait_for(lambda: len(self.stopped) >= count, WAIT), self.stopped

    async def stops_async(self, count: int = 1) -> None:
        await asyncio.to_thread(self.wait_stops, count)

    @property
    def browser(self) -> FakeBrowser:
        return self.browsers[-1]

    @property
    def page(self) -> Any:
        return self.browser.context.pages[0]


def short(driver: PlaywrightBrowser, seconds: Optional[float]) -> None:
    """Change the action limit after setup, so slow fakes during setup don't hit it."""
    driver._core.action_timeout = seconds


async def settle(driver: PlaywrightBrowser) -> None:
    """Wait (on the loop thread) for every session's network body reads to finish."""

    async def drain() -> None:
        for session in list(driver._core.registry.values()):
            tasks = set(session.network._tasks)
            if tasks:
                await asyncio.wait(tasks, timeout=WAIT)

    await asyncio.to_thread(run_on, driver, drain)


def run_on(driver: PlaywrightBrowser, fn: Callable[[], Any]) -> Any:
    """Run ``fn`` on the driver's loop thread and return its result."""
    loop = driver._core.thread.loop()
    done: Any = asyncio.run_coroutine_threadsafe(_call(fn), loop)
    return done.result(WAIT)


async def _call(fn: Callable[[], Any]) -> Any:
    result = fn()
    return await result if inspect.isawaitable(result) else result


@pytest.fixture
def limits(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in FAST_LIMITS.items():
        monkeypatch.setattr(_limits, name, value)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, limits: None) -> FakeEnv:
    env = FakeEnv()
    monkeypatch.setattr(browser_module, "BrowserClient", env.client_factory)
    monkeypatch.setattr(browser_module, "start_playwright", env.start_playwright)
    return env


@pytest.fixture
def driver(fake: FakeEnv, tmp_path: Any) -> Any:
    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path / "shots", action_timeout_seconds=1)
    yield driver
    driver.close()
