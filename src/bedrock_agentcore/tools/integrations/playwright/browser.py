"""Playwright driver for AgentCore Browser sessions."""

import asyncio
import concurrent.futures
import importlib.util
import os
import re
import secrets
import threading
import time
import weakref
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Optional, Union

import boto3

from bedrock_agentcore.tools.browser_client import BrowserClient

from . import _limits
from ._clients import ClientTracker, TrackedClient
from ._loop import LoopThread
from ._session import Session, Tab
from ._util import CLOSED, INSTALL_HINT, background, best_effort, bounded, consume, logger, names, serialised, truncate

if TYPE_CHECKING:
    from playwright.async_api import Page, Playwright

DEFAULT_SESSION = "default"
START_OPTIONS = (
    "viewport",
    "proxy_configuration",
    "extensions",
    "profile_configuration",
    "enterprise_policies",
    "certificates",
)
_SESSION_NAME = re.compile(r"[a-z0-9-]{10,36}")
_SCREENSHOT_TYPES = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg"}
_SCREENSHOT_PATH_ERROR = "path must be relative, end in .png, .jpg or .jpeg, and stay inside the screenshot directory."
_NAVIGATION_ERRORS = (
    (
        "ERR_NAME_NOT_RESOLVED",
        "Could not resolve domain '{}'. The website might not exist or a network connectivity issue.",
    ),
    ("ERR_CONNECTION_REFUSED", "Connection refused for '{}'. The server might be down or blocking requests."),
    ("ERR_CONNECTION_TIMED_OUT", "Connection timed out for '{}'. The server might be slow or unreachable."),
    (
        "ERR_SSL_PROTOCOL_ERROR",
        "SSL/TLS error when connecting to '{}'. The site might have an invalid or expired certificate.",
    ),
    ("ERR_CERT_", "Certificate error when connecting to '{}'. The site's security certificate might be invalid."),
)
_GET_TEXT = """(limit) => {
  const body = document.body;
  const text = (body ? body.innerText : document.documentElement.textContent) || "";
  if (limit === null) return [text, 0];
  let end = 0, kept = 0;
  while (end < text.length && kept < limit) { end += text.codePointAt(end) > 0xffff ? 2 : 1; kept++; }
  let removed = 0;
  for (let i = end; i < text.length; removed++) i += text.codePointAt(i) > 0xffff ? 2 : 1;
  return [text.slice(0, end), removed];
}"""

Action = Callable[[Session], Awaitable[Any]]


async def start_playwright() -> "Playwright":
    """Start Playwright; the one place tests swap in a fake."""
    from playwright.async_api import async_playwright

    return await async_playwright().start()


# ---------------------------------------------------------------------------- validation


def _positive_int(name: str, value: Any, unit: str = " (milliseconds)") -> None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
        raise ValueError(f"{name} must be a positive integer{unit}.")


def _text(name: str, value: Any, required: bool = True) -> None:
    if (value is not None or required) and (not isinstance(value, str) or not value):
        raise ValueError(f"{name} must be a non-empty string.")


def _flag(name: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false.")


def _session_name(name: Any) -> str:
    if name is None or name == DEFAULT_SESSION:
        return DEFAULT_SESSION
    if not isinstance(name, str) or not _SESSION_NAME.fullmatch(name):
        raise ValueError("session_name must be 10-36 characters of lowercase letters, digits and hyphens.")
    return name


def _any_session_name(name: Any) -> str:
    if name is None:
        return DEFAULT_SESSION
    _text("session_name", name)
    return str(name)


def _check_options(
    region: Optional[str],
    session_timeout_seconds: Any,
    start_options: Optional[dict[str, Any]],
    max_content_chars: Any,
    action_timeout_seconds: Any,
) -> str:
    region = region or boto3.Session().region_name
    if not region:
        raise ValueError("region must be given or configured for boto3.")
    if start_options is not None and not isinstance(start_options, dict):
        raise ValueError("start_options must be a dict.")
    unknown = sorted(set(start_options or ()) - set(START_OPTIONS))
    if unknown:
        raise ValueError(f"start_options may only contain {', '.join(START_OPTIONS)}; got {', '.join(unknown)}.")
    _positive_int("session_timeout_seconds", session_timeout_seconds, "")
    if session_timeout_seconds is None:
        raise ValueError("session_timeout_seconds must be a positive integer.")
    _positive_int("max_content_chars", max_content_chars, " or None")
    if action_timeout_seconds is not None and (
        isinstance(action_timeout_seconds, bool)
        or not isinstance(action_timeout_seconds, (int, float))
        or not action_timeout_seconds > 0
    ):
        raise ValueError("action_timeout_seconds must be a positive number or None.")
    return region


def _screenshot_target(directory: Path, path: Optional[str]) -> Path:
    if path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        return directory / f"screenshot_{stamp}_{secrets.token_hex(4)}.png"
    if (
        not isinstance(path, str)
        or not path
        or os.path.isabs(path)
        or ".." in Path(path).parts
        or Path(path).suffix.lower() not in _SCREENSHOT_TYPES
    ):
        raise ValueError(_SCREENSHOT_PATH_ERROR)
    target = directory / path
    _inside(directory, target)
    return target


def _inside(directory: Path, target: Path) -> None:
    if not target.resolve().is_relative_to(directory.resolve()):
        raise ValueError(_SCREENSHOT_PATH_ERROR)


def _write_file(directory: Path, target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    _inside(directory, target)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


def _navigation_error(url: str, error: Exception) -> Exception:
    text = str(error)
    for code, message in _NAVIGATION_ERRORS:
        if code in text:
            return RuntimeError(message.format(url))
    return error


# ---------------------------------------------------------------------------- core


class _Core:
    """Everything the driver owns. Holds no reference to the driver, so the driver can be collected."""

    def __init__(
        self,
        region: str,
        identifier: str,
        session_timeout_seconds: int,
        start_options: dict[str, Any],
        max_content_chars: Optional[int],
        screenshot_dir: Path,
        action_timeout_seconds: Optional[float],
    ) -> None:
        self.region = region
        self.identifier = identifier
        self.session_timeout_seconds = session_timeout_seconds
        self.start_options = start_options
        self.max_chars = max_content_chars
        self.screenshot_dir = screenshot_dir
        self.action_timeout = action_timeout_seconds
        self.thread = LoopThread()
        self.clients = ClientTracker()
        self.registry: dict[str, Session] = {}
        self.registry_lock = threading.Lock()
        self.closed = False
        self._submit_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._close_started = False
        self._close_done = threading.Event()
        self._futures: set[concurrent.futures.Future[Any]] = set()
        self._turns: dict[str, asyncio.Lock] = {}
        self._calls: set[asyncio.Task[Any]] = set()
        self._background: set[asyncio.Future[Any]] = set()
        self._ended: dict[str, str] = {}  # named session -> "closed" / "dropped", until init_browser_session
        self._playwright: Optional["asyncio.Future[Playwright]"] = None

    # ------------------------------------------------------------------ calls

    def call(
        self, tool: str, name: str, action: Action, *, mode: str = "action", limited: bool = True
    ) -> "asyncio.Future[Any]":
        """Submit a call to the loop now (before the caller's first await) and return a future for it."""
        with self._submit_lock:
            if self.closed:
                raise RuntimeError(CLOSED)
            future = asyncio.run_coroutine_threadsafe(self._run(tool, name, action, mode, limited), self.thread.loop())
            self._futures.add(future)
        future.add_done_callback(self._futures.discard)
        return asyncio.wrap_future(future)

    async def _run(self, tool: str, name: str, action: Action, mode: str, limited: bool) -> Any:
        task = asyncio.current_task()
        assert task is not None  # nosec B101
        self._calls.add(task)
        try:
            if self.closed:
                raise RuntimeError(CLOSED)
            turn = self._turns.setdefault(name, asyncio.Lock())
            async with turn:
                return await self._in_turn(tool, name, action, mode, limited)
        except asyncio.CancelledError:
            if self.closed:
                raise RuntimeError(CLOSED) from None
            raise
        finally:
            self._calls.discard(task)

    async def _in_turn(self, tool: str, name: str, action: Action, mode: str, limited: bool) -> Any:
        if self.closed:
            raise RuntimeError(CLOSED)
        session = self.registry.get(name)
        if mode == "close":
            if session is not None:
                self._record(name, "closed")
            return await action(session)  # type: ignore[arg-type]
        if session is not None and not session.browser.is_connected():
            raise self._drop(session)
        if mode == "init":
            if session is not None:
                raise RuntimeError(f"Session '{name}' already exists.")
            result = await action(session)  # type: ignore[arg-type]
            self._ended.pop(name, None)
            return result
        if session is None:
            if name in self._ended:
                raise self._ended_error(name, self._ended[name])
            if name != DEFAULT_SESSION:
                raise RuntimeError(
                    f"Session '{name}' not found. Open sessions: {names(self.registry)}. "
                    "Create it with init_browser_session."
                )
            session = await self.create(DEFAULT_SESSION, "Default session")
        if not limited:
            try:
                return await action(session)
            except Exception:
                if not session.browser.is_connected():
                    raise self._drop(session) from None
                raise
        return await self._limited(tool, session, action)

    async def _limited(self, tool: str, session: Session, action: Action) -> Any:
        task = asyncio.ensure_future(action(session))
        try:
            done, _ = await asyncio.wait({task}, timeout=self.action_timeout)
        except asyncio.CancelledError:
            await self._interrupt_cancelled(session, task)
            raise
        if done:
            try:
                return task.result()
            except Exception:
                if not session.browser.is_connected():
                    raise self._drop(session) from None
                raise
        try:
            responsive = await self._interrupt(session, task)
        except asyncio.CancelledError:
            await self._interrupt_cancelled(session, task)
            raise
        if not responsive or not session.browser.is_connected():
            raise self._drop(session)
        suffix = getattr(action, "timeout_suffix", lambda: "")()
        raise RuntimeError(
            f"{tool} timed out after {self.action_timeout:g} s; the page may be unresponsive. "
            f"Try close_tab or close_browser_session.{suffix}"
        )

    async def _interrupt_cancelled(self, session: Session, task: "asyncio.Future[Any]") -> None:
        """The caller went away mid-action: still run the interrupt steps; a failed probe drops the session."""
        if self.closed:
            task.cancel()
            task.add_done_callback(consume)
        elif not await self._interrupt(session, task) or not session.browser.is_connected():
            self._drop(session)

    async def _interrupt(self, session: Session, task: "asyncio.Future[Any]") -> bool:
        """§4.4 steps 1-3; False if the probe found the connection dead."""
        task.cancel()
        task.add_done_callback(consume)
        await asyncio.wait({task}, timeout=_limits.CANCEL_SECONDS)
        if await session.interrupt():
            return True
        return await session.responsive()

    def _drop(self, session: Session) -> RuntimeError:
        """Remove a session whose connection dropped, close it in the background, and return its error."""
        self._unregister(session)
        self._record(session.name, "dropped")
        background(self._background, self.close_session(session))
        return self._ended_error(session.name, "dropped")

    def _record(self, name: str, reason: str) -> None:
        """Remember why a named session ended (§4.2); only ever called on the session's turn."""
        if name != DEFAULT_SESSION:
            self._ended[name] = reason

    @staticmethod
    def _ended_error(name: str, reason: str) -> RuntimeError:
        if reason == "closed":
            return RuntimeError(f"Session '{name}' was closed.")
        if name == DEFAULT_SESSION:
            return RuntimeError(
                "Session 'default' lost its connection to the browser and was closed. "
                "The next call starts a new default session."
            )
        return RuntimeError(
            f"Session '{name}' lost its connection to the browser and was closed. "
            "Create a new session with init_browser_session."
        )

    def _unregister(self, session: Session) -> None:
        with self.registry_lock:
            if self.registry.get(session.name) is session:
                del self.registry[session.name]

    # ------------------------------------------------------------------ sessions

    async def _start_playwright(self) -> "Playwright":
        if self._playwright is None:  # one task, shielded so a cancelled caller can't orphan the driver process
            self._playwright = asyncio.ensure_future(start_playwright())
            self._playwright.add_done_callback(self._forget_failed_start)
        return await asyncio.shield(self._playwright)

    def _forget_failed_start(self, task: "asyncio.Future[Playwright]") -> None:
        if (task.cancelled() or task.exception() is not None) and self._playwright is task:
            self._playwright = None  # the next call starts it again

    async def create(self, name: str, description: str) -> Session:
        """Create and register a session (§4.2)."""
        playwright = await self._start_playwright()
        client = await asyncio.to_thread(BrowserClient, self.region, integration_source="strands")
        tracked = TrackedClient(client, self.clients)
        try:
            await asyncio.to_thread(
                tracked.start,
                identifier=self.identifier,
                name=name,
                session_timeout_seconds=self.session_timeout_seconds,
                **self.start_options,
            )
        except BaseException:
            tracked.stop()
            raise
        browser = None
        try:
            url, headers = await asyncio.to_thread(client.generate_ws_headers)
            browser = await playwright.chromium.connect_over_cdp(url, headers=headers)
            session = Session(name, description, tracked, browser, self.max_chars)
            await session.attach()
            if self.closed:
                raise RuntimeError(CLOSED)
        except BaseException:
            try:
                if browser is not None and browser.is_connected():
                    await best_effort("close the browser", browser.close(), _limits.CLOSE_SECONDS)
            finally:
                tracked.stop()
            raise
        with self.registry_lock:
            self.registry[name] = session
        return session

    async def close_session(self, session: Session) -> None:
        """Unregister, close the browser (5 s), then stop the client; each step best-effort."""
        self._unregister(session)
        session.discard()
        try:
            await best_effort("close the browser", session.browser.close(), _limits.CLOSE_SECONDS)
        finally:
            session.client.stop()

    # ------------------------------------------------------------------ cleanup

    def close(self) -> None:
        """Close everything within 10 s. Idempotent; a concurrent second call waits for the first."""
        with self._close_lock:
            first, self._close_started = not self._close_started, True
        if not first:
            if not self.thread.on_thread():
                self._close_done.wait(_limits.CLEANUP_SECONDS)
            return
        with self._submit_lock:
            self.closed = True
        if not self.thread.started:
            self._close_done.set()
        elif self.thread.on_thread():  # e.g. the finalizer ran on the loop thread
            threading.Thread(target=self._close_now, name="bedrock-agentcore-browser-close", daemon=True).start()
        else:
            self._close_now()

    def _close_now(self) -> None:
        try:
            self._cleanup()
        finally:
            self._close_done.set()

    def _cleanup(self) -> None:
        deadline = time.monotonic() + _limits.CLEANUP_SECONDS

        def left() -> float:
            return max(deadline - time.monotonic(), 0)

        events: list[threading.Event] = []
        try:
            shutdown = asyncio.run_coroutine_threadsafe(self._shutdown(deadline), self.thread.loop())
            shutdown.result(timeout=left())
        except Exception as e:
            logger.warning("Browser cleanup did not finish: %s", type(e).__name__)
        events = self.clients.stop_all()
        for event in events:
            event.wait(left())
        self.thread.stop(left())
        for future in list(self._futures):
            if not future.done():
                try:
                    future.set_exception(RuntimeError(CLOSED))
                except concurrent.futures.InvalidStateError:
                    pass

    async def _shutdown(self, deadline: float) -> None:
        def budget(step: float) -> float:
            """``step``, but leave time to stop Playwright before ``deadline``."""
            return max(min(step, deadline - time.monotonic() - _limits.PLAYWRIGHT_STOP_SECONDS), 0)

        calls = [task for task in self._calls if task is not asyncio.current_task()]
        for task in calls:
            task.cancel()
        if calls:
            await asyncio.wait(calls, timeout=budget(_limits.CANCEL_SECONDS))
        with self.registry_lock:
            sessions, self.registry = list(self.registry.values()), {}
        for session in sessions:
            session.discard()
        closes = [
            asyncio.ensure_future(best_effort("close the browser", s.browser.close(), _limits.CLOSE_SECONDS))
            for s in sessions
        ]
        if closes:
            await asyncio.wait(closes, timeout=budget(_limits.CLOSE_SECONDS))
        self.clients.stop_all()
        for job in list(self._background):
            job.cancel()
        starting = self._playwright
        if starting is not None:
            started = time.monotonic()
            await asyncio.wait({starting}, timeout=_limits.PLAYWRIGHT_STOP_SECONDS)
            if starting.done() and not starting.cancelled() and starting.exception() is None:
                left = _limits.PLAYWRIGHT_STOP_SECONDS - (time.monotonic() - started)
                await best_effort("stop Playwright", starting.result().stop(), max(left, 0.1))

    @staticmethod
    def finalize(core: "_Core") -> None:
        """Run by ``weakref.finalize`` when the driver is collected or at exit without ``close()``."""
        if core.closed or not core.thread.started:
            return
        logger.warning("PlaywrightBrowser was not closed; closing its browser sessions now.")
        core.close()

    # ------------------------------------------------------------------ actions

    async def settle(self, page: "Page") -> bool:
        try:
            await page.wait_for_load_state("networkidle", timeout=_limits.NETWORKIDLE_SECONDS * 1000)
            return True
        except Exception:
            return False

    async def goto(self, page: "Page", url: str) -> dict[str, Any]:
        try:
            response = await page.goto(url)
        except Exception as e:
            raise _navigation_error(url, e) from None
        settled = await self.settle(page)
        return {
            "url": page.url,
            "title": await page.title(),
            "status": response.status if response is not None else None,
            "settled": settled,
        }

    async def navigate(self, session: Session, url: str) -> dict[str, Any]:
        page = (await session.page_tab()).page
        return {"message": f"Navigated to {url}", **await self.goto(page, url)}

    async def history(self, session: Session, forward: bool) -> dict[str, Any]:
        page = (await session.page_tab()).page
        await (page.go_forward if forward else page.go_back)(wait_until="commit")
        settled = await self.settle(page)
        return {"message": "Navigated forward" if forward else "Navigated back", "url": page.url, "settled": settled}

    async def refresh(self, session: Session) -> dict[str, Any]:
        page = (await session.page_tab()).page
        await page.reload()
        return {"message": "Page refreshed", "url": page.url, "settled": await self.settle(page)}

    async def click(self, session: Session, selector: str, timeout: Optional[int]) -> dict[str, Any]:
        page = (await session.page_tab()).page
        limit: dict[str, Any] = {} if timeout is None else {"timeout": timeout}
        await page.click(selector, **limit)
        return {"message": f"Clicked element: {selector}"}

    async def type(
        self, session: Session, selector: str, text: str, clear: bool, delay: Optional[int], timeout: Optional[int]
    ) -> dict[str, Any]:
        locator = (await session.page_tab()).page.locator(selector).first
        limit: dict[str, Any] = {} if timeout is None else {"timeout": timeout}
        pace: dict[str, Any] = {} if delay is None else {"delay": delay}
        if clear and delay is None:
            await locator.fill(text, **limit)
        else:
            if clear:
                await locator.fill("", **limit)
            await locator.press_sequentially(text, **pace, **limit)
        return {"message": f"Typed text into {selector}"}

    async def press_key(self, session: Session, key: str) -> dict[str, Any]:
        await (await session.page_tab()).page.keyboard.press(key)
        return {"message": f"Pressed key: {key}"}

    async def _inner(self, page: "Page", selector: str, html: bool) -> str:
        from playwright.async_api import TimeoutError as PlaywrightTimeout

        locator = page.locator(selector).first
        try:
            read = locator.inner_html if html else locator.inner_text
            return await read(timeout=_limits.SELECTOR_SECONDS * 1000)
        except PlaywrightTimeout:
            raise RuntimeError(
                f"Element with selector '{selector}' not found on the page. Please verify the selector is correct."
            ) from None

    async def get_text(self, session: Session, selector: Optional[str]) -> dict[str, Any]:
        page = (await session.page_tab()).page
        if selector is not None:
            text, truncated = truncate(await self._inner(page, selector, html=False), self.max_chars)
            return {"text": text, "truncated": truncated}
        text, removed = await page.evaluate(_GET_TEXT, self.max_chars)
        if removed:
            return {"text": f"{text}... [truncated {removed} chars]", "truncated": True}
        return {"text": text, "truncated": False}

    async def get_html(self, session: Session, selector: Optional[str]) -> dict[str, Any]:
        page = (await session.page_tab()).page
        html = await (page.content() if selector is None else self._inner(page, selector, html=True))
        html, truncated = truncate(html, self.max_chars)
        return {"html": html, "truncated": truncated}

    async def screenshot(self, session: Session, path: Optional[str], full_page: bool) -> dict[str, Any]:
        page = (await session.page_tab()).page
        target = _screenshot_target(self.screenshot_dir, path)
        data = await page.screenshot(type=_SCREENSHOT_TYPES[target.suffix.lower()], full_page=full_page)  # type: ignore[arg-type]
        await asyncio.to_thread(_write_file, self.screenshot_dir, target, data)
        absolute = str(target.absolute())
        return {"message": f"Screenshot saved as {absolute}", "path": absolute}

    async def evaluate(self, session: Session, script: str, arg: Any) -> dict[str, Any]:
        page = (await session.page_tab()).page
        wrapped = False
        try:
            value = await (page.evaluate(script) if arg is None else page.evaluate(script, arg))
        except Exception as e:
            if "Illegal return statement" not in str(e):
                raise
            value = await page.evaluate("(function() {\n" + script + "\n})()")
            wrapped = True
        result = serialised(value, self.max_chars)
        if wrapped:
            result["wrapped"] = True
        return result

    async def new_tab(
        self, session: Session, tab_id: Optional[str], url: Optional[str], opened: list[str]
    ) -> dict[str, Any]:
        if tab_id is not None:
            session.check_new_id(tab_id)
        previous = session.active
        tab = await session.open_tab(tab_id)
        opened.append(tab.id)
        payload: dict[str, Any] = {"tab_id": tab.id, "message": f"Created tab {tab.id} and made it active"}
        if url is not None:
            try:
                payload.update(await self.goto(tab.page, url))
            except Exception:
                await best_effort("close a tab", tab.page.close(), _limits.CLOSE_SECONDS)
                session.forget(tab)
                if previous in session.tabs:
                    session.active = previous
                raise
        return payload

    async def switch_tab(self, session: Session, tab_id: str) -> dict[str, Any]:
        tab = session.tab(tab_id)
        session.active = tab.id
        try:
            await tab.page.bring_to_front()
        except Exception as e:
            logger.warning("Failed to bring a tab to front: %s", type(e).__name__)
        return {"tab_id": tab.id, "url": tab.page.url}

    async def close_tab(self, session: Session, tab_id: Optional[str]) -> dict[str, Any]:
        tab = session.tab(tab_id)
        if len(session.tabs) == 1 and not tab.crashed:
            raise RuntimeError(f"Cannot close the last tab '{tab.id}'. Use close_browser_session.")
        try:
            await bounded(tab.page.close(), _limits.CLOSE_SECONDS)
        except TimeoutError:
            raise RuntimeError(
                "close_tab timed out; the page may be unresponsive. Try close_browser_session."
            ) from None
        session.forget(tab)
        return {"closed_tab_id": tab.id, "active_tab_id": session.active}

    async def list_tabs(self, session: Session) -> dict[str, Any]:
        tabs = sorted(session.tabs.values(), key=lambda t: t.seq)
        titles = await asyncio.gather(*(self._title(tab) for tab in tabs))
        out = {}
        for tab, (title, error) in zip(tabs, titles, strict=True):
            entry: dict[str, Any] = {"url": tab.page.url, "active": tab.id == session.active}
            if error:
                entry["error"] = error
            else:
                entry["title"] = title
            out[tab.id] = entry
        return {"tabs": out}

    @staticmethod
    async def _title(tab: Tab) -> tuple[Optional[str], Optional[str]]:
        if tab.crashed:
            return None, "tab crashed"
        try:
            return await bounded(tab.page.title(), _limits.TITLE_SECONDS), None
        except TimeoutError:
            return None, "tab is unresponsive"
        except Exception as e:
            return None, f"tab failed: {type(e).__name__}"

    async def get_cookies(self, session: Session, urls: Optional[list[str]]) -> dict[str, Any]:
        cookies = await (session.context.cookies(urls) if urls else session.context.cookies())
        return {"cookies": cookies}

    async def set_cookies(self, session: Session, cookies: list[dict[str, Any]]) -> dict[str, Any]:
        await session.context.add_cookies(cookies)  # type: ignore[arg-type]
        return {"message": f"Set {len(cookies)} cookie(s)"}

    async def network_intercept(
        self, session: Session, action: str, pattern: Optional[str], capture_bodies: bool
    ) -> dict[str, Any]:
        if action == "start":
            return session.network.start(pattern, capture_bodies)
        if action == "read":
            return session.network.read(pattern)
        return session.network.stop(pattern)

    async def execute_cdp(self, session: Session, method: str, params: Optional[dict[str, Any]]) -> dict[str, Any]:
        page = (await session.page_tab()).page
        cdp = await session.context.new_cdp_session(page)

        def detach() -> Awaitable[bool]:
            return best_effort("detach a CDP session", cdp.detach(), _limits.CLOSE_SECONDS)

        try:
            result = await cdp.send(method, params or {})
        except asyncio.CancelledError:  # a busy page may not answer; don't spend the cancel wait on it
            session.later(detach())
            raise
        except Exception:
            await detach()
            raise
        await detach()
        return serialised(result, self.max_chars)


# ---------------------------------------------------------------------------- driver


class PlaywrightBrowser:
    """Drives AgentCore Browser sessions with Playwright over CDP.

    Every Playwright object lives on one daemon event loop thread, so methods can be awaited from any
    event loop. Methods return the payload dict and raise ``ValueError`` (bad arguments) or
    ``RuntimeError``. Call :meth:`close` (or use it as a context manager) to stop the AgentCore sessions.
    """

    def __init__(
        self,
        region: Optional[str] = None,
        *,
        identifier: str = "aws.browser.v1",
        session_timeout_seconds: int = 3600,
        start_options: Optional[dict[str, Any]] = None,
        max_content_chars: Optional[int] = 20_000,
        screenshot_dir: Union[str, "os.PathLike[str]"] = "screenshots",
        action_timeout_seconds: Optional[float] = 120,
    ) -> None:
        """Validate the options; nothing starts until the first call.

        Args:
            region: AWS region; defaults to ``boto3.Session().region_name``.
            identifier: Browser identifier passed to ``BrowserClient.start``.
            session_timeout_seconds: AgentCore session timeout.
            start_options: Extra ``BrowserClient.start`` arguments: ``viewport``, ``proxy_configuration``,
                ``extensions``, ``profile_configuration``, ``enterprise_policies``, ``certificates``.
            max_content_chars: Truncation limit for returned text; ``None`` for no limit.
            screenshot_dir: Where screenshots are written; resolved to an absolute path now.
            action_timeout_seconds: Time limit for each browser action; ``None`` for no limit.
        """
        region = _check_options(
            region, session_timeout_seconds, start_options, max_content_chars, action_timeout_seconds
        )
        if importlib.util.find_spec("playwright") is None:
            raise ImportError(f"playwright is not installed. Run: {INSTALL_HINT}")
        self._core = _Core(
            region,
            identifier,
            session_timeout_seconds,
            dict(start_options or {}),
            max_content_chars,
            Path(screenshot_dir).absolute(),
            action_timeout_seconds,
        )
        self._finalizer = weakref.finalize(self, _Core.finalize, self._core)

    # ------------------------------------------------------------------ lifecycle

    async def start_session(self, session_name: Optional[str] = None, description: str = "Default session") -> None:
        """Create a session; ``None`` means the default session. Raises ``ValueError`` if it exists."""
        name = _session_name(session_name)
        _text("description", description)
        core = self._core

        async def create(_: Optional[Session]) -> None:
            await core.create(name, description)

        try:
            await core.call("start_session", name, create, mode="init")
        except RuntimeError as e:
            if str(e) == f"Session '{name}' already exists.":
                raise ValueError(str(e)) from None
            raise

    async def stop_session(self, session_name: Optional[str] = None) -> None:
        """Close a session and stop its AgentCore session, as ``close_browser_session`` does."""
        await self.close_browser_session(session_name=session_name)

    def close(self) -> None:
        """Close every session, stop Playwright and the loop thread; returns within 10 s. Idempotent."""
        self._core.close()
        self._finalizer.detach()

    async def aclose(self) -> None:
        """Async :meth:`close`; doesn't block the caller's event loop."""
        await asyncio.to_thread(self.close)

    def __enter__(self) -> "PlaywrightBrowser":
        """Return the driver."""
        return self

    def __exit__(self, *exc: Any) -> None:
        """Close the driver."""
        self.close()

    async def __aenter__(self) -> "PlaywrightBrowser":
        """Return the driver."""
        return self

    async def __aexit__(self, *exc: Any) -> None:
        """Close the driver."""
        await self.aclose()

    def _call(
        self, tool: str, session_name: Optional[str], action: Action, limited: bool = True
    ) -> "asyncio.Future[dict[str, Any]]":
        return self._core.call(tool, _any_session_name(session_name), action, limited=limited)

    # ------------------------------------------------------------------ session tools

    async def init_browser_session(self, description: str, *, session_name: str) -> dict[str, Any]:
        """Create a named session."""
        name = _session_name(session_name)
        if name == DEFAULT_SESSION:
            raise ValueError("session_name must be 10-36 characters of lowercase letters, digits and hyphens.")
        _text("description", description)
        core = self._core

        async def create(_: Optional[Session]) -> dict[str, Any]:
            await core.create(name, description)
            return {"session_name": name, "description": description}

        result: dict[str, Any] = await core.call("init_browser_session", name, create, mode="init")
        return result

    async def list_browser_sessions(self) -> dict[str, Any]:
        """List the open sessions."""
        core = self._core
        if core.closed:
            raise RuntimeError(CLOSED)
        with core.registry_lock:
            sessions = [
                {
                    "session_name": s.name,
                    "description": s.description,
                    "tab_count": len(s.tabs),
                    "active_tab_id": s.active,
                }
                for s in core.registry.values()
            ]
        return {"sessions": sessions, "total_sessions": len(sessions)}

    async def close_browser_session(self, *, session_name: Optional[str] = None) -> dict[str, Any]:
        """Close a session and stop its AgentCore session; succeeds if it doesn't exist."""
        name = _any_session_name(session_name)
        core = self._core

        async def close(session: Optional[Session]) -> dict[str, Any]:
            if session is not None:
                await core.close_session(session)
                await session.client.stopped(_limits.STOP_WAIT_SECONDS)
            return {"message": f"Closed session {name}"}

        result: dict[str, Any] = await core.call("close_browser_session", name, close, mode="close")
        return result

    # ------------------------------------------------------------------ page tools

    async def navigate(self, url: str, *, session_name: Optional[str] = None) -> dict[str, Any]:
        """Open ``url`` in the active tab."""
        _text("url", url)
        core = self._core
        return await self._call("navigate", session_name, lambda s: core.navigate(s, url))

    async def back(self, *, session_name: Optional[str] = None) -> dict[str, Any]:
        """Go back in history."""
        core = self._core
        return await self._call("back", session_name, lambda s: core.history(s, forward=False))

    async def forward(self, *, session_name: Optional[str] = None) -> dict[str, Any]:
        """Go forward in history."""
        core = self._core
        return await self._call("forward", session_name, lambda s: core.history(s, forward=True))

    async def refresh(self, *, session_name: Optional[str] = None) -> dict[str, Any]:
        """Reload the page."""
        core = self._core
        return await self._call("refresh", session_name, core.refresh)

    async def click(
        self, selector: str, timeout: Optional[int] = None, *, session_name: Optional[str] = None
    ) -> dict[str, Any]:
        """Click the element matching ``selector``."""
        _text("selector", selector)
        _positive_int("timeout", timeout)
        core = self._core
        return await self._call("click", session_name, lambda s: core.click(s, selector, timeout))

    async def type(
        self,
        selector: str,
        text: str,
        clear: bool = True,
        delay: Optional[int] = None,
        timeout: Optional[int] = None,
        *,
        session_name: Optional[str] = None,
    ) -> dict[str, Any]:
        """Type ``text`` into the element matching ``selector``."""
        _text("selector", selector)
        if not isinstance(text, str):
            raise ValueError("text must be a string.")
        _flag("clear", clear)
        _positive_int("delay", delay)
        _positive_int("timeout", timeout)
        core = self._core
        return await self._call("type", session_name, lambda s: core.type(s, selector, text, clear, delay, timeout))

    async def press_key(self, key: str, *, session_name: Optional[str] = None) -> dict[str, Any]:
        """Press a keyboard key."""
        _text("key", key)
        core = self._core
        return await self._call("press_key", session_name, lambda s: core.press_key(s, key))

    async def get_text(self, selector: Optional[str] = None, *, session_name: Optional[str] = None) -> dict[str, Any]:
        """Text of an element, or of the page."""
        _text("selector", selector, required=False)
        core = self._core
        return await self._call("get_text", session_name, lambda s: core.get_text(s, selector))

    async def get_html(self, selector: Optional[str] = None, *, session_name: Optional[str] = None) -> dict[str, Any]:
        """HTML of an element, or of the page."""
        _text("selector", selector, required=False)
        core = self._core
        return await self._call("get_html", session_name, lambda s: core.get_html(s, selector))

    async def screenshot(
        self, path: Optional[str] = None, full_page: bool = False, *, session_name: Optional[str] = None
    ) -> dict[str, Any]:
        """Save a screenshot inside the screenshot directory."""
        _screenshot_target(self._core.screenshot_dir, path)
        _flag("full_page", full_page)
        core = self._core
        return await self._call("screenshot", session_name, lambda s: core.screenshot(s, path, full_page))

    async def evaluate(self, script: str, arg: Any = None, *, session_name: Optional[str] = None) -> dict[str, Any]:
        """Run JavaScript in the page."""
        _text("script", script)
        core = self._core
        return await self._call("evaluate", session_name, lambda s: core.evaluate(s, script, arg))

    async def new_tab(
        self, tab_id: Optional[str] = None, url: Optional[str] = None, *, session_name: Optional[str] = None
    ) -> dict[str, Any]:
        """Open a tab and make it active."""
        _text("tab_id", tab_id, required=False)
        _text("url", url, required=False)
        core = self._core
        opened: list[str] = []

        def action(s: Session) -> Awaitable[Any]:
            return core.new_tab(s, tab_id, url, opened)

        action.timeout_suffix = lambda: f" The new tab {opened[0]} was kept." if opened else ""  # type: ignore[attr-defined]
        return await self._call("new_tab", session_name, action)

    async def switch_tab(self, tab_id: str, *, session_name: Optional[str] = None) -> dict[str, Any]:
        """Make a tab active."""
        _text("tab_id", tab_id)
        core = self._core
        return await self._call("switch_tab", session_name, lambda s: core.switch_tab(s, tab_id))

    async def close_tab(self, tab_id: Optional[str] = None, *, session_name: Optional[str] = None) -> dict[str, Any]:
        """Close a tab (default: the active one)."""
        _text("tab_id", tab_id, required=False)
        core = self._core
        return await self._call("close_tab", session_name, lambda s: core.close_tab(s, tab_id), limited=False)

    async def list_tabs(self, *, session_name: Optional[str] = None) -> dict[str, Any]:
        """List the session's tabs."""
        core = self._core
        return await self._call("list_tabs", session_name, core.list_tabs)

    async def get_cookies(
        self, urls: Optional[list[str]] = None, *, session_name: Optional[str] = None
    ) -> dict[str, Any]:
        """Cookies of the session, optionally only those for ``urls``."""
        if urls is not None and (not isinstance(urls, list) or not all(isinstance(u, str) and u for u in urls)):
            raise ValueError("urls must be a list of non-empty strings.")
        core = self._core
        return await self._call("get_cookies", session_name, lambda s: core.get_cookies(s, urls))

    async def set_cookies(self, cookies: list[dict[str, Any]], *, session_name: Optional[str] = None) -> dict[str, Any]:
        """Add cookies to the session."""
        if not isinstance(cookies, list) or not cookies or not all(isinstance(c, dict) for c in cookies):
            raise ValueError("cookies must be a non-empty list of objects.")
        core = self._core
        return await self._call("set_cookies", session_name, lambda s: core.set_cookies(s, cookies))

    async def network_intercept(
        self,
        action: str = "start",
        pattern: Optional[str] = None,
        capture_bodies: bool = False,
        *,
        session_name: Optional[str] = None,
    ) -> dict[str, Any]:
        """Record requests matching a pattern (``start``), or return them (``read`` / ``stop``)."""
        if action not in ("start", "read", "stop"):
            raise ValueError("action must be one of start, read, stop.")
        if pattern is not None and not isinstance(pattern, str):
            raise ValueError("pattern must be a string.")
        if action == "start" and not pattern:
            raise ValueError("pattern is required for action 'start'.")
        _flag("capture_bodies", capture_bodies)
        core = self._core
        return await self._call(
            "network_intercept", session_name, lambda s: core.network_intercept(s, action, pattern, capture_bodies)
        )

    async def execute_cdp(
        self, method: str, params: Optional[dict[str, Any]] = None, *, session_name: Optional[str] = None
    ) -> dict[str, Any]:
        """Send a Chrome DevTools Protocol command to the active tab."""
        _text("method", method)
        if params is not None and not isinstance(params, dict):
            raise ValueError("params must be an object.")
        core = self._core
        return await self._call("execute_cdp", session_name, lambda s: core.execute_cdp(s, method, params))
