"""``BrowserTools``: Strands tools for AgentCore Browser."""

import logging
import os
from typing import Any, Awaitable, Iterable, Optional, Union

from strands import tool
from strands.types.tools import AgentTool

from ..playwright._util import error_text
from ..playwright.browser import PlaywrightBrowser

logger = logging.getLogger(__name__)

TOOL_NAMES = (
    "init_browser_session",
    "list_browser_sessions",
    "close_browser_session",
    "navigate",
    "back",
    "forward",
    "refresh",
    "click",
    "type",
    "press_key",
    "get_text",
    "get_html",
    "screenshot",
    "evaluate",
    "new_tab",
    "switch_tab",
    "close_tab",
    "list_tabs",
    "get_cookies",
    "set_cookies",
    "network_intercept",
    "execute_cdp",
)


async def _run(name: str, call: Awaitable[Any]) -> dict[str, Any]:
    try:
        return {"status": "success", "content": [{"json": await call}]}
    except Exception as e:
        logger.warning("Browser tool %s failed: %s", name, type(e).__name__)
        return {"status": "error", "content": [{"text": f"Error: {error_text(e)}"}]}


def _create_tools(driver: PlaywrightBrowser) -> list[AgentTool]:  # noqa: C901 - one closure per tool
    @tool
    async def init_browser_session(session_name: str, description: str) -> dict[str, Any]:
        """Create a new named browser session, e.g. for a separate login or parallel work.

        Only needed for extra sessions: the default session is created on first use.

        Args:
            session_name: Name of the new session: 10-36 lowercase letters, digits and hyphens.
            description: What this session will be used for.
        """
        return await _run("init_browser_session", driver.init_browser_session(description, session_name=session_name))

    @tool
    async def list_browser_sessions() -> dict[str, Any]:
        """List the open browser sessions with their descriptions, tab counts and active tabs."""
        return await _run("list_browser_sessions", driver.list_browser_sessions())

    @tool
    async def close_browser_session(session_name: Optional[str] = None) -> dict[str, Any]:
        """Close a browser session and end its remote browser. Use this when the work in a session is done.

        Args:
            session_name: Session to close; omit for the default session.
        """
        return await _run("close_browser_session", driver.close_browser_session(session_name=session_name))

    @tool
    async def navigate(url: str, session_name: Optional[str] = None) -> dict[str, Any]:
        """Navigate the active tab to a URL. Use this to load web pages or visit websites.

        Args:
            url: URL to navigate to.
            session_name: Session to use; omit for the default session, created on first use.
        """
        return await _run("navigate", driver.navigate(url, session_name=session_name))

    @tool
    async def back(session_name: Optional[str] = None) -> dict[str, Any]:
        """Go to the previous page in the active tab's history.

        Args:
            session_name: Session to use; omit for the default session, created on first use.
        """
        return await _run("back", driver.back(session_name=session_name))

    @tool
    async def forward(session_name: Optional[str] = None) -> dict[str, Any]:
        """Go to the next page in the active tab's history, after using back.

        Args:
            session_name: Session to use; omit for the default session, created on first use.
        """
        return await _run("forward", driver.forward(session_name=session_name))

    @tool
    async def refresh(session_name: Optional[str] = None) -> dict[str, Any]:
        """Reload the page in the active tab, e.g. to refresh dynamic content or recover from page errors.

        Args:
            session_name: Session to use; omit for the default session, created on first use.
        """
        return await _run("refresh", driver.refresh(session_name=session_name))

    @tool
    async def click(selector: str, timeout: Optional[int] = None, session_name: Optional[str] = None) -> dict[str, Any]:
        """Click an element such as a button, link or checkbox.

        Args:
            selector: CSS selector for the element to click.
            timeout: Maximum time to wait for the element, in milliseconds.
            session_name: Session to use; omit for the default session, created on first use.
        """
        return await _run("click", driver.click(selector, timeout, session_name=session_name))

    @tool
    async def type(
        selector: str,
        text: str,
        clear: Optional[bool] = True,
        delay: Optional[int] = None,
        timeout: Optional[int] = None,
        session_name: Optional[str] = None,
    ) -> dict[str, Any]:
        """Type text into an input field, search box or text area.

        Args:
            selector: CSS selector for the element to type into.
            text: Text to type.
            clear: Clear the field first (default true).
            delay: Delay between key presses in milliseconds, for pages that react to each key.
            timeout: Maximum time to wait for the element, in milliseconds.
            session_name: Session to use; omit for the default session, created on first use.
        """
        call = driver.type(selector, text, True if clear is None else clear, delay, timeout, session_name=session_name)
        return await _run("type", call)

    @tool
    async def press_key(key: str, session_name: Optional[str] = None) -> dict[str, Any]:
        """Press a keyboard key, e.g. to submit a form (Enter), move between fields (Tab) or close a dialog (Escape).

        Args:
            key: Key to press, e.g. 'Enter', 'Tab', 'Escape'.
            session_name: Session to use; omit for the default session, created on first use.
        """
        return await _run("press_key", driver.press_key(key, session_name=session_name))

    @tool
    async def get_text(selector: Optional[str] = None, session_name: Optional[str] = None) -> dict[str, Any]:
        """Get the visible text of an element, or of the whole page.

        Args:
            selector: CSS selector for the element; omit for the whole page.
            session_name: Session to use; omit for the default session, created on first use.
        """
        return await _run("get_text", driver.get_text(selector, session_name=session_name))

    @tool
    async def get_html(selector: Optional[str] = None, session_name: Optional[str] = None) -> dict[str, Any]:
        """Get the HTML of an element, or of the whole page, to analyse markup text extraction can't capture.

        Args:
            selector: CSS selector for the element; omit for the whole page.
            session_name: Session to use; omit for the default session, created on first use.
        """
        return await _run("get_html", driver.get_html(selector, session_name=session_name))

    @tool
    async def screenshot(
        path: Optional[str] = None, full_page: Optional[bool] = False, session_name: Optional[str] = None
    ) -> dict[str, Any]:
        """Save a screenshot of the active tab to a file. The image isn't returned.

        Args:
            path: File name relative to the screenshot directory, ending in .png, .jpg or .jpeg;
                omit for a generated name.
            full_page: Capture the whole scrollable page instead of the viewport.
            session_name: Session to use; omit for the default session, created on first use.
        """
        call = driver.screenshot(path, bool(full_page), session_name=session_name)
        return await _run("screenshot", call)

    @tool
    async def evaluate(script: str, arg: Any = None, session_name: Optional[str] = None) -> dict[str, Any]:
        """Run JavaScript in the active tab and return its result, for data or operations other tools don't cover.

        Args:
            script: A JavaScript expression or function, e.g. 'document.title' or '(n) => n * 2'.
            arg: Optional argument passed to the function.
            session_name: Session to use; omit for the default session, created on first use.
        """
        return await _run("evaluate", driver.evaluate(script, arg, session_name=session_name))

    @tool
    async def new_tab(
        tab_id: Optional[str] = None, url: Optional[str] = None, session_name: Optional[str] = None
    ) -> dict[str, Any]:
        """Open a new tab and make it the active tab, e.g. to keep several pages open.

        Args:
            tab_id: ID for the new tab; omit for a generated one.
            url: URL to open in the new tab.
            session_name: Session to use; omit for the default session, created on first use.
        """
        return await _run("new_tab", driver.new_tab(tab_id, url, session_name=session_name))

    @tool
    async def switch_tab(tab_id: str, session_name: Optional[str] = None) -> dict[str, Any]:
        """Make another tab the active tab.

        Args:
            tab_id: ID of the tab to switch to, from list_tabs.
            session_name: Session to use; omit for the default session, created on first use.
        """
        return await _run("switch_tab", driver.switch_tab(tab_id, session_name=session_name))

    @tool
    async def close_tab(tab_id: Optional[str] = None, session_name: Optional[str] = None) -> dict[str, Any]:
        """Close a tab. The last tab can't be closed; use close_browser_session instead.

        Args:
            tab_id: ID of the tab to close; omit for the active tab.
            session_name: Session to use; omit for the default session, created on first use.
        """
        return await _run("close_tab", driver.close_tab(tab_id, session_name=session_name))

    @tool
    async def list_tabs(session_name: Optional[str] = None) -> dict[str, Any]:
        """List the open tabs with their IDs, URLs and titles, and which one is active.

        Args:
            session_name: Session to use; omit for the default session, created on first use.
        """
        return await _run("list_tabs", driver.list_tabs(session_name=session_name))

    @tool
    async def get_cookies(urls: Optional[list[str]] = None, session_name: Optional[str] = None) -> dict[str, Any]:
        """Get the session's cookies, e.g. to inspect authentication or preferences.

        Args:
            urls: Only return cookies for these URLs; omit for all cookies.
            session_name: Session to use; omit for the default session, created on first use.
        """
        return await _run("get_cookies", driver.get_cookies(urls, session_name=session_name))

    @tool
    async def set_cookies(cookies: list[dict[str, Any]], session_name: Optional[str] = None) -> dict[str, Any]:
        """Set cookies, e.g. to restore a login or preferences.

        Args:
            cookies: Cookies to set. Each needs name, value, and either url or domain plus path.
                Optional: expires (Unix time in seconds), httpOnly, secure, sameSite ('Strict', 'Lax' or 'None').
            session_name: Session to use; omit for the default session, created on first use.
        """
        return await _run("set_cookies", driver.set_cookies(cookies, session_name=session_name))

    @tool
    async def network_intercept(
        action: str = "start",
        pattern: Optional[str] = None,
        capture_bodies: Optional[bool] = False,
        session_name: Optional[str] = None,
    ) -> dict[str, Any]:
        """Record network requests whose URL matches a pattern, to inspect API calls or debug a page.

        Recording is passive: requests are never blocked or changed. It covers every tab, including tabs
        opened later. Headers and WebSockets aren't recorded. Call 'start' with a pattern, use the page,
        then 'read' (returns finished requests and removes them) or 'stop' (returns the rest and ends
        recording).

        Patterns match the whole URL, case-sensitively, including the query string: '*' matches anything
        (also '/'), '?' one character, '[abc]' one of the characters. Examples: '*/api/*' matches API
        calls on any host, '*.json*' matches JSON files with or without a query, 'https://example.com/*'
        matches everything on that site.

        Args:
            action: 'start', 'read' or 'stop'.
            pattern: URL pattern; required for 'start'; for 'read' and 'stop', omit for all patterns.
            capture_bodies: Also record request and response bodies (text only, cut to 2,000 characters).
            session_name: Session to use; omit for the default session, created on first use.
        """
        call = driver.network_intercept(action, pattern, bool(capture_bodies), session_name=session_name)
        return await _run("network_intercept", call)

    @tool
    async def execute_cdp(
        method: str, params: Optional[dict[str, Any]] = None, session_name: Optional[str] = None
    ) -> dict[str, Any]:
        """Send a Chrome DevTools Protocol command to the active tab, for low-level features other tools don't cover.

        Args:
            method: CDP method, e.g. 'Page.getLayoutMetrics'.
            params: Parameters for the method.
            session_name: Session to use; omit for the default session, created on first use.
        """
        return await _run("execute_cdp", driver.execute_cdp(method, params, session_name=session_name))

    return [
        init_browser_session,
        list_browser_sessions,
        close_browser_session,
        navigate,
        back,
        forward,
        refresh,
        click,
        type,
        press_key,
        get_text,
        get_html,
        screenshot,
        evaluate,
        new_tab,
        switch_tab,
        close_tab,
        list_tabs,
        get_cookies,
        set_cookies,
        network_intercept,
        execute_cdp,
    ]


class BrowserTools:
    """Strands tools backed by AgentCore Browser sessions driven through Playwright.

    Example:
        >>> with BrowserTools(region="us-west-2") as browser:
        ...     agent = Agent(tools=browser.tools)
        ...     agent("Open https://example.com and tell me the title")
    """

    tools: list[AgentTool]
    init_browser_session: AgentTool
    list_browser_sessions: AgentTool
    close_browser_session: AgentTool
    navigate: AgentTool
    back: AgentTool
    forward: AgentTool
    refresh: AgentTool
    click: AgentTool
    type: AgentTool
    press_key: AgentTool
    get_text: AgentTool
    get_html: AgentTool
    screenshot: AgentTool
    evaluate: AgentTool
    new_tab: AgentTool
    switch_tab: AgentTool
    close_tab: AgentTool
    list_tabs: AgentTool
    get_cookies: AgentTool
    set_cookies: AgentTool
    network_intercept: AgentTool
    execute_cdp: AgentTool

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
        include: Optional[Iterable[str]] = None,
        exclude: Optional[Iterable[str]] = None,
    ) -> None:
        """Create the tools. No browser session starts until a tool needs one.

        Args:
            region: AWS region; defaults to ``boto3.Session().region_name``.
            identifier: Browser identifier, ``aws.browser.v1`` or a custom browser id.
            session_timeout_seconds: AgentCore session timeout.
            start_options: Extra ``BrowserClient.start`` arguments: ``viewport``, ``proxy_configuration``,
                ``extensions``, ``profile_configuration``, ``enterprise_policies``, ``certificates``.
            max_content_chars: Truncation limit for returned text; ``None`` for no limit.
            screenshot_dir: Where screenshots are written; resolved to an absolute path now.
            action_timeout_seconds: Time limit for each browser action; ``None`` for no limit.
            include: Only expose these tools.
            exclude: Expose every tool except these.

        Raises:
            ValueError: For an invalid option.
            ImportError: If Playwright isn't installed.
        """
        if include is not None and exclude is not None:
            raise ValueError("Pass include or exclude, not both.")
        chosen = None if include is None and exclude is None else set(include if include is not None else exclude)  # type: ignore[arg-type]
        unknown = sorted((chosen or set()) - set(TOOL_NAMES))
        if unknown:
            raise ValueError(f"Unknown tool names: {', '.join(unknown)}.")
        driver = PlaywrightBrowser(
            region,
            identifier=identifier,
            session_timeout_seconds=session_timeout_seconds,
            start_options=start_options,
            max_content_chars=max_content_chars,
            screenshot_dir=screenshot_dir,
            action_timeout_seconds=action_timeout_seconds,
        )
        self._driver = driver
        all_tools = _create_tools(driver)
        for t in all_tools:
            setattr(self, t.tool_name, t)
        if chosen is None:
            self.tools = all_tools
        elif include is not None:
            self.tools = [t for t in all_tools if t.tool_name in chosen]
        else:
            self.tools = [t for t in all_tools if t.tool_name not in chosen]

    async def start_session(self, session_name: Optional[str] = None, description: str = "Default session") -> None:
        """Create a session ahead of the first tool call; ``None`` means the default session."""
        await self._driver.start_session(session_name, description)

    async def stop_session(self, session_name: Optional[str] = None) -> None:
        """Close a session and stop its AgentCore session; ``None`` means the default session."""
        await self._driver.stop_session(session_name)

    def get_client(self) -> PlaywrightBrowser:
        """Return the Playwright driver behind the tools."""
        return self._driver

    def close(self) -> None:
        """Close every session and stop the browser event loop. Idempotent."""
        self._driver.close()

    async def aclose(self) -> None:
        """Async version of :meth:`close`."""
        await self._driver.aclose()

    def __enter__(self) -> "BrowserTools":
        """Return the tools."""
        return self

    def __exit__(self, *exc: Any) -> None:
        """Close the tools."""
        self.close()

    async def __aenter__(self) -> "BrowserTools":
        """Return the tools."""
        return self

    async def __aexit__(self, *exc: Any) -> None:
        """Close the tools."""
        await self.aclose()
