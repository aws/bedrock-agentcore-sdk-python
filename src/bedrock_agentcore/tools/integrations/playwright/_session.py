"""One AgentCore browser session: its CDP connection, tabs and network recording."""

import asyncio
import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Optional

from . import _limits
from ._clients import TrackedClient
from ._network import Recorder
from ._util import background, bounded, logger, names

if TYPE_CHECKING:
    from playwright.async_api import Browser, BrowserContext, CDPSession, Page

MAIN = "main"


@dataclass(eq=False)
class Tab:
    """A page with its id and the CDP session used to interrupt it."""

    id: str
    page: "Page"
    seq: int
    interrupt: Optional["CDPSession"] = None
    crashed: bool = False
    opened: Optional["asyncio.Future[Any]"] = None


class Session:
    """A connected AgentCore browser session. Holds no reference to the driver."""

    def __init__(self, name: str, description: str, client: TrackedClient, browser: "Browser", budget: Optional[int]):
        """Wrap a connected ``browser``; :meth:`attach` must run next."""
        self.name = name
        self.description = description
        self.client = client
        self.browser = browser
        self.context: "BrowserContext" = None  # type: ignore[assignment]
        self.probe: Optional["CDPSession"] = None
        self.tabs: dict[str, Tab] = {}
        self.active: Optional[str] = None
        self.network: Recorder = None  # type: ignore[assignment]
        self._budget = budget
        self._used: set[str] = set()
        self._counter = itertools.count(1)
        self._seq = itertools.count()
        self._tasks: set[asyncio.Future[Any]] = set()

    async def attach(self) -> None:
        """Use the first context, open the probe session and register the tabs (§4.2 steps 4-5)."""
        contexts = self.browser.contexts
        if not contexts:
            raise RuntimeError("The AgentCore browser session has no browser context.")
        self.context = contexts[0]
        self.network = Recorder(self.context, self.tab_id_of, self._budget)
        await self.open_probe()
        self.context.on("page", self._register)
        for page in self.context.pages:
            self._register(page)
        if self.tabs:
            first = min(self.tabs.values(), key=lambda t: t.seq)
            self._rename(first, MAIN)
            self.active = MAIN
            if first.opened is not None:
                await asyncio.wait({first.opened}, timeout=_limits.CDP_OPEN_SECONDS)
        else:
            await self.open_tab(MAIN)

    async def open_probe(self) -> None:
        """Open the probe CDP session (5 s); on failure the probe opens one later."""
        try:
            self.probe = await bounded(self.browser.new_browser_cdp_session(), _limits.CDP_OPEN_SECONDS)
        except Exception as e:
            logger.warning("Failed to open the probe session: %s", type(e).__name__)

    async def responsive(self) -> bool:
        """Send ``Browser.getVersion`` on the probe session (opening it first if needed), all within 5 s."""

        async def probe() -> None:
            if self.probe is None:
                self.probe = await self.browser.new_browser_cdp_session()
            await self.probe.send("Browser.getVersion")

        try:
            await bounded(probe(), _limits.PROBE_SECONDS)
            return True
        except Exception as e:
            logger.warning("Browser probe failed: %s", type(e).__name__)
            return False

    # ------------------------------------------------------------------ tabs

    def tab_id_of(self, page: Any) -> Optional[str]:
        """The id of ``page``'s tab, if registered."""
        tab = self._find(page)
        return tab.id if tab else None

    def _find(self, page: Any) -> Optional[Tab]:
        return next((tab for tab in self.tabs.values() if tab.page is page), None)

    def _register(self, page: "Page") -> None:
        """Plain ``page`` handler: give the page a ``tab_<n>`` id and start opening its interrupt session."""
        try:
            if self._find(page) is not None:
                return
            tab_id = next(f"tab_{n}" for n in self._counter if f"tab_{n}" not in self._used)
            tab = Tab(tab_id, page, next(self._seq))
            self._used.add(tab_id)
            self.tabs[tab_id] = tab
            page.on("close", lambda _page: self.forget(tab))
            page.on("crash", lambda _page: setattr(tab, "crashed", True))
            tab.opened = background(self._tasks, self._open_interrupt(tab))
        except Exception as e:  # never raise into Playwright
            logger.warning("Failed to register a tab: %s", type(e).__name__)

    async def _open_interrupt(self, tab: Tab) -> None:
        try:
            tab.interrupt = await bounded(self.context.new_cdp_session(tab.page), _limits.CDP_OPEN_SECONDS)
        except Exception as e:
            logger.warning("Failed to open the interrupt session for a tab: %s", type(e).__name__)

    def _rename(self, tab: Tab, tab_id: str) -> None:
        del self.tabs[tab.id]
        tab.id = tab_id
        self._used.add(tab_id)
        self.tabs[tab_id] = tab

    def forget(self, tab: Tab) -> None:
        """Remove a closed tab; the most recently registered remaining tab becomes active if it was."""
        if self.tabs.get(tab.id) is not tab:
            return
        del self.tabs[tab.id]
        self.network.tab_closed(tab.id)
        if self.active == tab.id:
            latest = max(self.tabs.values(), key=lambda t: t.seq, default=None)
            self.active = latest.id if latest else None

    def check_new_id(self, tab_id: str) -> None:
        """Raise if ``tab_id`` names an open tab."""
        if tab_id in self.tabs:
            raise RuntimeError(f"Tab '{tab_id}' already exists.")

    async def open_tab(self, tab_id: Optional[str], opened: Optional[list[str]] = None) -> Tab:
        """Open a page as ``tab_id`` (already checked to be free; ``None``: keep ``tab_<n>``), make it active.

        The id is appended to ``opened`` as soon as the tab is active, before waiting for its interrupt session.
        """
        if tab_id is not None:
            self._used.add(tab_id)
        page = await self.context.new_page()
        tab = self._find(page)
        if tab is None:  # the page event didn't fire; register it now
            self._register(page)
            tab = self._find(page)
            assert tab is not None  # nosec B101
        if tab_id is not None:
            self._rename(tab, tab_id)
        self.active = tab.id
        if opened is not None:
            opened.append(tab.id)
        if tab.opened is not None:
            await asyncio.wait({tab.opened}, timeout=_limits.CDP_OPEN_SECONDS)
        return tab

    def tab(self, tab_id: Optional[str]) -> Tab:
        """The tab ``tab_id`` (default: the active tab)."""
        if tab_id is None:
            if self.active is None:
                raise RuntimeError("No tab is open.")
            tab_id = self.active
        tab = self.tabs.get(tab_id)
        if tab is None:
            raise RuntimeError(f"Tab '{tab_id}' not found. Open tabs: {names(self.tab_ids())}.")
        return tab

    def tab_ids(self) -> list[str]:
        """Open tab ids in order of creation."""
        return [tab.id for tab in sorted(self.tabs.values(), key=lambda t: t.seq)]

    async def page_tab(self) -> Tab:
        """The active tab for a page tool, opening a new ``main`` when none is active."""
        if self.active is None:
            await self.open_tab(MAIN)
        tab = self.tab(None)
        if tab.crashed:
            raise RuntimeError(f"Tab '{tab.id}' crashed. Close it with close_tab.")
        return tab

    async def interrupt(self) -> bool:
        """Send ``Runtime.terminateExecution`` to every tab at once (5 s); False if one timed out or none could."""
        sessions = [tab.interrupt for tab in self.tabs.values() if tab.interrupt is not None]
        if not sessions:
            return False
        tasks = [asyncio.ensure_future(s.send("Runtime.terminateExecution")) for s in sessions]
        done, pending = await asyncio.wait(tasks, timeout=_limits.INTERRUPT_SECONDS)
        for task in pending:
            task.cancel()
        for task in done:
            if not task.cancelled() and task.exception() is not None:
                logger.warning("Runtime.terminateExecution failed: %s", type(task.exception()).__name__)
        return not pending

    def later(self, aw: Awaitable[Any]) -> None:
        """Run ``aw`` in the background until it ends or the session is discarded."""
        background(self._tasks, aw)

    def discard(self) -> None:
        """Stop network recording and background tasks."""
        if self.network is not None:
            self.network.close()
        for task in self._tasks:
            task.cancel()
