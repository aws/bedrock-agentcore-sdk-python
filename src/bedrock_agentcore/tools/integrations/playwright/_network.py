"""Passive request recording for ``network_intercept``."""

import asyncio
import fnmatch
import json
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, Optional

from . import _limits
from ._util import background, bounded, logger, names, truncate

if TYPE_CHECKING:
    from playwright.async_api import BrowserContext, Request, Response

MAX_PATTERNS = 10
MAX_ENTRIES = 200
FIELD_CHARS = 2000
MAX_TEXT_BODY_BYTES = 1024 * 1024
MAX_COMPRESSED_BODY_BYTES = 64 * 1024
_REMEMBERED = 1000
_TEXTUAL = ("application/json", "application/xml", "application/javascript", "application/x-www-form-urlencoded")
_EVENTS = ("request", "response", "requestfinished", "requestfailed")


def _mime(content_type: Optional[str]) -> Optional[str]:
    return content_type.split(";", 1)[0].strip().lower() if content_type else None


def _textual(mime: Optional[str]) -> bool:
    return bool(mime) and (mime.startswith("text/") or mime in _TEXTUAL or mime.endswith(("+json", "+xml")))  # type: ignore[union-attr]


def _cut(text: Optional[str], limit: int) -> tuple[Optional[str], bool]:
    return (None, False) if text is None else truncate(text, limit)


@dataclass
class _Pattern:
    pattern: str
    capture_bodies: bool
    entries: "deque[tuple[dict[str, Any], int, dict[str, tuple[str, int]]]]" = field(default_factory=deque)
    dropped: int = 0
    pending: int = 0

    def add(self, entry: dict[str, Any], bodies: dict[str, tuple[str, int]]) -> None:
        """Buffer ``entry``; ``bodies`` keeps each body's first ``FIELD_CHARS`` and its full length."""
        if len(self.entries) >= MAX_ENTRIES:
            self.entries.popleft()
            self.dropped += 1
        self.entries.append((entry, len(json.dumps(entry, ensure_ascii=False)), bodies))


@dataclass
class _Pair:
    """One request as seen by one pattern."""

    request: "Request"
    pattern: _Pattern
    started_at: datetime
    started: float
    tab_id: Optional[str]
    response: Optional["Response"] = None
    finishing: bool = False
    done: bool = False
    ended: Optional[float] = None


class Recorder:
    """Records requests matching the active patterns of one browser context."""

    def __init__(self, context: "BrowserContext", tab_of: Callable[[Any], Optional[str]], budget: Optional[int]):
        """Record for ``context``; ``tab_of(page)`` gives a page's tab id; ``budget`` caps returned chars."""
        self._context = context
        self._tab_of = tab_of
        self._budget = budget
        self._patterns: dict[str, _Pattern] = {}
        self._pairs: dict[Any, list[_Pair]] = {}
        self._recorded: "OrderedDict[Any, set[str]]" = OrderedDict()
        self._tasks: set[asyncio.Future[Any]] = set()
        self._handlers = {
            "request": self._guard(self._on_request),
            "response": self._guard(self._on_response),
            "requestfinished": self._guard(self._on_finished),
            "requestfailed": self._guard(self._on_failed),
        }
        self._subscribed = False

    @property
    def active(self) -> bool:
        """Whether any pattern is recording."""
        return bool(self._patterns)

    # ------------------------------------------------------------------ actions

    def start(self, pattern: Optional[str], capture_bodies: bool) -> dict[str, Any]:
        """Start recording ``pattern``, or update ``capture_bodies`` if it is already active."""
        if not pattern:
            raise RuntimeError("pattern is required for action 'start'.")
        if pattern in self._patterns:
            self._patterns[pattern].capture_bodies = capture_bodies
        else:
            if len(self._patterns) >= MAX_PATTERNS:
                raise RuntimeError(f"Too many active patterns (max {MAX_PATTERNS}). Stop one first.")
            self._patterns[pattern] = _Pattern(pattern, capture_bodies)
        if not self._subscribed:
            for event, handler in self._handlers.items():
                self._context.on(event, handler)  # type: ignore[call-overload]  # overloads need literal names
            self._subscribed = True
        return {"pattern": pattern, "message": f"Recording requests matching {pattern}"}

    def read(self, pattern: Optional[str]) -> dict[str, Any]:
        """Return and remove finished entries, oldest first, within the budget."""
        chosen = self._chosen(pattern)
        taken = self._take(chosen)
        captures = {}
        for p in chosen:
            captures[p.pattern] = {
                "requests": taken[p.pattern],
                "pending": p.pending,
                "remaining": len(p.entries),
                "dropped": p.dropped,
                "active": True,
            }
            p.dropped = 0
        return {"captures": captures}

    def stop(self, pattern: Optional[str]) -> dict[str, Any]:
        """Stop recording; pending requests become entries; what doesn't fit the budget is dropped."""
        chosen = self._chosen(pattern)
        for p in chosen:
            for pairs in list(self._pairs.values()):
                for pair in pairs:
                    if pair.pattern is p and not pair.done:
                        self._finalise(pair, None if pair.finishing else "in flight at stop")
            del self._patterns[p.pattern]
        taken = self._take(chosen)
        captures = {}
        for p in chosen:
            captures[p.pattern] = {
                "requests": taken[p.pattern],
                "pending": 0,
                "remaining": 0,
                "dropped": p.dropped + len(p.entries),
                "active": False,
            }
            p.entries.clear()
        if not self._patterns:
            self.close()
        return {"captures": captures}

    def close(self) -> None:
        """Unsubscribe and discard every buffer."""
        if self._subscribed:
            for event, handler in self._handlers.items():
                try:
                    self._context.remove_listener(event, handler)
                except Exception as e:
                    logger.warning("Failed to remove a network listener: %s", type(e).__name__)
            self._subscribed = False
        self._patterns.clear()
        self._pairs.clear()
        self._recorded.clear()
        for task in self._tasks:
            task.cancel()

    def tab_closed(self, tab_id: str) -> None:
        """Finalise requests of a closed tab."""
        for pairs in list(self._pairs.values()):
            for pair in pairs:
                if pair.tab_id == tab_id and not pair.done:
                    self._finalise(pair, None if pair.finishing else "tab closed")

    def _chosen(self, pattern: Optional[str]) -> list[_Pattern]:
        if pattern is None:
            return list(self._patterns.values())
        if pattern not in self._patterns:
            raise RuntimeError(f"Pattern '{pattern}' is not active. Active patterns: {names(self._patterns)}.")
        return [self._patterns[pattern]]

    def _take(self, chosen: list[_Pattern]) -> dict[str, list[dict[str, Any]]]:
        taken: dict[str, list[dict[str, Any]]] = {p.pattern: [] for p in chosen}
        left = self._budget
        for p in chosen:
            while p.entries and (left is None or p.entries[0][1] <= left):
                entry, size, _ = p.entries.popleft()
                taken[p.pattern].append(entry)
                if left is not None:
                    left -= size
        if left is not None and not any(taken.values()):
            first = next((p for p in chosen if p.entries), None)
            if first is not None:
                entry, _, bodies = first.entries.popleft()
                taken[first.pattern].append(self._fit(entry, bodies, left))
        return taken

    @staticmethod
    def _fit(entry: dict[str, Any], bodies: dict[str, tuple[str, int]], budget: int) -> dict[str, Any]:
        """Cut the entry's bodies until it fits ``budget`` (or the bodies are empty)."""
        share = FIELD_CHARS
        while True:
            fitted = dict(entry)
            for key, (kept, total) in bodies.items():
                if total > share:
                    fitted[key] = f"{kept[:share]}... [truncated {total - share} chars]"
                    fitted["truncated"] = True
            if share == 0 or len(json.dumps(fitted, ensure_ascii=False)) <= budget:
                return fitted
            share //= 2

    # ------------------------------------------------------------------ events

    def _guard(self, handler: Callable[[Any], None]) -> Callable[[Any], None]:
        def guarded(arg: Any) -> None:
            try:
                handler(arg)
            except Exception as e:  # never raise into Playwright
                logger.warning("Network recording failed: %s", type(e).__name__)

        return guarded

    def _on_request(self, request: "Request") -> None:
        if not self._patterns:
            return
        url = request.url
        matched = {p for p in self._patterns if fnmatch.fnmatchcase(url, p)}
        previous = request.redirected_from
        if previous is not None and previous in self._recorded:
            matched |= self._recorded[previous] & self._patterns.keys()
        if not matched:
            return
        self._recorded[request] = matched
        if len(self._recorded) > _REMEMBERED:
            self._recorded.popitem(last=False)
        now, started = datetime.now(timezone.utc), time.monotonic()
        tab_id = self._tab_id(request)
        pairs = []
        for pattern in self._patterns.values():
            if pattern.pattern in matched:
                pattern.pending += 1
                pairs.append(_Pair(request, pattern, now, started, tab_id))
        self._pairs[request] = pairs

    def _on_response(self, response: "Response") -> None:
        for pair in self._pairs.get(response.request, ()):
            pair.response = response

    def _on_finished(self, request: "Request") -> None:
        pairs = [pair for pair in self._pairs.get(request, ()) if not pair.done]
        if not pairs:
            return
        ended = time.monotonic()
        for pair in pairs:
            pair.ended = ended
        if any(pair.pattern.capture_bodies for pair in pairs):
            for pair in pairs:
                pair.finishing = True
            background(self._tasks, self._finish_with_bodies(request, pairs))
        else:
            for pair in pairs:
                self._finalise(pair, None)

    def _on_failed(self, request: "Request") -> None:
        for pair in list(self._pairs.get(request, ())):
            if not pair.done:
                self._finalise(pair, request.failure)

    def _tab_id(self, request: "Request") -> Optional[str]:
        try:
            return self._tab_of(request.frame.page)
        except Exception:  # service-worker requests have no frame
            return None

    # ------------------------------------------------------------------ entries

    async def _finish_with_bodies(self, request: "Request", pairs: list[_Pair]) -> None:
        response = next((pair.response for pair in pairs if pair.response is not None), None)
        request_body = self._request_body(request)
        try:
            response_body = await bounded(self._response_body(request, response), _limits.BODY_SECONDS)
        except Exception:
            response_body = None
        for pair in pairs:
            if not pair.done:
                bodies = (request_body, response_body) if pair.pattern.capture_bodies else (None, None)
                self._finalise(pair, None, *bodies)

    @staticmethod
    def _request_body(request: "Request") -> Optional[str]:
        try:
            data = request.post_data_buffer
            mime = _mime(request.headers.get("content-type"))
        except Exception:
            return None
        if data is None and mime is None:
            return None
        if _textual(mime):
            return (data or b"").decode("utf-8", errors="replace")
        return f"<binary, {len(data or b'')} bytes>"

    @staticmethod
    async def _response_body(request: "Request", response: Optional["Response"]) -> Optional[str]:
        if response is None:
            return None
        headers = response.headers
        mime = _mime(headers.get("content-type"))
        size = (await request.sizes())["responseBodySize"]  # bytes on the wire; 0 for a cache hit
        if mime is None and not size:
            return None
        if not _textual(mime):
            return f"<binary, {size} bytes>"
        if not size:
            length = headers.get("content-length", "").strip()
            if not length.isdigit():
                return "<text, size unknown>"
            size = int(length)
        compressed = (headers.get("content-encoding") or "identity").strip().lower() != "identity"
        if compressed and size > MAX_COMPRESSED_BODY_BYTES:
            return f"<text, compressed {size} bytes>"
        if not compressed and size > MAX_TEXT_BODY_BYTES:
            return f"<text, {size} bytes>"
        body = await response.body()
        if len(body) > MAX_TEXT_BODY_BYTES:
            return f"<text, {len(body)} bytes>"
        return body.decode("utf-8", errors="replace")

    def _finalise(
        self,
        pair: _Pair,
        failure: Optional[str],
        request_body: Optional[str] = None,
        response_body: Optional[str] = None,
    ) -> None:
        pair.done = True
        if pair.tab_id is None:  # a pop-up's first request can arrive before its page is registered
            pair.tab_id = self._tab_id(pair.request)
        pair.pattern.pending -= 1
        pairs = self._pairs.get(pair.request, [])
        if all(p.done for p in pairs):
            self._pairs.pop(pair.request, None)
        request, response = pair.request, pair.response
        url, url_cut = truncate(request.url, FIELD_CHARS)
        bodies = {
            key: (body[:FIELD_CHARS], len(body))
            for key, body in (("request_body", request_body), ("response_body", response_body))
            if body is not None
        }
        request_body, request_cut = _cut(request_body, FIELD_CHARS)
        response_body, response_cut = _cut(response_body, FIELD_CHARS)
        pair.pattern.add(
            {
                "method": request.method,
                "url": url,
                "resource_type": request.resource_type,
                "status": response.status if response else None,
                "status_text": response.status_text if response else None,
                "content_type": response.headers.get("content-type") if response else None,
                "tab_id": pair.tab_id,
                "started_at": pair.started_at.isoformat(),
                "duration_ms": int(((pair.ended or time.monotonic()) - pair.started) * 1000),
                "failure": failure,
                "request_body": request_body,
                "response_body": response_body,
                "truncated": url_cut or request_cut or response_cut,
            },
            bodies,
        )
