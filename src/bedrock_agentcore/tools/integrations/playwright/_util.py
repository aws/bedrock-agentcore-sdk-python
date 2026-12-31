"""Messages, truncation and small async helpers shared by the driver modules."""

import asyncio
import json
import logging
from typing import Any, Awaitable, Iterable, Optional, TypeVar

logger = logging.getLogger("bedrock_agentcore.tools.integrations.playwright")

T = TypeVar("T")

INSTALL_HINT = "pip install 'bedrock-agentcore[strands-agents-browser]'"
CLOSED = "The browser tools have been closed."
EXCEPTION_CHARS = 2000


def names(items: Iterable[str]) -> str:
    """Join names for an error message, or ``none``."""
    return ", ".join(items) or "none"


def truncate(text: str, limit: Optional[int]) -> tuple[str, bool]:
    """Keep the first ``limit`` code points plus ``... [truncated <n> chars]``."""
    if limit is None or len(text) <= limit:
        return text, False
    return f"{text[:limit]}... [truncated {len(text) - limit} chars]", True


def error_text(e: BaseException) -> str:
    """The message for an exception: its text cut to 2,000 characters, or its type name."""
    return truncate(str(e), EXCEPTION_CHARS)[0] or type(e).__name__


def _plain(value: Any) -> bool:
    """True if ``value`` holds no tuples (Playwright returns a JS ``URL`` as one); walks iteratively."""
    stack, seen = [value], set()
    while stack:
        item = stack.pop()
        if isinstance(item, tuple):
            return False
        if isinstance(item, (dict, list)) and id(item) not in seen:
            seen.add(id(item))
            stack.extend(item.values() if isinstance(item, dict) else item)
    return True


def serialised(value: Any, limit: Optional[int]) -> dict[str, Any]:
    """``{result, truncated}`` for an ``evaluate`` / ``execute_cdp`` value, measured as JSON or ``repr``."""
    try:
        text = json.dumps(value, ensure_ascii=False, allow_nan=False) if _plain(value) else None
    except (TypeError, ValueError):
        text = None
    if text is None:
        value = text = repr(value)
    cut, truncated = truncate(text, limit)
    return {"result": cut if truncated else value, "truncated": truncated}


async def bounded(aw: Awaitable[T], seconds: float) -> T:
    """Await ``aw`` in a task for at most ``seconds``; on expiry cancel it and raise ``TimeoutError``.

    Unlike ``asyncio.wait_for`` it doesn't wait for a task that ignores cancellation.
    """
    task = asyncio.ensure_future(aw)
    try:
        done, _ = await asyncio.wait({task}, timeout=seconds)
    except asyncio.CancelledError:
        task.cancel()
        task.add_done_callback(consume)
        raise
    if not done:
        task.cancel()
        task.add_done_callback(consume)
        raise TimeoutError()
    return task.result()


async def best_effort(what: str, aw: Awaitable[Any], seconds: float) -> bool:
    """Run ``aw`` with a limit; log a WARNING and return False on failure or timeout."""
    try:
        await bounded(aw, seconds)
        return True
    except Exception as e:
        logger.warning("Failed to %s: %s", what, type(e).__name__)
        return False


def consume(task: "asyncio.Future[Any]") -> None:
    """Retrieve a finished task's exception so asyncio doesn't log it."""
    if not task.cancelled():
        task.exception()


def background(tasks: "set[asyncio.Future[Any]]", aw: Awaitable[Any]) -> "asyncio.Future[Any]":
    """Run ``aw`` as a task kept in ``tasks`` until it ends."""
    task = asyncio.ensure_future(aw)
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    task.add_done_callback(consume)
    return task
