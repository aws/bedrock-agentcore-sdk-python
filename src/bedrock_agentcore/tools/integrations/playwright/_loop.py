"""The daemon thread whose event loop owns every Playwright object."""

import asyncio
import threading
from typing import Optional

from . import _limits

THREAD_NAME = "bedrock-agentcore-browser-loop"


def _run(loop: asyncio.AbstractEventLoop) -> None:
    try:
        loop.run_forever()
        tasks = asyncio.all_tasks(loop)
        for task in tasks:
            task.cancel()
        if tasks:
            loop.run_until_complete(asyncio.wait(tasks, timeout=_limits.LOOP_DRAIN_SECONDS))
        loop.run_until_complete(asyncio.sleep(0))  # deliver results still queued for callers
    finally:
        loop.close()


class LoopThread:
    """One event loop on a daemon thread, started on first use."""

    def __init__(self) -> None:
        """Nothing starts until :meth:`loop` is first called."""
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self.thread: Optional[threading.Thread] = None

    @property
    def started(self) -> bool:
        """Whether the thread was ever started."""
        return self.thread is not None

    def loop(self) -> asyncio.AbstractEventLoop:
        """The loop, starting the thread if needed."""
        with self._lock:
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                self.thread = threading.Thread(target=_run, args=(self._loop,), name=THREAD_NAME, daemon=True)
                self.thread.start()
            return self._loop

    def on_thread(self) -> bool:
        """Whether the current thread is the loop thread."""
        return self.thread is threading.current_thread()

    def stop(self, seconds: float) -> None:
        """Stop the loop and join the thread for at most ``seconds``."""
        with self._lock:
            loop, thread = self._loop, self.thread
        if loop is None or thread is None:
            return
        try:
            loop.call_soon_threadsafe(loop.stop)
        except RuntimeError:  # already closed
            pass
        if thread is not threading.current_thread():
            thread.join(max(seconds, 0))
