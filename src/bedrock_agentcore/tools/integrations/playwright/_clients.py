"""Tracking of ``BrowserClient`` objects so every started AgentCore session gets stopped exactly once."""

import asyncio
import threading
from typing import Any, Callable

from ._util import logger


class TrackedClient:
    """One ``BrowserClient``, tracked from just before ``start()`` until ``stop()`` returns."""

    def __init__(self, client: Any, tracker: "ClientTracker") -> None:
        """Track ``client`` in ``tracker``."""
        self.client = client
        self._tracker = tracker
        self._lock = threading.RLock()  # a GC-run finalizer may re-enter on this thread
        self._entered = False
        self._started = False
        self._abandoned = False
        self._stopping = False
        self._callbacks: list[Callable[[], None]] = []
        self.done = threading.Event()
        tracker.add(self)

    def start(self, **kwargs: Any) -> None:
        """Run ``client.start()`` (in a worker thread); stop the client here if it was abandoned meanwhile."""
        with self._lock:
            refused = self._abandoned
            self._entered = not refused
        if refused:
            raise RuntimeError("The session was abandoned before it started.")
        try:
            self.client.start(**kwargs)
        except BaseException:
            self._finish()
            raise
        with self._lock:
            self._started = True
            abandoned = self._abandoned
            if abandoned:
                self._stopping = True
        if abandoned:
            self._stop()

    def stop(self) -> None:
        """Stop the client on its own daemon thread, at most once; defer it if ``start()`` hasn't returned."""
        with self._lock:
            if self._stopping or self.done.is_set():
                return
            if not self._started:
                self._abandoned = True
                if self._entered:
                    return  # start() stops it when it returns
            else:
                self._stopping = True
        if not self._stopping:  # start() never ran, and now never will
            self._finish()
            return
        try:
            threading.Thread(target=self._stop, name="bedrock-agentcore-browser-stop", daemon=True).start()
        except RuntimeError:  # can't start threads at interpreter shutdown on some Python versions
            self._stop()

    async def stopped(self, seconds: float) -> bool:
        """Wait up to ``seconds`` (on an event loop) for ``stop()`` to return."""
        loop = asyncio.get_running_loop()
        future = loop.create_future()

        def resolve() -> None:
            if not future.done():
                future.set_result(None)

        def wake() -> None:
            loop.call_soon_threadsafe(resolve)

        with self._lock:
            if self.done.is_set():
                return True
            self._callbacks.append(wake)
        done, _ = await asyncio.wait({future}, timeout=seconds)
        return bool(done)

    def _stop(self) -> None:
        try:
            self.client.stop()
        except Exception as e:
            logger.warning("Failed to stop the AgentCore browser session: %s", type(e).__name__)
        finally:
            self._finish()

    def _finish(self) -> None:
        with self._lock:
            self.done.set()
            callbacks, self._callbacks = self._callbacks, []
        self._tracker.discard(self)
        for callback in callbacks:
            try:
                callback()
            except RuntimeError:  # the loop is already closed
                pass


class ClientTracker:
    """The set of clients that may still need ``stop()``."""

    def __init__(self) -> None:
        """Start with no clients."""
        self._lock = threading.RLock()
        self._clients: set[TrackedClient] = set()

    def add(self, client: TrackedClient) -> None:
        """Track ``client``."""
        with self._lock:
            self._clients.add(client)

    def discard(self, client: TrackedClient) -> None:
        """Stop tracking ``client``."""
        with self._lock:
            self._clients.discard(client)

    def stop_all(self) -> list[threading.Event]:
        """Stop (or mark abandoned) every tracked client; return their done events."""
        with self._lock:
            clients = list(self._clients)
        for client in clients:
            client.stop()
        return [client.done for client in clients]
