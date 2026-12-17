"""Concurrency (§4.1) and cleanup (§4.5)."""

import asyncio
import gc
import logging
import threading
import time
import warnings
import weakref
from pathlib import Path

import pytest

from bedrock_agentcore.tools.integrations.playwright import _limits
from bedrock_agentcore.tools.integrations.playwright._loop import THREAD_NAME
from bedrock_agentcore.tools.integrations.playwright._util import bounded
from bedrock_agentcore.tools.integrations.playwright.browser import PlaywrightBrowser

from .._harness import Gate, run_on

pytest_plugins = ["tests.bedrock_agentcore.tools.integrations._harness"]

CLOSED = "The browser tools have been closed."
SOURCE = Path(__file__).parents[5] / "src/bedrock_agentcore/tools/integrations"


# ---------------------------------------------------------------------------- concurrency


async def test_concurrent_first_calls_create_one_session(driver, fake):
    results = await asyncio.gather(*(driver.list_tabs() for _ in range(5)))
    assert all("main" in r["tabs"] for r in results)
    assert len(fake.clients) == 1


def test_first_calls_from_threads_with_their_own_loops(driver, fake):
    results, errors = [], []

    def worker():
        try:
            results.append(asyncio.run(driver.list_tabs()))
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert errors == [] and len(results) == 5
    assert len(fake.clients) == 1


async def test_issue_order_is_kept(driver, fake):
    await driver.list_tabs()
    order = []
    gate = Gate()

    async def click(selector, **_):
        if selector == "#0":
            await gate.wait()
        order.append(selector)

    fake.page.click.side_effect = click
    calls = [asyncio.ensure_future(driver.click(f"#{i}")) for i in range(6)]
    await gate.reached_async()
    gate.open()
    await asyncio.gather(*calls)
    assert order == [f"#{i}" for i in range(6)]


async def test_init_then_navigate_on_that_name(driver, fake):
    created, navigated = await asyncio.gather(
        driver.init_browser_session("x", session_name="my-session-1"),
        driver.navigate("https://a", session_name="my-session-1"),
    )
    assert created["session_name"] == "my-session-1" and navigated["url"] == "https://a"


async def test_caller_cancellation_releases_the_turn(driver, fake):
    await driver.list_tabs()
    gate = Gate()

    async def hang(*_, **__):
        await gate.wait()

    fake.page.click.side_effect = hang
    call = asyncio.ensure_future(driver.click("#a"))
    await gate.reached_async()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert await driver.get_html() == {"html": "<html></html>", "truncated": False}
    fake.browser.context.cdp_sessions[0].send.assert_awaited_with("Runtime.terminateExecution")


async def test_blocking_calls_off_loop_and_playwright_on_loop(driver, fake):
    await driver.navigate("https://a")
    loop_thread = driver._core.thread.thread
    client = fake.clients[0]
    for name in ("init", "start", "headers"):
        assert client.threads[name] not in (loop_thread, threading.current_thread())
    assert fake.playwright_threads == [loop_thread]
    assert loop_thread.name == THREAD_NAME and loop_thread.daemon
    await driver.close_browser_session()
    assert client.threads["stop"].name == "bedrock-agentcore-browser-stop" and client.threads["stop"].daemon


async def test_named_sessions_created_in_parallel(driver, fake):
    barrier = threading.Barrier(2, timeout=5)
    fake.start_hook = lambda c: barrier.wait()
    await asyncio.gather(
        driver.init_browser_session("a", session_name="session-one-1"),
        driver.init_browser_session("b", session_name="session-two-2"),
    )
    assert (await driver.list_browser_sessions())["total_sessions"] == 2


async def test_close_of_one_session_doesnt_wait_for_creation_of_another(driver, fake):
    await driver.init_browser_session("a", session_name="session-one-1")
    in_start, release = threading.Event(), threading.Event()
    fake.start_hook = lambda c: (in_start.set(), release.wait(5))
    creating = asyncio.ensure_future(driver.init_browser_session("b", session_name="session-two-2"))
    await asyncio.to_thread(in_start.wait, 5)
    assert await driver.close_browser_session(session_name="session-one-1") == {
        "message": "Closed session session-one-1"
    }
    release.set()
    await creating


def test_source_has_no_forbidden_calls():
    text = "\n".join(p.read_text() for p in SOURCE.rglob("*.py"))
    for forbidden in ("nest_asyncio", "set_event_loop", "_impl", "wait_for(", "asyncio.timeout("):
        assert forbidden not in text, forbidden


# ---------------------------------------------------------------------------- cleanup


async def test_close_stops_clients_in_parallel_on_daemon_threads(fake, tmp_path):
    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path)
    barrier = threading.Barrier(3, timeout=3)
    for name in ("session-one-1", "session-two-2", "session-three-3"):
        await driver.init_browser_session("x", session_name=name)
    fake.stop_hook = lambda c: barrier.wait()
    await asyncio.to_thread(driver.close)
    assert [c.stops for c in fake.clients] == [1, 1, 1]
    for client in fake.clients:
        thread = client.threads["stop"]
        assert thread.daemon and thread.name == "bedrock-agentcore-browser-stop"
    assert all(b.closed == 1 for b in fake.browsers)
    fake.playwright.stop.assert_awaited_once()
    assert not driver._core.thread.thread.is_alive()


async def test_close_returns_at_the_deadline_with_a_hung_stop(fake, tmp_path):
    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path)
    await driver.list_tabs()
    release = threading.Event()
    fake.stop_hook = lambda c: release.wait(5)
    started = time.monotonic()
    await asyncio.to_thread(driver.close)
    assert _limits.CLEANUP_SECONDS - 0.2 < time.monotonic() - started < _limits.CLEANUP_SECONDS + 0.5
    release.set()


async def test_stop_deferred_until_start_returns(fake, tmp_path):
    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path)
    in_start, release = threading.Event(), threading.Event()

    def start(client):
        in_start.set()
        release.wait(5)

    fake.start_hook = start
    call = asyncio.ensure_future(driver.list_tabs())
    await asyncio.to_thread(in_start.wait, 5)
    closing = asyncio.ensure_future(asyncio.to_thread(driver.close))
    await asyncio.sleep(0.1)
    assert fake.clients[0].stops == 0
    release.set()
    await closing
    with pytest.raises(RuntimeError, match=CLOSED):
        await call
    assert fake.clients[0].stops == 1
    assert fake.clients[0].threads["stop"] is fake.clients[0].threads["start"]


async def test_second_concurrent_close_waits_for_the_first(fake, tmp_path):
    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path)
    await driver.list_tabs()
    in_stop, release = threading.Event(), threading.Event()

    def stop(client):
        in_stop.set()
        release.wait(5)

    fake.stop_hook = stop
    first = asyncio.ensure_future(asyncio.to_thread(driver.close))
    await asyncio.to_thread(in_stop.wait, 5)
    second = asyncio.ensure_future(asyncio.to_thread(driver.close))
    await asyncio.sleep(0.1)
    assert not second.done()
    release.set()
    await asyncio.gather(first, second)


async def test_close_cancels_running_and_queued_calls(fake, tmp_path):
    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path)
    await driver.list_tabs()
    gate = Gate()

    async def hang(*_, **__):
        await gate.wait()

    fake.page.click.side_effect = hang
    running = asyncio.ensure_future(driver.click("#a"))
    await gate.reached_async()
    queued = asyncio.ensure_future(driver.get_text())
    await asyncio.sleep(0)  # let it submit
    await driver.aclose()
    for call in (running, queued):
        with pytest.raises(RuntimeError) as e:
            await call
        assert str(e.value) == CLOSED


async def test_calls_after_close(fake, tmp_path):
    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path)
    await driver.list_tabs()
    driver.close()
    driver.close()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for call in (
            driver.navigate("https://a"),
            driver.list_browser_sessions(),
            driver.start_session(),
            driver.stop_session(),
            driver.close_browser_session(),
        ):
            with pytest.raises(RuntimeError) as e:
                await call
            assert str(e.value) == CLOSED
        gc.collect()


def test_close_before_first_use_starts_nothing(fake, tmp_path):
    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path)
    driver.close()
    assert driver._core.thread.thread is None
    assert not any(t.name == THREAD_NAME for t in threading.enumerate() if t.is_alive() and t.ident is None)


async def test_context_managers(fake, tmp_path):
    with PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path) as driver:
        await driver.list_tabs()
    async with PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path) as other:
        await other.list_tabs()
    await fake.stops_async(2)
    assert driver._core.closed and other._core.closed


async def test_garbage_collection_runs_cleanup_once(fake, tmp_path, caplog):
    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path)
    await driver.new_tab("b")
    await driver.network_intercept("start", "*")
    assert fake.browser.context.emitter.count() > 0  # Playwright listeners are registered
    ref = weakref.ref(driver)
    core = driver._core
    del driver
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            gc.collect()
        assert ref() is None
        await fake.stops_async()
    assert core.closed
    assert caplog.text.count("PlaywrightBrowser was not closed") == 1


async def test_finalizer_on_the_loop_thread_schedules_cleanup(fake, tmp_path, caplog):
    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path)
    await driver.list_tabs()
    with caplog.at_level(logging.WARNING):
        run_on(driver, driver._finalizer)
        await fake.stops_async()
        driver._finalizer()
    assert caplog.text.count("PlaywrightBrowser was not closed") == 1
    driver.close()


async def test_session_created_during_close_is_stopped(fake, tmp_path):
    driver = PlaywrightBrowser("us-west-2", screenshot_dir=tmp_path)
    gate = Gate()
    fake.connect_hook = lambda: gate.wait()
    call = asyncio.ensure_future(driver.list_tabs())
    await gate.reached_async()
    await driver.aclose()
    with pytest.raises(RuntimeError, match=CLOSED):
        await call
    await fake.stops_async()


def test_tracked_client_stop_reentrant_from_its_own_lock(fake):
    from bedrock_agentcore.tools.integrations.playwright._clients import ClientTracker, TrackedClient

    client = fake.client_factory("us-west-2")
    tracked = TrackedClient(client, ClientTracker())
    tracked.start(identifier="x")
    done = threading.Event()

    def reenter():  # a GC-run finalizer can call stop() while this thread holds the lock
        with tracked._lock:
            tracked.stop()
        done.set()

    threading.Thread(target=reenter, daemon=True).start()
    assert done.wait(2)
    fake.wait_stops()


def test_stop_runs_inline_when_threads_cannot_start(fake, monkeypatch):
    from bedrock_agentcore.tools.integrations.playwright._clients import ClientTracker, TrackedClient

    tracked = TrackedClient(fake.client_factory("us-west-2"), ClientTracker())
    tracked.start(identifier="x")

    def refuse(self):
        raise RuntimeError("can't create new thread at interpreter shutdown")

    monkeypatch.setattr(threading.Thread, "start", refuse)
    tracked.stop()
    assert tracked.done.is_set() and fake.clients[0].stops == 1


def test_cancelled_bounded_retrieves_the_task_exception():
    reported = []

    async def main():
        asyncio.get_running_loop().set_exception_handler(lambda _, context: reported.append(context))

        async def fails_on_cancel():
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                raise RuntimeError("sentinel-7f3a") from None

        outer = asyncio.ensure_future(bounded(fails_on_cancel(), 5))
        await asyncio.sleep(0.01)
        outer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await outer
        await asyncio.sleep(0.01)
        gc.collect()

    asyncio.run(main())
    assert "sentinel-7f3a" not in repr(reported)
