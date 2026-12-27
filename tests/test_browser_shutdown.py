"""Browser shutdown stays bounded, including a dead driver and Ctrl-C."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import textwrap
from unittest.mock import Mock, patch

import pytest

from agents.tools import web_browser as web


def browser_with_handles():
    browser = web.WebBrowser()
    browser._ctx = Mock()
    browser._browser = Mock()
    browser._page = Mock()
    browser._playwright = Mock()
    # No real driver: tests must not start a watchdog on a mock PID.
    browser._playwright._impl_obj._connection._transport._proc.pid = None
    return browser


def test_close_closes_context_browser_and_driver_once():
    browser = browser_with_handles()
    ctx, engine, page, playwright = (
        browser._ctx, browser._browser, browser._page, browser._playwright)
    assert browser.close() == "Browser closed."
    browser.close()
    ctx.close.assert_called_once()
    engine.close.assert_called_once()
    playwright.stop.assert_called_once()
    page.close.assert_not_called()  # Context closure owns its pages.
    assert browser._ctx is browser._browser is browser._page is None
    assert browser._playwright is browser._cfg is None


@pytest.mark.parametrize("error", [RuntimeError("disconnected"), KeyboardInterrupt()])
def test_close_recovers_and_clears_handles(error):
    browser = browser_with_handles()
    ctx, engine, playwright = browser._ctx, browser._browser, browser._playwright
    ctx.close.side_effect = error
    browser.close()
    playwright.stop.assert_called_once()
    if isinstance(error, KeyboardInterrupt):
        engine.close.assert_not_called()
    assert browser._playwright is browser._ctx is None


def test_singleton_detached_before_cleanup_and_not_retried():
    browser = Mock()
    browser.close.side_effect = KeyboardInterrupt()
    with patch.object(web, "_browser_instance", browser):
        web.close_browser()
        web.close_browser()
        assert web._browser_instance is None
    browser.close.assert_called_once()


@pytest.mark.parametrize("waits,terminates,kills", [
    ([True], 0, 0),
    ([False, True], 1, 0),
    ([False, False], 1, 1),
])
def test_watchdog_only_escalates_when_needed(waits, terminates, kills):
    proc, done = Mock(), Mock()
    done.wait.side_effect = waits
    with patch.object(web, "_kill_driver") as kill:
        web._shutdown_watchdog(proc, done)
    assert proc.terminate.call_count == terminates
    assert kill.call_count == kills


def test_kill_targets_owned_descendants_not_process_groups():
    proc = Mock(pid=1234, returncode=None)
    with patch.object(web, "_driver_descendants", return_value=[333, 222]), \
            patch.object(web.os, "kill") as kill:
        web._kill_driver(proc)
    assert kill.call_args_list == [
        ((333, signal.SIGKILL),), ((222, signal.SIGKILL),)]
    proc.kill.assert_called_once()


def test_kill_does_not_touch_an_exited_driver():
    proc = Mock(pid=1234, returncode=0)
    with patch.object(web, "_driver_descendants") as descendants:
        web._kill_driver(proc)
    descendants.assert_not_called()
    proc.kill.assert_not_called()


def test_cancel_interrupted_protocol_futures():
    playwright = Mock()
    callbacks = {1: Mock(), 2: Mock()}
    playwright._impl_obj._connection._callbacks = callbacks
    web._cancel_pending_calls(playwright)
    for callback in callbacks.values():
        callback.future.cancel.assert_called_once()


def test_driver_lookup_tolerates_missing_transport():
    assert web._driver_process(None) is None


# Real subprocess probes matter: mocks cannot reproduce Playwright's greenlet
# switching or transport-death races. They use only local data: URLs, never a
# website, profile, API key, or an existing browser. Optional where Chromium
# has not been installed; driver-only/unit tests above are always available.
@pytest.mark.skipif(sys.platform != "linux", reason="frozen-driver probe uses Linux signals")
@pytest.mark.parametrize("mode", ["normal", "frozen", "interrupt", "atexit", "persistent", "preinterrupted", "restart", "cli_interrupt"])
def test_real_browser_shutdown(mode, tmp_path):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        executable = playwright.chromium.executable_path
    if not Path(executable).exists():
        pytest.skip("bundled Chromium not installed")

    script = textwrap.dedent("""
        import os, signal, threading, time
        from agents.tools import web_browser as web
        web._BROWSER_CLOSE_TIMEOUT = 0.25
        web._DRIVER_KILL_GRACE = 0.15
        browser = web.get_browser()
        browser.page.goto("data:text/html,<h1>local shutdown regression</h1>")
        proc = web._driver_process(browser._playwright)
        assert proc is not None
        mode = os.environ["SHUTDOWN_TEST_MODE"]
        if mode in ("frozen", "interrupt", "atexit", "cli_interrupt"):
            os.kill(proc.pid, signal.SIGSTOP)
        if mode == "cli_interrupt":
            from agents import agents
            from unittest.mock import patch
        if mode in ("interrupt", "cli_interrupt"):
            threading.Timer(0.05, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
        if mode in ("preinterrupted", "restart"):
            threading.Timer(0.05, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
            try:
                browser.page.wait_for_timeout(100000)
            except KeyboardInterrupt:
                pass
        if mode == "restart":
            browser.page.goto("data:text/html,<h1>continued after interruption</h1>")
            assert proc.returncode is not None
            proc = web._driver_process(browser._playwright)
            assert not web._dispatcher_dead(browser._playwright)
        if mode != "atexit":
            start = time.monotonic()
            if mode == "cli_interrupt":
                from agents import agents
                from unittest.mock import patch
                with patch.object(agents, "_main", return_value=0), \\
                        patch.object(agents, "print_interrupted") as notice:
                    assert agents.main([]) == 130
                    notice.assert_called_once()
            else:
                web.close_browser()
            assert time.monotonic() - start < 3
            assert proc.returncode is not None
            assert web._browser_instance is None
        print("shutdown probe complete", flush=True)
    """)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("WEB_")}
    env.update(WEB_CHANNEL="chromium", WEB_REQUEST_DELAY="0",
               SHUTDOWN_TEST_MODE=mode)
    if mode == "persistent":
        env["WEB_BROWSER_PROFILE"] = str(tmp_path / "profile")
    # A new session makes emergency test cleanup safe, without signaling the
    # test runner or user shell. Chromium descendants are owned by Playwright.
    proc = subprocess.Popen([sys.executable, "-c", script],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, env=env, start_new_session=True)
    try:
        stdout, stderr = proc.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        stdout, stderr = proc.communicate(timeout=3)
        pytest.fail(f"browser shutdown hung ({mode})\n{stdout}\n{stderr}")
    assert proc.returncode == 0, (stdout, stderr)
    assert "shutdown probe complete" in stdout
    assert not stderr, stderr


def test_explicit_close_reports_interrupt_after_stopping_driver():
    browser = browser_with_handles()
    browser._ctx.close.side_effect = KeyboardInterrupt
    playwright = browser._playwright
    with pytest.raises(KeyboardInterrupt):
        browser.close(raise_on_interrupt=True)
    playwright.stop.assert_called_once()
    assert browser._playwright is None



def test_browser_loop_handles_only_abandoned_sync_task_results():
    import asyncio
    from types import SimpleNamespace
    loop = asyncio.new_event_loop()
    reports = []
    loop.set_exception_handler(lambda loop, context: reports.append(context))
    async def fail():
        raise RuntimeError("abandoned browser call")
    abandoned = loop.create_task(fail())
    abandoned.__pw_stack__ = []
    unrelated = loop.create_task(fail())
    try:
        web._configure_browser_loop(SimpleNamespace(_loop=loop))
        loop.run_until_complete(asyncio.sleep(0))
        handler = loop.get_exception_handler()
        handler(loop, {"future": abandoned})
        assert not abandoned._log_traceback
        handler(loop, {"future": unrelated})
        assert reports == [{"future": unrelated}]
    finally:
        unrelated.exception()
        loop.close()


def test_browser_loop_handles_finalized_closed_target_task():
    import asyncio
    from types import SimpleNamespace
    from playwright._impl._errors import TargetClosedError

    loop = asyncio.new_event_loop()
    reports = []
    loop.set_exception_handler(lambda loop, context: reports.append(context))

    async def fail():
        raise TargetClosedError("interrupted browser call")

    # GC clears custom task markers before invoking the loop handler. Its
    # coroutine code and exception type still identify the closed browser call.
    fail.__code__ = fail.__code__.replace(
        co_filename="/installed/playwright/_impl/_page.py")
    abandoned = loop.create_task(fail())
    try:
        web._configure_browser_loop(SimpleNamespace(_loop=loop))
        loop.run_until_complete(asyncio.sleep(0))
        loop.get_exception_handler()(loop, {
            "future": abandoned, "exception": abandoned._exception})
        assert not abandoned._log_traceback
        assert not reports
    finally:
        abandoned.exception()
        loop.close()
