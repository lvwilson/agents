"""Delegation owns its processes, not the user's terminal or input."""

import os
from pathlib import Path
import signal
import select
import subprocess
import sys
import time
from unittest import mock

import pytest

from agents.agent_pool import AgentPool
from agents.processes import stop_process_tree


@pytest.mark.parametrize("output, returncode", [("result\n", 0), ("", 130)])
def test_child_is_noninteractive_and_signal_isolated(output, returncode):
    pool = AgentPool()
    pool.create("worker", "role")
    with mock.patch("agents.agent_pool.subprocess.Popen") as launch:
        process = launch.return_value.__enter__.return_value
        process.communicate.return_value = (output, "")
        process.returncode = returncode
        result = pool.run("worker", "task", timeout=7)
    assert launch.call_args.kwargs["start_new_session"] is True
    assert launch.call_args.kwargs["stdin"] is subprocess.DEVNULL
    process.communicate.assert_called_once_with(timeout=7)
    if output:
        assert result.endswith("result")
    else:
        assert "Exit code: 130" in result


@pytest.mark.parametrize("error", [KeyboardInterrupt(), subprocess.TimeoutExpired("worker", 7)])
def test_cancel_or_timeout_cleans_before_leaving_process_context(error):
    pool = AgentPool()
    pool.create("worker", "role")
    events = []
    with mock.patch("agents.agent_pool.subprocess.Popen") as launch, \
            mock.patch("agents.agent_pool.stop_process_tree",
                       side_effect=lambda proc: events.append("stop")) as stop:
        process = launch.return_value.__enter__.return_value
        process.communicate.side_effect = error
        launch.return_value.__exit__.side_effect = lambda *args: events.append("exit")
        if isinstance(error, KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt) as raised:
                pool.run("worker", "task", timeout=7)
            assert raised.value is error
        else:
            assert "timed out after 7 seconds" in pool.run("worker", "task", timeout=7)
        stop.assert_called_once_with(process)
    assert events == ["stop", "exit"]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux descendant cleanup")
@pytest.mark.parametrize("leader_ignores_term", [False, True])
def test_stop_cleans_separate_session_descendant(tmp_path, leader_ignores_term):
    """Delegated shell tools create sessions outside the sub-agent's group."""
    script = r"""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
directory = Path(sys.argv[1])
if sys.argv[2] == "True":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([
    sys.executable, "-c",
    "import os, signal, sys, time; from pathlib import Path; "
    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)",
    str(directory / "descendant.pid"),
], start_new_session=True)
while not (directory / "descendant.pid").exists():
    time.sleep(0.01)
print("READY", flush=True)
time.sleep(60)
"""
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", script, str(tmp_path), str(leader_ignores_term)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True,
    )
    descendant = None
    try:
        assert select.select([process.stdout], [], [], 3)[0], "child did not start"
        assert process.stdout.readline().strip() == "READY"
        descendant = int((tmp_path / "descendant.pid").read_text())
        stop_process_tree(process)
        assert process.poll() is not None
        stat = Path(f"/proc/{descendant}/stat")
        deadline = time.monotonic() + 1
        while stat.exists() and stat.read_text().split()[2] != "Z":
            assert time.monotonic() < deadline, "descendant survived cancellation"
            time.sleep(0.01)
    finally:
        if descendant is None and (tmp_path / "descendant.pid").exists():
            descendant = int((tmp_path / "descendant.pid").read_text())
        if descendant is not None:
            try:
                os.kill(descendant, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.communicate(timeout=2)
        process.stdout.close()
        process.stderr.close()


def test_repeated_interrupt_during_grace_still_escalates_and_reaps():
    process = mock.Mock(pid=987654321)
    process.wait.side_effect = [KeyboardInterrupt(), None]
    with mock.patch("agents.processes.descendant_pids", return_value=[]), \
            mock.patch("agents.processes.os.killpg") as kill:
        stop_process_tree(process)
    assert kill.call_args_list == [
        mock.call(process.pid, signal.SIGTERM),
        mock.call(process.pid, signal.SIGKILL),
    ]
    assert process.wait.call_count == 2


@pytest.mark.skipif(sys.platform != "linux", reason="POSIX isolated child")
def test_real_pool_timeout_reaps_child_and_does_not_offer_terminal_input(tmp_path):
    pool = AgentPool()
    pool.create("worker", "role")
    real_popen = subprocess.Popen
    children = []
    script = r"""
import os
from pathlib import Path
import signal
import sys
import time
assert sys.stdin.read() == ""
try:
    open("/dev/tty")
except OSError:
    pass
else:
    raise AssertionError("sub-agent acquired the parent's terminal")
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).write_text(str(os.getpid()))
time.sleep(60)
"""

    def launch(cmd, **kwargs):
        child = real_popen(
            [sys.executable, "-c", script, str(tmp_path / "ready")], **kwargs)
        children.append(child)
        return child

    try:
        with mock.patch("agents.agent_pool.subprocess.Popen", side_effect=launch):
            result = pool.run("worker", "task", timeout=0.5)
        assert "timed out" in result
        assert (tmp_path / "ready").exists()
        assert len(children) == 1
        assert children[0].poll() is not None
        assert not Path(f"/proc/{children[0].pid}").exists()
    finally:
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=2)
