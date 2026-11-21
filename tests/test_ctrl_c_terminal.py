"""Exercise real Ctrl-C keystrokes and feedback, not mocked exceptions/input."""

import errno
import os
from pathlib import Path
import select
import signal
import sys
import textwrap
import time

import pytest


pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="requires a POSIX controlling pseudo-terminal")


SCRIPT = r"""
import os
from pathlib import Path
import signal
import sys
import time

from agents.llm_backend import LLMBackend
from agents.ui import RichStreamHandler
from tests.test_budget_wrapup import _make_agent

mode, directory, piped = sys.argv[1:]
directory = Path(directory)
if piped == "yes":
    read_fd, write_fd = os.pipe()
    os.close(write_fd)
    os.dup2(read_fd, 0)
    os.close(read_fd)
    sys.stdin = open(0)

agent = _make_agent()
agent.client.stream_handler = RichStreamHandler()
calls = 0

if mode.startswith("subagent"):
    import subprocess
    from agents.agent_pool import AgentPool
    from agents.tools import functions
    pool = AgentPool()
    pool.create("worker", "test role")
    functions.register_pool(pool)
    real_popen = subprocess.Popen
    def launch_worker(cmd, **kwargs):
        assert cmd[:3] == [sys.executable, "-m", "agents"], cmd
        return real_popen(
            [sys.executable, "-u", str(directory / "worker.py"), str(directory)],
            **kwargs)
    subprocess.Popen = launch_worker

if mode.startswith("browser"):
    from agents.tools import web_browser as web
    browser = web.get_browser()
    browser.page.goto("data:text/html,<h1>interrupt regression</h1>")
    from agents.tools import functions
    def browser_probe():
        # Accessing page also exercises dead-dispatcher recovery after a hard
        # interruption in the preceding feedback cycle.
        page = browser.page
        print(f"BROWSER_READY_{calls}", flush=True)
        while not (directory / f"release_{calls}").exists():
            page.wait_for_timeout(25)
        assert page.title() == ""
        print(f"BROWSER_FINISHED_{calls}", flush=True)
        return "browser step completed"
    functions.browser_probe = browser_probe

def generate(system, context):
    global calls
    calls += 1
    if mode.startswith("browser") and calls <= 2:
        return f"Browser cycle {calls}\nCommand: browser_probe\nCommand: stdout BROWSER_QUEUE_FINISHED"
    if mode == "repeat" and calls == 2:
        texts = [m["content"] for m in context if m["role"] == "user"]
        assert "terminal feedback" in str(texts), texts
        agent.client.stream_handler.on_stream_token("interrupted partial response")
        print("SECOND_GENERATION_READY", flush=True)
        while True:
            time.sleep(0.01)
    if calls > 1:
        if mode.startswith("subagent"):
            has_result = "SUBAGENT_RESULT" in str(context)
            assert has_result is (mode != "subagent-hard"), context
        texts = [m["content"] for m in context if m["role"] == "user"]
        assert "terminal feedback" in str(texts), texts
        if mode in {"stream", "repeat"}:
            partials = [
                m for m in context
                if m["role"] == "assistant"
                and "interrupted partial response" in str(m["content"])
            ]
            assert len(partials) == (2 if mode == "repeat" else 1), partials
        print("FEEDBACK_ACCEPTED", flush=True)
        return "Command: end_session"
    if mode.startswith("subagent"):
        return (
            "Command: run_agent worker 1 30\n"
            + "`" * 5 + "\nDo the test task.\n" + "`" * 5 + "\n"
            "Command: stdout SUBAGENT_QUEUE_FINISHED"
        )
    if mode == "shell":
        # Keep the child alive after the first foreground-group SIGINT.
        # The second queued tool must NEVER run after the hard interrupt.
        command = (
            f"trap '' INT TERM; echo $$ > {directory}/shell.pid; "
            f"sleep 60 & echo $! > {directory}/descendant.pid; "
            "echo SHELL_READY; wait"
        )
        return (
            'Command: run_console_command "' + command + '"\n'
            'Command: stdout SHOULD_NOT_RUN'
        )
    print("GENERATION_READY", flush=True)
    if mode in {"stream", "repeat"}:
        agent.client.stream_handler.on_stream_token("interrupted partial response")
    while not (directory / "release").exists():
        time.sleep(0.01)
    if mode == "budget":
        agent.client.cost = agent.compute_budget + 1
    return "Command: stdout STEP_FINISHED"

def stream_response(system, context):
    # Exercise the production stream cancellation/partial-text boundary.
    return LLMBackend._run_with_retries(
        agent.client, lambda: generate(system, context))

agent.client.generate_response.side_effect = stream_response
original = signal.getsignal(signal.SIGINT)
try:
    agent.run()
except KeyboardInterrupt:
    print("CANCELLED", flush=True)
finally:
    assert signal.getsignal(signal.SIGINT) is original
    if mode.startswith("browser"):
        web.close_browser()
    print("RUN_FINISHED", flush=True)
"""


class Terminal:
    """Isolated controlling terminal; all waits bounded and failures show output."""

    def __init__(self, script, mode, directory, piped):
        import pty

        self.output = b""
        self.directory = directory
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.execv(sys.executable, [
                sys.executable, "-u", str(script), mode, str(directory),
                "yes" if piped else "no",
            ])

    def send(self, data):
        os.write(self.fd, data)

    def expect(self, text, timeout=8):
        target = text.encode()
        deadline = time.monotonic() + timeout
        while target not in self.output:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                pytest.fail(f"Timed out waiting for {text!r}:\n{self.output.decode(errors='replace')}")
            if select.select([self.fd], [], [], remaining)[0]:
                try:
                    chunk = os.read(self.fd, 65536)
                except OSError as error:
                    if error.errno != errno.EIO:
                        raise
                    chunk = b""
                if not chunk:
                    pytest.fail(f"Exited before {text!r}:\n{self.output.decode(errors='replace')}")
                self.output += chunk

    def close(self):
        # Shell tools own separate sessions, including on a failed test.
        for filename in ("shell.pid", "subagent.pid"):
            pidfile = self.directory / filename
            if pidfile.exists():
                try:
                    os.killpg(int(pidfile.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass
        try:
            os.killpg(self.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.close(self.fd)
        os.waitpid(self.pid, 0)


@pytest.fixture
def terminal(tmp_path):
    script = tmp_path / "terminal_probe.py"
    script.write_text(textwrap.dedent(SCRIPT))
    (tmp_path / "worker.py").write_text(textwrap.dedent(r"""
        import os
        from pathlib import Path
        import signal
        import sys
        import time
        directory = Path(sys.argv[1])
        (directory / "subagent.pid").write_text(str(os.getpid()))
        def interrupted(*args):
            (directory / "child_interrupted").touch()
            sys.exit(130)
        signal.signal(signal.SIGINT, interrupted)
        (directory / "child_ready").touch()
        while not (directory / "release").exists():
            time.sleep(0.01)
        print("SUBAGENT_RESULT", flush=True)
    """))
    children = []

    def start(mode, piped=False):
        child = Terminal(script, mode, tmp_path, piped)
        children.append(child)
        return child

    # The probe is outside the repository; make the checkout importable.
    old = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + (
        os.pathsep + old if old else "")
    try:
        yield start
    finally:
        for child in children:
            child.close()
        if old is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = old


@pytest.mark.parametrize("mode", ["soft", "stream", "shell", "budget"])
@pytest.mark.parametrize("piped", [False, True])
def test_ctrl_c_accepts_feedback_and_resumes(terminal, tmp_path, mode, piped):
    child = terminal(mode, piped)
    child.expect("SHELL_READY" if mode == "shell" else "GENERATION_READY")
    child.send(b"\x03")
    child.expect("will pause after current step")
    if mode in {"stream", "shell"}:
        child.send(b"\x03")
        child.expect("Stopping current work")
    else:
        (tmp_path / "release").touch()
    child.expect("Feedback:")
    assert b"SHOULD_NOT_RUN" not in child.output
    if mode == "shell":
        for filename in ("shell.pid", "descendant.pid"):
            pid = int((tmp_path / filename).read_text())
            stat = Path(f"/proc/{pid}/stat")
            # A killed orphan may briefly await reaping by the container init.
            assert not stat.exists() or stat.read_text().split()[2] == "Z"
    child.send(b"terminal feedback\n")
    child.expect("FEEDBACK_ACCEPTED")
    child.expect("RUN_FINISHED")
    assert b"Traceback" not in child.output, child.output.decode(errors="replace")
    assert b"CANCELLED" not in child.output


@pytest.mark.parametrize("mode", ["soft", "stream", "shell", "budget"])
def test_ctrl_c_at_feedback_exits(terminal, tmp_path, mode):
    child = terminal(mode)
    child.expect("SHELL_READY" if mode == "shell" else "GENERATION_READY")
    child.send(b"\x03")
    child.expect("will pause after current step")
    if mode in {"stream", "shell"}:
        child.send(b"\x03")
        child.expect("Stopping current work")
    else:
        (tmp_path / "release").touch()
    child.expect("Feedback:")
    child.send(b"\x03")
    child.expect("CANCELLED")
    child.expect("RUN_FINISHED")
    assert b"FEEDBACK_ACCEPTED" not in child.output
    assert b"Traceback" not in child.output, child.output.decode(errors="replace")


def test_feedback_can_pause_and_resume_again(terminal):
    child = terminal("repeat")
    child.expect("GENERATION_READY")
    for ready in ("SECOND_GENERATION_READY", "FEEDBACK_ACCEPTED"):
        child.send(b"\x03")
        child.expect("will pause after current step")
        child.send(b"\x03")
        child.expect("Stopping current work")
        child.expect("Feedback:")
        child.send(b"terminal feedback\n")
        # Each cycle must observe fresh output, not a previous prompt.
        child.output = b""
        child.expect(ready)
    child.expect("RUN_FINISHED")
    assert b"Traceback" not in child.output, child.output.decode(errors="replace")


@pytest.mark.parametrize("piped", [False, True])
@pytest.mark.parametrize("hard", [False, True])
@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("exit_at_feedback", [False, True])
def test_browser_interrupt_resets_after_feedback(
        terminal, tmp_path, monkeypatch, piped, hard, persistent,
        exit_at_feedback):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as playwright:
        if not Path(playwright.chromium.executable_path).exists():
            pytest.skip("bundled Chromium not installed")
    monkeypatch.setenv("WEB_CHANNEL", "chromium")
    monkeypatch.setenv("WEB_PROXY", "")
    monkeypatch.setenv("WEB_PROXY_FILE", "")
    monkeypatch.setenv(
        "WEB_BROWSER_PROFILE", str(tmp_path / "profile") if persistent else "")
    child = terminal("browser", piped)
    for cycle in (1, 2):
        child.expect(f"BROWSER_READY_{cycle}")
        child.send(b"\x03")
        child.expect("will pause after current step")
        if hard:
            child.send(b"\x03")
            child.expect("Stopping current work")
        else:
            (tmp_path / f"release_{cycle}").touch()
            child.expect(f"BROWSER_FINISHED_{cycle}")
            child.expect("BROWSER_QUEUE_FINISHED")
        child.expect("Feedback:")
        if hard:
            assert b"BROWSER_QUEUE_FINISHED" not in child.output
        else:
            assert b"Stopping current work" not in child.output
        assert b"TargetClosedError" not in child.output
        child.output = b""
        if cycle == 2 and exit_at_feedback:
            child.send(b"\x03")
            child.expect("CANCELLED")
            break
        child.send(b"terminal feedback\n")
    if not exit_at_feedback:
        child.expect("FEEDBACK_ACCEPTED")
    child.expect("RUN_FINISHED")
    assert b"Traceback" not in child.output, child.output.decode(errors="replace")


@pytest.mark.parametrize("piped", [False, True])
@pytest.mark.parametrize("hard", [False, True])
def test_subagent_obeys_parent_interrupt_stages(terminal, tmp_path, piped, hard):
    child = terminal("subagent-hard" if hard else "subagent", piped)
    deadline = time.monotonic() + 8
    while not (tmp_path / "child_ready").exists():
        assert time.monotonic() < deadline, "sub-agent did not start"
        time.sleep(0.01)
    child.send(b"\x03")
    child.expect("will pause after current step")
    if hard:
        child.send(b"\x03")
        child.expect("Stopping current work")
    else:
        time.sleep(0.15)
        assert not (tmp_path / "child_interrupted").exists()
        (tmp_path / "release").touch()
        child.expect("SUBAGENT_QUEUE_FINISHED")
    child.expect("Feedback:")
    if hard:
        assert b"SUBAGENT_QUEUE_FINISHED" not in child.output
        pid = int((tmp_path / "subagent.pid").read_text())
        assert not Path(f"/proc/{pid}").exists()
    child.send(b"terminal feedback\n")
    child.expect("FEEDBACK_ACCEPTED")
    child.expect("RUN_FINISHED")
    assert b"Traceback" not in child.output, child.output.decode(errors="replace")
    assert b"CANCELLED" not in child.output
