"""Explicit consent before adopting an existing dirty working tree."""

import io
import subprocess
from contextlib import ExitStack
from unittest import mock

import pytest

from agents import agents as module
from agents import ui


@pytest.fixture
def cli():
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(module, "report_home_config"))
        repo = stack.enter_context(mock.patch.object(module, "is_git_repo", return_value=True))
        clean = stack.enter_context(mock.patch.object(
            module, "check_git_clean", return_value=(False, "modified: existing.py")))
        run = stack.enter_context(mock.patch.object(
            module, "run_agent", return_value=("done", True, "sid")))
        stack.enter_context(mock.patch.object(module, "safe_console_print"))
        stack.enter_context(mock.patch.object(module, "print_completion_result"))
        error = stack.enter_context(mock.patch.object(module, "print_error"))
        stdin = stack.enter_context(mock.patch.object(module.sys, "stdin"))
        stdin.isatty.return_value = True
        yield repo, clean, run, error, stdin


def test_continue_keeps_auto_commit_enabled(cli):
    _, _, run, _, _ = cli
    with mock.patch.object(module, "confirm_dirty_repo", return_value=True) as confirm:
        module._main(["task"])
    confirm.assert_called_once_with("modified: existing.py")
    assert run.call_args.kwargs["nogit"] is False


def test_decline_stops_before_agent_startup(cli):
    _, _, run, error, _ = cli
    with mock.patch.object(module, "confirm_dirty_repo", return_value=False):
        with pytest.raises(SystemExit) as exc:
            module._main(["task"])
    assert exc.value.code == 1
    run.assert_not_called()
    assert "--nogit" in error.call_args.args[0]


@pytest.mark.parametrize("mode", ["clean", "outside_repo", "nogit"])
def test_no_confirmation_when_unneeded(cli, mode):
    repo, clean, run, _, _ = cli
    args = ["task"]
    if mode == "clean":
        clean.return_value = (True, "")
    elif mode == "outside_repo":
        repo.return_value = False
    else:
        args.append("--nogit")
    with mock.patch.object(module, "confirm_dirty_repo") as confirm:
        module._main(args)
    confirm.assert_not_called()
    assert run.call_args.kwargs["nogit"] is (mode == "nogit")


@pytest.mark.parametrize("answer, expected", [
    ("y\n", True), ("YES\n", True), (" yes \n", True),
    ("\n", False), ("", False), ("n\n", False), ("continue\n", False),
])
def test_confirmation_requires_explicit_yes(answer, expected):
    terminal = io.StringIO(answer)
    out = io.StringIO()
    with mock.patch("builtins.open", return_value=terminal) as opened, \
            mock.patch.object(ui, "_get_tty", return_value=out):
        assert ui.confirm_dirty_repo("modified: existing.py") is expected
    opened.assert_called_once_with("/dev/tty", "r")
    assert terminal.closed
    text = out.getvalue()
    for disclosure in (
        "existing.py", "staged, unstaged", "untracked", "as its own",
        "model name", "Git author", "before this session", "--nogit", "[y/N]",
    ):
        assert disclosure in text


def test_redirected_stdin_cannot_authorize_continuation():
    stdin = io.StringIO("yes\nthis is task text\n")
    with mock.patch("builtins.open", side_effect=OSError), \
            mock.patch.object(ui.sys, "stdin", stdin), \
            mock.patch.object(ui, "_get_tty", return_value=io.StringIO()):
        assert ui.confirm_dirty_repo("dirty") is False
    assert stdin.tell() == 0
    assert not stdin.closed


def test_terminal_consent_preserves_piped_task_input(cli):
    _, _, run, _, stdin = cli
    stdin.isatty.return_value = False
    stdin.read.return_value = "piped task text"
    with mock.patch("builtins.open", return_value=io.StringIO("yes\n")), \
            mock.patch.object(ui, "_get_tty", return_value=io.StringIO()):
        module._main(["task"])
    assert "piped task text" in run.call_args.args[1]
    assert run.call_args.kwargs["nogit"] is False


def test_interactive_stdin_fallback_is_not_closed():
    stdin = mock.Mock()
    stdin.isatty.return_value = True
    stdin.readline.return_value = "y\n"
    with mock.patch("builtins.open", side_effect=OSError), \
            mock.patch.object(ui.sys, "stdin", stdin), \
            mock.patch.object(ui, "_get_tty", return_value=io.StringIO()):
        assert ui.confirm_dirty_repo("dirty") is True
    stdin.close.assert_not_called()


@pytest.mark.parametrize("error", [EOFError(), OSError("unavailable")])
def test_failed_terminal_read_declines(error):
    terminal = mock.MagicMock()
    terminal.readline.side_effect = error
    with mock.patch("builtins.open", return_value=terminal), \
            mock.patch.object(ui, "_get_tty", return_value=io.StringIO()):
        assert ui.confirm_dirty_repo("dirty") is False
    terminal.close.assert_called_once()


def test_ctrl_c_at_confirmation_exits_130(cli):
    _, _, run, _, _ = cli
    terminal = mock.MagicMock()
    terminal.readline.side_effect = KeyboardInterrupt
    with mock.patch("builtins.open", return_value=terminal), \
            mock.patch.object(ui, "_get_tty", return_value=io.StringIO()), \
            mock.patch.object(module, "print_interrupted") as notice:
        assert module.main(["task"]) == 130
    run.assert_not_called()
    notice.assert_called_once()
    terminal.close.assert_called_once()


def test_finalization_commits_existing_changes_as_model(tmp_path, monkeypatch):
    """Use real Git to check inclusion and authorship, without any LLM calls."""
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=tmp_path, text=True, stderr=subprocess.STDOUT,
        ).strip()

    git("init", "-q")
    git("config", "user.name", "Repository User")
    git("config", "user.email", "user@example.test")
    (tmp_path / "staged.txt").write_text("original\n")
    (tmp_path / "unstaged.txt").write_text("original\n")
    git("add", "-A")
    git("commit", "-qm", "baseline")
    (tmp_path / "staged.txt").write_text("existing staged work\n")
    git("add", "staged.txt")
    (tmp_path / "unstaged.txt").write_text("existing unstaged work\n")
    (tmp_path / "untracked.txt").write_text("existing untracked work\n")
    monkeypatch.chdir(tmp_path)

    agent = mock.Mock()
    agent.context = []
    agent.session_id = "sid"
    agent.model_name = "test-agent-model"
    agent._stats_interrupted = False
    agent._request_episode_summary.return_value = None
    agent.request_commit_message.return_value = "Adopt existing changes"
    with mock.patch.object(module, "Agent", return_value=agent), \
            mock.patch.object(module, "safe_console_print"), \
            mock.patch.object(module, "print_warning") as warning:
        module.run_agent("fake.yaml", "task", 2, save=False)

    notices = [call.args[0] for call in warning.call_args_list]
    assert any("Auto-committed: Adopt existing changes" in text for text in notices)
    for name in ("staged.txt", "unstaged.txt", "untracked.txt"):
        assert f"      {name}" in notices

    assert git("status", "--porcelain") == ""
    assert git("log", "-1", "--format=%an") == "test-agent-model"
    assert git("log", "-1", "--format=%s") == "Adopt existing changes"
    assert set(git("diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD").splitlines()) == {
        "staged.txt", "unstaged.txt", "untracked.txt",
    }
