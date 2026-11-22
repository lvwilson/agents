"""Attention-required feedback is yellow without interpreting user text."""

import io
from functools import partial
from unittest import mock

import pytest
from rich.console import Console
from rich.text import Text

from agents import ui
from agents.cli import commit_cli


@pytest.fixture
def terminal(monkeypatch):
    out = io.StringIO()
    monkeypatch.setattr(ui, "_get_tty", lambda: out)
    monkeypatch.setattr(
        ui, "Console", partial(Console, force_terminal=True,
                               color_system="standard", width=240),
    )
    return out


def assert_yellow(output, expected):
    assert "\x1b[93m" in output
    rendered = Text.from_ansi(output)
    assert expected in rendered.plain
    console = Console()
    start = rendered.plain.index(expected)
    for offset in range(start, start + len(expected)):
        if not rendered.plain[offset].isspace():
            assert rendered.get_style_at_offset(console, offset).color.number == 11


def test_literal_warning_is_yellow_and_flushed(terminal):
    with mock.patch.object(terminal, "flush", wraps=terminal.flush) as flush:
        ui.print_warning("Git [red]literal[/] [file].py", end="")
    assert_yellow(terminal.getvalue(), "Git [red]literal[/] [file].py")
    assert not terminal.getvalue().endswith("\n")
    flush.assert_called()


def test_redirected_warning_is_plain_and_preserves_stream(monkeypatch):
    out = io.StringIO()
    monkeypatch.setattr(ui, "_get_tty", mock.Mock(side_effect=AssertionError))
    ui.print_warning("Git [red]literal[/]", file=out)
    assert out.getvalue() == "Git [red]literal[/]\n"


@pytest.mark.parametrize("kind", ["git", "model"])
def test_confirmation_warning_and_question_are_yellow(terminal, kind):
    with mock.patch("builtins.open", return_value=io.StringIO("yes\n")):
        if kind == "git":
            assert ui.confirm_dirty_repo("modified: [red]file[/].py")
            expected = ("Warning: modified: [red]file[/].py",
                        "Continue and let the agent commit this code as its own? [y/N]")
        else:
            assert ui.confirm_unresolved_model("[red]model[/]", "http://localhost:8000")
            expected = ("Warning: model '[red]model[/]'",
                        "Continue with local fallback? [y/N]")
    for text in expected:
        assert_yellow(terminal.getvalue(), text)


@pytest.mark.parametrize("kind", ["git", "model"])
def test_noninteractive_cancellation_is_yellow(terminal, kind):
    with mock.patch("builtins.open", side_effect=OSError), \
            mock.patch.object(ui.sys, "stdin", io.StringIO("yes\n")):
        if kind == "git":
            assert not ui.confirm_dirty_repo("dirty")
        else:
            assert not ui.confirm_unresolved_model("unknown", "http://localhost")
    assert_yellow(terminal.getvalue(), "No interactive terminal available;")


def test_feedback_prompt_is_yellow(terminal):
    with mock.patch("builtins.open", return_value=io.StringIO("continue\n")):
        assert ui.get_user_feedback() == "continue"
    assert_yellow(terminal.getvalue(), "Feedback:")


def test_plan_approval_prompt_is_yellow(terminal, monkeypatch):
    monkeypatch.setattr(ui, "console", Console(file=terminal, theme=ui.agent_theme))
    with mock.patch("builtins.open", return_value=io.StringIO("yes\n")):
        assert ui.prompt_plan_approval().approved
    assert_yellow(terminal.getvalue(), "Plan approval")


def test_commit_cli_feedback_is_yellow_and_stays_on_stdout(terminal, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr("sys.argv", ["agent-commit", "--all"])
    monkeypatch.setattr(commit_cli, "is_git_repo", lambda _: True)
    monkeypatch.setattr(commit_cli, "get_staged_files", lambda _: [])
    monkeypatch.setattr(commit_cli, "get_all_changed_files", lambda _: ["[red]file[/]"])
    monkeypatch.setattr(commit_cli, "review_and_commit", lambda *a, **k: SimpleNamespace(
        message="[green]literal message[/]", files=["[red]file[/]"],
        model="test-model", email="agent@example.test",
    ))
    out = io.StringIO()
    monkeypatch.setattr(commit_cli.sys, "stdout", out)
    commit_cli.main()
    assert terminal.getvalue() == ""
    for text in ("Committed 1 file(s)", "[red]file[/]", "[green]literal message[/]"):
        assert_yellow(out.getvalue(), text)
