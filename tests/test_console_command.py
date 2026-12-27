"""Tests for run_console_command quote/backtick handling."""
import shutil
import time
import unittest

import pytest

from agents.tools import functions


class TestRunConsoleCommand(unittest.TestCase):
    """Backtick-block scripts must reach the shell verbatim."""

    def test_backtick_content_preserves_escaped_quotes(self):
        script = 'echo "outer \\"inner\\" done"'
        out = functions.run_console_command("", backtick_content=script)
        self.assertIn('outer "inner" done', out)

    def test_multiline_positional_is_verbatim(self):
        out = functions.run_console_command('echo "a \\"b\\" c"\necho line2')
        self.assertIn('a "b" c', out)
        self.assertIn("line2", out)

    def test_legacy_single_line_unescapes(self):
        out = functions.run_console_command('"echo \\"hello\\""')
        self.assertIn("hello", out)

    def test_backtick_heredoc_intact(self):
        script = 'cat <<\'HD\'\nliteral $VAR and "quotes" and \\backslash\nHD'
        out = functions.run_console_command("", backtick_content=script)
        self.assertIn('literal $VAR and "quotes"', out)


@pytest.fixture
def quiet_shell(monkeypatch):
    monkeypatch.setattr(functions, "get_default_shell", lambda: "/bin/bash")
    token = functions._echo_shell_output.set(False)
    try:
        yield
    finally:
        functions._echo_shell_output.reset(token)


def test_shell_stdin_defaults_to_eof_but_accepts_explicit_input(quiet_shell):
    out = functions.run_console_command("read answer || echo EOF")
    assert out.success and out.strip() == "EOF"
    out = functions.run_console_command(
        "", "printf '%s\\n' supplied | { read answer; printf '%s' \"$answer\"; }"
    )
    assert out.success and out == "supplied"


def test_shell_neutralizes_inherited_pagers(quiet_shell, monkeypatch):
    for variable in ("PAGER", "GIT_PAGER", "MANPAGER", "SYSTEMD_PAGER"):
        monkeypatch.setenv(variable, "less")
    out = functions.run_console_command(
        "", """printf '%s ' "$PAGER" "$GIT_PAGER" "$MANPAGER" "$SYSTEMD_PAGER" """
    )
    assert out.success and out.strip() == "cat cat cat cat"


@pytest.mark.parametrize(("script", "expected"), [
    (r"printf '\033[?1049h'", "\x1b[?1049h"),
    (r"printf '\033[?10'; sleep .05; printf '49h'", "\x1b[?1049h"),
    (r"printf 'WARNING: terminal is not fully functional\nPress RETURN to continue '",
     "WARNING: terminal is not fully functional\r\nPress RETURN to continue "),
    (r"printf '\033[7m--More--'", "\x1b[7m--More--"),
    ("printf '%s' '--More--(Next file: example)'", "--More--(Next file: example)"),
    (r"printf 'Vim: Warning: Input is not from a terminal\n'",
     "Vim: Warning: Input is not from a terminal\r\n"),
])
def test_shell_preserves_terminal_like_output(quiet_shell, script, expected):
    out = functions.run_console_command("", f"{script}; sleep .08")
    assert out.success
    assert out == expected


def test_shell_stops_silent_noncanonical_terminal(quiet_shell):
    start = time.monotonic()
    out = functions.run_console_command("", "stty -icanon <&2 && sleep 5")
    assert time.monotonic() - start < 4
    assert not out.success
    assert "git --no-pager diff" in out
    assert "non-interactive or batch" in out
    assert "\x1b" not in out
    assert functions._process is None


@pytest.mark.parametrize(("program", "term"), [
    ("less", "dumb"), ("less", "xterm"),
    ("more", "dumb"), ("more", "xterm"),
    ("vim", "xterm"),
])
def test_real_interactive_programs(quiet_shell, monkeypatch, tmp_path, program, term):
    if not shutil.which(program) or not shutil.which("timeout"):
        pytest.skip(f"{program} or timeout not installed")
    monkeypatch.setenv("TERM", term)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("LESS", raising=False)
    monkeypatch.delenv("MORE", raising=False)
    (tmp_path / "sample").write_text("".join(f"line {i}\n" for i in range(200)))
    monkeypatch.chdir(tmp_path)
    # A timer in the foreground shell keeps a broken detector from hanging
    # the suite; exit status alone cannot satisfy the assertions below.
    command = f"timeout 5 {program} sample"
    out = functions.run_console_command(command)
    assert not out.success
    assert "Interactive terminal commands and pagers" in out


def test_terminal_like_error_preserves_diagnostic_and_exit_status(quiet_shell):
    out = functions.run_console_command("", "echo 'the input device is not a TTY' >&2; exit 1")
    assert not out.success
    assert out == "the input device is not a TTY\r\n"


def test_shell_does_not_match_command_names_in_plain_text(quiet_shell):
    out = functions.run_console_command("", "printf '%s' 'less more vim top'; printf '\\033[31mred\\033[0m'")
    assert out.success
    assert out == "less more vim top\x1b[31mred\x1b[0m"


def test_shell_stops_pipeline_when_terminal_ui_detected(quiet_shell, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = functions.run_console_command(
        "",
        r"""
        (sleep .2; touch orphan-ran) &
        printf 'piped input\n' | { cat; stty -icanon <&2 && sleep 5; }
        wait
        """,
    )
    assert not out.success
    assert "Interactive terminal" in out
    time.sleep(.25)
    assert not (tmp_path / "orphan-ran").exists()
