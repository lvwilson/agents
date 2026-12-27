"""Harness execution feedback is based on execution, not assistant prose."""

import io
import tempfile
from pathlib import Path
from unittest import mock

import pytest
from rich.console import Console

from agents import ui
from agents.tools import functions, parser
from agents.tools.outcomes import ToolOutput


def rendered_text(console, renderable):
    return "".join(segment.text for segment in console.render(renderable)).rstrip("\n")


def execute(content, **kwargs):
    events = []
    result = parser.process_content(
        content, on_command_status=lambda *event: events.append(event), **kwargs
    )
    return result, events


def test_queued_commands_report_in_execution_order():
    with mock.patch.object(functions, "read_file", return_value="contents"):
        result, events = execute("Command: read_file a\nCommand: read_file b")
    assert result == ("contents\ncontents\n", [])
    assert events == [("read_file", None), ("read_file", True)] * 2


def test_no_execution_has_no_feedback():
    assert execute("plain prose") == (("End.", []), [])


def test_unknown_command_fails():
    result, events = execute("Command: nonexistent_tool")
    assert "Command not found" in result[0]
    assert events == [("nonexistent_tool", None), ("nonexistent_tool", False)]


def test_tool_exception_fails_without_changing_error_result():
    with mock.patch.object(functions, "read_file", side_effect=ValueError("broken")):
        result, events = execute("Command: read_file a")
    assert "Error executing command: broken" in result[0]
    assert events[-1] == ("read_file", False)


def test_blocked_wrapper_does_not_execute():
    with mock.patch.object(functions, "write_file") as write:
        result, events = execute(
            "Command: deep_read write_file x", blocked_commands={"write_file"}
        )
    write.assert_not_called()
    assert "[BLOCKED:" in result[0]
    assert events == [("deep_read", None), ("deep_read", False)]


@pytest.mark.parametrize("script,success", [
    ("exit 7", False),
    ("printf 'Error: this is ordinary output'; exit 0", True),
    ("printf 'looks fine'; exit 2", False),
    ("true", True),
    ("kill -TERM $$", False),
])
def test_shell_status_uses_exit_code(script, success):
    with mock.patch.object(functions, "_get_tty", return_value=io.StringIO()):
        _, events = execute(f'Command: run_console_command "{script}"')
    assert events == [("run_console_command", None), ("run_console_command", success)]


def test_real_file_contents_are_not_errors():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "file.txt"
        path.write_text("Error: this is file content\n")
        result, events = execute(f"Command: read_file {path}")
    assert result[0] == "Error: this is file content\n\n"
    assert events[-1] == ("read_file", True)


def test_missing_file_fails():
    _, events = execute("Command: read_file /nonexistent-command-status-test/file")
    assert events[-1] == ("read_file", False)


def test_deep_read_preserves_explicit_failure():
    with mock.patch.object(functions, "read_file", return_value=ToolOutput("failed", False)):
        result, events = execute("Command: deep_read read_file a")
    assert result == ("failed\n", [])
    assert events[-1] == ("deep_read", False)


def test_failure_survives_truncation():
    with mock.patch.object(functions, "read_file", return_value=ToolOutput("x" * 70000, False)):
        _, events = execute("Command: read_file a")
    assert events[-1] == ("read_file", False)


def test_partial_find_replace_is_failure(tmp_path):
    path = tmp_path / "file"
    path.write_text("old\n")
    fence = chr(96) * 5
    text = (f"Command: find_and_replace {path}\n{fence}\n"
            "<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE\n"
            "<<<<<<< SEARCH\nmissing\n=======\nx\n>>>>>>> REPLACE\n"
            f"{fence}")
    result, events = execute(text)
    assert path.read_text() == "new\n"
    assert "skipped 1" in result[0]
    assert events[-1] == ("find_and_replace", False)


def test_image_load_failure():
    _, events = execute("Command: view_image /missing-image.png")
    assert events[-1] == ("view_image", False)


def test_screenshot_load_failure():
    with mock.patch.object(functions, "view_page", create=True,
                           return_value=("page", __file__)):
        with mock.patch.object(parser, "_load_and_resize_image", return_value=("bad", None)):
            _, events = execute("Command: view_page https://example.com")
    assert events[-1] == ("view_page", False)


def test_interrupt_reports_failure_and_propagates():
    events = []
    with mock.patch.object(functions, "read_file", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            parser.process_content("Command: read_file a",
                                   on_command_status=lambda *args: events.append(args))
    assert events[-1] == ("read_file", False)


def test_feedback_failure_does_not_prevent_execution():
    with mock.patch.object(functions, "read_file", return_value="contents"):
        result = parser.process_content("Command: read_file a",
                                        on_command_status=mock.Mock(side_effect=OSError))
    assert result == ("contents\n", [])


@pytest.mark.parametrize("success,mark", [(True, "✓"), (False, "✗")])
def test_ui_renders_one_literal_command_line_not_stdout(success, mark, capsys):
    output = io.StringIO()
    console = Console(file=output, color_system=None, theme=ui.agent_theme)
    with mock.patch.object(ui, "_get_console", return_value=console):
        ui.print_command_status("tool[red]")
        ui.print_command_status("tool[red]", success)
    assert output.getvalue() == f"  → tool[red] {mark}\n"
    assert capsys.readouterr().out == ""
    assert ui._command_status_live is None


def test_ui_queued_commands_each_get_one_line():
    output = io.StringIO()
    console = Console(file=output, color_system=None, theme=ui.agent_theme)
    with mock.patch.object(ui, "_get_console", return_value=console):
        for name, success in [("read_file", True), ("unknown", False)]:
            ui.print_command_status(name)
            ui.print_command_status(name, success)
    assert output.getvalue() == "  → read_file ✓\n  → unknown ✗\n"


def test_ui_terminal_shows_pending_then_colored_result():
    output = io.StringIO()
    console = Console(file=output, force_terminal=True, color_system="standard",
                      theme=ui.agent_theme)
    with mock.patch.object(ui, "_get_console", return_value=console):
        ui.print_command_status("read_file")
        pending = output.getvalue()
        assert "read_file" in pending
        assert "✓" not in pending
        ui.print_command_status("read_file", True)
    assert "✓" in output.getvalue()
    assert "\x1b[92m" in output.getvalue()


def test_ui_streamed_output_precedes_completed_status():
    output = io.StringIO()
    console = Console(file=output, color_system=None, theme=ui.agent_theme)
    with mock.patch.object(ui, "_get_console", return_value=console):
        ui.print_command_status("run_console_command")
        assert ui._print_command_output("literal [red]output\n")
        ui.print_command_status("run_console_command", True)
    assert output.getvalue() == "literal [red]output\n  → run_console_command ✓\n"
    assert not ui._print_command_output("not handled")


@pytest.mark.parametrize("failure", [False, True])
def test_mcp_native_outcome(failure):
    from types import SimpleNamespace
    from agents.tools.mcp_client import MCPManager
    manager = MCPManager.__new__(MCPManager)
    result = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="Error: arbitrary data")],
        structuredContent=None, isError=failure,
    )
    handle = SimpleNamespace(session=SimpleNamespace(call_tool=mock.Mock()))
    with mock.patch.object(manager, "_get_handle", return_value=handle), \
         mock.patch.object(manager, "_run_on", return_value=result):
        text, images = manager.call_tool("server", "tool")
    assert text == "Error: arbitrary data"
    assert text.success is not failure
    with mock.patch.object(functions, "mcp_call", return_value=(text, images)):
        _, events = execute("Command: mcp_call server tool")
    assert events[-1] == ("mcp_call", not failure)


def test_mcp_bad_attachment_fails():
    with mock.patch.object(functions, "mcp_call",
                           return_value=("text", [("bad-image", "image/png")])):
        result, events = execute("Command: mcp_call server tool")
    assert "Image decode failed" in result[0] or "Image resize failed" in result[0]
    assert events[-1] == ("mcp_call", False)


def test_create_image_reported_failure():
    with mock.patch.object(parser, "_create_image",
                           return_value=("Image generation error: failed", [])):
        _, events = execute('Command: create_image "prompt" image.png')
    assert events[-1] == ("create_image", False)


def test_successful_output_with_error_line_is_not_failure():
    with mock.patch.object(functions, "write_file",
                           return_value="file written\nError: content in diff"):
        _, events = execute("Command: write_file a")
    assert events[-1] == ("write_file", True)


def test_real_shell_output_without_newline_keeps_status_separate():
    output = io.StringIO()
    console = Console(file=output, color_system=None, theme=ui.agent_theme)
    with mock.patch.object(ui, "_get_console", return_value=console):
        result = parser.process_content(
            'Command: run_console_command "printf hello"',
            on_command_status=ui.print_command_status,
        )
    assert result == ("hello\n", [])
    assert output.getvalue() == "hello\n  → run_console_command ✓\n"


@pytest.mark.parametrize("success,mark", [(True, "✓"), (False, "✗")])
@pytest.mark.parametrize("name", [
    "run_console_command", "read_file", "web_search", "deep_read", "mcp_call",
    "view_image", "create_image", "unknown",
])
def test_command_spinner_animates_on_right_and_is_replaced(name, success, mark):
    from rich.spinner import Spinner

    output = io.StringIO()
    console = Console(file=output, force_terminal=True, color_system=None,
                      theme=ui.agent_theme)
    with mock.patch.object(ui, "_get_console", return_value=console):
        ui.print_command_status(name)
        live = ui._command_status_live
        try:
            assert live.auto_refresh
            pending = live.get_renderable()
            label, frame = rendered_text(console, pending).rsplit(" ", 1)
            assert label == f"  → {name}"
            assert "\u2800" < frame <= "\u28ff"
            spinner = pending.spinner
            assert isinstance(spinner, Spinner)
            time = console.get_time()
            assert spinner.render(time).plain != spinner.render(time + 0.16).plain
            assert mark not in output.getvalue()
        finally:
            ui.print_command_status(name, success)
        assert rendered_text(console, live.renderable) == f"  → {name} {mark}"
        assert live._refresh_thread is None
    assert mark in output.getvalue()
    assert ui._command_status_live is None


@pytest.mark.parametrize("name", ["run_console_command", "read_file", "web_search"])
def test_command_spinner_refreshes_without_command_output(name):
    import threading

    output = io.StringIO()
    console = Console(file=output, force_terminal=True, color_system=None,
                      theme=ui.agent_theme)
    refreshed = threading.Event()
    original_refresh = ui.Live.refresh

    def refresh(live):
        original_refresh(live)
        if threading.current_thread() is not threading.main_thread():
            refreshed.set()

    with mock.patch.object(ui, "_get_console", return_value=console), \
         mock.patch.object(ui.Live, "refresh", refresh):
        ui.print_command_status(name)
        try:
            assert refreshed.wait(2), "Silent commands must still animate"
        finally:
            ui.print_command_status(name, True)


@pytest.mark.parametrize("name", ["run_console_command", "read_file", "web_search"])
def test_command_interrupt_stops_spinner_and_shows_cross(name):
    output = io.StringIO()
    console = Console(file=output, force_terminal=True, color_system=None,
                      theme=ui.agent_theme)
    running = []

    def interrupt(*args, **kwargs):
        running.append(ui._command_status_live)
        raise KeyboardInterrupt

    with mock.patch.object(ui, "_get_console", return_value=console), \
         mock.patch.object(functions, name, side_effect=interrupt):
        with pytest.raises(KeyboardInterrupt):
            parser.process_content(
                f'Command: {name} "argument"',
                on_command_status=ui.print_command_status,
            )
    assert running[0]._refresh_thread is None
    assert rendered_text(console, running[0].renderable) == f"  → {name} ✗"
    assert ui._command_status_live is None


@pytest.mark.parametrize("nested", [False, True])
def test_queued_command_feedback_is_rendered_and_flushed_before_execution(nested):
    class BufferedOutput(io.StringIO):
        flushed = ""

        def flush(self):
            self.flushed = self.getvalue()
            super().flush()

    output = BufferedOutput()
    console = Console(file=output, force_terminal=True, color_system=None,
                      theme=ui.agent_theme)
    names = ["read_file", "web_search", "run_console_command", "mcp_call"]
    executed = []

    def run(command, blocked_commands):
        # Check at dispatch, not after completion or a background refresh.
        assert f"  → {command.command} " in output.flushed
        executed.append(command.command)
        return "ok\n", [], True

    parent = ui.Live("Waiting", console=console, auto_refresh=False)
    with mock.patch.object(ui, "_get_console", return_value=console), \
         mock.patch.object(parser, "_process_command", side_effect=run):
        if nested:
            parent.start(refresh=True)
        try:
            parser.process_content(
                "\n".join(f"Command: {name}" for name in names),
                on_command_status=ui.print_command_status,
            )
        finally:
            if nested:
                parent.stop()
    assert executed == names
    assert ui._command_status_live is None


@pytest.mark.parametrize("terminal", [False, True])
def test_described_commands_display_labels_and_preserve_arguments(terminal):
    output = io.StringIO()
    console = Console(file=output, force_terminal=terminal, color_system=None,
                      theme=ui.agent_theme)
    read_labels = []

    def read_file(path):
        if terminal:
            pending = ui._command_status_live.get_renderable()
            read_labels.append(rendered_text(console, pending).rsplit(" ", 1)[0])
        return path

    content = (
        'Command: read_file --description "Read [draft] file" "draft file.txt"\n'
        'Command: read_file --description "Read final file" final.txt\n'
        'Command: write_file --description "Replace the draft" draft.txt'
    )
    with mock.patch.object(ui, "_get_console", return_value=console), \
         mock.patch.object(functions, "read_file", side_effect=read_file) as read, \
         mock.patch.object(functions, "write_file") as write:
        result = parser.process_content(parser.filter_content(content),
                                        on_command_status=ui.print_command_status)
    assert result == ("draft file.txt\nfinal.txt\n", [])
    assert read.call_args_list == [mock.call("draft file.txt"), mock.call("final.txt")]
    write.assert_not_called()
    if terminal:
        assert read_labels == ["  → Read [draft] file", "  → Read final file"]
        assert "Read [draft] file ✓" in output.getvalue()
        assert "Read final file ✓" in output.getvalue()
    else:
        assert output.getvalue() == "  → Read [draft] file ✓\n  → Read final file ✓\n"


def test_description_preserves_shell_text_and_payload():
    script = '''"printf '%s' 'a b'"'''
    fence = "`" * 5
    content = (
        f'Command: run_console_command --description "Print a value" {script}\n'
        f'Command: write_file --description "Save a value" "file name"\n'
        f'{fence}text\nvalue\n{fence}'
    )
    with mock.patch.object(functions, "run_console_command", return_value="a b") as shell, \
         mock.patch.object(functions, "write_file", return_value="saved") as write:
        result, events = execute(content)
    shell.assert_called_once_with(script)
    write.assert_called_once_with("file name", "value\n")
    assert result == ("a b\nsaved\n", [])
    assert events == [("Print a value", None), ("Print a value", True),
                      ("Save a value", None), ("Save a value", True)]


def test_described_wrapper_is_still_blocked_and_reports_failure():
    with mock.patch.object(functions, "write_file") as write:
        result, events = execute(
            'Command: deep_read --description "Replace a file" write_file x',
            blocked_commands={"write_file"},
        )
    write.assert_not_called()
    assert "[BLOCKED:" in result[0]
    assert events == [("Replace a file", None), ("Replace a file", False)]


def test_described_end_session_is_still_a_sentinel():
    assert execute('Command: end_session --description "Finish the session"') == (
        ("End.", []), [("Finish the session", None), ("Finish the session", True)]
    )


def test_description_is_bounded_for_display():
    content = 'Command: read_file --description "\x1b' + 'x' * 200 + '" file.txt'
    with mock.patch.object(functions, "read_file", return_value="contents") as read:
        _, events = execute(content)
    read.assert_called_once_with("file.txt")
    assert events == [("x" * 99 + "…", None), ("x" * 99 + "…", True)]


def test_description_only_command_with_crlf():
    with mock.patch.object(functions, "browse_read", return_value="page") as browse:
        result, events = execute('Command: browse_read --description "Read current page"\r\n')
    browse.assert_called_once_with()
    assert result == ("page\n", [])
    assert events == [("Read current page", None), ("Read current page", True)]
