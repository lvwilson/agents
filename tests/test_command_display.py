"""Compact command rendering must not change execution or model context."""

import io
from unittest import mock

import pytest
from rich.console import Console

from agents import agents as app, ui
from agents.tools import parser

FENCE = "`" * 5


@pytest.mark.parametrize("chunk_size", [1, 3, 31, 4096])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_display_filters_only_described_directives_and_payloads(chunk_size, newline):
    legacy = newline.join([
        "Command: write_file legacy.txt",
        FENCE + "text",
        'Command: read_file --description "This is payload data" literal.txt',
        FENCE,
        "",
    ])
    raw = (
        f"Planning{newline}"
        f'Command: write_file --description "Save notes" hidden.txt{newline}'
        f"{FENCE}text{newline}Hidden payload{newline}{FENCE}{newline}"
        f"{legacy}"
        f"More prose{newline}"
        'Command: read_file --description "Read notes" hidden.txt'
    )
    display = parser.CommandDisplayFilter()
    visible = "".join(display.feed(raw[i:i + chunk_size])
                      for i in range(0, len(raw), chunk_size))
    assert visible + display.finish() == f"Planning{newline}{legacy}More prose{newline}"


@pytest.mark.parametrize("show_commands", [False, True])
def test_writing_spinner_tracks_stream_without_changing_buffer(show_commands):
    handler = ui.RichStreamHandler(show_commands=show_commands)
    waiting, writing = mock.Mock(), mock.Mock()
    chunks = [
        "Planning\nCom",
        'mand: write_file --description "Save notes" file.txt\n',
        FENCE + "text\n",
        "hidden payload\n" + FENCE[:2],
        FENCE[2:],
        "\nDone.",
    ]
    with mock.patch.object(ui, "create_spinner", return_value=waiting), \
         mock.patch.object(ui, "create_writing_spinner", return_value=writing) as create, \
         mock.patch.object(ui, "safe_console_print") as render:
        handler.on_stream_start()
        for chunk in chunks[:-2]:
            handler.on_stream_token(chunk)
        create.assert_called_once_with("Save notes")
        writing.start.assert_called_once()
        writing.stop.assert_not_called()
        handler.on_stream_token(chunks[-2])
        writing.stop.assert_called_once()
        handler.on_stream_token(chunks[-1])
        handler.on_stream_end()

    raw = "".join(chunks)
    assert handler.get_buffered_text() == raw
    visible = "".join(call.args[0] for call in render.call_args_list)
    assert visible == (raw if show_commands else "Planning\nDone.")


def test_writing_label_appears_before_the_header_and_payload_finish():
    handler = ui.RichStreamHandler()
    fallback, described = mock.Mock(), mock.Mock()
    with mock.patch.object(ui, "create_spinner"), \
         mock.patch.object(ui, "create_writing_spinner",
                           side_effect=[fallback, described]) as create:
        handler.on_stream_start()
        handler.on_stream_token('Command: write_file --description "Save')
        create.assert_called_once_with("")
        handler.on_stream_token(' notes"')
        create.assert_called_with("Save notes")
        fallback.stop.assert_called_once()
        described.start.assert_called_once()
        handler.on_stream_token(' file.txt\\n' + FENCE + 'text\\npayload')
        assert create.call_count == 2
        described.stop.assert_not_called()
        handler.on_stream_end()
        described.stop.assert_called_once()


def test_writing_indicator_renders_literal_description_before_dots():
    terminal = io.StringIO()
    console = Console(file=terminal, color_system=None)
    with mock.patch.object(ui, "_get_console", return_value=console):
        indicator = ui.create_writing_spinner("Save [notes]")
        console.print(indicator.renderable)
    label, dots = terminal.getvalue().strip().rsplit(" ", 1)
    assert label == "Save [notes] — Writing command…"
    assert len(dots) == 1 and "\u2800" < dots <= "\u28ff"


def test_interrupted_payload_is_not_flushed_into_terminal():
    handler = ui.RichStreamHandler()
    partial = f'Command: write_file --description "Save notes" file\n{FENCE}text\nhidden``'
    with mock.patch.object(ui, "create_spinner"), \
         mock.patch.object(ui, "safe_console_print") as render:
        handler.on_stream_start()
        handler.on_stream_token(partial)
        handler.on_stream_end()
        render.assert_not_called()
    assert handler.get_buffered_text() == partial


@pytest.mark.parametrize("show_commands", [False, True])
def test_shell_echo_control_preserves_results_and_status(show_commands):
    terminal = io.StringIO()
    console = Console(file=terminal, color_system=None, theme=ui.agent_theme)
    text = (
        'Command: deep_read --description "Run hidden command" '
        'run_console_command "printf hidden-output; exit 1"\n'
        'Command: run_console_command "printf legacy-output"'
    )
    with mock.patch.object(ui, "_get_console", return_value=console):
        results, images = parser.process_content(
            text, on_command_status=ui.print_command_status,
            show_commands=show_commands,
        )
    assert results == "hidden-output\nlegacy-output\n"
    assert images == []
    shown = terminal.getvalue()
    assert ("hidden-output" in shown) is show_commands
    assert "  → Run hidden command ✗\n" in shown
    assert "legacy-output\n  → run_console_command ✓\n" in shown


@pytest.mark.parametrize("options, show_commands", [([], False), (["--show-commands"], True)])
def test_cli_forwards_show_commands(options, show_commands):
    with mock.patch.object(app.sys, "stdin", io.StringIO()), \
         mock.patch.object(app, "run_agent", return_value=("Done", True, "test")) as run:
        app.main(["--nogit", *options, "test command display"])
    assert run.call_args.kwargs["show_commands"] is show_commands
