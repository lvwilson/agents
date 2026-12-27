"""Compact command rendering must not change execution or model context."""

import io
import re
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


def test_writing_indicator_renders_literal_description_with_arrow():
    terminal = io.StringIO()
    console = Console(file=terminal, color_system=None)
    with mock.patch.object(ui, "_get_console", return_value=console):
        indicator = ui.create_writing_spinner("Save [notes]")
        console.print(indicator.renderable)
    assert terminal.getvalue() == "  → Save [notes]\n"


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


def test_live_preview_keeps_written_commands_visible_while_next_is_written():
    terminal = io.StringIO()
    console = Console(file=terminal, force_terminal=True, color_system=None)
    handler = ui.RichStreamHandler()
    first = (
        'Command: write_file --description "Save [notes]" hidden.txt\n'
        f'{FENCE}text\n'
        'Command: read_file --description "Not a command" hidden-data\n'
        f'{FENCE}\n'
    )
    second = 'Command: read_file --description "Read notes"'
    with mock.patch.object(ui, "_get_console", return_value=console):
        handler.on_stream_start()
        try:
            for char in first + second:
                handler.on_stream_token(char)
            preview = handler._queue_preview
            assert handler._preview_rows == [
                ("Save [notes]", "queued"), ("Read notes", "queued"),
            ]
        finally:
            handler.on_stream_end()
    shown = terminal.getvalue()
    assert "  → Save [notes]" in shown
    assert "  → Read notes" in shown
    assert "— Queued" not in shown and "— Writing command…" not in shown
    assert "hidden" not in shown and "Not a command" not in shown
    assert handler.get_buffered_text() == first + second
    assert not preview.is_started


@pytest.mark.parametrize("interrupted", [False, True])
def test_live_batch_updates_duplicate_labels_and_keeps_real_outcomes(interrupted):
    terminal = io.StringIO()
    console = Console(file=terminal, force_terminal=True, color_system="standard",
                      theme=ui.agent_theme)
    text = (
        'Command: write_file --description "Same label" one\n'
        'Command: write_file --description "Same label" two\n'
        'Command: write_file --description "Third item" three\n'
    )
    snapshots = []

    def execute(command, blocked):
        snapshots.append(list(display.rows))
        if len(snapshots) == 1:
            return "first output\n", [], True
        if interrupted:
            raise KeyboardInterrupt
        return "other output\n", [], command.arguments == "three"

    with mock.patch.object(ui, "_get_console", return_value=console), \
         mock.patch.object(parser, "_process_command", side_effect=execute):
        display = ui.CommandBatchDisplay()

        def run():
            with display:
                return parser.process_content(
                    text, on_command_queue=display.queue, on_command_status=display.status,
                )

        if interrupted:
            with pytest.raises(KeyboardInterrupt):
                run()
        else:
            assert run() == ("first output\nother output\nother output\n", [])

    assert snapshots[:2] == [
        [("Same label", "running"), ("Same label", "queued"), ("Third item", "queued")],
        [("Same label", "success"), ("Same label", "running"), ("Third item", "queued")],
    ]
    assert len(snapshots) == (2 if interrupted else 3)
    assert display.rows == [
        ("Same label", "success"), ("Same label", "failed"),
        ("Third item", "skipped" if interrupted else "success"),
    ]
    shown = terminal.getvalue()
    blue_label = "\x1b[94m  → Same label"
    assert f"{blue_label} \x1b[0m\x1b[94m" in shown
    assert f"{blue_label}\x1b[0m\x1b[92m ✓" in shown
    assert f"{blue_label}\x1b[0m\x1b[91m ✗" in shown
    if interrupted:
        assert "  → Third item — Not run" in re.sub(r"\x1b\[[0-9;]*m", "", shown)
    else:
        assert "\x1b[94m  → Third item\x1b[0m\x1b[92m ✓" in shown
    assert "first output" not in shown
    assert not display.live.is_started
    assert ui._active_command_batch.get() is None


def test_execution_queue_reports_rejected_completion_but_not_clipped_commands():
    terminal = io.StringIO()
    console = Console(file=terminal, force_terminal=True, color_system="standard",
                      theme=ui.agent_theme)
    text = (
        'Command: read_file --description "Read one" one\n'
        'Command: read_file --description "Read two" two\n'
        'Command: write_file --description "Clipped" three\n'
        'Command: end_session --description "Finish"\n'
    )
    cleaned, labels = parser.extract_end_session_commands(text)
    with mock.patch.object(ui, "_get_console", return_value=console), \
         mock.patch.object(parser, "_process_command", return_value=("ok\n", [], True)) as execute:
        with ui.CommandBatchDisplay() as display:
            result, _ = parser.process_content(
                parser.filter_content(cleaned), end_session_labels=labels,
                on_command_queue=display.queue, on_command_status=display.status,
            )

    assert display.rows == [
        ("Read one", "success"), ("Read two", "success"), ("Finish", "failed"),
    ]
    assert "\x1b[94m  → Finish\x1b[0m\x1b[91m ✗" in terminal.getvalue()
    assert execute.call_count == 2
    assert result == parser.END_SESSION_REJECTED_NOTICE + "\n" + "ok\nok\n"


@pytest.mark.parametrize("labels", [("Check files",), ("Check files", "Read notes")])
def test_preview_stays_live_through_dispatch(labels):
    terminal = io.StringIO()
    console = Console(file=terminal, force_terminal=True, color_system=None)
    handler = ui.RichStreamHandler()
    text = "\n".join(f'Command: read_file --description "{label}" file' for label in labels)

    def execute(command, blocked):
        assert display.live is preview and preview.is_started
        assert not preview.transient
        return "ok\n", [], True

    with mock.patch.object(ui, "_get_console", return_value=console), \
         mock.patch.object(parser, "_process_command", side_effect=execute):
        with ui.CommandBatchDisplay() as display:
            handler.on_stream_start()
            handler.on_stream_token(text)
            preview = handler._queue_preview
            handler.on_stream_end()
            assert display.live is preview and preview.is_started
            parser.process_content(text, on_command_queue=display.queue,
                                   on_command_status=display.status)
    assert not preview.is_started
    assert display.rows == [(label, "success") for label in labels]
    for label in labels:
        assert f"  → {label} ✓" in terminal.getvalue()


def test_narrow_command_label_does_not_shift_when_status_appears():
    output = io.StringIO()
    console = Console(file=output, width=21, force_terminal=True, color_system=None)
    for state in ("writing", "queued", "running", "success", "failed"):
        console.print(ui._CommandRow("Read 日本語 notes with a long title", state))
    writing, queued, running, success, failed = output.getvalue().splitlines()
    assert writing == queued
    assert queued.startswith("  → ") and queued.endswith("…")
    assert running[:-2] == success[:-2] == failed[:-2] == queued
    assert "\u2800" < running[-1] <= "\u28ff"
    assert success.endswith(" ✓") and failed.endswith(" ✗")


def test_abandoned_stream_preview_is_cleared_without_outcome():
    terminal = io.StringIO()
    console = Console(file=terminal, force_terminal=True, color_system=None)
    handler = ui.RichStreamHandler()
    with mock.patch.object(ui, "_get_console", return_value=console):
        with ui.CommandBatchDisplay():
            handler.on_stream_start()
            handler.on_stream_token('Command: read_file --description "Read notes" file')
            preview = handler._queue_preview
            handler.on_stream_end()
            assert preview.is_started
    assert not preview.is_started
    assert "Not run" not in terminal.getvalue()
