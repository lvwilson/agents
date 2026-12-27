"""Phase-aware textual command execution and lossless Responses replay."""
import copy
import json
from types import SimpleNamespace as NS
from unittest import mock

import pytest
from openai.types.responses import ResponseOutputMessage

from agents.backends.openai_backend import OpenAIBackend
from agents.tools.parser import deduplicate_phase_commands, process_content
from tests.test_native_reasoning import bare, event, failing_stream, reasoning_item

FENCE = "`" * 5


def message(text, phase="commentary", identifier="msg_1"):
    result = {
        "type": "message", "role": "assistant", "id": identifier,
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }
    if phase is not None:
        result["phase"] = phase
    return result


def command(payload="hello"):
    return f"Command: write_file output.txt\n{FENCE}text\n{payload}\n{FENCE}"


def texts(*messages):
    return deduplicate_phase_commands(list(messages))


def test_cross_phase_duplicate_is_executed_once_and_prose_is_retained():
    messages = [
        message("Preparing.\n" + command()),
        message("Done.\n" + command() + "\nFinal explanation.", "final_answer"),
    ]
    before = copy.deepcopy(messages)
    result = deduplicate_phase_commands(messages)
    with mock.patch("agents.tools.parser._execute_command", return_value="ok") as execute:
        process_content(result)
    execute.assert_called_once_with("write_file", "output.txt", "hello\n")
    assert "Preparing." in result and "Done." in result and "Final explanation." in result
    assert result.count("Command: write_file") == 1
    assert messages == before


@pytest.mark.parametrize("phase", [None, "commentary", "final_answer", "unknown"])
def test_repeats_within_a_phase_are_not_removed(phase):
    result = texts(message(command() + "\n" + command(), phase), message(command(), phase))
    assert result.count("Command: write_file") == 3


@pytest.mark.parametrize("phase", [None, "unknown"])
def test_missing_or_unknown_phase_is_not_guessed(phase):
    assert texts(message(command(), phase), message(command(), "final_answer")).count(
        "Command: write_file"
    ) == 2


@pytest.mark.parametrize("first,second", [
    ("commentary", "final_answer"), ("final_answer", "commentary"),
])
def test_unique_commands_in_either_phase_are_retained(first, second):
    result = texts(message(command(), first), message(command("changed"), second))
    assert result.count("Command: write_file") == 2
    with mock.patch("agents.tools.parser._execute_command", return_value="ok") as execute:
        process_content(result)
    assert execute.call_count == 2


def test_arguments_are_significant():
    result = texts(
        message("Command: run_console_command echo 1"),
        message("Command: run_console_command echo 2", "final_answer"),
    )
    assert result.count("Command: run_console_command") == 2


def test_payload_whitespace_is_significant():
    result = texts(message(command("  hello")), message(command("hello"), "final_answer"))
    assert result.count("Command: write_file") == 2


def test_command_looking_payload_lines_are_data():
    payload = "Command: run_console_command do-not-run\nkeep this"
    result = texts(
        message(command(payload)),
        message(command(payload), "final_answer"),
    )
    assert result.count("Command: write_file") == 1
    assert result.count("do-not-run") == 1
    with mock.patch("agents.tools.parser._execute_command", return_value="ok") as execute:
        process_content(result)
    execute.assert_called_once_with("write_file", "output.txt", payload + "\n")


def test_final_only_commands_and_end_session_echo():
    final = "Command: end_session"
    assert texts(message(final), message(final, "final_answer")).count(final) == 1
    assert texts(message("Progress."), message(final, "final_answer")).endswith(final)


def phase_events(messages, reasoning=False, completed=True):
    items = [ResponseOutputMessage.model_validate(m) for m in messages]
    output = [reasoning_item()] if reasoning else []
    for index, item in enumerate(items):
        output.append(item)
        # Split deltas at an arbitrary point, as a real stream would.
        text = item.content[0].text
        yield event("response.output_text.delta", delta=text[:7], output_index=index)
        yield event("response.output_text.delta", delta=text[7:], output_index=index)
        yield event("response.output_item.done", item=item)
    if completed:
        yield event("response.completed", response=NS(output=output, usage=None))


@pytest.mark.parametrize("reasoning", [False, True])
def test_stream_dedup_and_original_phase_replay(reasoning):
    backend = bare(OpenAIBackend, "gpt-6-astra")
    messages = [
        message("Working.\n" + command(), identifier="msg_1"),
        message("Finished.\n" + command() + "\nCommand: read_file output.txt",
                "final_answer", identifier="msg_2"),
    ]
    backend._client.responses.create.side_effect = lambda **kw: phase_events(messages, reasoning)
    result = backend.generate_response("", [])
    assert result.count("Command: write_file") == 1
    assert "Command: read_file output.txt" in result
    # The UI displays raw provider text; execution uses the deduplicated view.
    assert backend.stream_handler.get_buffered_text().count("Command: write_file") == 2
    native = json.loads(json.dumps(backend.last_reasoning_context))
    context = [{
        "role": "assistant", "content": [{"type": "text", "text": result}],
        "reasoning_context": native,
    }]
    before = copy.deepcopy(context)
    wire = backend._format_messages("", context, backend.model)
    assert wire == native["data"]
    replay_messages = [item for item in wire if item["type"] == "message"]
    assert [item["phase"] for item in replay_messages] == ["commentary", "final_answer"]
    assert replay_messages[1]["content"][0]["text"] == messages[1]["content"][0]["text"]
    backend._validate_responses_input(wire)
    assert context == before


def test_message_boundaries_cannot_glue_command_to_prose():
    backend = bare(OpenAIBackend, "gpt-6-astra")
    messages = [message("Progress without newline"), message("Command: read_file x", "final_answer")]
    backend._client.responses.create.side_effect = lambda **kw: phase_events(messages)
    result = backend.generate_response("", [])
    with mock.patch("agents.tools.parser._execute_command", return_value="ok") as execute:
        process_content(result)
    execute.assert_called_once_with("read_file", "x", None)


def test_same_command_in_later_response_is_not_suppressed():
    backend = bare(OpenAIBackend, "gpt-6-astra")
    messages = [message(command()), message(command(), "final_answer", "msg_2")]
    backend._client.responses.create.side_effect = lambda **kw: phase_events(messages)
    for _ in range(2):
        assert backend.generate_response("", []).count("Command: write_file") == 1


def test_retry_publishes_only_successful_messages_and_phases():
    backend = bare(OpenAIBackend, "gpt-6-astra")
    backend._client.responses.create.side_effect = [
        failing_stream(phase_events([message(command("failed"))], completed=False)),
        phase_events([message(command("success"), "final_answer")]),
    ]
    result = backend.generate_response("", [])
    assert "success" in result and "failed" not in result
    assert "failed" not in json.dumps(backend.last_reasoning_context)


def test_uncompleted_stream_does_not_publish_phase_metadata():
    backend = bare(OpenAIBackend, "gpt-6-astra")
    backend._client.responses.create.side_effect = lambda **kw: phase_events(
        [message("partial", "commentary")], completed=False,
    )
    backend.generate_response("", [])
    assert backend.last_reasoning_context == {}


def test_suppressed_echo_does_not_suppress_repeat_in_original_phase():
    result = texts(
        message(command()),
        message(command(), "final_answer"),
        message(command()),
    )
    assert result.count("Command: write_file") == 2


def test_argument_whitespace_is_not_normalized():
    result = texts(
        message("Command: run_console_command echo hello "),
        message("Command: run_console_command echo hello", "final_answer"),
    )
    assert result.count("Command: run_console_command") == 2


def test_done_items_supply_phase_data_when_completed_output_is_unavailable():
    backend = bare(OpenAIBackend, "gpt-6-astra")
    messages = [message(command()), message(command(), "final_answer", "msg_2")]
    backend._client.responses.create.side_effect = lambda **kw: iter([
        *phase_events(messages, completed=False),
        event("response.completed", response=NS(usage=None)),
    ])
    assert backend.generate_response("", []).count("Command: write_file") == 1
    assert [item["phase"] for item in backend.last_reasoning_context["data"]] == [
        "commentary", "final_answer",
    ]


def test_description_does_not_change_cross_phase_command_identity():
    first = 'Command: read_file --description "Read draft" draft.txt'
    second = 'Command: read_file --description "Inspect draft" draft.txt'
    result = texts(message(first), message(second, "final_answer"))
    assert result == first
