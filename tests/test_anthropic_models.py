"""Reviewed current Claude models; all inference is mocked or in-process HTTP."""
import json
from types import SimpleNamespace as NS
from unittest import mock

import httpx
import pytest
from anthropic import Anthropic
from anthropic.types import TextBlock, ThinkingBlock

from agents import model_catalog as catalog
from agents.backends import list_available_models
from agents.backends.anthropic_backend import AnthropicBackend
from agents.backends.openai_compat_backend import OpenAICompatBackend
from agents.cli.models_cli import main


MODELS = [
    ("claude-fable-5-2", "Claude Fable 5.2", 8, 40, .2, 10),
    ("claude-opus-5-5", "Claude Opus 5.5", 4, 20, .2, 5),
    ("claude-sonnet-5-5", "Claude Sonnet 5.5", 2, 10, .1, 2.5),
    ("claude-haiku-5-5", "Claude Haiku 5.5", .1, .5, .01, .125),
]


@pytest.fixture(autouse=True)
def isolated_catalog(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_MODEL_CATALOG", str(tmp_path / "catalog.json"))
    monkeypatch.setenv("CLAUDE_API_KEY", "test")
    monkeypatch.delenv("CLAUDE_THINKING_ENABLED", raising=False)


@pytest.fixture(params=MODELS, ids=[r[0] for r in MODELS])
def spec(request):
    return request.param


def make_backend(model, **kwargs):
    with mock.patch("anthropic.Anthropic"):
        return AnthropicBackend(model=model, **kwargs)


def attach_stream(backend):
    stream = mock.MagicMock()
    stream.__iter__.return_value = iter([
        NS(type="content_block_start", content_block=NS(type="thinking")),
        NS(type="content_block_delta", delta=NS(thinking="summary")),
        NS(type="content_block_start", content_block=NS(type="text")),
        NS(type="content_block_delta", delta=NS(text="OK")),
        NS(type="message_stop"),
    ])
    response = NS(
        content=[
            ThinkingBlock(type="thinking", thinking="", signature="opaque-signature"),
            TextBlock(type="text", text="OK"),
        ],
        usage=NS(input_tokens=400, output_tokens=100,
                 cache_creation_input_tokens=100, cache_read_input_tokens=500),
    )
    stream.get_final_message.return_value = response
    backend._client.messages.stream.return_value.__enter__.return_value = stream
    return response


def test_current_metadata_and_routing(spec):
    from agents.agents import resolve_backend_target
    model, display, inp, out, read, write = spec
    entry = next(r for r in list_available_models("anthropic") if r["model"] == model)
    assert (entry["display"], entry["context"]) == (display, 1_000_000)
    assert (entry["input_cost"], entry["output_cost"], entry["cache_read_cost"]) == (
        inp, out, read)
    assert resolve_backend_target(model_name=model) == ("anthropic", model, None)
    assert resolve_backend_target(model_name=model, cli_online=True) == (
        "anthropic", model, None)
    assert resolve_backend_target(config_model=model, config_provider="cerebras") == (
        "anthropic", model, None)
    b = make_backend(model)
    assert b.display_name == display
    assert b.context_window_size == 1_000_000
    assert b.MODEL_MAX_OUTPUT[model] == 128_000
    assert b.MODEL_PRICING[model]["cache_write_cost"] == write
    assert model not in AnthropicBackend.MODEL_PRICING
    assert model not in AnthropicBackend.MODEL_MAX_OUTPUT


@pytest.mark.parametrize("rank", [None, 0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("summaries", [False, True])
def test_request_stream_and_usage(spec, rank, summaries, monkeypatch):
    model, _, inp, out, read, write = spec
    monkeypatch.setenv("CLAUDE_THINKING_ENABLED", str(summaries))
    monkeypatch.setenv("CLAUDE_THINKING_BUDGET", "999999")
    b = make_backend(model, reasoning_effort=rank, temperature=.3)
    attach_stream(b)
    assert b.generate_response("system", [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]},
    ]) == "OK"
    kwargs = b._client.messages.stream.call_args.kwargs
    assert kwargs["model"] == model
    assert kwargs["max_tokens"] == 128_000
    assert kwargs["thinking"] == (
        {"type": "adaptive", "display": "summarized"} if summaries
        else {"type": "adaptive"})
    assert not {"temperature", "top_p", "top_k", "extra_headers"} & kwargs.keys()
    if rank is None:
        assert "extra_body" not in kwargs  # Preserve model-specific server effort.
    else:
        expected = ("low", "low", "medium", "high", "xhigh", "max")[rank]
        assert kwargs["extra_body"] == {"output_config": {"effort": expected}}
    assert kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert kwargs["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert b.stream_handler.get_buffered_text() == "OK"
    assert b.stream_handler.get_buffered_reasoning() == "summary"
    assert b.last_usage_input_tokens == 1000
    assert b.last_usage_output_tokens == 100
    assert b.last_total_context_tokens == 1100
    assert b.last_cache_read_tokens == 500
    assert b.cost == pytest.approx((400*inp + 100*write + 500*read + 100*out)/1e6)
    assert b.cost_without_cache == pytest.approx((1000*inp + 100*out)/1e6)
    native = b.last_reasoning_context
    assert native == {
        "format": "anthropic", "model": model,
        "data": [{"type": "thinking", "thinking": "", "signature": "opaque-signature"}],
    }
    replay = b._format_messages([{
        "role": "assistant", "content": [{"type": "text", "text": "OK"}],
        "reasoning_context": native,
    }], model)
    assert replay[0]["content"][0] == native["data"][0]


@pytest.mark.parametrize("total,multiplier", [(99999, 1), (100000, 1), (100001, 5)])
@pytest.mark.parametrize("cached,written", [(0, 0), (90000, 0), (0, 90000), (60000, 30000)])
def test_haiku_tier_includes_all_input(total, multiplier, cached, written):
    b = make_backend("claude-haiku-5-5")
    expected = ((total-cached-written)*.1 + cached*.01 + written*.125 + 100*.5)
    assert b.calculate_cost(total-cached-written, 100, written, cached) == pytest.approx(
        expected * multiplier / 1e6)
    b._record_response_usage(NS(usage=NS(
        input_tokens=total-cached-written, output_tokens=100,
        cache_creation_input_tokens=written, cache_read_input_tokens=cached)))
    assert b.cost == pytest.approx(expected * multiplier / 1e6)
    assert b.cost_without_cache == pytest.approx((total*.1 + 100*.5)*multiplier/1e6)


def test_non_haiku_models_have_no_long_context_surcharge(spec):
    model, _, inp, out, read, write = spec
    if model == "claude-haiku-5-5":
        return
    b = make_backend(model)
    assert b.calculate_cost(700000, 100, 10000, 10000) == pytest.approx(
        (700000*inp + 10000*write + 10000*read + 100*out)/1e6)


@pytest.mark.parametrize("base_url", [None, "https://proxy.example/anthropic"])
@pytest.mark.parametrize("summaries", [False, True])
def test_real_sdk_serializes_new_fields(spec, base_url, summaries, monkeypatch):
    """Exercise the installed SDK and SSE parser without contacting a provider."""
    model = spec[0]
    monkeypatch.setenv("CLAUDE_THINKING_ENABLED", str(summaries))
    captured = []

    def handler(request):
        captured.append(json.loads(request.content))
        events = [
            ("message_start", {"message": {
                "id": "msg_test", "type": "message", "role": "assistant",
                "model": model, "content": [], "stop_reason": None,
                "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 0},
            }}),
            ("content_block_start", {"index": 0, "content_block": {
                "type": "thinking", "thinking": "", "signature": ""}}),
            ("content_block_delta", {"index": 0, "delta": {
                "type": "thinking_delta", "thinking": ""}}),
            ("content_block_delta", {"index": 0, "delta": {
                "type": "signature_delta", "signature": "opaque-signature"}}),
            ("content_block_stop", {"index": 0}),
            ("content_block_start", {"index": 1, "content_block": {
                "type": "text", "text": ""}}),
            ("content_block_delta", {"index": 1, "delta": {
                "type": "text_delta", "text": "OK"}}),
            ("content_block_stop", {"index": 1}),
            ("message_delta", {"delta": {"stop_reason": "end_turn", "stop_sequence": None},
                               "usage": {"output_tokens": 1}}),
            ("message_stop", {}),
        ]
        body = "".join(
            f"event: {event}\ndata: {json.dumps(dict(type=event, **data))}\n\n"
            for event, data in events)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body)

    b = make_backend(model, base_url=base_url, reasoning_effort="xhigh")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with Anthropic(api_key="test", http_client=client,
                       **({"base_url": base_url} if base_url else {})) as sdk:
            b._client = sdk
            assert b.generate_response("system", [
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            ]) == "OK"
    payload, = captured
    assert payload["output_config"] == {"effort": "xhigh"}
    assert payload["thinking"] == (
        {"type": "adaptive", "display": "summarized"} if summaries
        else {"type": "adaptive"})
    assert b.last_reasoning_context["data"] == [
        {"type": "thinking", "thinking": "", "signature": "opaque-signature"}]
    assert payload["max_tokens"] == 128000
    assert payload["stream"] is True
    assert "temperature" not in payload


def test_overlay_applies_output_effort_temperature_and_prices_without_class_mutation():
    model = "claude-haiku-5-5"
    catalog.apply_catalog([{
        "provider": "anthropic", "model": model, "max_output": 4096,
        "effort_levels": ["low", "high"],
        "pricing": {"input_token_cost": 1, "output_token_cost": 2, "cache_read_cost": .3,
                    "cache_write_cost": 1.5},
    }])
    b = make_backend(model, reasoning_effort="max")
    assert b.MODEL_MAX_OUTPUT[model] == 4096
    attach_stream(b)
    b.generate_response("system", [])
    assert b._client.messages.stream.call_args.kwargs["max_tokens"] == 4096
    assert b._extra_stream_kwargs() == {"extra_body": {"output_config": {"effort": "high"}}}
    assert b.calculate_cost(200000, 100, 100, 100) == pytest.approx(
        (200000 + 200 + 150 + 30)/1e6)
    assert model not in AnthropicBackend.MODEL_MAX_OUTPUT


def test_unknown_anthropic_model_does_not_gain_thinking_or_effort():
    b = make_backend("unknown-local", base_url="http://localhost:8000",
                     reasoning_effort="max")
    attach_stream(b)
    b.generate_response("system", [])
    kwargs = b._client.messages.stream.call_args.kwargs
    assert "thinking" not in kwargs
    assert "extra_body" not in kwargs
    assert kwargs["temperature"] == .6


def test_generic_local_backend_does_not_inherit_claude_metadata():
    with mock.patch("openai.OpenAI"):
        b = OpenAICompatBackend(model="claude-haiku-5-5", base_url="http://localhost:8000")
    assert b.context_window_size != 1_000_000
    assert not b.MODEL_PRICING.get(b.model)


def test_cli_lists_current_and_retains_existing_models(capsys):
    main(["list", "--provider", "anthropic"])
    entries = json.loads(capsys.readouterr().out)
    ids = {r["model"] for r in entries}
    assert {r[0] for r in MODELS} <= ids
    assert {"claude-sonnet-4-6", "claude-opus-4-6", "claude-opus-5", "claude-fable-5"} <= ids


@pytest.mark.parametrize("model", ["claude-opus-5", "claude-fable-5"])
@pytest.mark.parametrize("summaries", [False, True])
def test_retained_default_thinking_models_never_reinsert_temperature(model, summaries, monkeypatch):
    monkeypatch.setenv("CLAUDE_THINKING_ENABLED", str(summaries))
    b = make_backend(model)
    attach_stream(b)
    b.generate_response("system", [])
    kwargs = b._client.messages.stream.call_args.kwargs
    assert kwargs["thinking"]["type"] == "adaptive"
    assert "budget_tokens" not in kwargs["thinking"]
    assert "temperature" not in kwargs


def test_anthropic_overlay_can_disable_temperature_without_enabling_thinking():
    catalog.apply_catalog([{
        "provider": "anthropic", "model": "custom-model",
        "send_temperature": False, "max_output": 2048,
    }])
    with pytest.warns(RuntimeWarning, match="Pricing unknown for anthropic/custom-model"):
        b = make_backend("custom-model", base_url="http://localhost:8000")
    attach_stream(b)
    b.generate_response("system", [])
    kwargs = b._client.messages.stream.call_args.kwargs
    assert kwargs["max_tokens"] == 2048
    assert not {"temperature", "thinking", "extra_body"} & kwargs.keys()
