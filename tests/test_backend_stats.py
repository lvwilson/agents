"""Per-API-call usage events, independent of persistence and agent step metrics."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from agents.llm_backend import EmptyResponseError, LLMBackend
from agents.backends.anthropic_backend import AnthropicBackend
from agents.backends.deepseek_backend import DeepSeekBackend
from agents.backends.minimax_backend import MinimaxBackend
from agents.backends.openai_backend import OpenAIBackend
from agents.backends.openai_compat_backend import OpenAICompatBackend
from agents.backends.cerebras_backend import CerebrasBackend
from agents.backends.kimi_backend import KimiBackend
from agents.backends.gemini_backend import GeminiBackend


CASES = [
    (AnthropicBackend, "claude-sonnet-4-6"),
    (DeepSeekBackend, "deepseek-v4-pro"),
    (MinimaxBackend, "MiniMax-M2.5"),
    (OpenAIBackend, "gpt-5.2"),
    (OpenAICompatBackend, "test"),
    (CerebrasBackend, "qwen-3-235b-a22b-instruct-2507"),
    (KimiBackend, "kimi-k3"),
    (GeminiBackend, "gemini-3-flash-preview"),
]


def backend(cls, model):
    obj = cls.__new__(cls)
    LLMBackend.__init__(obj, model, base_url="http://localhost:8000")
    obj.TRANSIENT_RETRY_DELAY = 0
    obj._rate_limit_exceptions = ()
    return obj


def result_for(obj, reasoning=True):
    extra = {"reasoning_tokens": 7} if reasoning else {}
    if isinstance(obj, AnthropicBackend):
        return NS(usage=NS(input_tokens=70, output_tokens=20,
                           cache_creation_input_tokens=10,
                           cache_read_input_tokens=20, **extra))
    if isinstance(obj, GeminiBackend):
        return "ok", NS(prompt_token_count=100, candidates_token_count=13,
                        thoughts_token_count=7 if reasoning else 0,
                        cached_content_token_count=20)
    if isinstance(obj, OpenAIBackend):
        return "ok", NS(input_tokens=100, output_tokens=20,
                        input_tokens_details=NS(cached_tokens=20, cache_creation_tokens=10),
                        output_tokens_details=NS(**extra))
    return "ok", NS(prompt_tokens=100, completion_tokens=20,
                    prompt_tokens_details=NS(cached_tokens=20),
                    completion_tokens_details=NS(**extra))


@pytest.mark.parametrize("cls,model", CASES)
def test_inclusive_usage_and_cost_delta(cls, model):
    obj = backend(cls, model)
    assert obj.usage_callback is None
    assert obj.last_cache_read_tokens == obj.last_reasoning_tokens == 0
    events = []
    obj.usage_callback = events.append
    obj.cost = 2.0
    raw = result_for(obj)
    assert obj._run_with_retries(lambda: raw) is raw
    assert len(events) == 1
    event = events[0]
    assert event == {
        "cost": obj.cost - 2.0,
        "input_tokens": 100,
        "cache_read_tokens": 20,
        "output_tokens": 20,
        "reasoning_tokens": 7,
        "model": model,
        "provider": cls.__name__,
    }
    assert obj.total_output_tokens == 0  # no record_step_metrics required
    assert obj.last_usage_input_tokens == 100
    assert obj.last_usage_output_tokens == 20
    if isinstance(obj, AnthropicBackend):
        assert obj.last_input_tokens == 70  # existing display/billing semantics
        expected = obj.calculate_cost(70, 20, 10, 20)
    elif isinstance(obj, GeminiBackend):
        expected = obj.calculate_cost(80, 20, cache_read_tokens=20)
    elif isinstance(obj, OpenAIBackend):
        expected = obj.calculate_cost(100, 20, 10, 20)
    else:
        expected = obj.calculate_cost(100, 20, cache_read_tokens=20)
    assert event["cost"] == pytest.approx(expected)
    assert obj.last_total_context_tokens == 120


@pytest.mark.parametrize("cls,model", CASES)
def test_reasoning_not_estimated_when_unavailable(cls, model):
    obj = backend(cls, model)
    obj.last_reasoning_tokens = 999
    events = []
    obj.usage_callback = events.append
    obj._run_with_retries(lambda: result_for(obj, reasoning=False))
    assert events[0]["reasoning_tokens"] == 0


@pytest.mark.parametrize("cls,model", CASES[3:])
def test_missing_usage_zeroes_events_not_display(cls, model):
    obj = backend(cls, model)
    events = []
    obj.usage_callback = events.append
    obj._run_with_retries(lambda: result_for(obj))
    previous_cost = obj.cost
    previous_display = (obj.last_input_tokens, obj.last_output_tokens,
                        obj.last_total_context_tokens)
    obj._run_with_retries(lambda: ("ok", None))
    assert events[-1] == {
        "cost": 0, "input_tokens": 0, "cache_read_tokens": 0,
        "output_tokens": 0, "reasoning_tokens": 0,
        "model": model, "provider": cls.__name__,
    }
    assert obj.cost == previous_cost
    assert (obj.last_input_tokens, obj.last_output_tokens,
            obj.last_total_context_tokens) == previous_display


def test_retry_resets_counters_and_reports_only_success():
    obj = backend(OpenAICompatBackend, "test")
    events = []
    obj.usage_callback = events.append
    attempts = []

    def attempt():
        attempts.append(True)
        assert obj.last_usage_input_tokens == 0
        assert obj.last_usage_output_tokens == 0
        assert obj.last_cache_read_tokens == 0
        assert obj.last_reasoning_tokens == 0
        if len(attempts) == 1:
            obj.last_usage_input_tokens = 500
            obj.last_usage_output_tokens = 500
            obj.last_cache_read_tokens = 500
            obj.last_reasoning_tokens = 500
            raise RuntimeError("temporary transport failure")
        return "ok", None

    obj._run_with_retries(attempt)
    assert len(attempts) == 2
    assert len(events) == 1
    assert events[0]["input_tokens"] == events[0]["output_tokens"] == 0


def test_failed_attempts_never_emit_events():
    obj = backend(OpenAICompatBackend, "test")
    obj.usage_callback = Mock()
    attempt = Mock(side_effect=RuntimeError("transport failure"))
    with pytest.raises(Exception, match="Maximum retries"):
        obj._run_with_retries(attempt)
    assert attempt.call_count == obj.MAX_ERROR_RETRIES
    obj.usage_callback.assert_not_called()


def test_callback_failure_is_warning_not_api_retry(caplog):
    obj = backend(OpenAICompatBackend, "test")
    obj.usage_callback = Mock(side_effect=RuntimeError("stats unavailable"))
    attempt = Mock(return_value=result_for(obj))
    assert obj._run_with_retries(attempt)[0] == "ok"
    attempt.assert_called_once()
    obj.usage_callback.assert_called_once()
    assert "usage_callback failed" in caplog.text


@pytest.mark.parametrize("text", ["summary", "commit message", ""])
def test_compat_stream_reports_internal_and_reasoning_only_calls(text):
    obj = backend(OpenAICompatBackend, "test")
    obj._rate_limit_exceptions = ()
    usage = result_for(obj)[1]
    events = []
    obj.usage_callback = events.append
    create = Mock(return_value=iter([
        NS(choices=[NS(delta=NS(content=text), finish_reason="stop")]),
        NS(choices=[], usage=usage),
    ]))
    obj._client = NS(chat=NS(completions=NS(create=create)))
    if text:
        assert obj.generate_response("internal request", []) == text
    else:
        with pytest.raises(EmptyResponseError):
            obj.generate_response("internal request", [])
    create.assert_called_once()
    assert len(events) == 1
    assert events[0]["input_tokens"] == 100
    assert events[0]["reasoning_tokens"] == 7
    assert obj.total_output_tokens == 0


@pytest.mark.parametrize("cls,model", [
    (OpenAIBackend, "gpt-5.2"),
    (GeminiBackend, "gemini-3-flash-preview"),
    (AnthropicBackend, "claude-sonnet-4-6"),
])
def test_provider_streams_finalize_usage_before_callback(cls, model):
    obj = backend(cls, model)
    events = []
    obj.usage_callback = events.append
    if cls is OpenAIBackend:
        obj.MAX_COMPLETION_TOKENS = 100
        obj._client = NS(responses=NS(create=Mock(return_value=iter([
            NS(type="response.output_text.delta", delta="ok"),
            NS(type="response.completed",
               response=NS(usage=result_for(obj)[1], output=[])),
        ]))))
    elif cls is GeminiBackend:
        obj._types = NS(GenerateContentConfig=lambda **kw: NS(**kw))
        obj._client = NS(models=NS(generate_content_stream=Mock(
            return_value=iter([NS(text="ok", usage_metadata=result_for(obj)[1])])
        )))
    else:
        obj._supports_thinking_api = False
        obj._thinking_enabled = False
        response = result_for(obj)
        response.content = [NS(type="text", text="ok")]
        stream = Mock()
        stream.__iter__ = Mock(return_value=iter([NS(type="message_stop")]))
        stream.get_final_message.return_value = response
        manager = Mock()
        manager.__enter__ = Mock(return_value=stream)
        manager.__exit__ = Mock(return_value=False)
        obj._client = NS(messages=NS(stream=Mock(return_value=manager)))
    assert obj.generate_response("summary or commit request", []) == "ok"
    assert len(events) == 1
    assert events[0]["input_tokens"] == 100
    assert events[0]["output_tokens"] == 20
    assert events[0]["reasoning_tokens"] == 7
    assert events[0]["cost"] == obj.cost
def cached_gemini():
    obj = backend(GeminiBackend, "gemini-3-flash-preview")
    obj.is_local = False
    obj.cache_step = 1
    obj._cache_name = None
    obj._cached_msg_count = 0
    obj._cached_system_prompt = None
    obj._cached_prefix_digest = None
    obj._translate_messages = Mock(return_value=["translated"])
    obj._prefix_digest = Mock(return_value="digest")
    obj._types = NS(GenerateContentConfig=lambda **kw: NS(**kw))
    obj._client = NS(
        caches=NS(
            create=Mock(return_value=NS(
                name="cache/1", usage_metadata=NS(total_token_count=1200))),
            delete=Mock(),
        ),
        models=NS(generate_content_stream=Mock(
            side_effect=lambda **kw: iter([
                NS(text="ok", usage_metadata=result_for(obj)[1])
            ])
        )),
    )
    return obj


CACHE_CONTEXT = [
    {"role": "assistant", "content": [{"type": "text", "text": "prefix"}]},
    {"role": "user", "content": [{"type": "text", "text": "next"}]},
]


def test_gemini_storage_and_generation_costs_are_reported_once():
    obj = cached_gemini()
    events = []
    obj.usage_callback = events.append
    assert obj.generate_response("system", CACHE_CONTEXT) == "ok"
    storage, generation = events
    assert storage == {
        "cost": obj._calculate_storage_cost(1200, obj.CACHE_TTL),
        "calls": 0,
        "input_tokens": 0, "cache_read_tokens": 0,
        "output_tokens": 0, "reasoning_tokens": 0,
        "model": obj.model, "provider": "GeminiBackend",
    }
    assert sum(event.get("calls", 1) for event in events) == 1
    assert sum(event["cost"] for event in events) == pytest.approx(obj.cost)
    assert generation["input_tokens"] == 100
    assert generation["cost"] == pytest.approx(
        obj.calculate_cost(80, 20, cache_read_tokens=20))
    # Reuse does not provision or charge storage again.
    assert obj.generate_response("system", CACHE_CONTEXT) == "ok"
    obj._client.caches.create.assert_called_once()
    assert len(events) == 3
    assert sum(event.get("calls", 1) for event in events) == 2
    assert sum(event["cost"] for event in events) == pytest.approx(obj.cost)


@pytest.mark.parametrize("failure", [RuntimeError("transport"), KeyboardInterrupt()])
def test_gemini_storage_survives_failed_or_interrupted_generation(failure):
    from agents.llm_backend import InterruptedResponse

    obj = cached_gemini()
    obj._client.models.generate_content_stream.side_effect = failure
    events = []
    obj.usage_callback = events.append
    expected = InterruptedResponse if isinstance(failure, KeyboardInterrupt) else Exception
    with pytest.raises(expected):
        obj.generate_response("system", CACHE_CONTEXT)
    assert len(events) == 1
    assert events[0]["calls"] == 0
    assert events[0]["cost"] == obj.cost > 0
    obj._client.caches.create.assert_called_once()


def test_gemini_cache_failure_has_no_storage_event():
    obj = cached_gemini()
    obj._client.caches.create.side_effect = RuntimeError("cache unavailable")
    events = []
    obj.usage_callback = events.append
    assert obj.generate_response("system", CACHE_CONTEXT) == "ok"
    assert len(events) == 1
    assert events[0].get("calls", 1) == 1
    assert events[0]["cost"] == obj.cost


def test_gemini_storage_callback_failure_does_not_discard_cache_or_retry(caplog):
    obj = cached_gemini()
    obj.usage_callback = Mock(side_effect=RuntimeError("database unavailable"))
    assert obj.generate_response("system", CACHE_CONTEXT) == "ok"
    assert obj._cache_name == "cache/1"
    obj._client.caches.create.assert_called_once()
    obj._client.models.generate_content_stream.assert_called_once()
    assert obj.usage_callback.call_count == 2
    assert "usage_callback failed" in caplog.text


@pytest.mark.parametrize("reported_tokens", [None, 0])
def test_gemini_storage_fallback_does_not_invent_usage_tokens(reported_tokens):
    obj = cached_gemini()
    obj.last_input_tokens = 4000
    obj.last_usage_input_tokens = 999
    obj.last_reasoning_tokens = 888
    obj._client.caches.create.return_value.usage_metadata = (
        None if reported_tokens is None else NS(total_token_count=reported_tokens)
    )
    events = []
    obj.usage_callback = events.append
    assert obj._create_cache("system", CACHE_CONTEXT)
    assert events[0]["cost"] == obj._calculate_storage_cost(4000, obj.CACHE_TTL)
    assert all(events[0][key] == 0 for key in (
        "calls", "input_tokens", "output_tokens", "cache_read_tokens", "reasoning_tokens"
    ))
    assert obj.last_usage_input_tokens == 999
    assert obj.last_reasoning_tokens == 888

