"""
Anthropic (Claude) backend.

Implements :class:`LLMBackend` using the ``anthropic`` Python SDK.
"""

from __future__ import annotations

import os

from ..llm_backend import (
    LLMBackend,
    StreamHandler,
    RATE_LIMIT,
    TRANSIENT,
    merge_consecutive_messages,
    map_effort,
)


class AnthropicBackend(LLMBackend):
    """Claude backend with streaming, prompt caching, and retry logic."""

    REASONING_FORMAT = "anthropic"

    MODEL_PRICING = {
        "claude-sonnet-4-6":           {"input_token_cost": 3.00, "output_token_cost": 15.00, "cache_read_cost": 0.30},
        "claude-opus-4-6":             {"input_token_cost": 5.00, "output_token_cost": 25.00, "cache_read_cost": 0.50},
        "claude-opus-5":               {"input_token_cost": 5.00, "output_token_cost": 25.00, "cache_read_cost": 0.50},
        "claude-fable-5":              {"input_token_cost": 10.00, "output_token_cost": 50.00, "cache_read_cost": 1.00},
    }

    MODEL_DISPLAY_NAMES = {
        "claude-sonnet-4-6":           "Claude Sonnet 4.6",
        "claude-opus-4-6":             "Claude Opus 4.6",
        "claude-opus-5":               "Claude Opus 5",
        "claude-fable-5":              "Claude Fable 5",
    }

    MODEL_CONTEXT_WINDOWS: dict[str, int] = {
        "claude-sonnet-4-6":           200_000,
        "claude-opus-4-6":             200_000,
        "claude-opus-5":               1_000_000,
        "claude-fable-5":              1_000_000,
    }

    # Max output tokens per model (sync Messages API)
    MODEL_MAX_OUTPUT: dict[str, int] = {
        "claude-sonnet-4-6":           128_000,
        "claude-opus-4-6":             128_000,
        "claude-opus-5":               128_000,
        "claude-fable-5":              128_000,
    }

    # Reviewed current models: numeric/request metadata lives in model_catalog.json.
    # Explicit capabilities avoid guessing thinking support for imported/unknown IDs.
    CURRENT_MODELS = frozenset({
        "claude-fable-5-2", "claude-opus-5-5",
        "claude-sonnet-5-5", "claude-haiku-5-5",
    })
    DEFAULT_THINKING_MODELS = CURRENT_MODELS | {"claude-opus-5", "claude-fable-5"}
    EFFORT_LEVELS: tuple[str, ...] = ()

    # Models that support the thinking extension (reasoning tokens)
    THINKING_MODELS = {
        "claude-sonnet-4-6",
        "claude-opus-4-6",
        "claude-opus-5",
        "claude-fable-5",
    } | CURRENT_MODELS

    # Models that require adaptive thinking type (vs "enabled")
    ADAPTIVE_THINKING_MODELS = {
        "claude-sonnet-4-6",
        "claude-opus-4-6",
        "claude-opus-5",
        "claude-fable-5",
    } | CURRENT_MODELS

    # Models that do not support the temperature parameter
    NO_TEMPERATURE_MODELS = {"claude-fable-5", "claude-opus-5"} | CURRENT_MODELS

    # Thinking budget for "enabled"-mode thinking only.  All current
    # models are adaptive (the model decides how much to think and no
    # budget is sent), so this is dormant unless a non-adaptive model
    # is added — see _thinking_config().
    DEFAULT_THINKING_BUDGET = 8192

    @staticmethod
    def _get_thinking_enabled() -> bool:
        """Check if thinking is enabled via environment variable.

        Set CLAUDE_THINKING_ENABLED=true to enable extended thinking.
        Opts older models into thinking and requests readable summaries on
        default-on models. A false value cannot disable default-on thinking;
        use reasoning effort to reduce its cost.
        """
        env_enabled = os.getenv("CLAUDE_THINKING_ENABLED", "false").lower().strip()
        return env_enabled in ("true", "1", "yes")

    @staticmethod
    def _get_thinking_budget() -> int:
        """Thinking token budget from ``CLAUDE_THINKING_BUDGET``.

        Only sent on "enabled"-mode requests (see :meth:`_thinking_config`);
        adaptive models never carry a budget.
        """
        try:
            budget = int(os.getenv("CLAUDE_THINKING_BUDGET", str(AnthropicBackend.DEFAULT_THINKING_BUDGET)))
            return max(1024, budget)  # API requires minimum 1024 tokens for enabled mode
        except (ValueError, TypeError):
            return AnthropicBackend.DEFAULT_THINKING_BUDGET

    def __init__(
        self,
        model: str = "claude-opus-4-6",
        base_url: str | None = None,
        cache_step: int = 2,
        stream_handler: StreamHandler | None = None,
        temperature: float = 0.6,
        reasoning_effort: str | None = None,
        **_kwargs,
    ):
        super().__init__(model=model, base_url=base_url, stream_handler=stream_handler, temperature=temperature,
                         reasoning_effort=reasoning_effort)

        # Lazy import — only pull in anthropic when this backend is used
        import anthropic as _anthropic
        self._anthropic = _anthropic

        api_key = os.getenv("CLAUDE_API_KEY")

        if base_url:
            if not api_key:
                api_key = "local"
            self._client = _anthropic.Anthropic(api_key=api_key, base_url=base_url)
        else:
            if not api_key:
                raise Exception("CLAUDE_API_KEY Environment Variable Unset")
            self._client = _anthropic.Anthropic(api_key=api_key)

        self.cache_step = cache_step

        # Thinking extension configuration
        self._thinking_summaries = self._get_thinking_enabled()
        self._thinking_enabled = (
            self._thinking_summaries or model in self.DEFAULT_THINKING_MODELS
        )
        self._thinking_budget = self._get_thinking_budget()

        # Whether the model is known to support the thinking API parameter.
        # For known Anthropic models we can send the thinking config to the
        # server.  For local/unknown models we still use event-based
        # streaming (to surface any thinking blocks the server may send)
        # but we don't inject the thinking API parameter — the server may
        # not understand it.
        self._supports_thinking_api = model in self.THINKING_MODELS

        # Use event-based streaming whenever the user has opted in to
        # thinking, regardless of model name.  This lets local models
        # that emit thinking blocks surface them in the UI without
        # requiring the model name to be in THINKING_MODELS.
        #
        # For local models, always use event-based streaming: we cannot
        # know in advance whether the server will emit thinking blocks,
        # and the event-based path handles both thinking and plain-text
        # responses correctly.  Without this, thinking tokens from a
        # local model are silently discarded by ``stream.text_stream``
        # and the UI appears to hang.
        self._use_thinking_stream = self._thinking_enabled or self.is_local

        # Clamp the enabled-mode budget (dormant while every current
        # model is adaptive): budget_tokens must be < max_tokens and
        # reasonable vs context window.
        if self._supports_thinking_api and self._thinking_enabled:
            context_window = self.MODEL_CONTEXT_WINDOWS.get(model, 200_000)
            max_output = self.MODEL_MAX_OUTPUT.get(model, 128_000)
            self._thinking_budget = max(1024, min(
                self._thinking_budget,
                context_window // 4,
                max_output - 1,
            ))

    # ── Prompt-cache helpers ─────────────────────────────────────────

    @staticmethod
    def _has_cache_block(message: dict) -> bool:
        return any("cache_control" in item for item in message.get("content", []))

    @staticmethod
    def _add_cache_block(message: dict) -> None:
        for content_item in message.get("content", []):
            if content_item["type"] == "text":
                content_item["cache_control"] = {"type": "ephemeral"}
                break

    @staticmethod
    def _remove_cache_block(message: dict) -> None:
        for content_item in message.get("content", []):
            content_item.pop("cache_control", None)

    def mark_for_caching(self, message: dict) -> None:
        """Add an Anthropic ``cache_control`` annotation to *message*."""
        self._add_cache_block(message)

    def trim_cache_blocks(self, context: list[dict], max_blocks: int = 2) -> None:
        cached = [m for m in context if m["role"] == "user" and self._has_cache_block(m)]
        while len(cached) > max_blocks:
            self._remove_cache_block(cached.pop(0))

    # ── Cost calculation ─────────────────────────────────────────────

    def calculate_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        cache_creation_tokens: int = 0,
        cache_read_tokens: int = 0,
    ) -> float:
        pricing = self.MODEL_PRICING.get(self.model)
        if pricing is None:
            return 0.0
        input_cost = pricing["input_token_cost"]
        output_cost = pricing["output_token_cost"]
        # Anthropic's input_tokens excludes cache reads/writes. Haiku 5.5's
        # tier boundary includes all three and prices the entire request.
        total_input = input_tokens + cache_creation_tokens + cache_read_tokens
        threshold = pricing.get("long_context_threshold")
        long_context = threshold is not None and total_input > threshold
        input_multiplier = pricing.get("long_input_multiplier", 1) if long_context else 1
        output_multiplier = pricing.get("long_output_multiplier", 1) if long_context else 1
        cost = (
            (input_tokens * input_cost
             + cache_creation_tokens * pricing.get("cache_write_cost", input_cost * 1.25)
             + cache_read_tokens * pricing.get("cache_read_cost", input_cost * 0.10))
            * input_multiplier
            + output_tokens * output_cost * output_multiplier
        ) / 1_000_000
        return cost

    # ── Error classification ─────────────────────────────────────────

    def _classify_error(self, error: Exception) -> str:
        if isinstance(error, self._anthropic.RateLimitError):
            return RATE_LIMIT
        return TRANSIENT

    # ── Message format translation ───────────────────────────────────

    @classmethod
    def _format_messages(cls, context: list[dict], model: str | None = None) -> list[dict]:
        """Convert internal flat image format to Anthropic's nested format.

        The internal format stores images as::

            {"type": "image", "media_type": "image/png", "data": "…"}

        Anthropic expects::

            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "…"}}

        Text blocks and cache_control annotations are passed through unchanged.

        Consecutive same-role messages (produced by harness feedback
        injections) are merged first so strict Anthropic-compatible
        servers that enforce role alternation don't reject the payload.
        """
        context = merge_consecutive_messages(context)
        messages = []
        for msg in context:
            parts = msg.get("content", [])
            translated = []
            native = msg.get("reasoning_context") or {}
            if (msg["role"] == "assistant" and model is not None
                    and native.get("format") == cls.REASONING_FORMAT
                    and native.get("model") == model):
                translated.extend(
                    dict(block) for block in native.get("data", [])
                    if cls._is_native_thinking(block)
                )
            for part in parts:
                if part.get("type") == "image" and "source" not in part:
                    translated.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": part.get("media_type", "image/png"),
                            "data": part.get("data", ""),
                        },
                    })
                else:
                    translated.append(part)
            messages.append({"role": msg["role"], "content": translated})
        return messages

    @staticmethod
    def _is_native_thinking(block: dict) -> bool:
        """Only replay provider-native blocks, never unsigned reasoning text.

        Compatible providers override this policy where signatures are not
        required. Never synthesize a Claude signature.
        """
        return isinstance(block, dict) and (
            (block.get("type") == "thinking"
             and isinstance(block.get("thinking"), str)
             and isinstance(block.get("signature"), str)
             and bool(block["signature"]))
            or (block.get("type") == "redacted_thinking"
                and isinstance(block.get("data"), str) and bool(block["data"]))
        )

    # ── Core: get raw API response with retries ──────────────────────

    def _extra_stream_kwargs(self) -> dict:
        """Extra provider-specific keyword arguments for the stream call.

        Merged into ``stream_kwargs`` by ``_get_response``.  The base
        implementation forwards explicit effort for reviewed catalog models;
        subclasses (e.g. DeepSeek) override it for their own endpoint.
        """
        requested = getattr(self, "reasoning_effort", None)
        if requested is None:
            return {}
        effort = map_effort(requested, self.EFFORT_LEVELS, None)
        if effort is None:
            return {}
        # extra_body works with older SDKs lacking an output_config argument.
        return {"extra_body": {"output_config": {"effort": effort}}}

    def _thinking_config(self) -> dict | None:
        """The ``thinking`` field for the next stream call, or ``None``.

        * Adaptive models (all current Claude models): the model decides
          how much to think — no ``budget_tokens`` is sent.
        * Non-adaptive "enabled" mode (hypothetical future models): the
          clamped budget is sent, so the model must stop thinking at
          ``budget_tokens``.

        Subclasses whose endpoint ignores ``budget_tokens`` (DeepSeek,
        MiniMax) override this to send the bare ``{"type": "enabled"}``
        field.
        """
        if self.model in self.ADAPTIVE_THINKING_MODELS:
            config = {"type": "adaptive"}
            if (self.model in self.DEFAULT_THINKING_MODELS
                    and self._thinking_summaries):
                config["display"] = "summarized"
            return config
        return {"type": "enabled", "budget_tokens": self._thinking_budget}

    def _get_response(self, system_prompt: str, context: list[dict]):
        self.call_count += 1
        sh = self.stream_handler

        # Place a new cache block periodically.
        # Always cache on the first call so the initial task message is
        # written to the prompt cache immediately — without this, call 1
        # sends all message tokens as uncached input and the cache block
        # is only created on call 2 (at 1.25× cost), with reads not
        # benefiting until call 3.
        should_cache = (not self.is_local) and (
            self.call_count == 1 or self.call_count % self.cache_step == 0
        )
        if should_cache:
            for message in reversed(context):
                if message["role"] == "user" and not self._has_cache_block(message):
                    self._add_cache_block(message)
                    break
            self.trim_cache_blocks(context)

        # Pass system prompt as a cacheable content block so it is
        # written to the prompt cache on the first call and read from
        # cache on every subsequent call.
        if self.is_local:
            system_value = system_prompt
        else:
            system_value = [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ]

        # Translate flat image format → Anthropic nested source format.
        api_messages = self._format_messages(context, self.model)

        stream_kwargs = dict(
            model=self.model,
            max_tokens=self.MODEL_MAX_OUTPUT.get(self.model, 128_000),
            system=system_value,
            messages=api_messages,
        )
        send_temperature = (
            self.model not in self.NO_TEMPERATURE_MODELS
            and getattr(self, "SEND_TEMPERATURE", True)
        )
        if send_temperature:
            stream_kwargs["temperature"] = self.temperature

        # Provider-specific extras (e.g. DeepSeek's output_config.effort).
        # The base implementation returns an empty dict.
        stream_kwargs.update(self._extra_stream_kwargs())

        # Send the thinking API parameter only to servers known to
        # support it (Anthropic API with a recognised model name).
        # For local servers we skip this — the server may reject the
        # unknown parameter — but we still use event-based streaming
        # below so that any thinking blocks it sends are surfaced.
        if self._supports_thinking_api and self._thinking_enabled:
            thinking_config = self._thinking_config()
            if thinking_config is not None:
                stream_kwargs["thinking"] = thinking_config
            # Anthropic API requires temperature=1 when thinking is enabled.
            # Only enforce this for the Anthropic API; local servers may
            # not have this constraint.
            if not self.is_local and send_temperature:
                stream_kwargs["temperature"] = 1

        # Current models need no legacy output/caching/interleaving betas.
        if not self.is_local and self.model not in self.DEFAULT_THINKING_MODELS:
            beta_features = ["output-128k-2025-02-19", "prompt-caching-2024-07-31"]
            if self._supports_thinking_api and self._thinking_enabled:
                beta_features.append("interleaved-thinking-2025-05-14")
            stream_kwargs["extra_headers"] = {
                "anthropic-beta": ", ".join(beta_features)
            }

        def attempt():
            with self._client.messages.stream(**stream_kwargs) as stream:
                # Iterate events even without thinking enabled: SDK text_stream
                # hides message_stop, and get_final_message accepts early EOF.
                self._reasoning_stream_complete = False
                # Event-based streaming to handle interleaved thinking
                # + text blocks correctly.  The SDK's MessageStream
                # yields RawMessageStreamEvent objects when iterated.
                # Always observe completion and surface any thinking
                # blocks, including those from unknown local models.
                current_block_type = None
                for event in stream:
                    if event.type == "message_stop":
                        self._reasoning_stream_complete = True
                    if event.type == "content_block_start":
                        new_type = getattr(event.content_block, "type", None)
                        # Handle transitions to/from thinking blocks
                        if new_type == "thinking" and current_block_type != "thinking":
                            sh.on_stream_reasoning_start()
                        elif new_type != "thinking" and current_block_type == "thinking":
                            sh.on_stream_reasoning_end()
                        current_block_type = new_type
                    elif event.type == "content_block_delta":
                        delta = event.delta
                        if current_block_type == "thinking":
                            chunk = getattr(delta, "thinking", "")
                            if chunk:
                                sh.on_stream_reasoning_token(chunk)
                        elif current_block_type == "text":
                            chunk = getattr(delta, "text", "")
                            if chunk:
                                sh.on_stream_token(chunk)
                # Clean up if response ended during a thinking block
                if current_block_type == "thinking":
                    sh.on_stream_reasoning_end()
                response = stream.get_final_message()
            if response:
                return response
            raise Exception("No response received from Anthropic API")

        return self._run_with_retries(attempt)

    def _record_response_usage(self, response) -> None:
        self.last_input_tokens = response.usage.input_tokens
        self.last_output_tokens = response.usage.output_tokens

        cache_creation = getattr(response.usage, "cache_creation_input_tokens", 0) or 0
        cache_read = getattr(response.usage, "cache_read_input_tokens", 0) or 0
        total_input = self.last_input_tokens + cache_creation + cache_read

        self.last_usage_input_tokens = total_input
        self.last_usage_output_tokens = self.last_output_tokens
        self.last_cache_read_tokens = cache_read
        # Anthropic does not normally expose a thinking-token breakdown.
        # Compatible endpoints may supply explicit reasoning usage.
        self.last_reasoning_tokens = (
            getattr(getattr(response.usage, "output_tokens_details", None),
                    "reasoning_tokens", 0)
            or getattr(response.usage, "reasoning_tokens", 0) or 0
        )

        # Note: output_tokens already includes thinking tokens when
        # extended thinking is enabled — no separate addition needed.
        self.last_total_context_tokens = total_input + self.last_output_tokens
        self.peak_context_tokens = max(self.peak_context_tokens, self.last_total_context_tokens)

        self.cost += self.calculate_cost(
            self.last_input_tokens,
            self.last_output_tokens,
            cache_creation,
            cache_read,
        )

        # Track what this call would have cost without caching
        self.cost_without_cache += self.calculate_cost(
            self.last_input_tokens + cache_creation + cache_read,
            self.last_output_tokens,
        )

    # ── Public interface ─────────────────────────────────────────────

    def generate_response(self, system_prompt: str, context: list[dict]) -> str:
        self.last_reasoning_context = {}
        response = self._get_response(system_prompt, context)

        # Surface native tool_use blocks — this harness executes textual
        # Command: lines, not API tool calls, so these would otherwise be
        # silently dropped.  Log them (yellow in the UI) so the user can
        # see the model is emitting commands in the wrong place.
        for block in response.content:
            if getattr(block, "type", None) == "tool_use":
                self._pending_tool_calls.append((
                    getattr(block, "name", "?"),
                    str(getattr(block, "input", "")),
                ))
        self._emit_tool_calls()

        # Collect text from all TextBlock objects in the response.
        # Native thinking is kept separately from visible text so signatures
        # can be replayed without leaking reasoning into command parsing.
        text_parts = []
        for block in response.content:
            if hasattr(block, "text") and block.text:
                text_parts.append(block.text)

        text_content = "".join(text_parts)

        if not text_content:
            # Model returned no text content — provide feedback so the
            # agent knows it must complete its response block.
            content_types = [type(block).__name__ for block in response.content]
            return ("You must include a text response with your response block. "
                    "After calling any tools, you must provide a text response explaining "
                    "what you did and the results. Include your Completion: and Success: "
                    "fields at the end when the task is complete. "
                    f"(Debug: response contained blocks: {content_types})")

        native_blocks = []
        for block in response.content:
            if getattr(block, "type", None) in {"thinking", "redacted_thinking"}:
                if hasattr(block, "model_dump"):
                    data = block.model_dump(mode="json", exclude_none=True)
                    if self._is_native_thinking(data):
                        native_blocks.append(data)
        if native_blocks and getattr(self, "_reasoning_stream_complete", True):
            self.last_reasoning_context = {
                "format": self.REASONING_FORMAT, "model": self.model, "data": native_blocks,
            }
        return text_content
