"""
Cerebras backend.

Implements :class:`LLMBackend` by deriving from
:class:`.openai_compat_backend.OpenAICompatBackend` and pointing it at the
Cerebras Inference API via the official ``cerebras_cloud_sdk``
(``pip install cerebras_cloud_sdk``).

Cerebras specifics (per https://inference-docs.cerebras.ai)
-----------------------------------------------------------
* OpenAI-compatible **chat completions** endpoint at
  ``https://api.cerebras.ai`` (overridable via ``base_url`` or the
  ``CEREBRAS_BASE_URL`` env var the SDK already honours).
* API key via the ``CEREBRAS_API_KEY`` environment variable.
* Reasoning is configurable per call with ``reasoning_effort``
  (``none`` / ``low`` / ``medium`` / ``high``) and returned separately in
  ``choices[0].delta.reasoning`` / ``message.reasoning``.  This backend
  streams those reasoning tokens to the UI (dimmed) and never lets them
  leak into the *visible* conversation text — see the shared base class.
* **Multi-turn reasoning (per the docs' "Multi-turn reasoning and
  clear_thinking" section):** Chat Completions is stateless, so to keep
  the model's own historical thinking, each assistant turn must be
  re-sent with its ``reasoning`` field.  The harness stores the
  per-turn reasoning on the assistant context message (``msg["reasoning"]``,
  populated from the backend's ``last_reasoning`` after every
  generation); this backend's ``_assistant_extras()`` hook echoes it
  back into the request.  ``clear_thinking`` is deliberately never sent:
  omission means the server preserves historical reasoning, which is the
  desired behaviour here (no use case exists for clearing it).
  Note: only reasoning the model actually returned is echoed — if the
  backend is mid-stream or a turn had no reasoning (e.g. effort
  ``none``), no ``reasoning`` field is added, which is also valid.
* ``qwen-3.8-27b`` reasons at ``high`` effort by default; this backend
  keeps that default (it can be lowered/removed per model below).

Pricing (per https://inference-docs.cerebras.ai/support/pricing/, $/1M
tokens):

* ``qwen-3.8-27b`` — input $0.99, output $1.49; context 64k (free) /
  128k (paid); max output 32k (free) / 40k (paid); ~3000 tok/s.
* ``gpt-oss-120b`` — input $0.35, output $0.75; context 65k (free) /
  131k (paid); max output 32k (free) / 40k (paid).

Cerebras' prompt caching is automatic and a *latency* feature — cached
tokens are billed at the full input price (no hit discount), so
``cache_read_cost`` equals ``input_token_cost`` in the table above.
"""

from __future__ import annotations

import os

from ..llm_backend import StreamHandler, map_effort
from .openai_compat_backend import OpenAICompatBackend


class CerebrasBackend(OpenAICompatBackend):
    """Cerebras Inference backend over the official SDK."""

    DEFAULT_BASE_URL = "https://api.cerebras.ai"
    DEFAULT_MODEL = "qwen-3.8-27b"

    # $/1M tokens — https://inference-docs.cerebras.ai/support/pricing/
    #
    # Cerebras' prompt caching is a *latency* feature, not a discount:
    # "Cached tokens are priced the same whether or not the key is set."
    # So cache_read_cost equals the input cost (no hit discount).
    REASONING_FIELD = "reasoning"

    MODEL_PRICING: dict[str, dict[str, float]] = {
        "qwen-3.8-27b": {
            "input_token_cost": 0.99,
            "output_token_cost": 1.49,
            "cache_read_cost": 0.99,
        },
        "gpt-oss-120b": {
            "input_token_cost": 0.35,
            "output_token_cost": 0.75,
            "cache_read_cost": 0.35,
        },
    }

    MODEL_DISPLAY_NAMES: dict[str, str] = {
        "qwen-3.8-27b": "Cerebras Qwen 3.8 27B",
        "gpt-oss-120b": "Cerebras GPT-OSS 120B",
    }

    MODEL_CONTEXT_WINDOWS: dict[str, int] = {
        "qwen-3.8-27b": 128_000,
        "gpt-oss-120b": 131_000,
    }

    # Max output tokens per model (paid tier).  Reasoning tokens count
    # against this budget, so we leave headroom below the model ceiling.
    MODEL_MAX_COMPLETION: dict[str, int] = {
        "qwen-3.8-27b": 40_000,
        "gpt-oss-120b": 40_000,
    }

    # Reasoning effort per model.  ``qwen-3.8-27b`` defaults to ``high``
    # on the server; we keep that.  Set a model to ``None`` to let the
    # server use its own default, or ``"none"`` to disable reasoning.
    # A user ``--effort`` overrides these via map_effort() in
    # _extra_create_kwargs(), clamping to the supported levels so the
    # API never rejects the request.
    MODEL_REASONING_EFFORT: dict[str, str | None] = {
        "qwen-3.8-27b": "high",
        "gpt-oss-120b": "medium",
    }

    #: Effort levels each Cerebras model accepts (Cerebras inference
    #: docs).  gpt-oss cannot disable reasoning, so it has no ``none``.
    MODEL_EFFORT_LEVELS: dict[str, tuple[str, ...]] = {
        "qwen-3.8-27b": ("none", "low", "medium", "high"),
        "gpt-oss-120b": ("low", "medium", "high"),
    }

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str | None = None,
        cache_step: int = 4,
        stream_handler: StreamHandler | None = None,
        temperature: float = 1.0,
        **_kwargs,
    ):
        # Per-model max output (falls back to the class default).
        self.MAX_COMPLETION_TOKENS = (
            self.MODEL_MAX_COMPLETION.get(model, self.MAX_COMPLETION_TOKENS)
        )
        super().__init__(
            model=model,
            base_url=base_url,
            cache_step=cache_step,
            stream_handler=stream_handler,
            temperature=temperature,
            **_kwargs,
        )

    # ── Subclass hooks ───────────────────────────────────────────────

    def _rate_limit_error_class(self) -> type:
        from cerebras.cloud.sdk import RateLimitError
        return RateLimitError

    def _resolve_credentials(self, base_url: str | None) -> tuple[str, str | None]:
        """Read ``CEREBRAS_API_KEY``; fall back to a placeholder for a
        custom (e.g. proxy) base URL with no key set."""
        api_key = os.getenv("CEREBRAS_API_KEY")
        if not api_key:
            if base_url:
                # A custom endpoint (proxy / on-prem) may not require a key.
                api_key = "local"
            else:
                raise Exception("CEREBRAS_API_KEY Environment Variable Unset")
        return api_key, base_url

    def _build_client(self, api_key: str, base_url: str | None):
        """Build the Cerebras SDK client (default base URL if not given)."""
        from cerebras.cloud.sdk import Cerebras
        kwargs: dict = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        return Cerebras(**kwargs)

    def _extra_create_kwargs(self) -> dict:
        """Request the model's configured reasoning effort.

        ``reasoning_effort`` is a Cerebras extension; the shared base only
        sends OpenAI-standard parameters, so it is injected here.  A user
        ``--effort`` (stored on ``self.reasoning_effort``) overrides the
        per-model default; ``map_effort`` clamps it to the levels the
        model actually accepts so the API never rejects the request.
        A value of ``None`` means "let the server use its default" and is
        omitted.
        """
        levels = self.MODEL_EFFORT_LEVELS.get(self.model, ())
        # getattr (not attribute access) so a ``__new__``-constructed test
        # fixture that bypasses ``__init__`` still resolves to the per-model
        # default instead of AttributeError-ing on a missing attr.
        effort = map_effort(
            getattr(self, "reasoning_effort", None), levels,
            self.MODEL_REASONING_EFFORT.get(self.model),
        )
        if effort is None:
            return {}
        # An explicit "none" MUST be sent to disable reasoning — Cerebras
        # applies its own default (high for qwen-3.8-27b) when the
        # parameter is omitted, so a truthiness check would silently
        # ignore a user's --effort none.
        return {"reasoning_effort": effort}

    USE_ASSISTANT_REASONING_EXTRAS = True

    def _assistant_extras(self, message: dict) -> dict:
        """Echo the turn's ``reasoning`` field back into the request.

        Cerebras' chat-completions API is stateless: the only way for a
        reasoning model (e.g. ``qwen-3.8-27b``) to keep its own
        historical thinking across turns is for the client to resend
        each assistant message with the ``reasoning`` field the API
        originally returned for it (docs: "Multi-turn reasoning and
        clear_thinking").  The harness attaches that field to the
        stored assistant context message (see
        :meth:`.agents.Agent._iterate` — it reads the backend's
        ``last_reasoning`` after each generation), so here we simply
        forward it.

        ``clear_thinking`` is intentionally NOT sent: omitting it means
        the server *preserves* the historical reasoning (the default
        and the behaviour we want — there is no use case for clearing
        it).  Only a non-empty field is echoed: a turn with no
        reasoning (e.g. ``reasoning_effort="none"``) sends a plain
        assistant message, exactly as it always has.
        """
        reasoning = message.get("reasoning")
        if reasoning:
            return {"reasoning": reasoning}
        return {}
