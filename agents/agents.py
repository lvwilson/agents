#!/usr/bin/env python3
"""
Agent - An autonomous AI agent with pluggable LLM backends.
"""
# Standard library imports
import argparse
from dataclasses import dataclass
import logging
import os
import platform
import re
import signal
import sys
import time
import traceback
from typing import Callable, Optional
from ipaddress import ip_address
from urllib.parse import urlsplit

# Third-party imports
import yaml

# Tools (command parsing and execution)
from .tools import process_content, filter_content, terminate_process
from .tools import get_default_shell
from .tools.parser import (
    END_SESSION_RE,
    extract_end_session_commands,
)
from .tools import register_llm as _register_summarize_llm
from .tools import register_pool as _register_pool

# Local imports
from .backends import create_backend
from .backends.openai_backend import OpenAIBackend
from .config import (
    PROVIDER_DEFAULT_MODELS,
    load_agent_config,
    report_home_config,
)
from .cli.model_table import print_model_table
from .git_utils import (
    is_git_repo,
    check_git_clean,
    review_and_commit,
    get_all_changed_files,
    build_adoption_context,
)
from .commit_review import (
    _extract_commit_message,  # Backwards-compatible import for callers.
    request_commit_message as review_commit_message,
)
from .memory import (
    format_memory_view,
    add_episode,
    get_episode_count,
    squash_episodes,
    notes_need_compact,
    get_notes,
    MAX_NOTES_CHARS,
    EPISODES_BEFORE_SQUASH,
)
from .session import (
    generate_session_id,
    validate_session_id,
    get_latest_session_for_dir,
    save_session,
    load_session,
)
from .llm_backend import (
    InterruptedResponse,
    EmptyResponseError,
    parse_effort,
)
from .loop_detector import (
    LoopDetector,
    LoopDetectedError,
    LoopGuardedStreamHandler,
)
from .ui import (
    CommandBatchDisplay,
    print_command_status,
    confirm_unresolved_model,
    confirm_dirty_repo,
    RichStreamHandler,
    print_banner,
    print_iteration_header,
    print_summary,
    print_completion_result,
    print_context_used,
    print_budget_warning,
    print_budget_exceeded,
    print_error,
    print_interrupted,
    print_interrupt_feedback,
    get_user_feedback,
    prompt_plan_approval,
    print_sigterm,
    print_clipped,
    print_command_stream_text,
    safe_console_print,
    print_warning,
)

# ── Global state ─────────────────────────────────────────────────────
script_dir = os.path.dirname(os.path.realpath(__file__))


# Model → provider mapping for the *hosted* (online) models.  Built
# live from the backends' own model tables (the same data that
# ``--list-models`` shows) so it never goes stale when a backend adds
# or renames a model; a small static fallback keeps resolution working
# if the backend registry fails to load.  NOTE: this is the catalog of
# *hosted* models only — a name that is not in it is not automatically
# hosted: locally served models (Ollama/vLLM/llama.cpp) may use the
# exact same name as a hosted one, and the pinned ``base_url`` decides
# (see :func:`resolve_backend_target`).
_ONLINE_MODELS: dict[str, str] = {}


def _local_base_url(local_host="localhost", local_port=8000) -> str:
    """Canonical local/remote LLM server URL: ``http://host:port/v1``.

    Local OpenAI-compatible servers (Ollama, vLLM, llama.cpp, …) expose
    their API under ``/v1``, so generated destinations carry the suffix.
    Explicit ``base_url`` pins are used verbatim and must include the
    server's required API path.
    """
    return f"http://{_format_host_for_url(local_host)}:{local_port}/v1"


def _looks_local_base_url(base_url: str) -> bool:
    """Return True when *base_url* points at a local machine.

    The decision only gates which provider may drive the connection:
    anything not obviously local (proxy, LAN host, …) is honoured as
    the provider was pinned, pin included.
    """
    try:
        host = urlsplit(base_url).hostname
    except ValueError:
        return False
    if not host:
        return False
    if host.lower().rstrip(".") == "localhost":
        return True
    try:
        address = ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


def _build_online_models_catalog() -> dict[str, str]:
    """Build ``{hosted_model: provider}`` from the backend model tables.

    Reads each backend class's own ``MODEL_PRICING`` /
    ``MODEL_DISPLAY_NAMES`` / ``MODEL_CONTEXT_WINDOWS`` entries (the
    same source ``--list-models`` renders), so the catalog can never
    drift from what the backends actually bill and report.
    """
    from .backends import list_available_models
    catalog: dict[str, str] = {}
    for entry in list_available_models():
        catalog[entry["model"]] = entry["provider"]
    if not catalog:
        # Registry failed to load (import error, …): keep resolution
        # working with the last-known-good static map.
        catalog = {
            "claude-sonnet-4-6": "anthropic",
            "claude-opus-4-6": "anthropic",
            "claude-opus-5": "anthropic",
            "claude-fable-5": "anthropic",
            "gpt-5.2": "openai",
            "gpt-5.2-mini": "openai",
            "gpt-5.3": "openai",
            "gpt-5.3-mini": "openai",
            "gpt-5.3-codex": "openai",
            "gemini-4-carbon": "gemini",
            "gemini-4-neon": "gemini",
            "gemini-helium": "gemini",
            "gemini-4-hydrogen": "gemini",
            "gemini-3.8-flash": "gemini",
            "gemini-3.6-flash": "gemini",
            "gemini-3.5-flash-lite": "gemini",
            "kimi-k3": "kimi",
            "deepseek-v4-pro": "deepseek",
            "deepseek-v4-flash": "deepseek",
            "qwen-3.8-27b": "cerebras",
            "gpt-oss-120b": "cerebras",
            "MiniMax-M2.5": "minimax",
        }
    return catalog


def _online_models() -> dict[str, str]:
    """Return the offline hosted catalog, including explicit metadata updates."""
    global _ONLINE_MODELS
    _ONLINE_MODELS = _build_online_models_catalog()
    return _ONLINE_MODELS


def resolve_model(model, local_host="localhost", local_port=8000):
    """Resolve a ``-m`` model name to ``(provider, base_url)``.

    Thin wrapper around :func:`resolve_backend_target`, kept for
    API compatibility: the model-level view of the full resolver
    (``agent-commit`` and the sub-agent pool now call
    ``resolve_backend_target`` / ``_online_models`` directly).

    * Hosted model (in the catalog, and no server is pinned for it) →
      ``(its_provider, None)``.
    * Local declaration (name not in the catalog, or a pinned local
      server) → ``(None, local_base_url)`` (legacy local sentinel).
    """
    provider, _model, base_url = resolve_backend_target(
        model_name=model, local_model=None,
        local_host=local_host, local_port=local_port,
    )
    if base_url is None and provider is not None:
        return provider, None
    return None, base_url


def resolve_backend_target(
    *,
    model_name: str | None = None,
    local_model: str | None = None,
    local_host: str = "localhost",
    local_port: int = 8000,
    cli_provider: str | None = None,
    cli_local: bool = False,
    cli_online: bool = False,
    cli_base_url: str | None = None,
    config_provider: str | None = None,
    config_model: str | None = None,
    config_base_url: str | None = None,
    confirm_local_fallback: Callable[[str, str], bool] | None = None,
) -> tuple[str, str, str | None]:
    """Resolve which backend must serve this run.

    The single decision point for provider / model / destination,
    shared by the ``agent`` CLI and ``agent-commit`` so the two never
    drift.  Returns ``(provider, model, base_url)`` — the exact
    arguments to pass to ``create_backend``.

    With ``cli_online`` (``-o``), automatic local fallback is disabled:
    unknown names requiring that fallback raise ValueError. LOCAL_MODEL and
    inherited loopback endpoints are ignored; an explicit local endpoint or
    ``cli_local`` conflicts with online mode. Explicit providers and remote
    endpoints can still serve names absent from the hosted catalog.

    Runtime callers supply ``confirm_local_fallback(model, base_url)`` to warn
    and obtain consent before an unresolved name implicitly falls back locally.
    A declined confirmation raises ValueError before backend creation. Pure
    configuration/inspection callers omit the hook and do not prompt.
    Explicit runtime local, provider, and endpoint selections do not need
    confirmation. Unknown names on inherited loopback endpoints still prompt,
    including defaults persisted by the model-selection tools.

    Rules (in resolution order, after applying online mode):

    1. **Forced local** — the ``--local`` flag, a pinned ``base_url``
       that points at this machine, or the ``LOCAL_MODEL`` env var
       (auto-enable; an explicit ``-m`` / ``-o`` yields to neither) —
       the run talks to the local server.  Local traffic **never uses
       a hosted provider's SDK**: the provider resolves to ``openai``,
       the OpenAI-compatible *chat-completions* client that local
       servers (Ollama, vLLM, llama.cpp, …) implement — unless an
       explicit ``--provider`` (strongest intent) or a config
       ``provider: openai`` / ``anthropic`` pin (local-compatible wire
       format) names the client.  A hosted pin (``cerebras``, …) is
       demoted, never pointed at localhost.
    2. **An explicit ``-m`` model selects:** a name in the hosted
       catalog → its hosting provider unless ``--provider`` is explicit
       (a conflicting config provider loses; the run reports which
       provider hosts the model, without dwelling on the pin it
       overrode; a pinned *remote* base_url stays
       the destination — a proxy); a pinned *local* base_url →
       that server (local deployments may reuse a hosted model's name);
       unknown name → the pinned endpoint/provider, or the local server
       when neither was explicitly selected.
    3. **A pinned model (config / env) selects** the same way: hosted
       names auto-select their provider (model selection is never
       silently ignored), unknown names keep a provider pin when one
       is set (a proxy), else go to the local server.
    4. **No model anywhere:** the provider chain's default model
       (``PROVIDER_DEFAULT_MODELS``), provider defaulting to
       ``anthropic`` (legacy behaviour).

    ``cli_base_url`` overrides the configured endpoint verbatim. A pinned
    endpoint is retained with ``--local``; host/port build the fallback
    destination only when no endpoint is selected. An empty CLI URL clears
    an inherited endpoint pin.

    Raises:
        ValueError: a local destination is forced (``--local`` or a
            local ``base_url`` pin) but no model name is available, or online
            mode conflicts with local settings / requires local fallback.
    """
    cfg_prov = (config_provider or "").strip().lower() or None
    base_url = cli_base_url if cli_base_url is not None else config_base_url
    cfg_base = (base_url or "").strip() or None
    cli_provider = (cli_provider or "").strip().lower() or None
    cfg_model = (
        config_model.strip()
        if isinstance(config_model, str) and config_model.strip()
        else None
    )

    if cli_online:
        if cli_local:
            raise ValueError("--online cannot be combined with --local.")
        local_model = None
        if cfg_base and _looks_local_base_url(cfg_base):
            if cli_base_url is not None:
                raise ValueError(
                    "--online cannot use a local --base-url. "
                    "Use a remote endpoint or omit --online."
                )
            # An explicit online request outranks an inherited local endpoint.
            cfg_base = None

    def _local_provider() -> str:
        # Local wire format: an explicit --provider CLI pin is always
        # honoured (strongest intent — e.g. a proxy speaking that
        # provider's shapes); a config-file pin of a local-compatible
        # shape (openai: chat completions / anthropic: Anthropic-shaped
        # local servers) picks the wire format; every other pin
        # (hosted provider SDKs included) is demoted to the
        # OpenAI-compatible chat-completions client.
        if cli_provider:
            return cli_provider
        return cfg_prov if cfg_prov in ("openai", "anthropic") else "openai"

    def _local_dest(model: str, prefer_pin: bool) -> tuple[str, str, str]:
        if cli_online:
            raise ValueError(
                f"Unknown online model {model!r}: local fallback is disabled "
                "by --online (-o). Check the model name or specify "
                "--provider NAME / a remote --base-url for an unlisted model."
            )
        base = (
            cfg_base
            if (prefer_pin and cfg_base)
            else _local_base_url(local_host, local_port)
        )
        return _local_provider(), model, base

    def _unresolved_local_dest(
        model: str, prefer_pin: bool = False,
    ) -> tuple[str, str, str]:
        target = _local_dest(model, prefer_pin=prefer_pin)
        if confirm_local_fallback is not None:
            if not confirm_local_fallback(model, target[2]):
                raise ValueError(
                    f"Unresolved model {model!r}: local fallback cancelled. "
                    "Check the model name, use --local for intentional local "
                    "use, or select a provider/endpoint for an unlisted model."
                )
        return target

    # ── 1. Forced local ──────────────────────────────────
    if cli_local:
        model = model_name or local_model or cfg_model
        if not model:
            raise ValueError(
                "--local requires a model: set the LOCAL_MODEL "
                "environment variable, add a 'model:' key to your "
                ".agent / agent_config.yaml, or pass -m NAME."
            )
        return _local_dest(model, prefer_pin=bool(cfg_base))
    if cfg_base and _looks_local_base_url(cfg_base):
        # A pinned local endpoint is always the destination (a local
        # deployment may reuse a hosted model's name — the pin wins
        # over catalog auto-detection).
        model = model_name or local_model or cfg_model
        if not model:
            raise ValueError(
                f"The pinned base_url ({cfg_base}) is a local "
                "endpoint and needs a model: set LOCAL_MODEL, add a "
                "'model:' key to your .agent / agent_config.yaml, or "
                "pass -m NAME."
            )
        explicit_local_intent = (
            cli_provider or cli_base_url or (local_model and not model_name)
        )
        if not explicit_local_intent and model not in _online_models():
            return _unresolved_local_dest(model, prefer_pin=True)
        return _local_dest(model, prefer_pin=True)
    if local_model and not model_name:
        # LOCAL_MODEL env auto-enables local mode (an explicit -m is
        # handled below and always wins; -o disarms this in main()).
        return _local_dest(local_model, prefer_pin=cli_base_url is not None)

    # ── 2. Explicit -m model ──────────────────────────
    if model_name:
        hosting = cli_provider or _online_models().get(model_name)
        if hosting:
            pinned = cli_provider or cfg_prov
            if pinned and pinned != hosting:
                # A concrete model is more specific than a provider
                # pin: the model selects its provider.  Saying *which*
                # provider serves the model is the useful half — the
                # user learns where their request is really going.
                # Naming the pin that lost is noise: a stale
                # ``provider:`` entry being outranked by a model choice
                # is the expected outcome, not something to warn about,
                # and the loser has no bearing on the run.
                safe_console_print(
                    f"Model {model_name!r} is hosted by {hosting!r} — "
                    f"using {hosting!r}.",
                    style="info",
                )
            return hosting, model_name, (
                cfg_base
                if (cfg_base and not _looks_local_base_url(cfg_base))
                else None
            )
        # An explicit endpoint may serve models absent from our catalog.
        if cfg_base:
            return cfg_prov or "openai", model_name, cfg_base
        # Unknown model without an endpoint: generic local server.
        return _unresolved_local_dest(model_name)

    # ── 3. Pinned model (config / env) ─────────────────────
    if cfg_model:
        hosting = cli_provider or _online_models().get(cfg_model)
        if hosting:
            pinned = cli_provider or cfg_prov
            if pinned and pinned != hosting:
                # Same info-only report as the ``-m`` path.
                safe_console_print(
                    f"Model {cfg_model!r} is hosted by {hosting!r} — "
                    f"using {hosting!r}.",
                    style="info",
                )
            return hosting, cfg_model, cfg_base
        # Unknown name: a provider pin (e.g. a proxy) is honoured as
        # written; otherwise the local server (round-tripping the name
        # to a default hosted provider would only 400).
        pinned = cli_provider or cfg_prov
        if pinned:
            return pinned, cfg_model, (
                cfg_base
                if (cfg_base and not _looks_local_base_url(cfg_base))
                else None
            )
        if cfg_base:
            return "openai", cfg_model, cfg_base
        return _unresolved_local_dest(cfg_model)

    # ── 4. No model anywhere: provider chain + default model ────
    provider = cli_provider or cfg_prov or "anthropic"
    return provider, PROVIDER_DEFAULT_MODELS.get(
        provider, "claude-opus-4-6"
    ), (
        cfg_base
        if (cfg_base and not _looks_local_base_url(cfg_base))
        else None
    )



# ── Message helpers ──────────────────────────────────────────────────

def _text_block(text):
    """Wrap *text* in the internal content-block format."""
    return [{"type": "text", "text": text}]


def _form_message(role, content):
    """Create a message dict in the internal format.

    Args:
        role: ``"user"`` or ``"assistant"``
        content: Plain text string

    Returns:
        dict with ``role`` and ``content`` keys.
    """
    return {"role": role, "content": _text_block(content)}


def _form_message_with_images(role, content, image_media_type_tuple_array):
    """Create a message dict that includes images.

    Args:
        role: ``"user"`` or ``"assistant"``
        content: Plain text string
        image_media_type_tuple_array: List of ``(image_base64, media_type)`` tuples

    Returns:
        dict with ``role`` and ``content`` keys.
    """
    images = [
        {
            "type": "image",
            "media_type": media_type,
            "data": image_base64,
        }
        for image_base64, media_type in image_media_type_tuple_array
    ]
    text_content = {"type": "text", "text": content}
    return {"role": role, "content": images + [text_content]}


@dataclass
class CompletionResult:
    """Represents the result of an agent's task execution."""
    text: str
    success: bool

def extract_completion(text, backticks=5) -> Optional[CompletionResult]:
    """Extract the completion section from the given text.

    Args:
        text (str): The text to extract the completion from.
        backticks (int): The number of backticks used to wrap the section (default: 5).

    Returns:
        CompletionResult: The completion result, or None if no completion was found.
    """
    # Create the pattern for matching the backtick-wrapped section
    backtick_pattern = '`' * backticks
    # \s* after the opening fence: the canonical prompt form puts the
    # fence on its own line with 'Completion:' on the next line.
    pattern = rf"{backtick_pattern}\s*(Completion:[\s\S]*?Success:\s*(True|False)[\s\S]*?){backtick_pattern}"

    # Search for the pattern in the text
    match = re.search(pattern, text, re.DOTALL)
    if not match:
        return None

    # Extract the content
    content = match.group(1).strip()

    # Parse using simple regex (no YAML)
    completion_match = re.search(r'Completion:\s*(.+)', content)
    success_match = re.search(r'Success:\s*(True|False)', content)

    if completion_match and success_match:
        completion_text = completion_match.group(1).strip()
        success = success_match.group(1) == 'True'
        return CompletionResult(text=completion_text, success=success)

    return CompletionResult(text="Task could not be verified.", success=False)


def _find_latest_completion(context, scan_limit=5):
    """Find the most recent completion block in the conversation.

    Scans assistant messages from newest to oldest and returns the
    first successfully parsed :class:`CompletionResult`.  Only
    assistant messages are inspected, so completion-looking text inside
    user messages (e.g. tool output echoing these instructions) is
    never mistaken for the agent's own completion.

    Args:
        context: Conversation in the internal message format.
        scan_limit: Maximum number of assistant messages to inspect.

    Returns:
        CompletionResult, or None if no recent assistant message
        contains a valid completion block.
    """
    checked = 0
    newest_assistant_text = None
    for message in reversed(context):
        if message.get("role") != "assistant":
            continue
        if newest_assistant_text is None:
            try:
                newest_assistant_text = message["content"][0]["text"]
            except (KeyError, IndexError, TypeError):
                newest_assistant_text = None
        checked += 1
        if checked > scan_limit:
            break
        try:
            text = message["content"][0]["text"]
        except (KeyError, IndexError, TypeError):
            continue
        result = extract_completion(text)
        if result is not None:
            return result
    # Fallback: an explicit end_session in the *newest* assistant message
    # means the model intentionally ended the session.  The prompt always
    # asks for the completion note in the payload, but a bare
    # 'Command: end_session' should still record as success rather than
    # 'Error'.  Only the newest message is checked: a REJECTED
    # end_session (issued alongside other commands) may still appear in
    # an older turn's transcript, but only the final turn's sentinel is
    # a real end — scanning back would mis-record rejected attempts as
    # successes.
    if newest_assistant_text is not None and END_SESSION_RE.search(newest_assistant_text):
        return CompletionResult(text="Task ended via end_session.", success=True)
    return None


#: Reminder injected (at most once per incident) when a model response
#: contains neither a command nor an end_session command — an almost
#: certainly unintended session end.  It explains both output
#: mechanisms and that this is the only warning before the session ends.
NO_OUTPUT_REMINDER = (
    "Feedback: Your previous response contained no commands and no "
    "end_session command, so the session is about to end — which you "
    "almost certainly did not intend. You have two ways to produce "
    "output:\n"
    "1. To keep working, issue one or more commands as visible lines "
    "of the form 'Command: name args', each optionally followed by a "
    "5-backtick payload block. Command output is returned to you in a "
    "'=== Tool Results ===' message.\n"
    "2. To intentionally finish the task, respond with the explicit "
    "end_session command as the ONLY command in that response, with "
    "the completion note in the 5-backtick payload block:\n"
    'Command: end_session --description "Finish the session"\n'
    f"`````\n"
    "Completion: <description of what you accomplished>\n"
    "Success: True or False\n"
    f"`````\n"
    "Do not combine end_session with any other command — it would "
    "be rejected. This is your only warning: if your next response "
    "again contains neither commands nor an end_session command, the "
    "session will end. Please respond to your task now."
)


#: Raw tool-call opening tag.  Models trained on the OpenAI
#: tool-calling format emit a raw tool-call block (open and close tags
#: with a JSON payload) when they want to run a tool; this harness has
#: no parser for that format and never executes it.
TOOL_CALL_MARKER = "<tool_call>"


#: Reminder injected (at most once per incident, sharing the
#: one-reminder budget of :data:`NO_OUTPUT_REMINDER`) when a response
#: carries a raw tool-call tag AND no command and no end_session
#: command: the model is speaking a format this harness cannot parse.
TOOL_CALL_REMINDER = (
    "Feedback: Your previous response contained a raw <tool_call> "
    "tool-call block, but this harness does not support <tool_call> "
    "tool-call syntax, so nothing could be executed from it. Commands "
    "here are plain visible lines of the form 'Command: name args', "
    "each optionally followed by a 5-backtick payload block starting on "
    "the line below the command; command output returns to you in a "
    "'=== Tool Results ===' message. If you intended to run the tool "
    "from that block, re-issue it as a 'Command: name args' line. To "
    "intentionally finish the task instead, respond with the explicit "
    "'Command: end_session' line as the ONLY command in that response, "
    "with the completion note in the 5-backtick payload block: a "
    "'Completion: <description of what you accomplished>' line "
    "immediately after the opening backticks, then a 'Success: True or "
    "False' line. This is your only warning: if your next response "
    "again contains neither commands nor an end_session command, the "
    "session will end. Please respond to your task now."
)


#: Maximum number of times a single iteration may abort a looping
#: generation and retry it before giving up (raising).  Each abort
#: discards the partial response and re-issues the generation with a
#: break-the-loop nudge, so a model that loops on every attempt is
#: stopped after a bounded number of wasted generations rather than
#: looping forever.
MAX_LOOP_RETRIES = 3


#: Feedback injected after a looping generation is terminated, so the
#: model breaks out of the repetition on the retry.
LOOP_BREAK_FEEDBACK = (
    "Feedback: Your previous response was terminated because it fell "
    "into a loop — the same block of text was repeated over and over. "
    "The terminated output was discarded and is NOT part of this "
    "conversation. Do not repeat that content. Respond to your task "
    "freshly and make concrete progress toward finishing it."
)


#: Final wrap-up directive injected when the session's compute budget
#: is exceeded.  The agent is given exactly ONE more turn — in
#: free-form mode, so no ``Command:`` line from the reply is ever
#: parsed or executed — to record what it accomplished, what remains,
#: and emit the completion block its system prompt requires.  Without
#: this turn a budget overrun killed the session mid-task and the run
#: was reported as a bare failure even when the work was mostly done.
BUDGET_WRAPUP_PROMPT = (
    "Feedback: You have now exceeded this session's compute budget. "
    "This turn is the final message of the session, and no further "
    "commands will be processed — any 'Command:' lines you include "
    "will be ignored, not executed. Please wrap up as normal:\n"
    "1. Summarize in plain text what you completed, what remains "
    "unfinished (if anything), and what a resumed session should do "
    "next to continue the task.\n"
    "2. End your response with the completion block in the exact form "
    "your system prompt specifies; report Success: False if the task "
    "is not fully complete."
)


# ── Context window usage guard ───────────────────────────────────────
# Two usage thresholds (percent of the model's context window) at
# which the model is told where it stands: an INFORMATIONAL notice at
# the lower one, and a WRAP-UP warning at the higher — a window that
# fills mid-task ends the session abruptly (hard provider 400, no
# wrap-up turn).  Each threshold fires at most once per session; the
# fired set is persisted with the session file so a resume never
# re-warns.  Both thresholds and message templates are configurable
# in the agent YAML ``context_guard`` block (``info`` / ``warn``
# percentages — ``0`` disables that level — plus ``info_message`` /
# ``warn_message`` templates); templates may use the {pct}, {used}
# and {window} placeholders, substituted with str.replace so user
# messages containing braces cannot raise.

DEFAULT_CONTEXT_GUARD_INFO_THRESHOLD = 50.0
DEFAULT_CONTEXT_GUARD_WARN_THRESHOLD = 80.0

DEFAULT_CONTEXT_GUARD_INFO_MESSAGE = (
    "System: Informational — you are at {pct}% of the model's context "
    "window ({used} of {window} tokens). Continue working, but be "
    "mindful of processing constraints: keep command outputs small "
    "(pipe to head/grep, summarize large files instead of reading "
    "them verbatim) and avoid piling up context you will not need."
)

DEFAULT_CONTEXT_GUARD_WARN_MESSAGE = (
    "System: Warning — you are at {pct}% of the model's context window "
    "({used} of {window} tokens) and may run out of room before the "
    "task is finished, which would end the session abruptly. Start "
    "wrapping up now: finish the step you are on, record any "
    "outstanding work in your notes and in your response, and aim to "
    "complete the task as soon as reasonably possible."
)


def _as_percent(value, default):
    """Coerce a YAML percentage to float, falling back to *default*.

    The context guard must never crash a session over a bad config
    value (e.g. ``info: lots``); a coerced fallback keeps the guard
    alive with a sane threshold.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# ── Planning mode ─────────────────────────────────────────────────────
# (Enabled with --plan / -p: the agent explores the codebase using
#  read-only commands and writes a plan; it can change no state until
#  the user approves the plan at the terminal.)

#: Command name the agent issues when its plan is ready and it wants
#: the user's approval to continue into execution.
PLANNING_MODE_COMMAND = "request_approval"

#: Detects the approval request in a raw model response.  Mirrors the
#: parser's ``^Command: <name>`` line form (slightly forgiving about
#: whitespace) so the gate can fire even if the command line is only
#: slightly malformed.
PLANNING_REQUEST_RE = re.compile(
    r"^[ \t]*Command:\s*" + PLANNING_MODE_COMMAND + r"(?:[ \t].*)?$",
    re.MULTILINE,
)

#: Commands blocked in planning mode — every tool that changes state
#: (files, memory, sub-agents, web actions, remote MCP operations).
#: Read-only tools (read_file, web_search, read_page, …) and
#: run_console_command stay available — the directive restricts the
#: shell to read-only inspection, since a hard block would also kill
#: the exploration this mode exists for.
PLANNING_MODE_BLOCKED_COMMANDS = frozenset({
    # Persistent backend selection
    "set_default_model",
    # File mutation
    "write_file",
    "append_to_file",
    "find_and_replace",
    # Line-based text manipulation
    "insert_text_after_matching_line",
    "insert_text_before_matching_line",
    "replace_text_before_matching_line",
    "replace_text_after_matching_line",
    "replace_text_between_matching_lines",
    # AST manipulation
    "replace_code_at_address",
    "replace_docstring_at_address",
    "add_code_after_address",
    "add_code_before_address",
    "remove_code_at_address",
    # Image generation (writes a file)
    "create_image",
    # Persistent project memory
    "note",
    # Sub-agents (fully execute tasks)
    "run_agent",
    # Interactive web actions (can mutate remote state)
    "browse_click",
    "browse_type",
    "browse_js",
    # MCP (arbitrary remote operations)
    "mcp_call",
})

#: Directive injected into the first user message of a planning-mode
#: session.  It deliberately lives in the user message (stored in the
#: session file and restored verbatim on resume) instead of the
#: immutable, globally cache-busting system prompt — so planning mode
#: and normal mode share the exact same cached system prefix.
PLANNING_MODE_DIRECTIVE = (
    "=== Planning Mode (enabled via -p / --plan) ===\n"
    "You are in PLANNING MODE. Your only job for now is to produce a "
    "plan — do NOT write code or change any state.\n"
    "Ground rules:\n"
    "1. Explore as much as you need with read-only commands: read_file, "
    "deep_read, summarize, view_image, web_search, read_page, "
    "browse_open/browse_read, and run_console_command for READ-ONLY "
    "shell checks only (ls, tree, cat, grep, git status/diff/log, … — "
    "never create, modify or delete files, and never change git or "
    "network state).\n"
    "2. State-changing commands are BLOCKED in this mode and will "
    "return a BLOCKED notice if attempted: write_file, append_to_file, "
    "find_and_replace, the code-manipulation commands, create_image, "
    "note, set_default_model, run_agent, browse_click/browse_type/browse_js, mcp_call.\n"
    "3. Write your full plan as visible text in your 'Detailed thoughts "
    "and Plans' section: the exact files to change and what changes in "
    "each, the order of steps, how to verify the result, and any risks "
    "or open questions.\n"
    "4. Do NOT emit a completion block in planning mode — the session "
    "is finished only after the approved plan has been executed.\n"
    "5. When your plan is ready, ask to continue by issuing exactly "
    "this single command as the last line of your response:\n"
    'Command: request_approval --description "Request plan approval"\n'
    "The user then reads your plan in the terminal and either approves "
    "it (planning mode turns off; execute the approved plan) or sends "
    "feedback back (revise the plan and ask for approval again).\n"
    "=== End of Planning Mode directive ==="
)

#: Feedback appended to the conversation after the user approves.
PLAN_APPROVED_FEEDBACK = (
    "Feedback: The user APPROVED the plan in the terminal. Planning "
    "mode is now off — all commands are available again. Proceed with "
    "the approved plan, do the real work, and end the session with the "
    "explicit end_session command (with your completion note in its "
    "payload block) when the task is complete."
)

#: Feedback template used after a rejection.  The {feedback} marker is
#: substituted with str.replace (never str.format) so user notes
#: containing curly braces cannot raise.
PLAN_NOT_APPROVED_FEEDBACK = (
    "Feedback: The user did NOT approve the plan. Their notes:\n"
    "{feedback}\n"
    "You are still in planning mode — state-changing commands remain "
    "blocked. Revise your plan to address the feedback, present the "
    "revised plan in your response, and when it is ready ask to "
    "continue again with 'Command: request_approval'."
)


def sigterm_handler(_signo, _stack_frame):
    """Handle SIGTERM signal by terminating subprocess."""
    print_sigterm()
    terminate_process()


def _format_host_for_url(host):
    """Wrap an IPv6 address in brackets for use in URLs.

    IPv6 addresses contain colons which conflict with the host:port
    separator, so they must be enclosed in square brackets per RFC 2732.
    IPv4 addresses and hostnames are returned unchanged.

    Examples:
        >>> _format_host_for_url("localhost")
        'localhost'
        >>> _format_host_for_url("::1")
        '[::1]'
        >>> _format_host_for_url("[::1]")
        '[::1]'
        >>> _format_host_for_url("192.168.1.50")
        '192.168.1.50'
    """
    # Already bracketed
    if host.startswith('[') and host.endswith(']'):
        return host
    # Contains a colon → IPv6 address, needs brackets
    if ':' in host:
        return f'[{host}]'
    return host


def read_yaml_file(file_path):
    """Read and parse a YAML file.

    Args:
        file_path: Path to the YAML file

    Returns:
        dict: Parsed YAML content
    """
    with open(file_path, 'r') as file:
        data = yaml.safe_load(file)
    return data


_AGENTS_CONFIG_DIR = os.path.join(os.path.expanduser("~"), ".agents")


def read_configuration(configuration_name):
    """Read agent configuration from a YAML file.

    Looks for the config in ``~/.agents/`` first, then falls back to
    the package directory (for backward compatibility).

    Args:
        configuration_name: Name of the configuration file

    Returns:
        dict: Configuration data
    """
    # Prefer user-level config in ~/.agents/
    user_config = os.path.join(_AGENTS_CONFIG_DIR, configuration_name)
    if os.path.isfile(user_config):
        return read_yaml_file(user_config)

    # Fall back to package-level config
    script_dir = os.path.dirname(os.path.realpath(os.path.abspath(__file__)))
    config_path = os.path.join(script_dir, configuration_name)
    return read_yaml_file(config_path)


# ── Context guard ─────────────────────────────────────────────────────

#: Header line identifying the context-guard block inside the first
#: user message of a session.
CONTEXT_GUARD_HEADER = "=== Context Guard (session start) ==="

#: Header line identifying the task block of the first user message.
TASK_HEADER = "=== Task ==="

#: Header line identifying a tool-results user message.
TOOL_RESULTS_HEADER = "=== Tool Results ==="

# Older custom and saved prompts may predate command descriptions.
_COMMAND_DESCRIPTION_GUIDANCE = (
    'For every Command: line, put --description "Short action" immediately '
    'after the command name, before tool arguments.\n'
    'Use a brief, accurate action phrase (about 3–8 words), without embedded '
    'double quotes or secrets. The execution display uses it as the command '
    'label; it is not passed to the tool.'
)


# OpenAI Responses can emit both commentary and a final answer in one call.
_OPENAI_COMMAND_GUIDANCE = (
    "Follow the required response format. The final answer may include new "
    "commands and their payloads. Do not repeat any command or payload "
    "already emitted in commentary or elsewhere in the same response. "
    "Do not restate progress updates or other information already shown "
    "in commentary; use the final answer to add what is new."
)


def _with_command_description_guidance(prompt):
    if _COMMAND_DESCRIPTION_GUIDANCE in prompt:
        return prompt
    return prompt + "\n\n" + _COMMAND_DESCRIPTION_GUIDANCE


#: Example opening turn appended to the first user message of every new
#: session.  Written exactly as the agent would write it, it acts as a
#: few-shot anchor: before planning, explore the directory structure.
#: It is static and lives in the first user message, so resume never
#: touches or duplicates it.
EXAMPLE_FIRST_RESPONSE = (
    "Task: Understand project structure and user request before "
    "updating the task to be more specific.\n"
    "End conditions: To be determined once the scope of work is "
    "understood.\n"
    'Worklog: "Exploring directory structure."\n'
    "Detailed thoughts and Plans: Before I create a detailed plan I "
    "should explore the directory structure to understand what I am "
    "working with.\n"
    "\n"
    'Command: run_console_command --description "Inspect project structure" "tree -L 2"'
)


def build_task_message(task):
    """Wrap *task* in an explicit task block.

    The first user message of a session is the only user-authored text
    in the conversation; labelling it makes it unambiguous against the
    tool-result user messages that follow.
    """
    return f"{TASK_HEADER}\n{task}\n=== End Task ==="


def build_tool_results_message(command_response):
    """Wrap *command_response* in an explicit tool-results block.

    Tool output is delivered to the model as a ``user`` message (the
    chat APIs have no tool role), so without a label a bare ``ok`` reads
    as if the human typed it.  The guard makes the origin explicit.
    """
    return f"{TOOL_RESULTS_HEADER}\n{command_response}\n=== End Tool Results ==="


def build_context_guard():
    """Build the context guard prepended to the first user message.

    The guard carries everything that used to live in the system prompt
    — timestamp, working directory, platform, shell, user — plus the
    folder-memory snapshot (episodes + notes) and the notes-compact hint.
    It is captured exactly once per session: on resume the original
    guard is kept untouched (see :meth:`Agent.load_context`) so the
    Anthropic prompt-cache prefix is never invalidated.
    """
    lines = [
        CONTEXT_GUARD_HEADER,
        f"System Date: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"Working Directory: {os.getcwd()}",
        f"Operating System: {platform.platform()}",
        f"Shell: {get_default_shell()}",
        f"User: {os.environ.get('USER', 'unknown')}",
        "Note: these values were captured when this session started and "
        "may be stale after a resume; re-check them with a console "
        "command if they matter.",
    ]

    memory_view = format_memory_view()
    if memory_view:
        lines.append("")
        lines.append(memory_view)

    if notes_need_compact():
        lines.append("")
        lines.append(
            f"NOTE: Your project notes have exceeded {MAX_NOTES_CHARS} characters. "
            "Please use the `note rewrite` command to make them more compact "
            "(approximately half their current size)."
        )

    return "\n".join(lines)


class Agent:
    """An autonomous agent powered by an LLM backend.

    This agent can execute tasks, maintain context, and manage compute budget.
    """

    # When a user message (e.g. file-read output) exceeds this many
    # characters, the harness asks the backend to cache it so that
    # subsequent API calls don't re-process the same large payload.
    LARGE_MESSAGE_CACHE_THRESHOLD = 10_000

    def __init__(self, configuration_name, task, compute_budget=2.0, context=None,
                 local_model=None, local_port=8000, local_host="localhost",
                 session_id=None, model=None, provider=None,
                 planning_mode=False, effort=None, cli_local=False, base_url=None,
                 preserve_reasoning=None, cli_online=False, show_commands=False):
        """Initialize the Agent.

        Args:
            configuration_name: Name of the YAML configuration file
            task: The task to be performed
            compute_budget: Maximum allowed cost in dollars
            context: Optional list of previous conversation messages
            local_model: If set, use a local OpenAI-compatible API with
                   this model name
            local_port: Port for the local API server (default 8000)
            local_host: Hostname for the local API server (default "localhost")
            session_id: Optional session ID for saving/restoring context
            model: Explicit model name.  Hosted models auto-select their
                   provider (no -o needed); a name no provider hosts is
                   treated as local.  Full ruleset:
                   :func:`resolve_backend_target`.
            provider: Explicit provider name (e.g. ``"cerebras"``,
                   ``"openai"``).  Highest-priority provider choice; a
                   ``-m`` model hosted elsewhere selects its own
                   provider instead (the run reports its hosting
                   provider).  Falls back to the ``.agent`` file, then
                   env, then the YAML
                   config, then ``"anthropic"``.
            cli_local: True when the run was started with an explicit
                   ``--local`` flag: the local destination is forced
                   even when a config pin names a hosted model (a
                   local deployment may reuse a hosted model's name).
            cli_online: Disable local fallback and ignore inherited local
                   endpoints and LOCAL_MODEL (CLI ``--online``).
            planning_mode: If True, start in PLANNING MODE — the agent
                   may only explore (read-only commands) and write a
                   plan; state-changing commands are blocked until the
                   user approves continuation at the terminal.
            preserve_reasoning: Opt-in generic/local reasoning replay. None
                   defaults off for new sessions and restores the saved setting
                   on resume; explicit True/False overrides saved state.
            effort: Optional reasoning/thinking effort (``none``,
                   ``low``, ``medium``, ``high``, ``xhigh``, ``max`` plus
                   ``parse_effort`` aliases).  ``None`` keeps whatever the
                   backends would send by default for each model.  Resolved
                   CLI flag > .agent/global config > AGENT_EFFORT > YAML;
                   each backend clamps it to the levels its model supports.
        """
        if context is None:
            context = []

        # Session management
        self.session_id = session_id or generate_session_id()
        self._stats_enabled = True
        self._stats_tracker = None
        self._stats_task_id = None
        self._stats_interrupted = False
        self.working_dir = os.getcwd()

        # Load configuration
        configuration = read_configuration(configuration_name)

        # Load the ``.agent`` config (project > home > env).  This is the
        # primary way to pin a backend (provider / model / base_url /
        # temperature) without touching the shell or the YAML.  CLI flags
        # (``--provider`` / ``--model``) override it.
        agent_cfg = load_agent_config()

        # ── Resolve backend target ─────────────────────────────
        # Provider / model / destination in one shared decision point
        # (resolve_backend_target — shared with agent-commit):
        #
        # * a hosted model selects its own provider unless explicitly
        #   overridden by --provider, so model
        #   selection is never silently ignored (no stale static model
        #   maps, no config-pinned model phoning the default provider);
        # * local traffic (a ``--local`` flag, the LOCAL_MODEL env var,
        #   a local ``base_url`` pin, or a model name no provider
        #   hosts) always goes to the OpenAI-compatible
        #   *chat-completions* client at ``http://host:port/v1`` — a
        #   pinned hosted provider (e.g. ``provider: cerebras``) is
        #   demoted, never pointed at the local machine;
        # * a pinned ``base_url`` is always the destination (a local
        #   pin forces local mode unless --online; a remote one is a proxy).
        provider, model, base_url = resolve_backend_target(
            confirm_local_fallback=confirm_unresolved_model,
            model_name=model,
            local_model=local_model,
            local_host=local_host,
            local_port=local_port,
            cli_local=cli_local,
            cli_online=cli_online,
            cli_provider=provider,
            cli_base_url=base_url,
            config_provider=(
                agent_cfg.get("provider")
                or configuration.get("provider")
            ),
            config_model=(
                agent_cfg.get("model")
                or configuration.get("model")
            ),
            # An empty URL deliberately clears lower-priority endpoint pins.
            config_base_url=agent_cfg.get(
                "base_url", configuration.get("base_url")
            ),
        )
        self.model_name = model
        self.provider = provider
        self.base_url = base_url

        # Temperature: ``.agent`` > YAML > backend default.  If neither
        # specifies one, each backend uses its own default (1.0 for most
        # providers, 0.6 for Anthropic).
        backend_kwargs = {}
        if "temperature" in agent_cfg:
            backend_kwargs["temperature"] = agent_cfg["temperature"]
        elif "temperature" in configuration:
            backend_kwargs["temperature"] = configuration["temperature"]

        # Reasoning effort: ``-e/--effort`` flag > .agent/global config
        # (> AGENT_EFFORT env, already folded into agent_cfg) > agent YAML
        # > each backend's own per-model default.  parse_effort()
        # normalises aliases (off/mid/extra/…) onto the canonical scale;
        # each backend clamps the result to the levels its model supports
        # (see map_effort), so one flag works across providers without
        # 400s.  None means "keep the backend defaults" — the kwarg is
        # simply not sent to the constructor.
        effort = (
            effort
            or agent_cfg.get("effort")
            or configuration.get("effort")
        )
        if effort is not None:
            try:
                effort = parse_effort(effort)
            except ValueError as ve:
                # A config file (not the CLI — the CLI validates first)
                # holds an unrecognised token: fail fast with the valid
                # list rather than let the backend mis-send it silently.
                raise ValueError(str(ve)) from None
        self.reasoning_effort = effort
        if effort is not None:
            backend_kwargs["reasoning_effort"] = effort

        # Local replay is opt-in. None permits a saved session to restore it;
        # an explicit CLI True/False overrides the saved value.
        self._preserve_reasoning_override = preserve_reasoning
        self.preserve_reasoning = bool(preserve_reasoning)
        backend_kwargs["preserve_reasoning"] = self.preserve_reasoning

        # Loop detection: a shared detector wrapped around the stream
        # handler sees every visible token of every generation and can
        # abort a runaway (looping) generation mid-stream.  See
        # agents/loop_detector.py.
        self.show_commands = show_commands
        self.loop_detector = LoopDetector()
        self.client = create_backend(
            provider,
            model=self.model_name,
            base_url=base_url,
            stream_handler=LoopGuardedStreamHandler(
                RichStreamHandler(show_commands=show_commands), self.loop_detector
            ),
            **backend_kwargs,
        )

        # Set up the system prompt.  It is intentionally IMMUTABLE: no
        # timestamps, no working directory, no memory snapshot — nothing
        # that varies between runs.  Its Anthropic prompt-cache entry
        # therefore stays valid across every session in every project,
        # and resume never needs to choose between freshness and cache
        # validity.  All per-run environment context lives in the
        # context guard (below) instead.
        self.system_prompt = configuration["system_prompt"]

        # Build the context guard — a snapshot of the environment and
        # folder memory captured once, at session start — and prepend it
        # to the first user message.  Memory is thus loaded on every new
        # session, while the volatile text sits in the cheap front of
        # the conversation rather than in the cached system prefix.
        context_guard = build_context_guard()

        # Set remaining attributes
        self.overbudget_prompt = configuration["overbudget"]
        self.context = context

        # Context window usage guard: thresholds are percentages of
        # the model's context window; message templates may carry
        # {pct}/{used}/{window} placeholders (substituted with
        # str.replace, never str.format — see _check_context_usage).
        # Optional keys: bad/missing values fall back to the defaults
        # so a typo in the YAML can never disable the guard silently
        # *or* crash the session.
        guard_cfg = configuration.get("context_guard") or {}
        self.context_guard_info = _as_percent(
            guard_cfg.get("info"), DEFAULT_CONTEXT_GUARD_INFO_THRESHOLD)
        self.context_guard_warn = _as_percent(
            guard_cfg.get("warn"), DEFAULT_CONTEXT_GUARD_WARN_THRESHOLD)
        self.context_guard_info_message = str(
            guard_cfg.get("info_message", DEFAULT_CONTEXT_GUARD_INFO_MESSAGE))
        self.context_guard_warn_message = str(
            guard_cfg.get("warn_message", DEFAULT_CONTEXT_GUARD_WARN_MESSAGE))
        # Each threshold fires at most once per session (across
        # resumes — the set is persisted with the session file).
        self._context_guard_fired = set()
        self.task = task
        self.planning_mode = bool(planning_mode)
        task_block = build_task_message(task)
        first_message = f"{context_guard}\n\n{task_block}" if context_guard else task_block
        # Planning mode is conveyed in the first user message, not in
        # the immutable system prompt (shared cache prefix).  The
        # directive is stored in the session file, so a resume restores
        # the mode as-is (see :meth:`load_context`).
        if self.planning_mode:
            first_message += "\n\n" + PLANNING_MODE_DIRECTIVE
        self.context.append(_form_message("user", first_message))
        self.compute_budget = compute_budget
        self.iterations = 0
        self.start_time = None
        self._last_assistant_response = None
        self._loop_count = 0
        self._empty_response_count = 0
        self._no_output_reminded = False
        # How many looping generations have been terminated (and redone)
        # since the last clean response.  Bounded by MAX_LOOP_RETRIES.
        self._loop_terminations = 0

        # Register the LLM backend for the summarize tool so that
        # the tools layer can make one-shot LLM calls without a circular import.
        self._register_summarize_backend()

        # Create and register the sub-agent pool.
        self._init_agent_pool()

        # Display startup banner
        print_banner(self.client.display_name, self.compute_budget, platform.platform(),
                     self.client.context_window_size,
                     planning_mode=self.planning_mode)

    def _start_stats(self, resume=False):
        """Attach fresh-call accounting after optional session restoration."""
        if not getattr(self, "_stats_enabled", False):
            return
        try:
            from .stats import TaskTracker
            self._stats_tracker = TaskTracker(
                self.session_id, self._stats_task_id, resume=resume)
            self._stats_task_id = self._stats_tracker.task_id
            self.client.usage_callback = self._stats_tracker.record_usage
        except Exception:
            logging.warning("Could not start agent statistics", exc_info=True)

    def _stats_update(self, method, *args):
        from .stats import safely
        safely(getattr(self, "_stats_tracker", None), method, *args)

    def _register_summarize_backend(self):
        """Wire the agent's LLM backend into the tools summarize module.

        Creates a thin wrapper that converts the ``(system_prompt, user_message)``
        signature expected by :func:`agents.tools.summarize.register_llm` into a
        single-turn conversation call through the agent's backend.
        """
        client = self.client  # capture for the closure

        def _generate(system_prompt: str, user_message: str) -> str:
            # The summarize call is a one-shot *side channel* on the
            # SHARED client: a fresh, much smaller conversation.  It must
            # not clobber the main conversation's display token tracking —
            # the context-usage guard and the per-turn header read
            # last_total_context_tokens / last_input_tokens /
            # last_output_tokens after process_content() runs, so a
            # shrunken one-shot value would make context appear to
            # "decrease while in use" (and could suppress the wrap-up
            # warning).  Restore the display fields afterwards; cost and
            # call_count intentionally still accumulate (real LLM spend).
            saved = (client.last_input_tokens, client.last_output_tokens,
                     client.last_total_context_tokens)
            try:
                context = [_form_message("user", user_message)]
                return client.generate_response(system_prompt, context)
            finally:
                (client.last_input_tokens, client.last_output_tokens,
                 client.last_total_context_tokens) = saved

        _register_summarize_llm(_generate)

    def _init_agent_pool(self):
        """Create the sub-agent pool and register it with the tools layer."""
        from .agent_pool import AgentPool

        self._agent_pool = AgentPool()
        self._agent_pool.model = self.model_name
        self._agent_pool.effort = self.reasoning_effort
        self._agent_pool.preserve_reasoning = self.preserve_reasoning
        # Propagate the resolved target, not a hostname-based guess about
        # whether it is local. LAN servers and proxies need the exact URL.
        self._agent_pool.provider = self.provider
        self._agent_pool.base_url = self.base_url
        _register_pool(self._agent_pool)

    def _seed_first_turn(self):
        """Execute the example first turn: explore directory structure.

        Appends the example assistant response, runs `tree -L 2`, and
        feeds the output back as a framed tool-results user message.
        On resume this is a no-op — the seed is part of the saved
        context and must not be duplicated.
        """
        # Display the seed using the same rules as model-generated commands.
        print_command_stream_text(
            "\n" + EXAMPLE_FIRST_RESPONSE, show_commands=self.show_commands,
        )

        # Append the example assistant response
        self.context.append(_form_message("assistant", EXAMPLE_FIRST_RESPONSE))

        # Execute the tree command for real
        tree_output, _ = process_content(
            EXAMPLE_FIRST_RESPONSE, on_command_status=print_command_status,
            show_commands=self.show_commands,
        )
        framed = build_tool_results_message(tree_output)
        self.context.append(_form_message("user", framed))

    def _check_context_usage(self, command_response, command_called):
        """Inject context-window usage notices at the configured thresholds.

        Appends the (at most) two guard messages — an informational
        notice and a wrap-up warning — to *command_response* when the
        session's most recent total context size (input + output
        tokens of the last API call, as tracked by the backend) has
        crossed a threshold the session has not already fired.  The
        messages are folded into the tool-results user message that
        follows, i.e. the model sees them on its next turn — the same
        delivery path the budget overage prompt uses, so the notice
        always reaches the model exactly once without adding a
        message.

        Arguments:
            command_response: the tool-results text being framed for
                the next user message (mutated in place via return).
            command_called: True when this turn executed a command and
                the loop will continue — only then is a notice useful;
                on a terminating turn there is no next turn to see it.

        Returns:
            str: *command_response* with any new notice appended.
        """
        if not command_called:
            return command_response

        window = self.client.context_window_size
        if not window:
            # Window unknown (custom backend): nothing to measure
            # against — stay silent rather than warn on a guess.
            return command_response

        used = self.client.last_total_context_tokens
        stages = (
            ("info", self.context_guard_info, self.context_guard_info_message),
            ("warn", self.context_guard_warn, self.context_guard_warn_message),
        )
        for stage, threshold, template in stages:
            if threshold <= 0 or stage in self._context_guard_fired:
                continue
            if used >= threshold / 100.0 * window:
                self._context_guard_fired.add(stage)
                text = (
                    template
                    .replace("{pct}", f"{used / window * 100.0:.0f}")
                    .replace("{used}", f"{used:,}")
                    .replace("{window}", f"{window:,}")
                )
                command_response += "\n" + text
                label = ("informational" if stage == "info"
                         else "wrap-up warning")
                safe_console_print(
                    f"  🪟  Context at {used / window * 100.0:.0f}% of the "
                    f"{window:,}-token window — {label}",
                    style="info" if stage == "info" else "warning",
                )
                if stage == "warn":
                    print_context_used(used, window)
        return command_response

    def _iterate(self, free_form=False):
        """Perform one iteration of the conversation with Claude.

        Args:
            free_form: When True, the response is treated as free-form
                text rather than a command turn: it is not scanned for
                ``Command:`` lines (nothing is executed — including an
                explicit end_session command), the completion-block and
                no-output-reminder guards are skipped, and the
                anti-loop check does not apply.  Used
                by internal one-shot calls (episode summary, commit
                message) whose replies are plain prose by design —
                running them through the command pipeline made the
                harness complain "neither commands nor a completion
                block" and inject a spurious reminder.

        Returns:
            bool: True if the agent should continue running, False
            otherwise.  Always False in free-form mode.
        """
        with CommandBatchDisplay(show_commands=self.show_commands) as display:
            return self._iterate_with_display(free_form, display)

    def _iterate_with_display(self, free_form, display):
        print_iteration_header(
            self.iterations, self.client.cost, self.compute_budget,
            self.client.last_input_tokens, self.client.last_output_tokens,
            self.client.last_total_context_tokens,
            cost_without_cache=self.client.cost_without_cache,
            context_window_tokens=self.client.context_window_size,
            step_tokens_per_sec=self.client.step_rate_tokens_per_sec,
        )
        self.iterations += 1

        # Generate response from the LLM.  A blank turn (only thinking
        # tokens, no visible text) must NOT end the session — the model
        # simply failed to emit content, usually because it wrote its
        # commands into a reasoning block.  Feed the failure back so it
        # can retry; only give up after several consecutive blanks.
        self.client.last_reasoning_context = {}
        try:
            prompt = self.system_prompt
            if not free_form:
                prompt = _with_command_description_guidance(prompt)
                if (
                    isinstance(self.client, OpenAIBackend)
                    and _OPENAI_COMMAND_GUIDANCE not in prompt
                ):
                    prompt += "\n\n" + _OPENAI_COMMAND_GUIDANCE
            response = self.client.generate_response(prompt, self.context)
        except EmptyResponseError:
            self._empty_response_count += 1
            if self._empty_response_count >= 3:
                raise
            print_error(
                f"Model returned no text content "
                f"(attempt {self._empty_response_count}/3). Injecting feedback.",
                None,
            )
            empty_feedback = (
                "Feedback: Your previous response contained no text content — "
                "it was completely blank. A blank response is interpreted as a "
                "request to end the session, which is almost certainly not what "
                "you intended. This usually happens when commands or replies "
                "are written into reasoning/thinking instead of visible output. "
                "You must always produce visible text, and commands must be "
                "issued as 'Command: name args' lines in your visible response — "
                "never inside thinking. Please respond to your task now."
            )
            # Discard the blank turn's reasoning: there is no assistant
            # message to attach it to, and leaving it would make the NEXT
            # turn inherit a foreign turn's thinking.
            self.client.last_reasoning = ""
            self.context.append(_form_message("user", empty_feedback))
            return True
        except LoopDetectedError as e:
            # A loop was detected mid-stream.  The partial (looping)
            # response was never added to context.  Log it as an error,
            # nudge the model to break the loop, and redo the generation.
            # Bounded: after MAX_LOOP_RETRIES consecutive terminations we
            # give up rather than loop forever.
            self._loop_terminations += 1
            msg = (
                f"Loop detected mid-generation "
                f"(repetition score {e.detection.score:.2f}); terminating "
                f"and retrying ({self._loop_terminations}/{MAX_LOOP_RETRIES}). "
                "Partial output was discarded."
            )
            logging.error(msg)
            print_error(msg, None)
            if self._loop_terminations >= MAX_LOOP_RETRIES:
                raise RuntimeError(
                    "Looping error: the model kept producing looping output; "
                    f"generation was terminated {self._loop_terminations} "
                    "times in a row."
                ) from e
            self.context.append(_form_message("user", LOOP_BREAK_FEEDBACK))
            return True
        reasoning_context = getattr(self.client, "last_reasoning_context", {})
        self.client.last_reasoning_context = {}
        self._empty_response_count = 0
        # A generation that completed (not aborted mid-stream) re-arms the
        # loop-termination budget.
        self._loop_terminations = 0

        # Consume this turn's reasoning exactly once, here — immediately
        # after a completed generation — so it can never leak into a
        # later turn (a failed/interrupted stream never commits it, and
        # a blank turn discards it in the EmptyResponseError branch).
        # The isinstance guard keeps mocked clients (MagicMock attrs are
        # not str) from polluting the context in tests.
        turn_reasoning = getattr(self.client, "last_reasoning", "")
        if not isinstance(turn_reasoning, str):
            turn_reasoning = ""
        self.client.last_reasoning = ""

        if not response:
            return False

        # Fold this generation into the session metrics (per-step
        # tokens/s now; the final panel shows the whole-task rollup).
        # Includes free-form turns so wrap-up / summary / commit calls
        # are accounted for — they are real LLM spend.
        self.client.record_step_metrics()

        # Explicit end_session handling. The command is never dispatched:
        # on its own it ends the session (as a
        # completion block used to); queued alongside other commands it
        # is REJECTED — the other commands still run (so the model
        # reflects on their fresh output) and a notice tells the model
        # to re-issue end_session by itself.  No pending state: each
        # end_session attempt is resolved within its own turn.  The
        # strip happens before filter_content so the filter never clips
        # a queued read command that precedes the end_session line.
        stripped_response, end_session_labels = extract_end_session_commands(response)
        end_session_requested = bool(end_session_labels)

        # Filter response content.  The transcript keeps the FULL turn
        # (sentinel line + completion payload intact): run_agent()
        # extracts the completion from the context after the loop ends,
        # so stripping the payload from the stored message would make
        # every clean end_session ending report as a failure.  Only the
        # text handed to the dispatch pipeline has the sentinel removed.
        response_length = len(stripped_response)
        context_response = filter_content(response)
        response = filter_content(stripped_response)
        filtered_length = len(response)

        if response_length > filtered_length:
            clipped = response_length - filtered_length
            print_clipped(clipped, response, show_commands=self.show_commands)

        # Anti-looping check: detect if the LLM produced the exact same output twice in a row
        if not free_form and self._last_assistant_response is not None and response == self._last_assistant_response:
            self._loop_count += 1
            if self._loop_count >= 3:
                raise RuntimeError("Looping error: LLM produced identical response 3 times in a row.")

            print_error(f"Loop detected (attempt {self._loop_count}/3): LLM produced identical response. Injecting feedback.", None)
            # Remove the previous identical assistant message (the new
            # duplicate has not been appended to context yet).
            if self.context and self.context[-1]["role"] == "assistant":
                self.context.pop()
            # Remove the command-result user message that preceded it,
            # so the injected feedback replaces the stale exchange.
            if self.context and self.context[-1]["role"] == "user":
                self.context.pop()
            # Inject feedback to prevent looping
            loop_feedback = "Feedback: avoid looping and work towards finishing your task."
            self.context.append(_form_message("user", loop_feedback))
            # Reset the assistant response tracker to allow recovery
            self._last_assistant_response = None
            return True

        # Add response to context and process it.  The transcript keeps
        # context_response — the unstripped turn (see above) — so a
        # clean end_session ending is extractable from the context, and
        # free-form turns (budget wrap-up, summaries) are stored as the
        # model wrote them.
        self._append_assistant(context_response, turn_reasoning, reasoning_context)
        self._last_assistant_response = response
        self._loop_count = 0

        if free_form:
            # Internal one-shot call: the reply is plain prose.  Nothing
            # to execute, no guards to run — the caller extracts what it
            # needs from the assistant message just appended.
            return False

        command_response, image_media_tuple_array = process_content(
            response,
            on_command_status=display.status,
            on_command_queue=display.queue,
            end_session_labels=end_session_labels,
            show_commands=self.show_commands,
            blocked_commands=(PLANNING_MODE_BLOCKED_COMMANDS
                              if self.planning_mode else None),
        )
        display.close()

        # Determine if we should continue running.  This must be checked
        # *before* the overbudget prompt is appended — otherwise the
        # "End." sentinel is mutated and the agent fails to terminate
        # even when no commands were found.
        command_called = command_response != "End."
        completion_found = extract_completion(response) is not None

        # Planning mode gate.  Runs BEFORE the tool-results message is
        # framed and appended, so the decision can be folded into that
        # message and actually reach the model (see below).  Fires on an
        # explicit request_approval command, or on a completion block
        # (safety net for a model that skipped the request).  Approve or
        # feedback both keep the loop running; Ctrl+C/EOF at the
        # terminal ends the session cleanly (the plan stays saved, and
        # -r resumes planning mode as-is — the mode flag only flips on
        # approval).
        plan_decision = None
        if self.planning_mode and (
            PLANNING_REQUEST_RE.search(response)
            or completion_found
            or end_session_requested
        ):
            plan_decision = prompt_plan_approval()
            if plan_decision is None:
                print_interrupted()
                return False
            if plan_decision.approved:
                self.planning_mode = False
                safe_console_print(
                    "  \u2713  Plan approved \u2014 continuing in execution mode",
                    style="success",
                )
            else:
                safe_console_print(
                    "  \u21a9  Plan not approved \u2014 sending feedback "
                    "back to the agent",
                    style="warning",
                )

        # Check compute budget
        if self.client.cost > 0.80 * self.compute_budget:
            command_response += "\n" + self.overbudget_prompt
            print_budget_warning(self.client.cost, self.compute_budget)

        # Context window usage guard: an informational notice at the
        # lower (default 50%) threshold and a wrap-up warning at the
        # higher (default 80%) — thresholds and messages configurable
        # via the YAML context_guard block.  Each fires once per
        # session; the notice rides this turn's tool-results message.
        command_response = self._check_context_usage(
            command_response, command_called
        )

        # Label the tool output so it is unmistakably tool-generated
        # rather than user-authored.  The loop-control sentinel above
        # uses the raw command_response, so wrapping here cannot break
        # termination.
        # Fold the plan-approval decision (if the gate fired this turn)
        # into the tool-results message, so the model receives exactly
        # one user message this turn: the command output plus the
        # decision.  (str.replace, not str.format, so user notes with
        # curly braces cannot raise.)
        if plan_decision is not None:
            if plan_decision.approved:
                command_response = (
                    command_response.rstrip("\n") + "\n" + PLAN_APPROVED_FEEDBACK
                )
            else:
                command_response = (
                    command_response.rstrip("\n") + "\n"
                    + PLAN_NOT_APPROVED_FEEDBACK.replace(
                        "{feedback}", plan_decision.feedback)
                )

        framed_response = build_tool_results_message(command_response)

        # Add user message to context (with or without images)
        if len(image_media_tuple_array) == 0:
            message = _form_message("user", framed_response)
        else:
            message = _form_message_with_images("user", framed_response, image_media_tuple_array)
        self.context.append(message)

        # Large command outputs (e.g. file reads) are expensive to
        # re-process on every subsequent call.  Ask the backend to
        # cache them so the prefix stays warm.
        if len(command_response) >= self.LARGE_MESSAGE_CACHE_THRESHOLD:
            self.client.mark_for_caching(message)
            self.client.trim_cache_blocks(self.context)

        # Accidental-stop guard: a response with neither commands nor a
        # completion block almost certainly was not meant to end the
        # session — the model simply forgot both output mechanisms.
        # Give it ONE reminder explaining both mechanisms and one chance
        # to self-correct; if the next response is again content-free,
        # let the session end as it normally would.  A response that
        # does contain a command or a completion block counts as
        # intentional and ends (or continues) normally, and also re-arms
        # the reminder so each incident gets its own single warning.
        if (
            command_called
            or completion_found
            or (end_session_requested and not command_called)
        ):
            self._no_output_reminded = False
        elif self._no_output_reminded:
            print_error(
                "Model produced neither commands nor a completion block "
                "again after one reminder. Ending the session.",
                None,
            )
        elif TOOL_CALL_MARKER in response:
            # A raw tool-call block with no Command line: the model is
            # speaking a format this harness never parses.  Give a
            # targeted correction instead of the generic no-output
            # reminder (same one-reminder budget per incident).
            self._no_output_reminded = True
            print_error(
                "Model response contained a raw tool-call block with "
                "no commands or completion block. Injecting tool-call "
                "reminder (only warning).",
                None,
            )
            self.context.append(_form_message("user", TOOL_CALL_REMINDER))
            return True
        else:
            self._no_output_reminded = True
            print_error(
                "Model response contained neither commands nor a "
                "completion block. Injecting reminder (only warning).",
                None,
            )
            self.context.append(_form_message("user", NO_OUTPUT_REMINDER))
            return True

        # Plan-approval gate outcome for this turn (gate ran above,
        # before the tool-results message was built): continue either
        # way — approved → execute the plan, feedback → revise and
        # re-ask.  An interrupt already returned False.
        if plan_decision is not None:
            return True

        # end_session standing on its own is an explicit intentional
        # stop — end the loop here (as a completion block used to).
        if end_session_requested and not command_called:
            return False

        return command_called

    def _enter_feedback_mode(self, partial_response=None):
        """Pause the agent and wait for user feedback.

        If *partial_response* is provided it is added to the context as
        an assistant message so the conversation remains coherent.

        Returns
        -------
        str | None
            The user's feedback text, or ``None`` if the user chose to
            exit (Ctrl+C in feedback mode).
        """
        self._stats_interrupted = True
        self._stats_update("interrupt")
        if partial_response:
            # No reasoning is attached: an interrupted stream never
            # commits its thinking, and the previous turn's was already
            # consumed when that turn was appended.
            self._append_assistant(partial_response)
        print_interrupt_feedback()
        feedback = get_user_feedback()
        if feedback is not None:
            self._stats_interrupted = False
            self._stats_update("finish", "unfinished")
        return feedback

    def _append_assistant(self, text, reasoning=None, reasoning_context=None):
        """Append an assistant turn to the context, optionally with its
        reasoning.

        The backend exposes the reasoning/thinking tokens streamed during
        the last *completed* generation as ``last_reasoning``;
        :meth:`_iterate` consumes it (exactly once, per turn) and passes
        it here.  When non-empty it is stored on the message as
        ``msg["reasoning"]`` so that:

        * providers that need the model's own historical thinking re-
          sent can echo it back — Cerebras' chat API is stateless and
          preserves past reasoning only when each assistant turn is
          re-sent with its ``reasoning`` field (see
          ``CerebrasBackend._assistant_extras()``);
        * the data survives a session resume — the session file stores
          the context verbatim.

        Every other backend's message formatter ignores the key, so the
        attach is inert elsewhere (notably for local llama.cpp servers,
          which keep their existing wire format byte-for-byte).
        """
        msg = _form_message("assistant", text)
        if isinstance(reasoning, str) and reasoning:
            msg["reasoning"] = reasoning
        if isinstance(reasoning_context, dict) and reasoning_context:
            msg["reasoning_context"] = reasoning_context
        self.context.append(msg)

    def run(self):
        """Run the agent until completion or interruption.

        Ctrl+C behaviour
        -----------------
        * **First Ctrl+C** — the current iteration finishes normally,
          then the agent pauses and waits for user feedback.
        * **Second Ctrl+C** — any running subprocess is terminated,
          output is suspended immediately, partial output is captured,
          and the agent waits for user feedback.
        * **Third Ctrl+C** (or Ctrl+C in feedback mode) — the agent
          exits immediately.

        Budget behaviour
        ----------------
        When the iteration that just finished pushed the cost over
        ``compute_budget``, the agent does not stop dead: it runs one
        final free-form wrap-up turn (see
        :meth:`_run_budget_wrap_up`) in which no commands are
        processed, so the model can record what it finished and emit
        its completion block.  The session then ends through the
        normal pipeline (completion extraction, save,
        episode/commit steps).

        Ending the session
        ------------------
        The session ends when the model issues the explicit
        ``end_session`` command as the sole command of a response (a
        legacy completion block also ends it, for compatibility).  If
        ``end_session`` is queued alongside other commands the end
        attempt is REJECTED: the other commands run and the model is
        told to reflect on their output and re-issue end_session alone.
        """
        self.start_time = time.time()
        self._interrupt_requested = False
        original_sigint = signal.getsignal(signal.SIGINT)

        def _tty_msg(text):
            """Write a bright-yellow message directly to the terminal."""
            try:
                with open("/dev/tty", "w") as tty:
                    tty.write(f"\n\033[93m  ⚠  {text}\033[0m\n")
            except OSError:
                pass

        def _hard_interrupt(signum, frame):
            """Second Ctrl+C: stop current work immediately."""
            terminate_process()
            _tty_msg("Stopping current work…")
            # Restore original handler so a third Ctrl+C kills the agent.
            signal.signal(signal.SIGINT, original_sigint)
            raise KeyboardInterrupt

        def _soft_interrupt(signum, frame):
            """First Ctrl+C: set flag so the loop pauses after the current iteration."""
            self._interrupt_requested = True
            _tty_msg("Interrupt received — will pause after current step. Press Ctrl+C again to stop immediately.")
            # Install hard-interrupt so the next Ctrl+C escalates.
            signal.signal(signal.SIGINT, _hard_interrupt)

        try:
            running = True
            while running:
                # Arm the soft-interrupt handler before each iteration
                self._interrupt_requested = False
                signal.signal(signal.SIGINT, _soft_interrupt)

                try:
                    running = self._iterate()
                except InterruptedResponse as ir:
                    # Hard interrupt during streaming — partial output captured
                    signal.signal(signal.SIGINT, original_sigint)
                    feedback = self._enter_feedback_mode(ir.partial_text)
                    if feedback is None:
                        raise KeyboardInterrupt
                    self.context.append(_form_message("user", feedback))
                    running = True
                    continue
                except KeyboardInterrupt:
                    # Hard interrupt outside of streaming (e.g. during
                    # command execution).  The response was already fully
                    # streamed and added to context so we do not pass
                    # partial text to avoid duplication.
                    signal.signal(signal.SIGINT, original_sigint)
                    feedback = self._enter_feedback_mode()
                    if feedback is None:
                        raise KeyboardInterrupt
                    self.context.append(_form_message("user", feedback))
                    running = True
                    continue

                # Restore default handler while checking flags / feedback
                signal.signal(signal.SIGINT, original_sigint)

                # First Ctrl+C was pressed — iteration finished normally,
                # now pause for user feedback.
                if self._interrupt_requested:
                    self._interrupt_requested = False
                    feedback = self._enter_feedback_mode()
                    if feedback is None:
                        raise KeyboardInterrupt
                    self.context.append(_form_message("user", feedback))
                    running = True

                # A requested pause takes precedence over automatic wrap-up:
                # let the user provide feedback (or exit without more calls).
                # Continuing does not waive the session's budget limit.
                if self.client.cost > self.compute_budget:
                    self._run_budget_wrap_up()
                    break

        except (KeyboardInterrupt, InterruptedResponse):
            # Interruptions outside the iteration handlers (feedback, budget
            # wrap-up, etc.) belong to run_agent's best-effort recovery path.
            raise
        except Exception as e:
            print_error(e, traceback.format_exc())
        finally:
            signal.signal(signal.SIGINT, original_sigint)

    def print_final_summary(self):
        """Render completion only after all session finalization is done."""
        # Print final summary + whole-task metrics (output rate and
        # estimated cost-per-hour are None when no generation completed,
        # which the panel renders as an unmeasured "—" rate / no line).
        elapsed = time.time() - self.start_time
        print_summary(self.client.cost, self.iterations, elapsed, self.compute_budget,
                      self.client.peak_context_tokens,
                      cost_without_cache=self.client.cost_without_cache,
                      context_window_tokens=self.client.context_window_size,
                      total_output_tokens=self.client.total_output_tokens,
                      output_rate_tokens_per_sec=self.client.output_rate_tokens_per_sec,
                      cost_per_hour=self.client.cost_per_hour)

    def _run_budget_wrap_up(self):
        """Give the model one final, command-free turn after overrun.

        The session's budget check (in :meth:`run`) fires *after* the
        iteration that spent the budget, so a hard break there killed
        the session mid-task: no wrap-up, no completion block, and the
        run was reported as a bare failure even when the work was
        mostly done.  Instead the model gets exactly one more
        free-form generation — :meth:`_iterate` in ``free_form`` mode
        never parses or executes a ``Command:`` line — in which it
        records what was done and emits the completion block its
        system prompt requires.  The reply lands in the context, so
        :func:`run_agent` / :func:`_find_latest_completion` report it
        normally.

        For sub-agents (whose only channel back to the parent is the
        subprocess's stdout, populated via the ``stdout`` tool — which
        a free-form turn cannot execute), the wrap-up reply is also
        dumped to real stdout whenever stdout is not a terminal, so
        the parent receives it instead of "no stdout output".
        """
        print_budget_exceeded(self.client.cost, self.compute_budget)
        safe_console_print(
            "  \u23f9  Budget exceeded \u2014 running a final wrap-up turn "
            "(no commands will be processed).",
            style="warning",
        )
        self.context.append(_form_message("user", BUDGET_WRAPUP_PROMPT))
        try:
            self._iterate(free_form=True)
        except (KeyboardInterrupt, InterruptedResponse):
            # Stop immediately; run_agent records the interruption and saves
            # context without running episode or commit finalization.
            raise
        except Exception as e:
            # A failed wrap-up (loop guard, repeated blank turns, …)
            # must not crash an otherwise-finished session.
            logging.warning("Budget wrap-up iteration failed: %s", e)
            return

        reply = ""
        for msg in reversed(self.context):
            if msg["role"] == "assistant":
                reply = msg["content"][0]["text"].strip()
                break
        if reply and not sys.stdout.isatty():
            sys.stdout.write("\n" + reply + "\n")
            sys.stdout.flush()

    def _request_episode_summary(self) -> str | None:
        """Ask the LLM for a short episode summary of this session.

        Returns the summary string, or None if budget was exhausted.
        """
        if self.client.cost > self.compute_budget:
            return None
        feedback = (
            "Feedback: Session complete. Please provide a brief summary "
            "(2-4 sentences) of what you accomplished in this session. "
            "Focus on key decisions, changes made, and any outstanding work. "
            "Do not include any commands — just the summary text."
        )
        self.context.append(_form_message("user", feedback))
        try:
            self._iterate(free_form=True)
        except (KeyboardInterrupt, InterruptedResponse):
            raise
        except Exception as e:
            logging.warning("Episode-summary iteration failed: %s", e)
            return None
        for msg in reversed(self.context):
            if msg["role"] == "assistant":
                return msg["content"][0]["text"].strip()
        return None

    def request_commit_message(self, diff: str = "", files: list[str] | None = None) -> str | None:
        """Review staged changes using the running agent's conversation."""
        if self.client.cost > self.compute_budget:
            return None

        def generate(prompt):
            self.context.append(_form_message("user", prompt))
            response_start = len(self.context)
            self._iterate(free_form=True)
            # Never mistake an older assistant turn for a fresh message.
            for msg in reversed(self.context[response_start:]):
                if msg["role"] == "assistant":
                    return msg["content"][0]["text"]
            return None

        try:
            return review_commit_message(generate, diff, files or [])
        except (KeyboardInterrupt, InterruptedResponse):
            raise
        except Exception as e:
            logging.warning("Commit-message iteration failed: %s", e)
            return None

    def save_context(self):
        """Save conversation context and token state to a JSON session file.

        Delegates to :func:`.session.save_session` which handles atomic
        writes, file permissions, index updates, and stale-session pruning.
        """
        state = {
            'context': self.context,
            'system_prompt': self.system_prompt,
            'total_context_tokens': self.client.last_total_context_tokens,
            'peak_context_tokens': self.client.peak_context_tokens,
            'last_input_tokens': self.client.last_input_tokens,
            'last_output_tokens': self.client.last_output_tokens,
            'cost': self.client.cost,
            'cost_without_cache': self.client.cost_without_cache,
            'call_count': self.client.call_count,
            # So the final metrics panel reflects the whole task across
            # multiple (resumed) legs, not just the last one.
            'total_output_tokens': self.client.total_output_tokens,
            'total_call_duration': self.client.total_call_duration,
            'output_rate_tokens_per_sec': self.client.output_rate_tokens_per_sec,
            'cost_per_hour': self.client.cost_per_hour,
            'planning_mode': self.planning_mode,
            # Context guard: which thresholds have already fired this
            # session — a resumed leg must not re-warn for them.
            'context_guard_fired': sorted(self._context_guard_fired),
            # Step count: so the iteration header and the final
            # "Steps:" panel show the whole task across multiple
            # (resumed) legs, not just the last one.
            'iterations': self.iterations,
            'preserve_reasoning': getattr(self, 'preserve_reasoning', False),
            'stats_task_id': getattr(self, '_stats_task_id', None),
        }
        save_session(self.session_id, self.working_dir, state)

    def load_context(self, session_id=None):
        """Load conversation context and token state from a JSON session file.

        Args:
            session_id: Session ID to load.  If None, uses self.session_id.
        """
        sid = session_id or self.session_id
        data = load_session(sid)

        if getattr(self, "_preserve_reasoning_override", None) is None:
            self.preserve_reasoning = data.get("preserve_reasoning", False) is True
        self.client.preserve_reasoning = getattr(self, "preserve_reasoning", False)
        if getattr(self, "_agent_pool", None) is not None:
            self._agent_pool.preserve_reasoning = self.client.preserve_reasoning
        self.client.last_reasoning_context = {}
        self._stats_task_id = data.get('stats_task_id')
        self.context = data['context']
        # Restore the original system prompt so the prompt cache
        # remains valid across resumed sessions.
        if 'system_prompt' in data:
            self.system_prompt = data['system_prompt']
        self.client.last_total_context_tokens = data.get('total_context_tokens', 0)
        self.client.peak_context_tokens = data.get('peak_context_tokens', 0)
        self.client.last_input_tokens = data.get('last_input_tokens', 0)
        self.client.last_output_tokens = data.get('last_output_tokens', 0)
        # Context guard: which thresholds have already fired (legacy
        # sessions without the key get a fresh, empty set).
        self._context_guard_fired = set(data.get('context_guard_fired', []))
        self.client.cost = data.get('cost', 0.0)
        self.client.cost_without_cache = data.get('cost_without_cache', 0.0)
        self.client.call_count = data.get('call_count', 0)
        self.client.total_output_tokens = data.get('total_output_tokens', 0)
        self.client.total_call_duration = data.get('total_call_duration', 0.0)
        self.client.output_rate_tokens_per_sec = data.get('output_rate_tokens_per_sec')
        self.client.cost_per_hour = data.get('cost_per_hour')
        # Step count: the resumed leg continues numbering where the
        # saved one left off, so the header and the final "Steps:"
        # panel reflect the whole task.  Legacy session files without
        # the key start a fresh count (0).
        self.iterations = data.get('iterations', 0)
        # Planning mode: the saved session's flag is authoritative —
        # a resumed session keeps the mode it was saved in (-p only
        # takes effect for new sessions).
        self.planning_mode = data.get('planning_mode', False)

        # Adopt the loaded session's ID so subsequent saves go to the
        # same file.
        self.session_id = sid

        # Resume is deliberately cache-pure: the restored context is
        # only ever appended to, never mutated.  In particular the
        # original context guard in the first user message (timestamp,
        # working directory, memory snapshot) is left in place so the
        # cached prefix stays byte-identical.  Memory is NOT re-loaded
        # here — only the replaced task message at the tail differs
        # from the previous run.
        first = self.context[0] if self.context else None
        if (
            first is not None
            and first["role"] == "user"
            and first.get("content")
            and CONTEXT_GUARD_HEADER not in first["content"][0].get("text", "")
        ):
            logging.info(
                "load_context: resumed session predates the context-guard "
                "format; leaving context untouched (cache-pure resume)."
            )

        # Remove the last user message and replace with current task
        if self.context and self.context[-1]["role"] == "user":
            self.context.pop()
        else:
            logging.warning(
                "load_context: expected last message role='user', got '%s'. "
                "Appending new task without removing last message.",
                self.context[-1]["role"] if self.context else "<empty>",
            )
        new_message = _form_message("user", build_task_message(self.task))
        self.context.append(new_message)
        # Let the backend annotate the new message for caching (e.g.
        # Anthropic adds cache_control blocks) and trim stale markers.
        self.client.mark_for_caching(new_message)
        self.client.trim_cache_blocks(self.context)


class SessionNotFoundError(Exception):
    """Raised when no restorable session can be found."""


def run_agent(agent_definition, command, budget, save=True, restore=False,
              session_id=None, local_model=None, local_port=8000,
              local_host="localhost", nogit=False, model=None, provider=None,
              planning_mode=False, effort=None, cli_local=False, base_url=None,
              preserve_reasoning=None, cli_online=False, adopt_existing=False,
              show_commands=False):
    """Create and run an agent, optionally restoring a previous session.

    Args:
        agent_definition: YAML config filename
        command: The task string
        budget: Compute budget in dollars
        save: Whether to save context after running
        restore: Whether to restore a previous session
        session_id: Explicit session ID to use/restore.  When restoring
                    without a session ID, the latest session for the
                    current working directory is used.
        local_model: Local model name (if using local API)
        local_port: Port for local API server
        local_host: Hostname for local API server (default "localhost")
        nogit: If True, skip git status check and auto-commit
        show_commands: Show raw command directives, payloads, and live shell output.
        adopt_existing: Explicit CLI consent to adopt existing changes.
               Adds a fresh Git snapshot after any session restoration.
        model: Explicit model name.  Online models are auto-detected
               (no -o needed).  Unknown names require confirmation before local fallback.
        provider: Explicit provider name (e.g. ``"cerebras"``).  Highest
               priority; falls back to the ``.agent`` file, then env,
               then the YAML config.
        planning_mode: If True, start in PLANNING MODE (plan first,
               execute only after the user approves).  Only applies to
               new sessions — a resumed session keeps the mode it was
               saved in.
        effort: Optional reasoning effort (see :class:`Agent`); ``None``
               keeps each backend's per-model default.  Propagated to
               sub-agents via :class:`AgentPool`.
        base_url: Explicit endpoint override (CLI ``--base-url``); takes
                  precedence over configuration and is used verbatim.
        cli_online: Disable local fallback (CLI ``--online``).
        cli_local: True when started with an explicit ``--local`` flag
               (see :class:`Agent`).

    Returns:
        tuple: (completion_text, success_bool, session_id)

    Raises:
        SessionNotFoundError: When restoring and no session can be found.
    """
    # Resolve which session to restore
    restore_sid = None
    if restore:
        if session_id:
            restore_sid = session_id
        else:
            restore_sid = get_latest_session_for_dir(os.getcwd())
            if restore_sid is None:
                raise SessionNotFoundError(
                    "No previous session found for this directory."
                )

    # Use the restore session ID if we have one, otherwise use provided
    effective_sid = restore_sid or session_id

    agent = Agent(agent_definition, command, budget,
                  local_model=local_model, local_port=local_port,
                  local_host=local_host, session_id=effective_sid,
                  model=model, provider=provider,
                  planning_mode=planning_mode, effort=effort,
                  cli_local=cli_local, cli_online=cli_online, base_url=base_url,
                  preserve_reasoning=preserve_reasoning,
                  show_commands=show_commands)

    # Never overwrite a saved session if restoration was interrupted midway.
    context_ready = not (restore and restore_sid)
    try:
        if restore and restore_sid:
            agent.load_context(restore_sid)
            context_ready = True
            if planning_mode and not agent.planning_mode:
                # The saved session's flag is authoritative on resume.
                safe_console_print(
                    "  Note: -p is ignored when resuming — this saved "
                    "session is not in planning mode.",
                    style="warning",
                )
        if adopt_existing and not nogit:
            agent.context.append(_form_message(
                "user", build_adoption_context()))
        agent._start_stats(resume=restore)
        if not (restore and restore_sid):
            # Seed new sessions with a real first turn: explore directory.
            agent._seed_first_turn()

        completion_start = len(agent.context) if restore else 0
        agent.run()
        agent._stats_update("resume")  # Finalization is active work, even after a pause.
        # The completion block is not guaranteed to sit at context[-2]:
        # if the agent's final reply ends with a Worklog line or a trailing
        # Command, the loop runs one more iteration and the completion
        # slides one message earlier.  Scan recent assistant messages
        # newest-to-oldest so a correctly written completion is never
        # reported as a failure merely because of its position.
        completion_result = _find_latest_completion(agent.context[completion_start:])

        completion = completion_result.text if completion_result else "Error"
        success = completion_result.success if completion_result else False

        # ── Episode memory ──────────────────────────────────────────────
        # Prompt the agent for a short episode summary, store it, then
        # squash old episodes if the threshold has been reached.
        try:
            episode_summary = agent._request_episode_summary()
            if episode_summary:
                add_episode(episode_summary, session_id=agent.session_id)

                # After storing, check if we need to squash old episodes.
                if get_episode_count() >= EPISODES_BEFORE_SQUASH:
                    squash_prompt = read_configuration("memory.yaml").get(
                        "squash_prompt",
                        "Compress these episode summaries into one concise paragraph.",
                    )

                    def _squash(input_text: str) -> str:
                        # One-shot side channel on the shared client (same
                        # reasoning as the summarize wrapper above): restore
                        # the main conversation's display token tracking when
                        # done — cost/call_count still accumulate.
                        saved = (agent.client.last_input_tokens,
                                 agent.client.last_output_tokens,
                                 agent.client.last_total_context_tokens)
                        try:
                            ctx = [_form_message("user",
                                                 squash_prompt + "\n\n"
                                                 + input_text)]
                            result = agent.client.generate_response(
                                "You are a concise summarizer.", ctx
                            )
                            agent.client.record_step_metrics()
                            return result
                        finally:
                            (agent.client.last_input_tokens,
                             agent.client.last_output_tokens,
                             agent.client.last_total_context_tokens) = saved

                    squash_episodes(_squash)
        except (KeyboardInterrupt, InterruptedResponse):
            raise
        except Exception as e:
            logging.warning("Episode memory update failed: %s", e)

        # Auto-commit if there are uncommitted changes and git is enabled
        if not nogit and is_git_repo():
            clean, _ = check_git_clean()
            if not clean:
                # Capture the file list up-front so the commit is not an
                # unreviewable black box (risk: git add -A sweeps everything).
                changed_files = get_all_changed_files()
                try:
                    result = review_and_commit(
                        lambda diff, files: (
                            agent.request_commit_message(diff, files), agent.model_name
                        ),
                        files=changed_files,
                    )
                    if result.message:
                        print_warning(
                            f"  ⚡  Auto-committed: {result.message} "
                            f"by {result.model} <{result.email}>")
                        for changed in result.files:
                            print_warning(f"      {changed}")
                except (KeyboardInterrupt, InterruptedResponse):
                    raise
                except Exception as exc:
                    print_warning(f"  ⚠  Auto-commit failed: {exc}")
                    print_warning(
                        "  ⚠  Uncommitted changes remain in the working tree.",
                    )

        agent._stats_update(
            "finish", "interrupted" if getattr(agent, "_stats_interrupted", False)
            else ("successful" if success else "failed"))

        # Persist and display the final totals, including episode memory,
        # optional compression, and commit-message generation above.
        if save:
            agent.save_context()
        agent.print_final_summary()

        return completion, success, agent.session_id
    except (KeyboardInterrupt, InterruptedResponse):
        agent._stats_interrupted = True
        # No episode/commit requests or display on this path. Each recovery
        # operation is best-effort and independent: a second Ctrl-C (or an
        # unavailable stats/session store) must not mask the original interrupt
        # or prevent the other operation from being attempted.
        try:
            agent._stats_update("interrupt")
        except (Exception, KeyboardInterrupt):
            pass
        if save and context_ready:
            try:
                agent.save_context()
            except (Exception, KeyboardInterrupt):
                pass
        raise
    except BaseException:
        agent._stats_update("finish", "failed")
        raise



def main(argv=None):
    """Handle interruptions across dispatch, startup, run, and cleanup."""
    try:
        try:
            return _main(argv)
        finally:
            # Close while Python and Playwright are still fully alive, rather
            # than relying on interpreter teardown. Do not start a browser.
            browser_module = sys.modules.get(__package__ + ".tools.web_browser")
            if browser_module is not None:
                try:
                    browser_module.close_browser(raise_on_interrupt=True)
                except (KeyboardInterrupt, InterruptedResponse):
                    raise
                except Exception:
                    pass
    except (KeyboardInterrupt, InterruptedResponse):
        # Reporting is best-effort too, including another Ctrl-C while writing.
        try:
            print_interrupted()
        except (Exception, KeyboardInterrupt):
            pass
        return 130


def _main(argv=None):
    """Dispatch configuration commands, or parse arguments and run the agent."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "stats":
        from .cli.stats_cli import main as stats_main
        return stats_main(argv[1:])
    if argv and argv[0] == "model":
        from .cli.models_cli import main as models_main
        return models_main(argv[1:], default_scope="folder", prog="agent model")
    # Register signal handler here rather than at import time so that
    # importing this module as a library doesn't install a handler as a
    # side-effect.
    signal.signal(signal.SIGTERM, sigterm_handler)
    parser = argparse.ArgumentParser(
        description="Autonomous AI agent",
        epilog="Configure defaults: agent model set MODEL [--global] [--provider NAME]. "
               "See agent model --help for model management commands. Usage: agent stats [--global] [--verbose].",
    )
    parser.add_argument(
        'command', type=str, nargs='?',
        help='A command string like "update my system".  Optional when '
             'using --list-models.')
    parser.add_argument('-b', '--compute-budget', type=float, default=2.0, help='Compute budget in dollars')
    parser.add_argument('-r', '--restore', action='store_true',
                        help='Restore the latest session for the current directory')
    parser.add_argument('-s', '--session', type=str, default=None,
                        help='Session ID to use or resume (max 10 alphanumeric chars)')
    local_group = parser.add_mutually_exclusive_group()
    local_group.add_argument('-l', '--local', action='store_true',
                             help='Use a local OpenAI-compatible API server (also enabled automatically when the LOCAL_MODEL env var is set)')
    local_group.add_argument('-o', '--online', action='store_true',
                             help='Use an online provider; disable local fallback and ignore LOCAL_MODEL and inherited local endpoints')
    parser.add_argument('-m', '--model', type=str, default=None,
                        help='Model to use. Online models are auto-detected '
                             '(no -o needed). Unknown model names require confirmation '
                             'before local fallback; -o/--online disables fallback.')
    parser.add_argument('-P', '--provider', type=str, default=None,
                        help='Backend provider to use (e.g. anthropic, openai, '
                             'cerebras, gemini, kimi, deepseek, minimax). '
                             'Overrides the .agent file and AGENT_MODEL_PROVIDER.')
    parser.add_argument(
        '-e', '--effort', type=str, default=None,
        help='Reasoning/thinking effort: none, low, medium, high, xhigh, '
             'max (aliases: off, mid, extra, ultra).  Validated against '
             'this scale, then clamped per-model by the backend (e.g. '
             'Kimi K3 accepts max only).  Omit to keep each backend\'s '
             'per-model default.  Can also be set via the effort key in '
             '.agent / agent_config.yaml or AGENT_EFFORT.',
    )
    parser.add_argument(
        '--preserve-reasoning', action=argparse.BooleanOptionalAction, default=None,
        help='Replay reasoning_content in local/OpenAI-compatible assistant history '
             '(experimental, for Strata; off by default). Saved on resume; '
             '--no-preserve-reasoning explicitly disables local replay.',
    )
    parser.add_argument('--base-url', default=None,
                        help='Exact API endpoint; overrides configured base_url '
                             '(include /v1 for OpenAI-compatible servers)')
    parser.add_argument('--port', type=int, default=None,
                        help='Port for the local API server (default: LOCAL_LLM_PORT or 8000)')
    parser.add_argument('-H', '--host', type=str, default=None,
                        help='Hostname for the LLM API server (default: LOCAL_LLM_HOST or localhost)')
    parser.add_argument('-a', '--agent', type=str, default='basic_agent.yaml',
                        help='Agent definition YAML file (default: basic_agent.yaml)')
    parser.add_argument('--show-commands', action='store_true',
                        help='Show full command directives, payloads, and live output '
                             'instead of only their descriptions')
    parser.add_argument('--nogit', action='store_true',
                        help='Disable git status check and auto-commit')
    parser.add_argument('-p', '--plan', action='store_true',
                        help='Planning mode: the agent explores and writes a '
                             'plan but changes no state until you approve '
                             'continuation at the terminal')
    parser.add_argument(
        '--list-models', nargs='?', const='__all__', default=None,
        metavar='PROVIDER',
        help="List available models and exit.  Optionally filter by "
             "provider (e.g. --list-models anthropic). "
             "Use agent-models to discover and apply catalog updates.",
    )

    args = parser.parse_args(argv)

    # --list-models: show table and exit (no git check, no agent startup).
    if args.list_models is not None:
        provider = args.list_models if args.list_models != '__all__' else None
        print_model_table(provider)
        return

    if not args.command:
        parser.error("the following argument is required: command")

    # Global backend config (~/.agents/agent_config.yaml): report a
    # squatted global config path — a non-file at that location used to
    # silently drop the backend pin for every project without its own
    # .agent file; the notice keeps that state visible.
    report_home_config()

    # Pre-flight: require consent to include existing changes in auto-commit.
    adopt_existing = False
    if not args.nogit and is_git_repo():
        clean, msg = check_git_clean()
        if not clean:
            if not confirm_dirty_repo(msg):
                print_error("Cancelled. Commit or stash your changes, or use "
                            "--nogit to disable automatic commits.", None)
                sys.exit(1)
            adopt_existing = True

    # Resolve --port default: CLI flag > LOCAL_LLM_PORT env var > 8000
    if args.port is None:
        port_env = os.environ.get('LOCAL_LLM_PORT')
        if port_env is not None:
            try:
                args.port = int(port_env)
            except ValueError:
                parser.error(f'LOCAL_LLM_PORT must be a valid integer, got: {port_env!r}')
        else:
            args.port = 8000

    # Resolve --host default: CLI flag > LOCAL_LLM_HOST env var > localhost
    if args.host is None:
        args.host = os.environ.get('LOCAL_LLM_HOST', 'localhost')

    # Validate session ID if provided
    if args.session:
        try:
            validate_session_id(args.session)
        except ValueError as e:
            parser.error(str(e))

    # Validate --effort up front so a bad value is a clean CLI error
    # (exit code 2 + usage) rather than a session that dies on the first
    # API call.  parse_effort also normalises aliases to the canonical
    # scale; backends do the per-model clamping themselves.
    effort_arg = None
    if args.effort is not None:
        try:
            effort_arg = parse_effort(args.effort)
        except ValueError as e:
            parser.error(str(e))

    command = args.command
    if not sys.stdin.isatty():
        piped_content = sys.stdin.read()
        if piped_content:
            backticks = '`' * 5
            command = command + "\n" + backticks + "\n" + piped_content + "\n" + backticks

    # Resolve model selection (full ruleset in resolve_backend_target):
    # -m/--model takes highest priority — a hosted model auto-selects
    # its provider; implicit local fallback requires user confirmation
    # -o/--online disables local fallback and ignores inherited local settings
    # -l/--local forces the local server — the model may also come
    #   from LOCAL_MODEL or a "model:" config pin (clean error if
    #   nothing names one)
    # With neither -m nor -o, the LOCAL_MODEL env var auto-enables
    # local mode.
    model_arg = args.model
    local_model = (
        os.environ.get('LOCAL_MODEL')
        if model_arg is None and not args.online
        else None
    )

    try:
        completion, success, sid = run_agent(
            args.agent, command, args.compute_budget,
            restore=args.restore, session_id=args.session,
            local_model=local_model, local_port=args.port,
            local_host=args.host, nogit=args.nogit,
            model=model_arg, provider=args.provider,
            planning_mode=args.plan, effort=effort_arg,
            cli_local=args.local, cli_online=args.online, base_url=args.base_url,
            preserve_reasoning=args.preserve_reasoning,
            adopt_existing=adopt_existing, show_commands=args.show_commands)
    except ValueError as e:
        # Resolver model validation (e.g. --local with no model anywhere):
        # a clean CLI error, not a traceback.
        parser.error(str(e))
    except SessionNotFoundError as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)

    # Display session info
    if args.restore:
        safe_console_print(f"  ↻  Resumed session [bright_cyan]{sid}[/]", style="info")
    else:
        safe_console_print(f"  ◈  Session [bright_cyan]{sid}[/]", style="info")

    print_completion_result(completion, success)


if __name__ == "__main__":
    sys.exit(main())
