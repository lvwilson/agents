# Project Structure — `agents`

> **Purpose of this file:** Quick-reference map for AI agents (and humans) working on this codebase. Describes where things live, how they connect, and what to watch out for.

---

## Overview

`agents` is an autonomous AI software engineering system organized in two layers within a single package. The **reasoning layer** (`agents.agents`) owns the conversation loop, LLM client management, cost tracking, and start/stop decisions. The **tooling layer** (`agents.tools`) handles command parsing and execution against the filesystem, shell, image tools, and web browser.

**Core loop:** `generate → parse → execute → feed back`. The LLM's own reasoning (guided by the system prompt) *is* the control flow — there is no planner, task graph, or state machine.

---

## Directory Layout

```
agents/                          ← repo root
├── structure.md                 ← THIS FILE
├── README.md                    ← User-facing docs, installation, usage
├── pyproject.toml               ← Package config & dependencies
├── requirements.txt             ← Pinned dependencies (mirrors pyproject.toml)
├── LICENSE
│
├── agents/                      ← Python source package (reasoning layer)
│   ├── agents.py                ← ENTRY POINT — Agent class, main(), CLI arg parsing
│   ├── llm_backend.py           ← Abstract base class: LLMBackend, StreamHandler, retry logic
│   ├── ui.py                    ← All Rich console output (banners, headers, spinners, RichStreamHandler)
│   ├── session.py               ← Session persistence (JSON files in /tmp)
│   │
│   ├── backends/                ← Provider-specific LLM implementations (lazy-loaded)
│   │   ├── __init__.py          ← Backend registry & factory: create_backend()
│   │   ├── anthropic_backend.py ← AnthropicBackend — Claude models, prompt caching
│   │   ├── openai_backend.py    ← OpenAIBackend — GPT models, Responses API (hosted)
│   │   ├── openai_compat_backend.py ← OpenAICompatBackend — shared chat-completions base
│   │   ├── cerebras_backend.py  ← CerebrasBackend — Cerebras Inference (official SDK)
│   │   ├── gemini_backend.py    ← GeminiBackend — Gemini models, server-side context caching
│   │   ├── deepseek_backend.py  ← DeepSeekBackend — Anthropic-compatible endpoint
│   │   ├── kimi_backend.py      ← KimiBackend — OpenAI-compatible (moonshot)
│   │   └── minimax_backend.py   ← MinimaxBackend — Anthropic-compatible endpoint
│   │
│   ├── config.py                ← `.agent`/agent_config.yaml config (project > global > env)
│   │
│   ├── tools/                   ← Tooling layer (command parsing & execution)
│   │   ├── __init__.py          ← Public API: process_content, filter_content, strip_end_session, terminate_process
│   │   ├── parser.py            ← Command parser — extracts commands from LLM output, resolves the end_session sentinel
│   │   ├── functions.py         ← Tool implementations (file I/O, shell, code manipulation, web)
│   │   ├── codemanipulator.py   ← AST-based Python code manipulation
│   │   ├── code_scissors.py     ← Line-based text cutting operations
│   │   ├── findreplace.py       ← Search/replace block parsing
│   │   ├── web_browser.py       ← Playwright headless browser singleton
│   │   └── summarize.py         ← LLM-powered file/folder summarization with caching
│   │
│   ├── basic_agent.yaml         ← DEFAULT config — file I/O, find-and-replace, shell, images
│   └── manipulator_agent.yaml   ← ALT config — AST-based Python code manipulation commands
│
└── tests/                       ← Test suite
    ├── test_code_scissors.py
    ├── test_code_scissors_extended.py
    ├── test_find_replace.py
    └── test_manipulator.py
```

---

## Key Files in Detail

### `agents/agents.py` — Entry Point & Agent Orchestrator

- **`Agent` class** — The central orchestrator. Holds conversation context, system prompt, LLM backend, and budget.
  - `__init__()` — Loads the `.agent` config + YAML config, resolves provider/model/base_url/temperature (CLI flags > project `.agent` > global `~/.agents/agent_config.yaml` > env vars > YAML > provider default), creates backend via `create_backend()`, builds system prompt with OS/shell/date/user info, displays startup banner.
  - `_iterate()` — One turn of the conversation loop: calls `generate_response()`, folds the step into the session metrics via `client.record_step_metrics()` (free-form turns included), runs `filter_content()` and `process_content()` (from `agents.tools`), appends results, checks budget, runs the context-window usage guard, marks large messages for caching.
  - Context-window usage guard — as the conversation fills the model's context window, `_check_context_usage()` tells the model where it stands: an **informational** notice at the lower threshold (default 50% of the window) and a **wrap-up warning** at the higher one (default 80%) — a window that fills mid-task otherwise dies on a hard provider 400 with no recorded state. The notice is folded into the current turn's tool-results message (same delivery path as the budget overage prompt), fires at most once per session per level, and the fired set is persisted with the session file (resumes never re-warn). Thresholds and messages are configurable via the YAML `context_guard` block (`info` / `warn` percentages — `0` disables a level — plus `info_message` / `warn_message` templates with `{pct}` / `{used}` / `{window}` placeholders, substituted via `str.replace` so user text with braces cannot raise).
  - `run()` — Loops `_iterate()` until the loop ends (explicit `end_session` command, a command-free response after one reminder, KeyboardInterrupt, or error); at 100% budget it runs one final free-form wrap-up turn (no commands processed) so the model can record the work done and emit its completion block, then ends.
  - `save_context()` / `load_context()` — Pause/resume of full conversation state including token counts, costs, the session metrics rollup, and the step count (so a resumed session keeps the whole-task step number, tokens/rate, and cost-per-hour).
  - `LARGE_MESSAGE_CACHE_THRESHOLD = 10_000` — Character threshold for requesting backend caching of a user message.
- **`run_agent()`** — High-level function: creates Agent, optionally restores context, runs, extracts the completion (block or explicit end_session ending) from the transcript.
- **`extract_completion()`** — Parses the completion block from the LLM's response (5-backtick-wrapped; `Completion:` on its own line after the fence, or immediately after it).
- **`main()`** — CLI entry point with argparse. Supports `-b` budget, `-r` restore, `-l` local mode, `-p` port. Reads piped stdin.

**Integration with tools subpackage** (the internal boundary):
- `process_content(response)` → parses commands from LLM output, executes them, returns `(text_result, image_tuples)`. `end_session` is never dispatched: alone it yields the `"End."` sentinel; alongside other commands the end attempt is REJECTED (notice prepended) and the rest run.
- `filter_content(response)` → trims output when LLM queues multiple read commands
- `strip_end_session(response)` → removes the end_session line + its payload; returns `(cleaned_text, found)`
- `terminate_process()` → kills any running subprocess (used in SIGTERM handler)
- `get_default_shell()` → used in system prompt construction

### `agents/llm_backend.py` — Abstract Base Class

- **`StreamHandler`** — Callback protocol for streaming events (`on_stream_start`, `on_stream_token`, `on_stream_end`, `on_retry`, `on_error`). Default is silent no-op (headless mode).
- **`NullStreamHandler`** — Alias for the base `StreamHandler` (no-op).
- **`RATE_LIMIT` / `TRANSIENT`** — Error classification constants.
- **`LLMBackend` (ABC)** — Unified interface all providers implement:
  - **Retry template:** `_run_with_retries(attempt_fn)` — exponential backoff with jitter for rate limits, fixed retry count for transient errors. Manages `on_stream_start`/`on_stream_end` lifecycle. Records the wall-clock duration of the *final (successful)* generation in `last_call_duration` (per-attempt timing, so retry back-off sleeps are never counted) — the single choke point every provider flows through.
  - **Abstract:** `generate_response(system_prompt, context)` → `str`, `display_name` property.
  - **Virtual (with defaults):** `context_window_size` (256K default), `mark_for_caching()`, `trim_cache_blocks()`, `calculate_cost()`, `record_step_metrics()`.
  - **`record_step_metrics()`** — folds one completed generation into the session rollup: accumulates `total_output_tokens` / `total_call_duration` and derives `step_rate_tokens_per_sec` (this step), `output_rate_tokens_per_sec` (whole session), and `cost_per_hour` (cost ÷ elapsed generation time → $/hr at the observed pace). A no-op when `last_call_duration <= 0`.
  - **Subclass hooks:** `_classify_error(e)` → `RATE_LIMIT`|`TRANSIENT`, `_extract_retry_after(e)` → optional seconds.
  - **State tracking:** `cost`, `cost_without_cache`, `call_count`, `last_input_tokens`, `last_output_tokens`, `last_total_context_tokens`, `peak_context_tokens`, plus the metrics above (`last_call_duration`, `total_output_tokens`, `total_call_duration`, `output_rate_tokens_per_sec`, `cost_per_hour`, `step_rate_tokens_per_sec`).
  - **Retry config constants:** `RETRY_TIMEOUT=300`, `RETRY_BASE_DELAY=1`, `RETRY_MAX_DELAY=60`, `RETRY_BACKOFF_FACTOR=2`, `MAX_ERROR_RETRIES=3`, `TRANSIENT_RETRY_DELAY=2`.

### `agents/ui.py` — Rich Console UI

- Owns the `Console` instance (writes to `/dev/tty` to keep stdout clean).
- **Theme:** `agent_theme` with styles for stream, info, success, warning, error, cost, muted.
- **Display functions:** `print_banner()`, `print_iteration_header()`, `print_summary()` / `build_final_metrics()`, `print_completion_result()`, `print_context_used()`, `print_budget_warning()`, `print_budget_exceeded()`, `print_error()`, `print_interrupted()`, `print_sigterm()`, `print_clipped()`.
  - `print_context_used()` shows the "Context Window Filling Up" panel when the context guard's wrap-up warning fires.
  - `print_iteration_header()` shows cost, budget bar, and — once a step's rate is measured — the previous step's `rate:` (tokens/second) in the info line.
  - `build_final_metrics()` (called by `print_summary()`) renders the closing "Session Complete" panel of salient whole-task metrics: cost (with cache-savings %), steps, duration, budget bar, peak context, total output tokens, overall output rate (tok/s), and the estimated **cost per hour**.
- **Helpers:** `build_budget_bar()`, `build_context_bar()`, `format_tokens()`, `format_rate()`, `format_duration()`, `safe_console_print()`, `create_spinner()`.
- **`RichStreamHandler(StreamHandler)`** — Interactive terminal implementation of the stream callback protocol. Manages spinner → streaming text transition. This is passed to backends to decouple them from Rich.

### `agents/backends/__init__.py` — Backend Registry & Factory

- **`_REGISTRY`** — Maps provider name → `(module_path, class_name)`: `"anthropic"`, `"openai"`, `"cerebras"`, `"gemini"`, `"deepseek"`, `"kimi"`, `"minimax"`.
- **`_BASE_URL_OVERRIDES`** — When a provider is given a custom `base_url`, some providers route to an OpenAI-compatible *chat-completions* backend instead of their hosted one.  `openai` + `base_url` → `OpenAICompatBackend` (local servers implement chat completions, not the Responses API).
- **`create_backend(provider, model=, base_url=, cache_step=, stream_handler=)`** — Lazy-imports the provider module on first use (honouring the base_url override), instantiates and returns the backend. Keeps startup fast and avoids hard SDK dependencies.
- **`list_available_models(provider_filter=)`** — Aggregates `MODEL_PRICING` / `MODEL_CONTEXT_WINDOWS` / `MODEL_DISPLAY_NAMES` from every registered backend for `--list-models`.

### Model discovery and catalog overlays

- **`agents/model_catalog.py`** — Strict version-1 JSON schema, offline bundled/user metadata merging, cross-provider ownership validation, atomic explicit updates, and per-instance metadata application before backend initialization. User overlay: `~/.agents/model_catalog.json`, overridable with `AGENT_MODEL_CATALOG`. Backend class dictionaries remain unchanged; generic local OpenAI-compatible clients do not inherit hosted metadata.
- **`agents/model_catalog.json`** — Reviewed, packaged OpenAI, Gemini, and Anthropic metadata with source URLs and verification dates; pricing/tiering, context/output limits, supported efforts, and sampling restrictions.
- **`agents/model_discovery.py`** — Explicit model-list adapters for OpenAI, Anthropic, Cerebras, DeepSeek, Gemini, and Kimi. Fixed HTTPS destinations, no redirects, bounded responses/timeouts/pagination, no guessed pricing/capabilities. MiniMax remains import-only.
- **`agents/cli/models_cli.py`** — `agent-model` (compatibility alias `agent-models`): `list [--provider NAME] [--table]`, `set-default MODEL` (alias `set`) with shared global/project selection options, `discover PROVIDER [--model ID] [--apply]`, and `import FILE [--apply]`. JSON listing by default, diagnostics stderr; catalog updates preview by default. Only explicit `set-default`/`set` writes default configuration, using `tools/default_model.py` shared validation and atomic persistence. No agent startup or inference calls.
- **Integration** — `list_available_models()` overlays the same metadata consumed by backend instances. `_online_models()` refreshes from the offline catalog so explicit updates are visible without stale routing caches. OpenAI and Anthropic read per-model output/effort/temperature options and tier/cache-write pricing; Gemini uses its provider-specific caching and thinking controls. Metadata remains isolated per backend instance.
- **Tests** — `tests/test_model_discovery.py` covers malformed catalogs, ownership collisions, atomic failures, adapter authentication/pagination, CLI preview/apply, metadata isolation, and Sol/Terra request/billing integration.

### `agents/backends/anthropic_backend.py` — Claude Provider

- **`AnthropicBackend(LLMBackend)`** — Uses `anthropic` SDK.
- **Prompt caching:** Anthropic-specific `cache_control: {"type": "ephemeral"}` annotations. `mark_for_caching()` and `trim_cache_blocks()` manage up to 2 active cache blocks. System prompt is always wrapped as a cacheable content block. Cache blocks placed every `cache_step` calls (default 2).
- **Pricing:** Catalog input/output/cache-write/cache-read rates, with legacy 1.25× write/0.1× read fallbacks. Haiku 5.5 prices the entire request at 5× above 100K total input tokens (including cache reads/writes).
- **Context windows:** Per-model; the four current Claude models use 1M tokens, loaded from the reviewed catalog.
- **MiniMax routing:** Special API key validation for MiniMax models (prefix check).
- **Error classification:** `anthropic.RateLimitError` → `RATE_LIMIT`, everything else → `TRANSIENT`.
- **Streaming:** Uses `client.messages.stream()` context manager; event-based iteration when thinking is on (or for local servers) so interleaved thinking/text blocks are handled correctly.
- **Thinking:** The latest Fable 5.2, Opus 5.5, Sonnet 5.5, and Haiku 5.5 models use adaptive thinking by default, as do retained Opus 5/Fable 5. `CLAUDE_THINKING_ENABLED=true` requests readable summaries on these models and opts older Claude 4.6 models into thinking. No adaptive budget is sent. Explicit effort uses catalog-supported levels via `extra_body.output_config.effort`; omission keeps server defaults, and `none` clamps to `low` on current models. Unknown IDs gain no inferred thinking/effort capability.
- **max_tokens:** 128,000 for current models, with per-instance catalog overrides applied to `MODEL_MAX_OUTPUT`. Current models omit sampling parameters and legacy beta headers, even with thinking enabled or a proxy endpoint.
- **Response handling:** Always iterates stream events, dispatching thinking/text separately; concatenates text blocks only for command parsing. Signed thinking blocks (including empty thinking text) are captured separately for opt-in same-model replay; prefix edits may invalidate newer signatures. No native API tool execution is added.

### `agents/backends/openai_backend.py` — OpenAI Provider

- **`OpenAIBackend(LLMBackend)`** — Uses `openai` SDK with the **Responses API** (not Chat Completions).
- **Message translation:** `_format_messages()` converts internal format to Responses API format (`input_text`, `input_image`, `output_text`). Includes `_validate_responses_input()` for role/content-type validation.
- **Pricing:** Per-model dicts. Cache read at 50% input cost.
- **Context windows:** Per-model, all currently 128K.
- **Error classification:** `openai.RateLimitError` → `RATE_LIMIT`.
- **Streaming:** Uses `responses.create(stream=True)`, handles `response.output_text.delta` and `response.completed` events.
- **max_tokens:** 16384.
- **No prompt caching support** (uses base class no-op `mark_for_caching`/`trim_cache_blocks`).

### `agents/backends/openai_compat_backend.py` — Shared OpenAI-Compatible Base

- **`OpenAICompatBackend(LLMBackend)`** — Common implementation for any OpenAI-compatible **chat-completions** endpoint (`POST /v1/chat/completions` with `stream` + `stream_options={"include_usage": true}`).  Client-agnostic: relies only on `client.chat.completions.create(...)`.
- **Subclass hooks:** `_rate_limit_error_class()`, `_resolve_credentials(base_url)`, `_build_client(api_key, base_url)`, `_extra_create_kwargs()`.  Default builds the `openai` SDK client from `OPENAI_API_KEY`.
- **Streaming:** iterates chunks; collects `delta.content`, streams `delta.reasoning` / `delta.reasoning_content` to the reasoning hooks (never into the response), accumulates `delta.tool_calls` for post-response logging, and captures the trailing `usage` chunk. Reasoning from finished turns can be saved as model-scoped `reasoning_context` for replay. Generic and local replay is opt-in.
- **Message formatting:** `_format_messages()` calls the `_assistant_extras(message)` hook for assistant turns — empty by default, overridden by subclasses that need to attach API-specific fields (see `CerebrasBackend`).
- **Used by:** the `openai` provider when a custom `base_url` is set, and by `CerebrasBackend` / `KimiBackend`.

### `agents/backends/cerebras_backend.py` — Cerebras Provider

- **`CerebrasBackend(OpenAICompatBackend)`** — Uses the official `cerebras_cloud_sdk` (`Cerebras` client, `client.chat.completions.create`).  Default base URL `https://api.cerebras.ai`.
- **Credentials:** `CEREBRAS_API_KEY` env var (placeholder `"local"` for a custom/proxy `base_url` with no key).
- **Reasoning:** per-model `reasoning_effort` injected via `_extra_create_kwargs()` (`qwen-3.8-27b` → `high`, `gpt-oss-120b` → `medium`); returned separately in `delta.reasoning` and streamed to the UI.
- **Multi-turn reasoning preservation:** the Cerebras API is stateless — the model's own historical thinking is preserved only when each assistant turn is re-sent with the `reasoning` field the API returned for it. The formatter prefers model-scoped `reasoning_context` when present and falls back to the legacy assistant `reasoning` field for compatibility. `clear_thinking` is never sent (omission = preserve, the desired behaviour). Verified live: a follow-up question answered from the model's own past thinking. Trade-off of the always-preserve policy: every subsequent call re-sends the entire accumulated thought trail as input (billed at the full input price — cache reads earn no discount), so long reasoning-heavy sessions consume the 128K context window and the input budget faster than they otherwise would.
- **Pricing:** `qwen-3.8-27b` $0.99/M in, $1.49/M out; `gpt-oss-120b` $0.35/M in, $0.75/M out.  Cache reads bill at the full input price (Cerebras caching is a latency feature, not a discount), so `cache_read_cost == input_token_cost`.
- **Context windows:** `qwen-3.8-27b` 128K, `gpt-oss-120b` 131K.  Max output 40K (paid tier) per model.

### `agents/backends/gemini_backend.py` — Google Gemini Provider

- **`GeminiBackend(LLMBackend)`** — Uses `google-genai` unified SDK.
- **Recent models:** Bundled catalog registers `gemini-4-carbon`, `gemini-4-neon`, `gemini-helium`, `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.6-flash`, and `gemini-3.5-flash-lite`, with exact 1,048,576-token windows, synchronous 65,536-token caps, reviewed pricing, and per-model effort levels. Deprecated `gemini-4-argon` and non-text endpoints are not registered.
- **Provider default:** `gemini-4-carbon` (also the backend constructor default, replacing deprecated `gemini-4-argon`).
- **Gemini 4 / Helium:** GenerateContent streaming; implicit caching only (never creates/references explicit caches), no temperature, 900,000 ms HTTP timeout. Input/thinking/output share the context window; background/continuation long decode is not implemented.
- **Dated pricing:** Catalog `pricing_schedule` contains ordered `{effective_from: "YYYY-MM-DD", pricing: {...}}` entries with complete validated prices. Metadata loading selects the latest effective price using UTC, consistently for model tables and new backend instances. A user overlay specifying `pricing` without a schedule clears inherited future prices. Carbon changes on 2026-12-01; 3.8/3.6 Flash change on 2027-01-01.
- **Server-side context caching:** Creates/manages server-side caches with TTL (300s). Caches all messages except the last user message. Charges storage cost upfront. Auto-invalidates and retries on cache errors.
- **Message translation:** `_translate_messages()` converts to Gemini `Content`/`Part` objects. Maps `"assistant"` → `"model"` role.
- **Pricing:** Per-model dicts with explicit `cache_read_cost` and `cache_storage_cost_per_hour`.
- **Context windows:** Per-model, up to 2M tokens (Pro) or 1M (Flash).
- **Error classification:** Checks `google.api_core.exceptions.ResourceExhausted`/`TooManyRequests`, falls back to string matching for `"429"`/`"RESOURCE_EXHAUSTED"`.
- **Streaming:** Uses `generate_content_stream()`.
- **max_tokens:** 16384.

### Thinking / reasoning controls (per provider)

How each backend requests thinking, and the ceiling reasoning can consume (reasoning tokens count against the per-call output cap — there is no separate thinking cap anywhere):

| Provider | What the harness sends | Thinking on | Max output per call (incl. reasoning) |
|---|---|---|---|
| Anthropic (Claude) | `thinking={"type":"adaptive"}` — model decides depth; no `budget_tokens` | Opt-in: `CLAUDE_THINKING_ENABLED=true` (default off) | 128,000 (`MODEL_MAX_OUTPUT`) |
| Cerebras | `reasoning_effort`: `high` (qwen-3.8-27b), `medium` (gpt-oss-120b); `none` disables (qwen only — must be sent explicitly, omission means server default). Past assistant `reasoning` is echoed back per turn (stateless API; `clear_thinking` never sent → preserve) | Always (unless `none`) | 40,000 (`MODEL_MAX_COMPLETION`, paid tier) |
| DeepSeek | Always-on thinking + `output_config={"effort": "max"}` default, sent via `extra_body`; bare `thinking={"type":"enabled"}` (the endpoint accepts that shape — verified live — and ignores `budget_tokens` anyway) | Always | 128,000 (parent fallback `max_tokens`) |
| Kimi | `reasoning_effort="max"` (K3 accepts only `max`) | Always | 131,072 (`MAX_COMPLETION_TOKENS`) |
| MiniMax | Bare `thinking={"type":"enabled"}`; the endpoint ignores the parameter for M2.x and always emits thinking | Always (cannot be disabled) | 128,000 (parent fallback) |
| OpenAI (hosted) / OpenAI-compatible | No thinking parameter; servers that emit reasoning stream `delta.reasoning` / `delta.reasoning_content` to the UI | Server decides | 16,384 (`MAX_COMPLETION_TOKENS`) |
| Gemini | Catalogued models: `thinking_config.thinking_level`; omitted without `--effort`. Canonical `none` maps to `minimal` where supported, otherwise clamps to `low` | Server default when omitted | 65,536 for bundled Argon/Flash/Lite; legacy models retain 16,384 |

**`--effort` / `-e` flag and the `effort` config key** — one user-facing knob across providers: canonical scale `none, low, medium, high, xhigh, max` (aliases `off`, `mid`, `extra`, `ultra`, …) normalised by `parse_effort()` and clamped per provider by `map_effort()` to the levels each model accepts, so no request 400s. Precedence: flag → `effort` key in `.agent`/`agent_config.yaml` → per-model backend default. Omitted (no flag/key) preserves each backend's existing per-model emission. Sub-agents inherit the effort via the pool.

### `agents/tools/` — Tooling Layer

The `tools` subpackage handles all command parsing and execution. It knows nothing about LLM providers, conversation history, or budgets.

- **`__init__.py`** — Public API: re-exports `process_content`, `filter_content`, `terminate_process`, `get_default_shell`, `register_llm`.
- **`parser.py`** — Command parser. Extracts `Command:` directives and backtick-delimited payloads from LLM output. A leading `--description "Short action"` supplies the execution label without changing tool arguments. `process_content()` dispatches to tool functions (`end_session` is resolved there, never dispatched). `filter_content()` trims output when multiple read commands are queued. `strip_end_session()` removes the end_session line + payload (the transcript keeps the full turn so the completion stays extractable).
- **`default_model.py`** — `set_default_model` tool: validates a global/project backend selection, checks startup routing round-trips, and persists model/provider/base_url using the comment-preserving atomic writer in `config.py`. Does not change the active backend; blocked during planning mode.
- **`functions.py`** — All tool implementations: file I/O (`read_file`, `write_file`, `append_to_file`), find-and-replace, line-based text operations (code scissors wrappers), AST code manipulation wrappers, shell execution (`run_console_command` with PTY), `stdout`, `summarize`, and all web browser command wrappers.
- **`codemanipulator.py`** — AST-based Python code manipulation. Uses `ast.NodeTransformer` to read/replace/insert/remove code at dot-separated addresses (e.g. `ClassName.method_name`). Formats output with `black`.
- **`code_scissors.py`** — Line-based text cutting operations: `insert_before`, `insert_after`, `replace_before`, `replace_after`, `replace_between`.
- **`findreplace.py`** — Validates SEARCH/REPLACE blocks against an original in-memory snapshot, then applies valid, non-overlapping edits bottom-to-top. The file tool skips failed blocks and reports their errors alongside the diff; the strict string API used by notes raises on any failure.
- **`web_browser.py`** — Playwright-powered headless browser singleton (web browsing, stealth-hardened). Provides navigation, text/HTML reading, clicking, typing, screenshots, JavaScript execution, and element waiting. All stealth settings are env-only via `_env_config()` (read once per (re)launch, bad values warn to the TTY and fall back — never crash): proxy (`WEB_PROXY` fixed / `WEB_PROXY_FILE` per-navigation round-robin context rebuild), opt-in persistent profile (`WEB_BROWSER_PROFILE`, `launch_persistent_context`), fingerprint hardening (auto real-Chrome UA from the `_CHROME_VERSION` constant, `WEB_USER_AGENT`/`WEB_LOCALE`/`WEB_TIMEZONE` overrides, viewport-at-creation + screen + matching `Accept-Language`, stealth-gated launch args, channel selection with Chrome→bundled-Chromium fallback, vendored `_STEALTH_INIT_JS` applied once per page creation, all gated by `WEB_STEALTH`), and behavioral pacing (`WEB_REQUEST_DELAY`, jittered wait after navigation / before interactive actions; reads of the current page never wait).
- **`summarize.py`** — LLM-powered file/folder summarization with mtime-based caching. The LLM backend is injected via `register_llm()` (called by `Agent.__init__`).

### `agents/basic_agent.yaml` — Default Agent Configuration

- System prompt defines the agent persona, response format, available commands, examples, and completion protocol.
- `overbudget` message injected at 80% budget.
- `context_guard` block — context-window usage guard: `info` (default 50) and `warn` (default 80) percentage thresholds of the model's window, plus optional `info_message` / `warn_message` templates (`{pct}` / `{used}` / `{window}` placeholders; set a threshold to 0 to disable it). Each level notifies the model at most once per session.
- **This is the config used by `main()` via `run_agent('basic_agent.yaml', ...)`.**

### `agents/manipulator_agent.yaml` — AST Manipulation Configuration

- Alternative system prompt with AST-based Python code manipulation commands (read_code_at_address, replace_code_at_address, add_code_before/after_address, read_code_signatures_and_docstrings, replace_docstring_at_address).
- Uses dot-separated address notation (e.g., `ClassName.method_name`).
- Only supports one command per response (no batching).
- References an older model default (`claude-3-5-sonnet-20240620`).

---

## Data Flow

```
User CLI input
    │
    ▼
Agent.__init__()  ←── .agent + YAML config + env vars → create_backend()
    │
    ▼
Agent.run() loop:
    │
    ├─► LLMBackend.generate_response(system_prompt, context)
    │       │
    │       ├─► _run_with_retries(attempt_fn)  [retry/backoff]
    │       │       │
    │       │       └─► Provider SDK streaming call
    │       │               │
    │       │               └─► StreamHandler.on_stream_token()  [UI output]
    │       │
    │       └─► Returns response text + updates cost/token tracking
    │
    ├─► filter_content(response)         [tools — trim multi-read]
    │
    ├─► process_content(response)        [tools — parse & execute commands]
    │       │
    │       └─► Returns (command_output, image_tuples)
    │
    ├─► Append assistant + user messages to context
    │
    ├─► Budget check (80% warning, 100% wrap-up turn + termination)
    │
    ├─► Context guard (50% info notice / 80% wrap-up warning, once each)
    │
    └─► If command_output == "End." → stop; else → next iteration
```

---

## Internal Message Format

All conversation state uses this Anthropic-derived format (other backends translate in/out):

```python
{
    "role": "user" | "assistant",
    "content": [
        {"type": "text", "text": "..."},
        # Optional image blocks:
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "..."}},
        # Optional Anthropic cache annotation:
        {"type": "text", "text": "...", "cache_control": {"type": "ephemeral"}},
    ]
}
```

---

## Environment Variables

| Variable | Purpose | Required |
|---|---|---|
| `CLAUDE_API_KEY` | Anthropic API key | For Anthropic provider |
| `OPENAI_API_KEY` | OpenAI API key | For OpenAI provider |
| `GEMINI_API_KEY` | Google Gemini API key | For Gemini provider |
| `CEREBRAS_API_KEY` | Cerebras API key | For Cerebras provider |
| `AGENT_MODEL_PROVIDER` | Override provider (`anthropic`, `openai`, `cerebras`, `gemini`, …) | No (defaults to `.agent`/config) |
| `AGENT_MODEL` | Override model name | No (defaults to `.agent`/provider default) |
| `AGENT_BASE_URL` | Override base URL | No |
| `AGENT_TEMPERATURE` | Override temperature | No |
| `LOCAL_MODEL` | Model name for local inference | Required with `--local` flag |
| `CLAUDE_THINKING_ENABLED` | Enable extended thinking on the Anthropic backend (`true`/`1`/`yes`; default off) | No |
| `CLAUDE_THINKING_BUDGET` | `budget_tokens` for "enabled"-mode thinking (default 8192; dormant while all current models are adaptive) | No |

The `.agent`/`agent_config.yaml` YAML files are the primary backend config: project
`.agent` (upward search from cwd) and the single canonical global
`~/.agents/agent_config.yaml` (the retired `~/.agent` home file is no
longer read).  Keys: `provider`, `model`, `base_url`, `temperature`.
They override the env vars above and are overridden by the `--provider`
/ `--model` flags.  See `agents/config.py`.

#### Web browser env config

Parsed by `WebBrowser._env_config()` in `agents/tools/web_browser.py`
(tool-level settings live in the shell env, never in `.agent`).  Bad values warn
and fall back to safe defaults — they never crash the agent.  Full user-facing
documentation: README → "Web browsing & stealth".

| Variable | Default | Purpose |
|---|---|---|
| `WEB_PROXY` | – | Browser proxy (`http`/`https`/`socks5`); also feeds `web_search` (DDGS). |
| `WEB_PROXY_FILE` | – | One proxy per line; round-robin per navigation; wins over `WEB_PROXY` and over a persistent profile. |
| `WEB_BROWSER_PROFILE` | off | `1` → `~/.agents/browser_profile/`, or an explicit path; persistent cookies/storage. |
| `WEB_CHANNEL` | `auto` | `auto`/`chrome` try the installed Chrome (fallback bundled on launch failure); `chromium` forces bundled. |
| `WEB_USER_AGENT` | auto-built | UA override; default is the real-Chrome UA for the platform. |
| `WEB_LOCALE` | `en-US` | Context locale + matching `Accept-Language` header. |
| `WEB_TIMEZONE` | `Etc/UTC` | Context `timezone_id` (set to match the proxy geography). |
| `WEB_REQUEST_DELAY` | `0.5` | Mean jittered delay after navigation / before actions; `0` disables. |
| `WEB_STEALTH` | `1` | `0` skips the init script + automation launch flag (diffing vs. pre-hardening). |

---

## CLI Usage

```bash
# Default (Anthropic)
agent "task description"

# With budget
agent -b 2.0 "task description"

# Resume previous session
agent -r "continue the task"

# Override provider/model
AGENT_MODEL_PROVIDER=openai AGENT_MODEL=gpt-5.3-codex agent "task"

# Use Cerebras (via .agent file or flags)
agent -P cerebras -m qwen-3.8-27b "task"

# Local model
LOCAL_MODEL=qwen3.8-27b agent --local -p 11434 "task"

# Pipe input
echo "file contents" | agent "analyze this"

# List all available models (all providers)
agent --list-models
```

---

## Known Issues

Documented in `issues.md`. Summary:

1. **~~Backends own streaming I/O~~** — *Resolved.* StreamHandler protocol now decouples backends from Rich.
2. **~~Retry/backoff duplicated~~** — *Resolved.* `_run_with_retries()` template method in base class.
3. **~~Hardcoded context window~~** — *Resolved.* `context_window_size` property on each backend.
4. **~~ClaudeAgent naming~~** — *Partially resolved.* Renamed to `Agent`. Internal message format still Anthropic-derived.
5. **~~cache_control in ai_client.py~~** — *Resolved.* `convert_string_to_dict` no longer adds cache annotations; handled by Anthropic backend.

---

## Dependencies

Required (installed with the package):

- **`anthropic`** — Anthropic SDK (default provider)
- **`PyYAML`** — YAML config parsing
- **`rich`** — Terminal UI (panels, spinners, styled output)
- **`black`** — Code formatting (used by AST code manipulator)
- **`pillow`** — Image handling
- **`playwright`** — Stealth web browser (Python package; the browser binary still needs installing — an installed Google Chrome works as-is, or `python -m playwright install chromium`)

Optional (install everything with `pip install -e '.[all]'`, or per extra):

- **`openai`** — OpenAI-compatible providers (extra: `openai`)
- **`google-genai`** — Google Gemini SDK (extra: `gemini`)
- **`cerebras_cloud_sdk`** — Cerebras SDK (extra: `cerebras`)
- **`requests`** — HTTP requests, used by image generation (extra: `images`)
- **`ddgs`** — Web search tool (extra: `search`)
- **`mcp`** — MCP client tools (extra: `mcp`)

### Reasoning context lifecycle

`LLMBackend.last_reasoning_context` holds only completed native reasoning metadata
and is reset before each retry. `Agent._iterate()` consumes it immediately and
stores it as assistant `reasoning_context`, outside text processed by the command
parser. JSON session persistence retains this metadata; normalization preserves
it and does not merge turns carrying native reasoning. Backends translate only
matching model/format metadata into their native wire fields.

`--preserve-reasoning` enables generic OpenAI-compatible `reasoning_content`
replay (default off); its tri-state CLI override permits saved-session restoration
or explicit enabling/disabling, and the effective setting propagates to sub-agents.
Hosted providers use provider-specific replay policies independently of this flag.
Gemini retains thought-signature part ordering and validates cached prefix identity
with a digest, preventing same-length context replacement from reusing stale caches.

### `agents/memory.py` — Persistent Folder Memory

- Stores notes, compressed episodes, and raw episode history in
  `~/.agents/memory/memory.db`, keyed by `folder_hash`.
- Resolves identity at the Git root, or cwd outside Git. The first memory
  access during startup saves the legacy `sha256(folder.encode()).hexdigest()`
  in the root `.agent` YAML file. Existing database keys remain unchanged.
- Reads the saved hash on later runs, allowing directory moves/renames to
  retain memory when `.agent` moves with the folder. Parent/global hashes
  are never inherited; Git subdirectories use the repository root.
- Uses the atomic, text-preserving config writer to add identity alongside
  backend settings. Unsafe/invalid/unwritable files are left intact, with
  a warning and legacy path-hash fallback.
- `config.py` distinguishes editable `folder_hash` metadata from backend
  keys. Backend resolution skips identity-only files, while project-setting
  tools still find them as writable project configs.
- `tests/test_memory_identity.py` covers first startup, old database reuse,
  moves with/without Git, subdirectories, config preservation/inheritance,
  and failure fallbacks.
