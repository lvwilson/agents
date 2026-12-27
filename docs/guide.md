# Agent reference guide

[Back to the quick start](../README.md)

An autonomous AI software engineering agent powered by LLMs. The system is organized in two layers within a single package:

- **Reasoning layer** (`agents.agents`) — owns the conversation loop, the LLM client, and the decision of when to start and stop.
- **Tooling layer** (`agents.tools`) — handles command parsing and execution against the filesystem, shell, images, and web browser.

## Architecture

The core loop is deliberately minimal: **generate → parse → execute → feed back**.

1. The LLM produces text containing embedded `Command:` directives with optional backtick-delimited payloads.
   For example, `Command: read_file --description "Read project settings" pyproject.toml`.
   The short description labels the command while it runs and when it completes; it is not passed to the tool.
   In the default compact terminal view, each command keeps the same blue arrow
   and label from the moment its description is written through completion.
   Waiting commands have no status marker. Only the executing command gets a
   spinner on the right; it becomes a green ✓ on success or a red ✗ on failure.
   If execution is interrupted, commands that never started are marked “Not run.”
   Described commands show their labels instead of raw directives, payloads, or live
   shell output. Commands without a description still show their details. Pass
   `agent --show-commands "your task"` to use the verbose command display.
   Tool results still reach the model in either mode; explicit `stdout` output is not hidden.
2. Commands are parsed and executed by `agents.tools` against the real filesystem, shell, and image tools.
3. Results become the next user message in the conversation.
4. If no commands are found, the agent is finished.

There is no planner, no task graph, no state machine — the LLM's own reasoning, guided by the system prompt, *is* the control flow.

### Internal Boundary

The boundary between the reasoning and tooling layers is three functions:

- `process_content()` — parse and execute commands from LLM output
- `filter_content()` — trim output when the LLM queues multiple read commands
- `terminate_process()` — terminate any running subprocess

The tooling layer knows nothing about Claude, conversation history, or budgets.

### Attention-required feedback

Git feedback (including auto-commit results and file lists), confirmation
warnings, and prompts requiring user attention use yellow warning styling.
Actual errors retain red error styling. Redirected output remains plain text,
and standalone `agent-commit` keeps its existing stdout/stderr destinations.

### Command execution feedback

The harness displays one compact line per command: `→ command_name ✓` on
success or `→ command_name ✗` on failure. In an interactive terminal, the arrow
and command name appear with a spinner on the right, rendered and flushed
before execution begins. Every command uses this same feedback; the spinner is
replaced by a green tick or red cross when execution finishes. Streamed shell
output stays above the status line.
Non-interactive logs retain only the completed line. Queued commands are
reported individually, in execution order. `end_session` also gets a status
line: a tick means the completion request was accepted, while a cross means
it was rejected because other commands ran in the same response. The final
completion panel separately reports whether the task succeeded.
This feedback comes from the harness, not from model-written status text, and
goes to `/dev/tty` (or stderr when no terminal is available), leaving stdout
and model-visible tool results unchanged.

Shell commands run without keyboard input; supply input explicitly with a pipe,
redirection, or heredoc. The runner defaults common pager settings to `cat`.
If a subprocess switches the output terminal to noncanonical input mode
(as many pagers and fullscreen apps do to read individual keystrokes), the
runner stops it and returns retry guidance. Command text and printed output
are not used for detection. Prefer `git --no-pager diff`, `cat` or `head` for
file output, and the program's batch or non-interactive mode. Programs that
wait for input without changing the terminal mode may not be detected.

Shell commands normally use their exit status, including silent nonzero exits. Explicit
tool failures, planning-mode blocks, and partial find-and-replace failures also
show a cross. Legacy tools without explicit outcome metadata use their error
message conventions; a check means the tool completed without a reported
failure, not that its output or the overall task was independently verified.
`end_session` is a control directive and does not receive an execution mark.

## Design Philosophy

- **Model Agnostic** — Supports multiple LLM providers (Anthropic, OpenAI, Cerebras, Gemini, DeepSeek, Kimi, MiniMax) and local models out of the box. Providers are lazy-loaded, so you only need the SDKs for the models you actually use.
- **Configuration Over Code** — Agent behavior is defined in YAML files, not Python. Each config specifies a provider, model, system prompt, and an over-budget warning. New agent archetypes are created by writing prose, not code.
- **The LLM as the Only Moving Part** — No hardcoded task decomposition, no retry logic, no verification beyond what the LLM chooses to do. The infrastructure faithfully executes commands and stays out of the way.
- **Context as Conversation** — Session conversations are persisted as JSON files and can be resumed across invocations. Folder-specific notes and episode summaries live in a local SQLite database and are included in the context guard for new sessions.
- **Cost Awareness** — Token usage and dollar cost are tracked in real time, including prompt caching discounts. Each step's info line shows the completed step's output rate (tokens/second) as soon as it is measured, and the session closes with a metrics panel reporting the whole task's salient numbers — cost, steps, duration, peak context, total output tokens, overall output rate — plus an estimated cost per hour at the observed generation pace. The completion panel appears after episode-memory updates and auto-commit finalization; its totals and the saved session metrics include those LLM calls. The agent is warned at 80% of its budget, and when 100% is hit it is given one final turn that processes no commands — a wrap-up in which it records the work done so far and emits its completion block — before the session ends, keeping autonomous operation safe and bounded. The same care applies to the model's context window: once the conversation reaches 50% of it, the agent receives an informational reminder to keep command outputs small, and at 80% a wrap-up warning prompting it to record outstanding work before the window fills — both thresholds and messages are configurable in the agent YAML (`context_guard` block), and each fires at most once per session.

### Available Tools

| Category | Capabilities |
|---|---|
| **File I/O** | Read, write, append — with diffs reported back for self-verification |
| **AST Code Manipulation** | Address-based read/replace/insert/remove on Python syntax trees |
| **Text Code Manipulation** | Find-and-replace blocks, line-based cut/insert operations |
| **Shell Access** | Full pseudo-terminal command execution with output capture |
| **Image Handling** | Load, resize, encode images for vision LLMs; generate via external API |
| **Web Browser** | Playwright-powered headless browser for navigation, reading, clicking, screenshots — stealth-hardened and proxy-capable (see Web browsing & stealth below) |
| **Summarization** | LLM-powered file and folder summarization with caching |

## Installation

### Setup

Install the package with all dependencies:

    pip install -e .

This installs the main command `agent`, plus the helper CLIs
`agent-model` (`agent-models` is a compatibility alias), `agent-docs`,
`agent-memory`, and `agent-commit`.

The base install includes the stealth web browser (Playwright).  A
browser binary is also required — either install Google Chrome (it is
driven automatically when present) or:

    python -m playwright install chromium

For optional provider and tool support:

    pip install -e '.[openai]'     # OpenAI models
    pip install -e '.[gemini]'     # Google Gemini models
    pip install -e '.[cerebras]'   # Cerebras Inference models
    pip install -e '.[search]'     # DDGS web search tool
    pip install -e '.[images]'     # image generation (create_image)
    pip install -e '.[mcp]'        # MCP client tools
    pip install -e '.[all]'        # Everything

### API Keys

Add the relevant keys for the providers you intend to use to your `.bashrc` (Linux):

    export CLAUDE_API_KEY='your_anthropic_api_key'
    export OPENAI_API_KEY='your_openai_api_key'
    export GEMINI_API_KEY='your_gemini_api_key'
    export CEREBRAS_API_KEY='your_cerebras_api_key'

Optional configuration for local/remote LLM servers:

    export LOCAL_MODEL='qwen3.8-27b'        # Model name for --local mode
    export LOCAL_LLM_PORT=11434          # Port for local API server (default: 8000)
    export LOCAL_LLM_HOST='192.168.1.50' # Hostname for remote LLM server (default: localhost)

## Usage

Agents are configured via YAML files (e.g., `basic_agent.yaml`). You can override the provider and model using environment variables:

    AGENT_MODEL_PROVIDER=openai AGENT_MODEL=gpt-4o agent "Write a python script to calculate fibonacci numbers"

Use `agent -o -m MODEL "task"` to require online routing. With `-o` /
`--online`, unknown model names (for example, a typo) cannot fall back to a
local server. It also ignores `LOCAL_MODEL` and inherited loopback endpoints.
An unlisted hosted model can still be selected with `--provider NAME` or a
remote `--base-url`; an explicit local `--base-url` conflicts with `-o`.
Without `-o`, unknown names retain their normal local fallback behavior.
The same online-routing rule applies to `agent-commit -o`.

### LLM-Generated Commits

`agent-commit` and the agent's internal auto-commit use the same staging,
review, message-extraction, and commit implementation. In both cases, the
agent receives the actual staged diff and writes the commit message before
Git creates the commit. The reviewing model identifier is the Git author,
with `agent@<hostname>` as its email:

    agent-commit -m qwen-3.8-27b --tracked
    agent-commit -m gpt-6-astra --all
    agent-commit -m my-local-model file1.py file2.py

`-m` / `--model` selects the model, not a literal commit message. Without
it, normal agent defaults apply (project/global configuration,
environment, then provider default). This invokes the LLM even when
`LOCAL_MODEL` is unset, and hosted requests may incur API charges.
`-o` / `--online` disables local fallback.

Only the reviewed index is committed: edits made to working files during
review remain uncommitted, and index changes during review abort the commit.
Diffs over 300,000 characters are rejected rather than silently truncated;
split those changes into smaller commits.

There is no filename-based fallback: if routing, backend initialization,
or message generation fails, no commit is created and changes remain
staged for inspection or retry. `--tracked`, `--all`, and explicit file
selection retain their existing behavior and protection against including
unrelated pre-staged files.

### Folder Memory and Moving Projects

On the first agent run, the memory system creates a **`.agent` YAML file**
in the Git repository root, or the current working directory outside Git.
If the file already contains backend settings, those settings and comments
are preserved. A `folder_hash` field stores the same SHA-256 hash of the
resolved absolute folder path used by earlier versions, so existing notes
and episode history remain accessible without a database migration.
`agent-memory` also initializes this identity when accessing folder memory.

Subsequent runs use the saved hash instead of recalculating identity from
the current location. **Keep `.agent` with the folder when moving or renaming
it.** Run the updated agent at the original location at least once before
moving an older project. Git subdirectories share the root identity;
outside Git, each working directory still has its own memory.

The file stores identity, not the memory itself: notes and episodes remain
in `~/.agents/memory/memory.db`. Moving to another machine/account also
requires transferring that database. Copying a folder with its `.agent`
copies its identity too; remove only `folder_hash` from the copy before its
first run if it should have independent memory. Consider keeping `.agent`
untracked if clones should not share an identity.

`folder_hash` is local metadata, not a backend setting. An identity-only
`.agent` does not hide inherited backend configuration. If the file is
invalid, unsafe to edit, or unwritable, the agent warns and uses the legacy
path-based hash without overwriting the file; move persistence is then
unavailable until the issue is fixed.

### Backend Configuration (the `.agent` file)

The easiest way to pick a backend is a small **`.agent`** YAML file.  Put one in your
project directory (it is picked up from any subdirectory of that directory).  For a
global default applicable to every project, write it to
**`~/.agents/agent_config.yaml`** — the same state directory that holds sessions,
memory and the browser profile.  Only the keys you need are required:

```yaml
# .agent — project pin, e.g. use Cerebras' Qwen 3.8 27B
provider: cerebras
model: qwen-3.8-27b
```

```yaml
# ~/.agents/agent_config.yaml — any OpenAI-compatible server (vLLM, llama.cpp, Ollama, …)
provider: openai
model: qwen3.8-27b
base_url: http://localhost:8000/v1
```

```yaml
# .agent — pin a temperature too
provider: cerebras
model: gpt-oss-120b
temperature: 0.3
```

| Key | Meaning |
|---|---|
| `provider` | Backend: `anthropic`, `openai`, `cerebras`, `gemini`, `kimi`, `deepseek`, `minimax`. |
| `model` | Model name.  Omit to use the provider's default. |
| `base_url` | Custom endpoint (local / self-hosted / proxy). |
| `temperature` | Sampling temperature (per-backend default if omitted). |
| `effort` | Reasoning/thinking effort: `none`, `low`, `medium`, `high`, `xhigh`, `max` (clamped to what the provider accepts; per-model default if omitted). |

**Resolution order** (highest wins, per key): `--provider` / `--model` flags → project
`.agent` → global `~/.agents/agent_config.yaml` → `AGENT_MODEL_PROVIDER` /
`AGENT_MODEL` / `AGENT_BASE_URL` env vars → the agent YAML → provider default.
API keys always come from the environment (`CLAUDE_API_KEY`, `OPENAI_API_KEY`,
`CEREBRAS_API_KEY`, …) — never from the files.

**Thinking / reasoning effort.** Some providers think on every call (Cerebras,
DeepSeek, Kimi, MiniMax). Current Claude models use adaptive thinking by default;
older Claude 4.6 models opt in with `CLAUDE_THINKING_ENABLED=true`. On default-on
Claude models that flag requests readable thinking summaries, not an on/off
switch. OpenAI/Gemini leave reasoning to the server.
One knob covers all of them: `-e/--effort` (or the `effort` key above) —
`none`, `low`, `medium`, `high`, `xhigh`, `max` — normalised once and clamped
per provider, so a request never 400s (e.g. `-e off` on Cerebras qwen turns
reasoning off; `-e max` on Kimi is just `max`). Omit it and each provider keeps
its per-model default. Which wire shape each backend actually sends, and the
output ceilings reasoning can consume: structure.md → "Thinking / reasoning
controls". On Cerebras the model's own past thinking is also preserved
across turns automatically (each assistant turn is re-sent with its
`reasoning` field; the API is stateless, so without this the model would
lose its own thought-trail every turn). The trail grows with the session
and is re-sent as input on every subsequent call (billed at the full
input price — Cerebras cache reads earn no hit discount), so long
reasoning-heavy sessions consume context and budget faster.

Note: the old global location `~/.agent` (a bare file in the home directory) is
retired and no longer read — move any remaining pin from it to
`~/.agents/agent_config.yaml`, then delete the stale file.

### Web browsing & stealth

The web browser tool (`read_page`, `read_page_html`, `page_links`, `view_page`,
`browse_open`, `browse_read`, `browse_click`, `browse_type`, `browse_js`) runs a
headless Chromium/Chrome that is stealth-hardened (Plan:
`untracked/web_stealth_plan.md`): a real-Chrome user agent, consistent
locale/timezone/viewport fingerprints, a small vendored init script that fixes
the classic headless tells (`navigator.webdriver`, empty `plugins`, missing
`window.chrome`), and gentle jittered pacing between actions. All settings are
environment variables (tool-level config lives in the shell env, never in
`.agent`); bad values warn and fall back to safe defaults — they never crash
the agent.

| Variable | Default | Meaning |
|---|---|---|
| `WEB_PROXY` | – | Single proxy `scheme://[user:pass@]host:port` for the browser (`http`, `https`, `socks5`). Also feeds `web_search` (DDGS). `WEB_PROXY_FILE` wins if both are set. |
| `WEB_PROXY_FILE` | – | File with one proxy URL per line (`#` comments and blank lines ignored); round-robin per navigation. Mutually exclusive with a persistent profile (file wins). |
| `WEB_BROWSER_PROFILE` | off | `1`/`0` or a directory path. `1` enables a persistent browser profile at `~/.agents/browser_profile/` so cookies/storage survive across runs (repeat visits look like a returning visitor). |
| `WEB_CHANNEL` | `auto` | `auto` (drive the installed Google Chrome when present, fall back to bundled Chromium; an explicit `WEB_CHANNEL=chrome` falls back the same way on launch failure), `chrome` (installed Chrome), or `chromium` (force the bundled build). |
| `WEB_USER_AGENT` | auto-built | Full user-agent override. Auto-built = the real Chrome UA for this platform from a single version constant (never `HeadlessChrome`). |
| `WEB_LOCALE` | `en-US` | Context locale **and** the matching `Accept-Language` header (`en-US,en;q=0.9`). |
| `WEB_TIMEZONE` | `Etc/UTC` | Context `timezone_id`. Set it to match your proxy's geography — an IP in one city with a mismatched timezone is a red flag that no UA can hide. |
| `WEB_REQUEST_DELAY` | `0.5` | Mean seconds of jittered delay after navigation / before interactive actions (actual wait is `uniform(0.5×d, 1.5×d)`); `0` disables it. |
| `WEB_STEALTH` | `1` | `1` = apply the stealth init script and the `--disable-blink-features=AutomationControlled` launch arg; `0` = skip both (for debugging/diffing). |

Notes:

- `WEB_PROXY` also feeds `web_search` (DDGS); `DDGS_PROXY` remains as a legacy
  search-only fallback.
- A rotating proxy file and a persistent profile are mutually exclusive — the
  proxy file wins (the browser warns on launch).
- The three-variable trio `WEB_STEALTH=0` + `WEB_REQUEST_DELAY=0` +
  `WEB_CHANNEL=chromium` reproduces the pre-hardening configuration (stealth
  patches and launch flag removed, no pacing, bundled Chromium). With one
  nuance: the pre-hardening browser passed `--no-sandbox` unconditionally,
  whereas today it only passes it under root/`sudo`; so under non-root the
  launch args are `["--disable-gpu"]` (root: `["--no-sandbox",
  "--disable-gpu"]`), which is closer to a normal desktop than the old
  blanket `--no-sandbox` was.

So to switch this project to Cerebras you just write the two-line `.agent` above and run:

    agent "your task"

or override without editing the file:

    agent -P cerebras -m qwen-3.8-27b "your task"

### Persistent folder statistics

```bash
agent stats                    # Current folder: tasks, costs and estimated cost per active hour
agent stats --global           # All tracked folders
agent stats --verbose          # Also show calls, tokens and cache/reasoning percentages
agent stats --global --verbose
```

Statistics accumulate in `~/.agents/stats.db`, independently of expiring session
files. They use the same persisted `.agent` folder identity as memory: Git
subdirectories share their repository's totals, unrelated folders stay separate,
and moving a folder together with its `.agent` preserves its statistics. Reports
are offline and do not invoke a model or modify saved defaults.

Each new agent session counts as one task. Resuming it reuses that task, without
counting old costs again. Tasks show their latest outcome: successful, failed,
interrupted, or unfinished. A pause for user feedback counts as one interruption,
even when the user continues and later completes the task successfully. Sub-agent
sessions count as separate tasks and contribute their own usage to the folder.
Tasks killed before graceful shutdown may remain unfinished.

Costs are in USD, broken down by provider and model. **Est. USD/hour** is
timed cost divided by tracked active agent hours (including tools and
finalization), not calendar time. Feedback waits and time between runs/resumes
are excluded. Time is checkpointed with usage and at pause/finish; a hard kill
retains only the last checkpoint, never accumulating time while stopped.
Per-model intervals are attributed to the model reporting usage; trailing work
goes to the last model used. Totals divide summed timed costs by summed active
agent hours, so concurrent sub-agents contribute their own time. Legacy costs
remain in cost totals but are excluded from hourly estimates; missing timing
shows an em dash. Estimates can be volatile for short runs.

Usage is persisted after each reported API response, including summarization, episode-memory maintenance, and
automatic commit-message generation on the session's shared client. Gemini's
upfront cache-storage charges are also included without adding generation calls.
Tracking applies to agent sessions; standalone utilities such as `agent-commit`
are not included.

With `--verbose` (or `-v`), **Calls** shows API call counts. **Read** is total input, including **Cache-read**.
**Output** includes **Reasoning**, so these columns are subsets, not extra
tokens to add together. **Cache read %** is cache-read / read × 100;
**Reasoning %** is reasoning / output × 100. A zero denominator displays `—`.
Token counts use provider-reported usage only: unavailable breakdowns remain
zero rather than being estimated. Costs use the existing backend pricing
calculations (including the existing Gemini cache-storage estimate), not an
invoice reconciliation. Interrupted streams that return no final usage cannot
be reconstructed. Tracking starts with this version; historical usage is not
backfilled. Statistics-storage errors warn without stopping the task.

### Session Management

Every invocation is assigned a short session ID (e.g. `a7x2`). The full conversation context, system prompt, and token/cost accounting are saved as a JSON file under `~/.agents/sessions/` when the agent finishes.

To resume the most recent session for the current working directory:

    agent -r "Continue where you left off"

To resume a specific session by ID:

    agent -r -s a7x2 "Fix the remaining test failures"

To start a new session with a chosen ID:

    agent -s mysession "Refactor the parser module"

**How it works:**

- Sessions are stored at `~/.agents/sessions/<session_id>.json` with `0600` permissions.
- An index file maps each working directory to its most recently used session, so `-r` works without specifying an ID.
- Sessions older than 7 days are automatically pruned on each save.
- Sessions persist across reboots, subject to pruning. Legacy sessions in `/tmp/agents-<username>/` are migrated when available.
- When a session is restored, its step count and the whole-task metrics rollup are restored too — the per-step header and the final `Steps:` count keep numbering across resumed legs instead of restarting at zero.

When a session is restored, the original system prompt is reused verbatim so that provider-side prompt caches (e.g. Anthropic's cache) remain valid.

### Interrupt Behaviour (Ctrl+C)

The agent supports a three-tier interrupt system so you can pause, redirect, or stop work without losing context:

| Press | Effect |
|---|---|
| **First Ctrl+C** | The current step finishes normally, then the agent pauses and prompts for feedback. |
| **Second Ctrl+C** | Current work is stopped immediately and the agent prompts for feedback. |
| **Third Ctrl+C** | The agent exits. |

A step includes generation and all tools queued in that response. The first
Ctrl+C does not cancel browser work, shell commands, or sub-agents: they finish
before feedback opens (their normal timeouts still apply). A second Ctrl+C
stops the active work and skips the remaining queued tools. Sub-agents run
without terminal input in isolated sessions, so only the parent handles
terminal Ctrl+C; hard cancellation and timeout stop and reap the owned child,
including separate-session descendants on Linux.

In feedback mode you can type new instructions to redirect the agent, or press
Ctrl+C to exit. Continuing resets the interrupt stages, so the next Ctrl+C is
again a soft pause. Partial LLM output from an interrupted stream is preserved
in the conversation context.

Outside the running-step/feedback loop (including startup, session restoration,
episode summaries, compression, auto-commit preparation, saving, and final
display), Ctrl+C exits cleanly with status 130 instead of a traceback.
Interrupted sessions are saved best-effort for resuming; an interrupted restore
does not overwrite the existing session. No further summary or commit-message
requests are made after an interruption escapes the run loop.

Browser resources are explicitly closed before CLI exit, with an exit-handler
fallback. Shutdown allows three seconds for graceful context/browser/driver
cleanup, then terminates the owned Playwright driver; after another half-second
it force-stops an unresponsive driver (and its descendants on Linux). Ctrl+C
during browser teardown skips further browser-close requests and stops the
driver without an exit-handler traceback. Forced cleanup may not flush the
latest persistent-profile changes.

### Git Integration

When the working directory is a Git repository, the harness provides two safety features:

**Pre-flight check** — Before the agent starts, the harness checks for uncommitted changes. If the repository is not clean, it shows the changes and asks whether to continue (default **No**). Accepting keeps auto-commit enabled: the agent will commit **all existing staged, unstaged, and untracked changes together with its own changes**, using its **model name as Git author**, including code written before the session. Ignored files are excluded. After approval, the agent receives a fresh, bounded Git status and staged/unstaged diff snapshot, including on resumed sessions, so it can treat the existing working files as its starting point rather than rely on stale memory. Untracked files are listed but their contents must be read separately; large snapshots are explicitly truncated. This does not reload edited harness code into an already-running process. To preserve separate authorship, cancel and commit or stash your work first. Confirmation is read from the controlling terminal, never from piped task text; without an interactive terminal, startup is cancelled.

**Auto-commit** — When the agent finishes and there are uncommitted changes, the harness automatically asks the LLM for a commit message, stages all changes, and commits them. The agent itself is not made aware of this process — it simply sees a feedback prompt asking for a commit message.

To disable both features, pass `--nogit`:

    agent --nogit "Refactor the parser module"

If the directory is **not** a Git repository, the harness behaves normally with no git operations attempted.

### Unresolved model confirmation

If a model name is not in the effective catalog and would implicitly fall back
to a local server (for example, a typo such as `gpt-6.1-astra`), `agent` and
`agent-commit` now warn and ask **Continue with local fallback? [y/N]** before
creating a backend. Only `y` or `yes` continues; an empty answer, refusal,
interruption, or lack of an interactive terminal cancels the run. Piped task text
cannot serve as confirmation.

The warning shows the requested name and fallback endpoint. A local server may
ignore the name, so continuing does **not** verify which model the server runs.
Unknown names saved as defaults with a loopback endpoint also prompt, so a
misspelled default cannot silently become a local run. Explicit local selections
for the current run (`--local` or `LOCAL_MODEL`), explicit CLI provider/endpoint
selections, and configured remote proxy endpoints retain their existing behavior
without this fallback prompt. Use `--local -m NAME`
for deliberate local runs, including unattended runs; use `--online` to reject
implicit local fallback entirely.

### Model discovery and updates

Model updates no longer require editing backend Python dictionaries. The effective
catalog combines backend defaults, reviewed package metadata in
`agents/model_catalog.json`, and a user overlay at `~/.agents/model_catalog.json`.
Normal startup and `agent --list-models` remain offline. Updates do **not** change
your default model, endpoint configuration, or active backend.

```bash
# Preview IDs available to your account (no writes or inference calls).
agent-models discover openai
agent-models discover openai --model gpt-6.1-sol

# Explicitly register selected IDs. Repeat --model for multiple selections.
agent-models discover openai --model gpt-6.1-sol --apply

# Preview, then apply reviewed metadata (prices, limits, request options).
agent-models import reviewed-models.json
agent-models import reviewed-models.json --apply

# Inspect effective metadata and use the model.
agent-models list --provider openai
agent --list-models openai
agent -o -m gpt-6.1-sol --effort max "Your task"
agent -o -m gpt-6.1-terra --effort medium "Your task"
```

**Bundled current OpenAI text models** (new entries verified against official
documentation 2026-12-13; no discovery step required): all models below use the
OpenAI Responses API with a 1,050,000-token context window and a 128,000-token
output limit. Set `OPENAI_API_KEY` to use them. Existing model registrations and
your saved default are unchanged.

| Model ID | Input / cached input / cache write / output ($ per 1M tokens) | Reasoning efforts |
| --- | --- | --- |
| `gpt-6.3-astra` | $8 / $0.40 / $10 / $40 | low, medium, high, xhigh, max |
| `gpt-6.2-astra` | $8 / $0.40 / $10 / $40 | low, medium, high, xhigh, max |
| `gpt-6.2-sol` | $2 / $0.10 / $2.50 / $10 | low, medium, high, xhigh, max |
| `gpt-6-luna` | $0.10 / $0.01 / $0.125 / $0.50 | none, low, medium, high, xhigh, max |
| `gpt-6.1-sol` | $2 / $0.10 / $2.50 / $10 | low, medium, high, xhigh, max |
| `gpt-6.1-terra` | $1 / $0.05 / $1.25 / $5 | none, low, medium, high, xhigh, max |

Sources: [Astra 6.3](https://developers.openai.com/api/docs/models/gpt-6.3-astra),
[Astra 6.2](https://developers.openai.com/api/docs/models/gpt-6.2-astra),
[Sol 6.2](https://developers.openai.com/api/docs/models/gpt-6.2-sol),
[Luna](https://developers.openai.com/api/docs/models/gpt-6-luna),
[Sol 6.1](https://developers.openai.com/api/docs/models/gpt-6.1-sol), and
[Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra).
Omitting `--effort` leaves the provider default; `--effort none` clamps to `low`
for Astra/Sol but disables reasoning for Terra/Luna. Above 272,000 input tokens,
input and cache rates double and output rates increase by 1.5x for the entire
request. Cache-write rates assume standard 30-minute retention, not 12-hour
retention. The four newly registered models omit the temperature parameter.

```bash
agent -o -m gpt-6.3-astra --effort high "Your task"
agent -o -m gpt-6.2-sol --effort max "Your task"
agent -o -m gpt-6-luna --effort none "Your task"
```

This registers text/image-to-text streaming with fixed reasoning effort, not
native audio/video input, persistent reasoning, Pro mode, background completion
windows, or additional service tiers. GPT-6.2+ can drop prior reasoning after
conversation-prefix edits; `--preserve-reasoning` remains opt-in and cannot
override provider prefix rules. See the
[migration guide](https://developers.openai.com/api/docs/guides/latest-model/gpt-6.2-astra#update-api-and-model-parameters).
Restart a running agent to load the updated bundled registry. Metadata and
mocked-request tests do not verify live inference access for your account.

**Bundled current Gemini text models** (official metadata verified 2026-12-27):
set `GEMINI_API_KEY`; no discovery step is required.

```bash
agent -o -m gemini-4-carbon --effort medium "Your task"
agent -o -m gemini-4-neon --effort xhigh "Your task"
agent -o -m gemini-helium --effort high "Your task"
agent-models list --provider gemini
```

| Model ID | Input / cached input / output ($ per 1M tokens) | Thinking levels |
| --- | --- | --- |
| `gemini-4-carbon` | $4 / $0.20 / $20 ($2 / $0.10 / $10 through 2026-11-30) | low, medium, high |
| `gemini-4-neon` | $3 / $0.15 / $15 | low, medium, high, xhigh |
| `gemini-helium` | $1.50 / $0.075 / $7.50 | minimal, low, medium, high, xhigh |
| `gemini-4-hydrogen` | $1.50 / $0.075 / $7.50 | low, medium, high, xhigh |
| `gemini-3.8-flash` | $0.75 / $0.075 / $3.75 through 2026-12-31; $1.50 / $0.15 / $7.50 thereafter | low, medium, high |
| `gemini-3.6-flash` | Same as 3.8 Flash | minimal, low, medium, high |
| `gemini-3.5-flash-lite` | $0.30 / $0.03 / $2.50 | minimal, low, medium, high |

All seven use a 1,048,576-token context and a 65,536-token streaming output cap
(including thinking). Gemini 4 / Helium context is shared between input,
thinking, and output; advertised 1M-token long decode requires
continuation/background execution and is **not enabled** by this harness. The
four Gemini 4-generation models (`gemini-4-carbon`, `gemini-4-neon`,
`gemini-helium`, and `gemini-4-hydrogen`) use implicit caching only, omit
sampling parameters, and have a 15-minute HTTP timeout. Google has announced
paid Gemini 4 cache writes (1.25× input rate with a 5-minute TTL) starting
2027-01-12; cache-write billing is not yet effective or modeled here. The
Flash/Lite models retain explicit caching: Flash storage is $0.50/M tokens/hour
through 2026-12-31, then $1; Lite storage is $1/M tokens/hour.

Omitting `--effort` preserves server defaults. `--effort none` means `minimal`
(near-off, not fully disabled) on `gemini-helium`, `gemini-3.6-flash`, and
`gemini-3.5-flash-lite`, and clamps to `low` on Carbon, Neon, Hydrogen, and
3.8 Flash. `max` clamps to `xhigh` on Neon, Helium, and Hydrogen; `xhigh` and
`max` clamp to `high` on the other models. Older `google-genai` SDKs may warn
that `xhigh` is not a recognized enum while still forwarding it correctly;
upgrade the Gemini extra's SDK for up-to-date enum definitions.
Announced pricing transitions are selected using the UTC date when metadata is
loaded (including backend construction). An explicit user-overlay `pricing`
object replaces bundled pricing and its schedule.
The built-in Gemini provider default is now `gemini-4-carbon` (replacing the
deprecated `gemini-4-argon`); saved user/project model and endpoint settings
are unchanged.

Deprecated `gemini-4-argon` (deprecated 2026-12-15; unavailable to new projects
and auto-routing existing projects to `gemini-4-carbon`) and superseded
`gemini-3-flash-preview` are no longer registered in the built-in or fallback
lists. Previously removed 3.1 models remain unregistered. Older models that
Google still supports (Hydrogen, 3.8/3.6 Flash, and 3.5 Flash-Lite) are
retained; newer releases alone are not treated as deprecations. Explicit user
catalog imports remain available for legacy IDs. Audio, Live, image-generation,
and managed-agent models are outside this text-backend update.

Sources: [Carbon](https://aistudio.google.com/docs/models/gemini-4-carbon),
[Neon](https://aistudio.google.com/docs/models/gemini-4-neon),
[Helium](https://aistudio.google.com/docs/models/gemini-helium),
[Hydrogen](https://aistudio.google.com/docs/models/gemini-4-hydrogen),
[3.8 Flash](https://aistudio.google.com/docs/models/gemini-3.8-flash),
[3.6 Flash](https://aistudio.google.com/docs/models/gemini-3.6-flash),
[3.5 Flash-Lite](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite),
[pricing](https://aistudio.google.com/docs/pricing),
[thinking](https://aistudio.google.com/docs/thinking), and
[deprecations](https://aistudio.google.com/docs/deprecations).

### Current Anthropic models (verified 2026-12-13)

| Model ID | Input / cache read / output ($/M tokens) | Default effort |
|---|---|---|
| `claude-fable-5-2` | $8 / $0.20 / $40 | high |
| `claude-opus-5-5` | $4 / $0.20 / $20 | medium |
| `claude-sonnet-5-5` | $2 / $0.10 / $10 | high |
| `claude-haiku-5-5` | $0.10 / $0.01 / $0.50 through 100,000 prompt tokens; $0.50 / $0.05 / $2.50 above | medium |

All four support text/image input, text output, a 1,000,000-token context, and
128,000 streaming output tokens (thinking included). Haiku's threshold counts
**all input, including cache reads and writes**; crossing it applies the higher
rates to the entire request, including output. The other three have no
long-context surcharge. Five-minute cache writes cost 1.25× the input rate.

Adaptive thinking is the default on all four; Fable 5.2 and Opus 5.5 cannot
disable it. `--effort` supports `low`, `medium`, `high`, `xhigh`, and `max`;
`none` clamps to `low` (it does not turn thinking off). Omitting effort preserves
the model's server default. The harness keeps adaptive mode rather than selecting
Sonnet's `between_tools` or Haiku's `disabled` modes. Set
`CLAUDE_THINKING_ENABLED=true` to request streamed readable thinking summaries;
otherwise current models return signed thinking blocks with text omitted.
Sampling parameters and obsolete beta headers are omitted on the new models.
Effort is forwarded using the SDK's `extra_body` for compatibility with older SDKs.

Older registered models and your selected default/settings are retained.
`--preserve-reasoning` remains opt-in; when enabled, keep conversation prefixes
unchanged because newer Claude thinking signatures are bound to the conversation.
This update does not add native API tool execution, fast/batch modes, 1-hour
caching, or restricted-access Mythos models. Fable 5.2 has model-specific data
retention requirements; check Anthropic's documentation before using it.
Metadata and SDK serialization are tested offline; live inference/access is not
verified by listing a model.

Sources: [Fable 5.2](https://platform.claude.com/docs/en/models/fable-5-2/overview),
[Opus 5.5](https://platform.claude.com/docs/en/models/opus-5-5/overview),
[Sonnet 5.5](https://platform.claude.com/docs/en/models/sonnet-5-5/overview),
[Haiku 5.5](https://platform.claude.com/docs/en/models/haiku-5-5/overview),
[thinking](https://platform.claude.com/docs/en/build-with-claude/thinking),
[effort](https://platform.claude.com/docs/en/build-with-claude/effort), and
[pricing](https://platform.claude.com/docs/en/about-claude/pricing).

After updating an editable installation, reinstall with `pip install -e .` to
register the `agent-model` and `agent-models` executables. Alternatively, use
`python -m agents.cli.models_cli` with the same arguments without reinstalling.

**Discovery is not a capability or pricing oracle.** Provider model listings
confirm IDs, but may include embeddings, audio models, or models your account
cannot run. Therefore `discover --apply` requires exact `--model` selections.
No prices, context sizes, or reasoning settings are guessed from names.
ID-only additions show unknown prices/limits; the backend warns that unpriced
models cannot be constrained by the dollar budget. Import verified pricing
before budgeted use. Inference compatibility still needs a small live check.

Discovery adapters: OpenAI (`OPENAI_API_KEY`), Anthropic (`CLAUDE_API_KEY`),
Cerebras (`CEREBRAS_API_KEY`), DeepSeek (`DEEPSEEK_API_KEY`), Gemini
(`GEMINI_API_KEY`), and Kimi (`MOONSHOT_API_KEY`). Gemini discovery excludes
models without `generateContent`. MiniMax currently supports metadata imports
only. Discovery uses fixed official HTTPS endpoints, not configured proxy/local
URLs, and refuses redirects. Credentials are never saved in the catalog.

A reviewed import is a versioned JSON document, for example:

```json
{
  "version": 1,
  "models": [{
    "provider": "openai",
    "model": "gpt-6.1-sol",
    "display": "GPT-6.1 Sol",
    "context": 1050000,
    "max_output": 128000,
    "effort_levels": ["low", "medium", "high", "xhigh", "max"],
    "pricing": {
      "input_token_cost": 2.0,
      "output_token_cost": 10.0,
      "cache_read_cost": 0.1,
      "cache_write_cost": 2.5,
      "long_context_threshold": 272000,
      "long_input_multiplier": 2.0,
      "long_output_multiplier": 1.5
    },
    "source": "https://developers.openai.com/api/docs/models/gpt-6.1-sol",
    "verified_at": "2026-10-18"
  }]
}
```

Prices are USD per million tokens, using standard processing rates. Sol and Terra's bundled
records include their long-context tier: **over** 272K input tokens, input/cache
rates double and output rates multiply by 1.5 for the full request. Cache-write
pricing is applied when the API reports cache-creation usage. Special service-tier,
regional, Batch, and Flex adjustments are not modeled.

All providers support `display`, `context`, and complete `pricing` overrides.
Pricing requires input, output, and cache-read rates; Gemini additionally supports
`cache_storage_cost_per_hour`. Request options `max_output`, `effort_levels`,
and `send_temperature`, plus tier/cache-write pricing, currently support OpenAI
only. An empty `effort_levels` list suppresses the reasoning parameter.
Unspecified request options retain backend defaults, not discovered guarantees.

Imports merge fields per `(provider, model)`; a `pricing` object replaces that
model's pricing completely. Discovery provenance (`discovery_source`,
`discovered_at`) is separate from reviewed metadata provenance (`source`,
`verified_at`). Updates are validated and written atomically; failures preserve
the previous catalog, and missing IDs are never automatically deleted.
Cross-provider duplicate IDs are rejected to prevent silent routing changes;
use an explicit `--provider` without registering a duplicate instead.
To undo an overlay, remove the relevant record (or the overlay file); package
defaults then apply. Already-created backend instances keep their metadata.
`AGENT_MODEL_CATALOG=/path/catalog.json` selects an alternate overlay for testing
or deployment. No project-local catalog is loaded.

**Sol validation (2026-10-18):** its exact ID was returned by OpenAI's live model
listing, and the actual streaming backend returned `SOL_OK` with 23 input and
6 output tokens (standard-rate estimate: $0.000106). Automated tests cover
routing, metadata overlays, effort mapping including `max`, output limits,
cache pricing, long-context thresholds, and discovery/update failures.

### Local and Remote Models

You can run against OpenAI-compatible servers (like Ollama, vLLM, or llama.cpp) by using the `--local` flag and setting the `LOCAL_MODEL` environment variable. By default, it connects to `http://localhost:8000/v1`.

    LOCAL_MODEL=qwen3.8-27b agent --local "Explain quantum mechanics"

Local mode uses the OpenAI-compatible **chat-completions** backend, even
when an inherited configuration pins a hosted provider such as Cerebras.
The model can also be supplied with `--local -m NAME` or a configured
`model:`. An explicit `--provider` selects a different wire protocol;
a configured `provider: anthropic` is also retained for Anthropic-compatible
local servers.

Use `--base-url URL` to override the configured endpoint exactly (include
`/v1` for OpenAI-compatible APIs). Endpoint pins are used verbatim with
`--local`; use `--base-url` to replace an inherited proxy URL.
For example:

    agent --local -m local-model --base-url http://localhost:11434/v1 "Write a haiku"

Without forced local mode, catalogued models select their hosted provider
unless `--provider` is explicit. Custom proxy URLs are retained for both
`-m` and configured models. Loopback endpoint pins force local routing;
LAN servers should use `--local` or `--provider openai` when overriding a
cloud-provider pin. Sub-agents inherit the resolved provider, model, and
exact endpoint, including scheme and path.


You can change the port using the `--port` flag, or by setting the `LOCAL_LLM_PORT` environment variable:

    LOCAL_MODEL=qwen2.5 agent --local --port 11434 "Write a haiku"

    # Or set the port via environment variable (useful in .bashrc)
    export LOCAL_LLM_PORT=11434
    LOCAL_MODEL=qwen2.5 agent --local "Write a haiku"

To connect to a remote LLM server, use the `-H` or `--host` flag, or set the `LOCAL_LLM_HOST` environment variable:

    LOCAL_MODEL=qwen3.8-27b agent --local -H 192.168.1.50 "Explain quantum mechanics"

    # Or set the host via environment variable (useful in .bashrc)
    export LOCAL_LLM_HOST=192.168.1.50
    export LOCAL_LLM_PORT=8000
    LOCAL_MODEL=qwen3.8-27b agent --local "Explain quantum mechanics"

The `-H` flag takes precedence over `LOCAL_LLM_HOST`, and `--port` takes precedence over `LOCAL_LLM_PORT`, when both are specified.

### Saving a default model

List supported models and save a default directly from your shell, without
starting an agent or making an inference request:

```bash
agent model list
agent model list --provider openai --table
agent model set gpt-6.1-sol
agent model set gpt-6.1-sol --global
agent model set custom-model --provider openai
agent model set my-local-model --local --port 11434
```

`agent model set MODEL` saves the model and provider in **the current folder's
`.agent` file** by default, creating it if needed. It never edits a parent
folder's file. Settings apply to future sessions in this folder and its
subfolders (unless a nearer `.agent` overrides them); sibling folders are
unaffected. Existing comments, memory identity, and unrelated settings are
preserved.

Use `--global` to save user-wide defaults in
`~/.agents/agent_config.yaml`; folder settings take precedence. `--provider NAME`
selects an explicit provider, including for uncatalogued hosted model IDs.
Known hosted models infer their provider automatically. For unknown local
models, use `--local` and optionally `--host` / `--port`.
CLI model/provider flags still override saved settings.

`list` prints effective offline catalog metadata as JSON; `--table` shows
a readable table of models, context limits, and prices. Listing does not
verify account access or discover models on a local server. Model management
does not start an agent or make inference requests. `discover` and `import`
are also available under `agent model`. `set-default` is an alias for `set`.

The legacy `agent-model` and `agent-models` commands remain supported and
retain their **global-by-default** behavior. Use `--folder` to target the
current directory or `--project` to update the nearest existing ancestor
`.agent` (creating one in the current directory if absent). These scope
options are also available under `agent model`.
`python -m agents model ...` provides the same nested commands.

Both the shell command and agent tool accept the selection options below.
You can also ask the agent to change your default using the persistent tool:

```text
Command: set_default_model qwen-3.8-27b
Command: set_default_model my-local-model --project --local --port 11434
Command: set_default_model custom-model --provider openai --base-url https://proxy.example/v1
```

`set_default_model` is the **agent tool**; the shell equivalent is
`agent-model set-default`. The tool syntax is:

```text
set_default_model MODEL [--global | --project | --folder | --scope global|project|folder]
    [--local | --online] [--provider NAME]
    [--base-url URL | --host HOST --port PORT]
```

- **Global** (tool and legacy CLI default): writes `~/.agents/agent_config.yaml`.
- **Folder** (`agent model set` default): writes `.agent` in the current directory.
- **Project**: updates the nearest existing `.agent` searched upward from the
  working directory, or creates `.agent` in that directory if none exists.
- A known hosted model selects its hosting provider. An unknown name defaults
  to a local OpenAI-compatible server; use `--online --provider NAME` for an
  uncatalogued hosted model. `--local` also allows local deployments to reuse
  hosted model names. Local protocols are `openai` (default) or `anthropic`.
- Local destinations use `--host`/`--port`, then `LOCAL_LLM_HOST`/
  `LOCAL_LLM_PORT`, then `localhost:8000`, with `/v1` appended.
  `--base-url` supplies the exact endpoint instead (including its API path).
  **Existing URLs are not implicitly retained:** pass a proxy URL explicitly.
  A direct hosted selection writes `base_url: ""` to suppress stale lower-level
  endpoints, rather than deleting the key and accidentally inheriting one.
- The tool validates that the saved target will resolve identically at startup.
  The current resolver prefers the catalogue over a file-based provider pin
  at non-loopback endpoints. Consequently, a conflicting provider for a
  catalogued name (including a LAN OpenAI-compatible deployment of another
  provider's model) is rejected without writing. Use a distinct server model
  alias or an explicit CLI `--provider` for that case.
- Applies to **future sessions only**. The running session and its sub-agents
  keep their current backend. Project settings still override global settings;
  CLI flags and `LOCAL_MODEL` can also override the saved selection. If
  `LOCAL_MODEL` is set, unset it or use `agent --online` (`-o`).
- Comments, unrelated keys, temperature, and effort are preserved. Writes are
  atomic; existing permissions are retained and new files are private.
  Malformed or ambiguous YAML, unsupported advanced YAML constructs
  (such as anchors, root flow mappings, and multiline values being edited),
  and symlinked paths are refused without replacing the original file.
  No API keys are stored and no inference request is made.
- Use only for a user-requested persistent change. The tool is blocked in
  planning mode. `set_default_model --help` lists its options.

### Reasoning context and local replay

Reasoning is kept separate from visible assistant text and command parsing.
Completed turns retain provider-native replay data in saved sessions:
Claude signed/redacted thinking blocks, DeepSeek/MiniMax native thinking blocks,
Cerebras `reasoning`, Kimi `reasoning_content`, OpenAI Responses reasoning items
(including encrypted content), and Gemini ordered thought/signature parts.
Replay is restricted to the matching model and wire format. Failed, interrupted,
and unfinished streams do not publish replay data. Native function calls remain
logging-only; this harness executes textual `Command:` lines.

OpenAI Responses assistant messages retain their original order and `phase`
(`commentary` or `final_answer`) when replayed, even without reasoning items.
Neither phase is ignored. For execution, an identical textual command repeated
across those phases **within one response** runs only at its first occurrence.
Matching includes the command name, arguments, and exact payload block; changed
arguments or payloads are not collapsed. Prose, unique final-answer commands,
repeats within one phase, and commands in later responses remain intact.
The streaming display shows the original provider text, including any echoes;
the command parser receives the deduplicated view. This is not global
exactly-once execution or a guard against retries across separate turns.
See [OpenAI's phase guidance](https://developers.openai.com/api/docs/guides/reasoning?api-mode=responses#phase-parameter).

For **Strata or another local OpenAI-compatible server**, explicitly opt in:

```bash
agent -l -m qwen3.8-flash-next-iq3_s --preserve-reasoning "Your task"
```

This sends previous assistant reasoning in `reasoning_content`; it does not
insert `<think>` text into visible messages or enable thinking on the server.
Local replay is **off by default**, leaving existing llama.cpp behavior unchanged.
The setting is saved with the session and inherited by sub-agents. On resume,
`--preserve-reasoning` / `--no-preserve-reasoning` explicitly overrides the saved
setting. The disabling flag controls generic/local replay, not hosted providers'
native reasoning policies. Old sessions without reasoning cannot reconstruct it.

Preservation increases session-file size and can increase input-token costs and
context pressure. Treat session files as sensitive: they can now contain reasoning
and opaque provider state. Provider-reported output totals already include reasoning
for Anthropic and OpenAI-compatible APIs; Gemini's separate `thoughts_token_count`
is added once for cost, throughput, and context accounting. The context meter is
the last reported prompt-plus-generation usage, not an exact prediction of the
next prompt: providers may strip prior reasoning or cache it differently.

Verification: mocked SDK regressions cover all backend families. A live Strata
two-turn comparison confirmed that opt-in replay reached the server (122 prompt
tokens versus 96 without replay). Hosted reasoning replay was not live-tested.
