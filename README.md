# agent

A terminal AI coding agent that reads and edits files, runs shell commands and tests,
and can browse the web. Use a hosted model or your own OpenAI-compatible server.

## Install

From this checkout, with Python 3.11+ and an active virtual environment:

```bash
python -m pip install -e '.[all]'
python -m playwright install chromium  # optional: for browser tools
```

Use `python -m pip install -e .` for the base install without optional extras.

## Run

From the project you want to work on, set your provider's API key and pick a model.
This example uses Gemini:

```bash
export GEMINI_API_KEY='your-key'
agent --list-models gemini
agent --nogit -m gemini-4-carbon "Explain how to run this project's tests"
```

For a local server, replace `MODEL` with the model name your server exposes:

```bash
agent --nogit --local -m MODEL --base-url http://localhost:8000/v1 "Review the tests"
```

- `agent --plan "task"` explores and proposes a plan before applying changes.
- `agent -r "Continue"` resumes the latest session for the current directory.
- `agent model set MODEL` saves a default for this folder; add `--global` for a user default.
- `agent --help` lists options, including `--compute-budget` and `--show-commands`.

## Before you run

**Without `--nogit`, the agent automatically commits changes on completion.**
If the checkout is dirty, it asks before starting (default: no). Accepting can
include existing staged, unstaged, and untracked changes in a commit attributed
to the model. `--nogit` disables the startup Git check and auto-commit; it does
not make the agent read-only. Shell commands run without keyboard input.

See the [reference guide](docs/guide.md) for provider setup, configuration,
session storage, browsing, and the `agent-model`, `agent-docs`, `agent-memory`,
and `agent-commit` helpers.
