"""
tools — command parsing and execution toolkit for the agent system.

This subpackage provides the tooling layer: parsing LLM output for
structured commands, executing them against the real world (filesystem,
shell, images, web browser), and returning results as plain strings.

Public API
----------
- ``process_content(text, blocked_commands=None)`` — parse and execute
  commands from LLM output (optionally rejecting a set of command names)
- ``strip_end_session(text)`` — remove the explicit end_session command
- ``deduplicate_phase_commands(messages)`` — flatten phase messages without command echoes
- ``filter_content(text)`` — trim output when the LLM queues multiple read commands
- ``terminate_process()`` — terminate any running subprocess
- ``get_default_shell()`` — return the current user's default shell
- ``register_llm(fn)`` — register an LLM backend for the summarize tool
"""

from .parser import (
    process_content,
    deduplicate_phase_commands,
    filter_content,
    strip_end_session,
    terminate_process,
    END_SESSION_COMMAND,
)
from .functions import get_default_shell, register_pool
from .summarize import register_llm
