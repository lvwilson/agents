"""
Sub-agent pool — create, register, and run sub-agents.

Sub-agents run as **subprocesses** via ``python -m agents`` (the same
entry point as the ``agent`` command).
This gives each sub-agent a fully isolated context, proper tool support,
and the same system prompt as the parent.  The sub-agent communicates
results back via stdout (using the ``stdout`` tool), while diagnostics
are captured separately.

Cost is controlled by passing a budget flag (``-b``) to the subprocess.
The sub-agent inherits the parent's environment (API keys, model
settings, etc.) automatically.

The pool is session-scoped and injected into the tools layer via
``register_pool()``, following the same pattern as ``summarize.register_llm()``.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from dataclasses import dataclass

from .processes import stop_process_tree

logger = logging.getLogger(__name__)

# Instruction appended to every sub-agent task so it knows to use stdout.
_STDOUT_INSTRUCTION = (
    "\n\nIMPORTANT: When you have finished your task, write your final result "
    "using the stdout tool. This is how your output is returned to the caller. "
    "Do not use a completion block — write your findings to stdout, then end "
    "the session with the explicit end_session command (alone, with no other "
    "commands in that response)."
)


@dataclass
class SubAgentConfig:
    """Configuration for a sub-agent."""
    name: str
    role_prompt: str
    description: str = ""


class AgentPool:
    """Session-scoped registry of sub-agent configurations.

    The pool holds agent configs (not live agents).  Each ``run()`` call
    spawns a subprocess running ``python -m agents`` that inherits the
    parent's environment.
    """

    def __init__(self):
        self._agents: dict[str, SubAgentConfig] = {}
        # Model to propagate to sub-agents (set by the parent Agent).
        self.model: str | None = None
        # Reasoning effort to propagate (canonical rank from parse_effort,
        # or None when the parent keeps the backends' defaults).
        self.effort: int | None = None
        self.preserve_reasoning: bool = False
        # Exact resolved target, set by the parent Agent.
        self.provider: str | None = None
        self.base_url: str | None = None

    def create(
        self,
        name: str,
        role_prompt: str,
        description: str = "",
    ) -> str:
        """Register a sub-agent configuration.

        Args:
            name: Unique name for the sub-agent.
            role_prompt: Role / persona instructions prepended to the task.
            description: Short description of what this agent does.

        Returns:
            Status message.
        """
        if not name or not name.strip():
            return "Error: agent name cannot be empty."
        name = name.strip()

        action = "updated" if name in self._agents else "created"
        self._agents[name] = SubAgentConfig(
            name=name,
            role_prompt=role_prompt,
            description=description or f"Sub-agent: {name}",
        )
        return f"Agent '{name}' {action}. Use `run_agent {name}` to execute it."

    def list(self) -> str:
        """List all registered sub-agents."""
        if not self._agents:
            return "No sub-agents registered. Use create_agent to create one."
        lines = [f"Registered sub-agents ({len(self._agents)}):"]
        for name, config in self._agents.items():
            lines.append(f"  \u2022 {name}: {config.description}")
        return "\n".join(lines)

    def run(
        self,
        name: str,
        task: str,
        budget: float = 2.00,
        timeout: int = 300,
    ) -> str:
        """Run a sub-agent on a task and return its stdout output.

        Spawns ``python -m agents`` as a subprocess.  The role prompt
        and task are combined into the command argument.  The sub-agent
        writes its result to stdout via the ``stdout`` tool.

        Only stdout is read back.  Stderr is captured and discarded —
        the sub-agent is expected to handle its own errors.  UI and
        streaming output are captured without competing for terminal input.

        Args:
            name: Name of a registered sub-agent.
            task: The task to give the sub-agent.
            budget: Compute budget in dollars (default $2.00).
            timeout: Maximum wall-clock seconds (default 300).

        Returns:
            The sub-agent's stdout output, or an error message.
        """
        name = name.strip()
        if name not in self._agents:
            available = ", ".join(self._agents.keys()) if self._agents else "(none)"
            return f"Error: agent '{name}' not found. Available: {available}"

        config = self._agents[name]

        # Build the task string with role context and stdout instruction
        parts = []
        if config.role_prompt:
            parts.append(f"Role: {config.role_prompt}")
        parts.append(f"Task: {task}")
        parts.append(_STDOUT_INSTRUCTION)
        full_task = "\n\n".join(parts)

        # Spawn the sub-agent as a subprocess.
        # stdout is piped to read the result; stderr is captured and
        # discarded (the sub-agent handles its own errors).
        # The parent alone owns terminal signals and interactive feedback.
        cmd = [
            sys.executable, "-m", "agents",
            full_task,
            "-b", str(budget),
            "-a", "sub_agent.yaml",
            # The parent's pre-flight clean-tree check would abort the
            # sub-agent immediately (the parent has almost always dirtied
            # the tree by delegation time), and the sub-agent must not
            # auto-commit its own changes into the parent's work.
            "--nogit",
        ]

        # CLI overrides keep the resolved parent target authoritative,
        # including unknown hosted models and LAN/proxy URL paths.
        if self.model:
            from .agents import _online_models
            if self.provider or self.base_url or self.model in _online_models():
                cmd += ["-m", self.model]
        if self.provider:
            # Empty URL explicitly clears any inherited endpoint pin.
            cmd += ["--provider", self.provider,
                    "--base-url", self.base_url or ""]
        elif self.base_url:
            cmd += ["--base-url", self.base_url]

        if self.preserve_reasoning:
            cmd += ["--preserve-reasoning"]

        # Propagate the parent's reasoning effort, so a deliberate
        # ``-e low`` (say, to keep sub-agent reasoning cheap) is not
        # silently upgraded back to the parent model's default.  The
        # child re-validates and clamps per-model just like the parent.
        if self.effort is not None:
            from .llm_backend import _RANK_EFFORT
            cmd += ["-e", _RANK_EFFORT[self.effort]]

        try:
            with subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=os.getcwd(),
                start_new_session=True,
            ) as process:
                try:
                    stdout_output, _ = process.communicate(timeout=timeout)
                except BaseException:
                    # Never turn Ctrl-C into a tool result (which would execute
                    # queued commands). Reap before Popen.__exit__ can wait.
                    stop_process_tree(process)
                    raise
                returncode = process.returncode
        except subprocess.TimeoutExpired:
            return f"Sub-agent '{name}' timed out after {timeout} seconds."
        except Exception as e:
            return f"Sub-agent '{name}' failed to start: {e}"

        stdout_output = stdout_output.strip()
        if stdout_output:
            return f"[Sub-agent '{name}' output]\n{stdout_output}"
        else:
            # No stdout output — the sub-agent may not have used the stdout tool
            return (
                f"[Sub-agent '{name}' finished with no stdout output]\n"
                f"Exit code: {returncode}\n"
                f"(The sub-agent may not have used the stdout tool to return results.)"
            )
