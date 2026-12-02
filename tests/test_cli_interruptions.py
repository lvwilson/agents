"""Ctrl-C is clean across the CLI, not just within the agent's run loop."""

from contextlib import ExitStack
from unittest import mock

import pytest

from agents import agents as module
from agents.llm_backend import InterruptedResponse


def interruption(kind):
    return KeyboardInterrupt() if kind == "keyboard" else InterruptedResponse("partial")


@pytest.mark.parametrize("kind", ["keyboard", "response"])
@pytest.mark.parametrize("stage", [
    "report_home_config", "is_git_repo", "check_git_clean",
    "stdin", "run_agent", "session_display", "completion_display",
])
def test_main_handles_startup_run_and_display_interruptions(kind, stage):
    with ExitStack() as stack:
        def patch(name, **kwargs):
            return stack.enter_context(mock.patch.object(module, name, **kwargs))

        hooks = {
            "report_home_config": patch("report_home_config"),
            "is_git_repo": patch("is_git_repo", return_value=True),
            "check_git_clean": patch("check_git_clean", return_value=(True, "")),
            "run_agent": patch("run_agent", return_value=("done", True, "sid")),
            "session_display": patch("safe_console_print"),
            "completion_display": patch("print_completion_result"),
        }
        stdin = stack.enter_context(mock.patch.object(module.sys, "stdin"))
        stdin.isatty.return_value = True
        hooks["stdin"] = stdin.read
        if stage == "stdin":
            stdin.isatty.return_value = False
        hooks[stage].side_effect = interruption(kind)
        notice = patch("print_interrupted")
        assert module.main(["task"]) == 130
        notice.assert_called_once()


@pytest.mark.parametrize("kind", ["keyboard", "response"])
@pytest.mark.parametrize("dispatch", ["model", "stats"])
def test_config_dispatch_interruptions(kind, dispatch):
    path = "agents.cli.models_cli.main" if dispatch == "model" else "agents.cli.stats_cli.main"
    with mock.patch(path, side_effect=interruption(kind)), \
            mock.patch.object(module, "print_interrupted"):
        assert module.main([dispatch]) == 130


@pytest.mark.parametrize("kind", ["keyboard", "response"])
def test_interrupt_during_argument_parsing(kind):
    with mock.patch.object(module.argparse.ArgumentParser, "parse_args",
                           side_effect=interruption(kind)), \
            mock.patch.object(module, "print_interrupted"):
        assert module.main(["task"]) == 130


def test_repeated_interrupt_during_main_notice():
    with mock.patch.object(module, "_main", side_effect=KeyboardInterrupt), \
            mock.patch.object(module, "print_interrupted", side_effect=KeyboardInterrupt):
        assert module.main(["task"]) == 130


def fake_agent():
    agent = mock.Mock()
    agent.context = []
    agent.session_id = "sid"
    agent._stats_interrupted = False
    agent._request_episode_summary.return_value = None
    agent.request_commit_message.return_value = None
    return agent


@pytest.mark.parametrize("kind", ["keyboard", "response"])
@pytest.mark.parametrize("stage", [
    "_start_stats", "_seed_first_turn", "run", "_request_episode_summary",
    "request_commit_message", "save_context", "print_final_summary",
])
def test_run_agent_recovers_each_lifecycle_interrupt(kind, stage):
    agent = fake_agent()
    error = interruption(kind)
    getattr(agent, stage).side_effect = error
    with mock.patch.object(module, "Agent", return_value=agent), \
            mock.patch.object(module, "is_git_repo", return_value=True), \
            mock.patch.object(module, "check_git_clean", return_value=(False, "")), \
            mock.patch.object(module, "get_all_changed_files", return_value=["a"]), \
            mock.patch.object(
                module, "review_and_commit",
                side_effect=lambda callback, files: mock.Mock(
                    message=callback("staged diff", files)[0]),
            ) as commit:
        with pytest.raises(type(error)) as raised:
            module.run_agent("fake", "task", 2)
    assert raised.value is error
    assert agent._stats_interrupted is True
    assert agent._stats_update.call_args == mock.call("interrupt")
    expected_saves = 2 if stage in {"save_context", "print_final_summary"} else 1
    assert agent.save_context.call_count == expected_saves
    if stage in {"_start_stats", "_seed_first_turn", "run", "_request_episode_summary"}:
        agent.request_commit_message.assert_not_called()
        commit.assert_not_called()
    if stage != "print_final_summary":
        agent.print_final_summary.assert_not_called()


@pytest.mark.parametrize("recovery_error", [
    KeyboardInterrupt(), InterruptedResponse("again"), OSError("disk unavailable"),
])
def test_recovery_failures_do_not_mask_original_or_prevent_save(recovery_error):
    agent = fake_agent()
    original = KeyboardInterrupt()
    agent.run.side_effect = original
    agent._stats_update.side_effect = recovery_error
    agent.save_context.side_effect = recovery_error
    with mock.patch.object(module, "Agent", return_value=agent):
        with pytest.raises(KeyboardInterrupt) as raised:
            module.run_agent("fake", "task", 2)
    assert raised.value is original
    agent.save_context.assert_called_once()
    agent._request_episode_summary.assert_not_called()


def test_save_false_is_honored_during_interruption():
    agent = fake_agent()
    agent.run.side_effect = KeyboardInterrupt
    with mock.patch.object(module, "Agent", return_value=agent):
        with pytest.raises(KeyboardInterrupt):
            module.run_agent("fake", "task", 2, save=False)
    agent.save_context.assert_not_called()
    agent._stats_update.assert_called_once_with("interrupt")


@pytest.mark.parametrize("kind", ["keyboard", "response"])
def test_interrupted_restore_does_not_overwrite_saved_context(kind):
    agent = fake_agent()
    agent.load_context.side_effect = interruption(kind)
    with mock.patch.object(module, "Agent", return_value=agent):
        with pytest.raises((KeyboardInterrupt, InterruptedResponse)):
            module.run_agent("fake", "task", 2, restore=True, session_id="sid")
    agent.save_context.assert_not_called()
    agent._start_stats.assert_not_called()
    agent._stats_update.assert_called_once_with("interrupt")


@pytest.mark.parametrize("method", ["_request_episode_summary", "request_commit_message"])
@pytest.mark.parametrize("kind", ["keyboard", "response"])
def test_finalization_helpers_propagate_interruptions(method, kind):
    agent = object.__new__(module.Agent)
    agent.client = mock.Mock(cost=0)
    agent.compute_budget = 2
    agent.context = []
    error = interruption(kind)
    agent._iterate = mock.Mock(side_effect=error)
    with pytest.raises(type(error)) as raised:
        getattr(agent, method)()
    assert raised.value is error


@pytest.mark.parametrize("kind", ["keyboard", "response"])
@pytest.mark.parametrize("stage", ["add_episode", "squash_episodes", "stats_finish"])
def test_finalization_bookkeeping_interruptions(kind, stage):
    agent = fake_agent()
    agent._request_episode_summary.return_value = "episode"
    error = interruption(kind)

    def stats_update(method, *args):
        if stage == "stats_finish" and method == "finish":
            raise error

    agent._stats_update.side_effect = stats_update
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(module, "Agent", return_value=agent))
        add = stack.enter_context(mock.patch.object(module, "add_episode"))
        squash = stack.enter_context(mock.patch.object(module, "squash_episodes"))
        stack.enter_context(mock.patch.object(
            module, "get_episode_count", return_value=module.EPISODES_BEFORE_SQUASH))
        stack.enter_context(mock.patch.object(module, "read_configuration", return_value={}))
        if stage == "add_episode":
            add.side_effect = error
        elif stage == "squash_episodes":
            squash.side_effect = error
        with pytest.raises(type(error)) as raised:
            module.run_agent("fake", "task", 2, nogit=True)
    assert raised.value is error
    agent.save_context.assert_called_once()
    agent.print_final_summary.assert_not_called()
    assert agent._stats_update.call_args == mock.call("interrupt")


@pytest.mark.parametrize("kind", ["keyboard", "response"])
@pytest.mark.parametrize("stage", ["Agent", "get_latest_session_for_dir"])
def test_main_handles_preconstruction_interruptions(kind, stage):
    with mock.patch.object(module, stage, side_effect=interruption(kind)), \
            mock.patch.object(module, "report_home_config"), \
            mock.patch.object(module.sys, "stdin") as stdin, \
            mock.patch.object(module, "print_interrupted"):
        stdin.isatty.return_value = True
        args = ["task", "--nogit", "--restore"]
        if stage == "Agent":
            # Reach construction without depending on real saved sessions.
            args += ["--session", "sid"]
        assert module.main(args) == 130


@pytest.mark.parametrize("error", [None, KeyboardInterrupt(), RuntimeError("failure")])
def test_main_closes_browser_on_every_exit_path(error):
    from agents.tools import web_browser
    with mock.patch.object(module, "_main", return_value=7, side_effect=error), \
            mock.patch.object(module, "print_interrupted"), \
            mock.patch.object(web_browser, "close_browser") as close:
        if isinstance(error, RuntimeError):
            with pytest.raises(RuntimeError):
                module.main([])
        else:
            assert module.main([]) == (130 if error else 7)
        close.assert_called_once()


def test_main_cleanup_cannot_raise_another_interrupt():
    from agents.tools import web_browser
    with mock.patch.object(module, "_main", side_effect=KeyboardInterrupt), \
            mock.patch.object(module, "print_interrupted"), \
            mock.patch.object(web_browser, "close_browser", side_effect=KeyboardInterrupt):
        assert module.main([]) == 130


@pytest.mark.parametrize("kind", ["keyboard", "response"])
def test_real_run_budget_interrupt_reaches_lifecycle_recovery(kind):
    from tests.test_budget_wrapup import _make_agent

    agent = _make_agent()
    agent.client.cost = 3
    error = interruption(kind)
    agent._iterate = mock.Mock(side_effect=[True, error])
    original_handler = module.signal.getsignal(module.signal.SIGINT)
    methods = [
        "_start_stats", "_seed_first_turn", "_stats_update", "save_context",
        "_request_episode_summary", "request_commit_message", "print_final_summary",
    ]
    with ExitStack() as stack:
        for method in methods:
            stack.enter_context(mock.patch.object(agent, method))
        stack.enter_context(mock.patch.object(module, "Agent", return_value=agent))
        stack.enter_context(mock.patch.object(module, "print_budget_exceeded"))
        stack.enter_context(mock.patch.object(module, "safe_console_print"))
        printed_error = stack.enter_context(mock.patch.object(module, "print_error"))
        commit = stack.enter_context(mock.patch.object(module, "review_and_commit"))
        with pytest.raises(type(error)) as raised:
            module.run_agent("fake", "task", 2)
        assert raised.value is error
        assert agent._iterate.call_args_list == [mock.call(), mock.call(free_form=True)]
        assert agent._stats_interrupted is True
        agent._stats_update.assert_called_once_with("interrupt")
        agent.save_context.assert_called_once()
        agent._request_episode_summary.assert_not_called()
        agent.request_commit_message.assert_not_called()
        agent.print_final_summary.assert_not_called()
        commit.assert_not_called()
        printed_error.assert_not_called()
    assert module.signal.getsignal(module.signal.SIGINT) is original_handler


@pytest.mark.parametrize("kind", ["keyboard", "response"])
@pytest.mark.parametrize("iteration_kind", ["keyboard", "response"])
def test_real_run_propagates_feedback_interrupt_without_traceback(kind, iteration_kind):
    from tests.test_budget_wrapup import _make_agent

    agent = _make_agent()
    agent._iterate = mock.Mock(side_effect=interruption(iteration_kind))
    error = interruption(kind)
    original_handler = module.signal.getsignal(module.signal.SIGINT)
    with mock.patch.object(agent, "_enter_feedback_mode", side_effect=error), \
            mock.patch.object(module, "print_error") as printed_error:
        with pytest.raises(type(error)) as raised:
            agent.run()
    assert raised.value is error
    printed_error.assert_not_called()
    assert module.signal.getsignal(module.signal.SIGINT) is original_handler


@pytest.mark.parametrize("kind", ["keyboard", "response"])
def test_real_run_iteration_interrupt_still_allows_feedback_continuation(kind):
    from tests.test_budget_wrapup import _make_agent

    agent = _make_agent()
    error = interruption(kind)
    agent._iterate = mock.Mock(side_effect=[error, False])
    original_handler = module.signal.getsignal(module.signal.SIGINT)
    with mock.patch.object(agent, "_enter_feedback_mode", return_value="continue") as feedback, \
            mock.patch.object(module, "print_error") as printed_error:
        agent.run()
    feedback.assert_called_once_with(*(["partial"] if kind == "response" else []))
    assert agent._iterate.call_count == 2
    assert agent.context[-1] == module._form_message("user", "continue")
    printed_error.assert_not_called()
    assert module.signal.getsignal(module.signal.SIGINT) is original_handler


def test_main_returns_130_when_only_cleanup_is_interrupted():
    from agents.tools import web_browser
    with mock.patch.object(module, "_main", return_value=0), \
            mock.patch.object(module, "print_interrupted") as notice, \
            mock.patch.object(web_browser, "close_browser", side_effect=KeyboardInterrupt):
        assert module.main([]) == 130
        notice.assert_called_once()
@pytest.mark.parametrize("kind", ["soft", "keyboard", "response"])
def test_feedback_exit_skips_model_finalization_and_saves(kind):
    from tests.test_budget_wrapup import _make_agent

    agent = _make_agent()

    def iterate():
        if kind == "soft":
            agent._interrupt_requested = True
            return True
        raise interruption(kind)

    agent._iterate = mock.Mock(side_effect=iterate)
    with ExitStack() as stack:
        for name in ("_start_stats", "_seed_first_turn", "_stats_update",
                     "save_context", "_request_episode_summary",
                     "request_commit_message", "print_final_summary"):
            stack.enter_context(mock.patch.object(agent, name))
        stack.enter_context(mock.patch.object(agent, "_enter_feedback_mode", return_value=None))
        stack.enter_context(mock.patch.object(module, "Agent", return_value=agent))
        printed_error = stack.enter_context(mock.patch.object(module, "print_error"))
        with pytest.raises(KeyboardInterrupt):
            module.run_agent("fake", "task", 2)
        agent.save_context.assert_called_once()
        agent._stats_update.assert_called_once_with("interrupt")
        agent._request_episode_summary.assert_not_called()
        agent.request_commit_message.assert_not_called()
        agent.print_final_summary.assert_not_called()
        printed_error.assert_not_called()

