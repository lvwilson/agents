"""Completion is displayed only after all charged finalization work."""

from contextlib import ExitStack
from unittest import TestCase, mock

from agents import agents as module
from agents.agents import _form_message
from tests.test_session_metrics import _FakeBackend, _make_agent


class TestSessionFinalization(TestCase):
    def run_session(self, *, compress=False, nogit=False, episode_failure=False,
                    commit_ok=True, save=True):
        agent = _make_agent()
        agent.client = _FakeBackend(model="m1")
        agent.compute_budget = 100
        agent.start_time = 100
        events = []
        fence = "`" * 5
        agent.context = [
            _form_message("assistant",
                          fence + "\nCompletion: task done\nSuccess: True\n" + fence)
        ]

        def charge():
            client = agent.client
            client.cost += 1
            client.cost_without_cache += 2
            client.last_output_tokens = 10
            client.last_input_tokens = 20
            client.last_total_context_tokens = 30
            client.last_call_duration = 2

        def run():
            events.append("task")
            charge()
            agent.client.record_step_metrics()
            agent.iterations = 1

        def generate(system, context):
            if system == "You are a concise summarizer.":
                events.append("compress")
                charge()
                agent.client.last_output_tokens = 40
                return "compressed episode"
            if "git commit message" in context[-1]["content"][0]["text"]:
                events.append("commit message")
                charge()
                return fence + "\nFix completion timing\n" + fence
            events.append("episode")
            charge()
            if episode_failure:
                raise RuntimeError("episode service unavailable")
            return "Episode summary."

        def commit(*args, **kwargs):
            events.append("git")
            return commit_ok, "" if commit_ok else "commit failed"

        def saved(*args):
            events.append("save")

        def displayed(*args, **kwargs):
            events.append("display")

        agent._seed_first_turn = mock.Mock()
        agent.run = mock.Mock(side_effect=run)
        agent.client.generate_response = mock.Mock(side_effect=generate)
        with ExitStack() as stack:
            def patch(name, **kwargs):
                return stack.enter_context(mock.patch.object(module, name, **kwargs))
            patch("Agent", return_value=agent)
            patch("filter_content", side_effect=lambda text: text)
            patch("print_iteration_header")
            patch("print_clipped")
            patch("safe_console_print")
            patch("add_episode")
            patch("get_episode_count",
                  return_value=module.EPISODES_BEFORE_SQUASH if compress else 0)
            patch("read_configuration", return_value={})
            patch("squash_episodes", side_effect=lambda callback: callback("episodes"))
            patch("is_git_repo", return_value=True)
            patch("check_git_clean", return_value=(False, "dirty"))
            patch("get_all_changed_files", return_value=["file.py"])
            stack.enter_context(mock.patch(
                "agents.git_utils.git_add_and_commit", side_effect=commit))
            def fake_git(*args, **kwargs):
                if args[0] == "diff":
                    return ("file.py" if "--name-only" in args else "actual diff"), "", 0
                return "tree", "", 0
            stack.enter_context(mock.patch(
                "agents.git_utils._run_git", side_effect=fake_git))
            saved_mock = patch("save_session", side_effect=saved)
            display = patch("print_summary", side_effect=displayed)
            stack.enter_context(mock.patch.object(module.time, "time", return_value=160))
            result = module.run_agent("fake.yaml", "task", 100, nogit=nogit, save=save)

        self.assertEqual(result, ("task done", True, agent.session_id))
        return agent, events, display, saved_mock

    def test_display_and_save_follow_all_finalization(self):
        agent, events, display, saved = self.run_session()
        self.assertEqual(events, [
            "task", "episode", "commit message", "git", "save", "display"
        ])
        display.assert_called_once()
        self.assertEqual(display.call_args.args[:4], (3, 3, 60, 100))
        self.assertEqual(display.call_args.kwargs["cost_without_cache"], 6)
        self.assertEqual(display.call_args.kwargs["total_output_tokens"], 30)
        self.assertEqual(display.call_args.kwargs["output_rate_tokens_per_sec"], 5)
        self.assertAlmostEqual(display.call_args.kwargs["cost_per_hour"], 1800)
        state = saved.call_args.args[2]
        self.assertEqual(state["cost"], 3)
        self.assertEqual(state["iterations"], 3)
        self.assertEqual(state["total_output_tokens"], 30)

    def test_compression_is_included_in_final_metrics(self):
        agent, events, display, saved = self.run_session(compress=True)
        self.assertEqual(events, [
            "task", "episode", "compress", "commit message", "git", "save", "display"
        ])
        self.assertEqual(display.call_args.args[0], 4)
        self.assertEqual(display.call_args.kwargs["total_output_tokens"], 70)
        self.assertEqual(display.call_args.kwargs["output_rate_tokens_per_sec"], 70 / 8)
        self.assertEqual(saved.call_args.args[2]["total_call_duration"], 8)

    def test_no_git_or_save_still_displays_after_episode(self):
        _, events, display, saved = self.run_session(nogit=True, save=False)
        self.assertEqual(events, ["task", "episode", "display"])
        self.assertEqual(display.call_args.args[0], 2)
        saved.assert_not_called()

    def test_failed_episode_still_includes_charged_cost(self):
        _, events, display, saved = self.run_session(episode_failure=True)
        self.assertEqual(events[-1], "display")
        self.assertEqual(display.call_args.args[0], 3)
        self.assertEqual(saved.call_args.args[2]["cost"], 3)

    def test_failed_commit_still_displays_final_totals(self):
        _, events, display, _ = self.run_session(commit_ok=False)
        self.assertEqual(events[-3:], ["git", "save", "display"])
        self.assertEqual(display.call_args.args[0], 3)

    def test_task_loop_does_not_display_completion(self):
        agent = _make_agent()
        agent._iterate = mock.Mock(return_value=False)
        with mock.patch.object(module, "print_summary") as display:
            agent.run()
        display.assert_not_called()
