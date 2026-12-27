"""Durable accounting and offline reporting regressions."""
import contextlib
import io
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import TestCase, mock

from agents import agents as module
from agents import stats
from agents.cli import stats_cli
from tests.test_session_metrics import _make_agent


def usage(**overrides):
    result = dict(provider="OpenAIBackend", model="test-model", cost=0.125,
                  input_tokens=100, cache_read_tokens=40,
                  output_tokens=20, reasoning_tokens=5)
    result.update(overrides)
    return result


class StatsFixture(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.home = root / "home"
        self.home.mkdir()
        self.folder = root / "project"
        self.folder.mkdir()
        self.identity = "a" * 64
        (self.folder / ".agent").write_text("folder_hash: " + self.identity + "\n")
        for patch in (
            mock.patch("pathlib.Path.home", return_value=self.home),
            mock.patch("agents.memory.folder_hash", side_effect=lambda: self.identity),
            mock.patch("agents.memory.folder_path", side_effect=lambda: str(self.folder)),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def report(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.dict(os.environ, {"COLUMNS": "220"}):
            self.assertEqual(stats_cli.main(list(argv)), 0)
        return out.getvalue()


class StatisticsTests(StatsFixture):
    def test_empty_report_does_not_create_files(self):
        (self.folder / ".agent").unlink()
        self.assertIn("No usage recorded", self.report())
        self.assertFalse(stats.database_path().exists())
        self.assertFalse((self.folder / ".agent").exists())

    def test_tracking_aggregates_per_provider_and_model(self):
        tracker = stats.TaskTracker("abc")
        tracker.record_usage(usage())
        tracker.record_usage(usage())
        tracker.record_usage(usage(model="other"))
        tracker.finish("successful")
        report = stats.read_stats()
        self.assertEqual(report["tasks"], {"successful": 1})
        self.assertEqual(len(report["models"]), 2)
        row = report["models"][0]
        self.assertEqual(row["provider"], "openai")
        self.assertEqual(row["cost"], 0.25)
        self.assertEqual(row["calls"], 2)
        self.assertEqual(row["input_tokens"], 200)
        self.assertEqual(row["reasoning_tokens"], 10)

    def test_global_and_folder_isolation(self):
        stats.TaskTracker("one").record_usage(usage())
        original = self.folder
        self.folder = original.parent / "other"
        self.folder.mkdir()
        self.identity = "b" * 64
        (self.folder / ".agent").write_text("folder_hash: " + self.identity)
        stats.TaskTracker("two").record_usage(usage(cost=1))
        self.assertEqual(stats.read_stats()["models"][0]["cost"], 1)
        report = stats.read_stats(True)
        self.assertEqual(report["models"][0]["cost"], 1.125)
        self.assertEqual(report["tasks"], {"unfinished": 2})

    def test_move_keeps_pinned_identity(self):
        tracker = stats.TaskTracker("abc")
        tracker.record_usage(usage())
        moved = self.folder.parent / "moved"
        self.folder.rename(moved)
        self.folder = moved
        self.assertEqual(stats.read_stats()["models"][0]["cost"], 0.125)
        stats.TaskTracker("abc", tracker.task_id, resume=True)
        self.assertEqual(sum(stats.read_stats()["tasks"].values()), 1)

    def test_resume_uses_same_task_without_replaying_usage(self):
        tracker = stats.TaskTracker("abc")
        tracker.record_usage(usage())
        tracker.interrupt()
        resumed = stats.TaskTracker("abc", tracker.task_id, resume=True)
        resumed.record_usage(usage(cost=0.5))
        resumed.finish("successful")
        report = stats.read_stats()
        self.assertEqual(report["tasks"], {"successful": 1})
        self.assertEqual(report["interruptions"], 1)
        self.assertEqual(report["models"][0]["cost"], 0.625)

    def test_resume_recovers_task_before_session_checkpoint(self):
        tracker = stats.TaskTracker("abc")
        tracker.record_usage(usage())
        recovered = stats.TaskTracker("abc", resume=True)
        self.assertEqual(recovered.task_id, tracker.task_id)
        self.assertEqual(sum(stats.read_stats()["tasks"].values()), 1)

    def test_new_task_with_same_session_id_does_not_merge(self):
        first = stats.TaskTracker("abc")
        second = stats.TaskTracker("abc")
        self.assertNotEqual(first.task_id, second.task_id)

    def test_foreign_folder_task_id_is_not_reused(self):
        first = stats.TaskTracker("abc")
        self.identity = "b" * 64
        second = stats.TaskTracker("abc", first.task_id, resume=True)
        self.assertNotEqual(first.task_id, second.task_id)

    def test_cost_only_event_does_not_increment_calls_or_tokens(self):
        tracker = stats.TaskTracker("abc")
        tracker.record_usage(usage(cost=0.5, calls=0, input_tokens=0,
                                   cache_read_tokens=0, output_tokens=0,
                                   reasoning_tokens=0))
        row = stats.read_stats()["models"][0]
        self.assertEqual(row["calls"], 0)
        self.assertEqual(row["cost"], 0.5)
        self.assertEqual(row["input_tokens"], 0)

    def test_concurrent_updates_are_additive(self):
        tracker = stats.TaskTracker("abc")
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda _: tracker.record_usage(usage()), range(30)))
        row = stats.read_stats()["models"][0]
        self.assertEqual(row["cost"], 30 * 0.125)
        self.assertEqual(row["calls"], 30)
        self.assertEqual(row["input_tokens"], 3000)

    def test_default_report_hides_tokens(self):
        stats.TaskTracker("abc").record_usage(usage())
        text = self.report()
        self.assertIn("test-model", text)
        self.assertIn("$0.125000", text)
        self.assertNotIn("Calls", text)
        self.assertIn("Est. USD/hour", text)
        self.assertNotIn("Cache-read", text)
        self.assertNotIn("Reasoning", text)

    def test_reports_do_not_include_disclaimer_footnotes(self):
        stats.TaskTracker("abc").record_usage(usage())
        for flags in ((), ("--verbose",), ("--global",),
                      ("--global", "--verbose")):
            with self.subTest(flags=flags):
                text = self.report(*flags)
                self.assertIn("Est. USD/hour", text)
                for footnote in ("Hourly estimate uses", "excludes feedback waits",
                                 "legacy untimed costs", "Read includes",
                                 "Percentages:", "Only provider-reported"):
                    self.assertNotIn(footnote, text)

    def test_verbose_report_includes_percentages(self):
        stats.TaskTracker("abc").record_usage(usage())
        text = self.report("--verbose")
        for label in ("Calls", "Read", "Cache-read", "Output", "Reasoning", "40.0%", "25.0%"):
            self.assertIn(label, text)

    def test_zero_token_usage_does_not_divide_by_zero(self):
        stats.TaskTracker("abc").record_usage(
            usage(input_tokens=0, cache_read_tokens=0,
                  output_tokens=0, reasoning_tokens=0))
        self.assertIn("0.125000", self.report("-v"))

    def test_global_does_not_resolve_current_folder(self):
        stats.TaskTracker("abc").record_usage(usage())
        with mock.patch("agents.memory.folder_path", side_effect=AssertionError):
            self.assertIn("all folders", self.report("--global"))

    def test_report_does_not_modify_database(self):
        stats.TaskTracker("abc").record_usage(usage())
        path = stats.database_path()
        before = (path.read_bytes(), path.stat().st_mtime_ns)
        stats.read_stats()
        self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)

    def test_stats_dispatch_is_offline(self):
        with mock.patch.object(module, "Agent", side_effect=AssertionError):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(module.main(["stats", "--global", "--verbose"]), 0)

    def test_invalid_flags_rejected(self):
        with self.assertRaises(SystemExit) as caught:
            stats_cli.main(["--unknown"])
        self.assertEqual(caught.exception.code, 2)

    def test_stats_errors_do_not_stop_agent(self):
        tracker = mock.Mock()
        tracker.interrupt.side_effect = OSError("disk full")
        with self.assertLogs("agents.stats", level="WARNING"):
            stats.safely(tracker, "interrupt")


class LifecycleTests(StatsFixture):
    def tracked_agent(self):
        agent = _make_agent()
        agent._stats_enabled = True
        agent._stats_task_id = None
        agent._stats_tracker = None
        agent._stats_interrupted = False
        agent._start_stats()
        return agent

    def test_backend_callback_attached(self):
        agent = self.tracked_agent()
        agent.client.usage_callback(usage())
        self.assertEqual(stats.read_stats()["models"][0]["cost"], 0.125)

    def test_pause_and_continue_counts_interruption_not_task(self):
        agent = self.tracked_agent()
        with mock.patch.object(module, "print_interrupt_feedback"), \
                mock.patch.object(module, "get_user_feedback", return_value="continue"):
            self.assertEqual(agent._enter_feedback_mode(), "continue")
        report = stats.read_stats()
        self.assertEqual(report["interruptions"], 1)
        self.assertEqual(report["tasks"], {"unfinished": 1})
        self.assertFalse(agent._stats_interrupted)

    def test_pause_and_exit_sets_interrupted(self):
        agent = self.tracked_agent()
        with mock.patch.object(module, "print_interrupt_feedback"), \
                mock.patch.object(module, "get_user_feedback", return_value=None):
            agent._enter_feedback_mode()
        self.assertTrue(agent._stats_interrupted)
        self.assertEqual(stats.read_stats()["tasks"], {"interrupted": 1})

    def test_task_id_persisted_and_restored(self):
        agent = self.tracked_agent()
        with mock.patch.object(module, "save_session") as saved:
            agent.save_context()
        state = saved.call_args.args[2]
        self.assertEqual(state["stats_task_id"], agent._stats_task_id)
        restored = _make_agent()
        with mock.patch.object(module, "load_session", return_value=state):
            restored.load_context(agent.session_id)
        self.assertEqual(restored._stats_task_id, agent._stats_task_id)

    def test_tracking_start_failure_is_nonfatal(self):
        agent = _make_agent()
        agent._stats_enabled = True
        agent._stats_task_id = None
        with mock.patch("agents.stats.TaskTracker", side_effect=OSError("disk full")), \
                self.assertLogs(level="WARNING"):
            agent._start_stats()

    def test_finalization_interrupt_is_recorded(self):
        agent = self.tracked_agent()
        agent.run = mock.Mock()
        agent._seed_first_turn = mock.Mock()
        agent._request_episode_summary = mock.Mock(side_effect=KeyboardInterrupt)
        with mock.patch.object(module, "Agent", return_value=agent):
            with self.assertRaises(KeyboardInterrupt):
                module.run_agent("fake", "task", 2, nogit=True)
        self.assertEqual(stats.read_stats()["interruptions"], 1)
        self.assertEqual(stats.read_stats()["tasks"], {"interrupted": 1})

    def test_failed_resume_does_not_reuse_old_successful_completion(self):
        agent = self.tracked_agent()
        fence = "`" * 5
        agent.context = [module._form_message(
            "assistant", fence + "\nCompletion: old work\nSuccess: True\n" + fence)]
        agent.run = mock.Mock()  # A run that fails before any new completion.
        agent.load_context = mock.Mock()
        agent._request_episode_summary = mock.Mock(return_value=None)
        agent.print_final_summary = mock.Mock()
        with mock.patch.object(module, "Agent", return_value=agent):
            completion, success, _ = module.run_agent(
                "fake", "task", 2, restore=True, session_id=agent.session_id,
                nogit=True, save=False)
        self.assertFalse(success)
        self.assertEqual(completion, "Error")
        self.assertEqual(stats.read_stats()["tasks"], {"failed": 1})



class ActiveRuntimeTests(StatsFixture):
    def setUp(self):
        super().setUp()
        self.now = 0
        patch = mock.patch("agents.stats.time.monotonic", side_effect=lambda: self.now)
        patch.start()
        self.addCleanup(patch.stop)

    def row(self):
        return stats.read_stats()["models"][0]

    def test_active_run_includes_tools_and_trailing_finalization(self):
        tracker = stats.TaskTracker("abc")
        self.now = 600
        tracker.record_usage(usage(cost=1))
        self.now = 900
        tracker.finish("successful")
        self.assertEqual(self.row()["active_seconds"], 900)
        self.assertEqual(self.row()["timed_cost"], 1)
        self.assertIn("$4.00", self.report())

    def test_feedback_pause_is_excluded_and_continue_restarts_clock(self):
        tracker = stats.TaskTracker("abc")
        self.now = 60
        tracker.record_usage(usage())
        self.now = 100
        tracker.interrupt()
        self.now = 10000
        tracker.finish("unfinished")
        self.now = 10100
        tracker.record_usage(usage())
        self.now = 10200
        tracker.finish("successful")
        self.assertEqual(self.row()["active_seconds"], 300)
        self.assertEqual(self.row()["timed_cost"], 0.25)

    def test_resume_excludes_gap_between_processes(self):
        tracker = stats.TaskTracker("abc")
        self.now = 100
        tracker.record_usage(usage())
        tracker.interrupt()
        self.now = 100000
        resumed = stats.TaskTracker("abc", tracker.task_id, resume=True)
        self.now += 200
        resumed.record_usage(usage())
        resumed.finish("successful")
        self.assertEqual(self.row()["active_seconds"], 300)
        self.assertEqual(sum(stats.read_stats()["tasks"].values()), 1)

    def test_hard_kill_retains_checkpoint_without_counting_downtime(self):
        tracker = stats.TaskTracker("abc")
        self.now = 100
        tracker.record_usage(usage())
        self.now = 100000
        self.assertEqual(self.row()["active_seconds"], 100)
        recovered = stats.TaskTracker("abc", resume=True)
        self.now += 50
        recovered.record_usage(usage())
        recovered.finish("successful")
        self.assertEqual(self.row()["active_seconds"], 150)

    def test_finished_run_does_not_accumulate_stopped_time(self):
        tracker = stats.TaskTracker("abc")
        self.now = 100
        tracker.record_usage(usage())
        tracker.finish("failed")
        self.now = 100000
        tracker.finish("failed")
        self.assertEqual(self.row()["active_seconds"], 100)

    def test_wall_clock_changes_do_not_affect_duration(self):
        with mock.patch("agents.stats.time.time", return_value=100000):
            tracker = stats.TaskTracker("abc")
        self.now = 600
        with mock.patch("agents.stats.time.time", return_value=1):
            tracker.record_usage(usage())
            tracker.finish("successful")
        self.assertEqual(self.row()["active_seconds"], 600)

    def test_zero_duration_is_unavailable_not_division_by_zero(self):
        tracker = stats.TaskTracker("abc")
        tracker.record_usage(usage())
        tracker.finish("successful")
        self.assertEqual(self.row()["active_seconds"], 0)
        self.assertEqual(stats_cli._hourly(1, 0), "—")
        self.assertIn("—", self.report())

    def test_model_rates_and_total_are_weighted_by_active_time(self):
        tracker = stats.TaskTracker("abc")
        self.now = 600
        tracker.record_usage(usage(model="one", cost=1))
        self.now = 1800
        tracker.record_usage(usage(model="two", cost=4))
        tracker.finish("successful")
        rows = {row["model"]: row for row in stats.read_stats()["models"]}
        self.assertEqual(rows["one"]["active_seconds"], 600)
        self.assertEqual(rows["two"]["active_seconds"], 1200)
        # $6/hour and $12/hour; total $5 / 0.5 hours = $10/hour, not $18 or $9.
        for value in ("$6.00", "$12.00", "$10.00"):
            self.assertIn(value, self.report())

    def test_concurrent_agents_contribute_separate_active_hours(self):
        first = stats.TaskTracker("one")
        second = stats.TaskTracker("two")
        self.now = 600
        first.record_usage(usage(cost=1))
        second.record_usage(usage(cost=1))
        first.finish("successful")
        second.finish("successful")
        self.assertEqual(self.row()["active_seconds"], 1200)
        self.assertIn("$6.00", self.report())

    def test_concurrent_callbacks_do_not_duplicate_elapsed_time(self):
        tracker = stats.TaskTracker("abc")
        self.now = 600
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda _: tracker.record_usage(usage()), range(30)))
        tracker.finish("successful")
        self.assertEqual(self.row()["active_seconds"], 600)
        self.assertEqual(self.row()["timed_cost"], 30 * 0.125)

    def test_cost_only_events_are_included_in_hourly_cost(self):
        tracker = stats.TaskTracker("abc")
        self.now = 300
        tracker.record_usage(usage(cost=0.5, calls=0))
        self.now = 600
        tracker.record_usage(usage(cost=0.5))
        tracker.finish("successful")
        self.assertEqual(self.row()["calls"], 1)
        self.assertEqual(self.row()["active_seconds"], 600)
        self.assertIn("$6.00", self.report())

    def test_usage_failure_rolls_back_timing_and_does_not_advance_clock(self):
        tracker = stats.TaskTracker("abc")
        self.now = 100
        invalid = usage()
        del invalid["output_tokens"]
        with self.assertRaises(KeyError):
            tracker.record_usage(invalid)
        self.now = 200
        tracker.record_usage(usage())
        self.assertEqual(self.row()["active_seconds"], 200)
        self.assertEqual(self.row()["timed_cost"], 0.125)

    def test_legacy_database_read_only_and_untimed_cost_excluded_after_resume(self):
        tracker = stats.TaskTracker("abc")
        self.now = 100
        tracker.record_usage(usage(cost=10))
        tracker.finish("successful")
        import sqlite3
        with sqlite3.connect(stats.database_path()) as db:
            db.execute("DROP TABLE runtime")
        before = stats.database_path().read_bytes()
        self.assertEqual(self.row()["active_seconds"], 0)
        self.assertIn("—", self.report())
        self.assertEqual(stats.database_path().read_bytes(), before)
        self.now = 10000
        resumed = stats.TaskTracker("abc", tracker.task_id, resume=True)
        self.now += 600
        resumed.record_usage(usage(cost=1))
        resumed.finish("successful")
        self.assertEqual(self.row()["cost"], 11)
        self.assertEqual(self.row()["timed_cost"], 1)
        self.assertEqual(self.row()["active_seconds"], 600)
        self.assertIn("$6.00", self.report())

    def test_timing_respects_folder_and_global_scope(self):
        first = stats.TaskTracker("one")
        self.now = 100
        first.record_usage(usage())
        first.finish("successful")
        self.folder = self.folder.parent / "other"
        self.folder.mkdir()
        self.identity = "b" * 64
        (self.folder / ".agent").write_text("folder_hash: " + self.identity)
        second = stats.TaskTracker("two")
        self.now += 200
        second.record_usage(usage())
        second.finish("successful")
        self.assertEqual(self.row()["active_seconds"], 200)
        self.assertEqual(stats.read_stats(True)["models"][0]["active_seconds"], 300)

    def test_finalization_restarts_timing_after_interrupted_run(self):
        agent = _make_agent()
        agent._stats_enabled = True
        agent._stats_task_id = None
        agent._stats_interrupted = False
        agent._start_stats()

        def run():
            self.now = 100
            agent.client.usage_callback(usage())
            agent._stats_update("interrupt")
            agent._stats_interrupted = True
            self.now = 10000  # Feedback wait before the user exits.

        def summarize():
            self.now = 10100
            agent.client.usage_callback(usage())
            return None

        agent.run = run
        agent._seed_first_turn = mock.Mock()
        agent._request_episode_summary = summarize
        agent.print_final_summary = mock.Mock()
        with mock.patch.object(module, "Agent", return_value=agent):
            module.run_agent("fake", "task", 2, nogit=True, save=False)
        self.assertEqual(self.row()["active_seconds"], 200)
        self.assertEqual(stats.read_stats()["tasks"], {"interrupted": 1})


class ProviderAliasTests(StatsFixture):
    def seed(self, tracker, provider, cost, seconds=None, model="test-model"):
        # Insert actual historical spelling, bypassing today's write normalizer.
        with stats._connect() as db:
            db.execute("INSERT INTO usage VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       (tracker.task_id, provider, model, cost, 1, 100, 40, 20, 5))
            if seconds is not None:
                db.execute("INSERT INTO runtime VALUES (?, ?, ?, ?, ?)",
                           (tracker.task_id, provider, model, cost, seconds))

    def test_legacy_and_current_usage_combine_without_inventing_timing(self):
        tracker = stats.TaskTracker("abc")
        self.seed(tracker, "openai", 0.211492, seconds=182.6, model="gpt-6.1-sol")
        self.seed(tracker, "OpenAIBackend", 0.164811, model="gpt-6.1-sol")
        for global_scope in (False, True):
            rows = stats.read_stats(global_scope)["models"]
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["provider"], "openai")
            self.assertAlmostEqual(row["cost"], 0.376303)
            self.assertEqual(row["timed_cost"], 0.211492)
            self.assertEqual(row["active_seconds"], 182.6)
            for field, expected in (("calls", 2), ("input_tokens", 200),
                                    ("cache_read_tokens", 80), ("output_tokens", 40),
                                    ("reasoning_tokens", 10)):
                self.assertEqual(row[field], expected)
        for flags in ((), ("-v",), ("--global",), ("--global", "-v")):
            text = self.report(*flags)
            self.assertEqual(text.count("gpt-6.1-sol"), 1)
            self.assertIn("$0.376303", text)
            self.assertIn("$4.17", text)
            self.assertNotIn("OpenAIBackend", text)

    def test_runtime_aliases_combine_with_canonical_usage(self):
        tracker = stats.TaskTracker("abc")
        self.seed(tracker, "OpenAIBackend", 1, seconds=600)
        self.seed(tracker, "openai", 2, seconds=1200)
        row = stats.read_stats()["models"][0]
        self.assertEqual(row["cost"], 3)
        self.assertEqual(row["timed_cost"], 3)
        self.assertEqual(row["active_seconds"], 1800)
        self.assertIn("$6.00", self.report())

    def test_runtime_and_usage_may_have_different_aliases(self):
        tracker = stats.TaskTracker("abc")
        self.seed(tracker, "OpenAIBackend", 1, seconds=600)
        with stats._connect() as db:
            db.execute("UPDATE runtime SET provider='openai'")
        row = stats.read_stats()["models"][0]
        self.assertEqual(row["provider"], "openai")
        self.assertEqual(row["timed_cost"], 1)
        self.assertEqual(row["active_seconds"], 600)

    def test_all_known_backend_aliases_combine(self):
        tracker = stats.TaskTracker("abc")
        aliases = {
            "OpenAIBackend": "openai", "AnthropicBackend": "anthropic",
            "GeminiBackend": "gemini", "DeepSeekBackend": "deepseek",
            "MinimaxBackend": "minimax", "KimiBackend": "kimi",
            "CerebrasBackend": "cerebras", "LocalBackend": "local",
            "OpenAICompatBackend": "openai-compatible",
        }
        for legacy, canonical in aliases.items():
            self.seed(tracker, legacy, 1, seconds=100)
            self.seed(tracker, canonical, 2, seconds=200)
        rows = stats.read_stats()["models"]
        self.assertEqual({row["provider"] for row in rows}, set(aliases.values()))
        self.assertEqual(len(rows), len(aliases))
        for row in rows:
            self.assertEqual(row["cost"], 3)
            self.assertEqual(row["calls"], 2)
            self.assertEqual(row["timed_cost"], 3)
            self.assertEqual(row["active_seconds"], 300)

    def test_unknown_providers_and_different_models_stay_separate_and_sorted(self):
        tracker = stats.TaskTracker("abc")
        self.seed(tracker, "OpenAIBackend", 1)
        self.seed(tracker, "openai", 2)
        self.seed(tracker, "custom-proxy", 4)
        self.seed(tracker, "openai-compatible", 0.5)
        self.seed(tracker, "openai", 0.25, model="other")
        rows = stats.read_stats()["models"]
        self.assertEqual(
            [(row["provider"], row["model"], row["cost"]) for row in rows],
            [("custom-proxy", "test-model", 4), ("openai", "test-model", 3),
             ("openai-compatible", "test-model", 0.5), ("openai", "other", 0.25)])

    def test_legacy_database_without_runtime_stays_read_only(self):
        tracker = stats.TaskTracker("abc")
        self.seed(tracker, "OpenAIBackend", 1)
        self.seed(tracker, "openai", 2)
        with stats._connect() as db:
            db.execute("DROP TABLE runtime")
        path = stats.database_path()
        before = (path.read_bytes(), path.stat().st_mtime_ns)
        rows = stats.read_stats()["models"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["cost"], 3)
        self.assertEqual(rows[0]["active_seconds"], 0)
        self.assertIn("—", self.report())
        self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)

    def test_alias_normalization_preserves_folder_isolation(self):
        tracker = stats.TaskTracker("one")
        self.seed(tracker, "OpenAIBackend", 1, seconds=100)
        self.folder = self.folder.parent / "other"
        self.folder.mkdir()
        self.identity = "b" * 64
        (self.folder / ".agent").write_text("folder_hash: " + self.identity)
        other = stats.TaskTracker("two")
        self.seed(other, "openai", 2, seconds=200)
        local_rows = stats.read_stats()["models"]
        self.assertEqual(len(local_rows), 1)
        self.assertEqual(local_rows[0]["cost"], 2)
        self.assertEqual(local_rows[0]["active_seconds"], 200)
        global_rows = stats.read_stats(True)["models"]
        self.assertEqual(len(global_rows), 1)
        self.assertEqual(global_rows[0]["cost"], 3)
        self.assertEqual(global_rows[0]["active_seconds"], 300)
