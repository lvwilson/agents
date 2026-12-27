"""Shared internal/standalone commit contract and real-Git safety tests."""
from unittest import mock

import pytest

from agents import agents as module, git_utils
from agents.commit_review import request_commit_message
from agents.llm_backend import InterruptedResponse
from tests.test_commit_cli import repo, git, backend  # noqa: F401
from tests.test_session_metrics import _make_agent

FENCE = "`" * 5


def test_internal_agent_and_cli_use_identical_review_prompt(backend):
    from agents.cli.commit_cli import _generate_commit_message
    agent = _make_agent()
    agent.compute_budget = 100
    agent.client.cost = 0
    prompts = []

    def iterate(**kwargs):
        assert kwargs == {"free_form": True}
        prompts.append(agent.context[-1]["content"][0]["text"])
        agent.context.append(module._form_message(
            "assistant", f"{FENCE}\nDescribe actual changes\n{FENCE}"
        ))

    agent._iterate = mock.Mock(side_effect=iterate)
    diff = "-before\n+after"
    assert agent.request_commit_message(diff, ["file.txt"]) == "Describe actual changes"
    assert _generate_commit_message(diff, ["file.txt"])[0] == "Describe actual changes"
    cli_prompt = backend.return_value.generate_response.call_args.args[1][0]["content"][0]["text"]
    assert prompts == [cli_prompt]
    assert diff in cli_prompt


def test_internal_request_never_reuses_an_older_assistant_message():
    agent = _make_agent()
    agent.compute_budget = 100
    agent.client.cost = 0
    agent.context = [module._form_message("assistant", "Old message")]
    agent._iterate = mock.Mock()
    assert agent.request_commit_message("diff", ["file.txt"]) is None


def test_internal_budget_exhaustion_does_not_generate():
    agent = _make_agent()
    agent.compute_budget = 0
    agent.client.cost = 1
    agent._iterate = mock.Mock()
    assert agent.request_commit_message("diff", ["file.txt"]) is None
    agent._iterate.assert_not_called()


def test_oversized_diff_is_not_silently_truncated():
    generate = mock.Mock()
    with pytest.raises(ValueError, match="split the commit"):
        request_commit_message(generate, "x" * 300_001, ["file.txt"])
    generate.assert_not_called()


def test_shared_workflow_reviews_untracked_staged_and_modified_files(repo):
    (repo / "new.txt").write_text("new data\n")
    (repo / "staged.txt").write_text("staged data\n")
    git("add", "staged.txt")

    def review(diff, files):
        assert set(files) == {"file.txt", "new.txt", "staged.txt"}
        assert "+after" in diff
        assert "+new data" in diff
        assert "+staged data" in diff
        assert git("log", "-1", "--format=%s") == "Initial"
        return "Agent reviewed all changes", "reviewing-model"

    result = git_utils.review_and_commit(review)
    assert result.message == "Agent reviewed all changes"
    assert git("log", "-1", "--format=%s%n%an") == "Agent reviewed all changes\nreviewing-model"
    assert not git("status", "--porcelain")


def test_worktree_edits_during_review_are_not_committed(repo):
    def review(diff, files):
        assert "+after" in diff
        (repo / "file.txt").write_text("not reviewed\n")
        return "Reviewed snapshot", "reviewing-model"

    git_utils.review_and_commit(review, files=["file.txt"])
    assert git("show", "HEAD:file.txt") == "after"
    assert (repo / "file.txt").read_text() == "not reviewed\n"
    assert git("diff", "--name-only") == "file.txt"


def test_index_changes_during_review_abort_commit(repo):
    before = git("rev-parse", "HEAD")

    def review(diff, files):
        (repo / "file.txt").write_text("not reviewed\n")
        git("add", "file.txt")
        return "Stale message", "reviewing-model"

    with pytest.raises(RuntimeError, match="changed during review"):
        git_utils.review_and_commit(review, files=["file.txt"])
    assert git("rev-parse", "HEAD") == before
    assert git("show", ":file.txt") == "not reviewed"


@pytest.mark.parametrize("error", [RuntimeError("unavailable"), KeyboardInterrupt(),
                                  InterruptedResponse("")])
def test_review_failure_or_interruption_preserves_index(repo, error):
    before = git("rev-parse", "HEAD")
    with pytest.raises(type(error)):
        git_utils.review_and_commit(mock.Mock(side_effect=error), files=["file.txt"])
    assert git("rev-parse", "HEAD") == before
    assert git("show", ":file.txt") == "after"


@pytest.mark.parametrize("message, model", [(None, "model"), (" ", "model"), ("Message", "")])
def test_missing_message_or_identity_prevents_commit(repo, message, model):
    before = git("rev-parse", "HEAD")
    with pytest.raises(ValueError):
        git_utils.review_and_commit(lambda *_: (message, model), files=["file.txt"])
    assert git("rev-parse", "HEAD") == before


def test_shared_workflow_refuses_unrelated_staged_content(repo):
    (repo / "other.txt").write_text("unrelated\n")
    git("add", "other.txt")
    review = mock.Mock()
    with pytest.raises(ValueError, match="outside"):
        git_utils.review_and_commit(review, files=["file.txt"])
    review.assert_not_called()
    assert git("log", "-1", "--format=%s") == "Initial"


def test_explicit_empty_selection_does_not_stage_or_generate(repo):
    review = mock.Mock()
    result = git_utils.review_and_commit(review, files=[])
    review.assert_not_called()
    assert result.message is None
    assert git("diff", "--cached", "--name-only") == ""
