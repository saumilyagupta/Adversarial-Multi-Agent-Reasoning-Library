"""The full loop: Judge, revision, Debate, budget and trace."""

import json

import pytest

from amar import Agent, Budget, Debate, DebateRun, Judge, critic_panel
from amar.io.schemas import AgentAnswer, Critique, IssueType, ResponseDecision
from amar.providers.base import Completion, ProviderError, Usage

ANSWER = '{"raw_answer": "original", "confidence": 0.6}'
ISSUE = '{"issues": [{"issue_type": "logical", "description": "weak", "quote": "original"}]}'
NO_ISSUES = '{"issues": []}'
VERDICT = '{"final_answer": "done", "confidence": 0.8, "contributing_answers": [2, 9]}'


def revision(decision, cid="R1-C1", answer="revised"):
    return json.dumps({
        "responses": [{"critique_id": cid, "decision": decision, "reason": "because"}],
        "revised_answer": {"raw_answer": answer} if answer else None,
    })


class Scripted:
    """Thread-safe fake: picks its reply from what the call asks for."""

    model = "fake-model"

    def __init__(self, critique=ISSUE, revise=None, verdict=VERDICT, usage=None):
        self.replies = {
            '"issues"': critique, '"responses"': revise or revision("rebut"),
            '"rulings"': verdict, '"raw_answer"': ANSWER,
        }
        self.usage = usage or Usage(10, 5)

    def complete(self, messages, **kw):
        reply = next(r for key, r in self.replies.items() if key in messages[0]["content"])
        if isinstance(reply, Exception):
            raise reply
        return Completion(reply, self.usage)


def debate(provider=None, **kw):
    p = provider or Scripted()
    return Debate([Agent("p", p, name="ann"), Agent("p", p, name="bob")], Judge(p), **kw)


def phases(run):
    return [c.phase for c in run.calls]


def test_full_run_records_every_call_and_token():
    run = debate().run("Q", seed=3)
    assert sorted(phases(run)) == ["answer"] * 2 + ["critique"] * 2 + ["judge"] + ["revise"] * 2
    assert run.usage == Usage(70, 35)
    assert [c.index for c in run.calls] == list(range(1, 8))
    assert {c.model for c in run.calls} == {"fake-model"}
    assert all(c.options["seed"] == 3 for c in run.calls)
    assert run.verdict.final_answer == "done"
    assert run.verdict.contributing_agents == ["bob"]  # answer 9 does not exist


def test_run_survives_save_and_load(tmp_path):
    run = debate().run("Q: caf\u00e9?")
    run.save(tmp_path / "run.json")
    assert DebateRun.load(tmp_path / "run.json") == run


def test_every_critique_gets_a_ruling():
    verdict = json.dumps({"final_answer": "x", "rulings": [
        {"critique_id": "R1-C1", "decision": "Accepted", "reason": "right"},
        {"critique_id": "made-up", "decision": "accepted"},
    ]})
    run = debate(Scripted(verdict=verdict)).run("Q")
    assert [(r.critique_id, r.decision.value) for r in run.verdict.rulings] == [
        ("R1-C1", "accepted"), ("R1-C2", "unresolved")]


def test_answer_changes_only_when_a_critique_is_accepted():
    rebutted = debate(Scripted(revise=revision("rebut"))).run("Q")
    assert [a.raw_answer for a in rebutted.final_answers] == ["original", "original"]

    accepted = debate(Scripted(revise=revision("accept"))).run("Q")
    # R1-C1 is ann's critique of bob, so only bob had an accepted critique.
    assert [a.raw_answer for a in accepted.final_answers] == ["original", "revised"]
    assert [a.raw_answer for a in accepted.initial_answers] == ["original", "original"]


def test_debate_stops_when_no_answer_changes():
    assert len(debate(rounds=3).run("Q").rounds) == 1
    assert len(debate(Scripted(critique=NO_ISSUES), rounds=3).run("Q").rounds) == 1
    # Round 2 critiques are numbered R2-*, so accepting R1-C1 changes nothing there.
    assert len(debate(Scripted(revise=revision("accept")), rounds=3).run("Q").rounds) == 2


def test_zero_rounds_goes_straight_to_the_judge():
    run = debate(rounds=0).run("Q")
    assert run.rounds == [] and phases(run)[-1] == "judge" and len(run.calls) == 3


def test_separate_critics_review_every_answer():
    p = Scripted()
    solo = Debate([Agent("p", p, name="ann")], Judge(p), critics=critic_panel(p))
    run = solo.run("Q")
    assert [r.critic_agent_id for r in run.rounds[0].reports] == [
        "logical_critic", "factual_critic", "completeness_critic"]


def test_judge_failure_keeps_earlier_work():
    run = debate(Scripted(verdict=ProviderError("down"))).run("Q")
    assert run.verdict.failed and run.verdict.error == "down"
    assert len(run.final_answers) == 2 and len(run.verdict.rulings) == 2
    assert run.calls[-1].error == "down"


def test_failures_in_each_phase_are_recorded_not_raised():
    run = debate(Scripted(critique=ProviderError("x"))).run("Q")
    assert all(r.failed for r in run.rounds[0].reports) and not run.verdict.failed
    for bad in (ProviderError("x"), "not json"):
        run = debate(Scripted(revise=bad)).run("Q")
        assert all(r.failed and r.answer.raw_answer == "original" for r in run.rounds[0].revisions)


def test_judge_is_not_called_without_answers():
    p = Scripted()
    failed = AgentAnswer(agent_id="a", raw_answer="Error", failed=True)
    verdict = Judge(p).decide("Q", [failed])
    assert verdict.failed and "no successful answers" in verdict.error


def test_judge_sees_numbers_not_names_and_flags_bad_quotes(fake_provider_factory):
    provider = fake_provider_factory([VERDICT])
    critique = Critique(id="C1", critic_agent_id="zed-2", target_agent_id="zed-1", quote="nope",
                        quote_verified=False, issue_type=IssueType.LOGICAL, description="d")
    answers = [AgentAnswer(agent_id=n, raw_answer="text") for n in ("zed-1", "zed-2")]
    Judge(provider).decide("Q", answers, [critique])
    text = str(provider.calls[0]["messages"])
    assert "zed" not in text
    assert "About answer 1" in text and "NOT FOUND" in text


def test_missing_response_is_recorded(fake_provider_factory):
    critiques = [Critique(id=i, critic_agent_id="b", target_agent_id="a",
                          issue_type=IssueType.LOGICAL, description="d") for i in ("C1", "C2")]
    agent = Agent("p", fake_provider_factory([revision("accept", "C1")]), name="a")
    result = agent.revise("Q", AgentAnswer(agent_id="a", raw_answer="old"), critiques)
    assert result.changed and result.answer.raw_answer == "revised"
    assert result.responses[1].decision is ResponseDecision.NO_RESPONSE


def test_call_budget_is_exact_and_leaves_room_for_the_judge():
    for limit in range(2, 8):
        run = debate(budget=Budget(max_calls=limit)).run("Q")
        assert len(run.calls) == limit
        assert run.budget_exhausted == (limit < 7)
        assert not run.verdict.failed


def test_token_budget_stops_the_debate_but_not_the_judge():
    run = debate(budget=Budget(max_tokens=50), max_workers=1).run("Q")
    assert run.budget_exhausted and not run.verdict.failed
    assert phases(run) == ["answer", "answer", "critique", "judge"]


def test_judge_is_refused_once_the_whole_token_budget_is_gone():
    run = debate(budget=Budget(max_tokens=30), max_workers=1).run("Q")
    assert phases(run) == ["answer", "answer"]
    assert run.verdict.failed and "token budget" in run.verdict.error
    assert not any(a.failed for a in run.final_answers)


def test_tokens_are_estimated_when_the_backend_reports_none():
    run = debate(Scripted(usage=Usage())).run("Q")
    assert run.usage.total_tokens > 0 and all(c.tokens_estimated for c in run.calls)


def test_memory_holds_final_answers():
    p = Scripted(revise=revision("accept"))
    agents = [Agent("p", p, name=n, memory=True) for n in ("ann", "bob")]
    Debate(agents, Judge(p)).run("Q")
    assert "original" in agents[0].memory_context()
    assert "revised" in agents[1].memory_context()


@pytest.mark.parametrize("make", [
    lambda: Debate([], Judge(Scripted())),
    lambda: Debate([Agent("p", Scripted(), name="solo")], Judge(Scripted())),
    lambda: debate(rounds=-1),
    lambda: Debate([Agent("p", Scripted(), name="judge")], Judge(Scripted()), rounds=0),
    lambda: Budget(max_calls=1),
    lambda: Budget(max_tokens=0),
    lambda: debate(max_workers=0).run("Q"),
])
def test_invalid_configuration_is_rejected(make):
    with pytest.raises(ValueError):
        make()
