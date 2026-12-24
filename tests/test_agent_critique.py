from amar.core.agent import Agent
from amar.io.schemas import AgentAnswer, IssueType

NO_ISSUES = '{"issues": []}'


def _target(**kw):
    return AgentAnswer(agent_id="other", raw_answer="The sky is green.", confidence=0.6, **kw)


def _critic(provider, **kw):
    return Agent(prompt="critic", provider=provider, name="c", **kw)


def test_critic_sees_question_reasoning_and_assumptions(fake_provider_factory):
    provider = fake_provider_factory([NO_ISSUES])
    target = _target(reasoning="I looked up.", assumptions=["daytime"])

    _critic(provider).critique("What colour is the sky?", target)

    user = provider.calls[0]["messages"][1]["content"]
    for text in ("What colour is the sky?", "The sky is green.", "I looked up.", "daytime"):
        assert text in user


def test_critic_is_not_shown_author_confidence_or_shared_memory(fake_provider_factory):
    from amar.core.memory import SharedMemory
    shared = SharedMemory()
    shared.add("Q", "PEER-ANSWER", agent_id="peer")
    provider = fake_provider_factory([NO_ISSUES])

    _critic(provider, shared_memory=shared).critique("Q", _target())

    text = str(provider.calls[0]["messages"])
    assert "other" not in text and "60%" not in text and "PEER-ANSWER" not in text


def test_critique_can_report_no_issues(fake_provider_factory):
    report = _critic(fake_provider_factory([NO_ISSUES])).critique("Q", _target())
    assert report.critiques == [] and not report.failed


def test_critique_can_report_several_issues(fake_provider_factory):
    provider = fake_provider_factory([
        '{"issues": [{"issue_type": "Factual", "severity": "HIGH", "description": "Blue.",'
        ' "quote": "sky is  GREEN"}, {"issue_type": "logical", "description": "d",'
        ' "quote": "sky is red"}, {"issue_type": "completeness", "description": "night"}]}'
    ])
    a, b, c = _critic(provider).critique("Q", _target()).critiques
    assert (a.issue_type, a.severity.value) == (IssueType.FACTUAL, "high")
    assert (a.critic_agent_id, a.target_agent_id) == ("c", "other")
    assert [a.quote_verified, b.quote_verified, c.quote_verified] == [True, False, None]


def test_elided_quote_needs_every_part(fake_provider_factory):
    def verified(quote):
        body = '{"issues":[{"issue_type":"logical","description":"d","quote":"%s"}]}' % quote
        report = _critic(fake_provider_factory([body])).critique("Q", _target())
        return report.critiques[0].quote_verified

    assert verified("The sky ... green") is True
    assert verified("The sky ... purple") is False
    assert verified("...") is None


def test_unparseable_critique_is_a_failure_not_a_flaw(fake_provider_factory):
    provider = fake_provider_factory(["I found no issues with this answer."])
    report = _critic(provider).critique("Q", _target())
    assert report.failed and report.critiques == []


def test_critique_retrieves_once_using_the_question(fake_provider_factory, fake_rag_factory):
    store = fake_rag_factory([])
    _critic(fake_provider_factory([NO_ISSUES]), rag_store=store).critique("climate", _target())
    assert (store.search_count, store.last_query) == (1, "climate")


def test_critique_only_asks_for_the_critique_schema(fake_provider_factory):
    provider = fake_provider_factory([NO_ISSUES])
    _critic(provider).critique("Q", _target())
    system = provider.calls[0]["messages"][0]["content"]
    assert "issues" in system and "raw_answer" not in system
