"""Run one debate against an OpenAI-compatible endpoint.

    AMAR_BASE_URL   default http://127.0.0.1:8010/v1
    AMAR_MODEL      default Qwen/Qwen2.5-7B-Instruct
    AMAR_API_KEY    default EMPTY
"""

import os

from amar import Agent, Budget, Debate, Judge, OpenAIProvider

QUERY = (
    "Should a mid-size software company migrate from a monolith to microservices? "
    "Consider technical, business and organisational factors."
)


def main() -> None:
    provider = OpenAIProvider(
        model=os.environ.get("AMAR_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
        base_url=os.environ.get("AMAR_BASE_URL", "http://127.0.0.1:8010/v1"),
        api_key=os.environ.get("AMAR_API_KEY", "EMPTY"),
    )
    debate = Debate(
        agents=[
            Agent("You are a risk-averse analyst.", provider, name="conservative"),
            Agent("You are a growth-oriented strategist.", provider, name="optimistic"),
            Agent("You are a senior software architect.", provider, name="technical"),
        ],
        judge=Judge(provider),
        budget=Budget(max_calls=30),
    )
    run = debate.run(QUERY)

    for critique in run.critiques:
        print(f"{critique.id} {critique.critic_agent_id} -> {critique.target_agent_id} "
              f"[{critique.severity.value}] {critique.description}")
    for ruling in run.verdict.rulings:
        print(f"{ruling.critique_id}: {ruling.decision.value}. {ruling.reason}")
    if run.verdict.failed:
        print(f"\nNo verdict: {run.verdict.error}")
    else:
        print(f"\n{run.verdict.final_answer}")
    print(f"\n{len(run.calls)} calls, {run.usage.total_tokens} tokens")


if __name__ == "__main__":
    main()
