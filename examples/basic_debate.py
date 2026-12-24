"""Adversarial Multi-Agent Reasoning — example pipeline (new amar API)."""

from amar.providers import OpenAIProvider
from amar.core.agent import Agent
from amar.core.inference import infer
from amar.core.argument import run_argument

PROVIDER = OpenAIProvider(
    model="Qwen/Qwen2.5-7B-Instruct",
    base_url="http://127.0.0.1:8010/v1",
    api_key="EMPTY",
)

AGENTS = [
    Agent(prompt="You are a conservative, risk-averse analyst.", provider=PROVIDER, name="conservative"),
    Agent(prompt="You are an optimistic, growth-oriented strategist.", provider=PROVIDER, name="optimistic"),
    Agent(prompt="You are a senior technical architect.", provider=PROVIDER, name="technical"),
]

JUDGE = Agent(prompt="You are the final judge. Synthesize the best answer.",
              provider=PROVIDER, agenttype="judge", name="judge")


def main():
    query = ("Should a mid-size software company migrate from a monolith to "
             "microservices? Consider technical, business, organizational factors.")

    print("PHASE 1: Independent answers")
    answers = infer(AGENTS, query, seed=0)
    for r in answers:
        print(f"[{r.agent_id}] conf={r.confidence:.0%} failed={r.failed}: {r.raw_answer[:120]}")

    print("\nPHASE 2: Argument")
    critiques = run_argument(AGENTS, answers, seed=0)
    for c in critiques:
        print(f"[{c.critic_agent_id} -> {c.target_agent_id}] {c.severity.value}: {c.description[:100]}")

    print("\nPHASE 3: Judge")
    context = "\n".join(
        [f"{r.agent_id}: {r.raw_answer}" for r in answers if not r.failed]
        + [f"CRITIQUE {c.critic_agent_id}->{c.target_agent_id}: {c.description}" for c in critiques]
    )
    verdict = JUDGE.answer(query, context=context, seed=0)
    print(f"\nFINAL (conf={verdict.confidence:.0%}):\n{verdict.raw_answer}")


if __name__ == "__main__":
    main()
