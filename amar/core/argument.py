"""Argument class for structured adversarial argumentation phase."""

from typing import Optional
from dataclasses import dataclass, field

from .inference import InferenceResults, InferenceResult


@dataclass
class ArgumentEntry:
    """A single argument/critique from an agent."""
    critic_agent: str
    target_agent: str
    critique: str
    reasoning: str
    severity: str = "medium"  # low, medium, high, critical


@dataclass
class ArgumentResult:
    """Result of the argumentation phase."""
    query: str
    instruction: str
    original_results: InferenceResults
    arguments: list[ArgumentEntry] = field(default_factory=list)
    
    def format_for_judge(self) -> str:
        """Format all information for the judge to evaluate."""
        parts = [
            "## Original Question",
            self.query,
            "",
            "## Argumentation Rules",
            self.instruction,
            "",
            "## Original Answers",
        ]
        
        # Add original answers
        for r in self.original_results:
            parts.append(f"""
### {r.agent} (Confidence: {r.confidence:.1%})
{r.answer}
""")
        
        # Add critiques/arguments
        if self.arguments:
            parts.append("## Critiques and Arguments")
            for arg in self.arguments:
                parts.append(f"""
### {arg.critic_agent} → {arg.target_agent} [{arg.severity.upper()}]
{arg.critique}

Reasoning: {arg.reasoning}
""")
        
        parts.append("""
## Your Task
Evaluate all answers and critiques. Synthesize the best response.
""")
        
        return "\n".join(parts)
    
    def __repr__(self) -> str:
        return f"ArgumentResult(agents={len(self.original_results)}, critiques={len(self.arguments)})"


class Argument:
    """
    Manages the argumentation/critique phase between agents.
    
    Each agent critiques the other agents' answers based on the
    provided instruction.
    
    Example:
        ARGUMENT_INSTRUCTION = '''
        Critique each answer for:
        1. Logical consistency
        2. Factual accuracy  
        3. Missing considerations
        '''
        
        argument = Argument(ARGUMENT_INSTRUCTION, AGENTS, level_1_results)
        # argument now contains structured critiques for the judge
    """
    
    DEFAULT_INSTRUCTION = """
Analyze the other agents' answers critically. For each answer, identify:

1. **Logical Issues**: Are there any logical fallacies or inconsistencies?
2. **Factual Problems**: Are there any factual errors or unsupported claims?
3. **Missing Elements**: What important considerations were overlooked?

Be specific and provide evidence for your critiques.
"""
    
    def __init__(
        self,
        instruction: str,
        agents: list,
        previous_results: InferenceResults,
        verbose: bool = False,
    ):
        """
        Initialize and run the argumentation phase.
        
        Args:
            instruction: Rules/instructions for how agents should argue
            agents: List of Agent objects to participate in argumentation
            previous_results: Results from the initial inference phase
            verbose: Print progress
        """
        self.instruction = instruction or self.DEFAULT_INSTRUCTION
        self.agents = agents
        self.previous_results = previous_results
        self.verbose = verbose
        
        # Run argumentation
        self._result = self._run_argumentation()
    
    def _run_argumentation(self) -> ArgumentResult:
        """Run the argumentation phase."""
        result = ArgumentResult(
            query=self.previous_results.query,
            instruction=self.instruction,
            original_results=self.previous_results,
        )
        
        # Each agent critiques the others
        for agent in self.agents:
            # Get answers from OTHER agents to critique
            other_answers = [
                r for r in self.previous_results
                if r.agent != agent.name
            ]
            
            if not other_answers:
                continue
            
            for target in other_answers:
                if self.verbose:
                    print(f"[{agent.name}] Critiquing {target.agent}...")
                
                try:
                    critique = self._get_critique(agent, target)
                    if critique:
                        result.arguments.append(critique)
                except Exception as e:
                    print(f"[{agent.name}] Critique error: {e}")
        
        return result
    
    def _get_critique(self, critic_agent, target_result: InferenceResult) -> Optional[ArgumentEntry]:
        """Get a critique from one agent about another's answer."""
        critique_prompt = f"""
{self.instruction}

## Answer to Critique (from {target_result.agent})
{target_result.answer}

Confidence: {target_result.confidence:.1%}
Reasoning: {target_result.reasoning if target_result.reasoning else "(not provided)"}

## Your Task
Provide your critique of this answer. Be specific and constructive.

Respond with JSON:
{{
    "critique": "Your specific critique",
    "reasoning": "Why this is an issue",
    "severity": "low|medium|high|critical"
}}
"""
        
        response = critic_agent.ask(
            critique_prompt,
            store_in_memory=False,  # Don't pollute memory with critiques
        )
        
        # Parse response
        answer = response.get("answer", "")
        
        # Try to extract structured data
        import json
        import re
        
        try:
            # Try direct JSON parse
            parsed = json.loads(answer)
        except json.JSONDecodeError:
            # Try to find JSON in response
            match = re.search(r'\{[\s\S]*\}', answer)
            if match:
                try:
                    parsed = json.loads(match.group(0))
                except json.JSONDecodeError:
                    parsed = {}
            else:
                parsed = {}
        
        critique_text = parsed.get("critique", answer)
        reasoning = parsed.get("reasoning", "")
        severity = parsed.get("severity", "medium")
        
        # Validate severity
        if severity not in ["low", "medium", "high", "critical"]:
            severity = "medium"
        
        return ArgumentEntry(
            critic_agent=critic_agent.name,
            target_agent=target_result.agent,
            critique=critique_text,
            reasoning=reasoning,
            severity=severity,
        )
    
    @property
    def query(self) -> str:
        """Get the original query."""
        return self._result.query
    
    def format_for_judge(self) -> str:
        """Format for judge evaluation."""
        return self._result.format_for_judge()
    
    def get_result(self) -> ArgumentResult:
        """Get the full argument result."""
        return self._result
    
    def __repr__(self) -> str:
        return repr(self._result)


