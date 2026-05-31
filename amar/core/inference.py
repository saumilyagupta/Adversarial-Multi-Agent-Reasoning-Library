"""Inference functions for running agents."""

from typing import Union, Optional
from dataclasses import dataclass, field


@dataclass
class InferenceResult:
    """Result from a single agent inference."""
    agent: str
    agenttype: str
    answer: str
    confidence: float
    reasoning: str
    sources: list[str] = field(default_factory=list)


@dataclass 
class InferenceResults:
    """Collection of results from multiple agents."""
    query: str
    results: list[InferenceResult] = field(default_factory=list)
    
    def __getitem__(self, key: Union[int, str]) -> InferenceResult:
        """Get result by index or agent name."""
        if isinstance(key, int):
            return self.results[key]
        for r in self.results:
            if r.agent == key:
                return r
        raise KeyError(f"No result for agent '{key}'")
    
    def __len__(self) -> int:
        return len(self.results)
    
    def __iter__(self):
        return iter(self.results)
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "query": self.query,
            "results": [
                {
                    "agent": r.agent,
                    "agenttype": r.agenttype,
                    "answer": r.answer,
                    "confidence": r.confidence,
                    "reasoning": r.reasoning,
                    "sources": r.sources,
                }
                for r in self.results
            ]
        }
    
    def get_best_answer(self) -> InferenceResult:
        """Get the result with highest confidence."""
        if not self.results:
            raise ValueError("No results available")
        return max(self.results, key=lambda r: r.confidence)
    
    def format_for_argument(self) -> str:
        """Format results for the argument phase."""
        parts = []
        for i, r in enumerate(self.results, 1):
            parts.append(f"""
### Answer {i} (Agent: {r.agent}, Confidence: {r.confidence:.1%})
{r.answer}

Reasoning: {r.reasoning if r.reasoning else "(not provided)"}
""")
        return "\n".join(parts)


def infer(
    agents: list,
    query: Union[str, "InferenceResults", "ArgumentResult"],
    additional_context: str = "",
    verbose: bool = False,
    dynamic_prompt_vars: Optional[dict] = None,
) -> InferenceResults:
    """
    Run inference on multiple agents.
    
    Args:
        agents: List of Agent objects
        query: Either a string query, or results from previous phase
        additional_context: Additional context to inject
        verbose: Print progress
        dynamic_prompt_vars: Variables to substitute in agents' dynamic prompt templates
        
    Returns:
        InferenceResults containing all agent responses
    
    Example:
        results = infer([AGENT_1, AGENT_2], "What should we do?")
        print(results[0].answer)
        print(results["agent_1"].confidence)
        
        # With dynamic prompt variables:
        results = infer(
            [JUDGE], 
            argument_results,
            dynamic_prompt_vars={"critique_count": 5, "arguments_summary": "..."}
        )
    """
    # Handle different input types
    if isinstance(query, str):
        query_str = query
        context = additional_context
    elif hasattr(query, 'format_for_judge'):
        # ArgumentResult
        query_str = query.query
        context = query.format_for_judge()
    elif hasattr(query, 'format_for_argument'):
        # InferenceResults
        query_str = query.query
        context = query.format_for_argument()
    else:
        query_str = str(query)
        context = additional_context
    
    results = InferenceResults(query=query_str)
    
    for agent in agents:
        if verbose:
            print(f"[{agent.name}] Processing query...")
        
        try:
            response = agent.ask(
                query_str, 
                additional_context=context,
                dynamic_prompt_vars=dynamic_prompt_vars,
            )
            
            result = InferenceResult(
                agent=response.get("agent", agent.name),
                agenttype=response.get("agenttype", "default"),
                answer=response.get("answer", ""),
                confidence=response.get("confidence", 0.5),
                reasoning=response.get("reasoning", ""),
                sources=response.get("sources", []),
            )
            results.results.append(result)
            
            if verbose:
                print(f"[{agent.name}] Done. Confidence: {result.confidence:.1%}")
                
        except Exception as e:
            print(f"[{agent.name}] Error: {e}")
            # Add error result
            results.results.append(InferenceResult(
                agent=agent.name,
                agenttype=agent.agenttype,
                answer=f"Error: {str(e)}",
                confidence=0.0,
                reasoning="",
                sources=[],
            ))
    
    return results


