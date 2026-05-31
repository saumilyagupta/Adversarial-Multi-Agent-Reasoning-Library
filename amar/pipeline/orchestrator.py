"""Main orchestrator for the adversarial multi-agent pipeline."""

from typing import Optional, Callable
from dataclasses import dataclass, field
from pathlib import Path

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from schemas.models import AgentAnswer, CritiquePacket, Verdict, IssueType
from agents.answer_agent import AnswerAgent
from agents.critic_agent import CriticAgent, create_critic_panel
from agents.evaluator_agent import EvaluatorAgent
from pipeline.argument_layer import ArgumentLayer, SimpleArgumentLayer
from llm.llm import LLM
from RAG.faiss_store import FAISSStore


@dataclass
class PipelineConfig:
    """Configuration for the adversarial pipeline."""
    
    # RAG settings
    enable_rag: bool = True
    rag_chunk_size: int = 1000
    rag_chunk_overlap: int = 200
    rag_k: int = 5
    
    # Critique settings
    critique_dimensions: list[IssueType] = field(
        default_factory=lambda: list(IssueType)
    )
    deduplicate_critiques: bool = True
    
    # Execution settings
    verbose: bool = False
    on_agent_complete: Optional[Callable] = None
    on_critique_complete: Optional[Callable] = None


class AdversarialPipeline:
    """
    Main orchestrator for the adversarial multi-agent reasoning pipeline.
    
    Coordinates:
    1. Independent answer generation
    2. Structured adversarial critique
    3. Final synthesis by evaluator
    
    Example:
        ```python
        llm = LLM(modelName="...", url="...", apiKey="...")
        llm.init_client()
        
        pipeline = AdversarialPipeline(llm=llm)
        
        pipeline.add_agent("conservative", 
                          prompt="You are a risk-averse analyst...",
                          rag_source="./docs/conservative/")
        pipeline.add_agent("optimistic",
                          prompt="You are an optimistic strategist...")
        
        verdict = pipeline.run("Should we migrate to microservices?")
        print(verdict.final_answer)
        ```
    """
    
    def __init__(
        self,
        llm: LLM,
        config: Optional[PipelineConfig] = None,
    ):
        """
        Initialize the adversarial pipeline.
        
        Args:
            llm: LLM instance for all agents
            config: Pipeline configuration
        """
        self.llm = llm
        self.config = config or PipelineConfig()
        
        self._answer_agents: list[AnswerAgent] = []
        self._critic_panel: list[CriticAgent] = []
        self._evaluator: Optional[EvaluatorAgent] = None
        self._argument_layer: Optional[ArgumentLayer] = None
        
        # Initialize critic panel
        self._init_critics()
    
    def _init_critics(self):
        """Initialize the default critic panel."""
        self._critic_panel = [
            CriticAgent(
                agent_id=f"critic_{dim.value}",
                llm=self.llm,
                focus_dimension=dim,
            )
            for dim in self.config.critique_dimensions
        ]
        
        self._argument_layer = ArgumentLayer(
            critics=self._critic_panel,
            deduplicate=self.config.deduplicate_critiques,
        )
    
    def add_agent(
        self,
        agent_id: str,
        prompt: str,
        rag_source: Optional[str] = None,
        temperature: float = 0.7,
    ) -> "AdversarialPipeline":
        """
        Add an answer agent to the pipeline.
        
        Args:
            agent_id: Unique identifier for this agent
            prompt: System prompt defining the agent's perspective
            rag_source: Path to directory with documents for RAG
            temperature: Generation temperature
            
        Returns:
            Self for chaining
        """
        # Check for duplicate IDs
        if any(a.agent_id == agent_id for a in self._answer_agents):
            raise ValueError(f"Agent with ID '{agent_id}' already exists")
        
        # Create RAG store if source provided
        rag_store = None
        if rag_source and self.config.enable_rag:
            source_path = Path(rag_source)
            if source_path.exists():
                rag_store = FAISSStore.from_directory(
                    directory_path=str(source_path),
                    store_id=agent_id,
                    chunk_size=self.config.rag_chunk_size,
                    chunk_overlap=self.config.rag_chunk_overlap,
                )
                if self.config.verbose:
                    print(f"Loaded {rag_store.count} chunks for agent '{agent_id}'")
            else:
                if self.config.verbose:
                    print(f"Warning: RAG source not found: {rag_source}")
        
        # Create answer agent
        agent = AnswerAgent(
            agent_id=agent_id,
            llm=self.llm,
            prompt_template=prompt,
            rag_store=rag_store,
            temperature=temperature,
        )
        
        self._answer_agents.append(agent)
        
        if self.config.verbose:
            print(f"Added agent: {agent_id}")
        
        return self
    
    def add_agent_with_rag_store(
        self,
        agent_id: str,
        prompt: str,
        rag_store: FAISSStore,
        temperature: float = 0.7,
    ) -> "AdversarialPipeline":
        """
        Add an agent with a pre-configured RAG store.
        
        Args:
            agent_id: Unique identifier
            prompt: System prompt
            rag_store: Pre-configured FAISSStore
            temperature: Generation temperature
            
        Returns:
            Self for chaining
        """
        if any(a.agent_id == agent_id for a in self._answer_agents):
            raise ValueError(f"Agent with ID '{agent_id}' already exists")
        
        agent = AnswerAgent(
            agent_id=agent_id,
            llm=self.llm,
            prompt_template=prompt,
            rag_store=rag_store,
            temperature=temperature,
        )
        
        self._answer_agents.append(agent)
        return self
    
    def set_evaluator(
        self,
        prompt: Optional[str] = None,
        rag_store: Optional[FAISSStore] = None,
    ) -> "AdversarialPipeline":
        """
        Configure the evaluator agent.
        
        Args:
            prompt: Custom evaluator prompt
            rag_store: RAG store for evaluator verification
            
        Returns:
            Self for chaining
        """
        self._evaluator = EvaluatorAgent(
            agent_id="evaluator",
            llm=self.llm,
            prompt_template=prompt,
            rag_store=rag_store,
        )
        return self
    
    def run(
        self,
        query: str,
        use_rag: bool = True,
    ) -> Verdict:
        """
        Run the full adversarial pipeline on a query.
        
        Sequential execution:
        1. All answer agents generate independently
        2. Argument layer routes for structured critique
        3. Evaluator synthesizes final verdict
        
        Args:
            query: The user's question
            use_rag: Whether to use RAG for context
            
        Returns:
            Final Verdict object
        """
        if not self._answer_agents:
            raise ValueError("No answer agents configured. Use add_agent() first.")
        
        # Ensure evaluator exists
        if self._evaluator is None:
            self._evaluator = EvaluatorAgent(
                agent_id="evaluator",
                llm=self.llm,
            )
        
        # Phase 1: Independent Answer Generation
        if self.config.verbose:
            print(f"\n{'='*50}")
            print("PHASE 1: Independent Answer Generation")
            print(f"{'='*50}")
        
        answers = []
        for agent in self._answer_agents:
            if self.config.verbose:
                print(f"\n[{agent.agent_id}] Generating answer...")
            
            answer = agent.generate(
                query=query,
                use_rag=use_rag and self.config.enable_rag,
                rag_k=self.config.rag_k,
            )
            answers.append(answer)
            
            if self.config.verbose:
                print(f"[{agent.agent_id}] Confidence: {answer.confidence:.1%}")
                print(f"[{agent.agent_id}] Assumptions: {len(answer.assumptions)}")
            
            if self.config.on_agent_complete:
                self.config.on_agent_complete(agent.agent_id, answer)
        
        # Phase 2: Structured Adversarial Critique
        if self.config.verbose:
            print(f"\n{'='*50}")
            print("PHASE 2: Structured Adversarial Critique")
            print(f"{'='*50}")
        
        critique_packets = self._argument_layer.process_answers(
            query=query,
            answers=answers,
        )
        
        if self.config.verbose:
            summary = self._argument_layer.get_summary(critique_packets)
            print(f"\nTotal critiques: {summary['total_critiques']}")
            print(f"By severity: {summary['by_severity']}")
            print(f"Critical issues: {len(summary['critical_issues'])}")
        
        if self.config.on_critique_complete:
            self.config.on_critique_complete(critique_packets)
        
        # Phase 3: Evaluator Synthesis
        if self.config.verbose:
            print(f"\n{'='*50}")
            print("PHASE 3: Evaluator Synthesis")
            print(f"{'='*50}")
        
        verdict = self._evaluator.evaluate(
            query=query,
            answers=answers,
            critique_packets=critique_packets,
        )
        
        if self.config.verbose:
            print(f"\nFinal confidence: {verdict.confidence:.1%}")
            print(f"Contributing agents: {verdict.contributing_agents}")
            print(f"Accepted critiques: {len(verdict.accepted_critiques)}")
            print(f"Rejected critiques: {len(verdict.rejected_critiques)}")
        
        return verdict
    
    def run_quick(self, query: str) -> str:
        """
        Run the pipeline and return just the final answer.
        
        Args:
            query: The user's question
            
        Returns:
            Final answer string
        """
        verdict = self.run(query)
        return verdict.final_answer
    
    @property
    def agent_count(self) -> int:
        """Number of answer agents configured."""
        return len(self._answer_agents)
    
    @property
    def agent_ids(self) -> list[str]:
        """List of configured agent IDs."""
        return [a.agent_id for a in self._answer_agents]
    
    def remove_agent(self, agent_id: str) -> bool:
        """
        Remove an agent from the pipeline.
        
        Args:
            agent_id: ID of agent to remove
            
        Returns:
            True if removed, False if not found
        """
        for i, agent in enumerate(self._answer_agents):
            if agent.agent_id == agent_id:
                self._answer_agents.pop(i)
                return True
        return False
    
    def clear_agents(self) -> "AdversarialPipeline":
        """Remove all answer agents."""
        self._answer_agents = []
        return self


# Convenience function for quick setup
def create_pipeline(
    llm: LLM,
    agents: list[dict],
    verbose: bool = False,
) -> AdversarialPipeline:
    """
    Create a pipeline with multiple agents in one call.
    
    Args:
        llm: LLM instance
        agents: List of dicts with 'id', 'prompt', and optional 'rag_source'
        verbose: Enable verbose output
        
    Returns:
        Configured AdversarialPipeline
        
    Example:
        ```python
        pipeline = create_pipeline(
            llm=llm,
            agents=[
                {"id": "expert", "prompt": "You are a domain expert..."},
                {"id": "skeptic", "prompt": "You are a skeptical analyst..."},
            ]
        )
        ```
    """
    config = PipelineConfig(verbose=verbose)
    pipeline = AdversarialPipeline(llm=llm, config=config)
    
    for agent_config in agents:
        pipeline.add_agent(
            agent_id=agent_config["id"],
            prompt=agent_config["prompt"],
            rag_source=agent_config.get("rag_source"),
            temperature=agent_config.get("temperature", 0.7),
        )
    
    return pipeline


