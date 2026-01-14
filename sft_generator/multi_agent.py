"""
Multi-Agent Trajectory Generation for SFT Data.

Implements the multi-agent pipeline from Fig. 3 of the TeleLogs paper.
Uses 4 domain experts with split prompting strategies (2 contradiction, 2 elimination).
"""

import os
import sys
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field

# Add src to path for imports
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from core.agent import Agent
from .config import (
    LLM_PARAMS,
    TELELOG_BASE_PATH,
    AGENT_KNOWLEDGE,
    ROOT_CAUSES,
    COVERAGE_CAUSES,
    INTERFERENCE_CAUSES,
    MOBILITY_CAUSES,
    SCHEDULING_CAUSES,
)
from .strategies import PromptingStrategy, ContradictionStrategy, EliminationStrategy


@dataclass
class AgentTrajectory:
    """A single reasoning trajectory from an agent."""
    agent_name: str
    agent_domain: str
    strategy: str
    response: str
    verdict: Optional[str]
    confidence: float
    reasoning_chain: List[str]
    sources: List[str]
    raw_output: Dict[str, Any]


@dataclass
class MultiAgentResult:
    """Results from all agents for a single query."""
    query: str
    ground_truth: List[str]
    trajectories: List[AgentTrajectory] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class MultiAgentGenerator:
    """
    Multi-agent trajectory generator with split prompting strategies.
    
    Based on Figure 3 of the TeleLogs paper:
    - Agent 1-2: Use CONTRADICTION strategy
    - Agent 3-4: Use ELIMINATION strategy
    
    Each agent has specialized domain knowledge from PDF documents.
    """
    
    def __init__(
        self,
        llm_params: Optional[Dict[str, Any]] = None,
        verbose: bool = False,
    ):
        """
        Initialize the multi-agent generator.
        
        Args:
            llm_params: LLM configuration (uses default if not provided)
            verbose: Print detailed progress
        """
        self.llm_params = llm_params or LLM_PARAMS
        self.verbose = verbose
        
        # Initialize strategies
        self.contradiction_strategy = ContradictionStrategy()
        self.elimination_strategy = EliminationStrategy()
        
        # Initialize agents
        self.agents: Dict[str, Tuple[Agent, str]] = {}
        self._init_agents()
    
    def _get_knowledge_files(self, folder: str) -> List[str]:
        """Get list of knowledge files for an agent."""
        folder_path = os.path.join(PROJECT_ROOT, TELELOG_BASE_PATH, folder)
        if not os.path.exists(folder_path):
            print(f"Warning: Knowledge folder not found: {folder_path}")
            return []
        
        files = []
        for f in os.listdir(folder_path):
            file_path = os.path.join(folder_path, f)
            if os.path.isfile(file_path) and not f.startswith('.'):
                files.append(file_path)
        
        return files
    
    def _create_agent_prompt(
        self,
        agent_name: str,
        domain: str,
        causes: List[str],
        strategy: PromptingStrategy,
    ) -> str:
        """Create agent prompt with strategy instruction."""
        
        # Format assigned causes
        cause_lines = []
        for code in causes:
            cause_lines.append(f"- {code}: {ROOT_CAUSES[code]}")
        causes_text = "\n".join(cause_lines)
        
        # Base agent prompt
        base_prompt = f"""You are a {domain} expert for 5G network root cause analysis.

Your expertise is LIMITED STRICTLY to the following root causes:
{causes_text}

You must analyze network telemetry data and engineering parameters to determine
which (if any) of your assigned root causes is responsible for throughput degradation.

## Your Domain Knowledge:
- You have access to reference documents about {domain}
- Use this knowledge to inform your analysis
- Cite specific technical reasons for your conclusions

## Analysis Guidelines:
- Focus ONLY on your assigned root causes ({', '.join(causes)})
- Extract relevant metrics from the telemetry data
- Apply domain-specific thresholds and rules
- Provide structured reasoning for your verdict
"""
        
        # Add strategy instruction
        strategy_instruction = strategy.get_strategy_instruction()
        
        # Add output format
        output_format = strategy.format_reasoning_template()
        
        return base_prompt + "\n" + strategy_instruction + "\n" + output_format
    
    def _init_agents(self) -> None:
        """Initialize all four agents with split strategies."""
        
        # Strategy assignment: First 2 agents get Contradiction, Last 2 get Elimination
        agent_configs = [
            ("coverage_expert", self.contradiction_strategy),
            ("interference_expert", self.contradiction_strategy),
            ("mobility_expert", self.elimination_strategy),
            ("scheduling_expert", self.elimination_strategy),
        ]
        
        for agent_name, strategy in agent_configs:
            config = AGENT_KNOWLEDGE[agent_name]
            
            # Get knowledge files
            knowledge_files = self._get_knowledge_files(config["folder"])
            
            # Create prompt with strategy
            prompt = self._create_agent_prompt(
                agent_name=agent_name,
                domain=config["domain"],
                causes=config["causes"],
                strategy=strategy,
            )
            
            # Create agent
            agent = Agent(
                prompt=prompt,
                llm_params=self.llm_params,
                source_files=knowledge_files if knowledge_files else None,
                memory=False,  # No memory for SFT generation (independent trajectories)
                name=agent_name,
            )
            
            self.agents[agent_name] = (agent, strategy.name)
            
            if self.verbose:
                files_count = len(knowledge_files) if knowledge_files else 0
                print(f"[MultiAgent] Initialized {agent_name} with {strategy.name} strategy, {files_count} knowledge files")
    
    def _parse_trajectory(
        self,
        agent_name: str,
        strategy_name: str,
        response: Dict[str, Any],
    ) -> AgentTrajectory:
        """Parse agent response into a trajectory."""
        import re
        import json
        
        answer = response.get("answer", "")
        confidence = response.get("confidence", 0.5)
        sources = response.get("sources", [])
        
        # Extract verdict (C1-C8)
        verdict = None
        
        # Try to find in boxed format
        boxed_match = re.search(r'\\boxed\{[Cc]([1-8])\}', answer)
        if boxed_match:
            verdict = f"C{boxed_match.group(1)}"
        
        # Try JSON format
        if not verdict:
            json_match = re.search(r'"final_verdict"\s*:\s*"[Cc]([1-8])"', answer)
            if json_match:
                verdict = f"C{json_match.group(1)}"
        
        # Try simple C1-C8 pattern
        if not verdict:
            simple_match = re.search(r'\b[Cc]([1-8])\b', answer)
            if simple_match:
                verdict = f"C{simple_match.group(1)}"
        
        # Extract reasoning chain
        reasoning_chain = []
        chain_match = re.search(r'"reasoning_chain"\s*:\s*\[(.*?)\]', answer, re.DOTALL)
        if chain_match:
            try:
                chain_text = "[" + chain_match.group(1) + "]"
                reasoning_chain = json.loads(chain_text)
            except json.JSONDecodeError:
                # Try to extract step-by-step from text
                steps = re.findall(r'Step \d+:.*?(?=Step \d+:|$)', answer, re.DOTALL)
                reasoning_chain = [s.strip() for s in steps if s.strip()]
        
        # Try to parse full JSON response
        raw_output = {}
        try:
            json_match = re.search(r'\{[\s\S]*\}', answer)
            if json_match:
                raw_output = json.loads(json_match.group(0))
        except json.JSONDecodeError:
            raw_output = {"answer": answer}
        
        return AgentTrajectory(
            agent_name=agent_name,
            agent_domain=AGENT_KNOWLEDGE.get(agent_name, {}).get("domain", "Unknown"),
            strategy=strategy_name,
            response=answer,
            verdict=verdict,
            confidence=confidence,
            reasoning_chain=reasoning_chain,
            sources=sources,
            raw_output=raw_output,
        )
    
    def generate(
        self,
        query: str,
        ground_truth: List[str],
    ) -> MultiAgentResult:
        """
        Generate reasoning trajectories from all agents.
        
        Args:
            query: The RCA problem/question
            ground_truth: List of correct root causes (e.g., ["C3"])
            
        Returns:
            MultiAgentResult with all trajectories
        """
        result = MultiAgentResult(
            query=query,
            ground_truth=ground_truth,
        )
        
        if self.verbose:
            print(f"[MultiAgent] Generating trajectories for query (ground_truth: {ground_truth})")
        
        for agent_name, (agent, strategy_name) in self.agents.items():
            if self.verbose:
                print(f"  [{agent_name}] Generating with {strategy_name} strategy...")
            
            try:
                # Get agent response
                response = agent.ask(query, store_in_memory=False)
                
                # Parse into trajectory
                trajectory = self._parse_trajectory(agent_name, strategy_name, response)
                result.trajectories.append(trajectory)
                
                if self.verbose:
                    verdict_str = trajectory.verdict or "None"
                    print(f"  [{agent_name}] Verdict: {verdict_str} (confidence: {trajectory.confidence:.2f})")
                    
            except Exception as e:
                if self.verbose:
                    print(f"  [{agent_name}] Error: {e}")
                # Create error trajectory
                error_trajectory = AgentTrajectory(
                    agent_name=agent_name,
                    agent_domain=AGENT_KNOWLEDGE.get(agent_name, {}).get("domain", "Unknown"),
                    strategy=strategy_name,
                    response=f"Error: {str(e)}",
                    verdict=None,
                    confidence=0.0,
                    reasoning_chain=[],
                    sources=[],
                    raw_output={"error": str(e)},
                )
                result.trajectories.append(error_trajectory)
        
        # Add metadata
        result.metadata = {
            "num_agents": len(self.agents),
            "strategies_used": list(set(t.strategy for t in result.trajectories)),
            "verdicts": [t.verdict for t in result.trajectories if t.verdict],
        }
        
        return result
    
    def generate_batch(
        self,
        samples: List[Dict[str, Any]],
    ) -> List[MultiAgentResult]:
        """
        Generate trajectories for a batch of samples.
        
        Args:
            samples: List of dicts with 'query' and 'ground_truth' keys
            
        Returns:
            List of MultiAgentResult objects
        """
        results = []
        
        for i, sample in enumerate(samples):
            if self.verbose:
                print(f"\n[MultiAgent] Processing sample {i+1}/{len(samples)}")
            
            result = self.generate(
                query=sample["query"],
                ground_truth=sample.get("ground_truth", []),
            )
            results.append(result)
        
        return results





