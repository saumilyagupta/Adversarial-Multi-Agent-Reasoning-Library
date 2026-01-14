"""
3-Task Format Aggregator for SFT Data.

Formats filtered trajectories into structured SFT examples with:
- Task 1: Data Analysis
- Task 2: Root Cause Analysis
- Task 3: Root Cause Identification

Based on the format structure from Fig. 3 of the TeleLogs paper.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import json
import re

from .majority_voting import VotingResult
from .multi_agent import AgentTrajectory
from .config import TASK_FORMAT


@dataclass
class SFTExample:
    """A single SFT training example with 3-task format."""
    instruction: str
    task1_data_analysis: str
    task2_root_cause_analysis: str
    task3_root_cause_identification: str
    ground_truth: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format."""
        return {
            "instruction": self.instruction,
            "output": {
                "task1_data_analysis": self.task1_data_analysis,
                "task2_root_cause_analysis": self.task2_root_cause_analysis,
                "task3_root_cause_identification": self.task3_root_cause_identification,
            },
            "ground_truth": self.ground_truth,
            "metadata": self.metadata,
        }
    
    def to_training_format(self) -> Dict[str, Any]:
        """
        Convert to training format (instruction + output as single text).
        
        This format is commonly used for SFT where the model learns to
        generate the full output given the instruction.
        """
        output_text = f"""Task 1: Data Analysis
{self.task1_data_analysis}

Task 2: Root Cause Analysis
{self.task2_root_cause_analysis}

Task 3: Root Cause Identification
{self.task3_root_cause_identification}"""
        
        return {
            "instruction": self.instruction,
            "output": output_text,
            "ground_truth": self.ground_truth,
            "metadata": self.metadata,
        }


class TaskAggregator:
    """
    Aggregates filtered trajectories into 3-task SFT format.
    
    Combines reasoning from multiple correct trajectories to create
    comprehensive training examples.
    """
    
    def __init__(self, verbose: bool = False):
        """
        Initialize aggregator.
        
        Args:
            verbose: Print detailed progress
        """
        self.verbose = verbose
    
    def _extract_data_analysis(self, trajectories: List[AgentTrajectory]) -> str:
        """
        Extract Task 1: Data Analysis from trajectories.
        
        Combines data extraction and summarization from all trajectories.
        """
        analysis_parts = []
        
        # Extract key metrics mentioned in trajectories
        metrics_mentioned = set()
        data_points = []
        
        for traj in trajectories:
            # Look for data extraction in reasoning chain
            for step in traj.reasoning_chain:
                if any(keyword in step.lower() for keyword in [
                    "extract", "observe", "data", "metric", "rsrp", "sinr",
                    "throughput", "speed", "pci", "rb", "downtilt"
                ]):
                    data_points.append(step)
                    # Extract metric names
                    metric_patterns = [
                        r'RSRP[:\s]+([-\d.]+)',
                        r'SINR[:\s]+([-\d.]+)',
                        r'throughput[:\s]+([\d.]+)',
                        r'speed[:\s]+([\d.]+)',
                        r'RB[:\s]+([\d.]+)',
                    ]
                    for pattern in metric_patterns:
                        matches = re.findall(pattern, step, re.IGNORECASE)
                        metrics_mentioned.update(matches)
        
        # Build data analysis
        if data_points:
            analysis_parts.append("## Key Metrics Extracted:")
            # Use first trajectory's data extraction as primary
            primary_analysis = data_points[0] if data_points else ""
            analysis_parts.append(primary_analysis)
            
            # Add summary if multiple trajectories
            if len(trajectories) > 1:
                analysis_parts.append(f"\n## Summary:")
                analysis_parts.append(
                    f"Analysis based on {len(trajectories)} expert evaluations. "
                    f"Key observations: {len(metrics_mentioned)} distinct metrics identified."
                )
        else:
            # Fallback: generic data analysis
            analysis_parts.append(
                "## Data Analysis:\n"
                "Extracted telemetry data including RSRP, SINR, throughput, GPS speed, "
                "serving cell PCI, neighbor cell information, and scheduled resource blocks. "
                "Analyzed engineering parameters including cell locations, downtilt angles, "
                "beam scenarios, and antenna configurations."
            )
        
        return "\n".join(analysis_parts)
    
    def _extract_root_cause_analysis(self, trajectories: List[AgentTrajectory]) -> str:
        """
        Extract Task 2: Root Cause Analysis from trajectories.
        
        Combines reasoning chains from all trajectories.
        """
        analysis_parts = []
        
        # Group by strategy
        contradiction_trajs = [t for t in trajectories if t.strategy == "contradiction"]
        elimination_trajs = [t for t in trajectories if t.strategy == "elimination"]
        
        # Add contradiction analysis
        if contradiction_trajs:
            analysis_parts.append("## Contradiction-Based Analysis:")
            for traj in contradiction_trajs:
                analysis_parts.append(f"\n### {traj.agent_domain} Expert:")
                if traj.reasoning_chain:
                    for step in traj.reasoning_chain:
                        analysis_parts.append(f"- {step}")
                else:
                    # Extract from response
                    analysis_parts.append(f"- {traj.response[:500]}...")
        
        # Add elimination analysis
        if elimination_trajs:
            analysis_parts.append("\n## Elimination-Based Analysis:")
            for traj in elimination_trajs:
                analysis_parts.append(f"\n### {traj.agent_domain} Expert:")
                if traj.reasoning_chain:
                    for step in traj.reasoning_chain:
                        analysis_parts.append(f"- {step}")
                else:
                    # Extract from response
                    analysis_parts.append(f"- {traj.response[:500]}...")
        
        # If no structured reasoning, use raw responses
        if not analysis_parts:
            analysis_parts.append("## Root Cause Analysis:")
            for traj in trajectories:
                analysis_parts.append(f"\n### {traj.agent_domain} Expert ({traj.strategy}):")
                if traj.reasoning_chain:
                    analysis_parts.extend([f"- {step}" for step in traj.reasoning_chain])
                else:
                    analysis_parts.append(f"- {traj.response[:300]}...")
        
        return "\n".join(analysis_parts)
    
    def _extract_root_cause_identification(
        self,
        trajectories: List[AgentTrajectory],
        ground_truth: List[str],
    ) -> str:
        """
        Extract Task 3: Root Cause Identification from trajectories.
        
        Uses the majority verdict or ground truth with justification.
        """
        identification_parts = []
        
        # Get verdicts
        verdicts = [t.verdict for t in trajectories if t.verdict]
        
        if verdicts:
            # Use most common verdict (should match ground truth after filtering)
            from collections import Counter
            verdict_counts = Counter(verdicts)
            majority_verdict = verdict_counts.most_common(1)[0][0]
            
            identification_parts.append(f"## Final Verdict: {majority_verdict}")
            identification_parts.append(f"\n## Ground Truth: {', '.join(ground_truth)}")
            
            # Add justifications from trajectories
            identification_parts.append("\n## Justification:")
            for traj in trajectories:
                if traj.verdict == majority_verdict:
                    # Try to extract justification
                    justification = ""
                    
                    # Check raw output for justification
                    if isinstance(traj.raw_output, dict):
                        justification = traj.raw_output.get(
                            "verdict_justification",
                            traj.raw_output.get("final_assessment", "")
                        )
                    
                    # Fallback to reasoning chain
                    if not justification and traj.reasoning_chain:
                        justification = traj.reasoning_chain[-1] if traj.reasoning_chain else ""
                    
                    # Fallback to response
                    if not justification:
                        justification = traj.response[:300] + "..."
                    
                    if justification:
                        identification_parts.append(f"\n### {traj.agent_domain} Expert:")
                        identification_parts.append(justification)
        else:
            # Use ground truth directly
            identification_parts.append(f"## Final Verdict: {', '.join(ground_truth)}")
            identification_parts.append("\n## Justification:")
            identification_parts.append(
                "Based on comprehensive analysis of telemetry data and engineering parameters, "
                "the identified root cause(s) best explain the observed throughput degradation."
            )
        
        return "\n".join(identification_parts)
    
    def aggregate(
        self,
        voting_result: VotingResult,
    ) -> SFTExample:
        """
        Aggregate a VotingResult into an SFT example.
        
        Args:
            voting_result: Filtered VotingResult with correct trajectories
            
        Returns:
            SFTExample with 3-task format
        """
        # Use correct trajectories only
        trajectories = voting_result.correct_trajectories
        
        if not trajectories:
            raise ValueError("No correct trajectories to aggregate")
        
        # Extract original query from voting result metadata
        query = voting_result.metadata.get("query", "")
        if not query:
            # Fallback: try to extract from first trajectory's response
            if trajectories:
                query = trajectories[0].response[:200] + "..." if len(trajectories[0].response) > 200 else trajectories[0].response
        
        # Extract three tasks
        task1 = self._extract_data_analysis(trajectories)
        task2 = self._extract_root_cause_analysis(trajectories)
        task3 = self._extract_root_cause_identification(
            trajectories,
            voting_result.ground_truth,
        )
        
        # Build metadata
        metadata = {
            "num_trajectories": len(trajectories),
            "strategies": list(set(t.strategy for t in trajectories)),
            "agents": [t.agent_name for t in trajectories],
            "majority_verdict": voting_result.majority_verdict,
            "verdict_counts": voting_result.verdict_counts,
        }
        
        return SFTExample(
            instruction=query,
            task1_data_analysis=task1,
            task2_root_cause_analysis=task2,
            task3_root_cause_identification=task3,
            ground_truth=voting_result.ground_truth,
            metadata=metadata,
        )
    
    def aggregate_batch(
        self,
        voting_results: List[VotingResult],
        queries: Optional[List[str]] = None,
    ) -> List[SFTExample]:
        """
        Aggregate a batch of VotingResults into SFT examples.
        
        Args:
            voting_results: List of filtered VotingResult objects
            queries: Optional list of original queries (if not in metadata)
            
        Returns:
            List of SFTExample objects
        """
        examples = []
        
        for i, result in enumerate(voting_results):
            # Add query to metadata if provided
            if queries and i < len(queries):
                result.metadata["query"] = queries[i]
            
            try:
                example = self.aggregate(result)
                examples.append(example)
                
                if self.verbose:
                    print(f"  [Aggregator] Created SFT example {i+1}/{len(voting_results)}")
                    
            except Exception as e:
                if self.verbose:
                    print(f"  [Aggregator] Error aggregating example {i+1}: {e}")
                continue
        
        return examples

