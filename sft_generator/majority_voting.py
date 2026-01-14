"""
Majority Voting and Filtering for SFT Data Generation.

Implements the filter σ(τ_i) = c_i from Fig. 3 of the TeleLogs paper.
Only keeps trajectories where the predicted verdict matches ground truth.
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import Counter

from .multi_agent import AgentTrajectory, MultiAgentResult


@dataclass
class VotingResult:
    """Result from majority voting and filtering."""
    original_trajectories: List[AgentTrajectory]
    correct_trajectories: List[AgentTrajectory]
    incorrect_trajectories: List[AgentTrajectory]
    majority_verdict: Optional[str]
    verdict_counts: Dict[str, int]
    is_correct: bool
    ground_truth: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VotingStats:
    """Statistics from voting process."""
    total_samples: int = 0
    total_trajectories: int = 0
    correct_trajectories: int = 0
    incorrect_trajectories: int = 0
    filtered_samples: int = 0  # Samples with at least one correct trajectory
    rejected_samples: int = 0  # Samples with no correct trajectories
    accuracy: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "total_samples": self.total_samples,
            "total_trajectories": self.total_trajectories,
            "correct_trajectories": self.correct_trajectories,
            "incorrect_trajectories": self.incorrect_trajectories,
            "filtered_samples": self.filtered_samples,
            "rejected_samples": self.rejected_samples,
            "accuracy": self.accuracy,
            "accuracy_pct": f"{self.accuracy * 100:.2f}%" if self.accuracy > 0 else "N/A",
        }


class MajorityVoting:
    """
    Majority voting and filtering based on ground truth.
    
    Implements σ(τ_i) = c_i filter from the paper:
    - Extract verdict from each trajectory
    - Compare against ground truth c_i
    - Only keep trajectories where prediction matches ground truth
    - Track statistics for quality control
    """
    
    def __init__(
        self,
        min_correct_trajectories: int = 1,
        verbose: bool = False,
    ):
        """
        Initialize majority voting.
        
        Args:
            min_correct_trajectories: Minimum number of correct trajectories
                                     required to keep a sample (default: 1)
            verbose: Print detailed progress
        """
        self.min_correct_trajectories = min_correct_trajectories
        self.verbose = verbose
        self.stats = VotingStats()
    
    def _extract_verdict(self, trajectory: AgentTrajectory) -> Optional[str]:
        """
        Extract verdict from a trajectory.
        
        Args:
            trajectory: Agent trajectory
            
        Returns:
            Verdict string (e.g., "C3") or None
        """
        # Verdict already extracted in multi_agent.py
        return trajectory.verdict
    
    def _is_correct(
        self,
        predicted: Optional[str],
        ground_truth: List[str],
    ) -> bool:
        """
        Check if predicted verdict matches ground truth.
        
        Args:
            predicted: Predicted root cause (e.g., "C3")
            ground_truth: List of correct root causes (e.g., ["C3"])
            
        Returns:
            True if predicted is in ground_truth
        """
        if not predicted or not ground_truth:
            return False
        
        return predicted in ground_truth
    
    def vote(
        self,
        result: MultiAgentResult,
    ) -> VotingResult:
        """
        Perform majority voting and filtering on agent trajectories.
        
        Args:
            result: MultiAgentResult with trajectories
            
        Returns:
            VotingResult with filtered trajectories
        """
        ground_truth = result.ground_truth
        trajectories = result.trajectories
        
        # Separate correct and incorrect trajectories
        correct_trajectories = []
        incorrect_trajectories = []
        
        for traj in trajectories:
            verdict = self._extract_verdict(traj)
            is_correct = self._is_correct(verdict, ground_truth)
            
            if is_correct:
                correct_trajectories.append(traj)
            else:
                incorrect_trajectories.append(traj)
        
        # Count verdicts
        verdict_counts = Counter()
        for traj in trajectories:
            if traj.verdict:
                verdict_counts[traj.verdict] += 1
        
        # Determine majority verdict
        majority_verdict = None
        if verdict_counts:
            majority_verdict = verdict_counts.most_common(1)[0][0]
        
        # Check if majority verdict is correct
        is_majority_correct = self._is_correct(majority_verdict, ground_truth)
        
        # Build metadata (preserve existing metadata from result)
        metadata = result.metadata.copy() if hasattr(result, 'metadata') else {}
        metadata.update({
            "num_trajectories": len(trajectories),
            "num_correct": len(correct_trajectories),
            "num_incorrect": len(incorrect_trajectories),
            "verdict_distribution": dict(verdict_counts),
            "majority_verdict": majority_verdict,
            "majority_is_correct": is_majority_correct,
        })
        
        voting_result = VotingResult(
            original_trajectories=trajectories,
            correct_trajectories=correct_trajectories,
            incorrect_trajectories=incorrect_trajectories,
            majority_verdict=majority_verdict,
            verdict_counts=dict(verdict_counts),
            is_correct=is_majority_correct,
            ground_truth=ground_truth,
            metadata=metadata,
        )
        
        # Update statistics
        self.stats.total_trajectories += len(trajectories)
        self.stats.correct_trajectories += len(correct_trajectories)
        self.stats.incorrect_trajectories += len(incorrect_trajectories)
        
        if self.verbose:
            print(f"  [Voting] {len(correct_trajectories)}/{len(trajectories)} correct, "
                  f"majority: {majority_verdict or 'None'} (ground truth: {ground_truth})")
        
        return voting_result
    
    def filter(
        self,
        voting_result: VotingResult,
    ) -> Optional[VotingResult]:
        """
        Filter voting result based on minimum correct trajectories.
        
        Args:
            voting_result: VotingResult to filter
            
        Returns:
            Filtered VotingResult if meets criteria, None otherwise
        """
        num_correct = len(voting_result.correct_trajectories)
        
        if num_correct >= self.min_correct_trajectories:
            self.stats.filtered_samples += 1
            return voting_result
        else:
            self.stats.rejected_samples += 1
            if self.verbose:
                print(f"  [Voting] Rejected: only {num_correct} correct trajectories "
                      f"(required: {self.min_correct_trajectories})")
            return None
    
    def process(
        self,
        result: MultiAgentResult,
    ) -> Optional[VotingResult]:
        """
        Process a MultiAgentResult: vote and filter.
        
        Args:
            result: MultiAgentResult with trajectories
            
        Returns:
            Filtered VotingResult if passes filter, None otherwise
        """
        # Vote
        voting_result = self.vote(result)
        
        # Filter
        filtered = self.filter(voting_result)
        
        return filtered
    
    def process_batch(
        self,
        results: List[MultiAgentResult],
    ) -> List[VotingResult]:
        """
        Process a batch of MultiAgentResults.
        
        Args:
            results: List of MultiAgentResult objects
            
        Returns:
            List of filtered VotingResult objects
        """
        filtered_results = []
        
        self.stats.total_samples = len(results)
        
        for i, result in enumerate(results):
            if self.verbose:
                print(f"\n[Voting] Processing sample {i+1}/{len(results)}")
            
            filtered = self.process(result)
            if filtered:
                filtered_results.append(filtered)
        
        # Calculate final accuracy
        if self.stats.total_trajectories > 0:
            self.stats.accuracy = (
                self.stats.correct_trajectories / self.stats.total_trajectories
            )
        
        return filtered_results
    
    def get_stats(self) -> VotingStats:
        """Get voting statistics."""
        return self.stats
    
    def reset_stats(self) -> None:
        """Reset statistics."""
        self.stats = VotingStats()
    
    def print_stats(self) -> None:
        """Print voting statistics."""
        stats_dict = self.stats.to_dict()
        
        print("\n" + "="*70)
        print("Majority Voting Statistics")
        print("="*70)
        print(f"Total samples processed: {stats_dict['total_samples']}")
        print(f"Total trajectories: {stats_dict['total_trajectories']}")
        print(f"Correct trajectories: {stats_dict['correct_trajectories']}")
        print(f"Incorrect trajectories: {stats_dict['incorrect_trajectories']}")
        print(f"Filtered samples (kept): {stats_dict['filtered_samples']}")
        print(f"Rejected samples: {stats_dict['rejected_samples']}")
        print(f"Trajectory accuracy: {stats_dict['accuracy_pct']}")
        print("="*70)

