"""COTCollector - captures pipeline execution data for COT generation."""

from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple, Callable
from dataclasses import dataclass, field
import re

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.inference import infer, InferenceResults
from core.argument import Argument, ArgumentResult
from cot.utils import (
    generate_id,
    get_timestamp,
    calculate_duration_ms,
    format_confidence,
)


def extract_verdict_from_text(text: str) -> Optional[str]:
    """
    Extract root cause verdict (C1-C8) from response text.
    
    Args:
        text: Response text to parse
        
    Returns:
        Root cause label like "C3" or None
    """
    if not text:
        return None
    
    # Try boxed format: \boxed{C3}
    boxed = re.search(r'\\boxed\{[Cc]([1-8])\}', text)
    if boxed:
        return f"C{boxed.group(1)}"
    
    # Try JSON format: "final_verdict": "C3"
    json_verdict = re.search(r'"final_verdict"\s*:\s*"[Cc]([1-8])"', text)
    if json_verdict:
        return f"C{json_verdict.group(1)}"
    
    # Try simple format at end
    simple = re.search(r'\b[Cc]([1-8])\b', text)
    if simple:
        return f"C{simple.group(1)}"
    
    return None


def validate_prediction(predicted: Optional[str], ground_truth: List[str]) -> Tuple[bool, str]:
    """
    Validate predicted verdict against ground truth.
    
    Args:
        predicted: Predicted root cause
        ground_truth: List of correct root causes
        
    Returns:
        Tuple of (is_correct, validation_message)
    """
    if not predicted:
        return False, "No verdict extracted"
    if not ground_truth:
        return False, "No ground truth available"
    
    is_correct = predicted in ground_truth
    if is_correct:
        return True, f"CORRECT: {predicted} in {ground_truth}"
    else:
        return False, f"INCORRECT: {predicted} not in {ground_truth}"


@dataclass
class COTRecord:
    """A single COT record capturing full deliberation with ground truth validation."""
    id: str
    query: str
    timestamp: str
    agents: List[Dict[str, Any]] = field(default_factory=list)
    critiques: List[Dict[str, Any]] = field(default_factory=list)
    judge_verdict: Optional[Dict[str, Any]] = None
    ground_truth: List[str] = field(default_factory=list)  # Ground truth root causes e.g. ["C3"]
    predicted_verdict: Optional[str] = None  # Extracted verdict e.g. "C3"
    is_correct: Optional[bool] = None  # Whether prediction matches ground truth
    validation_message: str = ""  # Validation details
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "query": self.query,
            "timestamp": self.timestamp,
            "agents": self.agents,
            "critiques": self.critiques,
            "judge_verdict": self.judge_verdict,
            "ground_truth": self.ground_truth,
            "predicted_verdict": self.predicted_verdict,
            "is_correct": self.is_correct,
            "validation_message": self.validation_message,
            "metadata": self.metadata,
        }


class COTCollector:
    """
    Collects data from the adversarial pipeline for COT generation.
    
    Wraps pipeline execution and captures all intermediate results.
    
    Example:
        collector = COTCollector()
        result = collector.run(AGENTS, query, ARGUMENT_INSTRUCTION, JUDGE)
        records = collector.get_records()
    """
    
    def __init__(self, model_name: str = "unknown"):
        """
        Initialize the collector.
        
        Args:
            model_name: Name of the LLM model being used
        """
        self.model_name = model_name
        self._records: List[COTRecord] = []
        self._current_record: Optional[COTRecord] = None
    
    def start_collection(self, query: str) -> str:
        """
        Start collecting data for a new query.
        
        Args:
            query: The user's query
            
        Returns:
            Record ID
        """
        record_id = generate_id()
        self._current_record = COTRecord(
            id=record_id,
            query=query,
            timestamp=get_timestamp(),
            metadata={
                "model": self.model_name,
                "start_time": datetime.now().isoformat(),
            }
        )
        return record_id
    
    def add_agent_results(self, results: InferenceResults) -> None:
        """
        Add agent answer results.
        
        Args:
            results: InferenceResults from the first phase
        """
        if not self._current_record:
            raise ValueError("Must call start_collection() first")
        
        for result in results.results:
            self._current_record.agents.append({
                "name": result.agent,
                "agenttype": result.agenttype,
                "answer": result.answer,
                "confidence": format_confidence(result.confidence),
                "reasoning": result.reasoning,
                "sources": result.sources,
            })
    
    def add_critiques(self, argument_result: ArgumentResult) -> None:
        """
        Add critique/argument results.
        
        Args:
            argument_result: ArgumentResult from argumentation phase
        """
        if not self._current_record:
            raise ValueError("Must call start_collection() first")
        
        for arg in argument_result.arguments:
            self._current_record.critiques.append({
                "critic": arg.critic_agent,
                "target": arg.target_agent,
                "critique": arg.critique,
                "reasoning": arg.reasoning,
                "severity": arg.severity,
            })
    
    def add_judge_verdict(self, judge_results: InferenceResults) -> None:
        """
        Add judge verdict.
        
        Args:
            judge_results: InferenceResults from judge (should have 1 result)
        """
        if not self._current_record:
            raise ValueError("Must call start_collection() first")
        
        if not judge_results.results:
            return
        
        verdict = judge_results.results[0]
        self._current_record.judge_verdict = {
            "answer": verdict.answer,
            "confidence": format_confidence(verdict.confidence),
            "reasoning": verdict.reasoning,
            "agent": verdict.agent,
        }
    
    def finish_collection(self) -> COTRecord:
        """
        Finish collecting and save the record.
        
        Returns:
            The completed COTRecord
        """
        if not self._current_record:
            raise ValueError("No collection in progress")
        
        # Add end time and duration
        end_time = datetime.now()
        start_time = datetime.fromisoformat(
            self._current_record.metadata["start_time"]
        )
        duration_ms = calculate_duration_ms(start_time, end_time)
        
        self._current_record.metadata["end_time"] = end_time.isoformat()
        self._current_record.metadata["duration_ms"] = duration_ms
        self._current_record.metadata["num_agents"] = len(self._current_record.agents)
        self._current_record.metadata["num_critiques"] = len(self._current_record.critiques)
        
        # Save record
        record = self._current_record
        self._records.append(record)
        self._current_record = None
        
        return record
    
    def _build_dynamic_prompt_vars(
        self,
        agents: List,
        level_1_results: InferenceResults,
        argument_result: ArgumentResult,
    ) -> Dict[str, Any]:
        """
        Build dynamic prompt variables for the judge based on collected data.
        
        Args:
            agents: List of Agent objects
            level_1_results: Results from phase 1
            argument_result: Results from argumentation phase
            
        Returns:
            Dictionary of variables for dynamic prompt substitution
        """
        # Build agent verdicts summary
        agent_verdicts = []
        for result in level_1_results.results:
            summary = result.answer[:200] + "..." if len(result.answer) > 200 else result.answer
            agent_verdicts.append(f"- {result.agent}: {summary}")
        
        # Build critiques summary
        critiques = []
        for arg in argument_result.arguments[:5]:  # Top 5 critiques
            critique_text = arg.critique[:150] + "..." if len(arg.critique) > 150 else arg.critique
            critiques.append(f"- [{arg.severity.upper()}] {arg.critic_agent} → {arg.target_agent}: {critique_text}")
        
        return {
            "agent_count": len(agents),
            "critique_count": len(argument_result.arguments),
            "agent_names": ", ".join([a.name for a in agents]),
            "agent_verdicts_summary": "\n".join(agent_verdicts) if agent_verdicts else "No verdicts collected",
            "critiques_summary": "\n".join(critiques) if critiques else "No critiques generated",
        }

    def set_ground_truth(self, ground_truth: List[str]) -> None:
        """
        Set ground truth for the current record.
        
        Args:
            ground_truth: List of correct root causes e.g. ["C3"]
        """
        if not self._current_record:
            raise ValueError("Must call start_collection() first")
        self._current_record.ground_truth = ground_truth
    
    def validate_and_store_verdict(self, judge_response: str) -> Tuple[bool, str]:
        """
        Extract verdict from judge response and validate against ground truth.
        
        Args:
            judge_response: The judge's response text
            
        Returns:
            Tuple of (is_correct, validation_message)
        """
        if not self._current_record:
            raise ValueError("Must call start_collection() first")
        
        # Extract verdict
        predicted = extract_verdict_from_text(judge_response)
        self._current_record.predicted_verdict = predicted
        
        # Validate
        is_correct, message = validate_prediction(
            predicted, 
            self._current_record.ground_truth
        )
        self._current_record.is_correct = is_correct
        self._current_record.validation_message = message
        
        return is_correct, message

    def run(
        self,
        agents: List,
        query: str,
        argument_instruction: str,
        judge,
        verbose: bool = False,
        dynamic_prompt_vars: Optional[Dict[str, Any]] = None,
        ground_truth: Optional[List[str]] = None,
    ) -> InferenceResults:
        """
        Run the full pipeline and collect data.
        
        Args:
            agents: List of Agent objects
            query: User query
            argument_instruction: Instructions for argumentation phase
            judge: Judge Agent object
            verbose: Print progress
            dynamic_prompt_vars: Optional custom dynamic prompt variables for judge.
                                 If None and judge has dynamic_prompt enabled, 
                                 vars are auto-generated from collected data.
            ground_truth: Optional list of correct root causes for validation
            
        Returns:
            Final judge results
        """
        # Start collection
        self.start_collection(query)
        
        # Set ground truth if provided
        if ground_truth:
            self.set_ground_truth(ground_truth)
        
        try:
            # Phase 1: Independent answers
            if verbose:
                print("[COT] Phase 1: Collecting agent answers...")
            
            level_1_results = infer(agents, query, verbose=verbose)
            self.add_agent_results(level_1_results)
            
            # Phase 2: Argumentation
            if verbose:
                print("[COT] Phase 2: Collecting critiques...")
            
            argument = Argument(
                argument_instruction,
                agents,
                level_1_results,
                verbose=verbose
            )
            argument_result = argument.get_result()
            self.add_critiques(argument_result)
            
            # Phase 3: Judge verdict
            if verbose:
                print("[COT] Phase 3: Collecting judge verdict...")
            
            # Build dynamic prompt vars if judge supports it and none provided
            judge_dynamic_vars = dynamic_prompt_vars
            if judge_dynamic_vars is None and hasattr(judge, 'has_dynamic_prompt') and judge.has_dynamic_prompt:
                judge_dynamic_vars = self._build_dynamic_prompt_vars(
                    agents, level_1_results, argument_result
                )
                if verbose:
                    print("[COT] Auto-generated dynamic prompt variables for judge")
            
            final_results = infer([judge], argument, verbose=verbose, dynamic_prompt_vars=judge_dynamic_vars)
            self.add_judge_verdict(final_results)
            
            # Validate verdict if ground truth was provided
            if ground_truth and final_results.results:
                judge_answer = final_results.results[0].answer
                is_correct, msg = self.validate_and_store_verdict(judge_answer)
                if verbose:
                    status = "✓" if is_correct else "✗"
                    print(f"[COT] Validation: {status} {msg}")
            
            # Finish collection
            self.finish_collection()
            
            if verbose:
                print(f"[COT] Collection complete. Record ID: {self._records[-1].id}")
            
            return final_results
            
        except Exception as e:
            # Add error to metadata
            if self._current_record:
                self._current_record.metadata["error"] = str(e)
                self.finish_collection()
            raise
    
    def get_records(self) -> List[COTRecord]:
        """Get all collected records."""
        return self._records.copy()
    
    def get_last_record(self) -> Optional[COTRecord]:
        """Get the most recent record."""
        return self._records[-1] if self._records else None
    
    def get_correct_records(self) -> List[COTRecord]:
        """Get only records where the verdict was correct."""
        return [r for r in self._records if r.is_correct is True]
    
    def get_incorrect_records(self) -> List[COTRecord]:
        """Get only records where the verdict was incorrect."""
        return [r for r in self._records if r.is_correct is False]
    
    def get_accuracy_stats(self) -> Dict[str, Any]:
        """
        Get accuracy statistics for all records with ground truth.
        
        Returns:
            Dictionary with accuracy metrics
        """
        validated = [r for r in self._records if r.is_correct is not None]
        if not validated:
            return {"total": 0, "validated": 0, "correct": 0, "accuracy": 0.0}
        
        correct = sum(1 for r in validated if r.is_correct)
        
        return {
            "total": len(self._records),
            "validated": len(validated),
            "correct": correct,
            "incorrect": len(validated) - correct,
            "accuracy": correct / len(validated) if validated else 0.0,
            "accuracy_pct": f"{100 * correct / len(validated):.2f}%" if validated else "N/A",
        }
    
    def clear(self) -> None:
        """Clear all records."""
        self._records = []
        self._current_record = None
    
    def __len__(self) -> int:
        return len(self._records)


