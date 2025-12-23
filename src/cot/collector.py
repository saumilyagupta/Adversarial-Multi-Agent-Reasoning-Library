"""COTCollector - captures pipeline execution data for COT generation."""

from datetime import datetime
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field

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


@dataclass
class COTRecord:
    """A single COT record capturing full deliberation."""
    id: str
    query: str
    timestamp: str
    agents: List[Dict[str, Any]] = field(default_factory=list)
    critiques: List[Dict[str, Any]] = field(default_factory=list)
    judge_verdict: Optional[Dict[str, Any]] = None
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
    
    def run(
        self,
        agents: List,
        query: str,
        argument_instruction: str,
        judge,
        verbose: bool = False,
    ) -> InferenceResults:
        """
        Run the full pipeline and collect data.
        
        Args:
            agents: List of Agent objects
            query: User query
            argument_instruction: Instructions for argumentation phase
            judge: Judge Agent object
            verbose: Print progress
            
        Returns:
            Final judge results
        """
        # Start collection
        self.start_collection(query)
        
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
            
            final_results = infer([judge], argument, verbose=verbose)
            self.add_judge_verdict(final_results)
            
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
    
    def clear(self) -> None:
        """Clear all records."""
        self._records = []
        self._current_record = None
    
    def __len__(self) -> int:
        return len(self._records)

