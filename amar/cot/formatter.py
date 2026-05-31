"""COTFormatter - formats COT data into different structures."""

from typing import Dict, Any, List
from dataclasses import dataclass

from .collector import COTRecord


@dataclass
class FullTraceRecord:
    """Full trace structure with complete deliberation."""
    id: str
    query: str
    agents: List[Dict[str, Any]]
    critiques: List[Dict[str, Any]]
    judge_verdict: Dict[str, Any]
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "query": self.query,
            "agents": self.agents,
            "critiques": self.critiques,
            "judge_verdict": self.judge_verdict,
            "metadata": self.metadata,
        }


@dataclass
class ReasoningChainRecord:
    """Collapsed reasoning chain for COT fine-tuning."""
    id: str
    query: str
    chain_of_thought: str
    answer: str
    confidence: float
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "query": self.query,
            "chain_of_thought": self.chain_of_thought,
            "answer": self.answer,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }


@dataclass
class TrainingExample:
    """Training example format for fine-tuning."""
    id: str
    instruction: str
    input: str
    output: str
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "instruction": self.instruction,
            "input": self.input,
            "output": self.output,
            "metadata": self.metadata,
        }


class COTFormatter:
    """
    Formats COT records into different structures.
    
    Supports:
    - Full trace (complete deliberation)
    - Reasoning chain (collapsed COT)
    - Training examples (for fine-tuning)
    """
    
    @staticmethod
    def to_full_trace(record: COTRecord) -> FullTraceRecord:
        """
        Convert to full trace structure.
        
        Args:
            record: COTRecord to convert
            
        Returns:
            FullTraceRecord
        """
        return FullTraceRecord(
            id=record.id,
            query=record.query,
            agents=record.agents,
            critiques=record.critiques,
            judge_verdict=record.judge_verdict or {},
            metadata=record.metadata,
        )
    
    @staticmethod
    def to_reasoning_chain(record: COTRecord) -> ReasoningChainRecord:
        """
        Convert to collapsed reasoning chain format.
        
        Args:
            record: COTRecord to convert
            
        Returns:
            ReasoningChainRecord with synthesized COT
        """
        # Build chain of thought narrative
        cot_parts = []
        
        # Add agent perspectives
        cot_parts.append("## Agent Perspectives:")
        for i, agent in enumerate(record.agents, 1):
            agent_name = agent.get("name", f"Agent {i}")
            agent_type = agent.get("agenttype", "default")
            answer = agent.get("answer", "")
            confidence = agent.get("confidence", 0.5)
            reasoning = agent.get("reasoning", "")
            
            cot_parts.append(
                f"\n{agent_name} ({agent_type}, confidence: {confidence:.1%}) "
                f"provided this perspective: {answer}"
            )
            if reasoning:
                cot_parts.append(f"Their reasoning was: {reasoning}")
        
        # Add critiques
        if record.critiques:
            cot_parts.append("\n## Critical Analysis:")
            for critique in record.critiques:
                critic = critique.get("critic", "unknown")
                target = critique.get("target", "unknown")
                critique_text = critique.get("critique", "")
                severity = critique.get("severity", "medium")
                
                cot_parts.append(
                    f"\n{critic} critiqued {target}'s answer [{severity.upper()}]: "
                    f"{critique_text}"
                )
        
        # Add synthesis
        if record.judge_verdict:
            cot_parts.append("\n## Final Synthesis:")
            judge_reasoning = record.judge_verdict.get("reasoning", "")
            if judge_reasoning:
                cot_parts.append(judge_reasoning)
            else:
                cot_parts.append(
                    "After considering all perspectives and critiques, "
                    "the following conclusion was reached."
                )
        
        chain_of_thought = "\n".join(cot_parts)
        
        # Get final answer
        answer = ""
        confidence = 0.5
        if record.judge_verdict:
            answer = record.judge_verdict.get("answer", "")
            confidence = record.judge_verdict.get("confidence", 0.5)
        elif record.agents:
            # Fallback to best agent answer
            best_agent = max(
                record.agents,
                key=lambda a: a.get("confidence", 0.0)
            )
            answer = best_agent.get("answer", "")
            confidence = best_agent.get("confidence", 0.5)
        
        return ReasoningChainRecord(
            id=record.id,
            query=record.query,
            chain_of_thought=chain_of_thought,
            answer=answer,
            confidence=confidence,
            metadata={
                **record.metadata,
                "num_agents": len(record.agents),
                "num_critiques": len(record.critiques),
            }
        )
    
    @staticmethod
    def to_training_example(
        record: COTRecord,
        instruction_template: str = "Answer the following question with detailed reasoning.",
    ) -> TrainingExample:
        """
        Convert to training example format.
        
        Args:
            record: COTRecord to convert
            instruction_template: Template for instruction field
            
        Returns:
            TrainingExample ready for fine-tuning
        """
        # Get reasoning chain
        reasoning_chain = COTFormatter.to_reasoning_chain(record)
        
        # Build instruction
        instruction = f"{instruction_template}\n\nUse the following reasoning process:\n{reasoning_chain.chain_of_thought}"
        
        # Input is the query
        input_text = record.query
        
        # Output combines reasoning and answer
        output_parts = [
            "## Reasoning Process",
            reasoning_chain.chain_of_thought,
            "\n## Final Answer",
            reasoning_chain.answer,
        ]
        output_text = "\n".join(output_parts)
        
        return TrainingExample(
            id=record.id,
            instruction=instruction,
            input=input_text,
            output=output_text,
            metadata={
                **record.metadata,
                "confidence": reasoning_chain.confidence,
            }
        )
    
    @staticmethod
    def format_all(record: COTRecord) -> Dict[str, Any]:
        """
        Format record in all available structures.
        
        Args:
            record: COTRecord to format
            
        Returns:
            Dict with all format variants
        """
        return {
            "full_trace": COTFormatter.to_full_trace(record).to_dict(),
            "reasoning_chain": COTFormatter.to_reasoning_chain(record).to_dict(),
            "training_example": COTFormatter.to_training_example(record).to_dict(),
        }


