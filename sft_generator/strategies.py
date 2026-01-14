"""
Prompting Strategies for SFT Data Generation.

Two strategies based on the TeleLogs paper:
1. Contradiction Strategy: Find evidence that contradicts each potential root cause
2. Elimination Strategy: Systematically eliminate causes one by one

Reference: Fig. 3 - SFT Data generation pipeline (Proceed by contradiction / Proceed by elimination)
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any
from .config import ROOT_CAUSES, THRESHOLDS


class PromptingStrategy(ABC):
    """Base class for prompting strategies."""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Strategy name."""
        pass
    
    @abstractmethod
    def get_strategy_instruction(self) -> str:
        """Get the strategy-specific instruction to prepend to agent prompts."""
        pass
    
    @abstractmethod
    def format_reasoning_template(self) -> str:
        """Get the reasoning output template for this strategy."""
        pass


class ContradictionStrategy(PromptingStrategy):
    """
    Contradiction Strategy: Rule out causes by finding contradicting evidence.
    
    Agents using this strategy:
    - For each potential root cause, find evidence that CONTRADICTS it
    - The cause with the LEAST contradicting evidence is likely correct
    - Focus on what DOESN'T match rather than what does
    """
    
    @property
    def name(self) -> str:
        return "contradiction"
    
    def get_strategy_instruction(self) -> str:
        """Get contradiction strategy instruction."""
        return f"""
## Reasoning Strategy: PROCEED BY CONTRADICTION

Your task is to find evidence that CONTRADICTS each potential root cause.
For each cause, identify data points or conditions that are INCONSISTENT with that hypothesis.

The root cause with the LEAST contradicting evidence is most likely the correct answer.

### Analysis Approach:
1. For each root cause C1-C8, actively search for evidence that would DISPROVE it
2. Document specific data points that contradict each hypothesis
3. Count and assess the strength of contradicting evidence for each cause
4. Select the cause that has the fewest and weakest contradictions

### Root Causes to Evaluate:
{self._format_causes()}

### Domain Thresholds for Contradiction Detection:
- Downtilt: Default value 255 = 6 degrees. If downtilt is normal but issue persists → contradicts C1
- Coverage distance: If distance < 1km → contradicts C2
- Speed: If speed ≤ {THRESHOLDS['speed_threshold_kmh']} km/h → contradicts C7
- RBs: If average RBs ≥ {THRESHOLDS['rb_threshold']} → contradicts C8
- PCI mod 30: If (Serving_PCI mod 30) ≠ (Neighbor_PCI mod 30) → contradicts C6
- Handover frequency: If few/no PCI changes → contradicts C5
- SINR vs RSRP: If both SINR and RSRP are healthy → contradicts C4
- Neighbor throughput: If no neighbor provides better conditions → contradicts C3
"""
    
    def _format_causes(self) -> str:
        """Format root causes for prompt."""
        lines = []
        for code, desc in ROOT_CAUSES.items():
            lines.append(f"- {code}: {desc}")
        return "\n".join(lines)
    
    def format_reasoning_template(self) -> str:
        """Get reasoning output template."""
        return """
Your output MUST follow this JSON structure:
{
  "strategy": "contradiction",
  "contradiction_analysis": {
    "C1": {"contradicting_evidence": ["evidence 1", "evidence 2"], "contradiction_strength": "strong/medium/weak/none"},
    "C2": {"contradicting_evidence": [...], "contradiction_strength": "..."},
    "C3": {"contradicting_evidence": [...], "contradiction_strength": "..."},
    "C4": {"contradicting_evidence": [...], "contradiction_strength": "..."},
    "C5": {"contradicting_evidence": [...], "contradiction_strength": "..."},
    "C6": {"contradicting_evidence": [...], "contradiction_strength": "..."},
    "C7": {"contradicting_evidence": [...], "contradiction_strength": "..."},
    "C8": {"contradicting_evidence": [...], "contradiction_strength": "..."}
  },
  "reasoning_chain": [
    "Step 1: [Data extraction and key observations]",
    "Step 2: [Contradiction analysis for coverage causes C1, C2]",
    "Step 3: [Contradiction analysis for interference causes C4, C6]",
    "Step 4: [Contradiction analysis for mobility causes C5, C7]",
    "Step 5: [Contradiction analysis for scheduling causes C3, C8]",
    "Step 6: [Identify cause with least contradictions]"
  ],
  "final_verdict": "C<number>",
  "verdict_justification": "Why this cause has the least contradicting evidence",
  "confidence": 0.0-1.0
}
"""


class EliminationStrategy(PromptingStrategy):
    """
    Elimination Strategy: Systematically eliminate causes one by one.
    
    Agents using this strategy:
    - Check each cause against specific thresholds and conditions
    - Eliminate causes that don't match the observed data
    - Use a systematic checklist approach
    """
    
    @property
    def name(self) -> str:
        return "elimination"
    
    def get_strategy_instruction(self) -> str:
        """Get elimination strategy instruction."""
        return f"""
## Reasoning Strategy: PROCEED BY ELIMINATION

Your task is to SYSTEMATICALLY ELIMINATE each potential root cause by checking against the data.
Go through each cause one by one and determine if it can be eliminated based on specific criteria.

The remaining cause(s) after elimination represent the most likely root cause.

### Analysis Approach:
1. Extract key metrics from the telemetry data
2. For each root cause C1-C8, check if the data SUPPORTS or ELIMINATES it
3. Apply domain-specific thresholds to make elimination decisions
4. The cause that CANNOT be eliminated is the answer

### Root Causes and Elimination Criteria:
{self._format_elimination_criteria()}

### Elimination Checklist:
□ C1 (Downtilt): Check if downtilt value is abnormal AND RSRP degrades at far end
□ C2 (Overshooting): Check if serving cell distance > 1km from cell location
□ C3 (Better neighbor): Check if neighbor cell has better RSRP/SINR/throughput potential
□ C4 (Overlapping coverage): Check if strong RSRP but weak SINR (interference signature)
□ C5 (Frequent handovers): Count PCI changes - if many, cannot eliminate
□ C6 (PCI collision): Calculate PCI mod 30 for serving and neighbors
□ C7 (High speed): Check if GPS speed > {THRESHOLDS['speed_threshold_kmh']} km/h
□ C8 (Low RBs): Check if average DL RB < {THRESHOLDS['rb_threshold']}
"""
    
    def _format_elimination_criteria(self) -> str:
        """Format elimination criteria for each cause."""
        criteria = {
            "C1": f"ELIMINATE if: Downtilt is at default ({THRESHOLDS['downtilt_default']}={THRESHOLDS['downtilt_degrees']}°) OR RSRP is strong throughout",
            "C2": f"ELIMINATE if: UE distance from serving cell < {THRESHOLDS['coverage_distance_km']} km",
            "C3": "ELIMINATE if: No neighbor cell shows better RSRP/SINR conditions than serving",
            "C4": "ELIMINATE if: SINR correlates well with RSRP (no interference signature)",
            "C5": "ELIMINATE if: Few or no PCI transitions observed in the data",
            "C6": f"ELIMINATE if: (Serving_PCI mod {THRESHOLDS['pci_mod']}) ≠ (Any_Neighbor_PCI mod {THRESHOLDS['pci_mod']})",
            "C7": f"ELIMINATE if: GPS Speed ≤ {THRESHOLDS['speed_threshold_kmh']} km/h for all samples",
            "C8": f"ELIMINATE if: Average DL RBs ≥ {THRESHOLDS['rb_threshold']}",
        }
        
        lines = []
        for code, criterion in criteria.items():
            desc = ROOT_CAUSES[code]
            lines.append(f"- {code}: {desc}")
            lines.append(f"  → {criterion}")
        return "\n".join(lines)
    
    def format_reasoning_template(self) -> str:
        """Get reasoning output template."""
        return """
Your output MUST follow this JSON structure:
{
  "strategy": "elimination",
  "elimination_analysis": {
    "C1": {"eliminated": true/false, "reason": "Why eliminated or kept"},
    "C2": {"eliminated": true/false, "reason": "..."},
    "C3": {"eliminated": true/false, "reason": "..."},
    "C4": {"eliminated": true/false, "reason": "..."},
    "C5": {"eliminated": true/false, "reason": "..."},
    "C6": {"eliminated": true/false, "reason": "..."},
    "C7": {"eliminated": true/false, "reason": "..."},
    "C8": {"eliminated": true/false, "reason": "..."}
  },
  "reasoning_chain": [
    "Step 1: [Extract key metrics - Speed, RSRP, SINR, RBs, PCIs]",
    "Step 2: [Check C7 - Speed threshold]",
    "Step 3: [Check C5 - Handover frequency]",
    "Step 4: [Check C6 - PCI mod 30 collision]",
    "Step 5: [Check C4 - Interference signature]",
    "Step 6: [Check C1, C2 - Coverage geometry]",
    "Step 7: [Check C3, C8 - Scheduling/capacity]",
    "Step 8: [Identify remaining non-eliminated cause]"
  ],
  "remaining_causes": ["C<numbers not eliminated>"],
  "final_verdict": "C<number>",
  "verdict_justification": "Why this cause could not be eliminated",
  "confidence": 0.0-1.0
}
"""


def get_strategy(strategy_name: str) -> PromptingStrategy:
    """
    Get a prompting strategy by name.
    
    Args:
        strategy_name: Either "contradiction" or "elimination"
        
    Returns:
        PromptingStrategy instance
    """
    strategies = {
        "contradiction": ContradictionStrategy(),
        "elimination": EliminationStrategy(),
    }
    
    if strategy_name not in strategies:
        raise ValueError(f"Unknown strategy: {strategy_name}. Use 'contradiction' or 'elimination'")
    
    return strategies[strategy_name]


def get_all_strategies() -> Dict[str, PromptingStrategy]:
    """Get all available strategies."""
    return {
        "contradiction": ContradictionStrategy(),
        "elimination": EliminationStrategy(),
    }





