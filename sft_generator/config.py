"""
Configuration for SFT Data Generation Pipeline.

Contains LLM parameters, agent configurations, and output settings.
"""

import os
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

# =============================================================================
# LLM CONFIGURATION
# =============================================================================

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
BASE_URL = "http://127.0.0.1:8010/v1"

LLM_PARAMS = {
    "modelName": MODEL_NAME,
    "url": BASE_URL,
    "apiKey": "EMPTY"
}

# =============================================================================
# ROOT CAUSES REFERENCE
# =============================================================================

ROOT_CAUSES = {
    "C1": "The serving cell's downtilt angle is too large, causing weak coverage at the far end.",
    "C2": "The serving cell's coverage distance exceeds 1km, resulting in over-shooting.",
    "C3": "A neighboring cell provides higher throughput.",
    "C4": "Non-colocated co-frequency neighboring cells cause severe overlapping coverage.",
    "C5": "Frequent handovers degrade performance.",
    "C6": "Neighbor cell and serving cell have the same PCI mod 30, leading to interference.",
    "C7": "Test vehicle speed exceeds 40km/h, impacting user throughput.",
    "C8": "Average scheduled RBs are below 160, affecting throughput.",
}

# Root cause categories by domain
COVERAGE_CAUSES = ["C1", "C2"]
INTERFERENCE_CAUSES = ["C4", "C6"]
MOBILITY_CAUSES = ["C5", "C7"]
SCHEDULING_CAUSES = ["C3", "C8"]

# =============================================================================
# AGENT KNOWLEDGE SOURCES
# =============================================================================

TELELOG_BASE_PATH = "Telelog"

AGENT_KNOWLEDGE = {
    "coverage_expert": {
        "folder": "Agent1",
        "causes": COVERAGE_CAUSES,
        "domain": "5G Radio Coverage and Antenna Engineering",
    },
    "interference_expert": {
        "folder": "Agent2",
        "causes": INTERFERENCE_CAUSES,
        "domain": "5G RF Interference and PCI Planning",
    },
    "mobility_expert": {
        "folder": "Agent3",
        "causes": MOBILITY_CAUSES,
        "domain": "5G Mobility, Handover, and RRC Performance",
    },
    "scheduling_expert": {
        "folder": "Agent4",
        "causes": SCHEDULING_CAUSES,
        "domain": "5G MAC Layer Scheduling and Capacity Optimization",
    },
}

# =============================================================================
# DATA THRESHOLDS (from TeleLogs domain knowledge)
# =============================================================================

THRESHOLDS = {
    "downtilt_default": 255,  # Default electronic downtilt = 6 degrees
    "downtilt_degrees": 6,
    "coverage_distance_km": 1.0,
    "speed_threshold_kmh": 40,
    "rb_threshold": 160,
    "pci_mod": 30,
}

# Beam scenario to vertical beamwidth mapping
BEAM_SCENARIO_BEAMWIDTH = {
    "DEFAULT": 6,
    "SCENARIO_1": 6,
    "SCENARIO_2": 6,
    "SCENARIO_3": 6,
    "SCENARIO_4": 6,
    "SCENARIO_5": 6,
    "SCENARIO_6": 12,
    "SCENARIO_7": 12,
    "SCENARIO_8": 12,
    "SCENARIO_9": 12,
    "SCENARIO_10": 12,
    "SCENARIO_11": 12,
    # SCENARIO_12+ = 25 degrees
}

def get_beamwidth(scenario: str) -> int:
    """Get vertical beamwidth for a beam scenario."""
    if scenario in BEAM_SCENARIO_BEAMWIDTH:
        return BEAM_SCENARIO_BEAMWIDTH[scenario]
    # SCENARIO_12 or above
    try:
        num = int(scenario.replace("SCENARIO_", ""))
        if num >= 12:
            return 25
    except (ValueError, AttributeError):
        pass
    return 6  # Default


# =============================================================================
# SFT CONFIGURATION
# =============================================================================

@dataclass
class SFTConfig:
    """Configuration for SFT data generation."""
    
    # Data source
    dataset_path: str = "telelogs_data"
    split: str = "train"
    limit: Optional[int] = None
    
    # Output
    output_dir: str = "sft_data"
    export_hf: bool = True
    export_jsonl: bool = True
    
    # Generation
    model_name: str = MODEL_NAME
    llm_params: Dict[str, Any] = field(default_factory=lambda: LLM_PARAMS.copy())
    
    # Majority voting
    min_correct_trajectories: int = 1  # Minimum correct trajectories to keep sample
    
    # Verbosity
    verbose: bool = False
    
    def __post_init__(self):
        """Create output directory if needed."""
        os.makedirs(self.output_dir, exist_ok=True)


# =============================================================================
# OUTPUT FORMAT TEMPLATES
# =============================================================================

# 3-Task format structure
TASK_FORMAT = {
    "task1": {
        "name": "Data Analysis",
        "description": "Extract and summarize key metrics from the telemetry data",
    },
    "task2": {
        "name": "Root Cause Analysis", 
        "description": "Analyze each potential root cause against the data",
    },
    "task3": {
        "name": "Root Cause Identification",
        "description": "Identify the final root cause with justification",
    },
}





