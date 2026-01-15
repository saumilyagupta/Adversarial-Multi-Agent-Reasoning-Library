"""
COT (Chain-of-Thought) Data Generation Module

Captures multi-agent deliberation process to create rich training data.

Example:
    from src.cot import COTCollector, COTExporter
    
    collector = COTCollector(model_name="Qwen/Qwen2.5-7B-Instruct")
    result = collector.run(AGENTS, query, ARGUMENT_INSTRUCTION, JUDGE)
    
    COTExporter.export_all(
        collector.get_records(),
        output_dir="./cot_data/",
        formats=["jsonl", "json", "parquet"]
    )
"""

from .collector import COTCollector, COTRecord
from .formatter import (
    COTFormatter,
    FullTraceRecord,
    ReasoningChainRecord,
    TrainingExample,
)
from .exporter import COTExporter
from .utils import (
    generate_id,
    get_timestamp,
    sanitize_for_json,
    format_confidence,
)

__all__ = [
    # Collector
    "COTCollector",
    "COTRecord",
    # Formatter
    "COTFormatter",
    "FullTraceRecord",
    "ReasoningChainRecord",
    "TrainingExample",
    # Exporter
    "COTExporter",
    # Utils
    "generate_id",
    "get_timestamp",
    "sanitize_for_json",
    "format_confidence",
]


