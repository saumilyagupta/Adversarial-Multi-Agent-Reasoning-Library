"""Pipeline module for orchestrating the adversarial multi-agent reasoning."""

from .argument_layer import ArgumentLayer
from .orchestrator import AdversarialPipeline

__all__ = [
    "ArgumentLayer",
    "AdversarialPipeline",
]


