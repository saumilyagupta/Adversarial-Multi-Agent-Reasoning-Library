"""
Adversarial Multi-Agent Reasoning Library

A modular library for structured adversarial agentic reasoning with:
- Multiple independent answer agents with unique prompts
- RAG integration from offline sources (FAISS)
- Structured adversarial critique
- Evaluator synthesis for final verdicts

Example Usage:
    from src.pipeline import AdversarialPipeline
    from src.llm.llm import LLM
    
    llm = LLM(modelName="...", url="...", apiKey="...")
    llm.init_client()
    
    pipeline = AdversarialPipeline(llm=llm)
    pipeline.add_agent("expert", prompt="You are a domain expert...")
    pipeline.add_agent("critic", prompt="You are a skeptical analyst...")
    
    verdict = pipeline.run("Your question here")
    print(verdict.final_answer)
"""

from .schemas import AgentAnswer, Critique, CritiquePacket, Verdict
from .agents import BaseAgent, AnswerAgent, CriticAgent, EvaluatorAgent
from .pipeline import AdversarialPipeline, ArgumentLayer
from .RAG import FAISSStore, DocumentLoader, TextChunker, Embedder
from .llm.llm import LLM

__version__ = "0.1.0"

__all__ = [
    # Schemas
    "AgentAnswer",
    "Critique", 
    "CritiquePacket",
    "Verdict",
    # Agents
    "BaseAgent",
    "AnswerAgent",
    "CriticAgent",
    "EvaluatorAgent",
    # Pipeline
    "AdversarialPipeline",
    "ArgumentLayer",
    # RAG
    "FAISSStore",
    "DocumentLoader",
    "TextChunker",
    "Embedder",
    # LLM
    "LLM",
]


