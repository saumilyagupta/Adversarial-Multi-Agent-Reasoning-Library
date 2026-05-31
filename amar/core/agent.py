"""Simplified Agent class with memory and RAG support."""

import json
from typing import Optional, Union
from pathlib import Path

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from llm.llm import LLM
from RAG.faiss_store import FAISSStore
from RAG.document_loader import DocumentLoader
from RAG.chunker import TextChunker
from core.memory import Memory, SharedMemory


class Agent:
    """
    Simplified agent with prompt, source files, and memory.
    
    Example:
        LLM_PARAMS = {
            "modelName": "Qwen/Qwen2.5-7B-Instruct",
            "url": "http://127.0.0.1:8010/v1",
            "apiKey": "EMPTY"
        }
        
        agent = Agent(
            prompt="You are a helpful assistant...",
            source_files=["docs/report.pdf", "docs/notes.txt"],
            llm_params=LLM_PARAMS,
            memory=True
        )
        
        response = agent.ask("What is in the report?")
    """
    
    _agent_counter = 0
    
    def __init__(
        self,
        prompt: str,
        llm_params: dict,
        source_files: Optional[list[str]] = None,
        memory: bool = False,
        shared_memory: Optional[SharedMemory] = None,
        agenttype: str = "default",
        name: Optional[str] = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        rag_k: int = 5,
        dynamic_prompt: bool = False,
        dynamic_prompt_template: Optional[str] = None,
    ):
        """
        Initialize agent.
        
        Args:
            prompt: System prompt defining the agent's role/perspective
            llm_params: Dict with modelName, url, apiKey for LLM
            source_files: List of file paths for RAG (PDF, TXT, MD)
            memory: Enable conversation memory
            shared_memory: Use a shared memory pool instead of private memory
            agenttype: Agent type ('default', 'judge', 'critic')
            name: Optional name for the agent (auto-generated if not provided)
            chunk_size: Size of text chunks for RAG
            chunk_overlap: Overlap between chunks
            rag_k: Number of RAG results to retrieve
            dynamic_prompt: Enable dynamic prompt template feature
            dynamic_prompt_template: Template string with {placeholder} syntax for runtime substitution
        """
        # Generate agent ID
        Agent._agent_counter += 1
        self.name = name or f"agent_{Agent._agent_counter}"
        self.prompt = prompt
        self.agenttype = agenttype
        self.rag_k = rag_k
        
        # Dynamic prompt configuration
        self._dynamic_prompt_enabled = dynamic_prompt
        self._dynamic_prompt_template = dynamic_prompt_template
        
        # Initialize LLM
        self._llm = LLM(
            modelName=llm_params.get("modelName"),
            url=llm_params.get("url"),
            apiKey=llm_params.get("apiKey", "EMPTY"),
        )
        self._llm.init_client()
        
        # Initialize memory
        self._memory: Optional[Memory] = None
        self._shared_memory: Optional[SharedMemory] = shared_memory
        
        if memory and shared_memory is None:
            self._memory = Memory()
        
        # Initialize RAG if source files provided
        self._rag_store: Optional[FAISSStore] = None
        if source_files:
            self._init_rag(source_files, chunk_size, chunk_overlap)
    
    def _init_rag(
        self,
        source_files: list[str],
        chunk_size: int,
        chunk_overlap: int
    ) -> None:
        """Initialize RAG store from source files."""
        loader = DocumentLoader()
        chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        
        all_chunks = []
        
        for file_path in source_files:
            path = Path(file_path)
            if not path.exists():
                print(f"Warning: File not found: {file_path}")
                continue
            
            try:
                doc = loader.load_file(str(path))
                if doc:
                    chunks = chunker.chunk_text(
                        doc.content,
                        source=doc.source,
                        metadata=doc.metadata
                    )
                    all_chunks.extend(chunks)
            except Exception as e:
                print(f"Warning: Failed to load {file_path}: {e}")
        
        if all_chunks:
            self._rag_store = FAISSStore(store_id=self.name)
            self._rag_store.add_chunks(all_chunks)
            print(f"[{self.name}] Loaded {len(all_chunks)} chunks from {len(source_files)} files")
    
    def _get_memory_context(self) -> str:
        """Get memory context string."""
        if self._shared_memory:
            return self._shared_memory.get_context_string()
        elif self._memory:
            return self._memory.get_context_string()
        return ""
    
    def _get_rag_context(self, query: str) -> tuple[str, list[str]]:
        """Get RAG context for query."""
        if not self._rag_store:
            return "", []
        
        results = self._rag_store.search(query, k=self.rag_k)
        
        if not results:
            return "", []
        
        context_parts = ["## Relevant Context from Documents:"]
        sources = []
        
        for r in results:
            context_parts.append(f"\n---\n{r.content}")
            if r.source and r.source not in sources:
                sources.append(r.source)
        
        return "\n".join(context_parts), sources
    
    def set_dynamic_prompt(self, template: str) -> None:
        """
        Set or update the dynamic prompt template at runtime.
        
        Args:
            template: Template string with {placeholder} syntax
        """
        self._dynamic_prompt_template = template
        self._dynamic_prompt_enabled = True
    
    def format_dynamic_prompt(self, **kwargs) -> str:
        """
        Format the dynamic prompt template with provided variables.
        
        Args:
            **kwargs: Variables to substitute in the template
            
        Returns:
            Formatted dynamic prompt string, or empty string if disabled/no template
        """
        if not self._dynamic_prompt_enabled or not self._dynamic_prompt_template:
            return ""
        
        try:
            return self._dynamic_prompt_template.format(**kwargs)
        except KeyError as e:
            print(f"Warning: Missing dynamic prompt variable: {e}")
            # Return template with unfilled placeholders if some are missing
            return self._dynamic_prompt_template.format_map(
                {**{k: f"{{{k}}}" for k in self._get_template_placeholders()}, **kwargs}
            )
    
    def _get_template_placeholders(self) -> list[str]:
        """Extract placeholder names from the dynamic prompt template."""
        import re
        if not self._dynamic_prompt_template:
            return []
        return re.findall(r'\{(\w+)\}', self._dynamic_prompt_template)
    
    def _build_messages(
        self,
        query: str,
        additional_context: str = "",
        dynamic_prompt_vars: Optional[dict] = None,
    ) -> list[dict]:
        """Build chat messages with memory, RAG context, and dynamic prompt."""
        # Start with base prompt
        system_parts = [self.prompt]
        
        # Add dynamic prompt if enabled and variables provided
        if self._dynamic_prompt_enabled and self._dynamic_prompt_template:
            vars_dict = dynamic_prompt_vars or {}
            formatted_dynamic = self.format_dynamic_prompt(**vars_dict)
            if formatted_dynamic:
                system_parts.append(formatted_dynamic)
        
        # Add memory context
        memory_ctx = self._get_memory_context()
        if memory_ctx:
            system_parts.append(memory_ctx)
        
        # Add RAG context
        rag_ctx, sources = self._get_rag_context(query)
        if rag_ctx:
            system_parts.append(rag_ctx)
        
        # Add any additional context (from arguments, etc.)
        if additional_context:
            system_parts.append(additional_context)
        
        # Build messages
        system_prompt = "\n\n".join(system_parts)
        
        # Add output format instructions
        system_prompt += """

## Response Format
Respond with a JSON object:
{
    "answer": "Your detailed answer",
    "confidence": 0.0-1.0,
    "reasoning": "Your reasoning process"
}"""
        
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ]
    
    def ask(
        self,
        query: str,
        additional_context: str = "",
        store_in_memory: bool = True,
        dynamic_prompt_vars: Optional[dict] = None,
    ) -> dict:
        """
        Ask the agent a question.
        
        Args:
            query: The question to ask
            additional_context: Additional context to include
            store_in_memory: Whether to store Q&A in memory
            dynamic_prompt_vars: Variables to substitute in the dynamic prompt template
            
        Returns:
            Dict with answer, confidence, reasoning, sources
        """
        messages = self._build_messages(query, additional_context, dynamic_prompt_vars)
        
        # Call LLM
        response = self._llm.infer(messages)
        
        # Parse response
        content = response.get("final_response", response.get("reasoning", ""))
        
        result = self._parse_response(content)
        result["agent"] = self.name
        result["agenttype"] = self.agenttype
        
        # Get sources
        if self._rag_store:
            _, sources = self._get_rag_context(query)
            result["sources"] = sources
        else:
            result["sources"] = []
        
        # Store in memory
        if store_in_memory:
            answer_text = result.get("answer", content)
            if self._shared_memory:
                self._shared_memory.add(query, answer_text, agent_id=self.name)
            elif self._memory:
                self._memory.add(query, answer_text)
        
        return result
    
    def _parse_response(self, content: str) -> dict:
        """Parse LLM response into structured dict."""
        # Try JSON parsing
        try:
            parsed = json.loads(content)
            return {
                "answer": parsed.get("answer", content),
                "confidence": min(max(parsed.get("confidence", 0.5), 0.0), 1.0),
                "reasoning": parsed.get("reasoning", ""),
            }
        except json.JSONDecodeError:
            pass
        
        # Try to find JSON in content
        import re
        json_match = re.search(r'\{[\s\S]*\}', content)
        if json_match:
            try:
                parsed = json.loads(json_match.group(0))
                return {
                    "answer": parsed.get("answer", content),
                    "confidence": min(max(parsed.get("confidence", 0.5), 0.0), 1.0),
                    "reasoning": parsed.get("reasoning", ""),
                }
            except json.JSONDecodeError:
                pass
        
        # Fallback
        return {
            "answer": content,
            "confidence": 0.5,
            "reasoning": "",
        }
    
    def clear_memory(self) -> None:
        """Clear agent's memory."""
        if self._memory:
            self._memory.clear()
    
    @property
    def has_memory(self) -> bool:
        """Check if agent has memory enabled."""
        return self._memory is not None or self._shared_memory is not None
    
    @property
    def has_rag(self) -> bool:
        """Check if agent has RAG enabled."""
        return self._rag_store is not None
    
    @property
    def has_dynamic_prompt(self) -> bool:
        """Check if agent has dynamic prompt enabled."""
        return self._dynamic_prompt_enabled and self._dynamic_prompt_template is not None
    
    def __repr__(self) -> str:
        return f"Agent(name='{self.name}', type='{self.agenttype}', memory={self.has_memory}, rag={self.has_rag}, dynamic_prompt={self.has_dynamic_prompt})"


