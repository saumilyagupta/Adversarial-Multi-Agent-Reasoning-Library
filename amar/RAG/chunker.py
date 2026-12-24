"""Text chunking strategies for document processing."""

import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class TextChunk:
    """A chunk of text with metadata."""
    content: str
    source: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: dict


class TextChunker:
    """
    Recursive text splitter with configurable chunk size and overlap.
    
    Splits text by progressively smaller separators while respecting
    chunk size limits.
    """
    
    DEFAULT_SEPARATORS = [
        "\n\n\n",  # Multiple newlines (section breaks)
        "\n\n",    # Paragraph breaks
        "\n",      # Line breaks
        ". ",      # Sentence breaks
        "? ",      # Question marks
        "! ",      # Exclamation marks
        "; ",      # Semicolons
        ", ",      # Commas
        " ",       # Spaces
        "",        # Character-level (last resort)
    ]
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Optional[list[str]] = None,
        length_function: callable = len,
    ):
        """
        Initialize the text chunker.
        
        Args:
            chunk_size: Maximum size of each chunk
            chunk_overlap: Number of characters to overlap between chunks
            separators: List of separators to use (in order of preference)
            length_function: Function to measure text length
        """
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or self.DEFAULT_SEPARATORS
        self.length_function = length_function
    
    def chunk_text(
        self,
        text: str,
        source: str = "",
        metadata: Optional[dict] = None
    ) -> list[TextChunk]:
        """
        Split text into chunks.
        
        Args:
            text: The text to split
            source: Source identifier for the text
            metadata: Additional metadata to attach to chunks
            
        Returns:
            List of TextChunk objects
        """
        if not text:
            return []
        
        metadata = metadata or {}
        chunks = self._split_text(text, self.separators)
        
        result = []
        current_pos = 0
        
        for i, chunk_content in enumerate(chunks):
            # Find the actual position in the original text
            start_pos = text.find(chunk_content, current_pos)
            if start_pos == -1:
                start_pos = current_pos
            end_pos = start_pos + len(chunk_content)
            
            result.append(TextChunk(
                content=chunk_content,
                source=source,
                chunk_index=i,
                start_char=start_pos,
                end_char=end_pos,
                metadata={**metadata, "total_chunks": len(chunks)}
            ))
            
            # Move current position forward, accounting for overlap
            current_pos = max(start_pos + 1, end_pos - self.chunk_overlap)
        
        return result
    
    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using the separator hierarchy."""
        if not separators:
            # No more separators, split by character
            return self._split_by_size(text)
        
        separator = separators[0]
        remaining_separators = separators[1:]
        
        if separator == "":
            # Character-level splitting
            return self._split_by_size(text)
        
        # Split by current separator
        splits = text.split(separator)
        
        # Merge small splits and process large ones
        chunks = []
        current_chunk = ""
        
        for i, split in enumerate(splits):
            # Add separator back (except for the last split)
            piece = split if i == len(splits) - 1 else split + separator
            
            if not current_chunk:
                current_chunk = piece
            elif self.length_function(current_chunk + piece) <= self.chunk_size:
                current_chunk += piece
            else:
                # Current chunk is full
                if self.length_function(current_chunk) > self.chunk_size:
                    # Current chunk is too large, split it further
                    sub_chunks = self._split_text(current_chunk, remaining_separators)
                    chunks.extend(sub_chunks)
                else:
                    chunks.append(current_chunk.strip())
                
                # Start new chunk with overlap
                current_chunk = self._get_overlap(current_chunk) + piece
        
        # Handle the last chunk
        if current_chunk:
            if self.length_function(current_chunk) > self.chunk_size:
                sub_chunks = self._split_text(current_chunk, remaining_separators)
                chunks.extend(sub_chunks)
            else:
                chunks.append(current_chunk.strip())
        
        return [c for c in chunks if c]  # Filter empty chunks
    
    def _split_by_size(self, text: str) -> list[str]:
        """Split text by character count with overlap."""
        chunks = []
        start = 0
        
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunks.append(text[start:end])
            start = end - self.chunk_overlap
            
            # Prevent infinite loop
            if start >= len(text) - self.chunk_overlap:
                break
        
        return chunks
    
    def _get_overlap(self, text: str) -> str:
        """Get the overlap portion from the end of the text."""
        if self.chunk_overlap == 0:
            return ""
        return text[-min(self.chunk_overlap, len(text)):]


class SentenceChunker(TextChunker):
    """
    A chunker that tries to respect sentence boundaries.
    """
    
    SENTENCE_ENDINGS = re.compile(r'(?<=[.!?])\s+')
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        # Use sentence-aware separators
        separators = [
            "\n\n\n",
            "\n\n",
            "\n",
            ". ",
            "? ",
            "! ",
            " ",
        ]
        super().__init__(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators
        )


