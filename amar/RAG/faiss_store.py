"""FAISS vector store for efficient similarity search."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .chunker import TextChunk, TextChunker
from .document_loader import Document, DocumentLoader
from .embedder import Embedder

INDEX_FORMAT_VERSION = 1


class IndexLoadError(Exception):
    """Raised when a saved index exists but cannot be used."""


@dataclass
class SearchResult:
    """Result from a similarity search."""
    content: str
    source: str
    score: float
    metadata: dict


class FAISSStore:
    """
    FAISS-based vector store for document retrieval.
    
    Supports per-agent isolation, persistence, and efficient similarity search.
    """
    
    def __init__(
        self,
        store_id: str = "default",
        embedder: Optional[Embedder] = None,
        persist_directory: Optional[str] = None,
    ):
        """
        Initialize the FAISS store.
        
        Args:
            store_id: Unique identifier for this store (for isolation)
            embedder: Embedder instance (creates default if None)
            persist_directory: Directory to save/load index from
        """
        self.store_id = store_id
        self.embedder = embedder or Embedder()
        self.persist_directory = persist_directory
        
        self._index = None
        self._documents: list[dict] = []  # Stores text + metadata
        self._faiss = None
        
        # Load existing index if available
        if persist_directory:
            self._load_if_present()
    
    def _ensure_faiss(self):
        """Ensure FAISS is imported and available."""
        if self._faiss is None:
            try:
                import faiss
                self._faiss = faiss
            except ImportError as e:
                raise ImportError(
                    "FAISS is required for vector storage. "
                    "Install it with: pip install faiss-cpu"
                ) from e
    
    def _create_index(self, dimension: int):
        """Create a new FAISS index."""
        self._ensure_faiss()
        
        # Using IndexFlatIP for inner product (cosine similarity with normalized vectors)
        self._index = self._faiss.IndexFlatIP(dimension)
    
    def add_texts(
        self,
        texts: list[str],
        sources: Optional[list[str]] = None,
        metadatas: Optional[list[dict]] = None,
    ) -> int:
        """
        Add texts to the vector store.
        
        Args:
            texts: List of text strings to add
            sources: Optional source identifiers for each text
            metadatas: Optional metadata dicts for each text
            
        Returns:
            Number of texts added
        """
        if not texts:
            return 0
        
        sources = sources or [""] * len(texts)
        metadatas = metadatas or [{} for _ in texts]
        
        # Generate embeddings
        embeddings = self.embedder.embed_texts(texts)
        
        # Initialize index if needed
        if self._index is None:
            self._create_index(embeddings.shape[1])
        
        # Add to FAISS index
        self._index.add(embeddings.astype(np.float32))
        
        # Store document data
        for text, source, metadata in zip(texts, sources, metadatas, strict=True):
            self._documents.append({
                "content": text,
                "source": source,
                "metadata": metadata,
            })
        
        return len(texts)
    
    def add_documents(self, documents: list[Document]) -> int:
        """
        Add Document objects to the store.
        
        Args:
            documents: List of Document objects
            
        Returns:
            Number of documents added
        """
        texts = [doc.content for doc in documents]
        sources = [doc.source for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        
        return self.add_texts(texts, sources, metadatas)
    
    def add_chunks(self, chunks: list[TextChunk]) -> int:
        """
        Add TextChunk objects to the store.
        
        Args:
            chunks: List of TextChunk objects
            
        Returns:
            Number of chunks added
        """
        texts = [chunk.content for chunk in chunks]
        sources = [chunk.source for chunk in chunks]
        metadatas = [
            {
                **chunk.metadata,
                "chunk_index": chunk.chunk_index,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
            }
            for chunk in chunks
        ]
        
        return self.add_texts(texts, sources, metadatas)
    
    def search(
        self,
        query: str,
        k: int = 5,
        score_threshold: Optional[float] = None,
    ) -> list[SearchResult]:
        """
        Search for similar documents.
        
        Args:
            query: Query text
            k: Number of results to return
            score_threshold: Minimum similarity score (0 to 1)
            
        Returns:
            List of SearchResult objects
        """
        if self._index is None or self._index.ntotal == 0:
            return []
        
        # Generate query embedding
        query_embedding = self.embedder.embed_query(query)
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        
        # Search
        k = min(k, self._index.ntotal)
        scores, indices = self._index.search(query_embedding, k)
        
        results = []
        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx == -1:  # FAISS returns -1 for empty slots
                continue
            
            if score_threshold is not None and score < score_threshold:
                continue
            
            doc = self._documents[idx]
            results.append(SearchResult(
                content=doc["content"],
                source=doc["source"],
                score=float(score),
                metadata=doc["metadata"],
            ))
        
        return results
    
    def search_with_context(
        self,
        query: str,
        k: int = 5,
        context_window: int = 0,
    ) -> list[SearchResult]:
        """
        Search and optionally include surrounding chunks.
        
        Args:
            query: Query text
            k: Number of results
            context_window: Number of adjacent chunks to include
            
        Returns:
            List of SearchResult objects
        """
        results = self.search(query, k)
        
        if context_window == 0:
            return results
        
        # Expand results with adjacent chunks
        expanded_results = []
        seen_indices = set()
        
        for result in results:
            chunk_idx = result.metadata.get("chunk_index", 0)
            source = result.source
            
            # Find adjacent chunks
            for offset in range(-context_window, context_window + 1):
                target_idx = chunk_idx + offset
                
                for i, doc in enumerate(self._documents):
                    if (doc["source"] == source and 
                        doc["metadata"].get("chunk_index") == target_idx and
                        i not in seen_indices):
                        
                        seen_indices.add(i)
                        expanded_results.append(SearchResult(
                            content=doc["content"],
                            source=doc["source"],
                            score=result.score if offset == 0 else result.score * 0.8,
                            metadata=doc["metadata"],
                        ))
        
        return sorted(expanded_results, key=lambda x: x.score, reverse=True)
    
    def save(self, directory: Optional[str] = None):
        """
        Save the index and documents to disk.
        
        Args:
            directory: Directory to save to (uses persist_directory if None)
        """
        directory = directory or self.persist_directory
        if not directory:
            raise ValueError("No directory specified for saving")
        if self._index is None:
            raise ValueError("Nothing to save: the store is empty")
        
        self._ensure_faiss()
        
        index_path, docs_path = self._paths(directory)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self._index, str(index_path))
        payload = {
            "version": INDEX_FORMAT_VERSION,
            "embedding_model": self._embedding_model,
            "documents": self._documents,
        }
        docs_path.write_text(json.dumps(payload), encoding="utf-8")
    
    @property
    def _embedding_model(self) -> Optional[str]:
        return getattr(self.embedder, "model_name", None)
    
    def _paths(self, directory: str) -> tuple[Path, Path]:
        base = Path(directory)
        return base / f"{self.store_id}_index.faiss", base / f"{self.store_id}_documents.json"
    
    def _load_if_present(self):
        """Load a saved index. Raises IndexLoadError if it exists but is unusable."""
        index_path, docs_path = self._paths(self.persist_directory)
        if not index_path.exists():
            return
        if not docs_path.exists():
            raise IndexLoadError(
                f"{index_path} has no {docs_path.name}. Indexes saved by older versions used "
                "pickle, which can run code when opened; rebuild with from_directory()."
            )
        
        self._ensure_faiss()
        try:
            payload = json.loads(docs_path.read_text(encoding="utf-8"))
            documents, version = payload["documents"], payload["version"]
            model = payload["embedding_model"]
            index = self._faiss.read_index(str(index_path))
        except (ValueError, KeyError, TypeError, RuntimeError) as e:
            raise IndexLoadError(f"Could not read the index in {index_path.parent}: {e}") from e
        
        if version != INDEX_FORMAT_VERSION:
            raise IndexLoadError(f"Unsupported index version {version}; rebuild the index")
        if model != self._embedding_model:
            raise IndexLoadError(
                f"Index was built with embedding model {model}, not {self._embedding_model}"
            )
        if index.ntotal != len(documents):
            raise IndexLoadError(
                f"Index has {index.ntotal} vectors but {len(documents)} documents; rebuild it"
            )
        self._index, self._documents = index, documents
    
    def clear(self):
        """Clear all documents from the store."""
        self._index = None
        self._documents = []
    
    @property
    def count(self) -> int:
        """Get the number of documents in the store."""
        return len(self._documents)
    
    @classmethod
    def from_directory(
        cls,
        directory_path: str,
        store_id: str = "default",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        embedder: Optional[Embedder] = None,
        persist_directory: Optional[str] = None,
    ) -> "FAISSStore":
        """
        Build a FAISSStore from a directory of documents.
        
        Always builds from scratch and replaces any index already saved in
        persist_directory. To reuse a saved index, call
        FAISSStore(store_id=..., persist_directory=...).
        
        Args:
            directory_path: Path to directory containing documents
            store_id: Unique identifier for this store
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            embedder: Embedder instance
            persist_directory: Directory to persist index
            
        Returns:
            FAISSStore instance with documents loaded
        """
        store = cls(
            store_id=store_id,
            embedder=embedder,
        )
        store.persist_directory = persist_directory  # set late: do not load the old index
        
        # Load documents
        loader = DocumentLoader()
        documents = loader.load_directory(directory_path)
        
        if not documents:
            return store
        
        # Chunk documents
        chunker = TextChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        
        all_chunks = []
        for doc in documents:
            chunks = chunker.chunk_text(
                doc.content,
                source=doc.source,
                metadata=doc.metadata,
            )
            all_chunks.extend(chunks)
        
        # Add to store
        store.add_chunks(all_chunks)
        
        # Persist if directory specified
        if persist_directory and all_chunks:
            store.save()
        
        return store


