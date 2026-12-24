"""Embedding generation using sentence-transformers."""

import threading
from typing import Optional

import numpy as np


class Embedder:
    """
    Wrapper for sentence-transformers to generate text embeddings.
    
    Default model: all-MiniLM-L6-v2 (fast, good quality, 384 dimensions)
    """
    
    DEFAULT_MODEL = "all-MiniLM-L6-v2"
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        normalize_embeddings: bool = True,
    ):
        """
        Initialize the embedder.
        
        Args:
            model_name: Name of the sentence-transformer model
            device: Device to run on ('cpu', 'cuda', etc.). Auto-detected if None.
            normalize_embeddings: Whether to normalize embeddings to unit length
        """
        self.model_name = model_name or self.DEFAULT_MODEL
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self._model = None
        self._embedding_dimension = None
        # Agents search concurrently and may share one embedder.
        self._lock = threading.RLock()
    
    def _load_model(self):
        """Lazy load the model."""
        with self._lock:
            self._load_model_locked()

    def _load_model_locked(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError(
                    "sentence-transformers is required for embedding generation. "
                    "Install it with: pip install sentence-transformers"
                ) from e
            
            model = SentenceTransformer(self.model_name, device=self.device)
            self._embedding_dimension = model.get_sentence_embedding_dimension()
            self._model = model
    
    @property
    def embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this model."""
        self._load_model()
        return self._embedding_dimension
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            Numpy array of shape (embedding_dimension,)
        """
        self._load_model()
        
        with self._lock:
            embedding = self._model.encode(
                text,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True
            )
        
        return embedding
    
    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of texts to embed
            batch_size: Batch size for processing
            
        Returns:
            Numpy array of shape (num_texts, embedding_dimension)
        """
        if not texts:
            return np.array([])
        
        self._load_model()
        
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 100
        )
        
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a query (alias for embed_text).
        
        Some models have different encoding for queries vs documents.
        This method can be overridden for such models.
        
        Args:
            query: Query text to embed
            
        Returns:
            Numpy array of shape (embedding_dimension,)
        """
        return self.embed_text(query)
    
    def similarity(self, text1: str, text2: str) -> float:
        """
        Compute cosine similarity between two texts.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Cosine similarity score (0 to 1 if normalized)
        """
        emb1 = self.embed_text(text1)
        emb2 = self.embed_text(text2)
        
        # Cosine similarity
        return float(np.dot(emb1, emb2))


