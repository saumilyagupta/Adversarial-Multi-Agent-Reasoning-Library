"""Document loader for various file formats (PDF, TXT, MD)."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from amar.observability.logging import get_logger

logger = get_logger("rag")


@dataclass
class Document:
    """Represents a loaded document with content and metadata."""
    content: str
    source: str
    metadata: dict


class DocumentLoader:
    """Load documents from various file formats."""
    
    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}
    
    def __init__(self):
        """Initialize the document loader."""
        self._pdf_available = self._check_pdf_support()
    
    def _check_pdf_support(self) -> bool:
        """Check if PDF support is available."""
        try:
            import pypdf  # noqa: F401
            return True
        except ImportError:
            return False
    
    def load_file(self, file_path: str) -> Optional[Document]:
        """
        Load a single file and return its content.
        
        Args:
            file_path: Path to the file to load
            
        Returns:
            Document object or None if file cannot be loaded
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = path.suffix.lower()
        
        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {extension}")
        
        if extension == ".pdf":
            return self._load_pdf(path)
        elif extension in {".txt", ".md", ".markdown"}:
            return self._load_text(path)
        
        return None
    
    def load_directory(
        self,
        directory_path: str,
        recursive: bool = True
    ) -> list[Document]:
        """
        Load all supported documents from a directory.
        
        Args:
            directory_path: Path to the directory
            recursive: Whether to search subdirectories
            
        Returns:
            List of Document objects
        """
        path = Path(directory_path)
        
        if not path.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        if not path.is_dir():
            raise ValueError(f"Not a directory: {directory_path}")
        
        documents = []
        
        if recursive:
            file_iter = path.rglob("*")
        else:
            file_iter = path.glob("*")
        
        for file_path in sorted(file_iter):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    doc = self.load_file(str(file_path))
                    if doc:
                        documents.append(doc)
                except Exception as e:
                    logger.warning("Failed to load %s: %s", file_path, e)
        
        return documents
    
    def _load_pdf(self, path: Path) -> Document:
        """Load content from a PDF file."""
        if not self._pdf_available:
            raise ImportError(
                "pypdf is required for PDF support. "
                "Install it with: pip install pypdf"
            )
        
        import pypdf
        
        content_parts = []
        
        with open(path, "rb") as f:
            reader = pypdf.PdfReader(f)
            num_pages = len(reader.pages)
            
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    content_parts.append(text)
        
        content = "\n\n".join(content_parts)
        
        return Document(
            content=content,
            source=str(path),
            metadata={
                "file_type": "pdf",
                "num_pages": num_pages,
                "file_name": path.name,
            }
        )
    
    def _load_text(self, path: Path) -> Document:
        """Load content from a text or markdown file."""
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        
        file_type = "markdown" if path.suffix.lower() in {".md", ".markdown"} else "text"
        
        return Document(
            content=content,
            source=str(path),
            metadata={
                "file_type": file_type,
                "file_name": path.name,
                "file_size": os.path.getsize(path),
            }
        )


