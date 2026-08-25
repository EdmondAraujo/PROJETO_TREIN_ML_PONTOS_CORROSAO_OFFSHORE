"""FASE 3 — Extração de embeddings visuais e busca vetorial de similaridade."""

from .extractor import CorrosionEmbedder
from .vector_store import CorrosionVectorStore

__all__ = ["CorrosionEmbedder", "CorrosionVectorStore"]
