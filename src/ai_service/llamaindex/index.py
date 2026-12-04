"""Vector index over Qdrant 'documents' collection."""

from __future__ import annotations

from typing import Any

def get_vector_store(client: Any) -> Any:
    """QdrantVectorStore(collection='documents')."""
    raise NotImplementedError

def get_index(vector_store: Any) -> Any:
    """VectorStoreIndex.from_vector_store."""
    raise NotImplementedError

