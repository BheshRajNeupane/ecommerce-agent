"""Ingestion pipeline: parse → chunk → embed → Qdrant."""

from __future__ import annotations

from typing import Any

def build_ingestion_pipeline(vector_store: Any) -> Any:
    """IngestionPipeline(transformations=[SentenceSplitter, embed], vector_store, docstore for dedupe)."""
    raise NotImplementedError

async def ingest_documents(documents: list[Any]) -> int:
    """Run pipeline; returns nodes written."""
    raise NotImplementedError

