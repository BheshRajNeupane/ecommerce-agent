"""Ops commands: `python -m ai_service.cli setup` (run by the migrate container)."""

from __future__ import annotations

from typing import Any

async def setup_langgraph_tables() -> None:
    """Create LangGraph checkpointer + store tables (AsyncPostgresSaver/Store .setup())."""
    raise NotImplementedError

async def setup_qdrant_collections() -> None:
    """Create Qdrant collections + payload indexes if missing."""
    raise NotImplementedError

async def setup_llamaindex_indexes() -> None:
    """Create/verify LlamaIndex vector index on Qdrant for documents."""
    raise NotImplementedError

def main() -> None:
    """argparse entry: setup | reindex-products | reindex-faq."""
    raise NotImplementedError

if __name__ == "__main__":
    main()
