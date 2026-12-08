"""Ops commands: `python -m ai_service.cli setup` (run by the migrate container)."""

from __future__ import annotations

import argparse
import asyncio

async def setup_langgraph_tables() -> None:
    """Create LangGraph checkpointer + store tables (AsyncPostgresSaver/Store .setup())."""
    raise NotImplementedError

async def setup_qdrant_collections() -> None:
    """Create Qdrant collections + payload indexes if missing."""
    from ai_service.retrieval.qdrant_client import create_qdrant, ensure_collections
    from ai_service.settings import get_settings

    s = get_settings()
    client = create_qdrant(s.qdrant_url, s.qdrant_api_key.get_secret_value() if s.qdrant_api_key else None)
    await ensure_collections(client, s.embed_dim)
    await client.close()


async def seed_demo() -> None:
    """Load demo products/FAQ/reviews into a Qdrant SERVER (QDRANT_URL=http://...)."""
    from ai_service.dev.seed import seed_demo_data
    from ai_service.rag.embeddings import HashEmbeddings, TEIEmbeddings
    from ai_service.retrieval.qdrant_client import create_qdrant, ensure_collections
    from ai_service.settings import get_settings

    s = get_settings()
    if s.qdrant_url == ":memory:":
        raise SystemExit("QDRANT_URL=:memory: is per-process; use SEED_DEMO_DATA=true on API startup instead.")
    client = create_qdrant(s.qdrant_url, s.qdrant_api_key.get_secret_value() if s.qdrant_api_key else None)
    embedder = HashEmbeddings(s.embed_dim) if s.embed_provider == "hash" else TEIEmbeddings(s.embed_url, s.embed_dim)
    await ensure_collections(client, s.embed_dim)
    await seed_demo_data(client, embedder)
    await client.close()

async def setup_llamaindex_indexes() -> None:
    """Create/verify LlamaIndex vector index on Qdrant for documents."""
    raise NotImplementedError

def main() -> None:
    """argparse entry: setup-qdrant | seed-demo  (setup with LangGraph tables: TODO)."""
    parser = argparse.ArgumentParser(prog="ai_service.cli")
    parser.add_argument("command", choices=["setup", "setup-qdrant", "seed-demo"])
    cmd = parser.parse_args().command
    if cmd in ("setup", "setup-qdrant"):  # "setup": LangGraph tables still TODO
        asyncio.run(setup_qdrant_collections())
    elif cmd == "seed-demo":
        asyncio.run(seed_demo())

if __name__ == "__main__":
    main()
