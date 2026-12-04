"""BullMQ worker process: python -m ai_service.workers.main"""

from __future__ import annotations

from typing import Any

QUEUES: dict[str, Any] = {}  # ai-embed-product, ai-index-documents, ai-extract-memory, ai-summarize-reviews

async def run_worker() -> None:
    """Start Workers per queue, wait for SIGTERM, close gracefully."""
    raise NotImplementedError

if __name__ == "__main__":
    pass  # asyncio.run(run_worker())
