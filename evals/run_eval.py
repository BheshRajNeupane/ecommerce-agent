"""Eval runner."""

from __future__ import annotations

from typing import Any

async def run_search_eval(path: str) -> dict[str, float]:
    """precision@10, zero-result rate."""
    raise NotImplementedError

async def run_faq_eval(path: str) -> dict[str, float]:
    """groundedness, citation accuracy (LLM-as-judge)."""
    raise NotImplementedError

def main() -> None:
    """CLI; non-zero exit on regression."""
    raise NotImplementedError

