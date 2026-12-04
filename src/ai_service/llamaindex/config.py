"""Global LlamaIndex settings."""

from __future__ import annotations

from typing import Any

def configure_llamaindex(settings: Any) -> None:
    """Set Settings.embed_model (TEI/BGE-M3), Settings.llm (Claude via LlamaIndex Anthropic or None), chunk size."""
    raise NotImplementedError

