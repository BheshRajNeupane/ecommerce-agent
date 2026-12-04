"""Load source documents."""

from __future__ import annotations

from typing import Any

async def load_faq(payload: list[dict[str, Any]]) -> list[Any]:
    """FAQ items → Documents with metadata."""
    raise NotImplementedError

async def load_cms_pages(payload: list[dict[str, Any]]) -> list[Any]:
    """CMS pages → Documents."""
    raise NotImplementedError

def load_policy_files(paths: list[str]) -> list[Any]:
    """PDF/MD policy files → Documents."""
    raise NotImplementedError

