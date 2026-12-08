"""Search DTOs. Field descriptions are sent to the LLM as part of the structured-output schema."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """Smart search input."""

    query: str = Field(min_length=1, max_length=200)
    limit: int = Field(default=20, ge=1, le=50)
    filters: dict[str, Any] = Field(
        default_factory=dict,
        description='Optional explicit filters: {"category": "shoes", "price_min": 1000, "price_max": 4500}',
    )


class ParsedQuery(BaseModel):
    """Structured search fields extracted from a shopper's query."""

    keywords: str = Field(description="Core product words in English, e.g. 'trekking shoes'")
    category: str | None = Field(default=None, description="General product category in English, if clear")
    price_min: int | None = Field(default=None, ge=0, description="Minimum budget in NPR, only if stated")
    price_max: int | None = Field(default=None, ge=0, description="Maximum budget in NPR, only if stated")
    color: str | None = Field(default=None, description="Color, only if stated")
    brand: str | None = Field(default=None, description="Brand with typos fixed, only if stated")
    intent: Literal["browse", "gift", "compare", "specific"] = Field(
        default="browse", description="browse | gift | compare | specific"
    )


class SearchHit(BaseModel):
    """One ranked result (ids only; Nest adds live price/stock)."""

    product_id: str
    score: float
    source: str


class SearchResponse(BaseModel):
    """Search output."""

    hits: list[SearchHit]
    parsed: ParsedQuery | None = None
    fallback_used: bool = False
