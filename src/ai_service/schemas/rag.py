"""Structured outputs used by RAG chains (kept here to avoid import cycles)."""

from typing import Literal

from pydantic import BaseModel, Field

Source = Literal["products", "faq_policy", "reviews", "orders"]


class SourceSelection(BaseModel):
    """Sources that can answer the question."""

    sources: list[Source] = Field(min_length=1, max_length=4, description="Smallest set of sources needed")


class RagAnswer(BaseModel):
    """Answer grounded in the numbered sources."""

    answer: str = Field(description="Short answer in the question's language")
    citations: list[int] = Field(default_factory=list, description="Numbers of the sources used")
    confident: bool = Field(description="False if the sources don't answer the question")
