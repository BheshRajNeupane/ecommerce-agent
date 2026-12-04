"""Turn products/reviews/docs into text chunks for embedding."""

import hashlib
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Product text field order matters: title and brand first carry the most meaning.
_PRODUCT_FIELDS = ("title", "brand", "category", "tags", "attributes", "description")
_MAX_DESCRIPTION_CHARS = 2000


def product_to_text(product: dict[str, Any]) -> str:
    """One embedding text per product. Long descriptions are cut: the head carries the signal."""
    parts: list[str] = []
    for field in _PRODUCT_FIELDS:
        value = product.get(field)
        if not value:
            continue
        if isinstance(value, list):
            value = ", ".join(str(v) for v in value)
        elif isinstance(value, dict):
            value = ", ".join(f"{k}: {v}" for k, v in value.items())
        text = str(value).strip()
        if field == "description":
            text = text[:_MAX_DESCRIPTION_CHARS]
        parts.append(text)
    return "\n".join(parts)


def chunk_text(text: str, max_chars: int = 800, overlap: int = 100) -> list[str]:
    """Split on paragraphs → sentences → words, keeping chunks under max_chars."""
    if not text.strip():
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", "। ", ". ", "? ", "! ", " ", ""],  # "। " = Nepali full stop
    )
    return [c.strip() for c in splitter.split_text(text) if c.strip()]


def to_documents(chunks: list[str], metadata: dict[str, Any]) -> list[Document]:
    """LangChain Documents with chunk position, ready for a vector store or retriever."""
    return [
        Document(page_content=chunk, metadata={**metadata, "chunk_index": i, "chunk_count": len(chunks)})
        for i, chunk in enumerate(chunks)
    ]


def content_hash(text: str) -> str:
    """Stable hash; if unchanged since last embed, skip the (paid/slow) embedding call."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
