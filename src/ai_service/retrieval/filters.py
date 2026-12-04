"""Qdrant filter builders. Payload fields must have payload indexes (see qdrant_client.ensure_collections)."""

from qdrant_client import models


def product_filter(
    category: str | None = None,
    vendor_id: str | None = None,
    price_max: int | None = None,
    price_min: int | None = None,
    active_only: bool = True,
) -> models.Filter | None:
    """Pre-filter for product search.

    price_* filters use the price copied into the payload at index time. That copy can be
    stale, so it only narrows candidates; Nest re-checks live price/stock before display.
    """
    must: list[models.Condition] = []
    if active_only:
        must.append(models.FieldCondition(key="status", match=models.MatchValue(value="active")))
    if category:
        must.append(models.FieldCondition(key="category", match=models.MatchValue(value=category.lower())))
    if vendor_id:
        must.append(models.FieldCondition(key="vendor_id", match=models.MatchValue(value=vendor_id)))
    if price_max is not None or price_min is not None:
        must.append(
            models.FieldCondition(key="price_npr", range=models.Range(gte=price_min, lte=price_max))
        )
    return models.Filter(must=must) if must else None


def document_filter(locale: str | None = None, doc_type: str | None = None) -> models.Filter | None:
    must: list[models.Condition] = []
    if locale:
        must.append(models.FieldCondition(key="locale", match=models.MatchValue(value=locale)))
    if doc_type:
        must.append(models.FieldCondition(key="doc_type", match=models.MatchValue(value=doc_type)))
    return models.Filter(must=must) if must else None


def review_filter(product_id: str) -> models.Filter:
    return models.Filter(
        must=[models.FieldCondition(key="product_id", match=models.MatchValue(value=product_id))]
    )
