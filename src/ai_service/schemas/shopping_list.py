"""Shopping list / estimate upload.

ShoppingList is what the LLM extracts from the document.
ShoppingPlan is what the API returns: per item, the budget our CODE computed and the
matching product ids. Prices and totals are rendered by the app from Nest, never by the LLM.
"""

from typing import Literal

from pydantic import BaseModel, Field


class ShoppingItem(BaseModel):
    """One line of the shopper's list."""

    name: str = Field(description="Item in short English, e.g. 'school shoes'")
    quantity: int = Field(default=1, ge=1, le=100, description="How many units; 1 if not written")
    unit_budget_npr: int | None = Field(
        default=None, ge=0, description="Budget for ONE unit in NPR, only if written for this line"
    )
    line_budget_npr: int | None = Field(
        default=None, ge=0, description="Budget for the whole line (all units together), only if written that way"
    )
    attributes: str | None = Field(default=None, description="Size, color, brand or other details written for this item")
    category: str | None = Field(default=None, description="General product category in English, if clear")


class ShoppingList(BaseModel):
    """All items found in the document."""

    items: list[ShoppingItem] = Field(default_factory=list, max_length=50)
    total_budget_npr: int | None = Field(default=None, ge=0, description="Overall budget if the document states one")
    notes: str | None = Field(default=None, description="Important non-item info, e.g. a deadline")


class PlannedItem(BaseModel):
    item: ShoppingItem
    max_unit_price_npr: int | None
    status: Literal["matched", "above_budget", "not_found", "skipped"]
    product_ids: list[str] = Field(default_factory=list)


class ShoppingPlan(BaseModel):
    items: list[PlannedItem]
    total_budget_npr: int | None = None
    notes: str | None = None
    warnings: list[str] = Field(default_factory=list)
