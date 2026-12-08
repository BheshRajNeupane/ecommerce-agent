"""POST /v1/shopping-list/upload: shopping list / estimate PDF → product plan.

Example:
    curl -X POST localhost:8100/v1/shopping-list/upload \
      -H "X-Internal-Context: $CTX" -H "X-Internal-Signature: $SIG" \
      -F "file=@school-list.pdf;type=application/pdf"
"""

from fastapi import APIRouter, Depends, File, UploadFile
from pydantic import BaseModel, Field

from ai_service.api.deps import get_ctx
from ai_service.core.context import RequestContext
from ai_service.core.errors import PayloadTooLargeError
from ai_service.core.flow import flow
from ai_service.schemas.shopping_list import ShoppingPlan
from ai_service.services.shopping_list_service import ShoppingListService
from ai_service.settings import get_settings
from ai_service.tools.deps import get_tool_deps

router = APIRouter(prefix="/v1/shopping-list", tags=["shopping-list"])


@router.post("/upload", response_model=ShoppingPlan)
async def upload_shopping_list(
    file: UploadFile = File(..., description="PDF shopping list, quotation or estimate"),
    ctx: RequestContext = Depends(get_ctx),
) -> ShoppingPlan:
    max_bytes = get_settings().upload_max_bytes
    data = await file.read(max_bytes + 1)  # read at most max+1 bytes: never load a huge upload into memory
    if len(data) > max_bytes:
        raise PayloadTooLargeError(f"File is larger than {max_bytes // (1024 * 1024)} MB.")
    flow("route POST /v1/shopping-list/upload", inp={"filename": file.filename, "bytes": data},
         next_="services/shopping_list_service.py plan_from_pdf")
    return await ShoppingListService(get_tool_deps()).plan_from_pdf(ctx, data)


class ShoppingTextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=15_000, description="Shopping list as plain text")


@router.post("/text", response_model=ShoppingPlan)
async def shopping_list_from_text(
    body: ShoppingTextRequest, ctx: RequestContext = Depends(get_ctx)
) -> ShoppingPlan:
    """Same as /upload but with typed text — easiest way to test without a PDF."""
    flow("route POST /v1/shopping-list/text", inp=body.text, next_="services/shopping_list_service.py plan_from_text")
    return await ShoppingListService(get_tool_deps()).plan_from_text(ctx, body.text)
