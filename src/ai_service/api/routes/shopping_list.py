"""POST /v1/shopping-list/upload: shopping list / estimate PDF → product plan.

Example:
    curl -X POST localhost:8100/v1/shopping-list/upload \
      -H "X-Internal-Context: $CTX" -H "X-Internal-Signature: $SIG" \
      -F "file=@school-list.pdf;type=application/pdf"

Response header X-Trace-Id = Langfuse trace id (send it back with user feedback).
"""

from fastapi import APIRouter, Depends, File, Response, UploadFile

from ai_service.api.deps import get_ctx
from ai_service.core.context import RequestContext
from ai_service.core.errors import PayloadTooLargeError
from ai_service.observability.schema import TRACE_HEADER, TraceMetadata
from ai_service.observability.tracing import get_tracer
from ai_service.schemas.shopping_list import ShoppingPlan
from ai_service.services.shopping_list_service import ShoppingListService
from ai_service.settings import get_settings
from ai_service.tools.deps import get_tool_deps

router = APIRouter(prefix="/v1/shopping-list", tags=["shopping-list"])


@router.post("/upload", response_model=ShoppingPlan)
async def upload_shopping_list(
    response: Response,
    file: UploadFile = File(..., description="PDF shopping list, quotation or estimate"),  # noqa: B008
    ctx: RequestContext = Depends(get_ctx),  # noqa: B008
) -> ShoppingPlan:
    meta = TraceMetadata.from_ctx(
        ctx, feature="shopping_list", endpoint="POST /v1/shopping-list/upload"
    )
    # Input/output are sizes and counts only: the PDF is user data.
    with get_tracer().trace_request(
        "shopping_list.upload", meta, input={"filename": file.filename}
    ) as trace:
        max_bytes = get_settings().upload_max_bytes
        data = await file.read(max_bytes + 1)  # never load a huge upload into memory
        if len(data) > max_bytes:  # inside the trace → 413s show up as WARNING traces
            raise PayloadTooLargeError(f"File is larger than {max_bytes // (1024 * 1024)} MB.")
        trace.set_metadata(upload_bytes=len(data))

        plan = await ShoppingListService(get_tool_deps()).plan_from_pdf(ctx, data)
        trace.set_output(
            {
                "items": len(plan.items),
                "statuses": [p.status for p in plan.items],
                "warnings": plan.warnings,
            }
        )
    if trace.trace_id:
        response.headers[TRACE_HEADER] = trace.trace_id
    return plan
