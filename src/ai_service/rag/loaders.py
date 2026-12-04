"""Document loaders for user uploads (LangChain PyPDFLoader).

Uploaded files are untrusted: validate type, size, page count and encryption BEFORE parsing,
cap the extracted text, and treat it as data (prompt injection) downstream.
"""

import asyncio
import io
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from pypdf import PdfReader

from ai_service.core.errors import PayloadTooLargeError, UnprocessableError

PDF_MAGIC = b"%PDF-"


def validate_pdf(data: bytes, *, max_bytes: int, max_pages: int) -> int:
    """Cheap checks first. Returns the page count."""
    if len(data) > max_bytes:
        raise PayloadTooLargeError(f"File is larger than {max_bytes // (1024 * 1024)} MB.")
    if not data.startswith(PDF_MAGIC):  # trust bytes, not the filename or content-type header
        raise UnprocessableError("Only PDF files are supported.", code="unsupported_file")
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:
        raise UnprocessableError("This PDF could not be opened.", code="unreadable_document") from exc
    if reader.is_encrypted:
        raise UnprocessableError("Password-protected PDFs are not supported.", code="encrypted_document")
    pages = len(reader.pages)
    if pages == 0:
        raise UnprocessableError("This PDF has no pages.", code="unreadable_document")
    if pages > max_pages:
        raise UnprocessableError(f"Please upload at most {max_pages} pages.", code="too_many_pages")
    return pages


def _load_sync(data: bytes) -> list[Document]:
    # PyPDFLoader reads from a path, so write to a temp file that is deleted right after.
    with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
        tmp.write(data)
        tmp.flush()
        return PyPDFLoader(tmp.name).load()  # one Document per page, metadata has "page"


async def load_pdf(data: bytes, *, max_bytes: int, max_pages: int) -> list[Document]:
    validate_pdf(data, max_bytes=max_bytes, max_pages=max_pages)
    return await asyncio.to_thread(_load_sync, data)  # parsing is CPU-bound; keep the event loop free


def documents_to_text(docs: list[Document], max_chars: int) -> str:
    """Join pages and cap length. Empty result = scanned/image PDF (needs OCR)."""
    text = "\n\n".join(d.page_content.strip() for d in docs if d.page_content.strip())
    return text[:max_chars]
