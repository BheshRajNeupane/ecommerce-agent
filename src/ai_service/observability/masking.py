"""Masking applied by the Langfuse SDK to every input/output/metadata BEFORE it leaves the process.

Defence in depth: callers already avoid sending raw documents, but LangChain callbacks
capture full prompts and completions automatically. This catches what slips through:
    - emails / phone numbers / card numbers → redacted (same rules as security.redaction)
    - values under secret-looking keys (api_key, authorization, password, ...) → "[secret]"
    - very long strings → truncated (keeps traces small and cheap to store)

Must never raise: a masking bug would drop the span, not break the request.
"""

from __future__ import annotations

from typing import Any

from ai_service.security.redaction import redact

MAX_STRING_CHARS = 4_000
MAX_DEPTH = 8
_SECRET_KEY_PARTS = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "token",
    "authorization",
    "signature",
    "cookie",
)
# Headers our gateway signs: the raw values are credentials
_SECRET_KEYS_EXACT = frozenset({"raw_ctx", "raw_sig", "x-internal-context", "x-internal-signature"})


def _is_secret_key(key: str) -> bool:
    k = key.lower()
    if k in _SECRET_KEYS_EXACT:
        return True
    # usage fields like "input_tokens" are not secrets
    if k.endswith("_tokens") or k.startswith("token_") or k in {"tokens", "total_tokens"}:
        return False
    return any(part in k for part in _SECRET_KEY_PARTS)


def _mask_str(text: str) -> str:
    text = redact(text)
    if len(text) > MAX_STRING_CHARS:
        return f"{text[:MAX_STRING_CHARS]}… [truncated {len(text) - MAX_STRING_CHARS} chars]"
    return text


def _mask(value: Any, depth: int) -> Any:
    if depth > MAX_DEPTH:
        return "[max depth]"
    if isinstance(value, str):
        return _mask_str(value)
    if isinstance(value, dict):
        return {
            k: "[secret]" if isinstance(k, str) and _is_secret_key(k) else _mask(v, depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return [_mask(v, depth + 1) for v in value]
    return value


def mask_trace_data(*, data: Any, **_: Any) -> Any:
    """Langfuse MaskFunction: Langfuse(mask=mask_trace_data)."""
    try:
        return _mask(data, 0)
    except Exception:
        return "[masking failed]"
