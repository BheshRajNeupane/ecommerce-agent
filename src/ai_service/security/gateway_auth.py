"""Signed request context between the Nest gateway and this service.

Wire format (Nest must produce exactly this):

    payload  = {"userId": "...", "role": "customer|vendor|admin", "vendorId": null|"...",
                "traceId": "...", "exp": <unix seconds>}
    encoded  = base64url( JSON(payload, sorted keys, no spaces) ) without "=" padding
    signature = hex( HMAC_SHA256(GATEWAY_HMAC_SECRET, encoded) )

    headers:  X-Internal-Context: <encoded>
              X-Internal-Signature: <signature>

The signature covers the encoded string, so both sides only need to agree on bytes,
not on JSON formatting.
"""

import base64
import hashlib
import hmac
import json
import time
from typing import Any

from ai_service.core.context import ROLES, RequestContext
from ai_service.core.errors import AuthError
from ai_service.core.flow import flow

CTX_HEADER = "X-Internal-Context"
SIG_HEADER = "X-Internal-Signature"


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def _sign(encoded: str, secret: str) -> str:
    return hmac.new(secret.encode(), encoded.encode("ascii"), hashlib.sha256).hexdigest()


def sign_context(payload: dict[str, Any], secret: str) -> tuple[str, str]:
    """Used by tests and scripts/sign_ctx.py. Nest implements the same thing in TypeScript."""
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    encoded = _b64url_encode(raw)
    return encoded, _sign(encoded, secret)


def verify_context(
    encoded: str | None,
    signature: str | None,
    secret: str,
    *,
    max_age_s: int = 300,
    now: float | None = None,
) -> RequestContext:
    if not encoded or not signature:
        raise AuthError("Missing internal context headers.")

    expected = _sign(encoded, secret)
    if not hmac.compare_digest(expected, signature):
        raise AuthError("Invalid context signature.")

    try:
        payload = json.loads(_b64url_decode(encoded))
    except (ValueError, json.JSONDecodeError) as exc:
        raise AuthError("Malformed context.") from exc

    now = time.time() if now is None else now
    try:
        exp = int(payload["exp"])
        user_id = str(payload["userId"]).strip()
        role = str(payload["role"])
    except (KeyError, TypeError, ValueError) as exc:
        raise AuthError("Context is missing required fields.") from exc

    if exp < now:
        raise AuthError("Context expired.", code="context_expired")
    if exp - now > max_age_s:
        raise AuthError("Context lifetime too long.")
    if not user_id:
        raise AuthError("Context has no user.")
    if role not in ROLES:
        raise AuthError("Unknown role.")

    vendor_id = payload.get("vendorId")
    if role == "vendor" and not vendor_id:
        raise AuthError("Vendor context requires vendorId.")

    ctx = RequestContext(
        user_id=user_id,
        role=role,  # type: ignore[arg-type]
        vendor_id=str(vendor_id) if vendor_id else None,
        trace_id=str(payload.get("traceId") or ""),
        exp=exp,
        raw_ctx=encoded,
        raw_sig=signature,
    )
    flow("verify gateway HMAC headers", inp={"X-Internal-Context": encoded, "X-Internal-Signature": "***"},
         out=ctx, next_="route handler (ctx = who is calling)")
    return ctx
