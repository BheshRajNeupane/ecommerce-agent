"""Dev helper: print signed gateway headers for curl (what Nest would send).

    .venv/bin/python scripts/sign_ctx.py --user-id u_123 --role customer
    → prints export lines; then:  curl -H "X-Internal-Context: $CTX" -H "X-Internal-Signature: $SIG" ...

Headers expire after GATEWAY_CTX_MAX_AGE_S (default 300 s): re-run when you get 401 context_expired.
"""

from __future__ import annotations

import argparse
import time
import uuid

from ai_service.security.gateway_auth import sign_context
from ai_service.settings import get_settings


def main() -> None:
    """argparse --user-id --role --vendor-id → headers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", default="u_123")
    parser.add_argument("--role", default="customer", choices=["customer", "vendor", "admin"])
    parser.add_argument("--vendor-id", default=None)
    parser.add_argument("--ttl", type=int, default=290, help="seconds (must be <= GATEWAY_CTX_MAX_AGE_S)")
    args = parser.parse_args()

    settings = get_settings()
    payload = {
        "userId": args.user_id,
        "role": args.role,
        "vendorId": args.vendor_id,
        "traceId": uuid.uuid4().hex[:16],
        "exp": int(time.time()) + args.ttl,
    }
    ctx, sig = sign_context(payload, settings.gateway_hmac_secret.get_secret_value())
    print(f"export CTX='{ctx}'")
    print(f"export SIG='{sig}'")


if __name__ == "__main__":
    main()
