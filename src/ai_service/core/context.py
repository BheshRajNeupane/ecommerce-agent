from dataclasses import dataclass
from typing import Literal

Role = Literal["customer", "vendor", "admin"]
ROLES: frozenset[str] = frozenset({"customer", "vendor", "admin"})


@dataclass(frozen=True, slots=True)
class RequestContext:
    """Who is calling. Built ONLY from the gateway's signed header, never from model output.

    raw_ctx / raw_sig are the original signed headers, forwarded unchanged to Nest's
    internal API so Nest can verify the same identity.
    """

    user_id: str
    role: Role
    vendor_id: str | None
    trace_id: str
    exp: int
    raw_ctx: str
    raw_sig: str
