"""Sync model prices from llm/pricing.py → Langfuse model definitions.

    python scripts/langfuse_sync_models.py            # create/update what changed
    python scripts/langfuse_sync_models.py --dry-run  # show what would change

Why: Langfuse computes cost per generation from its model table. Brand-new models may not
be in its built-in table yet, so without this their cost shows as $0. pricing.py stays the
single source of truth; run this after every price change (and in deploy pipelines).

Versioning: a price change creates a NEW definition with start_date=now. Langfuse applies
the newest definition whose start_date ≤ generation time, so old traces keep old prices.

Usage keys priced (what the LangChain CallbackHandler reports for Anthropic):
    input (uncached), output, input_cache_read, input_cache_creation
"""

import argparse
import datetime as dt
import re

from ai_service.llm.pricing import PRICES, Price
from ai_service.observability.tracing import get_tracer

PER_TOKEN = 1_000_000  # pricing.py is USD per 1M tokens; Langfuse wants USD per token


def _prices(p: Price) -> dict[str, float]:
    return {
        "input": p.input / PER_TOKEN,
        "output": p.output / PER_TOKEN,
        "input_cache_read": p.cache_read / PER_TOKEN,
        "input_cache_creation": p.cache_write / PER_TOKEN,
    }


def _current(api, name: str):  # newest custom (non-managed) definition with this name
    page, found = 1, []
    while True:
        res = api.models.list(page=page, limit=100)
        found += [m for m in res.data if m.model_name == name and not m.is_langfuse_managed]
        if page >= res.meta.total_pages:
            break
        page += 1
    return max(
        found, key=lambda m: m.start_date or dt.datetime.min.replace(tzinfo=dt.UTC), default=None
    )


def _same(model, wanted: dict[str, float]) -> bool:
    tiers = model.pricing_tiers or []
    default = next((t for t in tiers if t.is_default), None)
    have = default.prices if default else {k: v.price for k, v in (model.prices or {}).items()}
    return all(abs(have.get(k, -1) - v) < 1e-15 for k, v in wanted.items())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    tracer = get_tracer()
    if not tracer.enabled:
        raise SystemExit("Langfuse is off: set LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY in .env")
    from langfuse.api import PricingTierInput

    api = tracer.client.api
    for name, price in PRICES.items():
        wanted = _prices(price)
        existing = _current(api, name)
        if existing and _same(existing, wanted):
            print(f"= {name}: up to date")
            continue
        action = "update" if existing else "create"
        print(f"+ {name}: {action} {wanted}")
        if args.dry_run:
            continue
        api.models.create(
            model_name=name,
            # matches "claude-haiku-5-5" and dated/suffixed variants the API may report
            match_pattern=f"(?i)^{re.escape(name)}(-.*)?$",
            unit="TOKENS",
            start_date=dt.datetime.now(dt.UTC),
            pricing_tiers=[
                PricingTierInput(
                    name="Standard", is_default=True, priority=0, conditions=[], prices=wanted
                )
            ],
        )
    tracer.shutdown()


if __name__ == "__main__":
    main()
