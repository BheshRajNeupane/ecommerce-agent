"""Model prices in USD per 1M tokens.

VERIFY these against the Anthropic pricing page whenever you add or change a model.
input/output for Opus 5.5 and Haiku 5.5 are from the published table; cache_write values
assume the standard 5-minute cache write multiplier (1.25 × input) and Haiku's cache_read
assumes 0.1 × input — confirm both. Haiku 5.5 prices also change above 100K-token prompts.
"""

from dataclasses import dataclass

from ai_service.core.logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class Price:
    input: float
    output: float
    cache_read: float
    cache_write: float


PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_read=0.20, cache_write=5.00),
    "claude-haiku-5-5": Price(input=0.10, output=0.50, cache_read=0.01, cache_write=0.125),
    # Groq free tier = $0. Set paid-tier prices here if you upgrade.
    "openai/gpt-oss-120b": Price(input=0.0, output=0.0, cache_read=0.0, cache_write=0.0),
    "openai/gpt-oss-20b": Price(input=0.0, output=0.0, cache_read=0.0, cache_write=0.0),
}

_warned: set[str] = set()


def _lookup(model: str) -> Price | None:
    if model in PRICES:
        return PRICES[model]
    # Responses sometimes report a longer model string; match on prefix
    for known, price in PRICES.items():
        if model.startswith(known):
            return price
    return None


def estimate_cost(
    model: str,
    *,
    uncached_input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    price = _lookup(model)
    if price is None:
        if model not in _warned:
            _warned.add(model)
            log.warning("pricing_missing_model", model=model)
        return 0.0
    total = (
        uncached_input_tokens * price.input
        + cache_read_tokens * price.cache_read
        + cache_write_tokens * price.cache_write
        + output_tokens * price.output
    )
    return round(total / 1_000_000, 6)
