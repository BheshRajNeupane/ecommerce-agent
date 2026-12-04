import pytest

from ai_service.llm.pricing import estimate_cost
from ai_service.llm.routes import ROUTES, get_route


def test_opus_cost():
    # 1M uncached in ($4) + 1M out ($20)
    assert estimate_cost("claude-opus-5-5", uncached_input_tokens=1_000_000, output_tokens=1_000_000) == 24.0


def test_cache_reads_are_cheaper():
    full = estimate_cost("claude-opus-5-5", uncached_input_tokens=10_000, output_tokens=0)
    cached = estimate_cost("claude-opus-5-5", uncached_input_tokens=0, output_tokens=0, cache_read_tokens=10_000)
    assert cached < full / 10


def test_unknown_model_costs_zero():
    assert estimate_cost("mystery", uncached_input_tokens=100, output_tokens=100) == 0.0


def test_routes_rules():
    for name, route in ROUTES.items():
        if route.model == "claude-opus-5-5":
            # Opus 5.5 rejects forced tool_choice and can't disable thinking
            assert route.forced_tool_choice_ok is False, name
            assert route.thinking != "disabled", name
    with pytest.raises(KeyError):
        get_route("nope")
