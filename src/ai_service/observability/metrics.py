"""Prometheus metrics."""

from __future__ import annotations

from typing import Any

def record_latency(route: str, seconds: float) -> None:
    """Histogram."""
    raise NotImplementedError

def record_tokens(model: str, input_tokens: int, output_tokens: int) -> None:
    """Counters."""
    raise NotImplementedError

