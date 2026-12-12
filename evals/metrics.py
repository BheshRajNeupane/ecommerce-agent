"""Pure metric functions. No I/O, no LLM: fast, deterministic, unit-tested.

Text matching is intentionally simple (normalise → tokens → overlap). It is predictable,
explainable in a report, and good enough for short product names. Semantic checks
(“is this fact in the answer?”) go to the LLM judge instead.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from typing import Any

_NON_WORD = re.compile(r"[^\w\s]+", re.UNICODE)
_SPACES = re.compile(r"\s+")


# ---- text ----------------------------------------------------------------------------


def norm_text(text: str | None) -> str:
    if not text:
        return ""
    return _SPACES.sub(" ", _NON_WORD.sub(" ", text.lower())).strip()


def _stem(token: str) -> str:
    """Tiny plural folding: shoes→shoe, boxes→box, bags→bag. Not a real stemmer, on purpose."""
    if len(token) > 4 and token.endswith("es") and token[-3] in "sxz":
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokens(text: str | None) -> set[str]:
    return {_stem(t) for t in norm_text(text).split() if t}


def jaccard(a: str | None, b: str | None) -> float:
    ta, tb = tokens(a), tokens(b)
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / len(ta | tb)


def token_f1(pred: str | None, gold: str | None) -> float:
    tp, tg = tokens(pred), tokens(gold)
    if not tp and not tg:
        return 1.0
    common = len(tp & tg)
    if common == 0:
        return 0.0
    precision, recall = common / len(tp), common / len(tg)
    return 2 * precision * recall / (precision + recall)


def contains_any(text: str | None, needles: Iterable[str]) -> bool:
    t = norm_text(text)
    return any(norm_text(n) in t for n in needles if norm_text(n))


# ---- structured fields -----------------------------------------------------------------


def field_matches(pred: Any, gold: Any) -> bool:
    """gold=None → pred must be None (no invented values).
    gold=list → any acceptable value matches (case-insensitive for strings).
    numbers → exact; strings → normalised equality."""
    if gold is None:
        return pred is None or pred == ""
    options = gold if isinstance(gold, list) else [gold]
    for option in options:
        if option is None and (pred is None or pred == ""):
            return True
        if (
            isinstance(option, str)
            and isinstance(pred, str)
            and norm_text(option) == norm_text(pred)
        ):
            return True
        if (
            isinstance(option, int | float)
            and isinstance(pred, int | float)
            and float(option) == float(pred)
        ):
            return True
    return False


# ---- sets / lists ----------------------------------------------------------------------


def precision_recall_f1(
    true_positives: int, n_pred: int, n_gold: int
) -> tuple[float, float, float]:
    """Empty prediction for empty gold is perfect (e.g. 'this PDF has no items')."""
    if n_pred == 0 and n_gold == 0:
        return 1.0, 1.0, 1.0
    precision = true_positives / n_pred if n_pred else 0.0
    recall = true_positives / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def match_by_name(
    gold_names: Sequence[str], pred_names: Sequence[str], *, threshold: float = 0.5
) -> list[tuple[int, int]]:
    """Greedy one-to-one matching by token Jaccard (best pairs first).
    Returns [(gold_index, pred_index)] for pairs with similarity ≥ threshold."""
    pairs = sorted(
        (
            (jaccard(g, p), gi, pi)
            for gi, g in enumerate(gold_names)
            for pi, p in enumerate(pred_names)
        ),
        reverse=True,
    )
    used_g: set[int] = set()
    used_p: set[int] = set()
    matches: list[tuple[int, int]] = []
    for score, gi, pi in pairs:
        if score < threshold:
            break
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matches.append((gi, pi))
    return matches


# ---- retrieval (ranked ids vs. relevant ids) ---------------------------------------------


def precision_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    top = list(ranked)[:k]
    return sum(1 for r in top if r in relevant) / k if k else 0.0


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0
    return len(set(list(ranked)[:k]) & relevant) / len(relevant)


def mrr(ranked: Sequence[str], relevant: set[str]) -> float:
    for i, r in enumerate(ranked, start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Binary-relevance nDCG@k."""
    dcg = sum(
        1.0 / math.log2(i + 1) for i, r in enumerate(list(ranked)[:k], start=1) if r in relevant
    )
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


# ---- aggregation -----------------------------------------------------------------------


def mean(values: Iterable[float]) -> float | None:
    vals = list(values)
    return sum(vals) / len(vals) if vals else None


def percentile(values: Iterable[float], p: float) -> float | None:
    """Nearest-rank percentile (p in 0..100)."""
    vals = sorted(values)
    if not vals:
        return None
    rank = max(1, math.ceil(p / 100 * len(vals)))
    return vals[rank - 1]
