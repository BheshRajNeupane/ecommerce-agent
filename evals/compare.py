"""Compare two eval runs (or a run vs. the saved baseline): what got better, what broke.

    python -m evals.compare                          # latest run vs. baseline, all suites
    python -m evals.compare --suite query_routing
    python -m evals.compare 20261212T041551Z 20261212T042158Z   # run A (before) vs run B (after)

Shows:
    1. metric table: before → after, delta (▲ better, ▼ worse)
    2. per-case changes (only when comparing two runs): FIXED (was failing, now passes),
       BROKEN (was passing, now fails), and cases that exist in only one run.

A case "passes" when all its scores are 1.0 and it has no error.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from evals.core import BASELINES_DIR, RESULTS_DIR


def _runs() -> list[str]:
    return (
        sorted(p.name for p in RESULTS_DIR.iterdir() if p.is_dir()) if RESULTS_DIR.exists() else []
    )


def _load_run(run_id: str, suite: str) -> dict[str, Any] | None:
    path = RESULTS_DIR / run_id / f"{suite}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _passes(case: dict[str, Any]) -> bool:
    return not case["error"] and all(v >= 1.0 for v in case["scores"].values())


def _metric_table(before: dict[str, float], after: dict[str, float]) -> list[str]:
    lines = [f"  {'metric':<26} {'before':>8} {'after':>8} {'delta':>9}"]
    for name in sorted(set(before) | set(after)):
        b, a = before.get(name), after.get(name)
        if b is None or a is None:
            lines.append(
                f"  {name:<26} {_fmt(b):>8} {_fmt(a):>8} {'new' if b is None else 'gone':>9}"
            )
            continue
        delta = a - b
        lower_is_better = name.endswith("_ms") or name == "error_rate"
        better = delta < 0 if lower_is_better else delta > 0
        mark = "" if abs(delta) < 1e-9 else ("▲" if better else "▼")
        lines.append(f"  {name:<26} {_fmt(b):>8} {_fmt(a):>8} {delta:>+8.4f}{mark}")
    return lines


def _fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.4f}"


def _case_changes(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    b = {c["case_id"]: c for c in before["cases"]}
    a = {c["case_id"]: c for c in after["cases"]}
    lines: list[str] = []
    for cid in sorted(set(b) & set(a)):
        was, now = _passes(b[cid]), _passes(a[cid])
        if was and not now:
            low = {k: v for k, v in a[cid]["scores"].items() if v < 1.0}
            lines.append(f"  BROKEN  {cid}: {a[cid]['error'] or low}")
        elif not was and now:
            lines.append(f"  FIXED   {cid}")
    lines += [f"  NEW     {cid}" for cid in sorted(set(a) - set(b))]
    lines += [f"  REMOVED {cid}" for cid in sorted(set(b) - set(a))]
    return lines or ["  no per-case changes"]


def main() -> int:
    p = argparse.ArgumentParser(description="Compare eval runs")
    p.add_argument(
        "runs", nargs="*", help="[before_run after_run]; default: latest run vs. baseline"
    )
    p.add_argument("--suite", action="append")
    args = p.parse_args()

    runs = _runs()
    if not runs:
        print("no runs in evals/results/ yet: run `make eval-fast` first", file=sys.stderr)
        return 2
    if len(args.runs) not in (0, 2):
        print("give zero or two run ids", file=sys.stderr)
        return 2

    if args.runs:
        before_id, after_id = args.runs
        print(f"compare run {before_id} (before) → {after_id} (after)")
    else:
        before_id, after_id = None, runs[-1]
        print(f"compare baseline (before) → latest run {after_id} (after)")

    suites = args.suite or sorted(f.stem for f in (RESULTS_DIR / after_id).glob("*.json"))
    for suite in suites:
        after = _load_run(after_id, suite)
        if after is None:
            print(f"\n[{suite}] not in run {after_id}")
            continue
        if before_id:
            before = _load_run(before_id, suite)
            if before is None:
                print(f"\n[{suite}] not in run {before_id}")
                continue
            before_metrics = before["metrics"]
        else:
            path = BASELINES_DIR / f"{suite}.json"
            if not path.exists():
                print(f"\n[{suite}] no baseline yet (make eval-baseline)")
                continue
            before, before_metrics = None, json.loads(path.read_text())["metrics"]

        print(f"\n[{suite}]  cases: {len(after['cases'])}")
        print("\n".join(_metric_table(before_metrics, after["metrics"])))
        if before is not None:
            print("\n".join(_case_changes(before, after)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
