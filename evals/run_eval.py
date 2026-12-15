"""Eval CLI.

    make eval                                   # all suites (LLM suites skipped without a key)
    make eval-fast                              # deterministic suites only (no LLM, no cost)
    python -m evals.run_eval --suite shopping_list --limit 3
    python -m evals.run_eval --update-baseline  # accept current scores as the new baseline
    python -m evals.run_eval --strict           # CI: missing LLM key = failure, not skip

Exit codes: 0 = all gates passed · 1 = threshold/regression failure · 2 = usage/config error
Reports: evals/results/<run_id>/<suite>.json (per-case outputs, scores, errors, trace ids)
Langfuse: every case is a trace in session <run_id> (tag "eval") with eval.* scores.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import UTC, datetime

from ai_service.core.logging import configure_logging
from ai_service.observability.tracing import get_tracer
from ai_service.settings import get_settings
from evals.core import (
    SuiteReport,
    check_gates,
    load_thresholds,
    run_suite,
    save_baseline,
    write_report,
)
from evals.registry import all_suites


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run AI evals")
    p.add_argument("--suite", action="append", help="suite name (repeatable); default: all")
    p.add_argument("--no-llm", action="store_true", help="only suites that don't call an LLM")
    p.add_argument("--no-judge", action="store_true", help="skip LLM-as-judge metrics (cheaper)")
    p.add_argument("--limit", type=int, help="first N cases per suite (smoke runs)")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--tolerance", type=float, default=0.02, help="allowed drop vs. baseline")
    p.add_argument("--update-baseline", action="store_true")
    p.add_argument("--strict", action="store_true", help="fail instead of skipping LLM suites")
    p.add_argument("--list", action="store_true", help="list suites and exit")
    return p.parse_args()


def _print_report(report: SuiteReport) -> None:
    status = "SKIP" if report.skipped else ("PASS" if report.passed else "FAIL")
    print(f"\n[{status}] {report.suite}  ({len(report.cases)} cases)")
    if report.skipped:
        print(f"  skipped: {report.skipped}")
        return
    for name, value in sorted(report.metrics.items()):
        print(f"  {name:<28} {value}")
    for failure in report.failures:
        print(f"  ✗ {failure}")
    errors = [c for c in report.cases if c.error]
    for c in errors[:5]:
        print(f"  ! {c.case_id}: {c.error}")
    # the worst cases are what you actually read when a metric drops
    worst = sorted(
        (c for c in report.cases if not c.error and c.scores),
        key=lambda c: sum(c.scores.values()) / len(c.scores),
    )[:3]
    for c in worst:
        low = {k: v for k, v in c.scores.items() if v < 1.0}
        if low:
            print(f"  ↓ {c.case_id}: {low}")


async def _main() -> int:
    args = _parse()
    settings = get_settings()
    configure_logging(settings)
    suites = all_suites(use_judge=not args.no_judge)

    if args.list:
        for s in suites.values():
            print(f"{s.name:<22} llm={s.requires_llm!s:<5} {s.description}")
        return 0

    selected = args.suite or list(suites)
    unknown = [s for s in selected if s not in suites]
    if unknown:
        print(f"unknown suite(s): {unknown}. Use --list.", file=sys.stderr)
        return 2

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    has_llm = bool(settings.anthropic_api_key and settings.anthropic_api_key.get_secret_value())
    thresholds = load_thresholds()
    tracer = get_tracer()
    print(
        f"eval run {run_id}  langfuse={'on' if tracer.enabled else 'off'}"
        f"  llm_key={'yes' if has_llm else 'no'}"
    )

    reports: list[SuiteReport] = []
    for name in selected:
        suite = suites[name]
        if suite.requires_llm and (args.no_llm or not has_llm):
            reason = "--no-llm" if args.no_llm else "ANTHROPIC_API_KEY not set"
            report = SuiteReport(name, run_id, [], skipped=reason)
            if args.strict and not args.no_llm:
                report.skipped, report.failures = None, [f"required LLM suite not run: {reason}"]
        else:
            report = await run_suite(
                suite, run_id=run_id, tracer=tracer, concurrency=args.concurrency, limit=args.limit
            )
            report.failures = check_gates(
                report, thresholds=thresholds.get(name, {}), tolerance=args.tolerance
            )
            path = write_report(report)
            print(f"  report → {path.relative_to(path.parents[3])}")
            if args.update_baseline and not args.limit:
                print(f"  baseline → {save_baseline(report).name}")
        _print_report(report)
        reports.append(report)

    tracer.shutdown()  # flush eval traces/scores before exit
    failed = [r.suite for r in reports if r.failures]
    print(f"\n{'FAILED: ' + ', '.join(failed) if failed else 'ALL GATES PASSED'}")
    return 1 if failed else 0


def main() -> None:
    sys.exit(asyncio.run(_main()))


if __name__ == "__main__":
    main()
