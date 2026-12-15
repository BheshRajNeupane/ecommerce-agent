"""Eval framework: dataset → run each case → per-case scores → aggregate → gate.

    Suite.run_case(case)          ← one input, returns (output, {metric: 0..1})
    run_suite(suite)              ← concurrency, timing, error isolation, Langfuse trace per case
    SuiteReport.metrics           ← mean of each metric over the cases that have it
    check_gates(report)           ← absolute thresholds (thresholds.json)
                                    + regression vs. baseline (baselines/<suite>.json)

Conventions:
    - Every metric is "higher is better" and in [0, 1], EXCEPT names ending in "_ms"
      (latency, informational, never gated).
    - A case that raises scores 0 on nothing; it counts in `error_rate` (gated).
    - Metrics only appear on cases where they apply (e.g. quantity accuracy only on
      matched items), so averages are not diluted by "not applicable".
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig

from ai_service.observability.schema import TraceMetadata
from ai_service.observability.tracing import LangfuseTracer
from evals.metrics import mean, percentile

EVALS_DIR = Path(__file__).resolve().parent
BASELINES_DIR = EVALS_DIR / "baselines"
RESULTS_DIR = EVALS_DIR / "results"
THRESHOLDS_FILE = EVALS_DIR / "thresholds.json"


@dataclass(frozen=True, slots=True)
class Case:
    id: str
    input: dict[str, Any]
    expected: dict[str, Any]
    tags: tuple[str, ...] = ()


@dataclass(slots=True)
class CaseResult:
    case_id: str
    tags: tuple[str, ...]
    scores: dict[str, float]
    output: Any = None
    error: str | None = None
    latency_ms: float = 0.0
    trace_id: str | None = None


@dataclass(slots=True)
class SuiteReport:
    suite: str
    run_id: str
    cases: list[CaseResult]
    metrics: dict[str, float] = field(default_factory=dict)
    skipped: str | None = None
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.skipped is None and not self.failures

    def failed_cases(self, metric: str) -> list[CaseResult]:
        return [c for c in self.cases if c.error or c.scores.get(metric, 1.0) < 1.0]


class Suite(ABC):
    """One evaluated capability. Subclasses define the dataset and how to score one case."""

    name: str
    dataset: str  # file name in <folder of the suite module>/datasets/ (e.g. evals/ragas/datasets/)
    requires_llm: bool = False
    description: str = ""

    @property
    def dataset_path(self) -> Path:
        module_file = sys.modules[type(self).__module__].__file__
        return Path(module_file or ".").resolve().parent / "datasets" / self.dataset

    def load_cases(self) -> list[Case]:
        path = self.dataset_path
        cases: list[Case] = []
        for line_no, line in enumerate(path.read_text().splitlines(), start=1):
            if not line.strip() or line.lstrip().startswith("//"):
                continue
            row = json.loads(line)
            if "id" not in row or "input" not in row or "expected" not in row:
                raise ValueError(f"{path.name}:{line_no}: needs id, input, expected")
            cases.append(Case(row["id"], row["input"], row["expected"], tuple(row.get("tags", ()))))
        ids = [c.id for c in cases]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{path.name}: duplicate case ids")
        return cases

    @abstractmethod
    async def run_case(self, case: Case, config: RunnableConfig) -> tuple[Any, dict[str, float]]:
        """Run the system on one case. Return (output for the report, {metric: score in 0..1})."""

    def aggregate(self, results: list[CaseResult]) -> dict[str, float]:
        names = sorted({k for r in results for k in r.scores})
        metrics: dict[str, float] = {}
        for name in names:
            value = mean(r.scores[name] for r in results if name in r.scores)
            if value is not None:
                metrics[name] = round(value, 4)
        ok = [r.latency_ms for r in results if r.error is None]
        metrics["error_rate"] = (
            round(sum(1 for r in results if r.error) / len(results), 4) if results else 0.0
        )
        metrics["no_error_rate"] = round(1 - metrics["error_rate"], 4)
        if ok:
            metrics["latency_p50_ms"] = round(percentile(ok, 50) or 0, 1)
            metrics["latency_p95_ms"] = round(percentile(ok, 95) or 0, 1)
        return metrics


async def run_suite(
    suite: Suite,
    *,
    run_id: str,
    tracer: LangfuseTracer,
    concurrency: int = 4,
    limit: int | None = None,
) -> SuiteReport:
    cases = suite.load_cases()[:limit] if limit else suite.load_cases()
    sem = asyncio.Semaphore(concurrency)

    async def one(case: Case) -> CaseResult:
        async with sem:
            meta = TraceMetadata(
                feature="eval",
                session_id=run_id,  # all cases of one run = one Langfuse session
                extra={"suite": suite.name, "case_id": case.id},
            )
            start = time.perf_counter()
            trace_id = None
            try:
                with tracer.trace_request(f"eval.{suite.name}", meta, input=case.input) as trace:
                    trace_id = trace.trace_id
                    output, scores = await suite.run_case(case, tracer.langchain_config())
                    trace.set_output({"output": output, "scores": scores})
                for metric, value in scores.items():
                    tracer.score(f"eval.{suite.name}.{metric}", value, trace_id=trace_id)
                return CaseResult(case.id, case.tags, scores, output, None, _ms(start), trace_id)
            except Exception as exc:  # one broken case must not stop the run
                return CaseResult(
                    case.id,
                    case.tags,
                    {},
                    None,
                    f"{type(exc).__name__}: {exc}",
                    _ms(start),
                    trace_id,
                )

    results = await asyncio.gather(*(one(c) for c in cases))
    report = SuiteReport(suite.name, run_id, list(results))
    report.metrics = suite.aggregate(report.cases)
    return report


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


# ---- gates -------------------------------------------------------------------------------


def load_thresholds() -> dict[str, dict[str, float]]:
    return json.loads(THRESHOLDS_FILE.read_text()) if THRESHOLDS_FILE.exists() else {}


def load_baseline(suite: str) -> dict[str, float] | None:
    path = BASELINES_DIR / f"{suite}.json"
    return json.loads(path.read_text())["metrics"] if path.exists() else None


def check_gates(
    report: SuiteReport, *, thresholds: dict[str, float], tolerance: float
) -> list[str]:
    """Absolute floor per metric + no metric may drop more than `tolerance` below baseline."""
    failures: list[str] = []
    for metric, floor in thresholds.items():
        value = report.metrics.get(metric)
        if value is None:
            failures.append(f"{metric}: missing (no case produced it)")
        elif value < floor:
            failures.append(f"{metric}: {value:.3f} < threshold {floor:.3f}")
    baseline = load_baseline(report.suite) or {}
    for metric, base in baseline.items():
        value = report.metrics.get(metric)
        if metric.endswith("_ms") or value is None:
            continue
        if value < base - tolerance:
            failures.append(
                f"{metric}: {value:.3f} regressed from baseline {base:.3f} (tolerance {tolerance})"
            )
    return failures


def save_baseline(report: SuiteReport) -> Path:
    BASELINES_DIR.mkdir(exist_ok=True)
    path = BASELINES_DIR / f"{report.suite}.json"
    gated = {k: v for k, v in report.metrics.items() if not k.endswith("_ms")}
    path.write_text(
        json.dumps(
            {"run_id": report.run_id, "cases": len(report.cases), "metrics": gated}, indent=2
        )
        + "\n"
    )
    return path


def write_report(report: SuiteReport) -> Path:
    out_dir = RESULTS_DIR / report.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{report.suite}.json"
    path.write_text(json.dumps(asdict(report), indent=2, default=str, ensure_ascii=False) + "\n")
    return path
