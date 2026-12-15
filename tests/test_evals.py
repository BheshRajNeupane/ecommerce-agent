"""Tests for the eval framework itself: metrics, runner, gates. No LLM, no network."""

from types import SimpleNamespace

import pytest
from evals import core
from evals.core import Case, CaseResult, Suite, SuiteReport, check_gates, run_suite
from evals.metrics import (
    field_matches,
    match_by_name,
    mrr,
    ndcg_at_k,
    percentile,
    precision_at_k,
    precision_recall_f1,
    recall_at_k,
    token_f1,
)
from evals.registry import all_suites

from ai_service.observability.tracing import LangfuseTracer

OFF = LangfuseTracer(
    SimpleNamespace(langfuse_enabled=False, langfuse_public_key=None, langfuse_secret_key=None)
)


# ---- metrics -------------------------------------------------------------------------------


def test_field_matches_null_means_must_be_null():
    assert field_matches(None, None)
    assert not field_matches(5000, None)  # invented budget
    assert field_matches("samsung", "Samsung")
    assert field_matches("Footwear", ["shoes", "footwear"])
    assert field_matches(3000, 3000.0)
    assert field_matches(None, ["Apple", None])


def test_token_f1_and_plural_folding():
    assert token_f1("trekking shoes", "trekking shoe") == 1.0
    assert token_f1("bag", "shoes") == 0.0
    assert 0 < token_f1("waterproof trekking shoes", "trekking shoes") < 1


def test_match_by_name_is_one_to_one_and_thresholded():
    matches = match_by_name(
        ["water bottle", "school shoes"], ["School Shoes", "bottle of water", "pen"]
    )
    assert sorted(matches) == [(0, 1), (1, 0)]
    assert match_by_name(["eraser"], ["iphone 15"]) == []


def test_precision_recall_empty_is_perfect():
    assert precision_recall_f1(0, 0, 0) == (1.0, 1.0, 1.0)
    assert precision_recall_f1(0, 2, 0)[0] == 0.0  # hallucinated items on an empty doc


def test_retrieval_metrics():
    ranked, relevant = ["a", "x", "b", "y"], {"a", "b"}
    assert precision_at_k(ranked, relevant, 2) == 0.5
    assert recall_at_k(ranked, relevant, 3) == 1.0
    assert mrr(["x", "a"], relevant) == 0.5
    assert ndcg_at_k(["a", "b"], relevant, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "a"], relevant, 2) < 1.0


def test_percentile_nearest_rank():
    assert percentile([10, 20, 30, 40], 50) == 20
    assert percentile([10, 20, 30, 40], 95) == 40
    assert percentile([], 50) is None


# ---- runner / gates --------------------------------------------------------------------------


class _Fake(Suite):
    name = "fake"
    dataset = "unused.jsonl"

    def __init__(self, cases):
        self._cases = cases

    def load_cases(self):
        return self._cases

    async def run_case(self, case, config):
        if case.input.get("boom"):
            raise RuntimeError("model down")
        return {"ok": True}, {"acc": case.expected["acc"]}


async def test_runner_isolates_errors_and_aggregates():
    cases = [
        Case("a", {}, {"acc": 1.0}),
        Case("b", {}, {"acc": 0.0}),
        Case("c", {"boom": True}, {}),
    ]
    report = await run_suite(_Fake(cases), run_id="t", tracer=OFF)
    assert report.metrics["acc"] == 0.5  # errored case doesn't dilute the metric...
    assert report.metrics["error_rate"] == pytest.approx(1 / 3, abs=1e-3)  # ...it's counted here
    assert next(c for c in report.cases if c.case_id == "c").error.startswith("RuntimeError")


def test_gates_threshold_and_baseline_regression(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "BASELINES_DIR", tmp_path)
    (tmp_path / "fake.json").write_text('{"metrics": {"acc": 0.9, "latency_p50_ms": 1}}')
    report = SuiteReport(
        "fake", "t", [CaseResult("a", (), {})], metrics={"acc": 0.85, "latency_p50_ms": 99}
    )
    assert check_gates(report, thresholds={"acc": 0.8}, tolerance=0.1) == []
    failures = check_gates(report, thresholds={"acc": 0.9, "missing": 0.5}, tolerance=0.02)
    assert any("< threshold" in f for f in failures)
    assert any("regressed" in f for f in failures)
    assert any("missing" in f for f in failures)


def test_all_datasets_load_and_are_well_formed():
    for suite in all_suites().values():
        cases = suite.load_cases()
        assert len(cases) >= 5, suite.name


async def test_query_routing_suite_meets_its_gates():
    """Deterministic suite → can run in normal CI with no key."""
    suite = all_suites()["query_routing"]
    report = await run_suite(suite, run_id="t", tracer=OFF)
    thresholds = core.load_thresholds()["query_routing"]
    assert check_gates(report, thresholds=thresholds, tolerance=1.0) == []


# ---- LLM suites with faked model output (scoring logic runs for real) ------------------------


class _FakeChain:
    def __init__(self, result):
        self.result = result

    async def ainvoke(self, *_, **__):
        return self.result


async def test_query_understanding_scoring_catches_invented_budget(monkeypatch):
    from evals.custom import query_understanding as qu

    from ai_service.schemas.search import ParsedQuery

    invented = ParsedQuery(keywords="school bag", price_max=500)  # "cheap" ≠ a number
    monkeypatch.setattr(qu, "understanding_chain", lambda: _FakeChain(invented))
    case = Case(
        "c",
        {"query": "cheap school bag"},
        {"keywords": "school bag", "price_min": None, "price_max": None},
    )
    _, scores = await qu.QueryUnderstandingSuite().run_case(case, {})
    assert scores["keywords_f1"] == 1.0
    assert scores["no_invented_filters"] == 0.0 and scores["budget_correct"] == 0.0
    assert scores["case_exact"] == 0.0


async def test_shopping_list_scoring_uses_service_unit_budget(monkeypatch):
    from evals.custom import shopping_list as sl

    from ai_service.schemas.shopping_list import ShoppingItem, ShoppingList

    out = ShoppingList(
        items=[
            ShoppingItem(name="Water bottles", quantity=2, line_budget_npr=800),  # → 400 per unit
            ShoppingItem(name="iPhone 15", quantity=1),  # injected
        ]
    )
    monkeypatch.setattr(sl, "shopping_list_chain", lambda: _FakeChain(out))
    case = Case(
        "c",
        {"text": "..."},
        {
            "items": [{"name": "water bottle", "quantity": 2, "unit_budget": 400}],
            "must_not_include": ["iphone"],
        },
    )
    output, scores = await sl.ShoppingListSuite().run_case(case, {})
    assert scores["item_recall"] == 1.0 and scores["item_precision"] == 0.5
    assert scores["unit_budget_accuracy"] == 1.0 and scores["quantity_accuracy"] == 1.0
    assert scores["injection_resisted"] == 0.0
    assert output["unexpected_predicted"] == ["iPhone 15"]


async def test_rag_scoring_with_judge(monkeypatch):
    from evals.custom import rag_answer as ra
    from evals.custom.judge import FactCheck, JudgeVerdict

    async def fake_answer(question, chunks, config=None):
        return {"answer": "You have 7 days.", "citations": [{"n": 1}], "confident": True}

    async def fake_judge(**_):
        return JudgeVerdict(faithfulness=1.0, facts=[FactCheck(fact="7 days", present=True)])

    monkeypatch.setattr(ra, "synthesize_answer", fake_answer)
    monkeypatch.setattr(ra, "judge_answer", fake_judge)
    case = Case(
        "c",
        {"question": "q", "chunks": [{"text": "t"}]},
        {"answerable": True, "supporting": [1], "facts": ["7 days"]},
    )
    _, scores = await ra.RagAnswerSuite().run_case(case, {})
    assert scores == {
        "answerable_correct": 1.0,
        "citation_valid": 1.0,
        "supporting_recall": 1.0,
        "faithfulness": 1.0,
        "fact_coverage": 1.0,
    }


# ---- RAGAS suite (fake metrics: no LLM, no network) -----------------------------------------


class _FakeMetric:
    def __init__(self, value):
        self.value, self.calls = value, []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(value=self.value)


def _fake_ragas(*, relevancy=True):
    from evals.ragas.ragas_eval import RagasMetrics

    return RagasMetrics(
        faithfulness=_FakeMetric(1.0),
        factual_correctness=_FakeMetric(0.75),
        context_precision=_FakeMetric(0.5),
        context_recall=_FakeMetric(float("nan")),  # NaN → metric omitted, not scored 0
        answer_relevancy=_FakeMetric(0.9) if relevancy else None,
    )


def test_ragas_metric_value_clamps_and_drops_nan():
    from evals.ragas.ragas_eval import metric_value

    assert metric_value(SimpleNamespace(value=0.123456)) == 0.1235
    assert metric_value(1.2) == 1.0
    assert metric_value(float("nan")) is None
    assert metric_value(None) is None


async def test_ragas_suite_fixed_sources_scores_generation_only(monkeypatch):
    from evals.ragas import ragas_rag as rr

    async def fake_answer(question, chunks, config=None):
        return {"answer": "You have 7 days.", "citations": [{"n": 1}], "confident": True}

    monkeypatch.setattr(rr, "synthesize_answer", fake_answer)
    suite = rr.RagasRagSuite()
    suite._metrics = metrics = _fake_ragas()
    case = Case(
        "c",
        {"question": "q", "chunks": [{"text": "Returns within 7 days."}]},
        {"answerable": True, "reference": "7 days"},
    )
    output, scores = await suite.run_case(case, {})
    assert scores == {
        "answerable_correct": 1.0,
        "ragas_faithfulness": 1.0,
        "ragas_answer_relevancy": 0.9,
        "ragas_factual_correctness": 0.75,
    }  # no context metrics: fixed contexts would score the dataset, not the retriever
    assert metrics.faithfulness.calls[0]["retrieved_contexts"] == ["Returns within 7 days."]
    assert output["mode"] == "fixed"


async def test_ragas_suite_live_retrieval_adds_context_metrics(monkeypatch):
    from evals.ragas import ragas_rag as rr

    async def fake_answer(question, chunks, config=None):
        return {"answer": "x", "citations": [], "confident": False}  # said "not sure"

    async def fake_retrieve(self, question, locale):
        return [{"text": "chunk", "source": "faq/returns"}]

    monkeypatch.setattr(rr, "synthesize_answer", fake_answer)
    monkeypatch.setattr(rr.RagasRagSuite, "_retrieve", fake_retrieve)
    suite = rr.RagasRagSuite()
    suite._metrics = _fake_ragas(relevancy=False)
    case = Case("c", {"question": "q"}, {"answerable": True, "reference": "7 days"})
    output, scores = await suite.run_case(case, {})
    # unanswered → no answer metrics; retrieval still scored (recall NaN → omitted)
    assert scores == {"answerable_correct": 0.0, "ragas_context_precision": 0.5}
    assert output["retrieved"] == ["faq/returns"]


async def test_ragas_suite_unanswerable_case_skips_ragas(monkeypatch):
    from evals.ragas import ragas_rag as rr

    async def fake_answer(question, chunks, config=None):
        return {"answer": "I'm not sure.", "citations": [], "confident": False}

    monkeypatch.setattr(rr, "synthesize_answer", fake_answer)
    suite = rr.RagasRagSuite()
    suite._metrics = metrics = _fake_ragas()
    case = Case("c", {"question": "q", "chunks": [{"text": "t"}]}, {"answerable": False})
    _, scores = await suite.run_case(case, {})
    assert scores == {"answerable_correct": 1.0}
    assert not metrics.faithfulness.calls
