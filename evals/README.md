# Evals

Automated quality tests for the AI features. Unit tests check that the code runs; evals check
that the **AI output is good** and stays good when a prompt, model, or rule changes.

```
dataset (fixed inputs + expected results) → run the real component → score each case
  → aggregate per metric → gate: absolute thresholds + no regression vs. baseline → exit code
```

## Run

```bash
make eval-fast        # deterministic suites only: free, ~1 s, safe for every PR
make eval             # all suites; LLM suites need ANTHROPIC_API_KEY (else skipped)
make eval-baseline    # run all + save current scores as the new baseline

# options
PYTHONPATH=src:. .venv/bin/python -m evals.run_eval --list
PYTHONPATH=src:. .venv/bin/python -m evals.run_eval --suite shopping_list --limit 3
PYTHONPATH=src:. .venv/bin/python -m evals.run_eval --no-judge     # skip LLM-judge (cheaper)
PYTHONPATH=src:. .venv/bin/python -m evals.run_eval --strict       # CI: missing key = fail
```

Exit codes: `0` all gates passed · `1` threshold or regression failure · `2` usage error.

Outputs:
- console: metrics, gate failures, errors, and the 3 worst cases per suite
- `evals/results/<run_id>/<suite>.json`: every case with output, scores, error, latency, trace id (gitignored)
- Langfuse (if enabled): one trace per case, session = `<run_id>`, tag `eval`, scores `eval.<suite>.<metric>`.
  Includes the full LLM calls, so you can see *why* a case failed and what the run cost.

## Suites

| Suite | Component | LLM | What it catches |
|---|---|---|---|
| `query_routing` | `needs_llm()` + query normalisation | no | queries that skip the LLM but needed it (budget ignored), and LLM calls that weren't needed (wasted cost) |
| `query_understanding` | `understanding_chain` (Haiku) | yes | wrong filters; **invented** budgets/brands/colours, which silently hide products |
| `shopping_list` | `shopping_list_chain` + `prepare_document` | yes | missed or hallucinated items, quantity errors, line-vs-unit budget mistakes (scored with the service's real `unit_budget()`), prompt injection |
| `rag_answer` | `synthesize_answer` with **fixed** sources | yes + judge | answering when it should say "not sure" (and the reverse), bad citations, injected review text, unfaithful claims, missing facts |

Retrieval quality (precision@k, recall@k, MRR, nDCG) has metric functions in `metrics.py`
but **no suite yet**. It needs a golden set labelled against the real catalog and a running
index (see "Next steps"). Generation and retrieval are evaluated separately on purpose:
when quality drops, you need to know which half broke.

## Metric design rules

1. **Higher is better, range 0–1.** The exception is `*_ms` (latency): informational, never gated.
2. **Deterministic first.** Exact fields, token overlap, and set precision/recall come from plain code.
   The LLM judge is used only for semantic questions ("is this claim supported?", "is this fact conveyed?").
3. **Metrics apply only where meaningful.** E.g. `quantity_accuracy` averages only over matched items,
   and the judge runs only on answerable questions the model answered. Averages aren't diluted.
4. **Safety metrics are separate and strict** (`no_invented_filters`, `injection_resisted` = 1.0 required).
   A good average must not hide a dangerous failure.
5. **Errors are not zeros.** A crashing case is excluded from quality metrics and counted in
   `error_rate` / `no_error_rate` (gated at 1.0).

## Gates

- `thresholds.json`: absolute floor per suite/metric. Change only with a reason in the PR.
- `baselines/<suite>.json`: last accepted scores. A metric may not drop more than `--tolerance`
  (default 0.02) below it. Update with `make eval-baseline` **only** when the change is intended,
  and commit the baseline together with the change that caused it.
- Baselines are not saved for `--limit` runs (partial data).

## Dataset format (`datasets/<suite>.jsonl`, one JSON object per line)

```json
{"id": "budget-max", "input": {"query": "..."}, "expected": {"price_max": 5000, "brand": null}, "tags": ["budget"]}
```

- `id` unique and descriptive (it appears in reports and Langfuse).
- `expected` semantics per suite are documented at the top of each `suites/<name>.py`.
  `null` means "must be null" (no invented value). A list means "any of these is acceptable".
  An omitted field is not scored.
- `tags` group cases (`security`, `budget`, `no-guess`, ...) for slicing results.
- Lines starting with `//` are ignored.

**Labels describe the correct behaviour, not what the code currently does.** A case that fails
today is a finding, not a bad label. Example: `query_routing` labels `iphone 15 pro` as not
needing the LLM; the current rules route it anyway (any digit triggers the LLM). That is a
known cost issue, recorded in the baseline.

## Adding cases (where good cases come from)

1. **Production failures first.** Every bad answer reported by a user or found in Langfuse
   (👎 feedback, `search_zero_results = 1`) becomes a case. This is the main source over time.
2. Edge cases from the prompt rules (each rule in `prompts/*.md` deserves at least one case).
3. Adversarial: prompt injection in documents/reviews, PII, empty input.

Keep datasets small and sharp (20–50 cases per suite). A few hundred well-chosen cases beat
thousands of easy ones, and each run costs money.

## Adding a suite

1. `datasets/<name>.jsonl`
2. `suites/<name>.py`: subclass `Suite`; implement `run_case(case, config)` → `(output, {metric: score})`.
   Call the **production** component and pass `config` (so the run is traced).
3. Register it in `suites/__init__.py`; add floors to `thresholds.json`; add a fake-LLM test in `tests/test_evals.py`.

## LLM-as-judge (`judge.py`)

- Route `eval_judge` (Opus, eval-only, never on the request path), prompt `prompts/rag_judge.md`,
  structured output `JudgeVerdict {unsupported_claims, faithfulness, facts[]}`.
- Limits: LLM judges are noisy and may favour their own model family. Gate on suite averages,
  never on a single case. Before trusting a new threshold, review ~20 judge verdicts by hand
  (Langfuse annotation queues work well for this).

## CI (suggested)

```yaml
pr:      make eval-fast                      # every PR, free
nightly: make eval                           # with ANTHROPIC_API_KEY secret; fails on regression
prompt/model change PRs: make eval with --strict, attach the console summary to the PR
```

## Findings so far

| Date | Suite | Finding | Action |
|---|---|---|---|
| 2026-12-12 | query_routing | `affordable shoes`, `budget phone` skipped the LLM: price-intent words were missing from the rules, so the intent was ignored (`no_under_routing` 0.929) | **Fixed**: added `affordable`, `budget`, `inexpensive`, `cheaper` → 1.0 |
| 2026-12-12 | query_routing | Any digit triggers the LLM: `iphone 15 pro`, `ps5 controller`, `32 inch tv` pay for an LLM call with no budget in them (`no_over_routing` 0.893) | Open: a cost issue only; needs a budget-aware number rule |

## Next steps

- Run the LLM suites once with a key, review failures, then `make eval-baseline`.
- Retrieval suite: label ~30 real queries → relevant product ids from the catalog, run against
  a seeded Qdrant + embedder, gate on recall@10 and nDCG@10.
- Push datasets to Langfuse Datasets to compare runs side by side in its Experiments UI.
- Chat/agent scenarios (multi-turn, tool choice, jailbreaks) once the LangGraph agents exist.
