# Evals

Golden sets per feature. Run in CI on prompt/model changes.

- `datasets/search_queries.jsonl` — query → expected product ids (precision@10)
- `datasets/faq_questions.jsonl` — question → expected source + answer facts
- `datasets/chat_scenarios.jsonl` — multi-turn conversations + jailbreak cases
