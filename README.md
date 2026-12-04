# ai-service

Agentic AI service for the multivendor marketplace.
**FastAPI** · **LangGraph** (agents) · **LangChain** (models, tools, retrievers) · **LlamaIndex** (document ingestion + RAG) · **Qdrant** (vectors) · **PostgreSQL** (chats, cost, LangGraph memory) · **Redis** (cache, rate limits, BullMQ).

> Status: **skeleton**. Every function has its name, signature and docstring; bodies raise `NotImplementedError`.

## Who does what

| Library | Job here |
|---|---|
| FastAPI | HTTP + SSE streaming API |
| LangGraph | Agent graphs, routing, approval `interrupt()`, checkpointer (short-term memory), Store (long-term memory) |
| LangChain | `ChatAnthropic`, `@tool`, retrievers, callbacks (cost ledger, Langfuse) |
| LlamaIndex | Ingest FAQ / CMS / policy docs → chunk → embed → Qdrant; document retrieval used by `faq_lookup` |
| Qdrant | Collections: `products`, `documents`, `reviews`, `semantic_cache` |
| PostgreSQL (`ai_system` DB) | Schema `ai`: chats, messages, feedback, actions, cost, tool audit. `public`: LangGraph tables |
| Redis | Rate limits, caches, SSE resume buffer, BullMQ queues |

## Layout

```
src/ai_service/
├─ main.py · runtime.py · settings.py · cli.py
├─ api/            routes: health, chat (SSE), threads, feedback, search, ingest · deps · middleware
├─ schemas/        Pydantic DTOs (chat, thread, feedback, search)
├─ core/           logging, request context, errors
├─ security/       gateway HMAC auth, rate limit, PII redaction
├─ db/             base, session, models (chat, action, usage), repositories
├─ cache/          redis client, response cache, semantic cache, tool cache
├─ llm/            routes (model table), models (ChatAnthropic), messages, callbacks, pricing
├─ prompts/        versioned .md prompts + registry
├─ agents/         common (state, persistence, nodes, router, interrupts) · customer · vendor · admin
├─ tools/          registry, nest_client, base · customer/ vendor/ admin/
├─ rag/            embeddings, chunking, query/ (understanding, rewrite, source_selector), synthesizer, pipeline
├─ retrieval/      qdrant_client, filters, vector_search, product_retriever, keyword_search, hybrid (RRF), reranker
├─ llamaindex/     config, readers, ingestion, index, query_engine
├─ memory/         namespaces, store (profile, episodes), extract
├─ services/       chat_service, search_service, thread_service
├─ streaming/      SSE events, resume buffer
├─ workers/        BullMQ main + handlers (embed_product, index_documents, extract_memory, summarize_reviews)
└─ observability/  tracing (Langfuse), metrics
migrations/  evals/  tests/  scripts/
```

## Request flow (customer chat)

```
POST /v1/chat → get_ctx (HMAC) → rate limit → ChatService.start_turn (save user msg)
 → customer graph: load_memory → input_guard → route_intent → specialist ⇄ tools
   → [write? prepare → interrupt → user approves → commit via Nest] → output_guard
 → SSE: meta · token · tool_start · products · confirm · done
 → ChatService.persist_turn (assistant msg, tokens) · cost ledger · memory job
```

## Chat storage

| Where | What |
|---|---|
| `ai.chat_thread` | One row per conversation (owner, role, title, status, counters) |
| `ai.chat_message` | Every turn, PII-redacted, with UI blocks, tokens, model, prompt version |
| `ai.message_feedback` | Thumbs up/down per message |
| `ai.agent_action` | Approval-gated actions (proposed → approved → committed) |
| `ai.llm_call` / `ai.tool_call` | Cost ledger and tool audit |
| LangGraph checkpointer | Agent state per thread (resume, interrupts) |
| LangGraph Store | Long-term memory: profile facts, session summaries |

## Run

```bash
cp .env.example .env        # fill ANTHROPIC_API_KEY, GATEWAY_HMAC_SECRET
make up                     # postgres, redis, qdrant, embeddings, migrate, ai-api, ai-worker
make venv                   # local dev: Python 3.12 venv (3.15 lacks wheels for some deps)
```

Ports: API `8100`, Postgres `5433`, Redis `6380`, Qdrant `6333`, embeddings `8081`.

## Contracts with Nest

- **Auth headers:** `X-Internal-Context` + `X-Internal-Signature` (spec in `security/gateway_auth.py`).
- **Nest internal API:** `/internal-ai/*` endpoints called by `tools/nest_client.py`.
- **BullMQ queues Nest produces:** `ai-embed-product`, `ai-index-documents`.
