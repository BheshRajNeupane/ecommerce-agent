# Run the AI module alone (no Nest, no frontend)

Use this to test the AI service by itself. You don't need Nest, the frontend, Postgres,
Redis or Docker. Each request prints its data flow in the console.

## 1. One-time setup

```bash
cd ai-systems
make venv                 # only if .venv is missing (Python 3.12)
```

Edit `.env`:

```bash
# pick ONE provider
LLM_PROVIDER=groq                   # free tier: https://console.groq.com/keys
GROQ_API_KEY=gsk_...
# or
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

With Groq, the Claude routes in `llm/routes.py` map to Groq models (`GROQ_MODELS`):
Opus routes → `openai/gpt-oss-120b`, Haiku routes → `openai/gpt-oss-20b`.

The rest of the AI-only block is already in `.env`:

| Var | Value | Meaning |
|---|---|---|
| `FLOW_LOG` | `1` | print the data-flow trace (`0` = off) |
| `QDRANT_URL` | `:memory:` | in-process Qdrant, data lost on restart |
| `EMBED_PROVIDER` | `hash` | offline fake embeddings, no 2 GB model download |
| `RERANK_URL` | *(empty)* | no cross-encoder reranker |
| `NEST_ENABLED` | `false` | no calls to Nest. Search uses the vector side only. |
| `DEV_SKIP_AUTH` | `true` | no signed gateway headers needed (`ENV=local` only) |
| `SEED_DEMO_DATA` | `true` | loads 24 demo products, 5 FAQ docs and 4 reviews on startup |

## 2. Run

```bash
make ai-only              # = uvicorn ai_service.main:app --reload --port 8100 --app-dir src
```

Docs UI: http://localhost:8100/docs

## 3. Try it

```bash
# health: shows qdrant / embedder / anthropic_key
curl localhost:8100/health/ready

# search, short query: NO LLM (rules only)
curl -X POST localhost:8100/v1/search -H 'content-type: application/json' \
  -d '{"query":"school shoes","limit":5}'

# search, natural language: LLM query understanding (fast model) → filters
curl -X POST localhost:8100/v1/search -H 'content-type: application/json' \
  -d '{"query":"waterproof trekking shoes under 5000","limit":5}'

# vector search only (no LLM)
curl -X POST localhost:8100/v1/search/vector -H 'content-type: application/json' \
  -d '{"query":"water bottle","limit":3}'

# RAG answer with citations (strong model)
curl -X POST localhost:8100/v1/rag/ask -H 'content-type: application/json' \
  -d '{"question":"what is your return policy?"}'
curl -X POST localhost:8100/v1/rag/ask -H 'content-type: application/json' \
  -d '{"question":"is it good? what do reviews say","product_id":"p101"}'

# shopping list from text (fast-model extraction → budget maths in code → search per item)
curl -X POST localhost:8100/v1/shopping-list/text -H 'content-type: application/json' \
  -d '{"text":"School list:\n1. School shoes - Rs 2000\n2. Water bottle x2 - 1000\n3. Notebook x10 - 1500\n4. Geometry box"}'

# shopping list from PDF
curl -X POST localhost:8100/v1/shopping-list/upload -F "file=@list.pdf;type=application/pdf"

# simple tool calling: the model picks tools, our code runs them, the model answers
curl -X POST localhost:8100/v1/agent/tool-call -H 'content-type: application/json' \
  -d '{"message":"waterproof trekking shoes under 5000"}'                 # → search_products
curl -X POST localhost:8100/v1/agent/tool-call -H 'content-type: application/json' \
  -d '{"message":"I need a steel water bottle. Can I pay with eSewa?"}'   # → 2 tools in one turn
curl -X POST localhost:8100/v1/agent/tool-call -H 'content-type: application/json' \
  -d '{"message":"cheaper ones?","history":[{"role":"user","content":"school bag"},{"role":"assistant","content":"I found a 30L backpack and a kids bag."}]}'
```

Or without a server: `.venv/bin/python scripts/tool_calling_demo.py` (4 sample questions), or pass
your own: `.venv/bin/python scripts/tool_calling_demo.py "school bag under 2500"`.

To test real gateway auth, set `DEV_SKIP_AUTH=false`:

```bash
eval $(.venv/bin/python scripts/sign_ctx.py --user-id u_1 --role customer)   # valid 5 min
curl -X POST localhost:8100/v1/search -H "X-Internal-Context: $CTX" -H "X-Internal-Signature: $SIG" \
  -H 'content-type: application/json' -d '{"query":"bag"}'
```

## 4. Reading the console

Each request prints numbered **STEPs** in the order the data moves:

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 ▶ NEW REQUEST  POST /v1/search  (id f21ad5e6d4a2)   12:39:22     ← a new request starts
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  STEP 9 │ rag/query/understanding.py          ← WHICH FILE is working now
         │ understand_query result             ← WHAT it does
         │   receives:                         ← data that came IN
         │     "trekking shoes under 5000"
         │   returns:                          ← data that goes OUT (one field per line)
         │     keywords  : "trekking shoes"
         │     category  : "shoes"
         │     price_max : 5000
         │   next → hybrid search ...          ← WHERE the data goes next

 ✔ DONE  200 in 697 ms   (16 steps)            ← request finished (✘ FAILED if error)
   PATH: api/deps.py → api/routes/search.py → rag/query/understanding.py → …   ← full route of the data
```

- Empty fields (none, `[]`) are hidden. `yes`/`no` = true/false.
- `[vector of 1024 numbers]` = an embedding (text turned into numbers for Qdrant).
- `product p103 score 0.66 "…"` = one search hit. Higher score = closer match.
- `ERROR:` (red) = something failed at that step.
- `***` = a secret, never printed.
- Lines starting with a time (`12:39:22`) instead of `STEP n` come from startup, outside any request.
- Swagger (`/docs`) pre-fills `"string"`. Replace it with a real query.

## 5. Data flow per endpoint

**POST /v1/search**
```
middleware (banner) → api/deps.get_ctx (HMAC or dev user)
→ api/routes/search.smart_search
→ rag/query/rewrite.apply_term_map          "jutta" → "shoes" (no LLM)
→ rag/query/understanding.understand_query  short query: skip LLM | else chains/query.understanding_chain → Claude Haiku → ParsedQuery
→ retrieval/hybrid.build_product_search      (keyword side via Nest when NEST_ENABLED) + vector side
   → retrieval/product_retriever → rag/embeddings (embed) → retrieval/vector_search (Qdrant 'products', filters)
   → [reranker if RERANK_URL] → top_k
→ 0 hits with filters? retry without filters (fallback_used=true)
→ SearchResponse {hits:[product_id, score, source], parsed}
```

**POST /v1/rag/ask**
```
→ rag/pipeline.answer_question
→ rag/query/source_selector.select_sources   regex rules, else LLM (Haiku)
→ embed question → Qdrant 'documents' (faq_policy) and/or 'reviews' (needs product_id)
→ rag/synthesizer.synthesize_answer → chains/answer.rag_answer_chain → Claude Opus → RagAnswer
→ {answer, citations, confident, sources}
```
`products`/`orders` sources are not answered by RAG. Search and the Nest tools handle those, so you get `answer: null`.

**POST /v1/shopping-list/text | /upload**
```
[upload] rag/loaders.load_pdf (validate, PyPDFLoader) → documents_to_text
→ services/shopping_list_service.plan_from_text
→ security/redaction.redact (phone/email/card) → wrap_untrusted
→ chains/shopping_list (Claude Haiku, fallback Opus) → ShoppingList(items)
→ per item (4 at a time): unit_budget (code) → hybrid search price_max=budget
   → none? search again without the cap → "above_budget" | "not_found" | "skipped"
→ ShoppingPlan {items, warnings}
```

**POST /v1/agent/tool-call** (simple tool calling, plain LangChain loop)
```
→ tools/registry.available_tools("customer", nest_enabled)   NEST_ENABLED=false → only search_products, faq_lookup
→ agents/simple_tool_agent.run_tool_agent  (max 5 steps)
   ① model.bind_tools(tools).ainvoke(messages)      customer_chat route (Opus / gpt-oss-120b)
   ② no tool_calls?  → answer, stop
   ③ run each tool call in parallel: tool.ainvoke(tool_call, config={ctx})
      bad args / ToolException / unknown tool → error ToolMessage (model can recover)
   ④ append AIMessage + one ToolMessage per call → back to ①
→ {answer, stopped_reason, steps:[{tool,args,ok,output_preview}], product_ids, usage}
```
Response example:
```json
{"answer": "Caliber Trekking Shoes Waterproof fits your budget...",
 "stopped_reason": "final_answer",
 "steps": [{"step": 1, "tool": "search_products", "args": {"query": "waterproof trekking shoes", "max_price_npr": 5000}, "ok": true, "output_preview": "[{\"product_id\": \"p103\", ...}]"}],
 "product_ids": ["p103"],
 "usage": {"input_tokens": 2310, "output_tokens": 180, "cost_usd": 0.0128, "calls": 2}}
```
No chat history is stored yet: send earlier turns in `history`. The LangGraph version (next step)
replaces this loop with `ToolNode` + `tools_condition` + a Postgres checkpointer.

Every Claude call also prints `LLM CALL START` / `LLM CALL END` (from `llm/callbacks.FlowLLMHandler`):
route, model, tokens, estimated cost and the text or tool-call output.

## 6. Use the real embeddings later (better search quality)

`hash` embeddings match words, not meaning ("sneakers" won't find "shoes"). For real
BGE-M3 semantics:

```bash
docker compose up -d qdrant embeddings reranker     # first start downloads ~2 GB of models
```
then in `.env`:
```
QDRANT_URL=http://localhost:6333
EMBED_PROVIDER=tei
EMBED_URL=http://localhost:8081
RERANK_URL=http://localhost:8082
SEED_DEMO_DATA=false
```
and run `make seed` once (data persists in the docker volume).

## 7. See the data in Qdrant (dashboard)

`QDRANT_URL=:memory:` has no server and no dashboard. To browse the data, use the docker Qdrant:

```bash
make qdrant-only                       # docker compose up -d qdrant
# .env: QDRANT_URL=http://localhost:6333   QDRANT_API_KEY=local-dev-qdrant
make seed                              # or just start the API (SEED_DEMO_DATA=true)
open http://localhost:6333/dashboard   # paste the API key when asked → Collections → products
curl -H "api-key: local-dev-qdrant" localhost:6333/collections/products
```

`QDRANT_API_KEY` must be non-empty. docker-compose passes it to the container, and an
empty key locks Qdrant (every request gets 401).

## Not runnable yet (skeleton: `NotImplementedError`)

These need Postgres, Redis and LangGraph, which aren't written yet. They are not mounted:
`/v1/chat` (agents), `/v1/threads`, `/v1/messages/{id}/feedback`, `/v1/ingest/*`,
the BullMQ worker, memory, caches, DB repositories, `db/session.py`.
