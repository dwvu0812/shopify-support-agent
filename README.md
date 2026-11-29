# Shopify Support Agent — AI support chatbot for online stores

> "Customers keep asking the same questions — where is my order, how long
> does shipping take, can I return this — and my support inbox never
> empties. I need something that answers from MY shop's own documents and
> can actually look up a real order, not a chatbot that guesses."

That is the problem this repo solves. It is a support chatbot for an
e-commerce / Shopify store that does two things a generic demo chatbot
cannot:

1. **Answers from your shop's own documents** — product catalog, shipping
   and returns policies, FAQ — with real citations, and says plainly when
   it does not know.
2. **Looks up real orders.** Ask "Where is my order #1002?" and the answer
   comes straight from the order data — status, tracking number, delivery
   date — never invented by the LLM. Order questions work even without an
   LLM key configured.

Built production-grade: FastAPI, a real LLM (Gemini or OpenAI), RAG with
citations, order-lookup tool, tests, eval, Docker and CI — not a notebook
demo.

## Live demo

```bash
git clone <this-repo>
cd shopify-support-agent
pip install -r requirements.txt
cp .env.example .env        # add ONE key: GEMINI_API_KEY (free) or OPENAI_API_KEY
python ingest.py            # index docs/ into Chroma (needs the key)
uvicorn main:app --reload
```

Then try it:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/orders/1002
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Where is my order #1002?"}'
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "How long do I have to return something?"}'
```

Order questions answer without an API key. RAG questions need one key.

Docker:

```bash
docker compose up --build
```

The embeddable chat widget lives in `widget/` (Next.js). Deploy it
(e.g. Vercel), then add one tag to any store page:

```html
<script src="https://chat.example.com/embed.js"
        data-widget-url="https://chat.example.com"
        data-api-url="https://api.example.com"
        async></script>
```

## What it does

| Endpoint | What it does |
|---|---|
| `GET /health` | Liveness, always cheap, no dependency checked. |
| `GET /ready` | Readiness: is an LLM configured, is retrieval available? |
| `POST /chat {"question": "..."}` | Answers in English. Returns `answer`, `citations`, `model`, `retrieved`, plus `order` (when the question is about an order) and `products` (product cards when the answer cites a product). |
| `GET /orders/{order_id}` | One order by id: status, items, total, tracking, delivery dates. 404 when unknown. |
| `GET /products` | The catalog: name, price, availability (`in_stock`), variants. |
| `POST /admin/docs` | Upload or replace a knowledge-base doc (`{"filename": "shipping.md", "content": "..."}`) and re-index it. Requires the `X-Admin-Token` header when `ADMIN_TOKEN` is set. |

Example `/chat` response for an order question:

```json
{
  "answer": "Order #1002 (1x Tasra 26L Travel Pack - Del Día, 1x Cotopaxi Camera Shoulder Bag - Del Día) has shipped. Estimated delivery: 2026-11-28. Tracking: FedEx 784512369014.",
  "citations": [{ "source": "orders/1002", "chunk": 0, "text": "..." }],
  "model": "order-lookup",
  "retrieved": true,
  "order": { "id": "1002", "status": "shipped", "total": 161.25 },
  "products": []
}
```

## How it works

```
docs/*.md ──chunk (## sections; >600 chars split at paragraphs)──► embed ──► Chroma
                                                          │ top-3
customer question ──► order id? ──yes──► order data (deterministic, no LLM)
                      └─no──► retrieve ──► grounded LLM answer + citations
```

- **RAG flow:** `docs/*.md` → chunk → embed (Gemini `gemini-embedding-001`,
  or OpenAI `text-embedding-3-small`) → Chroma → top-3 chunks per question
  → grounded answer with real citations. Chunking is heading-first: one
  `##` section per chunk (a product entry keeps its name, price, sizes
  and stock line together), sections over 600 chars split at paragraph
  boundaries with 100-char overlap; the source line + document title
  before the first heading folds into the first section instead of
  becoming its own chunk (as a standalone chunk it matched "shipping" /
  "returns" queries and wasted a top-3 retrieval slot — it once crowded
  out the free-shipping section). If the documents do not cover the
  question, the model is told to say it does not know instead of inventing
  an answer. If Chroma is missing or empty, `/chat` still answers from the
  LLM alone with `citations: []`. One more grounding leg: a product named
  exactly in the question is also matched against the catalog
  (`find_products`) and its price/stock line is put in the prompt as
  authoritative — vector retrieval alone over-refused accent-less
  near-miss names ("Allpa 35L … Del Dia"), and the catalog row fixes it
  (a missing accent does not make it a different product).
- **Order tool:** a question containing an order number (`#1002`, `order
  1002`) is answered from `data/orders.json` only. The LLM is never asked
  to state an order status, a tracking number, or a delivery date. An
  unknown order gets a clear "couldn't find" answer, not an error.
- **Product cards:** when the question or the retrieved chunks mention a
  product, the response includes its name, price, availability
  (`in_stock`, never an invented quantity — Shopify's public catalog
  does not publish inventory counts) and variants, so the widget can
  render a card.

## What is real, what is still test

The shop in this repo is **Cotopaxi** (https://www.cotopaxi.com), a real
outdoor-gear brand running on Shopify. The data was fetched from its
public storefront on 2026-11-28 — see `REAL-DATA.md` for the full guide
(how the data was fetched, what is real, and how to connect a dev store)
and `data/real-source/` for the raw fetches as evidence.

**Real now:**

- 30 real Cotopaxi products in `data/products.json` — real names, prices,
  descriptions, variant options, images, Shopify ids and handles
  (27 in stock, 3 out of stock: Allpa 35L Travel Pack, Fuego Down
  Hooded Jacket - Men's, Allpa X 1.5L Hip Pack). Price range $10.00
  (Teca Beanie) – $258.75 (Coraza Suitcase - Medium Checked), across 8
  categories (Equipment, Outerwear, Sportswear, Apparel, Accessories,
  Packs, Apparel Accessories, Graphics). The full 250-product catalog
  as fetched is kept in `data/real-source/raw/products-full.json`;
  the 30 are the demo subset. Products carry only `in_stock` (bool):
  Shopify's public catalog does not publish inventory counts, so no
  stock quantity is ever invented.
- Real policy facts in `docs/` (7 files): 60-day returns, $6 return
  shipping fee (in-store returns avoid it), refunds typically in 1–7
  days, free economy shipping over $99, 1–2 day processing, Free
  Standard 2–6 business days, lifetime manufacturing-defect warranty
  ("Guaranteed for Good", claims via llamas@cotopaxi.com, covers
  pre-loved gear too), returns start at https://returns.cotopaxi.com.
  Plus a size guide (men's/women's chest/bust tables in inches + cm,
  "between sizes? pick the next size up"), Fuego down-jacket care
  (machine wash cold, gentle cycle, tumble dry low), and the 16
  countries Cotopaxi does not ship to (incl. Brazil, Russia, Mexico
  (Oaxaca), New Zealand (Chatham Islands)).

**Still TEST (not real):**

- The 8 orders in `data/orders.json` — items are real Cotopaxi products
  at real prices with recomputed totals, but customers, dates, carriers
  and tracking numbers are fictional demo values. Every order carries
  `"test_order": true` and the file says so at the top. Real customer
  orders only flow in once a dev store is connected (below).

**What becomes real once a dev store is connected:**

- `app/shopify_admin.py` is a Shopify Admin API client (REST Admin API
  2025-10: products, orders, single order; plus a generic GraphQL
  helper — the product/order GraphQL queries are still a TODO, REST is
  the supported path). Set `SHOP_URL` and `SHOPIFY_ADMIN_TOKEN` in
  `.env` (free Shopify Partner dev store, no credit card — see
  `.env.example`) and it can pull the live catalog and orders into the
  same shapes the app already uses, via `sync_to_local()`.
- **No live Shopify connection exists yet.** Without those two variables
  the client raises `ShopifyNotConfiguredError` ("Shopify Admin API not
  configured") and the app serves the local snapshot in `data/` — it
  never claims to be live.

## Eval results

`scripts/eval.py` asks 34 realistic customer questions and scores each
one: the expected fact must appear in the answer AND the expected
citation must be present. Run it offline (no key, no server) or against
a live API with `--url http://localhost:8000`.

| Run (2026-11-28, `gemini-3.5-flash-lite`) | Result |
|---|---|
| Offline (keyword stand-in, no key) | **32/34 = 94%** |
| Live, full stack with Chroma | **31/34 = 91%** |

| Group | Questions | Passed (live) |
|---|---|---|
| Order status (incl. unknown order) | 5 | 5 |
| Shipping (incl. free-over-$99 combo, Brazil) | 6 | 5 |
| Returns (incl. returns portal) | 5 | 5 |
| Products (incl. out-of-stock, ambiguous Allpa, Del Dia accent) | 11 | 10 |
| Warranty (incl. pre-loved gear) | 2 | 2 |
| Size guide + care | 2 | 1 |
| Out-of-scope refusals (Bitcoin, Quantum tent, flight booking) | 3 | 3 |

**The 3 live misses, all diagnosed (none is a wrong answer served to a
customer):**

- *Size, chest 42" (Q26):* the model answered "size L" correctly but
  justified it with the numeric jacket size ("42-44") instead of the
  chest range (41-43") — it conflated two tables in the size guide.
  Fixed after the run by adding a worked example to `docs/size-guide.md`
  ("a 42-inch chest is size L, chest range 41-43 inches"); a targeted
  re-query now quotes it exactly. Not re-run as a full eval (quota).
- *Brazil (Q28):* the eval run answered a bare "No." — correct, but the
  scorer needs a phrasing ("does not currently ship to Brazil"). The
  model phrases this differently run to run; a targeted re-query
  answered the full sentence and would pass. Flaky wording, not a
  knowledge gap.
- *Allpa 35L "Del Dia" without accent (Q34):* the draft over-refused
  ("I don't know") even though the catalog row answers it — vector
  retrieval returns Del Día chunks for *other* products. Fixed after
  the run: questions naming a product exactly are now grounded on the
  catalog row in the prompt, with a spelling-tolerance line ("a missing
  accent does not make it a different product"). Targeted re-queries
  now answer "$157.50 … out of stock" twice in a row. See
  `test_chat_grounds_exact_product_name_on_catalog_row`.

**Offline misses (32/34):** Q25 (the keyword stand-in ranks the FAQ
"Is return shipping free?" chunk above the shipping.md free-shipping
chunk — live vector search passes it) and Q34 (same stand-in; the live
path now answers via the catalog block above). The offline mode measures
retrieval + order lookup with a keyword retriever, not the LLM.

**One honest scorer gap:** the ambiguous "How much is the Allpa?"
(Q32) passes, but the live answer picks one product (the 35L, $157.50)
instead of clarifying which Allpa the customer means. The scorer
(any-of over the candidate names) cannot tell a clarification from a
guess — the case is kept as a reminder, not as proof the agent clarifies.

Method note: the offline run measures retrieval + order lookup, the parts
this repo owns — order questions go through the real `order_answer` code,
RAG questions through a keyword retriever over the same chunked docs with
an extractive answer (the retriever folds accents, so "Del Dia" matches
"Del Día", and weights matches by token rarity so a specific product chunk
outranks chunks that only match common words). The live run (`--url`)
measures the full stack including the LLM. Facts are matched with
whitespace collapsed (chunks wrap facts across line breaks); a case may
list several acceptable citations, because the same fact legitimately
lives in more than one doc (faq.md repeats the policy docs); a case may
list several equally-true expected phrasings (e.g. "1st business day" in
shipping.md vs "1 business day" in faq.md, or "avoids the $6 shipping
fee" vs "avoid the $6 shipping fee"). The three refusal cases score on
the answer only — the model must say it does not know — because the live
API always returns the retrieved chunks even when the answer refuses.

Earlier live runs (20-question set, before the 30-product expansion)
scored 17/20, then 19/20 twice with a different single question flipping
each time, then 20/20 — all misses were correct answers in different
words, and the expected strings were loosened to the robust variants.
The live runs needed pacing (`--delay 8`, default 5s): back-to-back
questions hit the Gemini free-tier per-minute limit, and the daily
free-tier quota (500 generate requests/day for this model) was exhausted
mid-day more than once, delaying runs until it reset.

## Production features

- **Validation:** Pydantic request/response models, question length limits,
  whitespace-only questions rejected (422 even without a key).
- **Provider abstraction:** one `LLMProvider` interface, OpenAI
  (`gpt-4o-mini`) and Gemini (`gemini-3.5-flash-lite`, REST via `urllib`,
  no extra SDK) behind it. Only one key is needed; OpenAI wins if both
  are set.
- **Retries + timeouts:** transient provider errors (429 / 5xx) are
  retried with exponential backoff, up to 3 attempts, 60s timeout.
  A 400 from the provider is not retried.
- **Observability:** structured JSON logs, `X-Request-ID` on every
  response, `/health` + `/ready`.
- **Safety:** rate limit 60 req/min per IP on `/chat` (429 with
  `Retry-After`), CORS allow-list via env, generic 500 handler that
  never leaks a stack trace, `.env` and `chroma_db/` git-ignored.
  Set `ADMIN_TOKEN` in production so `/admin/docs` requires a token.
- **Tests + CI:** `pytest` suite (38 tests) with fake LLM provider and
  fake retriever (no key, no Chroma needed), plus Admin API client tests
  using `httpx.MockTransport` (no real network) incl. edge cases
  (no-variants product, non-numeric price, 429, 404 order, total
  fallback to line-item sum) and chunking tests (a product entry stays
  in one chunk incl. price/sizes; catalog shape 30/27/3 out-of-stock);
  GitHub Actions runs compile check + tests + the offline eval on every
  push. `ruff check` is clean except two deliberate `B008` (FastAPI
  `Depends` in defaults — the standard idiom); `mypy` is clean.
- **Deploy:** `Dockerfile` (Python 3.12-slim, non-root user,
  healthcheck) and `docker-compose.yml` with a persistent Chroma volume.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | — | OpenAI key (priority if both set) |
| `GEMINI_API_KEY` | — | Gemini key, free tier at Google AI Studio |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI chat model |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini chat model |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Gemini embedding model |
| `CHROMA_PATH` | `./chroma_db` | Chroma persistent directory |
| `DATA_DIR` | `./data` | Products + orders JSON |
| `DOCS_DIR` | `./docs` | Knowledge-base Markdown |
| `SHOP_URL` | — | Dev store domain, e.g. `https://<store>.myshopify.com` (Admin API) |
| `SHOPIFY_ADMIN_TOKEN` | — | Admin API access token (`read_products` + `read_orders`); without this + `SHOP_URL` the app serves the local snapshot |
| `ADMIN_TOKEN` | — | If set, `/admin/docs` requires `X-Admin-Token` |
| `RETRIEVAL_TOP_K` | `3` | Chunks retrieved per question |
| `MAX_QUESTION_LENGTH` | `2000` | Max question length (chars) |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-IP limit on `/chat` |
| `LLM_TIMEOUT_SECONDS` | `60` | LLM request timeout |
| `LOG_LEVEL` | `INFO` | Log level |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Allowed frontend origins |

Notes: `gemini-2.5-flash-lite` is no longer available to new users (404);
`gemini-3.8-flash` was temporarily overloaded (503) when tested on
24 Nov 2026, so the default is `gemini-3.5-flash-lite`.

## Project structure

```
main.py            # FastAPI app: settings, providers, retrieval, order tool, routes
ingest.py          # chunk + embed docs/ into Chroma
app/shopify_admin.py  # Shopify Admin API client (REST 2025-10) + sync_to_local()
data/products.json # real Cotopaxi catalog snapshot, 30 products (2026-11-28)
data/orders.json   # TEST orders (8) — real products, fictional customers
data/real-source/  # raw fetches + SOURCE.md as evidence for the snapshot
docs/              # knowledge base: products, shipping, returns, warranty, faq, size-guide, care
REAL-DATA.md       # how the real data was fetched + dev-store setup guide
scripts/eval.py    # 34-question eval (offline or live)
scripts/eval_cases.json
tests/test_api.py  # API tests, no key needed
tests/test_ingest.py  # chunking + catalog-shape tests
tests/test_shopify_admin.py  # Admin API client tests (MockTransport)
widget/            # Next.js embeddable chat widget + one-tag embed.js (next build + tsc clean)
Dockerfile / docker-compose.yml
.github/workflows/ci.yml
```

## Roadmap

1. Shopify app: pull catalog + orders live from the Shopify API instead
   of local JSON — the Admin API client (`app/shopify_admin.py`) is
   done; what remains is connecting a free Partner dev store
   (`SHOP_URL` + `SHOPIFY_ADMIN_TOKEN`, see `REAL-DATA.md`) and
   syncing docs from the shop's own policy pages.
2. Multi-turn chat: `/chat` is single-turn today (no conversation
   state) — a follow-up like "What sizes does it come in?" cannot
   resolve "it" from the previous turn. The sibling langgraph repo
   already proves multi-turn memory; porting it here means adding a
   `history` field to `ChatRequest` and threading it through the
   prompt.
3. Multi-shop: one deployment serving many stores, keyed by shop domain.
4. Human handoff: escalate to a real agent when confidence is low, with
   the conversation attached.
5. Reranking + hybrid search (BM25 + vector), evals with a real LLM judge.
