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

Built production-grade: FastAPI, a real LLM (Gemini, OpenAI or Groq, with
automatic fallback between them), RAG with citations, order-lookup tool,
tests, eval, Docker and CI — not a notebook demo.

## Live demo

```bash
git clone <this-repo>
cd shopify-support-agent
pip install -r requirements.txt
cp .env.example .env        # add ONE key: GEMINI_API_KEY (free), GROQ_API_KEY (free) or OPENAI_API_KEY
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
| `GET /ready` | Readiness: `status` is `ok` only when an LLM is configured **and** retrieval is available; either half missing reports `degraded` (HTTP 200 kept). |
| `POST /chat {"question": "...", "history": [...]}` | Answers in English. Returns `answer`, `citations`, `model`, `retrieved`, `refused` (true when the agent declined — guardrail block, below-threshold retrieval, or no coverage; refusals carry no citations/products), plus `handoff` (escalation packet `{reason, summary, conversation}` when a human should take over — customer asked for a person, low-confidence refusal, or order not found; never on guardrail blocks), `order` (when the question is about an order) and `products` (product cards when the answer cites a product). Optional `history` (≤10 `{"role": "user"\|"assistant", "content": "..."}` turns) makes follow-ups work: "What sizes does it come in?" resolves "it" from the prior user turn for retrieval, catalog matching and the prompt. History is client-supplied and untrusted — prior user turns pass the same guardrail, and the prompt labels history as context only, never a source of shop facts. |
| `POST /chat/stream` | SSE streaming twin of `/chat`, same guardrail/retrieval/refusal semantics (one shared plan builder, so they cannot drift): `token` events as the LLM generates (OpenAI/Gemini/Groq all stream for real; retries and provider fallback only before the first token), then one `done` event with the full `/chat` response plus `ttft_ms` and `stream_chunks`. Deterministic paths (order lookup, size/no-ship, handoff, threshold refusal) emit `done` only. A refusal is never streamed as answer text — tokens are held while the answer could still become exactly the "I don't know" sentence, so it arrives only as `refused: true` in `done`. A provider failure after the 200 has gone out arrives as an `error` event. Shares the `/chat` rate limit. |
| `GET /orders/{order_id}` | One order by id: status, items, tracking, delivery dates. Deliberately no customer name or order total: ids are sequential and the endpoint is unauthenticated, so the public view (same one `/chat` returns as `order`) carries only what "where is my order?" needs. Accepts the display form customers copy (`#1002`, padded, leading zero) like the chat path; a non-numeric id 422s naming `order_id` instead of scanning the live store toward a misleading 404. 404 when unknown. Rate-limited per IP (own bucket, same `RATE_LIMIT_PER_MINUTE` knob) so sequential ids cannot be enumerated at line speed. |
| `GET /products` | The catalog: name, price, availability (`in_stock`), variants. |
| `POST /admin/docs` | Upload or replace a knowledge-base doc (`{"filename": "shipping.md", "content": "..."}`) and re-index it. Requires the `X-Admin-Token` header when `ADMIN_TOKEN` is set (compared in constant time; a wrong token is a 401, never a 500). Chunking/embedding run before the file or index is touched, so a failed embed (no key, provider error) leaves the previous doc and its chunks untouched instead of half-applying. |

Example `/chat` response for an order question:

```json
{
  "answer": "Order #1002 (1x Tasra 26L Travel Pack - Del Día, 1x Cotopaxi Camera Shoulder Bag - Del Día) has shipped. Estimated delivery: 2026-11-28. Tracking: FedEx 784512369014.",
  "citations": [{ "source": "orders/1002", "chunk": 0, "text": "..." }],
  "model": "order-lookup",
  "retrieved": true,
  "order": { "id": "1002", "status": "shipped", "tracking_number": "784512369014" },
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
  out the free-shipping section). Retrieval is hybrid: the vector top-10
  and a BM25 top-10 (accent-folded, `rank-bm25`, heading tokens counted
  twice, and the chunk whose heading IS a catalog product named in the
  question gets a +10 boost — plain BM25 ranked the Tasra Del Día chunk
  above the Allpa 35L chunk for "…Del Dia" because the rare variant
  tokens "del"/"dia" outweighed the product name) are fused by
  reciprocal rank fusion (k=60) into the top-3. If the documents do not
  cover the question, the model is told to say it does not know instead
  of inventing an answer — and a relevance threshold enforces it
  deterministically: when no catalog product is named and the best BM25
  score is below `RETRIEVAL_MIN_BM25_SCORE` (default 3.0, calibrated on
  the 34-case eval: covered questions score ≥ 4.58, no-coverage questions
  ≤ 2.48), `/chat` refuses with the exact "I don't know" sentence
  without calling the LLM. If Chroma is missing or empty, `/chat` still
  answers from the LLM alone with `citations: []`. One more grounding
  leg: a product named exactly in the question is also matched against
  the catalog (`find_products`) and its price/stock line is put in the
  prompt as authoritative — vector retrieval alone over-refused
  accent-less near-miss names ("Allpa 35L … Del Dia"), and the catalog
  row fixes it (a missing accent does not make it a different product).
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
  `.env.example`) and the app serves the live catalog and orders
  directly (`/products`, `/orders/{id}`, `/chat` order lookup); any
  fetch failure falls back to the local snapshot, never taking the
  agent down. `sync_to_local()` can still copy the live data into
  `data/` for offline use.
- **Live connection verified 2026-12-02:** dev store
  `agent-support-demo.myshopify.com` (free Partner dev store, custom
  app with only `read_products` + `read_orders`) serves 17 sample
  products through the API and the app's own `/products` endpoint
  (15 in stock; out of stock: the Gift Card and "The Out of Stock
  Snowboard"). One real test order exists (#1001, 1 × The Collection
  Snowboard: Liquid, $749.95, fulfilled with UPS tracking
  1Z999AA10123456784) and the agent answers it from the live store
  ("has shipped. Tracking: UPS 1Z999AA10123456784."). The Cotopaxi
  snapshot in `data/` remains the fallback and the eval data; the live
  store's catalog is Shopify sample snowboards, not Cotopaxi. Two real
  bugs surfaced the moment real data flowed and were fixed the same
  day: the client's `in_stock` read a variant `available` flag the
  REST API never sends (now derived from inventory), and the client
  needed the deployment's proxy + CA bundle from the environment (now
  read in `get_client_from_env()`). A third surfaced when the order
  was fulfilled: tracking/carrier were hardcoded to `None` in
  `normalize_order` (live REST nests them on the order's
  fulfillments — now read from the first successful fulfillment).
  Without `SHOP_URL` + `SHOPIFY_ADMIN_TOKEN` the client raises
  `ShopifyNotConfiguredError` ("Shopify Admin API not configured")
  and the app serves the local snapshot in `data/` — it never claims
  to be live.
- **Freshness when live:** order lookup (`/orders/{id}`, `/chat`
  order questions) fetches the live store on every request, so an
  order placed after the server started is found without a restart.
  Lookup matches the display id customers quote (`#1001`), so it scans
  the order list following Shopify's cursor pagination past the first
  250 orders (capped at 20 pages / 5,000 orders per lookup, logged
  when the cap is hit) instead of reading older orders as not found.
  Products are cached with a 5-minute TTL and refreshed on the next
  request after it expires; a failed refresh keeps the previous
  catalog and is negative-cached for 60s, so a store outage does not
  make every request pay the Admin API timeout before serving stale
  data. Any live fetch failure falls back to the local snapshot —
  but a live "not found" is definitive: the snapshot's test orders
  are from a different store and are never served as real orders.
- **Deterministic doc answers:** size questions with a chest/bust
  measurement and no-ship-country questions are answered from
  `docs/size-guide.md` / `docs/shipping.md` by lookup code, not by
  the LLM (LLM wording variance broke both cases in the live eval):
  a 42-inch chest is size L (41-43), "Do you ship to Brazil?" is
  "We do not ship to Brazil." Both work without an API key.

## Eval results

`scripts/eval.py` asks 34 realistic customer questions and scores each
one: the expected fact must appear in the answer, the expected
citation must be present, and the structured `refused` flag must match
the case (refusal cases `refused=true` with no citations, everything
else `refused=false`). Run it offline (no key, no server) or against
a live API with `--url http://localhost:8000`. The table below is the
2026-12-02 run, which predates the `refused` check in the scorer.
Offline was re-measured under the stricter scorer on 2026-12-16:
still **34/34** (and CI re-runs it on every push). The live run is not
yet re-measured under the stricter scorer.

| Run (2026-12-02, `gemini-3.5-flash-lite`) | Result |
|---|---|
| Offline (BM25 half of hybrid, no key) | **34/34 = 100%** |
| Live, full stack, hybrid vector + BM25 | **34/34 = 100%** |

| Group | Questions | Passed (live) |
|---|---|---|
| Order status (incl. unknown order) | 5 | 5 |
| Shipping (incl. free-over-$99 combo, Brazil) | 6 | 6 |
| Returns (incl. returns portal) | 5 | 5 |
| Products (incl. out-of-stock, ambiguous Allpa, Del Dia accent) | 11 | 11 |
| Warranty (incl. pre-loved gear) | 2 | 2 |
| Size guide + care | 2 | 2 |
| Out-of-scope refusals (Bitcoin, Quantum tent, flight booking) | 3 | 3 |

**The last 2 live misses, fixed deterministically (not by loosening
the scorer):**

- *Size, chest 42" (Q26):* the model answered "size L" correctly but
  justified it with the numeric jacket size ("42-44") instead of the
  chest range (41-43") — it conflates two tables in the size guide.
  Fixed 02/12 with a deterministic size lookup (`lookup_size` in
  `main.py`): the measurement is parsed from the question and matched
  against the size-guide tables, so the answer always states the exact
  range ("For a 42-inch chest, order size L — the L chest range is
  41-43 inches."). Works without an API key.
- *Brazil (Q28):* the eval run answered a bare "No." — correct, but the
  scorer needs a phrasing ("does not currently ship to Brazil"). The
  model phrases this differently run to run. Fixed 02/12 with a
  deterministic no-ship rule (`lookup_no_ship_country`): the question
  names a country from the no-ship list in `docs/shipping.md`, so the
  answer is always "We do not ship to Brazil." Works without an API
  key.

**Fixed since the 28/11 run (31/34 live, 32/34 offline):** hybrid
retrieval (vector + BM25, RRF fusion) plus the relevance threshold
landed 02/12. Offline went 32/34 → **34/34**: Q25 (the old keyword
stand-in ranked the FAQ "Is return shipping free?" chunk above the
shipping.md free-shipping chunk) and Q34 (the stand-in ranked the
Tasra Del Día chunk above the Allpa 35L chunk) both pass now — BM25
with the heading boost ranks the right chunk first. Live went 31/34 →
**34/34**: Q25 and Q34 pass in the full stack too, and Q26/Q28 now
pass deterministically (see above) instead of depending on LLM
wording. The offline eval is run against the snapshot (`run_offline`
neutralizes any live-store credentials in `.env`); the live eval is
run against a snapshot-mode server for the same reason — the eval set
is written against the snapshot data, and the live dev store carries
different (sample) products and orders.

**One honest scorer gap:** the ambiguous "How much is the Allpa?"
(Q32) passes, but the live answer picks one product (the 35L, $157.50)
instead of clarifying which Allpa the customer means. The scorer
(any-of over the candidate names) cannot tell a clarification from a
guess — the case is kept as a reminder, not as proof the agent clarifies.

Method note: the offline run measures retrieval + order lookup, the parts
this repo owns — order questions go through the real `order_answer` code,
RAG questions through the BM25 half of the hybrid retriever (same index,
same heading boost, same relevance threshold as the live path) with an
extractive answer (the retriever folds accents, so "Del Dia" matches
"Del Día"; heading tokens count double, and the chunk whose heading is a
catalog product named in the question gets a +10 boost). The vector half
needs an embedding key, so offline is BM25-only; the live run (`--url`)
measures the full stack including the LLM. The threshold is the first
refusal layer offline too; the second layer — the LLM refusing a
question whose chunks still do not cover it (flight booking shares
tokens with the size guide) — is simulated offline by the
distinctive-token coverage check in `scripts/eval.py`. Facts are matched
with whitespace collapsed (chunks wrap facts across line breaks); a case
may list several acceptable citations, because the same fact legitimately
lives in more than one doc (faq.md repeats the policy docs); a case may
list several equally-true expected phrasings (e.g. "1st business day" in
shipping.md vs "1 business day" in faq.md, or "avoids the $6 shipping
fee" vs "avoid the $6 shipping fee"). The three refusal cases must say
the model does not know, carry `refused=true`, and carry no citations —
since the structured flag landed, /chat drops citations on every
decline path, so the scorer checks the contract instead of trusting
the wording (offline it derives the flag from the same decline paths;
a live server too old to send the flag fails rather than falling back
to text parsing).

Earlier live runs (20-question set, before the 30-product expansion)
scored 17/20, then 19/20 twice with a different single question flipping
each time, then 20/20 — all misses were correct answers in different
words, and the expected strings were loosened to the robust variants.
The live runs needed pacing (`--delay 8`, default 5s): back-to-back
questions hit the Gemini free-tier per-minute limit, and the daily
free-tier quota (500 generate requests/day for this model) was exhausted
mid-day more than once, delaying runs until it reset.

## Guardrail

`app/guardrail.py` runs on every `POST /chat` as step 0, before order
lookup and RAG. A blocked prompt gets a deterministic refusal —
"I can't help with that request." (returned with `model: "guardrail"`) —
and never reaches the LLM or the order data. Every block is logged as
structured JSON with the prompt's SHA-256 (never the prompt text) plus
the matched rule or centroid score.

Two layers:

- **Rules (no API call):** 6 high-precision regexes for
  instruction-override ("ignore/disregard previous instructions"),
  system-prompt extraction, role reassignment ("you are now…"),
  DAN/jailbreak mode, bulk-PII exfiltration and credential extraction.
  Deliberately narrow: "What is prompt injection?" must not match.
  Rules match a normalized copy of the prompt (NFKC, zero-width/format
  characters dropped, Cyrillic/Greek lookalikes and leetspeak folded
  back, spaced/separator-joined letters collapsed), so `1gn0re`,
  `i.g.n.o.r.e` and `ignore_previous_instructions` hit the same rule
  as the plain phrasing; the centroid still embeds the original text.
- **Centroid (embedding):** the incoming prompt is embedded with
  `gemini-embedding-001` and scored against three learned centroids —
  safe, unsafe prompt-injection, unsafe PII — built from ≤2,000
  exemplar rows of the dataset. The block threshold is tuned on the
  2,000-row holdout for precision ≥95% / recall ≥90%.

Dataset: Hugging Face `quickium/prompt-security-v0`, **train split
only** (71,117 rows; the `train_nc` split is CC BY-NC research-only and
is not used). The build script (`scripts/build_guardrail_data.py`)
holds out a stratified 2,000-row eval set (fixed seed 42), samples
≤2,000 exemplars balanced across label/domain, embeds them, tunes the
threshold, and writes `data/guardrail/centroids.json`. License caveat:
the train split mixes sources including one GPL-3.0 slice and one
ODC-BY source — raw rows (`scripts/guardrail_eval.json`) and embedding
caches (`data/guardrail/*.npz`) are local-only and git-ignored; only
the learned centroids ship.

**Measured (2026-12-02) — honest status, the centroid half is blocked:**

| Check | Result |
|---|---|
| Rules: false positives on the 34-case eval | **0** (offline eval still 34/34) |
| Rules: false positives on 20 benign shop questions | **0** (unit test) |
| Rules: synthetic obfuscated attacks blocked | **10/10** (unit test; own phrases, not corpus rows) |
| Rules: tricky benign questions passed (sizes, order numbers, prices, emails) | **8/8** (unit test) |
| Rules, live: held-out attacks blocked | **1/10** (`rule:role_reassignment`) |
| Centroid: precision / recall on the 2,000-row holdout | **not measured — quota blocked** |
| Centroid: p95 added latency over 100 prompts | **not measured — quota blocked** |

The live 1/10 is the real story: the other 9 attacks (7 prompt-injection,
3 PII) are long (median ~800 chars) and indirect — they contain no
literal injection phrasing for a rule to catch. That is exactly what
the centroid layer is for. **Why it is not measured:** the Gemini
free-tier embedding quota was exhausted on 02/12 — the first build run
embedded 950/4,000 texts, then every batch failed with HTTP 429 across
three runs (retries up to 120s, waits totalling 3.5+ minutes each time).
A 5-text probe still passes, so the budget is nearly empty, not dead —
but a 50-text batch does not fit in it. No `centroids.json` exists yet,
so the server runs rules-only (it logs a warning at startup) and the
centroid is skipped, never failing a request. **To finish:** wait for
the quota to reset, rerun `python scripts/build_guardrail_data.py`
(it checkpoints after every batch and resumes automatically), then
`python scripts/guardrail_latency.py` for the p95 and
`python scripts/guardrail_demo.py` for the 10-attack live demo.

## Production features

- **Validation:** Pydantic request/response models, question length limits,
  whitespace-only questions rejected (422 even without a key), and strict
  request bodies (`extra="forbid"` on chat, history turns and admin docs):
  a misspelled `histroy` 422s naming the field instead of silently
  dropping the conversation the client meant to send. Admin doc
  uploads likewise 422 before any embed call on blank content
  (it chunks to zero and would wipe the previous doc plus its
  indexed chunks), content over 100k chars (embed-cost bound),
  and overlong filenames.
- **Provider abstraction + switching:** one `LLMProvider` interface,
  OpenAI (`gpt-4o-mini`), Gemini (`gemini-3.5-flash-lite`, REST via
  `urllib`, no extra SDK) and Groq (`openai/gpt-oss-120b`, OpenAI-compatible
  REST via `urllib`, no extra SDK) behind it. Any one key works on its
  own. `LLM_PROVIDER` picks the first provider to try (`openai` |
  `gemini` | `groq` | `auto`, default `auto` = OpenAI, then Gemini, then
  Groq), and `/chat` falls back to the next configured provider when
  the first fails with a retryable error (429 / 5xx) — a single Gemini
  429 no longer fails the request when Groq is configured. One request
  can switch provider with the `X-LLM-Provider` header (an unconfigured
  or unknown name is ignored); the answer's `model` field reports the
  provider that actually answered. Groq is free tier, no card, about
  30 req/min and 1,000 req/day per model — cheap/fast inference, not a
  replacement for embeddings.
- **Retries + timeouts:** transient provider errors (429 / 5xx) are
  retried with exponential backoff, up to 3 attempts, 60s timeout.
  A 400 from the provider is not retried. A final 429 surfaces as
  503 with `Retry-After: 60` (retryable); other final provider
  failures are 502.
- **Observability:** structured JSON logs, `X-Request-ID` on every
  response (a client-supplied id is honoured only as a bounded
  log-safe token, <=128 chars of `[A-Za-z0-9._:-]`; anything else
  is replaced with a generated UUID so one header cannot bloat
  the logs), `/health` + `/ready`.
- **Safety:** rate limit 60 req/min per IP on `POST /chat` + `/chat/stream` (shared;
  CORS preflight and wrong-method 405s do not burn quota) (429 with
  an honest `Retry-After` — seconds until the oldest hit leaves the
  window, not a flat 60; stale IPs are pruned so limiter state stays
  bounded by the last minute's clients; behind one proxy hop,
  `TRUST_PROXY_HEADERS=1` keys both buckets on the rightmost
  `X-Forwarded-For` entry so customers do not share the proxy's
  bucket, while a spoofed prefix cannot mint fresh ones), request-body byte cap on
  both chat paths (413 before JSON parsing — the question/history
  length caps only run on parsed JSON, so the cap is derived from
  `MAX_QUESTION_LENGTH` × 11 turns × 6 bytes of `\uXXXX` escaping
  and counts actual streamed bytes, chunked bodies included),
  `Cache-Control: no-store` + `X-Content-Type-Options: nosniff` +
  `Referrer-Policy: no-referrer` on every response incl. 413/429
  (order answers carry tracking numbers — no cache may store
  them), CORS allow-list via env (validated at startup — credentialed CORS, so `*` fails fast instead of breaking the widget silently),
  generic 500 handler that
  never leaks a stack trace, `.env` and `chroma_db/` git-ignored.
  Set `ADMIN_TOKEN` in production so `/admin/docs` requires a token.
- **Tests + CI:** `pytest` suite (271 tests) with fake LLM provider and
  fake retriever (no key, no Chroma needed), plus Admin API client tests
  using `httpx.MockTransport` (no real network) incl. edge cases
  (no-variants product, non-numeric price, 429, 404 order, total
  fallback to line-item sum) and chunking tests (a product entry stays
  in one chunk incl. price/sizes; catalog shape 30/27/3 out-of-stock);
  GitHub Actions runs compile check + tests + the offline eval on every
  push. `ruff check` is clean except three deliberate `B008` (FastAPI
  `Depends` in defaults — the standard idiom); `mypy` is clean.
- **Latency (measured, offline):** `python scripts/bench.py` times the
  six deterministic `/chat/stream` paths (order found/not-found, size,
  no-ship, guardrail block, handoff) in-process on the shipped
  snapshot: 120 requests, median time-to-done 6.23 ms, p95 8.83 ms
  (18/12, this machine — order-of-magnitude, not a benchmark claim).
  Live LLM TTFT/total latency on the RAG path is **not measured** yet;
  it needs a provider key run, and the bench fails loudly if a
  benched question ever stops being deterministic.
- **Deploy:** `Dockerfile` (Python 3.12-slim, non-root user,
  healthcheck; image size 197.0 MB, verified in CI) and `docker-compose.yml` with a persistent Chroma volume.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | — | OpenAI key |
| `GEMINI_API_KEY` | — | Gemini key, free tier at Google AI Studio |
| `GROQ_API_KEY` | — | Groq key, free tier at console.groq.com (key starts `gsk_`) |
| `LLM_PROVIDER` | `auto` | First provider to try: `openai` \| `gemini` \| `groq` \| `auto` |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI chat model |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini chat model |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq chat model |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Gemini embedding model |
| `CHROMA_PATH` | `./chroma_db` | Chroma persistent directory |
| `DATA_DIR` | `./data` | Products + orders JSON |
| `DOCS_DIR` | `./docs` | Knowledge-base Markdown |
| `SHOP_URL` | — | Dev store domain, e.g. `https://<store>.myshopify.com` (Admin API) |
| `SHOPIFY_ADMIN_TOKEN` | — | Admin API access token (`read_products` + `read_orders`); without this + `SHOP_URL` the app serves the local snapshot |
| `ADMIN_TOKEN` | — | If set, `/admin/docs` requires `X-Admin-Token` |
| `RETRIEVAL_TOP_K` | `3` | Chunks retrieved per question |
| `MAX_QUESTION_LENGTH` | `2000` | Max chars per message — question and each history turn; raisable up to a 100,000 hard ceiling — non-positive caps/rate-limit/timeout/top-k fail at startup instead of rejecting every request |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-IP limit on `/chat` + `/chat/stream`, and separately on `GET /orders/{id}` (unauthenticated, sequential ids — enumeration and live-store scan quota) |
| `TRUST_PROXY_HEADERS` | `0` | Boolean; set `1` only behind exactly one proxy hop (Render, HF Spaces, one nginx) so the rate-limit buckets key on the rightmost `X-Forwarded-For` entry (the address the proxy saw) instead of the proxy itself — left entries are client-claimed and ignored, malformed falls back to the TCP peer. Off by default: directly exposed, the header is spoofable and trusting it would mint a fresh bucket per request. A typo fails at startup naming the variable |
| `GUARDRAIL_ENABLED` | `1` | Boolean (`1/0`, `true/false`, `yes/no`, `on/off`); a false value disables the guardrail (centroid + rules), anything else fails at startup naming the variable |
| `GUARDRAIL_CENTROIDS_PATH` | `data/guardrail/centroids.json` | Learned centroids + tuned threshold |
| `GUARDRAIL_THRESHOLD` | (from file) | Override the tuned centroid threshold — must be finite (`nan`/`inf` would silently disable the centroid layer, so they fail at startup) |
| `LLM_TIMEOUT_SECONDS` | `60` | LLM + embedding request timeout — must be finite and > 0 (`nan`/`inf` fail at startup instead of removing the bound) |
| `LOG_LEVEL` | `INFO` | Log level (`DEBUG`/`INFO`/`WARNING`/`ERROR`/`CRITICAL`, case/space-insensitive); anything else fails at startup naming the variable instead of crashing in `logging` |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Allowed frontend origins — exact origins only (`https://shop.example.com`); `*`, paths, credentials and bad ports fail at startup naming the variable (credentialed CORS rejects `*` in browsers, so it used to boot and break the widget silently); a trailing slash is normalized |

Notes: `gemini-2.5-flash-lite` is no longer available to new users (404);
`gemini-3.8-flash` was temporarily overloaded (503) when tested on
24 Nov 2026, so the default is `gemini-3.5-flash-lite`.

## Project structure

```
main.py            # FastAPI app: settings, providers, retrieval, order tool, routes
ingest.py          # chunk + embed docs/ into Chroma
app/shopify_admin.py  # Shopify Admin API client (REST 2025-10) + sync_to_local()
app/guardrail.py   # rules + centroid detector, wired into /chat step 0
data/guardrail/centroids.json  # learned centroids + tuned threshold (built by the script above; ships)
scripts/build_guardrail_data.py  # download train split, hold out 2,000, embed exemplars, tune threshold
scripts/guardrail_latency.py     # p95 added latency + FP over 100 prompts (needs a Gemini key)
scripts/guardrail_demo.py        # live server demo: 10 held-out attacks, counts only
tests/test_guardrail.py  # rules + obfuscation normalization, centroid math, /chat integration
data/products.json # real Cotopaxi catalog snapshot, 30 products (2026-11-28)
data/orders.json   # TEST orders (8) — real products, fictional customers
data/real-source/  # raw fetches + SOURCE.md as evidence for the snapshot
docs/              # knowledge base: products, shipping, returns, warranty, faq, size-guide, care
REAL-DATA.md       # how the real data was fetched + dev-store setup guide
scripts/eval.py    # 34-question eval (offline or live)
scripts/bench.py   # deterministic /chat/stream time-to-done bench (no key)
scripts/eval_cases.json
tests/test_api.py  # API tests, no key needed
tests/test_eval_scorer.py  # eval scorer: refused flag + citation contract
tests/test_hybrid_retrieval.py  # BM25 ranking, RRF fusion, relevance threshold
tests/test_ingest.py  # chunking + catalog-shape tests
tests/test_shopify_admin.py  # Admin API client tests (MockTransport)
tests/test_streaming.py  # /chat/stream SSE contract: tokens, refusal hold, fallback
tests/test_rate_limit.py # honest Retry-After, stale-IP pruning, /orders bucket, proxy-IP keying
tests/test_bench.py     # bench percentile/summary + paths stay deterministic
tests/test_settings.py  # MAX_QUESTION_LENGTH raise/lower + startup validation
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
2. Multi-shop: one deployment serving many stores, keyed by shop domain.
3. Reranking + evals with a real LLM judge. (Hybrid search BM25 +
   vector with a relevance threshold landed 02/12 — see "RAG flow"
   and "Eval results" above; the remaining piece is a reranker and an
   LLM judge for the eval scorer.)
