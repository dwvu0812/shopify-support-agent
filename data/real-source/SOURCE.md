# Real Data Source — Cotopaxi

## Store

**Cotopaxi** — https://www.cotopaxi.com — a real outdoor-gear brand running on
Shopify. Chosen because it matches the repos' outdoor domain and its public
catalog is accessible without any login.

## Fetched 2026-11-28

| What | Source URL | Method |
|---|---|---|
| Full catalog (250 products) | https://www.cotopaxi.com/products.json?limit=250 | Public endpoint, fetched via a text-fetch proxy (direct curl is blocked by the store's bot-protection challenge page; the JSON itself is public, no login). Raw copy saved as `raw/products-full.json`. Re-verified 2026-11-28 ~08:20 UTC via a fresh text fetch: same 250 products, same first entries (Contiguo Fleece Pullover $105.00, Camera Shoulder Bag $37.50), spot-checked handles still present (Coraza Suitcase - Medium Checked, Allpa X 1.5L Hip Pack). Direct curl re-tried the same day and got HTTP 429 (rate-limited), so the saved raw file is the evidence. |
| Shipping policy | https://www.cotopaxi.com/policies/shipping-policy and https://www.cotopaxi.com/pages/shipping | Public pages, read via text fetch |
| Refund / returns policy | https://www.cotopaxi.com/policies/refund-policy and https://www.cotopaxi.com/pages/returns | Public pages, read via text fetch |
| Warranty & repairs | https://www.cotopaxi.com/pages/warranty-repairs | Public page, fetched via text-fetch proxy |
| Men's + women's size guides | https://uk.cotopaxi.com/pages/mens-size-guide and https://uk.cotopaxi.com/pages/womens-size-guide | Cotopaxi's own size-guide pages (UK store), fetched 2026-11-28 via text fetch; raw transcripts in `raw/page-size-guide-mens.md` and `raw/page-size-guide-womens.md`. The UK pages' "return within 30 days" line is the UK store's policy and was NOT copied into the KB — the US store's window is 60 days (see returns.md). |
| Fuego down-jacket care | Care label quoted in retailer listings (Costco, Galaxus) | SECONDARY source — Cotopaxi's own product pages publish no care text. Raw notes in `raw/page-care-fuego.md`; `kb/care.md` says so explicitly. |
| Countries Cotopaxi does not ship to + international returns | https://www.cotopaxi.com/pages/returns (Returns FAQ) | Public page, fetched 2026-11-28 via search/text fetch; raw notes in `raw/page-returns-faq-intl.md`. |
| Guaranteed for Good (pre-loved coverage, trade-in) | https://www.cotopaxi.com/pages/guaranteed-for-good | Public page, fetched 2026-11-28 via search/text fetch; also confirmed on the Fuego product page. Raw notes in `raw/page-returns-faq-intl.md`. |

## What is in this package

- `products-30.json` — 30 real Cotopaxi products (27 in stock, 3 out of stock
  as of the fetch): names, real prices, real descriptions, real variant
  options, real image URLs, real Shopify product IDs and handles. Built by
  `package_products.py` from `raw/products-full.json`; the script self-checks
  by reproducing the original `products-14.json` byte-for-byte (kept as the
  audit trail). Categories: Equipment 10, Outerwear 7, Sportswear 5,
  Apparel 3, Accessories 2, Packs 1, Apparel Accessories 1, Graphics 1.
  Price range $10.00–$258.75.
- `orders-test.json` — 8 TEST orders. Items are real Cotopaxi products at
  real prices with recomputed totals. Customers, dates, carriers and tracking
  numbers are the same fictional demo values as before — these are NOT real
  customer orders, and every order carries `"test_order": true`.
- `kb/*.md` — knowledge-base docs extracted faithfully from the real policy
  pages (returns, shipping, warranty, products, FAQ, plus size-guide and
  care added 2026-11-28). Each file cites its source URL and fetch date.
  No invented facts. The one secondary source (Fuego care instructions,
  via retailer listings quoting the care label) is labeled as such in
  `kb/care.md`.
- `raw/*` — the raw fetches as evidence (full 250-product catalog JSON,
  original policy page fetches, notes on the fetch method).

## What is REAL now

- Product names, prices, descriptions, variants, images, availability
  (30 products, 2026-11-28 fetch).
- Policy facts: 60-day returns, $6 return shipping fee, free economy
  shipping over $99, 1–2 day processing, shipping methods and transit times,
  lifetime manufacturing-defect warranty ("Guaranteed for Good"), countries
  Cotopaxi does not ship to, men's/women's size charts (body measurements),
  how to measure, "between sizes? pick the next size up".

## What is STILL test (not real)

- Orders: fictional customers and tracking numbers. Real orders only flow
  through the Shopify Admin API once a dev store is connected (see
  REAL-DATA.md in the shopify repo).
- Stock quantities: Shopify's public catalog does NOT publish inventory
  counts, so products carry only `in_stock` (derived from variant
  availability), never an invented quantity.
- International shipping rates/times: Cotopaxi's public pages do NOT publish
  per-country international shipping prices or transit times, so the KB does
  not claim any — it only lists the countries Cotopaxi does not ship to at
  all, and that free economy shipping over $99 is Continental-US only.
- Payment methods: the KB contains no payment-method information (no card /
  PayPal / crypto acceptance claims) — the agent must refuse such questions
  instead of guessing.
- Product care: only the Fuego Down Hooded Jacket has care instructions in
  the KB, and only as a labeled secondary source (see above). No care claims
  are made for other products.

## Refreshing

Prices and availability change. Re-fetch `products.json` from the store and
re-run the packaging step to refresh. Do not edit prices by hand.
