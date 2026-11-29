# REAL-DATA.md — Connect a real Shopify dev store (free, no credit card)

Current state (2026-11-28): products + policies in this repo are **real Cotopaxi
data** (fetched from https://www.cotopaxi.com, see `data/real-source/SOURCE.md`).
Orders are still **test orders** (fictional customers/tracking numbers). Follow
this guide and orders become real too — the agent's `app/shopify_admin.py`
talks to your store's Admin API and falls back to the local real catalog when
no token is set.

Total time: ~15 minutes. Cost: $0. No credit card anywhere in this flow.

## Step 1 — Free Shopify Partner account

1. Go to https://partners.shopify.com and click **Join now**.
2. Sign up with your email (or Google), verify the email.
3. Complete the short profile — pick "I'm learning Shopify development" or
   "I build Shopify stores for clients". Done — the Partner Program is free.

## Step 2 — Create a free development store

1. Open the **Dev Dashboard**: https://dev.shopify.com/dashboard
   (older Partner Dashboard path also works: Partner Dashboard → **Stores** →
   **Add store** → **Create development store**).
2. **Stores** → **Create store** → choose **Dev** as the store type.
3. Name it, e.g. `cotopaxi-demo` — this sets the URL
   `cotopaxi-demo.myshopify.com`. Pick any plan (dev stores are free).
4. Tick **Start with test data** if you want Shopify's own sample products and
   orders pre-loaded, or leave it off and add products yourself (Step 3).
5. Click **Create store** and log in to the new store admin.

Limits to know: a dev store can't take real payments, and its storefront is
password-protected until a paid plan is chosen. It expires after 90 days of
inactivity — just log in once in a while to keep it alive. That is fine for
this portfolio: the agent only needs the Admin API, not a live storefront.

## Step 3 — Add products (2 minutes)

- Either keep Shopify's sample data from Step 2, or
- In the store admin: **Products** → **Add product** and create 3–5 products
  matching this repo's demo catalog (e.g. Tasra 26L Travel Pack $123.75,
  Allpa 50L Travel Pack $232.50, Sombra Sun Hoodie $52.50) with prices and a
  couple of variants each. The agent reads whatever is in the store — it does
  not need Cotopaxi's exact catalog.

## Step 4 — Create a custom app + Admin API access token

1. In the store admin: **Settings → Apps and sales channels → Develop apps**.
2. First time only: click **Allow custom app development** and confirm.
3. **Create an app** → name it `support-agent` → **Create app**.
4. **Configuration → Configure Admin API scopes** — enable exactly these:
   - `read_products` (agent reads the real catalog)
   - `read_orders` (agent looks up real orders)
5. **Save**, then **Install app** and confirm.
6. Shopify shows the **Admin API access token once** (starts with `shpat_`).
   **Copy it now** — you can't see it again. If you lose it, uninstall and
   reinstall the app to get a new one.

> Note: Shopify has been moving custom-app creation to the Dev Dashboard
> (dev.shopify.com/dashboard → **Apps → Create app**, same scopes, install on
> your store). If your admin sends you there instead, follow that path. Newer
> Dev Dashboard apps give you a **Client ID + Client secret** instead of a
> permanent `shpat_` token — in that case tell Muse and it will wire the
> OAuth token exchange into `app/shopify_admin.py` for you.

## Step 5 — Set the env vars (never commit them)

In this repo, copy `.env.example` to `.env` and fill in:

```bash
SHOP_URL=cotopaxi-demo.myshopify.com   # your store, no https://
SHOPIFY_ADMIN_TOKEN=shpat_...          # the token from Step 4
```

`.env` is git-ignored. Never paste the token into a chat, a ticket, a
screenshot, or a commit.

## Step 6 — Place test orders with the Bogus Gateway

1. In the store admin: **Settings → Payments** → **Choose third-party
   provider** → search **Bogus Gateway** → enable it.
2. Open your storefront (the password is in **Online Store → Preferences**),
   add a product to cart and check out with a test card:
   - Card number **`1`** → payment succeeds
   - Card number `2` → payment fails (to test the failure path)
   - Card number `3` → gateway error
   - Any future expiry date, any 3-digit CVV, any name.
3. Place 2–3 test orders. Shopify marks them `test: true` automatically, so
   they can never be confused with real sales.

## Step 7 — Verify the agent sees the real store

```bash
# 1. Direct API check (should return your products as JSON):
curl "https://$SHOP_URL/admin/api/2025-10/products.json" \
  -H "X-Shopify-Access-Token: $SHOPIFY_ADMIN_TOKEN"

# 2. Start the agent with the env vars loaded, then ask it:
#    "Where is order #1001?" — it should answer from the REAL order
#    you just placed, not from data/orders.json.
```

If Step 7 works, orders are real. The local `data/orders.json` test orders
stay in the repo only as the offline fallback — the agent prefers the live
store whenever `SHOPIFY_ADMIN_TOKEN` is set.

## What this unlocks

- **Portfolio proof:** "agent answers from a live Shopify store via the Admin
  API" instead of "agent answers from a local JSON file" — the exact thing
  real job postings ask for.
- **Demo:** record the Loom demo against the dev store and the order status is
  genuinely live.
- **Next level (free pilot):** the same setup on a real small shop's store
  (their staff installs your custom app, you never see their token) — see the
  outreach draft in the project report.
