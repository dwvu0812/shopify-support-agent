"""Shopify Admin API client — pull the live catalog and orders.

Why this exists
---------------
The repo ships with a *local* snapshot of Cotopaxi's real public catalog
(``data/products.json``, fetched 2026-11-28) and TEST orders
(``data/orders.json``). That snapshot goes stale: prices and availability
change, and real customer orders never appear in a local file. This module
is the bridge to the live store: given a Shopify Partner dev store
(free, no credit card), it reads the catalog and orders through the
Shopify REST Admin API and maps them into exactly the same normalized
shapes the rest of the app already uses (``data/products.json`` /
``data/orders.json``), so ``main.py`` needs no changes to go live.

Configuration (no token is hardcoded anywhere; there is none in this repo)
----------------------------------------------------------------------------
``SHOP_URL`` — the dev store domain, e.g. ``https://my-dev-store.myshopify.com``
``SHOPIFY_ADMIN_TOKEN`` — an Admin API access token for that store
    (Partner dashboard -> dev store -> Apps -> custom app with
    ``read_products`` and ``read_orders`` scopes, or a custom app token).

Fallback (important)
--------------------
When either variable is missing, :func:`get_client_from_env` raises
:class:`ShopifyNotConfiguredError` with the message
``"Shopify Admin API not configured"`` and the app keeps serving the
local files in ``data/``. It never pretends the local snapshot is live:
callers should surface the fallback (see :func:`sync_status`) and the
README states what is real vs. test.

API version: 2025-10, REST endpoints used:
    GET /admin/api/2025-10/products.json
    GET /admin/api/2025-10/orders.json
    GET /admin/api/2025-10/orders/{id}.json
    POST /admin/api/2025-10/graphql.json   (GraphQL — generic helper only,
        see :meth:`ShopifyAdminClient.graphql_query`; the product/order
        GraphQL queries are a TODO, REST above is the supported path)

Notes on the mapping
--------------------
- Product ``id`` is the real Shopify product id, kept as a string.
- ``price`` is the lowest variant price; ``compare_at_price`` the lowest
  non-null variant compare-at price (or ``None``).
- ``in_stock`` is ``True`` when any variant has ``available: true``.
  Shopify does not publish inventory counts through the public catalog
  or the plain product endpoints, so no stock quantity is ever invented.
- Order ``id`` is the shop-facing order name (``"#1002"`` -> ``"1002"``),
  matching the local test orders. ``status`` is mapped from Shopify's
  fulfilment state (see :func:`_map_order_status`); Shopify has no
  "delivered" fulfilment status, so a fulfilled order maps to
  ``"shipped"`` and the estimated delivery is left ``None`` unless the
  store records one.
- Orders returned by this client are real orders from the connected
  store. They are NOT test orders: :func:`sync_to_local` writes them
  without ``"test_order": true``.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Self
from urllib.parse import parse_qs, urlparse

import httpx

logger = logging.getLogger(__name__)

API_VERSION = "2025-10"
NOT_CONFIGURED_MSG = (
    "Shopify Admin API not configured: set SHOP_URL and "
    "SHOPIFY_ADMIN_TOKEN in .env (see .env.example for the free "
    "Shopify Partner dev store setup). The app falls back to the "
    "local catalog in data/ until then."
)


class ShopifyNotConfiguredError(RuntimeError):
    """Raised when SHOP_URL / SHOPIFY_ADMIN_TOKEN are not set."""


class ShopifyAPIError(RuntimeError):
    """Raised when the Admin API answers with a non-2xx status."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"Shopify Admin API error {status}: {detail}")
        self.status = status
        self.detail = detail


# ---------------------------------------------------------------------------
# Normalization: Shopify REST payload -> the repo's local shapes
# (same fields as data/products.json and data/orders.json).
# ---------------------------------------------------------------------------


def _strip_html(text: str | None) -> str:
    if not text:
        return ""
    no_tags = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(no_tags)).strip()


def _variant_prices(variants: list[dict[str, Any]]) -> list[float]:
    prices: list[float] = []
    for v in variants:
        raw_price = v.get("price")
        if not isinstance(raw_price, (int, float, str)) or raw_price == "":
            continue
        try:
            prices.append(float(raw_price))
        except (TypeError, ValueError):
            continue
    return prices


def _variant_in_stock(v: dict[str, Any]) -> bool:
    """Is one variant purchasable?

    The local snapshot fixtures carry an ``available`` flag — honor it
    when present. The live REST API does NOT send ``available`` on
    variants (verified against a real dev store 2026-12-02), so fall
    back to inventory: untracked inventory (``inventory_management``
    absent) is available, otherwise stock > 0, or overselling allowed
    (``inventory_policy == "continue"``).
    """
    if "available" in v:
        return bool(v.get("available"))
    if not v.get("inventory_management"):
        return True
    qty = v.get("inventory_quantity")
    if isinstance(qty, (int, float)) and qty > 0:
        return True
    return v.get("inventory_policy") == "continue"


def normalize_product(raw: dict[str, Any], shop_url: str) -> dict[str, Any]:
    """Map one Shopify REST product to the repo's product shape."""
    variants = raw.get("variants") or []
    prices = _variant_prices(variants)
    # Same skip-bad-values rule as prices: a missing or non-numeric
    # compare-at must not crash normalization (a live store can send
    # either), it just means "no compare-at price".
    compare_at: list[float] = []
    for v in variants:
        raw_compare = v.get("compare_at_price")
        if not isinstance(raw_compare, (int, float, str)) or raw_compare == "":
            continue
        try:
            compare_at.append(float(raw_compare))
        except (TypeError, ValueError):
            continue
    options: list[str] = []
    for opt in raw.get("options") or []:
        for value in opt.get("values") or []:
            if value not in options:
                options.append(value)
    images = raw.get("images") or []
    handle = raw.get("handle") or ""
    return {
        "id": str(raw.get("id")),
        "name": raw.get("title") or "",
        "handle": handle,
        "price": min(prices) if prices else 0.0,
        "compare_at_price": min(compare_at) if compare_at else None,
        "category": raw.get("product_type") or "",
        "description": _strip_html(raw.get("body_html")),
        "variants": [v.get("title") or "" for v in variants],
        "options": options,
        "in_stock": any(_variant_in_stock(v) for v in variants),
        "image_url": images[0].get("src") if images else None,
        "shopify_url": f"{shop_url.rstrip('/')}/products/{handle}" if handle else "",
        "vendor": raw.get("vendor") or "",
    }


def _map_order_status(raw: dict[str, Any]) -> str:
    """Map Shopify order state to the repo's status vocabulary.

    Repo statuses: processing | shipped | out_for_delivery | delivered
    | cancelled. Shopify tracks fulfilment separately from delivery, so
    "delivered" can only come from the store's own data (it is never
    inferred here) and "out_for_delivery" is not a Shopify state at all.
    """
    if raw.get("cancelled_at"):
        return "cancelled"
    fulfilment = (raw.get("fulfillment_status") or "").lower()
    if fulfilment in ("fulfilled", "partially_fulfilled", "partial"):
        return "shipped"
    return "processing"


def normalize_order(raw: dict[str, Any]) -> dict[str, Any]:
    """Map one Shopify REST order to the repo's order shape."""
    name = str(raw.get("name") or raw.get("id") or "")
    order_id = name.lstrip("#")
    customer = raw.get("customer") or {}
    first = (customer.get("first_name") or "").strip()
    last = (customer.get("last_name") or "").strip()
    items = [
        {
            "product_id": str(li.get("product_id"))
            if li.get("product_id") is not None
            else "",
            "name": li.get("title") or li.get("name") or "",
            "price": float(li.get("price") or 0.0),
            "qty": int(li.get("quantity") or 0),
        }
        for li in raw.get("line_items") or []
    ]
    total = raw.get("total_price")
    # Tracking: snapshot orders carry tracking/carrier fields directly;
    # live REST orders nest them on the order's fulfillments — the first
    # successful fulfillment with a tracking number wins (verified
    # against a real dev store 2026-12-02: without this the agent says
    # "shipped" but can never give the tracking number).
    tracking_number = raw.get("tracking_number")
    carrier = raw.get("carrier")
    if not tracking_number:
        for f in raw.get("fulfillments") or []:
            if f.get("status") in (None, "success") and f.get("tracking_number"):
                tracking_number = f.get("tracking_number")
                carrier = f.get("tracking_company") or carrier
                break
    return {
        "id": order_id,
        "customer": f"{first} {last}".strip() or "Customer",
        "status": _map_order_status(raw),
        "placed_date": (raw.get("created_at") or "")[:10],
        "estimated_delivery": None,
        "delivered_date": None,
        "carrier": carrier,
        "tracking_number": tracking_number,
        "items": items,
        "total": float(total) if total not in (None, "") else sum(
            float(i["price"]) * int(i["qty"]) for i in items
        ),
        # Real orders from a live store are NOT test orders.
        "test_order": False,
    }


def _next_page_info(link_header: str | None) -> str | None:
    """Extract the ``page_info`` cursor of ``rel="next"`` from a Link header."""
    if not link_header:
        return None
    for part in link_header.split(","):
        match = re.match(r'\s*<([^>]+)>\s*;\s*rel="next"', part)
        if match:
            values = parse_qs(urlparse(match.group(1)).query).get("page_info")
            return values[0] if values else None
    return None


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class ShopifyAdminClient:
    """Minimal REST Admin API client (API version 2025-10).

    Pass ``transport`` only in tests (``httpx.MockTransport``).

    ``trust_env=False`` is deliberate: httpx fails to construct a client
    when the environment's ``NO_PROXY`` contains a bracketed IPv6 entry
    (``[fd8b:...]`` — present on this VM), raising ``InvalidURL:
    Invalid port: ':1]'``. The client therefore does not read proxy
    settings from the environment; if the deployment needs a proxy,
    pass ``proxy="http://...:3128"`` explicitly. Same for TLS: this VM's
    egress proxy presents its own CA, so a deployment behind it must
    pass ``verify`` pointing at that CA bundle (env ``SSL_CERT_FILE``).
    """

    def __init__(
        self,
        shop_url: str,
        token: str,
        *,
        api_version: str = API_VERSION,
        transport: httpx.BaseTransport | None = None,
        proxy: str | None = None,
        verify: str | bool = True,
    ) -> None:
        if not shop_url or not token:
            raise ShopifyNotConfiguredError(NOT_CONFIGURED_MSG)
        self.shop_url = shop_url.rstrip("/")
        self.api_version = api_version
        self._client = httpx.Client(
            base_url=f"{self.shop_url}/admin/api/{api_version}",
            headers={
                "X-Shopify-Access-Token": token,
                "Content-Type": "application/json",
            },
            timeout=30.0,
            transport=transport,
            # See class docstring: httpx cannot parse this VM's NO_PROXY.
            trust_env=False,
            proxy=proxy,
            verify=verify,
        )

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        resp = self._client.get(path, params=params)
        if resp.status_code >= 400:
            raise ShopifyAPIError(resp.status_code, resp.text[:500])
        return resp.json()

    def _get_page(
        self, path: str, params: dict[str, Any] | None = None
    ) -> tuple[Any, str | None]:
        """GET one page; also return the cursor for the next page.

        Shopify REST paginates with cursors: the ``Link`` response header
        carries ``<...?page_info=CURSOR&limit=N>; rel="next"`` when more
        pages exist. Returns ``(json, next_page_info)`` with the cursor
        ``None`` on the last page or when the header is absent/malformed
        (a malformed header must not crash a lookup — it just ends the
        scan, same as the pre-pagination behaviour).
        """
        resp = self._client.get(path, params=params)
        if resp.status_code >= 400:
            raise ShopifyAPIError(resp.status_code, resp.text[:500])
        return resp.json(), _next_page_info(resp.headers.get("Link"))

    def list_products(self, limit: int = 250) -> list[dict[str, Any]]:
        """All products, normalized to the repo's product shape."""
        data = self._get("/products.json", {"limit": limit})
        return [
            normalize_product(p, self.shop_url)
            for p in data.get("products", [])
        ]

    def list_orders(self, limit: int = 50) -> list[dict[str, Any]]:
        """Recent orders, normalized to the repo's order shape."""
        data = self._get(
            "/orders.json", {"limit": limit, "status": "any"}
        )
        return [normalize_order(o) for o in data.get("orders", [])]

    def list_orders_page(
        self, limit: int = 250, page_info: str | None = None
    ) -> tuple[list[dict[str, Any]], str | None]:
        """One page of orders plus the cursor for the next page.

        With a cursor, Shopify accepts only ``limit`` (and ``fields``)
        alongside ``page_info`` — the ``status`` filter from the first
        page is encoded in the cursor itself, so it is not resent.
        """
        params: dict[str, Any] = {"limit": limit}
        if page_info:
            params["page_info"] = page_info
        else:
            params["status"] = "any"
        data, next_cursor = self._get_page("/orders.json", params)
        orders = [normalize_order(o) for o in data.get("orders", [])]
        return orders, next_cursor

    def find_order_by_display_id(
        self,
        display_id: str,
        *,
        page_size: int = 250,
        max_pages: int = 20,
    ) -> dict[str, Any] | None:
        """Find one order by display id ("1001"), paging past page one.

        The single-order REST endpoint takes Shopify's numeric id, not
        the display name customers quote, so lookup scans the order
        list. One page caps at 250 orders — a busy store's older orders
        fell off that scan and read as "not found". This follows the
        ``Link`` cursor until the order is found or pages run out,
        bounded by ``max_pages`` (default 20 pages = 5,000 orders) so a
        lookup can never walk an unbounded store history per request.
        Hitting the cap is logged and returns ``None``: the caller
        treats that as not-found and hands off to a human rather than
        guessing.
        """
        wanted = str(display_id).lstrip("#")
        cursor: str | None = None
        for _ in range(max_pages):
            orders, cursor = self.list_orders_page(page_size, cursor)
            for order in orders:
                if str(order.get("id")) == wanted:
                    return order
            if not cursor:
                return None
        logger.warning(
            "order lookup for #%s stopped at the %d-page cap "
            "(%d orders scanned); treating as not found",
            wanted,
            max_pages,
            max_pages * page_size,
        )
        return None

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        """One order by Shopify id; ``None`` when it does not exist."""
        try:
            data = self._get(f"/orders/{order_id}.json")
        except ShopifyAPIError as exc:
            if exc.status == 404:
                return None
            raise
        order = data.get("order")
        return normalize_order(order) if order else None

    def graphql_query(
        self, query: str, variables: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Generic GraphQL helper (endpoint ``/graphql.json``).

        TODO: the product/order GraphQL queries are not written yet —
        REST above is the supported path. This helper already posts a
        query correctly, so a future ``products(first: 250) { edges {
        node { id title ... } } }`` query only needs its response mapped
        through :func:`normalize_product` / :func:`normalize_order`.
        """
        resp = self._client.post(
            "/graphql.json", json={"query": query, "variables": variables or {}}
        )
        if resp.status_code >= 400:
            raise ShopifyAPIError(resp.status_code, resp.text[:500])
        payload = resp.json()
        if payload.get("errors"):
            raise ShopifyAPIError(200, json.dumps(payload["errors"])[:500])
        return payload.get("data", {})

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Wiring: env -> client, and syncing the live data into data/*.json
# ---------------------------------------------------------------------------


def get_client_from_env() -> ShopifyAdminClient:
    """Build a client from SHOP_URL + SHOPIFY_ADMIN_TOKEN.

    Raises :class:`ShopifyNotConfiguredError` ("Shopify Admin API not
    configured...") when either is missing — the caller must then fall
    back to the local files in ``data/``.

    Proxy/TLS come from the environment when present (``HTTPS_PROXY``,
    ``SSL_CERT_FILE``) and are ignored when absent, so a plain
    deployment without a proxy behaves exactly as before.
    """
    # Strip like Settings does: a whitespace-only value is blank,
    # not configured, and a padded token would fail auth as-is.
    shop_url = (os.getenv("SHOP_URL") or "").strip()
    token = (os.getenv("SHOPIFY_ADMIN_TOKEN") or "").strip()
    if not shop_url or not token:
        raise ShopifyNotConfiguredError(NOT_CONFIGURED_MSG)
    return ShopifyAdminClient(
        shop_url,
        token,
        proxy=os.getenv("HTTPS_PROXY") or None,
        verify=os.getenv("SSL_CERT_FILE") or True,
    )


def sync_status() -> dict[str, Any]:
    """Report whether the live Admin API is configured (for /ready,
    logs and the README's honesty check). Never raises."""
    configured = bool(
        (os.getenv("SHOP_URL") or "").strip()
        and (os.getenv("SHOPIFY_ADMIN_TOKEN") or "").strip()
    )
    return {
        "shopify_admin_configured": configured,
        "source": "shopify_admin_api" if configured else "local_data",
        "detail": (
            "Live Shopify Admin API (2025-10)"
            if configured
            else "Local snapshot in data/ — " + NOT_CONFIGURED_MSG
        ),
    }


def sync_to_local(
    client: ShopifyAdminClient,
    data_dir: str | Path = "data",
    *,
    shop_name: str = "Cotopaxi",
) -> dict[str, int]:
    """Pull live products + orders and write them over data/*.json.

    The written files keep the repo's shapes; orders carry
    ``"test_order": false`` because they are real store orders. The
    previous local snapshot is overwritten — keep a backup if it matters.
    Returns ``{"products": n, "orders": n}``.
    """
    base = Path(data_dir)
    base.mkdir(parents=True, exist_ok=True)
    products = client.list_products()
    orders = client.list_orders()
    (base / "products.json").write_text(
        json.dumps(
            {
                "products": products,
                "shop": {
                    "name": shop_name,
                    "currency": "USD",
                    "website": client.shop_url,
                    "returns_portal": "https://returns.cotopaxi.com",
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (base / "orders.json").write_text(
        json.dumps(
            {
                "note": "Live orders pulled from the Shopify Admin API — "
                "real customer orders, NOT test orders.",
                "orders": orders,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"products": len(products), "orders": len(orders)}
