"""Tests for app/shopify_admin.py — the Shopify Admin API client.

No real network: all HTTP goes through httpx.MockTransport with canned
Shopify REST payloads. The mapping is what is tested here — REST shape
in, the repo's normalized product/order shapes out.
"""

import httpx
import pytest

from app.shopify_admin import (
    ShopifyAdminClient,
    ShopifyAPIError,
    ShopifyNotConfiguredError,
    get_client_from_env,
    normalize_order,
    normalize_product,
    sync_status,
    sync_to_local,
)

SHOP_URL = "https://cotopaxi-dev.myshopify.com"

REST_PRODUCT = {
    "id": 7919992406077,
    "title": "Tasra 26L Travel Pack - Del Día",
    "handle": "tasra-26l-travel-pack-del-dia",
    "product_type": "Equipment",
    "vendor": "Cotopaxi",
    "body_html": "<p>A carry-on travel pack.</p>",
    "variants": [
        {"title": "Del Día", "price": "123.75", "compare_at_price": "165.00",
         "available": True},
    ],
    "options": [{"name": "Color", "values": ["Del Día"]}],
    "images": [{"src": "https://cdn.shopify.com/s/files/1/img.png"}],
}

REST_PRODUCT_OOS = {
    "id": 7804268511293,
    "title": "Allpa 35L Travel Pack",
    "handle": "allpa-35l-travel-pack-7",
    "product_type": "Equipment",
    "vendor": "Cotopaxi",
    "body_html": "The ultimate adventure travel pack.",
    "variants": [
        {"title": "Blue Smoke", "price": "157.50", "compare_at_price": "225.00",
         "available": False},
    ],
    "options": [{"name": "Color", "values": ["Blue Smoke"]}],
    "images": [],
}

REST_ORDER = {
    "id": 555111222,
    "name": "#1002",
    "created_at": "2026-11-22T10:00:00-07:00",
    "total_price": "161.25",
    "fulfillment_status": "fulfilled",
    "cancelled_at": None,
    "customer": {"first_name": "Liam", "last_name": "Nguyen"},
    "line_items": [
        {"product_id": 7919992406077, "title": "Tasra 26L Travel Pack - Del Día",
         "price": "123.75", "quantity": 1},
        {"product_id": 7919991750717,
         "title": "Cotopaxi Camera Shoulder Bag - Del Día",
         "price": "37.50", "quantity": 1},
    ],
}


def test_normalize_product_maps_rest_shape():
    p = normalize_product(REST_PRODUCT, SHOP_URL)
    assert p["id"] == "7919992406077"  # real Shopify id, kept as a string
    assert p["name"] == "Tasra 26L Travel Pack - Del Día"
    assert p["price"] == 123.75
    assert p["compare_at_price"] == 165.0
    assert p["category"] == "Equipment"
    assert p["description"] == "A carry-on travel pack."  # HTML stripped
    assert p["in_stock"] is True
    assert "stock" not in p  # inventory counts are never invented
    assert p["shopify_url"] == (
        "https://cotopaxi-dev.myshopify.com/products/"
        "tasra-26l-travel-pack-del-dia"
    )


def test_normalize_product_out_of_stock():
    p = normalize_product(REST_PRODUCT_OOS, SHOP_URL)
    assert p["in_stock"] is False
    assert p["price"] == 157.5


def test_normalize_product_live_shape_no_available_flag():
    # Live REST variants carry no "available" key (verified 2026-12-02
    # against a real dev store): stock must come from inventory fields.
    base = {**REST_PRODUCT, "variants": [
        {"title": "Default", "price": "600.00",
         "inventory_management": "shopify",
         "inventory_quantity": 50, "inventory_policy": "deny"},
    ]}
    assert normalize_product(base, SHOP_URL)["in_stock"] is True

    oos = {**REST_PRODUCT, "variants": [
        {"title": "Default", "price": "600.00",
         "inventory_management": "shopify",
         "inventory_quantity": 0, "inventory_policy": "deny"},
    ]}
    assert normalize_product(oos, SHOP_URL)["in_stock"] is False

    oversell = {**REST_PRODUCT, "variants": [
        {"title": "Default", "price": "600.00",
         "inventory_management": "shopify",
         "inventory_quantity": 0, "inventory_policy": "continue"},
    ]}
    assert normalize_product(oversell, SHOP_URL)["in_stock"] is True


def test_normalize_order_maps_rest_shape():
    o = normalize_order(REST_ORDER)
    assert o["id"] == "1002"  # "#1002" -> "1002", matching local orders
    assert o["customer"] == "Liam Nguyen"
    assert o["status"] == "shipped"  # fulfilled -> shipped
    assert o["total"] == 161.25


def test_normalize_order_reads_tracking_from_fulfillments():
    # Live REST orders nest tracking on fulfillments (verified 2026-12-02
    # against a real dev store); the agent must surface it.
    live = {
        **REST_ORDER,
        "fulfillment_status": "fulfilled",
        "fulfillments": [
            {"status": "success", "tracking_company": "UPS",
             "tracking_number": "1Z999AA10123456784"},
        ],
    }
    o = normalize_order(live)
    assert o["status"] == "shipped"
    assert o["carrier"] == "UPS"
    assert o["tracking_number"] == "1Z999AA10123456784"
    assert len(o["items"]) == 2
    assert o["items"][0]["product_id"] == "7919992406077"
    assert o["test_order"] is False  # a live order is not a test order


def test_normalize_order_cancelled_and_processing():
    cancelled = dict(REST_ORDER, cancelled_at="2026-11-23T00:00:00-07:00")
    assert normalize_order(cancelled)["status"] == "cancelled"
    unfulfilled = dict(REST_ORDER, fulfillment_status=None)
    assert normalize_order(unfulfilled)["status"] == "processing"


def _mock_client(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Shopify-Access-Token"] == "shpat_test"
        assert "/admin/api/2025-10/" in str(request.url)
        if request.url.path.endswith("/products.json"):
            return httpx.Response(200, json={"products": [REST_PRODUCT]})
        if request.url.path.endswith("/orders.json"):
            return httpx.Response(200, json={"orders": [REST_ORDER]})
        if "/orders/555111222.json" in str(request.url):
            return httpx.Response(200, json={"order": REST_ORDER})
        return httpx.Response(404, json={"errors": "Not found"})

    transport = httpx.MockTransport(handler)
    return ShopifyAdminClient(SHOP_URL, "shpat_test", transport=transport)


def test_client_lists_products_and_orders(monkeypatch):
    client = _mock_client(monkeypatch)
    products = client.list_products()
    assert len(products) == 1
    assert products[0]["name"] == "Tasra 26L Travel Pack - Del Día"
    orders = client.list_orders()
    assert len(orders) == 1
    assert orders[0]["id"] == "1002"
    assert client.get_order("555111222")["status"] == "shipped"
    assert client.get_order("999999999") is None  # 404 -> None, not an error
    client.close()


def test_client_raises_on_api_error(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"errors": "Invalid API key"})

    client = ShopifyAdminClient(
        SHOP_URL, "bad-token", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(ShopifyAPIError) as exc_info:
        client.list_products()
    assert exc_info.value.status == 401
    client.close()


def test_client_requires_shop_url_and_token():
    with pytest.raises(ShopifyNotConfiguredError, match="not configured"):
        ShopifyAdminClient("", "shpat_test")
    with pytest.raises(ShopifyNotConfiguredError, match="not configured"):
        ShopifyAdminClient(SHOP_URL, "")


def test_get_client_from_env_fails_clearly_without_env(monkeypatch):
    monkeypatch.delenv("SHOP_URL", raising=False)
    monkeypatch.delenv("SHOPIFY_ADMIN_TOKEN", raising=False)
    with pytest.raises(ShopifyNotConfiguredError) as exc_info:
        get_client_from_env()
    assert "Shopify Admin API not configured" in str(exc_info.value)
    assert sync_status()["shopify_admin_configured"] is False
    assert sync_status()["source"] == "local_data"


def test_get_client_from_env_ok_when_set(monkeypatch):
    monkeypatch.setenv("SHOP_URL", SHOP_URL)
    monkeypatch.setenv("SHOPIFY_ADMIN_TOKEN", "shpat_test")
    client = get_client_from_env()
    assert client.shop_url == SHOP_URL
    assert sync_status()["shopify_admin_configured"] is True
    assert sync_status()["source"] == "shopify_admin_api"
    client.close()


def test_sync_to_local_writes_repo_shapes(monkeypatch, tmp_path):
    client = _mock_client(monkeypatch)
    counts = sync_to_local(client, tmp_path)
    assert counts == {"products": 1, "orders": 1}
    import json

    products = json.loads((tmp_path / "products.json").read_text())
    assert products["products"][0]["id"] == "7919992406077"
    assert products["shop"]["name"] == "Cotopaxi"
    orders = json.loads((tmp_path / "orders.json").read_text())
    assert orders["orders"][0]["test_order"] is False
    assert "NOT test orders" in orders["note"]
    client.close()


# --- Edge cases added 2026-11-28 (catalog grew 14 -> 30 products) ---

def test_normalize_product_no_variants():
    """A product with no variants: price 0.0, not in stock, never a crash."""
    raw = dict(REST_PRODUCT, variants=[], images=[])
    out = normalize_product(raw, SHOP_URL)
    assert out["price"] == 0.0
    assert out["compare_at_price"] is None
    assert out["in_stock"] is False
    assert out["variants"] == []
    assert out["image_url"] is None


def test_normalize_product_skips_bad_prices():
    """A non-numeric variant price is skipped, not fatal."""
    raw = dict(
        REST_PRODUCT,
        variants=[
            {"title": "Broken", "price": "not-a-price", "available": True},
            {"title": "Good", "price": "42.00", "compare_at_price": None,
             "available": True},
        ],
    )
    out = normalize_product(raw, SHOP_URL)
    assert out["price"] == 42.0
    assert out["compare_at_price"] is None
    assert out["in_stock"] is True


def test_normalize_product_no_compare_at_anywhere():
    raw = dict(
        REST_PRODUCT,
        variants=[{"title": "Del Día", "price": "123.75", "available": True}],
    )
    assert normalize_product(raw, SHOP_URL)["compare_at_price"] is None


def test_client_lists_empty_products():
    """An empty catalog is a valid answer, not an error."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"products": []})

    client = ShopifyAdminClient(
        SHOP_URL, "shpat_test", transport=httpx.MockTransport(handler)
    )
    assert client.list_products() == []
    client.close()


def test_client_raises_on_rate_limit_429():
    """A 429 surfaces as ShopifyAPIError (status kept) — the caller
    decides whether to retry; the client never swallows it."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"errors": "Too Many Requests"})

    client = ShopifyAdminClient(
        SHOP_URL, "shpat_test", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(ShopifyAPIError) as exc_info:
        client.list_products()
    assert exc_info.value.status == 429
    client.close()


def test_get_order_returns_none_on_404():
    client = _mock_client(None)
    assert client.get_order("999999999") is None
    client.close()


def test_normalize_order_total_falls_back_to_line_items():
    """No total_price from Shopify: total is the sum of line items."""
    raw = dict(REST_ORDER, total_price=None)
    out = normalize_order(raw)
    assert out["total"] == pytest.approx(123.75 + 37.50)
    assert out["test_order"] is False  # live orders are never test orders


def _paged_orders_client(pages):
    """Client serving canned order pages keyed by page_info cursor.

    ``pages`` maps cursor (None for page one) -> (orders, next_cursor).
    Records every request URL so tests can assert what was sent.
    """
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.url)
        cursor = request.url.params.get("page_info")
        orders, next_cursor = pages[cursor]
        headers = {}
        if next_cursor:
            headers["Link"] = (
                f'<https://cotopaxi-dev.myshopify.com/admin/api/2025-10/'
                f'orders.json?limit=250&page_info={next_cursor}>; '
                f'rel="next"'
            )
        return httpx.Response(200, json={"orders": orders}, headers=headers)

    client = ShopifyAdminClient(
        SHOP_URL, "shpat_test", transport=httpx.MockTransport(handler)
    )
    return client, requests


def _rest_order(number):
    return dict(REST_ORDER, id=555000000 + number, name=f"#{number}")


def test_find_order_pages_past_first_250():
    """An order older than the first page is found via the cursor, and
    the follow-up request sends page_info + limit only (Shopify rejects
    other params alongside a cursor)."""
    client, requests = _paged_orders_client({
        None: ([_rest_order(2002), _rest_order(2001)], "cursor-2"),
        "cursor-2": ([_rest_order(1001)], None),
    })
    found = client.find_order_by_display_id("1001")
    assert found is not None and found["id"] == "1001"
    assert len(requests) == 2
    assert requests[0].params.get("status") == "any"
    assert requests[1].params.get("page_info") == "cursor-2"
    assert "status" not in requests[1].params
    client.close()


def test_find_order_stops_on_first_page_hit():
    client, requests = _paged_orders_client({
        None: ([_rest_order(1001)], "cursor-2"),
        "cursor-2": ([_rest_order(1000)], None),
    })
    assert client.find_order_by_display_id("#1001")["id"] == "1001"
    assert len(requests) == 1  # no extra page fetched after the hit
    client.close()


def test_find_order_not_found_exhausts_pages():
    client, requests = _paged_orders_client({
        None: ([_rest_order(2001)], "cursor-2"),
        "cursor-2": ([_rest_order(1001)], None),
    })
    assert client.find_order_by_display_id("9999") is None
    assert len(requests) == 2
    client.close()


def test_find_order_respects_max_pages_cap():
    """A store with endless pages must not be walked forever per lookup."""
    pages = {None: ([_rest_order(3000)], "c1")}
    for i in range(1, 10):
        pages[f"c{i}"] = ([_rest_order(3000 - i)], f"c{i + 1}")
    client, requests = _paged_orders_client(pages)
    assert client.find_order_by_display_id("1001", max_pages=3) is None
    assert len(requests) == 3
    client.close()
