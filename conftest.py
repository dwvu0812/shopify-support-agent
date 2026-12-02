"""Make the project root importable for tests (so `import main` works)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture(autouse=True)
def _no_live_shopify(monkeypatch):
    """Tests must never hit the real store: a checked-in .env (when
    present) configures SHOP_URL + SHOPIFY_ADMIN_TOKEN, so neutralize
    them here. Tests that exercise the live path set them explicitly."""
    import main

    monkeypatch.setattr(main.settings, "shop_url", None)
    monkeypatch.setattr(main.settings, "shopify_admin_token", None)
    main._live_products = None
    main._live_products_at = 0.0

