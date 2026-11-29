"""Ingest chunking: one product / one policy section per chunk.

Regression test for 2026-11-28: with the old 500-char positional split,
a product's name could land in one chunk and its price/sizes in the
next, so a sizes question retrieved the wrong chunk (Encima sizes and
Cielo sizes both failed the offline eval). Chunking now splits at ``##``
headings first, so a product entry's header, price, options and stock
line stay together.
"""

from pathlib import Path

from ingest import chunk_documents, load_documents

ROOT = Path(__file__).resolve().parent.parent


def _chunk_with(chunks, heading: str) -> str:
    matches = [t for _, _, t in chunks if heading in t]
    assert matches, f"no chunk contains {heading!r}"
    return matches[0]


def test_product_entry_stays_in_one_chunk():
    docs = load_documents(ROOT / "docs")
    chunks = chunk_documents(docs)
    encima = _chunk_with(chunks, "## Encima Fleece Pullover - Men's")
    assert "$71.25" in encima
    assert "S, M, L" in encima
    cielo = _chunk_with(chunks, "## Cielo Rain Jacket - Women's")
    assert "$93.00" in cielo
    assert "XXS, XS, S, M, L, XL" in cielo


def test_out_of_stock_line_stays_with_product():
    docs = load_documents(ROOT / "docs")
    chunks = chunk_documents(docs)
    allpa_x = _chunk_with(chunks, "## Allpa X 1.5L Hip Pack")
    assert "OUT OF STOCK" in allpa_x
    assert "$42.00" in allpa_x


def test_new_docs_are_indexed():
    docs = load_documents(ROOT / "docs")
    sources = {s for s, _ in docs}
    assert sources == {
        "docs/care.md",
        "docs/faq.md",
        "docs/products.md",
        "docs/returns.md",
        "docs/shipping.md",
        "docs/size-guide.md",
        "docs/warranty.md",
    }


def test_catalog_shape_30_products_3_out_of_stock():
    """The local snapshot: 30 real products, 27 in / 3 out, no invented
    stock quantities anywhere."""
    import json

    data = json.loads((ROOT / "data" / "products.json").read_text())
    products = data["products"]
    assert len(products) == 30
    assert sum(1 for p in products if p["in_stock"]) == 27
    assert sorted(p["name"] for p in products if not p["in_stock"]) == [
        "Allpa 35L Travel Pack",
        "Allpa X 1.5L Hip Pack",
        "Fuego Down Hooded Jacket - Men's",
    ]
    assert all("stock" not in p for p in products)
    assert all(p["shopify_url"].startswith("https://www.cotopaxi.com/products/")
               for p in products)
