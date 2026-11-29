"""Index the shop knowledge base into Chroma so /chat can retrieve real citations.

Usage:
    python ingest.py              # index every .md file under docs/
    python ingest.py --reset      # wipe the collection first, then index
    python ingest.py --docs-dir docs --chroma-path ./chroma_db

How it works
------------
1. Read each ``.md`` file under ``--docs-dir`` (products, shipping,
   returns, FAQ).
2. Split it into chunks at ``##`` headings first — one product, one
   policy section, one FAQ entry per chunk — and split a section longer
   than 600 chars further at paragraph boundaries (100 chars overlap).
   A chunk that mixes several unrelated ideas ranks badly and answers
   badly; splitting mid-entry used to separate a product's name from
   its price and sizes, so size questions retrieved the wrong chunk.
   (Same topical split as the sibling repo's BM25 retriever.)
3. Embed each chunk (Gemini ``gemini-embedding-001`` if a Gemini key is
   set, otherwise OpenAI ``text-embedding-3-small``) and store it in
   Chroma with metadata ``source`` + ``chunk_index``.

``/chat`` retrieves the top-3 chunks for a question and cites them, so
an answer can always be traced back to the document it came from.
No key is ever written to disk: keys come from ``.env`` only.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("ingest")

# Imported here, not at module top, so `python ingest.py --help` works
# even before the embedding provider is configured.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from main import embed_text, settings


def load_documents(docs_dir: Path) -> list[tuple[str, str]]:
    """Return [(source_name, text)] for every .md file under docs_dir."""
    documents: list[tuple[str, str]] = []
    for path in sorted(docs_dir.rglob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            logger.warning("skip empty file: %s", path)
            continue
        documents.append((str(path.relative_to(docs_dir.parent)), text))
    return documents


def _split_sections(text: str) -> list[str]:
    """Split markdown at ``##`` headings (keeping the heading with its
    section). Text before the first heading — the source line and the
    document title, which carry no answer content — is folded into the
    first section instead of becoming its own chunk: as a standalone
    chunk it matches "shipping"/"returns" queries and wastes a top-k
    retrieval slot (it once crowded out the free-shipping section)."""
    sections: list[str] = []
    current: list[str] = []
    seen_heading = False
    for line in text.split("\n"):
        if line.startswith("## "):
            if seen_heading:
                sections.append("\n".join(current).strip())
                current = [line]
            else:
                # First heading: the preamble collected so far joins
                # this section, it is not a chunk of its own.
                seen_heading = True
                current.append(line)
        else:
            current.append(line)
    if current:
        sections.append("\n".join(current).strip())
    return [s for s in sections if s]


def chunk_documents(
    documents: list[tuple[str, str]],
    size: int = 600,
    overlap: int = 100,
) -> list[tuple[str, int, str]]:
    """Split documents into (source, chunk_index, chunk_text).

    One ``##`` section per chunk where it fits; a longer section is
    split further at paragraph boundaries. A product entry's header,
    price, options and stock line stay in the same chunk, so a question
    about that product retrieves the fact with it.
    """
    chunks: list[tuple[str, int, str]] = []
    for source, text in documents:
        index = 0
        for section in _split_sections(text):
            if len(section) <= size:
                chunks.append((source, index, section))
                index += 1
                continue
            paragraphs = [p.strip() for p in section.split("\n\n") if p.strip()]
            buffer = ""
            for paragraph in paragraphs:
                if buffer and len(buffer) + len(paragraph) + 2 > size:
                    chunks.append((source, index, buffer))
                    index += 1
                    buffer = buffer[-overlap:] if len(buffer) > overlap else ""
                buffer = f"{buffer}\n\n{paragraph}".strip() if buffer else paragraph
            if buffer:
                chunks.append((source, index, buffer))
                index += 1
    return chunks


def main() -> int:
    parser = argparse.ArgumentParser(description="Index docs/ into Chroma.")
    parser.add_argument("--docs-dir", default="docs")
    parser.add_argument("--chroma-path", default=settings.chroma_path)
    parser.add_argument("--reset", action="store_true",
                        help="Delete the collection before indexing.")
    args = parser.parse_args()

    if not settings.llm_configured:
        logger.error(
            "Chua co OPENAI_API_KEY hoac GEMINI_API_KEY trong .env — "
            "khong the tao embedding."
        )
        return 1

    docs_dir = Path(args.docs_dir)
    if not docs_dir.is_dir():
        logger.error("Khong tim thay thu muc tai lieu: %s", docs_dir)
        return 1

    documents = load_documents(docs_dir)
    if not documents:
        logger.error("Khong co file .md nao trong %s", docs_dir)
        return 1

    chunks = chunk_documents(documents)
    logger.info("Tim thay %d file, chia thanh %d chunk.", len(documents), len(chunks))

    import chromadb

    client = chromadb.PersistentClient(path=args.chroma_path)
    if args.reset:
        try:
            client.delete_collection(settings.chroma_collection)
            logger.info("Da xoa collection cu.")
        except Exception as exc:  # noqa: BLE001 - collection may not exist yet
            logger.debug("No existing collection to delete: %s", exc)
    collection = client.get_or_create_collection(settings.chroma_collection)

    embeddings = [embed_text(chunk) for _, _, chunk in chunks]
    collection.add(
        ids=[f"{source}-{i}" for source, i, _ in chunks],
        documents=[chunk for _, _, chunk in chunks],
        metadatas=[
            {"source": source, "chunk_index": i} for source, i, _ in chunks
        ],
        # Chroma's typeshed wants ndarrays; a list of float lists is
        # what the API actually accepts (and what runs in production).
        embeddings=embeddings,  # type: ignore[arg-type]
    )
    logger.info(
        "Da nap %d chunk vao Chroma (%s, collection %r).",
        len(chunks), args.chroma_path, settings.chroma_collection,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
