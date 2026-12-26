import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from sentence_transformers import SentenceTransformer

from app.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    EMBEDDING_MODEL,
    VECTOR_DB_PATH,
)
from app.vector_store import VectorStore


TITLES = {
    "sample_1.pdf": "Fixed Deposits & Wealth Products",
    "sample_2.pdf": "Payments, UPI & Refund Settlement",
    "sample_3.pdf": "Credit Cards",
    "sample_4.pdf": "Savings Accounts & Banking Operations",
    "sample_5.pdf": "Personal Loans",
    "sample_6.pdf": "KYC, Compliance & Security",
}


@dataclass
class Chunk:
    id: str
    source: str
    title: str
    page: int
    section: str | None
    content: str


def clean_text(text: str) -> str:
    text = text.replace("\x00", "").replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text)
    return text.strip()


def _section_for(text: str, current: str | None) -> str | None:
    for line in text.splitlines():
        candidate = line.strip()
        if (
            3 <= len(candidate) <= 100
            and len(candidate.split()) <= 12
            and (candidate.isupper() or re.match(r"^(?:\d+(?:\.\d+)*|[A-Z]\.)\s+\S", candidate))
        ):
            return candidate
    return current


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n{2,}", text) if part.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > size:
            if current:
                chunks.append(current)
                current = ""
            start = 0
            while start < len(paragraph):
                end = min(start + size, len(paragraph))
                if end < len(paragraph):
                    boundary = paragraph.rfind(" ", start + size // 2, end)
                    if boundary > start:
                        end = boundary
                piece = paragraph[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= len(paragraph):
                    break
                start = max(end - overlap, start + 1)
            continue
        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
        if current and len(candidate) > size:
            chunks.append(current)
            tail = current[-overlap:].strip()
            current = f"{tail}\n\n{paragraph}".strip() if tail else paragraph
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def load_chunks(data_dir: Path = DATA_DIR) -> list[Chunk]:
    files = sorted(data_dir.glob("sample_*.pdf"))
    if not files:
        raise FileNotFoundError(f"No sample_*.pdf files found in {data_dir}")
    if len(files) != 6:
        raise ValueError(f"Expected all six assignment PDFs in {data_dir}; found {len(files)}")

    chunks: list[Chunk] = []
    for path in files:
        title = TITLES.get(path.name, path.stem.replace("_", " ").title())
        with pymupdf.open(path) as document:
            for page_number, page in enumerate(document, start=1):
                text = clean_text(page.get_text("text", sort=True))
                if not text:
                    continue
                section = None
                for block in _split_text(text, CHUNK_SIZE, CHUNK_OVERLAP):
                    section = _section_for(block, section)
                    digest = hashlib.sha1(
                        f"{path.name}:{page_number}:{block}".encode("utf-8")
                    ).hexdigest()[:16]
                    chunks.append(
                        Chunk(
                            id=digest,
                            source=path.name,
                            title=title,
                            page=page_number,
                            section=section,
                            content=block,
                        )
                    )
    if not chunks:
        raise ValueError("The supplied PDFs did not contain any extractable text.")
    return chunks


def build_index() -> int:
    chunks = load_chunks()
    model = SentenceTransformer(EMBEDDING_MODEL)
    vectors = model.encode(
        [chunk.content for chunk in chunks],
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    rows = []
    for chunk, vector in zip(chunks, vectors):
        rows.append(
            {
                "id": chunk.id,
                "source": chunk.source,
                "title": chunk.title,
                "page": chunk.page,
                "section": chunk.section,
                "content": chunk.content,
                "embedding": vector.tolist(),
            }
        )
    store = VectorStore(VECTOR_DB_PATH)
    store.replace_all(rows)
    return len(rows)


if __name__ == "__main__":
    count = build_index()
    print(f"Indexed {count} document chunks into {VECTOR_DB_PATH}")
