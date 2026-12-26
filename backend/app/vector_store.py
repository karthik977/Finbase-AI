import math
import re
import sqlite3
import struct
from pathlib import Path
from typing import Any


class VectorStore:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    title TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    section TEXT,
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL
                )
                """
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source)")

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _pack(vector: list[float]) -> bytes:
        return struct.pack(f"<{len(vector)}f", *vector)

    @staticmethod
    def _unpack(data: bytes) -> list[float]:
        count = len(data) // 4
        return list(struct.unpack(f"<{count}f", data))

    def replace_all(self, rows: list[dict[str, Any]]) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM chunks")
            connection.executemany(
                """
                INSERT INTO chunks (id, source, title, page, section, content, embedding)
                VALUES (:id, :source, :title, :page, :section, :content, :embedding)
                """,
                [
                    {
                        **row,
                        "embedding": self._pack(row["embedding"]),
                    }
                    for row in rows
                ],
            )

    def count(self) -> int:
        with self._connect() as connection:
            return int(connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def sources(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT source, title, COUNT(*) AS chunks, COUNT(DISTINCT page) AS pages
                FROM chunks GROUP BY source, title ORDER BY source
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def search(
        self, query_vector: list[float], query_text: str, top_k: int
    ) -> list[dict[str, Any]]:
        query_norm = math.sqrt(sum(value * value for value in query_vector)) or 1.0
        terms = {
            term.lower()
            for term in re.findall(r"[\w₹%]+", query_text)
            if len(term) > 2
            and term.lower()
            not in {
                "what",
                "when",
                "where",
                "which",
                "does",
                "can",
                "the",
                "for",
                "are",
                "how",
                "after",
                "finbase",
                "offer",
                "offers",
            }
        }
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM chunks").fetchall()

        results = []
        for row in rows:
            vector = self._unpack(row["embedding"])
            if len(vector) != len(query_vector):
                continue
            vector_norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            similarity = sum(left * right for left, right in zip(query_vector, vector)) / (
                query_norm * vector_norm
            )
            content_terms = set(re.findall(r"[\w₹%]+", row["content"].lower()))
            lexical = len(terms.intersection(content_terms)) / max(len(terms), 1)
            results.append(
                {
                    "id": row["id"],
                    "source": row["source"],
                    "title": row["title"],
                    "page": row["page"],
                    "section": row["section"],
                    "content": row["content"],
                    "similarity": float(similarity),
                    "lexical_score": lexical,
                    "score": float(similarity) * 0.85 + lexical * 0.15,
                }
            )
        return sorted(results, key=lambda item: item["score"], reverse=True)[:top_k]
