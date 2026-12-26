"""Document ingestion and retrieval backed by an in-memory Chroma collection."""
import hashlib
import math
import re
import uuid
from pathlib import Path

import chromadb
from chromadb.config import Settings

STOPWORDS = set("a an the to of in on is are do does i my me how what your and or with for from can".split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def embed(text: str, dim: int = 512) -> list[float]:
    """Offline hashed bag-of-words embedding. Matches words, not meaning."""
    vector = [0.0] * dim
    for word in tokenize(text):
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def chunk(text: str, size: int = 60, overlap: int = 10) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), size - overlap)]


class Retriever:
    def __init__(self, folder: str | Path, size: int = 60, overlap: int = 10) -> None:
        client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
        self.collection = client.create_collection(f"docs-{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"})
        for path in sorted(Path(folder).glob("*.md")):
            parts = chunk(path.read_text(encoding="utf-8"), size, overlap)
            self.collection.add(
                ids=[f"{path.name}-{i}" for i in range(len(parts))],
                documents=parts,
                embeddings=[embed(p) for p in parts],
                metadatas=[{"source": path.name}] * len(parts),
            )

    def search(self, query: str) -> tuple[str, str, float]:
        """Return (text, source, similarity) for the closest chunk."""
        hit = self.collection.query(query_embeddings=[embed(query)], n_results=1)
        return hit["documents"][0][0], hit["metadatas"][0][0]["source"], 1 - hit["distances"][0][0]
