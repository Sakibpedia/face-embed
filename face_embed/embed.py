"""Local embedding utilities with no network calls."""

from __future__ import annotations

from pathlib import Path

import numpy as np

def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), eps, None)

def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarities between two embedding matrices."""
    return l2_normalize(a) @ l2_normalize(b).T

class EmbeddingStore:
    """In-memory store with ``.npz`` persistence."""

    def __init__(self):
        self.embeddings = []
        self.ids = []

    def add(self, subject_id: str, embedding: np.ndarray) -> None:
        self.ids.append(subject_id)
        self.embeddings.append(l2_normalize(embedding)[0])

    def nearest(self, probe: np.ndarray, top_k: int = 1):
        if not self.embeddings:
            return []
        scores = cosine_matrix(probe, np.asarray(self.embeddings))[0]
        order = np.argsort(-scores)[:top_k]
        return [(self.ids[i], float(scores[i])) for i in order]

    def save(self, path: str) -> None:
        np.savez(Path(path), ids=np.array(self.ids), vectors=np.asarray(self.embeddings))

    @classmethod
    def load(cls, path: str) -> "EmbeddingStore":
        with np.load(Path(path), allow_pickle=False) as data:
            store = cls()
            store.ids = [str(x) for x in data["ids"]]
            store.embeddings = [np.asarray(v) for v in data["vectors"]]
            return store
