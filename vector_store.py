from typing import Tuple
import numpy as np

try:
    import faiss  # type: ignore
    USE_FAISS = True
except Exception:
    faiss = None
    USE_FAISS = False


class VectorIndex:
    def __init__(self, vectors: np.ndarray):
        self.vectors = vectors.astype("float32")
        self.dim = self.vectors.shape[1]
        self.index = None
        if USE_FAISS:
            self.index = faiss.IndexFlatIP(self.dim)
            self.index.add(self.vectors)

    @classmethod
    def build(cls, vectors: np.ndarray) -> "VectorIndex":
        return cls(vectors)

    def search(self, query_vector: np.ndarray, top_k: int = 20) -> Tuple[np.ndarray, np.ndarray]:
        q = query_vector.astype("float32").reshape(1, -1)
        if USE_FAISS and self.index is not None:
            scores, indices = self.index.search(q, top_k)
            return scores.flatten(), indices.flatten()
        scores = self.vectors @ q.T
        idx = np.argsort(-scores.flatten())[:top_k]
        return scores.flatten()[idx], idx
