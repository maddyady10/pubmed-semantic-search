from typing import List, Union
import numpy as np
from sentence_transformers import SentenceTransformer


def get_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> SentenceTransformer:
    """Get embedding model"""
    return SentenceTransformer(model_name)


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x)


def _l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return vectors / norms


def encode_texts(texts: List[str], model: SentenceTransformer) -> np.ndarray:
    """Encode texts to embeddings"""
    emb = model.encode(texts, convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False)
    emb = _to_numpy(emb)
    return _l2_normalize(emb)


# Predefined model configurations
AVAILABLE_MODELS = {
    "sentence-transformers/all-MiniLM-L6-v2": {
        "type": "sentence_transformer",
        "description": "Fast and efficient sentence transformer (384 dimensions)",
        "requires_api_key": False
    },
    "sentence-transformers/all-mpnet-base-v2": {
        "type": "sentence_transformer", 
        "description": "High quality sentence transformer (768 dimensions)",
        "requires_api_key": False
    },
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": {
        "type": "sentence_transformer",
        "description": "Multilingual sentence transformer",
        "requires_api_key": False
    },
    "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb": {
        "type": "sentence_transformer",
        "description": "BioBERT model fine-tuned on NLI/STS biomedical tasks",
        "requires_api_key": False
    }
}
