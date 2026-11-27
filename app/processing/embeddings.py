"""Text embeddings behind a small interface.

- SentenceTransformerEmbedder: the real model (default BAAI/bge-small-en-v1.5, 384 dimensions, CPU).
  Documents are embedded as-is; queries get the model's retrieval instruction as a prompt, as bge
  recommends. Vectors are L2-normalised, so inner product equals cosine similarity.
- HashingEmbedder: deterministic feature-hashing vectors with no model download. Used by tests and
  offline development; refused in production by Settings.

The embedder also supplies the token counter for chunking, so chunks match what the model can embed.
"""

from __future__ import annotations

import hashlib
import logging
import re
from threading import Lock
from typing import Protocol, runtime_checkable

import numpy as np

from app.config.settings import Settings
from app.processing.chunker import simple_token_count

logger = logging.getLogger(__name__)


@runtime_checkable
class Embedder(Protocol):
    model_name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...

    def count_tokens(self, text: str) -> int: ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "has", "have", "how",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "uses", "use", "used", "was",
    "were", "what", "when", "where", "which", "who", "why", "will", "with", "you", "your",
})


class HashingEmbedder:
    """Unigram + bigram feature hashing with signed buckets, stopwords removed. Lexical, deterministic, fast."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.model_name = f"hashing-{dimension}"

    @staticmethod
    def _features(text: str) -> list[str]:
        words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS]
        stems = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]  # crude plural folding
        return stems + [f"{a}_{b}" for a, b in zip(stems, stems[1:], strict=False)]

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        for feature in self._features(text):
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dimension
            vec[bucket] += 1.0 if digest[4] & 1 else -1.0
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return _normalise(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    def count_tokens(self, text: str) -> int:
        return simple_token_count(text)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, *, device: str = "cpu", batch_size: int = 32, query_prefix: str = "",
                 cache_folder: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, only when actually used

        logger.info("loading embedding model", extra={"model": model_name, "device": device})
        self._model = SentenceTransformer(model_name, device=device, cache_folder=cache_folder)
        self.model_name = model_name
        self._batch_size = batch_size
        self._query_prefix = query_prefix
        get_dim = getattr(self._model, "get_embedding_dimension", None) or \
            self._model.get_sentence_embedding_dimension
        self.dimension = int(get_dim())
        self._lock = Lock()  # torch inference is not guaranteed thread-safe across Streamlit sessions

    def _encode(self, texts: list[str], prompt: str | None) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        with self._lock:
            vectors = self._model.encode(texts, prompt=prompt or None, batch_size=self._batch_size,
                                         normalize_embeddings=True, convert_to_numpy=True,
                                         show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, None)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text], self._query_prefix)[0]

    def count_tokens(self, text: str) -> int:
        return len(self._model.tokenizer(text, add_special_tokens=False)["input_ids"])


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(settings.embedding_model, device=settings.embedding_device,
                                       batch_size=settings.embedding_batch_size,
                                       query_prefix=settings.embedding_query_prefix)