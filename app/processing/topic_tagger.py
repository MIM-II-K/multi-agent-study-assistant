"""Tag chunks with course topics, deterministically and without the LLM.

A chunk gets a topic when either
- the topic's name appears in the chunk text (case-insensitive, whole words), or
- the cosine similarity between the chunk and the topic's "name: description" embedding reaches the
  threshold.
"""

from __future__ import annotations

import re

import numpy as np

from app.models.course import Topic
from app.processing.embeddings import Embedder


class TopicTagger:
    def __init__(self, embedder: Embedder, topics: list[Topic], *, min_score: float) -> None:
        self._topics = topics
        self._min_score = min_score
        self._patterns = [re.compile(rf"\b{re.escape(t.name.lower())}\b") for t in topics]
        texts = [f"{t.name}: {t.description}".strip(": ") for t in topics]
        self._vectors = embedder.embed_documents(texts) if topics else np.zeros((0, embedder.dimension))

    def tag(self, texts: list[str], vectors: np.ndarray) -> list[list[str]]:
        if not self._topics:
            return [[] for _ in texts]
        scores = vectors @ self._vectors.T  # vectors are normalised, so this is cosine similarity
        tagged: list[list[str]] = []
        for i, text in enumerate(texts):
            lowered = text.lower()
            ids = [t.topic_id for j, t in enumerate(self._topics)
                   if self._patterns[j].search(lowered) or scores[i, j] >= self._min_score]
            tagged.append(ids)
        return tagged