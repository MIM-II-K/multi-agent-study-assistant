"""Maximal marginal relevance: pick passages that are relevant AND not redundant with each other.

score(i) = λ · sim(query, i) − (1 − λ) · max_{j ∈ selected} sim(i, j)

With λ = 0.7 the top hit is always the most relevant passage, and later picks favour passages from
other parts of the material, so questions spanning several documents get evidence from each.
"""

from __future__ import annotations

import numpy as np


def mmr_select(query_scores: list[float], vectors: np.ndarray, k: int, lambda_: float) -> list[int]:
    """Return indices into `query_scores` / `vectors` in selection order. Vectors must be normalised."""
    n = len(query_scores)
    if n == 0 or k <= 0:
        return []
    relevance = np.asarray(query_scores, dtype=np.float32)
    similarity = vectors @ vectors.T
    selected: list[int] = [int(np.argmax(relevance))]
    remaining = set(range(n)) - set(selected)
    while remaining and len(selected) < k:
        best, best_score = -1, -np.inf
        for i in sorted(remaining):
            redundancy = float(np.max(similarity[i, selected]))
            score = lambda_ * float(relevance[i]) - (1 - lambda_) * redundancy
            if score > best_score:
                best, best_score = i, score
        selected.append(best)
        remaining.remove(best)
    return selected