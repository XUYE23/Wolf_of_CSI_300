"""Ranking losses with NumPy fallbacks."""

from __future__ import annotations

import numpy as np


def listmle_loss(scores, labels) -> float:
    """Compute a simple ListMLE loss over one list."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=float)
    order = np.argsort(-labels)
    ordered = scores[order]
    losses = []
    for i in range(len(ordered)):
        tail = ordered[i:]
        losses.append(np.log(np.exp(tail - tail.max()).sum()) + tail.max() - ordered[i])
    return float(np.mean(losses)) if losses else 0.0


def pairwise_top_loss(scores, labels, top_k: int = 30) -> float:
    """Penalize inverted pairs among top labels."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=float)
    top = np.argsort(-labels)[: min(top_k, len(labels))]
    loss = 0.0
    count = 0
    for i in top:
        for j in range(len(labels)):
            if labels[i] > labels[j]:
                loss += max(0.0, 1.0 - (scores[i] - scores[j]))
                count += 1
    return float(loss / max(count, 1))


def information_coefficient(scores, labels) -> float:
    """Pearson IC with zero-variance guard."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=float)
    if scores.std() == 0 or labels.std() == 0:
        return 0.0
    return float(np.corrcoef(scores, labels)[0, 1])
