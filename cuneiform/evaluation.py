"""Metrics use the full training partition as the fixed reference for the data curve."""

from collections import Counter

import numpy as np


def evaluate(
    y: np.ndarray, top: np.ndarray, reference: np.ndarray, top_k: int | None = None
) -> list[dict[str, str | int | float]]:
    if top.shape != (len(y), 5) or top_k is not None and not 1 <= top_k <= 5:
        raise ValueError("Expected five predictions per image and k from 1 to 5")
    freq = Counter(reference.tolist())
    hits = y[:, None] == top
    measures = np.column_stack([hits[:, 0], hits.any(1), (hits / np.arange(1, 6)).sum(1)])
    labels, index, counts = np.unique(y, return_inverse=True, return_counts=True)
    by_label = np.zeros((len(labels), 3))
    np.add.at(by_label, index, measures)
    by_label /= counts[:, None]
    n = np.asarray([freq[x] for x in labels])
    rows: list[dict[str, str | int | float]] = []
    for group, mask in [
        ("known", n >= 1),
        ("rare", (n >= 1) & (n < 50)),
        ("very_rare", (n >= 1) & (n <= 5)),
        ("medium", (n > 5) & (n < 50)),
        ("frequent", n >= 50),
    ]:
        if not mask.any():
            continue
        r1, r5, mrr = by_label[mask].mean(axis=0)
        rows.append(
            {
                "group": group,
                "classes": int(mask.sum()),
                "samples": int(mask[index].sum()),
                "accuracy": float(hits[mask[index], 0].mean()),
                "macro_recall_1": float(r1),
                "macro_recall_5": float(r5),
                "macro_mrr_5": float(mrr),
            }
        )
        if top_k is not None:
            hits_k = hits[:, :top_k].any(1)
            recall_k = np.bincount(index, weights=hits_k) / counts
            rows[-1]["macro_recall_k"] = float(recall_k[mask].mean())
    return rows
