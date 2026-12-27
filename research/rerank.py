"""Exploratory top-5 reranking. All templates come from the training partition."""

from collections import Counter

import numpy as np

from cuneiform.recognition import features


def normalize(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-10)


def structures(
    crop: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One unsigned edge direction per strong 4x4 cell and their relative positions."""
    gy, gx = np.gradient(crop.astype(float))
    orientation = (np.arctan2(gy, gx) % np.pi * 4 / np.pi).astype(int) % 4
    energy = np.eye(4)[orientation] * np.hypot(gx, gy)[:, :, None]
    cells = energy.reshape(12, 4, 12, 4, 4).sum(axis=(1, 3)).reshape(144, 4)
    selected = np.argsort(-cells.sum(axis=1), kind="stable")[:24]
    angles = cells[selected].argmax(axis=1)
    histogram = normalize(np.bincount(angles, minlength=4))
    a, b = np.triu_indices(24, k=1)

    def relations(pos: np.ndarray) -> np.ndarray:
        # Encode oriented pairs in both directions so order of equal responses is immaterial.
        y, x = np.divmod(pos, 12)
        offsets = 3 * np.sign(y[a] - y[b]) + np.sign(x[a] - x[b]) + 4
        forward = 9 * (angles[a] * 4 + angles[b]) + offsets
        backward = 9 * (angles[b] * 4 + angles[a]) + (8 - offsets)
        return normalize(np.bincount(np.r_[forward, backward], minlength=144))

    return histogram, relations(selected), relations(rng.permutation(selected))


def describe(x: np.ndarray) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    hist, pairs, shuffled = map(np.stack, zip(*(structures(crop, rng) for crop in x), strict=True))
    return {
        "HOG": normalize(np.stack([features(crop) for crop in x])),
        "Направления": hist,
        "Пары": normalize(np.column_stack([hist, pairs])),
        "Перемешанные пары": normalize(np.column_stack([hist, shuffled])),
    }


def candidate_scores(
    desc: np.ndarray, y: np.ndarray, train: np.ndarray, ev: np.ndarray, top: np.ndarray
) -> np.ndarray:
    labels, inverse = np.unique(y[train], return_inverse=True)
    prototypes = np.zeros((len(labels), desc.shape[1]))
    np.add.at(prototypes, inverse, desc[train])
    pos = np.searchsorted(labels, top)
    assert np.array_equal(labels[pos], top)
    sim = np.take_along_axis(desc[ev] @ normalize(prototypes).T, pos, axis=1)
    low = sim.min(axis=1, keepdims=True)
    return (sim - low) / np.maximum(sim.max(axis=1, keepdims=True) - low, 1e-10)


def rare_weights(train: np.ndarray, ev: np.ndarray) -> np.ndarray:
    freq = Counter(train.tolist())
    support = Counter(ev.tolist())
    w = np.array([1 / support[t] if 1 <= freq[t] < 50 else 0 for t in ev])
    return w / w.sum()


def experiment(
    x: np.ndarray,
    y: np.ndarray,
    split: np.ndarray,
    validation_top: np.ndarray,
    test_top: np.ndarray,
) -> list[dict[str, str | int | float]]:
    """Tune on validation; keep the original candidate order as a zero-weight option."""
    train, val, test = split == "train", split == "validation", split == "test"
    w_val = rare_weights(y[train], y[val])
    w_test = rare_weights(y[~test], y[test])
    original = test_top[:, 0] == y[test]
    rank = np.linspace(1.0, 0.0, 5)
    grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    rows: list[dict[str, str | int | float]] = []
    for name, desc in describe(x).items():
        sims = candidate_scores(desc, y, train, val, validation_top)
        values = []
        for alpha in grid:
            new = np.argmax((1 - alpha) * rank + alpha * sims, axis=1)
            correct = validation_top[np.arange(len(new)), new] == y[val]
            values.append(float(w_val @ correct))
        best = grid[int(np.argmax(values))]
        test_sims = candidate_scores(desc, y, ~test, test, test_top)
        chosen = np.argmax((1 - best) * rank + best * test_sims, axis=1)
        after = test_top[np.arange(len(chosen)), chosen] == y[test]
        rows.append(
            {
                "method": name,
                "alpha": best,
                "val": max(values),
                "test": float(w_test @ after),
                "delta": float(w_test @ after - w_test @ original),
                "fixed": int((~original & after & (w_test > 0)).sum()),
                "broken": int((original & ~after & (w_test > 0)).sum()),
            }
        )
    return rows
