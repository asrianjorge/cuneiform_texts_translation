"""HOG controls. Only validation labels are used to choose k and the fusion weight."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid

from cuneiform.recognition import features
from research.rerank import normalize, rare_weights
from research.train import SEEDS

OUT = Path("artifacts")


def affinities(x: np.ndarray, y: np.ndarray, query: np.ndarray) -> dict[str, np.ndarray]:
    """Alternatives to a single HOG mean. Never use query labels here."""
    scores: dict[str, list[np.ndarray]] = {
        "Медоид": [],
        "Ближайший": [],
        "Три ближайших": [],
        "Два центра": [],
    }
    for c in np.unique(y):
        group = x[y == c]
        sims = query @ group.T
        idx = int((group @ group.sum(0)).argmax())
        scores["Медоид"].append(sims[:, idx])
        scores["Ближайший"].append(sims.max(1))
        scores["Три ближайших"].append(np.sort(sims, axis=1)[:, -3:].mean(1))
        # Deterministic two-means on the unit sphere, initialized at medoid and farthest point.
        centers = group[[idx, (group @ group[idx]).argmin()]]
        for _ in range(10):
            assignment = np.argmax(group @ centers.T, axis=1)
            if np.unique(assignment).size < 2:
                centers = normalize(group.mean(0, keepdims=True))
                break
            centers = normalize(np.stack([group[assignment == j].mean(0) for j in (0, 1)]))
        scores["Два центра"].append((query @ centers.T).max(1))
    return {name: np.column_stack(values) for name, values in scores.items()}


def run() -> None:
    d = np.load("data/crops.npz")
    y, split = d["y"], d["split"]
    x = normalize(np.stack([features(im) for im in d["x"]]))
    with np.load(OUT / "predictions.npz") as data:
        pred = dict(data)
    cls_rows = []
    fusion = []
    selected = {}
    rank = np.linspace(1.0, 0.0, 5)
    for part in ("validation", "test"):
        tr = split == "train" if part == "validation" else split != "test"
        ev = split == part
        weights = rare_weights(y[tr], y[ev])
        vocab = np.unique(y[tr])
        grid = [1, 3, 5, 9]
        if part == "test":
            grid = [max(grid, key=lambda k: knn_val[k])]
        else:
            knn_val: dict[int, float] = {}
        for k in [0, *grid]:
            clf = KNeighborsClassifier(n_neighbors=k, algorithm="brute") if k else NearestCentroid()
            guesses = clf.fit(x[tr], y[tr]).predict(x[ev])
            known = np.isin(y[ev], vocab)
            recall = float(weights @ (guesses == y[ev]))
            if part == "validation" and k:
                knn_val[k] = recall
            cls_rows.append(
                dict(split=part, k=k, accuracy=np.mean(guesses[known] == y[ev][known]), r1=recall)
            )
        alternatives = affinities(x[tr], y[tr], x[ev])
        for seed in SEEDS:
            top = pred[f"cnn-{part}-shift-w1-lr20-n100-s{seed}"]
            pos = np.searchsorted(vocab, top)
            assert np.array_equal(vocab[pos], top)
            before = top[:, 0] == y[ev]
            for name, sim in alternatives.items():
                raw = np.take_along_axis(sim, pos, axis=1)
                norm = (raw - raw.min(1, keepdims=True)) / np.maximum(
                    np.ptp(raw, axis=1, keepdims=True), 1e-10
                )
                hits = []
                for alpha in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
                    new = np.argmax((1 - alpha) * rank + alpha * norm, axis=1)
                    hits.append(top[np.arange(len(top)), new] == y[ev])
                vals = np.array(hits) @ weights
                if part == "validation":
                    best = int(np.argmax(vals))
                    selected[seed, name] = best, vals[best]
                else:
                    best, val = selected[seed, name]
                    after = hits[best]
                    fusion.append(
                        dict(
                            seed=seed,
                            method=name,
                            alpha=best / 10,
                            val=val,
                            test=vals[best],
                            delta=vals[best] - weights @ before,
                            fixed=np.sum(~before & after & (weights > 0)),
                            broken=np.sum(before & ~after & (weights > 0)),
                        )
                    )
    pd.DataFrame(cls_rows).to_csv(OUT / "neighbors.csv", index=False)
    pd.DataFrame(fusion).to_csv(OUT / "fusion.csv", index=False)


if __name__ == "__main__":
    run()
