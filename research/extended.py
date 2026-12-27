"""Validation-only ablations with constant class support for the few-shot comparison."""

import csv
import json
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cuneiform.evaluation import evaluate
from cuneiform.recognition import network, prepare
from research.train import SEEDS, train_cnn

OUT = Path("artifacts/validation.json")


def resized(size: int) -> np.ndarray:
    rows = list(csv.DictReader(Path("data/manifest.csv").read_text().splitlines()))
    crops = []
    for src, group in groupby(rows, lambda r: r["source"]):
        items = list(group)
        if items[0]["split"] == "test":
            continue
        with Image.open(f"data/cache/compvis/train/{src}.jpg") as photo:
            for r in items:
                box = int(r["left"]), int(r["top"]), int(r["right"]), int(r["bottom"])
                crops.append(prepare(photo.crop(box), size))
    return np.stack(crops)


def few_shot(
    images: torch.Tensor, y: np.ndarray, tr: np.ndarray, val: np.ndarray, seed: int
) -> list[dict[str, int | float]]:
    labels, counts = np.unique(y[tr], return_counts=True)
    vocab = labels[(counts >= 20) & np.isin(labels, y[val])]
    ev = val[np.isin(y[val], vocab)]
    rng = np.random.default_rng(seed)
    pools = np.stack([rng.permutation(tr[y[tr] == c])[:20] for c in vocab])
    rows: list[dict[str, int | float]] = []
    for shots in (1, 2, 5, 10, 20):
        torch.manual_seed(seed)
        model = network(len(vocab))
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        pool = torch.tensor(pools[:, :shots].copy())
        for _ in range(200):
            target = torch.randint(len(vocab), (64,))
            idx = pool[target, torch.randint(shots, (64,))]
            opt.zero_grad()
            torch.nn.functional.cross_entropy(model(images[idx]), target).backward()
            opt.step()
        with torch.inference_mode():
            logits = model.eval()(images[ev]).numpy()
        top = vocab[np.argsort(-logits, axis=1)[:, :5]]
        row = evaluate(y[ev], top, vocab)[0]
        rows.append(
            dict(
                seed=seed,
                shots=shots,
                classes=len(vocab),
                samples=len(ev),
                r1=float(row["macro_recall_1"]),
                r5=float(row["macro_recall_5"]),
            )
        )
        print(rows[-1], flush=True)
    return rows


def run() -> None:
    torch.set_num_threads(4)
    d = np.load("data/crops.npz")
    split = d["split"]
    y = d["y"][split != "test"]
    tr = np.flatnonzero(split[split != "test"] == "train")
    val = np.flatnonzero(split[split != "test"] == "validation")
    results = []
    few = []
    for size in (48, 64, 96):
        x = resized(size)
        if size == 48:
            assert np.array_equal(x, d["x"][split != "test"])
        images = torch.tensor(x[:, None], dtype=torch.float32) / 127.5 - 1
        modes = ["shift", "rotation", "shift_rotation", "all"] if size == 48 else ["shift"]
        for seed in SEEDS:
            if size == 48:
                few.extend(few_shot(images, y, tr, val, seed))
            for mode in modes:
                scores, w = train_cnn(images[tr], y[tr], images[val], seed, mode, True, 0.002)
                top = w["classes"][np.argsort(-scores, axis=1)[:, :5]]
                m = evaluate(y[val], top, y[tr])[1]
                results.append(
                    dict(
                        seed=seed,
                        mode=mode,
                        size=size,
                        r1=m["macro_recall_1"],
                        r5=m["macro_recall_5"],
                    )
                )
                print(results[-1], flush=True)
                OUT.write_text(json.dumps(dict(validation=results, few=few), indent=2))


if __name__ == "__main__":
    run()
