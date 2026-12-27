"""Run from the repository root with python -m research.train."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.svm import LinearSVC
from torch import nn

from cuneiform.evaluation import evaluate
from cuneiform.recognition import ModelName, Recognizer, features, network
from research.dataset import VERSION, build

OUT = Path("artifacts")
SEEDS = (7, 17, 27)
EPOCHS = 25
BATCH = 128
Run = dict[str, Any]


def augment(x: torch.Tensor, mode: str) -> torch.Tensor:
    """Contrast around each crop mean. Shifts replicate edges rather than wrap around."""
    if mode in ("contrast", "both", "all"):
        mean = x.mean((2, 3), keepdim=True)
        gain = torch.empty(len(x), 1, 1, 1).uniform_(0.85, 1.15)
        x = (mean + (x - mean) * gain).clamp(-1, 1)
    if mode in ("shift", "both", "shift_rotation", "all"):
        rows, cols = x.shape[-2:]
        radius = round(rows / 24)
        dy, dx = torch.randint(-radius, radius + 1, (2, len(x), 1, 1)).unbind()
        y = (torch.arange(rows)[:, None] + dy).clamp(0, rows - 1)
        z = (torch.arange(cols) + dx).clamp(0, cols - 1)
        x = x[torch.arange(len(x))[:, None, None], 0, y, z].unsqueeze(1)
    if mode in ("rotation", "shift_rotation", "all"):
        theta = torch.deg2rad(torch.empty(len(x)).uniform_(-5, 5))
        c, s = theta.cos(), theta.sin()
        z = torch.zeros_like(c)
        matrix = torch.stack([c, -s, z, s, c, z], dim=1).view(-1, 2, 3)
        grid = nn.functional.affine_grid(matrix, list(x.shape), align_corners=False)
        x = nn.functional.grid_sample(x, grid, padding_mode="border", align_corners=False)
    return x


def export_cnn(model: nn.Sequential, classes: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "classes": classes,
        **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
    }


def train_cnn(
    x: torch.Tensor,
    y: np.ndarray,
    ev: torch.Tensor,
    seed: int,
    mode: str,
    weighted: bool,
    lr: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    torch.manual_seed(seed)
    classes, targets, counts = np.unique(y, return_inverse=True, return_counts=True)
    labels = torch.tensor(targets, dtype=torch.long)
    model = network(len(classes))
    loss = nn.CrossEntropyLoss(
        weight=torch.tensor(counts**-0.5, dtype=torch.float32) if weighted else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(x)).split(BATCH):
            optimizer.zero_grad()
            loss(model(augment(x[batch], mode)), labels[batch]).backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        scores = torch.cat([model(chunk) for chunk in ev.split(BATCH)]).numpy()
    return scores, export_cnn(model, classes)


def quality(run: Run) -> float:
    return next(float(m["macro_recall_1"]) for m in run["metrics"] if m["group"] == "rare")


def run() -> None:
    torch.set_num_threads(4)
    if not Path("data/crops.npz").exists():
        build()
    OUT.mkdir(exist_ok=True)
    data = np.load("data/crops.npz")
    images, split, y = data["x"], data["split"], data["y"]
    x = torch.from_numpy(images[:, None]).float() / 127.5 - 1
    descriptors = np.stack([features(im) for im in images])
    train = np.flatnonzero(split == "train")
    val = np.flatnonzero(split == "validation")
    test = np.flatnonzero(split == "test")
    full = np.flatnonzero(split != "test")
    runs: list[Run] = []
    predictions: dict[str, np.ndarray] = {}
    deployed: dict[str, str] = {}

    def fit(
        model: ModelName,
        *,
        seed: int = 7,
        mode: str = "none",
        weighted: bool = False,
        lr: float = 0.002,
        c: float = 1.0,
        fraction: int = 100,
        final: bool = False,
    ) -> Run:
        ref, ev = (full, test) if final else (train, val)
        part = "test" if final else "validation"
        ids = ref
        if fraction != 100:
            ids = np.random.default_rng(seed).permutation(ref)[: round(len(ref) * fraction / 100)]
        params: Run = {
            "seed": seed,
            "fraction": fraction,
            "train_samples": len(ids),
            "train_classes": len(np.unique(y[ids])),
            "augmentation": mode,
        }
        if model == ModelName.cnn:
            params.update(epochs=EPOCHS, batch_size=BATCH, lr=lr, weighted=weighted)
            scores, weights = train_cnn(x[ids], y[ids], x[ev], seed, mode, weighted, lr)
            name = f"cnn-{part}-{mode}-w{int(weighted)}-lr{int(lr * 10000)}-n{fraction}-s{seed}"
        else:
            params.update(c=c)
            svm = LinearSVC(C=c, dual=True, max_iter=4000, random_state=seed).fit(
                descriptors[ids], y[ids]
            )
            scores = svm.decision_function(descriptors[ev])
            weights = {"weight": svm.coef_, "bias": svm.intercept_, "classes": svm.classes_}
            name = f"svm-{part}-c{c:g}"
        top = weights["classes"][np.argsort(-scores, axis=1, kind="stable")[:, :5]]
        record: Run = {
            "id": name,
            "model": model.value,
            "dataset": VERSION,
            "split": part,
            "status": "completed",
            "parameters": params,
            "metrics": evaluate(y[ev], top, y[ref]),
            "unseen_samples": int((~np.isin(y[ev], y[ref])).sum()),
        }
        runs.append(record)
        print(name, round(quality(record), 5), flush=True)
        predictions[name] = top
        if final and seed == SEEDS[0]:
            path = OUT / f"{model.value}.npz"
            np.savez_compressed(path, allow_pickle=False, **weights)
            service = Recognizer.load(model, path)
            for i in np.linspace(0, len(ev) - 1, 32, dtype=int):
                np.testing.assert_allclose(
                    service.scores(images[ev[i]]), scores[i], atol=0.00015, rtol=0.0001
                )
            deployed[model.value] = name
            predictions[f"{model.value}_margin"] = np.diff(
                np.sort(scores, axis=1)[:, -2:], axis=1
            ).ravel()
        return record

    svm_best = max((fit(ModelName.svm, c=c) for c in (0.1, 1.0)), key=quality)
    configs = [("none", False, 0.002), ("none", True, 0.001), ("none", True, 0.002)]
    configs.extend((m, True, 0.002) for m in ("contrast", "shift", "both"))
    results = []
    for mode, weighted, lr in configs:
        values = [
            quality(fit(ModelName.cnn, seed=s, mode=mode, weighted=weighted, lr=lr)) for s in SEEDS
        ]
        results.append(np.mean(values))
    best = configs[int(np.argmax(results))]
    print("Selected on validation", best, svm_best["parameters"]["c"], flush=True)
    for fraction in (10, 25, 50):
        for seed in SEEDS:
            fit(ModelName.cnn, seed=seed, fraction=fraction)
    # Test is evaluated only after selection. Deploy the predetermined seed, not the best test run.
    fit(ModelName.svm, c=svm_best["parameters"]["c"], final=True)
    for seed in SEEDS:
        fit(ModelName.cnn, seed=seed, mode=best[0], weighted=best[1], lr=best[2], final=True)
    (OUT / "experiments.json").write_text(
        json.dumps({"deployed": deployed, "experiments": runs}, indent=2) + "\n"
    )
    predictions.update(
        validation_truth=y[val],
        validation_reference=y[train],
        test_truth=y[test],
        test_reference=y[full],
    )
    np.savez_compressed(OUT / "predictions.npz", allow_pickle=False, **predictions)


if __name__ == "__main__":
    run()
