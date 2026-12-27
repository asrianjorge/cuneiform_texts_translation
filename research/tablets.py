"""One label-blind IoU matching per test segment, shared by all classifiers."""

import csv
from ast import literal_eval
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cuneiform.detector import Detector, detect_page, overlap
from cuneiform.recognition import ModelName, Recognizer, prepare
from research.dataset import COMMIT, checked

OUT = Path("artifacts")
RAW = Path("data/raw/compvis")
FILES = {
    "segments/tablet_segments_test.csv": "bcd03226031097553699f1ac5ce09d588f6a2bfe67d21d8b0c122ba96a8397b4",
    "segments/tablet_segments_saa06.csv": "18a199ca38e1edb482b66c8bab7f71f7288b5d60bcbbdb3abe8d578db2f6ac50",
    "annotations/line_annotations_train.csv": "34d9ac713583c8118188d77c10003136b43b6f98ff06c965a0bd3aa7da84b644",
}


def rows(name: str) -> list[dict[str, str]]:
    path = RAW / name
    if name in FILES:
        path.parent.mkdir(parents=True, exist_ok=True)
        checked(
            path,
            f"https://raw.githubusercontent.com/CompVis/cuneiform-sign-detection-dataset/{COMMIT}/{name}",
            FILES[name],
        )
    return list(csv.DictReader(path.read_text().splitlines()))


def match(truth: np.ndarray, det: np.ndarray) -> dict[int, tuple[int, float]]:
    """Predictions sorted by decreasing detector score. At most one match per box."""
    matched: dict[int, tuple[int, float]] = {}
    for j, box in enumerate(det):
        ious = overlap(box, truth)
        ious[list(matched)] = 0
        i = int(np.argmax(ious))
        if ious[i] >= 0.5:
            matched[i] = (j, float(ious[i]))
    return matched


def run() -> None:
    torch.set_num_threads(2)
    detector = Detector(OUT)
    classifiers = [Recognizer.load(m, OUT / f"{m}.npz") for m in ModelName]
    annotations = rows("annotations/bbox_annotations_test_full.csv")
    groups: dict[tuple[str, int, str], list[int]] = defaultdict(list)
    for r in rows_manifest():
        a = annotations[int(r["row"])]
        groups[(a["collection"], int(a["segm_idx"]), a["tablet_CDLI"])].append(int(r["row"]))
    segments = {
        (r["collection"], int(r["segm_idx"])): r
        for key in FILES
        if key.startswith("segments")
        for r in rows(key)
    }
    records = []
    for (collection, index, source), ids in groups.items():
        seg = segments[collection, index]
        assert seg["tablet_CDLI"] == source
        frame = literal_eval(seg["bbox"])
        with Image.open(f"data/cache/compvis/test/{source}.jpg") as im:
            img = im.crop(frame)
        if source == "K08396" and index == 8:
            img.save("examples/tablet.jpg", quality=95)
        found = detect_page(detector, img, float(seg["scale"]))
        truth = np.array([literal_eval(annotations[i]["bbox"]) for i in ids]) - np.tile(
            frame[:2], 2
        )
        matched = match(truth, np.array([b for b, _, _ in found]))
        print(source, index, len(ids), len(found), len(matched), flush=True)
        for i, row in enumerate(ids):
            rec = {
                "row": row,
                "segment": f"{collection}-{index}",
                "proposals": len(found),
                "truth": int(annotations[row]["mzl_label"]),
                "iou": 0.0,
                "compvis": 0,
                "cnn": 0,
                "svm": 0,
            }
            if i in matched:
                j, iou = matched[i]
                box, label, _ = found[j]
                rec.update(iou=iou, compvis=label)
                crop = prepare(img.crop(box))
                for model in classifiers:
                    rec[model.name.value] = model.predict(crop)[0][0]
            records.append(rec)
    assert len(records) == 3198
    with (OUT / "tablets.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def rows_manifest() -> list[dict[str, str]]:
    return [
        r
        for r in csv.DictReader(Path("data/manifest.csv").read_text().splitlines())
        if r["split"] == "test"
    ]


def summarize() -> None:
    import json

    import pandas as pd

    from cuneiform.schemas import ComparisonRow, TabletMetrics
    from research.dataset import VERSION

    df = (
        pd.read_csv(OUT / "tablets.csv")
        .set_index("row")
        .loc[[int(r["row"]) for r in rows_manifest()]]
    )
    deployed = json.loads((OUT / "experiments.json").read_text())["deployed"]
    with np.load(OUT / "predictions.npz") as data:
        assert np.array_equal(data["test_truth"], df.truth)
        freq = pd.Series(data["test_reference"]).value_counts()
        known = df.truth.isin(freq.index)
        paired = (df.iou >= 0.5) & known
        rare = paired & (df.truth.map(freq) < 50)
        results = []
        for name in ("compvis", "cnn", "svm"):
            hit = df[name] == df.truth
            expert = data[deployed[name]][:, 0] if name != "compvis" else None
            results.append(
                ComparisonRow(
                    model=name,
                    matched_accuracy=hit[paired].mean(),
                    matched_macro_recall_rare=hit[rare].groupby(df.truth[rare]).mean().mean(),
                    end_to_end_recall=hit[known].mean(),
                    expert_accuracy=(expert[paired] == df.truth[paired]).mean()
                    if expert is not None
                    else None,
                )
            )
    report = TabletMetrics(
        dataset=VERSION,
        segments=df.segment.nunique(),
        proposals=int(df.groupby("segment").proposals.first().sum()),
        annotations=len(df),
        matched=int((df.iou >= 0.5).sum()),
        matched_known=int(paired.sum()),
        known=int(known.sum()),
        iou_threshold=0.5,
        results=results,
    )
    (OUT / "tablet_metrics.json").write_text(report.model_dump_json(indent=2))


if __name__ == "__main__":
    run()
    summarize()
