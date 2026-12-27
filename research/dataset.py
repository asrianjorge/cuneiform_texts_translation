"""Materialize the pinned CompVis subset. Existing local files are checked offline."""

import csv
import hashlib
from ast import literal_eval
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

from cuneiform.recognition import prepare

COMMIT = "77d8e034861012fa55ba2a1d1a748b3b94ef9a37"
CSV_HASH = {
    "train": "8a76dd1a87b702e3e6a8f923ad07ec81458bfb040c001d38f72eb60b3cbfe085",
    "test": "bcb6ef27cef1b4f56e4afd0e44fa3e167f6ccc328dfb07fd637a3383971ae1fe",
}
PHOTO_INDEX = Path(__file__).with_name("photos.csv")
VERSION = "compvis-77d8e034-clean-v1"
VAL = {"P335598", "P369089", "P336614", "P336643", "P314355", "VAT13604", "P336178", "P334357"}
ALIASES = {
    "VAT10601": "P369089",
    "VAT10657": "P369089",
    "K01057": "P334042",
    "K08396": "P394941",
    "ND02486": "P393688",
    "BM099070": "P336615",
}


def group(name: str) -> str:
    name = name.removesuffix("Vs").removesuffix("Rs")
    return ALIASES.get(name, name)


def checked(path: Path, url: str, sha: str) -> None:
    if path.exists():
        data = path.read_bytes()
    elif url.endswith(".zip"):
        archive = path.parents[1] / "VAT_train_images.zip"
        if not archive.exists():
            with urlopen(url, timeout=60) as response:
                archive.write_bytes(response.read())
        with ZipFile(archive) as z:
            (member,) = [n for n in z.namelist() if Path(n).name == path.name]
            data = z.read(member)
    else:
        with urlopen(url, timeout=60) as response:
            data = response.read()
    # Part of the EDA cache was saved with the Pillow JPEG defaults.
    # Accept a reconstruction only if it matches the exact pinned file.
    if not path.exists() and path.suffix == ".jpg" and hashlib.sha256(data).hexdigest() != sha:
        with Image.open(BytesIO(data)) as original:
            encoded = BytesIO()
            original.convert("RGB").save(encoded, format="JPEG", quality=75, subsampling=2)
            data = encoded.getvalue()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Другая версия файла: {path} ({url})")
    if not path.exists():
        path.write_bytes(data)


def build(root: Path = Path("data")) -> None:
    raw = root / "raw/compvis/annotations"
    raw.mkdir(exist_ok=True, parents=True)
    photos = root / "cache/compvis"
    with PHOTO_INDEX.open() as stream:
        index = {(r["split"], r["source_id"]): r for r in csv.DictReader(stream)}
    images = []
    manifest = []
    skipped: Counter[str] = Counter()
    for part in ("train", "test"):
        (photos / part).mkdir(exist_ok=True, parents=True)
        path = raw / f"bbox_annotations_{part}_full.csv"
        checked(
            path,
            f"https://raw.githubusercontent.com/CompVis/cuneiform-sign-detection-dataset/{COMMIT}/annotations/{path.name}",
            CSV_HASH[part],
        )
        by_box: dict[tuple[str, tuple[int, ...]], dict[int, int]] = defaultdict(dict)
        with path.open() as stream:
            for n, row in enumerate(csv.DictReader(stream)):
                if not 1 <= int(row["train_label"]) <= 240:
                    continue
                key = row["tablet_CDLI"], tuple(literal_eval(row["bbox"]))
                label = int(row["mzl_label"])
                if label in by_box[key]:
                    skipped["duplicates"] += 1
                else:
                    by_box[key][label] = n
        loaded: dict[str, Image.Image] = {}
        for (name, box), labels in by_box.items():
            if len(labels) > 1:
                skipped["conflicting_labels"] += len(labels)
                continue
            if (part, name) not in index:
                skipped[name] += 1
                continue
            p = index[part, name]
            if name not in loaded:
                photo = photos / part / f"{name}.jpg"
                checked(photo, p["url"], p["sha256"])
                with Image.open(photo) as img:
                    loaded[name] = img.convert("L")
            full = loaded[name]
            x, y, r, b = box
            assert 0 <= x < r <= full.width and 0 <= y < b <= full.height
            label, n = next(iter(labels.items()))
            split = "validation" if part == "train" and group(name) in VAL else part
            crop = full.crop((x, y, r, b))
            images.append(prepare(crop))
            manifest.append((split, name, group(name), label, n, x, y, r, b, p["sha256"]))
            if part == "test" and n in (0, 5, 37):
                filename = {0: "sign.png", 5: "mzl737.png", 37: "mzl851.png"}[n]
                Path("examples").mkdir(exist_ok=True)
                crop.save(Path("examples") / filename, format="PNG")
    splits, ids, groups, targets, *_ = zip(*manifest, strict=True)
    assert Counter(splits) == {"train": 3908, "validation": 702, "test": 3198}, Counter(splits)
    for field in (2, 9):
        assert len(set((m[0], m[field]) for m in manifest)) == len({m[field] for m in manifest})
    with (root / "manifest.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["split", "source", "group", "mzl", "row", "left", "top", "right", "bottom", "sha256"]
        )
        writer.writerows(manifest)
    np.savez(
        root / "crops.npz", x=np.stack(images), split=splits, source=ids, group=groups, y=targets
    )
    print(Counter(splits), skipped)


if __name__ == "__main__":
    build()
