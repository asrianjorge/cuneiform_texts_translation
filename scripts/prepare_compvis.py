"""Download the two pinned CompVis releases, never arbitrary user checkpoints."""

import argparse
import hashlib
import io
import json
import pickle
import struct
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np

from cuneiform.checkpoints import check_labels, load_arrays

HOST = "https://ommer-lab.com/files/cunei/"
MAP_URL = "https://raw.githubusercontent.com/CompVis/cuneiform-sign-detection-code/25308b62d6fd48d94a31074a53750a532a4ddca3/data/newLabels.json"
SOURCES = {
    "fpn_net_vF.npz": (
        HOST + "fpn_net_vF.pth",
        "3ee7bc4559ecf3f8138b6b39d68c0d7298d6fd7c9cc5f8a60106ec5d4afd3fe6",
    ),
    "lines.npz": (
        HOST + "lineNet_basic_vpub.pth",
        "b5078121ebc425652a8082c67a07c38d8616896a676dc0c9d150d7d7be61ec34",
    ),
    "mzl.json": (MAP_URL, "fda54dbb37953443acbca2e609ed4f52d2eb893f19e8283e94cb530e5b9e98dd"),
}


def source(name: str, folder: Path | None) -> bytes:
    url, digest = SOURCES[name]
    if folder is not None:
        raw = (folder / url.split("/")[-1]).read_bytes()
    else:
        print(f"CompVis: {url}", flush=True)
        for attempt in range(3):
            try:
                with urlopen(url, timeout=90) as response:
                    raw = response.read(55_000_000)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"SHA-256 не совпадает с опубликованной в проекте версией {url}")
    return raw


def descriptor(
    key: str, offset: int, shape: tuple[int, ...], *unused: object
) -> tuple[str, tuple[int, ...]]:
    if offset != 0:
        raise ValueError("Unexpected offset")
    return key, shape


class Metadata(pickle.Unpickler):
    """Only parse descriptors from hash-verified pre-1.6 PyTorch files."""

    def __init__(self, stream: io.BytesIO):
        super().__init__(stream, encoding="latin1")
        self.storage: dict[str, tuple[str, int]] = {}

    def find_class(self, module: str, name: str) -> Any:
        allowed: dict[tuple[str, str], object] = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "FloatStorage"): "<f4",
            ("torch", "LongStorage"): "<i8",
            ("torch._utils", "_rebuild_tensor"): descriptor,
            ("torch._utils", "_rebuild_tensor_v2"): descriptor,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError("Unsupported object in checkpoint")
        return allowed[module, name]

    def persistent_load(self, pid: Any) -> str:
        kind, dtype, key, _, count, view = pid
        if kind != "storage" or view is not None or dtype not in {"<f4", "<i8"}:
            raise ValueError("Unsupported storage")
        self.storage[key] = (dtype, count)
        return key


def convert(name: str, folder: Path | None, out: Path) -> None:
    stream = io.BytesIO(source(name, folder))
    if name == "mzl.json":
        reverse = {label: i for i, label in enumerate(json.load(stream)) if 0 < label < 240}
        out.write_text(json.dumps([0] + [reverse[i] for i in range(1, 240)]))
        check_labels(out)
        return
    for _ in range(3):
        Metadata(stream).load()
    meta = Metadata(stream)
    tensors = meta.load()
    order = Metadata(stream).load()
    arrays = {}
    for key in order:
        dtype, count = meta.storage[key]
        if struct.unpack("<q", stream.read(8))[0] != count:
            raise ValueError("Invalid storage length")
        arrays[key] = np.frombuffer(
            stream.read(np.dtype(dtype).itemsize * count), dtype=dtype, count=count
        )
    if stream.read(1):
        raise ValueError("Trailing data")
    values = {
        k: arrays[key].reshape(shape)
        for k, (key, shape) in tensors.items()
        if name != "lines.npz" or k.startswith(("features.", "fc6.", "line_score."))
    }
    np.savez_compressed(out, allow_pickle=False, **values)
    load_arrays(out)


def prepare(target: Path, folder: Path | None = None) -> None:
    target.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        for name in SOURCES:
            path = target / name
            if path.exists():
                if name == "mzl.json":
                    check_labels(path)
                else:
                    load_arrays(path)
                continue
            staged = Path(tmp) / name
            convert(name, folder, staged)
            staged.replace(path)
    print("CompVis vF, LineNet и MZL проверены")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-dir", type=Path, help="Локальный каталог двух .pth и newLabels.json"
    )
    prepare(Path("artifacts"), parser.parse_args().from_dir)
