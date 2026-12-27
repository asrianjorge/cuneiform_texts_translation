"""Integrity checks independent of ZIP compression differences across platforms."""

import hashlib
from pathlib import Path

import numpy as np

EXPECTED = {
    "fpn_net_vF.npz": "59c64c46c1d890297726b80757a3a8747144f9ba6468496ed2f48e4f04f87e06",
    "lines.npz": "2f9a06f89592a6456fcf513034fcce434f9a697d4791e76bef6bd2f0df6ee89c",
}
LABELS_HASH = "7cba858deac9fd3a8717f9ad8121f4b5a925d72cefe9c0360ea43f9432786ea3"


def check_labels(path: Path) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != LABELS_HASH:
        raise ValueError(f"Неверная таблица классов {path}")


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"{path} отсутствует. Выполните python -m scripts.prepare_compvis")
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    digest = hashlib.sha256()
    for key in sorted(arrays):
        arr = arrays[key]
        digest.update(str((key, arr.shape, arr.dtype.str)).encode())
        digest.update(arr.tobytes())
    if digest.hexdigest() != EXPECTED[path.name]:
        raise ValueError(f"Неверные тензоры {path.name}")
    return arrays
