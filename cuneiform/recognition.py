"""Common preprocessing and CPU inference from numeric arrays only."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from skimage.feature import hog
from torch import nn

SIZE = 48


class ModelName(StrEnum):
    cnn = "cnn"
    svm = "svm"


def prepare(image: Image.Image, size: int = SIZE) -> np.ndarray:
    gray = ImageOps.exif_transpose(image).convert("L")
    lo, hi = gray.getextrema()
    assert isinstance(lo, (float, int)) and isinstance(hi, (float, int))
    if lo == hi:
        raise ValueError("Однотонное изображение")
    return np.asarray(ImageOps.pad(gray, (size, size), color=round((hi + lo) / 2)))


def features(crop: np.ndarray) -> np.ndarray:
    return np.asarray(hog(crop, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2)))


def network(classes: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(1, 16, 5, 2, 2),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, 1, 1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, 1, 1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((3, 3)),
        nn.Flatten(),
        nn.Linear(576, classes),
    )


@dataclass
class Recognizer:
    name: ModelName
    params: dict[str, np.ndarray]

    net: nn.Sequential | None = None

    @classmethod
    def load(cls, name: ModelName, path: Path) -> "Recognizer":
        with np.load(path, allow_pickle=False) as archive:
            params = dict(archive)
        net = None
        if name == ModelName.cnn:
            net = network(len(params["classes"]))
            net.load_state_dict(
                {k: torch.from_numpy(v) for k, v in params.items() if k != "classes"}
            )
            net.eval()
        return cls(name, params, net)

    def scores(self, crop: np.ndarray) -> np.ndarray:
        if self.name == ModelName.svm:
            return self.params["weight"] @ features(crop) + self.params["bias"]
        assert self.net is not None
        with torch.inference_mode():
            x = torch.tensor(crop, dtype=torch.float32)[None, None] / 127.5 - 1
            return self.net(x)[0].numpy()

    def predict(self, crop: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
        scores = self.scores(crop)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(self.params["classes"][i]), float(scores[i])) for i in order]
