"""CompVis LineNet FCN and approximate baselines for a single tablet face."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.signal import find_peaks
from torch import nn

from cuneiform.detector import dimensions, tensor, weights


class LineNet(nn.Module):
    def __init__(self, folder: Path):
        super().__init__()
        layers: list[nn.Module] = []
        for i, o, k, s, p in [(1, 64, 11, 4, 0), (64, 256, 5, 1, 2)]:
            layers.extend(
                [nn.Conv2d(i, o, k, s, p), nn.ReLU(), nn.MaxPool2d(3, 2), nn.LocalResponseNorm(1)]
            )
        for i, o in [(256, 384), (384, 384), (384, 256)]:
            layers.extend(
                [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o, affine=False), nn.ReLU()]
            )
        self.features = nn.Sequential(*layers, nn.MaxPool2d(3, 2))
        self.fc6 = nn.Conv2d(256, 512, 6)
        self.line_score = nn.Conv2d(512, 2, 1)
        state = weights(folder / "lines.npz")
        for key in ("fc6.weight", "line_score.weight"):
            state[key] = state[key].reshape_as(self.state_dict()[key])
        self.load_state_dict(state)
        self.eval()

    @torch.inference_mode()
    def baselines(self, image: Image.Image, scale: float) -> list[int]:
        w, h = dimensions(image, scale)
        x = nn.functional.pad(tensor(image, w, h), (112, 112, 112, 112), mode="replicate")
        prob = self.line_score(self.fc6(self.features(x)).relu()).softmax(1)[0, 1].numpy()
        # Project the foreground response onto the vertical axis. This assumes one column.
        profile = prob.mean(axis=1)
        peaks, _ = find_peaks(np.pad(profile, 1), height=0.15, prominence=0.04, distance=2)
        return [int(round((v - 1) * 32 * image.height / h)) for v in peaks if 0 < (v - 1) * 32 < h]
