"""CPU adapter for Dencker et al. (2020), CompVis FPN-SSD vF.
Architecture and label map from CompVis/cuneiform-sign-detection-code @25308b62.
One foreground hypothesis per anchor and class-agnostic NMS for crop comparison.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from cuneiform.checkpoints import check_labels, load_arrays

Box = tuple[int, int, int, int]
Detection = tuple[Box, int, float]


def weights(path: Path) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(a) for k, a in load_arrays(path).items()}


def conv(i: int, o: int, k: int, stride: int = 1, groups: int = 1) -> list[nn.Module]:
    return [
        nn.Conv2d(i, o, k, stride, k // 2, groups=groups, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU6(),
    ]


class Residual(nn.Module):
    def __init__(self, i: int, o: int, t: int, stride: int):
        super().__init__()
        h = i * t
        self.skip = i == o and stride == 1
        self.conv = nn.Sequential(
            *conv(i, h, 1),
            *conv(h, h, 3, stride, h),
            nn.Conv2d(h, o, 1, bias=False),
            nn.BatchNorm2d(o),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        return x + out if self.skip else out


class Pyramid(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        stages: list[nn.Module] = [nn.Sequential(*conv(1, 20, 3, 2))]
        i = 20
        for o, n, s in [(10, 1, 2), (15, 2, 2), (20, 3, 2), (40, 4, 2), (60, 3, 1), (100, 3, 1)]:
            stage = nn.Sequential()
            blocks = []
            for j in range(n):
                blocks.append(Residual(i, o, 1 if o == 10 else 6, s if j == 0 else 1))
                i = o
            stage.add_module("mobile_block", nn.Sequential(*blocks))
            stages.append(stage)
        self.features = nn.Sequential(*stages, nn.Sequential(*conv(i, 512, 1)))
        self.toplayer = nn.Conv2d(512, 256, 1)
        self.conv6 = nn.Conv2d(512, 256, 3, 2, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.features(x)
        return self.toplayer(x), self.conv6(x)


def head(channels: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for _ in range(4):
        layers.extend([nn.Conv2d(256, 256, 3, padding=1), nn.ReLU()])
    return nn.Sequential(*layers, nn.Conv2d(256, 12 * channels, 3, padding=1))


def anchors(h: int, w: int, height: int, width: int, base: int) -> torch.Tensor:
    grid = torch.cartesian_prod(torch.arange(h), torch.arange(w)).flip(1)
    centers = (grid + 0.5) * torch.tensor([width / w, height / h])
    # The repeated 2:1 ratio is part of the published vF anchor order.
    sizes = torch.tensor(
        [
            [base * math.sqrt(r) * s, base * s / math.sqrt(r)]
            for r in (2, 1, 2, 3)
            for s in (1, 2 ** (1 / 3), 2 ** (2 / 3))
        ]
    )
    return torch.cat([centers.repeat_interleave(12, dim=0), sizes.repeat(h * w, 1)], dim=1)


def overlap(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    delta = np.minimum(box[2:], others[:, 2:]) - np.maximum(box[:2], others[:, :2])
    inter = np.maximum(delta, 0).prod(axis=1)
    union = np.prod(box[2:] - box[:2]) + np.prod(others[:, 2:] - others[:, :2], axis=1) - inter
    return inter / np.maximum(union, 1)


def nms(boxes: np.ndarray, scores: np.ndarray, limit: int = 500) -> list[int]:
    remaining = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while len(remaining) and len(keep) < limit:
        first = int(remaining[0])
        keep.append(first)
        rest = remaining[1:]
        remaining = rest[overlap(boxes[first], boxes[rest]) <= 0.5]
    return keep


def dimensions(image: Image.Image, scale: float) -> tuple[int, int]:
    factor = min(scale, 2048 / max(image.size), math.sqrt(2_400_000 / (image.width * image.height)))
    return max(1, round(image.width * factor)), max(1, round(image.height * factor))


def tensor(image: Image.Image, width: int, height: int) -> torch.Tensor:
    gray = image.convert("L").resize((width, height), Image.Resampling.BILINEAR)
    return torch.tensor(np.asarray(gray), dtype=torch.float32)[None, None] / 255 - 0.5


class Detector(nn.Module):
    def __init__(self, folder: Path):
        super().__init__()
        self.fpn = Pyramid()
        self.loc_head = head(4)
        self.cls_head = head(240)
        check_labels(folder / "mzl.json")
        self.labels = json.loads((folder / "mzl.json").read_text())
        self.load_state_dict(weights(folder / "fpn_net_vF.npz"))
        self.eval()

    @torch.inference_mode()
    def detect(
        self, image: Image.Image, scale: float = 2.0, threshold: float = 0.15
    ) -> list[Detection]:
        w, h = dimensions(image, scale)
        x = tensor(image, w, h)
        found = []
        for level, base in zip(self.fpn(x), (128, 256), strict=True):
            loc = self.loc_head(level).permute(0, 2, 3, 1).reshape(-1, 4)
            logits = self.cls_head(level).permute(0, 2, 3, 1).reshape(-1, 240)
            scores, labels = logits.softmax(1)[:, 1:].max(1)
            mask = scores >= threshold
            ref = anchors(level.shape[-2], level.shape[-1], h, w, base)[mask]
            offsets = loc[mask]
            center = ref[:, :2] + ref[:, 2:] * offsets[:, :2]
            radius = ref[:, 2:] * offsets[:, 2:].exp() / 2
            boxes = torch.cat((center - radius, center + radius), 1)
            boxes[:, 0::2].clamp_(0, w).mul_(image.width / w)
            boxes[:, 1::2].clamp_(0, h).mul_(image.height / h)
            found.append(torch.column_stack((boxes.round(), labels[mask] + 1, scores[mask])))
        data = torch.cat(found).numpy()
        data = data[(data[:, 2] - data[:, 0] >= 4) & (data[:, 3] - data[:, 1] >= 4)]
        out = []
        for idx in nms(data[:, :4], data[:, 5]):
            left, t, r, b, label, score = data[idx]
            out.append(((int(left), int(t), int(r), int(b)), self.labels[int(label)], float(score)))
        return out


# Local scoring of overlapping windows keeps the peak memory independent of full scan size.
def detect_page(
    detector: Detector, image: Image.Image, scale: float = 2.0, threshold: float = 0.15
) -> list[Detection]:
    scale = min(scale, 4096 / max(image.size), math.sqrt(12_000_000 / (image.width * image.height)))
    span = int(1500 / scale)
    step = max(1, int(1200 / scale))

    def starts(length: int) -> list[int]:
        last = max(0, length - span)
        return (
            list(range(0, last, step)) + [last]
            if last % step == 0
            else np.linspace(0, last, math.ceil(last / step) + 1, dtype=int).tolist()
        )

    hits = []
    for y in starts(image.height):
        for x in starts(image.width):
            tile = image.crop((x, y, min(image.width, x + span), min(image.height, y + span)))
            for (left, t, r, b), mzl, score in detector.detect(tile, scale, threshold):
                hits.append(((left + x, t + y, r + x, b + y), mzl, score))
    if not hits:
        return []
    keep = nms(np.array([b for b, _, _ in hits]), np.array([s for _, _, s in hits]))
    return [hits[i] for i in keep]
