"""Run CompVis once for localization. Only requested crop classifiers are evaluated."""

from io import BytesIO
from pathlib import Path
from threading import Lock

from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from cuneiform.detector import Detector, detect_page
from cuneiform.lines import LineNet
from cuneiform.recognition import ModelName, Recognizer, prepare
from cuneiform.schemas import Candidate, Sign, Tablet, TabletMetrics, TabletModel
from cuneiform.service import InvalidInput

MAX_BYTES = 16 * 1024 * 1024


def decode(content: bytes) -> Image.Image:
    if len(content) > MAX_BYTES:
        raise InvalidInput("Файл больше 16 МиБ")
    try:
        with Image.open(BytesIO(content), formats=["JPEG", "PNG"]) as src:
            if min(src.size) < 64 or src.width * src.height > 16_000_000 or max(src.size) > 8192:
                raise InvalidInput("Стороны от 64 до 8192 пикселей, площадь до 16 Мп")
            image = ImageOps.exif_transpose(src).convert("L")
            if len(set(image.getextrema())) == 1:
                raise InvalidInput("Однотонный снимок")
            return image
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
        SyntaxError,
        ValueError,
    ) as err:
        raise InvalidInput("Ожидается PNG или JPEG") from err


class TabletReader:
    def __init__(self, folder: Path, models: dict[ModelName, Recognizer]):
        self.detector = Detector(folder)
        self.lines = LineNet(folder)
        self.models = models
        self.lock = Lock()
        self.metrics = TabletMetrics.model_validate_json(
            (folder / "tablet_metrics.json").read_bytes()
        )

    def read(
        self, img: Image.Image, model: TabletModel, scale: float, threshold: float, lines: bool
    ) -> Tablet:
        ys = self.lines.baselines(img, scale) if lines else None
        signs = []
        for box, label, score in detect_page(self.detector, img, scale, threshold):
            _, t, _, b = box
            line_id = None
            if ys:
                mid = (t + b) / 2
                nearest = min(range(len(ys)), key=lambda i: abs(ys[i] - mid))
                if abs(ys[nearest] - mid) <= b - t:
                    line_id = nearest + 1
            by_model = {}
            if model != "compvis":
                try:
                    crop = prepare(img.crop(box))
                except ValueError:
                    continue
                for name, net in self.models.items():
                    if model in ("all", name):
                        by_model[name] = [
                            Candidate(rank=j, mzl=code, score=value)
                            for j, (code, value) in enumerate(net.predict(crop), 1)
                        ]
            agreement = (
                all(c[0].mzl == label for c in by_model.values()) if model == "all" else None
            )
            signs.append(
                Sign(
                    bbox=box,
                    detection_score=score,
                    line_id=line_id,
                    compvis=label if model in ("all", "compvis") else None,
                    cnn=by_model.get(ModelName.cnn),
                    svm=by_model.get(ModelName.svm),
                    agreement=agreement,
                )
            )
        signs.sort(
            key=lambda s: (s.line_id or 10000, s.bbox[0] if s.line_id else s.bbox[1], s.bbox[0])
        )
        return Tablet(width=img.width, height=img.height, model=model, lines=ys, signs=signs)


def annotate(image: Image.Image, page: Tablet) -> bytes:
    rgb = image.convert("RGB")
    draw = ImageDraw.Draw(rgb)
    for y in page.lines or []:
        draw.line((0, y, image.width, y), fill="#78bdf5", width=2)
    for sign in sorted(page.signs, key=lambda s: s.detection_score):
        x, y, _, _ = sign.bbox
        color = "#ffc04c" if sign.agreement is False else "#27edbd"
        draw.rectangle(sign.bbox, outline=color, width=2)
        ids = [sign.compvis] + [v[0].mzl for v in (sign.cnn, sign.svm) if v]
        text = "/".join(str(i) for i in ids if i is not None)
        pos = (x + 1, max(0, y - 13))
        draw.rectangle(draw.textbbox(pos, text), fill="#142f38")
        draw.text(pos, text, fill=color)
    buffer = BytesIO()
    rgb.save(buffer, format="PNG")
    return buffer.getvalue()
