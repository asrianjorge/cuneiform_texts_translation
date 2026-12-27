import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
from PIL import Image, UnidentifiedImageError
from sqlalchemy import select
from sqlalchemy.orm import Session

from cuneiform.db import ExperimentRow, PredictionRow
from cuneiform.evaluation import evaluate
from cuneiform.recognition import ModelName, Recognizer, prepare
from cuneiform.schemas import (
    Bundle,
    Candidate,
    Comparison,
    Evaluate,
    Group,
    Info,
    MetricName,
    Metrics,
    ModelInfo,
    Prediction,
    Results,
    Stats,
)


class InvalidInput(Exception):
    pass


class UnknownExperiment(Exception):
    pass


MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 4_000_000


@dataclass
class Catalog:
    info: Info
    recognizers: dict[ModelName, Recognizer]
    descriptions: dict[ModelName, ModelInfo]
    predictions: Path

    @classmethod
    def load(cls, folder: Path, db: Session) -> "Catalog":
        bundle = Bundle.model_validate_json((folder / "experiments.json").read_bytes())
        runs = {item.id: item for item in bundle.experiments}
        models = {}
        descriptions = {}
        path = folder / "predictions.npz"
        with np.load(path, allow_pickle=False) as arrays:
            for split in ("test", "validation"):
                if not {f"{split}_truth", f"{split}_reference"} <= set(arrays.files):
                    raise ValueError(f"Нет данных для {split}")
            if not set(runs) <= set(arrays.files):
                raise ValueError("Нет предсказаний для части экспериментов")
        for model in ModelName:
            run = runs[bundle.deployed[model]]
            file = folder / f"{model}.npz"
            network = Recognizer.load(model, file)
            classes = len(network.params["classes"])
            if run.model != model or run.parameters.train_classes != classes or run.split != "test":
                raise ValueError(f"Несовместимый артефакт {model}")
            network.predict(np.zeros((48, 48), dtype=np.uint8))
            models[model] = network
            descriptions[model] = ModelInfo(
                model=model,
                experiment_id=run.id,
                classes=classes,
                version=hashlib.sha256(file.read_bytes()).hexdigest(),
                score_type="logit" if model == ModelName.cnn else "decision_function",
            )
        for item in runs.values():
            db.merge(ExperimentRow(**item.model_dump(mode="json")))
        db.commit()
        info = Info(
            description="CompVis vF локализует знаки на стороне таблички, LineNet оценивает строки. Классы можно сравнить с CNN и HOG + SVM. Код MZL обозначает класс знака, чтение определяется отдельно.",
            dataset=bundle.experiments[0].dataset,
            primary_metric="Macro Recall@1 (Balanced Accuracy), 1–49 примеров в обучении",
            models=list(descriptions.values()),
        )
        return cls(info, models, descriptions, path)


def classify(db: Session, catalog: Catalog, model: ModelName, content: bytes) -> Prediction:
    start = perf_counter()
    if len(content) > MAX_BYTES:
        raise InvalidInput("Файл больше 5 МиБ")
    try:
        with Image.open(BytesIO(content), formats=["PNG", "JPEG"]) as image:
            if image.width * image.height > MAX_PIXELS or min(image.size) < 4:
                raise InvalidInput("Ожидается вырезка от 4×4 до 4 миллионов пикселей")
            crop = prepare(image)
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
        SyntaxError,
        ValueError,
    ) as err:
        raise InvalidInput("Нужен корректный неоднотонный PNG или JPEG") from err
    version = catalog.descriptions[model]
    ranked = catalog.recognizers[model].predict(crop)
    candidates = [
        Candidate(mzl=code, rank=i, score=value) for i, (code, value) in enumerate(ranked, 1)
    ]
    row = PredictionRow(
        model=model.value,
        experiment_id=version.experiment_id,
        version=version.version,
        candidates=[c.model_dump() for c in candidates],
        duration_ms=(perf_counter() - start) * 1000,
    )
    db.add(row)
    db.commit()
    return Prediction.model_validate(row)


def experiment(db: Session, run_id: str) -> Results:
    row = db.get(ExperimentRow, run_id)
    if row is None:
        raise UnknownExperiment("Эксперимент не найден")
    return Results.model_validate(row)


def compare(left: Results, right: Results, group: Group, metric: MetricName) -> Comparison:
    if (left.dataset, left.split) != (right.dataset, right.split):
        raise InvalidInput("Сравнивайте одну версию данных и одну часть выборки")

    def score(run: Results) -> float:
        row = next(m for m in run.metrics if m.group == group)
        return float(getattr(row, metric))

    a, b = score(left), score(right)
    return Comparison(
        left=left.id,
        right=right.id,
        group=group,
        metric=metric,
        dataset=left.dataset,
        split=left.split,
        left_value=a,
        right_value=b,
        difference=b - a,
    )


def reevaluate(db: Session, catalog: Catalog, request: Evaluate) -> Results:
    """Calculate macro recall at a new cutoff from per-crop predictions, keeping groups fixed."""
    run = experiment(db, request.source_id)
    if run.source_id is not None:
        raise InvalidInput("Выберите исходный запуск обучения")
    with np.load(catalog.predictions, allow_pickle=False) as data:
        if run.id not in data:
            raise InvalidInput("Нет сохранённых предсказаний этой версии")
        metrics = evaluate(
            data[f"{run.split}_truth"],
            data[run.id],
            data[f"{run.split}_reference"],
            top_k=request.top_k,
        )
    run.metrics = [Metrics.model_validate(row) for row in metrics]
    run.source_id = run.id
    run.id = f"eval-{uuid4().hex}"
    run.parameters.top_k = request.top_k
    db.add(ExperimentRow(**run.model_dump(mode="json")))
    db.commit()
    return run


def statistics(db: Session) -> Stats:
    times = db.scalars(select(PredictionRow.duration_ms)).all()
    if not times:
        return Stats(calls=0, p50_ms=None, p95_ms=None)
    p50, p95 = np.percentile(times, [50, 95])
    return Stats(calls=len(times), p50_ms=float(p50), p95_ms=float(p95))
