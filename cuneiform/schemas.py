from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from cuneiform.recognition import ModelName

Split = Literal["test", "validation"]
Group = Literal["known", "rare", "very_rare", "medium", "frequent"]
MetricName = Literal["macro_recall_1", "macro_recall_5", "macro_mrr_5", "accuracy"]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", from_attributes=True)


class Error(Schema):
    detail: str


class Login(Schema):
    username: str = Field(min_length=1, max_length=128)
    password: SecretStr = Field(min_length=1, max_length=256)


class Token(Schema):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="Срок действия в секундах")


class Parameters(Schema):
    seed: int
    fraction: int = Field(description="Доля обучающей части в процентах")
    train_samples: int
    train_classes: int
    augmentation: Literal["none", "shift", "contrast", "both"]
    epochs: int | None = None
    batch_size: int | None = None
    lr: float | None = None
    weighted: bool | None = None
    c: float | None = None
    top_k: int = 5


class Metrics(Schema):
    group: Group = Field(
        description="Частота в train. very_rare 1–5, medium 6–49, rare 1–49, frequent ≥50, known ≥1"
    )
    classes: int
    samples: int
    accuracy: float
    macro_recall_1: float = Field(description="Balanced accuracy по классам группы")
    macro_recall_5: float
    macro_mrr_5: float
    macro_recall_k: float | None = None


class Experiment(Schema):
    id: str
    dataset: str
    model: ModelName
    split: Split
    status: Literal["completed"]
    parameters: Parameters
    unseen_samples: int
    source_id: str | None = None


class Results(Experiment):
    metrics: list[Metrics]


class Bundle(Schema):
    deployed: dict[ModelName, str]
    experiments: list[Results]


class Evaluate(Schema):
    source_id: str = Field(
        min_length=1, max_length=120, description="ID сохранённого запуска из GET /experiments"
    )
    top_k: int = Field(
        ge=1, le=5, description="Сколько первых кандидатов оставить для расчёта Macro Recall@k"
    )


class Comparison(Schema):
    left: str
    right: str
    dataset: str
    split: Split
    group: Group
    metric: MetricName
    left_value: float
    right_value: float
    difference: float = Field(description="Правое значение минус левое, в долях единицы")


class ModelInfo(Schema):
    model: ModelName | Literal["compvis", "linenet"]
    experiment_id: str
    classes: int
    version: str = Field(description="SHA-256 файла весов")
    score_type: Literal["logit", "decision_function", "detection", "segmentation"]


class Info(Schema):
    description: str
    dataset: str
    primary_metric: str
    models: list[ModelInfo]


class Health(Schema):
    status: Literal["ok"]
    database: bool
    models: int


class Candidate(Schema):
    rank: int
    mzl: int = Field(description="Номер знака в Mesopotamisches Zeichenlexikon")
    score: float = Field(description="Логит CNN или значение решающей функции SVM. Не вероятность.")


class Prediction(Schema):
    id: int
    created_at: datetime
    model: ModelName
    experiment_id: str
    version: str
    duration_ms: float
    candidates: list[Candidate]


class Deleted(Schema):
    deleted: int


class Stats(Schema):
    calls: int
    p50_ms: float | None
    p95_ms: float | None


TabletModel = Literal["compvis", "cnn", "svm", "all"]


class Sign(Schema):
    bbox: tuple[int, int, int, int] = Field(
        description="x1, y1, x2, y2 в пикселях после учёта EXIF"
    )
    detection_score: float
    line_id: int | None
    compvis: int | None = Field(description="Класс MZL детектора vF")
    cnn: list[Candidate] | None
    svm: list[Candidate] | None
    agreement: bool | None


class Tablet(Schema):
    width: int
    height: int
    model: TabletModel
    lines: list[int] | None = Field(
        description="Оценки высоты строк в пикселях по оси y, сверху вниз"
    )
    signs: list[Sign]


class Lines(Schema):
    width: int
    height: int
    lines: list[int]


class ComparisonRow(Schema):
    model: Literal["cnn", "svm", "compvis"]
    matched_accuracy: float
    matched_macro_recall_rare: float
    end_to_end_recall: float
    expert_accuracy: float | None


class TabletMetrics(Schema):
    dataset: str
    segments: int
    proposals: int
    annotations: int
    matched: int
    matched_known: int
    known: int
    iou_threshold: float
    results: list[ComparisonRow]
