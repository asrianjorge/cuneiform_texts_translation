from typing import Annotated, Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from sqlalchemy import delete, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from cuneiform import auth, service, tablet
from cuneiform import schemas as s
from cuneiform.config import Settings
from cuneiform.db import ExperimentRow, PredictionRow, get_db
from cuneiform.recognition import ModelName

router = APIRouter()
Db = Annotated[Session, Depends(get_db)]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0)]
PROTECTED = [Depends(auth.require_admin)]
AUTH: dict[int | str, dict[str, Any]] = {
    401: {"model": s.Error, "description": "Требуется действующий JWT"},
    403: {"model": s.Error, "description": "Нет прав администратора"},
}
MISSING: dict[int | str, dict[str, Any]] = {
    404: {"model": s.Error, "description": "Неизвестный ID эксперимента"}
}
BAD: dict[int | str, dict[str, Any]] = {
    400: {"model": s.Error, "description": "Некорректное изображение или несовместимые данные"}
}


def catalog(request: Request) -> service.Catalog:
    return request.app.state.catalog


Models = Annotated[service.Catalog, Depends(catalog)]


@router.get("/info", tags=["Сервис"], summary="Задача, метрика и версии моделей")
def info(models: Models) -> s.Info:
    return models.info


@router.get(
    "/health",
    tags=["Сервис"],
    summary="Готовность моделей и базы",
    responses={503: {"model": s.Error}},
)
def health(db: Db, models: Models) -> s.Health:
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError as err:
        raise HTTPException(503, "База недоступна") from err
    if len(models.recognizers) != len(ModelName):
        raise HTTPException(503, "Модели недоступны")
    return s.Health(status="ok", database=True, models=len(models.info.models))


@router.post(
    "/auth/token",
    tags=["Доступ"],
    summary="Получить JWT администратора",
    responses={401: AUTH[401]},
)
def token(login: s.Login, config: Annotated[Settings, Depends(auth.settings)]) -> s.Token:
    """Введите ADMIN_USER и ADMIN_PASSWORD из локального .env. Скопируйте access_token в Authorize."""
    return auth.issue(login, config)


@router.get("/models", tags=["Распознавание"], summary="Доступные веса и тип оценки")
def models_list(models: Models) -> list[s.ModelInfo]:
    return models.info.models


@router.post(
    "/forward", tags=["Распознавание"], summary="Пять кандидатов для одного знака", responses=BAD
)
def forward(
    db: Db,
    models: Models,
    file: Annotated[UploadFile, File(description="Вырезка одного знака, PNG или JPEG, до 5 МиБ")],
    model: Annotated[ModelName, Form(description="cnn или svm")] = ModelName.cnn,
) -> s.Prediction:
    """Результат записывается в историю без исходного файла и его имени. Оценки сравнимы только внутри одного ответа."""
    return service.classify(db, models, model, file.file.read(service.MAX_BYTES + 1))


@router.get("/experiments", tags=["Исследование"], summary="Параметры и статусы запусков")
def experiments(
    db: Db,
    model: ModelName | None = None,
    split: s.Split | None = None,
    limit: Limit = 50,
    offset: Offset = 0,
) -> list[s.Experiment]:
    query = select(ExperimentRow)
    if model is not None:
        query = query.where(ExperimentRow.model == model)
    if split is not None:
        query = query.where(ExperimentRow.split == split)
    items = db.scalars(query.order_by(ExperimentRow.id).limit(limit).offset(offset))
    return [s.Experiment.model_validate(row) for row in items]


@router.get(
    "/experiments/{id}/metrics",
    tags=["Исследование"],
    summary="Метрики по частотным группам",
    responses=MISSING,
)
def results(id: str, db: Db) -> s.Results:
    """Метрики измерены в долях единицы. Вне словаря модели примеры учитываются отдельно."""
    return service.experiment(db, id)


@router.get(
    "/models/compare",
    tags=["Исследование"],
    summary="Сравнить два запуска на одной выборке",
    responses={**BAD, **MISSING},
)
def compare(
    db: Db,
    models: Models,
    left: str | None = None,
    right: str | None = None,
    group: s.Group = "rare",
    metric: s.MetricName = "macro_recall_1",
) -> s.Comparison:
    """По умолчанию слева SVM, справа CNN для тех весов, которые загружены в сервис. Можно передать два ID из /experiments."""
    a = service.experiment(
        db, left if left is not None else models.descriptions[ModelName.svm].experiment_id
    )
    b = service.experiment(
        db, right if right is not None else models.descriptions[ModelName.cnn].experiment_id
    )
    return service.compare(a, b, group, metric)


@router.post(
    "/experiments",
    tags=["Исследование"],
    summary="Запустить расчёт Recall@k по сохранённым прогнозам",
    status_code=201,
    dependencies=PROTECTED,
    responses={**AUTH, **BAD, **MISSING},
)
def evaluate(payload: s.Evaluate, db: Db, models: Models) -> s.Results:
    """Администратор выбирает исходный запуск и k от 1 до 5. Сервер вычисляет macro_recall_k по отдельным вырезкам, сохраняет результат с новым ID. Переобучения нет."""
    return service.reevaluate(db, models, payload)


@router.get(
    "/history",
    tags=["История"],
    summary="Последние предсказания сервиса",
    dependencies=PROTECTED,
    responses=AUTH,
)
def history(
    db: Db, model: ModelName | None = None, limit: Limit = 25, offset: Offset = 0
) -> list[s.Prediction]:
    query = select(PredictionRow)
    if model is not None:
        query = query.where(PredictionRow.model == model)
    rows = db.scalars(query.order_by(PredictionRow.id.desc()).limit(limit).offset(offset))
    return [s.Prediction.model_validate(row) for row in rows]


@router.delete(
    "/history",
    tags=["История"],
    summary="Очистить историю вызовов /forward",
    dependencies=PROTECTED,
    responses=AUTH,
)
def clear_history(db: Db) -> s.Deleted:
    """Удаляет историю всего демонстрационного сервиса. Результаты экспериментов сохраняются."""
    ids = db.scalars(delete(PredictionRow).returning(PredictionRow.id)).all()
    db.commit()
    return s.Deleted(deleted=len(ids))


@router.get(
    "/stats", tags=["История"], summary="Число успешных вызовов и квантили времени обработки"
)
def stats(db: Db) -> s.Stats:
    """По сохранённой истории. Время в мс от декодирования изображения до получения кандидатов, без сети и записи в БД."""
    return service.statistics(db)


def reader(request: Request) -> tablet.TabletReader:
    return request.app.state.reader


Reader = Annotated[tablet.TabletReader, Depends(reader)]
Photo = Annotated[
    UploadFile, File(description="Одна сторона таблички. PNG или JPEG до 16 МиБ и 16 Мп")
]
Scale = Annotated[
    float, Form(ge=0.25, le=4, description="Масштаб. Для examples/tablet.jpg рекомендуется 3.6")
]
Threshold = Annotated[float, Form(ge=0.05, le=0.95, description="Порог оценки детектора")]
Choice = Annotated[
    s.TabletModel, Form(description="compvis, cnn, svm или all. Рамки всегда предлагает CompVis")
]


@router.post("/detect", tags=["Табличка"], summary="Найти знаки и классы CompVis vF", responses=BAD)
def detect(
    engine: Reader, file: Photo, scale: Scale = 2.0, threshold: Threshold = 0.15
) -> s.Tablet:
    return recognize(engine, file, "compvis", scale, threshold, False)


@router.post(
    "/recognize", tags=["Табличка"], summary="Сравнить ответы на найденных рамках", responses=BAD
)
def recognize(
    engine: Reader,
    file: Photo,
    model: Choice = "all",
    scale: Scale = 2.0,
    threshold: Threshold = 0.15,
    lines: Annotated[bool, Form()] = False,
) -> s.Tablet:
    """Выберите один классификатор или все три. LineNet опциональна. Строки оцениваются для одной колонки. До 500 рамок. Снимок и ответ не сохраняются."""
    with engine.lock:
        img = tablet.decode(file.file.read(tablet.MAX_BYTES + 1))
        return engine.read(img, model, scale, threshold, lines)


@router.post(
    "/lines", tags=["Табличка"], summary="Оценить высоты строк по карте LineNet", responses=BAD
)
def lines(engine: Reader, file: Photo, scale: Scale = 2.0) -> s.Lines:
    """Пики средней вероятности вдоль оси y для одной стороны с одной колонкой."""
    with engine.lock:
        img = tablet.decode(file.file.read(tablet.MAX_BYTES + 1))
        return s.Lines(width=img.width, height=img.height, lines=engine.lines.baselines(img, scale))


@router.post(
    "/annotate",
    tags=["Табличка"],
    summary="Получить PNG с рамками и кодами MZL",
    response_class=Response,
    responses={
        **BAD,
        200: {"content": {"image/png": {"schema": {"type": "string", "format": "binary"}}}},
    },
)
def annotate(
    engine: Reader,
    file: Photo,
    model: Choice = "all",
    scale: Scale = 2.0,
    threshold: Threshold = 0.15,
    lines: Annotated[bool, Form()] = False,
) -> Response:
    """В режиме all подписи идут в порядке CompVis / CNN / SVM. Несовпадения выделены оранжевым."""
    with engine.lock:
        img = tablet.decode(file.file.read(tablet.MAX_BYTES + 1))
        page = engine.read(img, model, scale, threshold, lines)
        return Response(tablet.annotate(img, page), media_type="image/png")


@router.get(
    "/tablets/metrics", tags=["Исследование"], summary="Сравнить модели на одних и тех же детекциях"
)
def tablet_metrics(engine: Reader) -> s.TabletMetrics:
    """Сопоставление без учёта класса по IoU ≥ 0,5. Доли на известных классах. Пропуски входят в сквозную полноту."""
    return engine.metrics
