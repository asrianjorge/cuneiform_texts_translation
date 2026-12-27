import hashlib
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from cuneiform.config import Settings
from cuneiform.db import connect
from cuneiform.routes import router
from cuneiform.schemas import ModelInfo
from cuneiform.service import Catalog, InvalidInput, UnknownExperiment
from cuneiform.tablet import TabletReader


def create_app(config: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        settings = config or Settings()
        app.state.config = settings
        engine = connect(settings.database_url)
        app.state.engine = engine
        try:
            with Session(engine) as db:
                app.state.catalog = Catalog.load(settings.artifacts_dir, db)
            torch.set_num_threads(2)
            app.state.reader = TabletReader(settings.artifacts_dir, app.state.catalog.recognizers)
            app.state.catalog.info.models.extend(
                [
                    ModelInfo(
                        model="compvis",
                        experiment_id="CompVis-vF",
                        classes=239,
                        version=hashlib.sha256(
                            (settings.artifacts_dir / "fpn_net_vF.npz").read_bytes()
                        ).hexdigest(),
                        score_type="detection",
                    ),
                    ModelInfo(
                        model="linenet",
                        experiment_id="CompVis-LineNet-vpub",
                        classes=2,
                        version=hashlib.sha256(
                            (settings.artifacts_dir / "lines.npz").read_bytes()
                        ).hexdigest(),
                        score_type="segmentation",
                    ),
                ]
            )
            yield
        finally:
            engine.dispose()

    app = FastAPI(
        title="Клинопись · распознавание знаков",
        version="0.3.0",
        lifespan=lifespan,
        description="Для одного знака используйте /forward, для стороны таблички /recognize или /annotate. Для защищённых запросов получите JWT через /auth/token и нажмите Authorize.",
    )

    @app.exception_handler(InvalidInput)
    async def invalid(request: Request, error: InvalidInput) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(error)})

    @app.exception_handler(UnknownExperiment)
    async def missing(request: Request, error: UnknownExperiment) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(error)})

    app.include_router(router)
    return app


app = create_app()
