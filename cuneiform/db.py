from collections.abc import Iterator
from datetime import UTC, datetime

from fastapi import Request
from sqlalchemy import JSON, DateTime, Float, String, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class Base(DeclarativeBase):
    pass


class ExperimentRow(Base):
    __tablename__ = "experiments"
    id: Mapped[str] = mapped_column(String(120), primary_key=True)
    model: Mapped[str] = mapped_column(String(16))
    dataset: Mapped[str] = mapped_column(String(100))
    split: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(16))
    parameters: Mapped[dict[str, str | int | float | bool | None]] = mapped_column(JSON)
    metrics: Mapped[list[dict[str, str | int | float | None]]] = mapped_column(JSON)
    unseen_samples: Mapped[int]
    source_id: Mapped[str | None] = mapped_column(String(120))


class PredictionRow(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    model: Mapped[str] = mapped_column(String(16))
    experiment_id: Mapped[str] = mapped_column(String(120))
    version: Mapped[str] = mapped_column(String(64))
    duration_ms: Mapped[float] = mapped_column(Float)
    candidates: Mapped[list[dict[str, int | float]]] = mapped_column(JSON)


def connect(url: str) -> Engine:
    args = {"check_same_thread": False} if url.startswith("sqlite") else {"connect_timeout": 5}
    return create_engine(url, pool_pre_ping=True, connect_args=args)


def get_db(request: Request) -> Iterator[Session]:
    with Session(request.app.state.engine, expire_on_commit=False) as session:
        yield session
