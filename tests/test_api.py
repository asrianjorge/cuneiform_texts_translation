import secrets
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path

import jwt
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import SecretStr

from cuneiform.config import Settings
from cuneiform.main import create_app

SAMPLE = Path("examples/sign.png").read_bytes()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    url = f"sqlite:///{tmp_path}/test.db"
    cfg = Config("alembic.ini")
    cfg.attributes["database_url"] = url
    command.upgrade(cfg, "head")
    command.check(cfg)
    return Settings(
        database_url=url,
        jwt_secret=SecretStr(secrets.token_hex(32)),
        admin_password=SecretStr(secrets.token_hex(20)),
        admin_user="tester",
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def auth(client: TestClient, settings: Settings) -> dict[str, str]:
    login = client.post(
        "/auth/token",
        json={
            "username": settings.admin_user,
            "password": settings.admin_password.get_secret_value(),
        },
    )
    assert login.status_code == 200
    return {"Authorization": "Bearer " + login.json()["access_token"]}


def test_info_and_docs(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "database": True, "models": 4}
    response = client.get("/info")
    assert response.status_code == 200
    assert {m["model"] for m in response.json()["models"]} == {"svm", "cnn", "compvis", "linenet"}
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert paths["/history"]["delete"]["security"]
    assert paths["/experiments"]["post"]["security"]
    assert "multipart/form-data" in paths["/forward"]["post"]["requestBody"]["content"]


def test_invalid_requests(client: TestClient) -> None:
    assert client.post("/forward").status_code == 422
    assert (
        client.post("/forward", files={"file": SAMPLE}, data={"model": "missing"}).status_code
        == 422
    )
    assert client.post("/forward", files={"file": b"invalid"}).status_code == 400
    assert client.post("/forward", files={"file": b"x" * (5 * 1024 * 1024 + 1)}).status_code == 400
    buf = BytesIO()
    Image.new("L", (128, 128)).save(buf, format="PNG")
    assert client.post("/forward", files={"file": buf.getvalue()}).status_code == 400
    assert client.get("/experiments?limit=0").status_code == 422
    assert client.get("/experiments/missing/metrics").status_code == 404
    assert client.get("/stats").json() == {"calls": 0, "p50_ms": None, "p95_ms": None}


def test_jwt(client: TestClient, settings: Settings) -> None:
    assert client.get("/history").status_code == 401
    assert client.delete("/history").status_code == 401
    assert (
        client.post("/auth/token", json={"username": "tester", "password": "wrong"}).status_code
        == 401
    )
    assert client.post("/experiments", json={"source_id": "x", "top_k": 3}).status_code == 401
    assert client.get("/history", headers={"Authorization": "Bearer invalid"}).status_code == 401
    now = datetime.now(UTC)
    for name, offset, code in [("tester", -1, 401), ("viewer", 60, 403)]:
        token = jwt.encode(
            {
                "iss": "cuneiform-api",
                "sub": name,
                "iat": now - timedelta(seconds=60),
                "exp": now + timedelta(seconds=offset),
            },
            settings.jwt_secret.get_secret_value(),
            algorithm="HS256",
        )
        assert (
            client.delete("/history", headers={"Authorization": f"Bearer {token}"}).status_code
            == code
        )


def test_inference_history(client: TestClient, auth: dict[str, str]) -> None:
    for name in ("cnn", "svm"):
        response = client.post(
            "/forward", files={"file": ("sign.png", SAMPLE, "image/png")}, data={"model": name}
        )
        assert response.status_code == 200
        result = response.json()
        assert result["model"] == name
        assert [x["rank"] for x in result["candidates"]] == [1, 2, 3, 4, 5]
        with np.load("artifacts/predictions.npz") as preds:
            assert [x["mzl"] for x in result["candidates"]] == preds[result["experiment_id"]][
                0
            ].tolist()
        items = client.get(f"/history?model={name}", headers=auth).json()
        assert len(items) == 1 and items[0]["id"] == result["id"]
    stats = client.get("/stats").json()
    assert stats["calls"] == 2
    assert stats["p95_ms"] >= stats["p50_ms"] > 0
    assert client.delete("/history", headers=auth).json() == {"deleted": 2}
    assert client.get("/history", headers=auth).json() == []


def test_experiment_flow(client: TestClient, auth: dict[str, str]) -> None:
    saved = client.get("/experiments?split=test&model=svm&limit=1").json()
    assert len(saved) == 1
    test = saved[0]["id"]
    val = client.get("/experiments?split=validation&model=cnn").json()[0]["id"]
    assert client.get(f"/models/compare?left={test}&right={val}").status_code == 400
    comparison = client.get("/models/compare").json()
    assert comparison["difference"] == pytest.approx(
        comparison["right_value"] - comparison["left_value"]
    )
    assert comparison["left"] == test
    for k in (1, 3, 5):
        response = client.post("/experiments", headers=auth, json={"source_id": test, "top_k": k})
        assert response.status_code == 201
        run = response.json()
        assert client.get(f"/experiments/{run['id']}/metrics").json() == run
        assert run["source_id"] == test
        for row in run["metrics"]:
            assert (
                row["macro_recall_1"] - 1e-8
                <= row["macro_recall_k"]
                <= row["macro_recall_5"] + 1e-8
            )
            if k != 3:
                assert row["macro_recall_k"] == pytest.approx(row[f"macro_recall_{k}"])
    assert (
        client.post("/experiments", headers=auth, json={"source_id": test, "top_k": 0}).status_code
        == 422
    )


def test_restart(settings: Settings) -> None:
    with TestClient(create_app(settings)) as first:
        before = first.get("/experiments?limit=100").json()
        assert first.post("/forward", files={"file": SAMPLE}).status_code == 200
    with TestClient(create_app(settings)) as second:
        assert second.get("/experiments?limit=100").json() == before
        assert second.get("/stats").json()["calls"] == 1


@pytest.mark.parametrize(
    ("filename", "label", "cnn_rank", "svm_rank"),
    [("mzl737.png", 737, 1, 2), ("mzl851.png", 851, 3, 1)],
)
def test_comparison_examples(
    client: TestClient, filename: str, label: int, cnn_rank: int, svm_rank: int
) -> None:
    data = (Path("examples") / filename).read_bytes()
    for model, rank in [("cnn", cnn_rank), ("svm", svm_rank)]:
        result = client.post("/forward", files={"file": data}, data={"model": model})
        assert result.json()["candidates"][rank - 1]["mzl"] == label


def test_tablet(client: TestClient) -> None:
    from cuneiform.detector import overlap
    from research.tablets import match

    truth = np.array([[10, 10, 20, 20], [30, 10, 40, 20]])
    assert match(truth, truth[[1, 1, 0]]) == {1: (0, 1.0), 0: (2, 1.0)}
    assert overlap(truth[0], truth)[1] == 0
    with Image.open("examples/tablet.jpg") as img:
        buf = BytesIO()
        img.crop((420, 540, 705, 788)).save(buf, format="PNG")
    files = {"file": buf.getvalue()}
    assert client.post("/recognize", files=files, data={"model": "no"}).status_code == 422
    assert client.post("/detect", files={"file": b"bad"}).status_code == 400
    assert client.post("/lines", files=files).status_code == 200
    assert client.get("/tablets/metrics").json()["matched_known"] > 0
    detected = client.post("/detect", files=files, data={"scale": 3.6}).json()["signs"]
    assert detected
    for model in ("compvis", "cnn", "svm", "all"):
        res = client.post("/recognize", files=files, data={"model": model, "scale": 3.6}).json()
        assert len(res["signs"]) == len(detected)
        first = res["signs"][0]
        for m in ["cnn", "svm", "compvis"]:
            assert (first[m] is not None) == (model in (m, "all"))
        assert (first["agreement"] is not None) == (model == "all")
    png = client.post("/annotate", files=files, data={"lines": True})
    assert png.status_code == 200 and png.content.startswith(b"\x89PNG")
