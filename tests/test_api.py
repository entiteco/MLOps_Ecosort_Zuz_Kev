import io

import pytest
from PIL import Image
from sqlalchemy import select

from src.api import main
from src.api.config import CLASS_NAMES
from src.api.database import ApiUser, PredictionLog, SessionLocal

KEVIN = {"X-API-Key": "test-key-kevin"}


def image_file(color=(255, 0, 0), size=(320, 200)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return {"file": ("image.png", buffer.getvalue(), "image/png")}


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_path"].endswith("model_int8.onnx")


def test_missing_model_is_reported(client, monkeypatch):
    monkeypatch.setattr(main.app.state, "classifier", None)
    assert client.get("/health").status_code == 503
    assert client.get("/health").json()["model_loaded"] is False
    assert client.post("/predict", headers=KEVIN, files=image_file()).status_code == 503


@pytest.mark.parametrize(
    "method, path", [("POST", "/predict"), ("GET", "/usage"), ("GET", "/drift")]
)
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_auth_required(client, method, path, headers):
    assert client.request(method, path, headers=headers).status_code == 401


def test_inactive_user_is_rejected(client):
    with SessionLocal() as db:
        db.scalar(select(ApiUser).where(ApiUser.username == "kevin")).is_active = False
        db.commit()
    assert client.get("/usage", headers=KEVIN).status_code == 401


def test_seed_users_have_hashed_keys(client):
    with SessionLocal() as db:
        users = {user.username: user.api_key for user in db.scalars(select(ApiUser))}
    assert set(users) == {"kevin", "zuzanna", "locust_user"}
    assert "test-key-kevin" not in users.values()


def test_predict_returns_contract_and_logs_row(client):
    response = client.post("/predict", headers=KEVIN, files=image_file())
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "predicted_class",
        "confidence",
        "probabilities",
        "latency_ms",
        "model_version",
        "user",
    }
    assert tuple(body["probabilities"]) == CLASS_NAMES
    assert sum(body["probabilities"].values()) == pytest.approx(1)
    assert body["confidence"] == max(body["probabilities"].values())
    assert body["probabilities"][body["predicted_class"]] == body["confidence"]
    assert body["user"] == "kevin"

    with SessionLocal() as db:
        log = db.scalars(select(PredictionLog)).one()
    assert log.predicted_class == body["predicted_class"]
    assert log.model_version == body["model_version"]
    assert (log.mean_r, log.mean_g, log.mean_b) == pytest.approx((1, 0, 0))
    assert log.mean_brightness == pytest.approx(0.299)


def test_predict_rejects_invalid_image(client):
    files = {"file": ("image.png", b"not an image", "image/png")}
    assert client.post("/predict", headers=KEVIN, files=files).status_code == 400


def test_predict_rejects_large_upload(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 10)
    assert client.post("/predict", headers=KEVIN, files=image_file()).status_code == 413


def test_usage_counts_requests_per_user(client):
    for _ in range(2):
        client.post("/predict", headers=KEVIN, files=image_file())
    rows = {row["user"]: row for row in client.get("/usage", headers=KEVIN).json()["usage"]}
    assert rows["kevin"]["request_count"] == 2
    assert rows["kevin"]["avg_latency_ms"] > 0
    assert rows["kevin"]["last_request_at"] is not None
    assert rows["zuzanna"]["request_count"] == 0
    assert rows["zuzanna"]["last_request_at"] is None


def test_drift_report(client):
    empty = client.get("/drift", headers=KEVIN)
    assert empty.status_code == 200
    assert empty.json()["status"] == "pending_implementation"
    assert empty.json()["n_records"] == 0

    for _ in range(3):
        client.post("/predict", headers=KEVIN, files=image_file())
    body = client.get("/drift", headers=KEVIN, params={"limit": 2}).json()
    assert body["n_records"] == 2
    assert body["features"]["mean_r"]["production_mean"] == pytest.approx(1)
    assert body["features"]["mean_r"]["reference_mean"] is not None
