"""Run the API against a temporary SQLite database and the versioned model."""

import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_tmp_dir = tempfile.TemporaryDirectory()

# Must be set before src.api is imported.
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp_dir.name}/test.db"
os.environ["MODEL_PATH"] = str(ROOT / "models" / "model_int8.onnx")
os.environ["REFERENCE_STATS_PATH"] = str(ROOT / "models" / "reference_stats.json")
os.environ["SEED_API_KEY_KEVIN"] = "test-key-kevin"
os.environ["SEED_API_KEY_ZUZANNA"] = "test-key-zuzanna"
os.environ["SEED_API_KEY_LOCUST_USER"] = "test-key-locust"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src.api.database import Base, engine  # noqa: E402
from src.api.main import app  # noqa: E402


@pytest.fixture
def client():
    Base.metadata.drop_all(engine)
    with TestClient(app) as test_client:
        yield test_client
