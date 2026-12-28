"""Runtime configuration, read from environment variables."""

import os
from pathlib import Path

CLASS_NAMES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")

MODEL_PATH = Path(os.getenv("MODEL_PATH", "/app/models/model_int8.onnx"))
REFERENCE_STATS_PATH = Path(os.getenv("REFERENCE_STATS_PATH", "/app/models/reference_stats.json"))
DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+psycopg2://ecosort:ecosort_dev@localhost:5432/ecosort"
)
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))

# Development keys; override them through the environment outside a local machine.
SEED_USERS = {
    "kevin": os.getenv("SEED_API_KEY_KEVIN", "dev-key-kevin"),
    "zuzanna": os.getenv("SEED_API_KEY_ZUZANNA", "dev-key-zuzanna"),
    "locust_user": os.getenv("SEED_API_KEY_LOCUST_USER", "dev-key-locust"),
}
