"""EcoSort inference API. The interface is documented in CONTRACT.md."""

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.api.auth import get_current_user
from src.api.config import MAX_UPLOAD_BYTES, MODEL_PATH, REFERENCE_STATS_PATH
from src.api.database import ApiUser, PredictionLog, get_db, init_db
from src.api.model import WasteClassifier
from src.api.preprocessing import (
    InvalidImageError,
    compute_image_stats,
    load_image,
    to_model_input,
)
from src.drift.detector import compute_drift_report

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    init_db()
    try:
        app.state.classifier = WasteClassifier(MODEL_PATH)
        logger.info("Model loaded: %s (%s)", MODEL_PATH, app.state.classifier.version)
    except Exception:
        # The API stays up so that /health can report the problem.
        app.state.classifier = None
        logger.exception("Model could not be loaded: %s", MODEL_PATH)
    yield


app = FastAPI(title="EcoSort API", version="0.1.0", lifespan=lifespan)

CurrentUser = Annotated[ApiUser, Depends(get_current_user)]
Database = Annotated[Session, Depends(get_db)]


class PredictionResponse(BaseModel):
    # Allows the contract field "model_version", whose prefix is reserved by pydantic.
    model_config = {"protected_namespaces": ()}

    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    latency_ms: float
    model_version: str
    user: str


@app.get("/health")
def health(request: Request) -> JSONResponse:
    loaded = request.app.state.classifier is not None
    return JSONResponse(
        {
            "status": "ok" if loaded else "error",
            "model_path": str(MODEL_PATH),
            "model_loaded": loaded,
        },
        status_code=200 if loaded else 503,
    )


# Synchronous on purpose: FastAPI runs it in a thread pool, so inference and
# database calls do not block the event loop.
@app.post("/predict")
def predict(
    request: Request, user: CurrentUser, db: Database, file: Annotated[UploadFile, File()]
) -> PredictionResponse:
    classifier: WasteClassifier | None = request.app.state.classifier
    if classifier is None:
        raise HTTPException(503, "Model not loaded")

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Image larger than {MAX_UPLOAD_BYTES} bytes")
    try:
        pixels = load_image(data)
    except InvalidImageError as exc:
        raise HTTPException(400, str(exc)) from exc

    probabilities, latency_ms = classifier.predict(to_model_input(pixels))
    predicted_class = max(probabilities, key=probabilities.__getitem__)
    confidence = probabilities[predicted_class]

    db.add(
        PredictionLog(
            user_id=user.id,
            model_version=classifier.version,
            predicted_class=predicted_class,
            confidence=confidence,
            latency_ms=latency_ms,
            **compute_image_stats(pixels),
        )
    )
    db.commit()

    return PredictionResponse(
        predicted_class=predicted_class,
        confidence=confidence,
        probabilities=probabilities,
        latency_ms=latency_ms,
        model_version=classifier.version,
        user=user.username,
    )


@app.get("/usage")
def usage(_: CurrentUser, db: Database) -> dict[str, list[dict[str, Any]]]:
    rows = db.execute(
        select(
            ApiUser.username,
            func.count(PredictionLog.id),
            func.avg(PredictionLog.latency_ms),
            func.max(PredictionLog.created_at),
        )
        .outerjoin(PredictionLog, PredictionLog.user_id == ApiUser.id)
        .group_by(ApiUser.id, ApiUser.username)
        .order_by(ApiUser.username)
    )
    return {
        "usage": [
            {
                "user": username,
                "request_count": count,
                "avg_latency_ms": avg_latency,
                "last_request_at": last_request,
            }
            for username, count, avg_latency, last_request in rows
        ]
    }


@app.get("/drift")
def drift(
    _: CurrentUser, db: Database, limit: Annotated[int, Query(ge=1, le=10_000)] = 500
) -> dict[str, Any]:
    try:
        reference_stats = json.loads(REFERENCE_STATS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.error("Cannot read %s: %s", REFERENCE_STATS_PATH, exc)
        raise HTTPException(503, "Reference statistics unavailable") from exc

    logs = db.scalars(
        select(PredictionLog)
        .order_by(PredictionLog.created_at.desc(), PredictionLog.id.desc())
        .limit(limit)
    )
    prod_records = [
        {
            "created_at": log.created_at.isoformat(),
            "model_version": log.model_version,
            "predicted_class": log.predicted_class,
            "confidence": log.confidence,
            "latency_ms": log.latency_ms,
            "mean_r": log.mean_r,
            "mean_g": log.mean_g,
            "mean_b": log.mean_b,
            "mean_brightness": log.mean_brightness,
        }
        for log in logs
    ]
    return compute_drift_report(reference_stats, prod_records)
