import json

import numpy as np
import pytest

from src.api.config import CLASS_NAMES
from src.drift.detector import FEATURES, MIN_RECORDS, compute_drift_report

VERSION = "1.0.0-int8"
FREQUENCIES = [0.16, 0.19, 0.17, 0.23, 0.19, 0.06]


def draw(rng, size, brightness_shift=0.0, frequencies=FREQUENCIES, version=VERSION):
    brightness = rng.normal(0.65, 0.1, size) + brightness_shift
    classes = rng.choice(CLASS_NAMES, size, p=frequencies)
    return [
        {
            "model_version": version,
            "predicted_class": str(classes[i]),
            "confidence": float(rng.beta(9, 1)),
            **{name: float(brightness[i] + rng.normal(0, 0.02)) for name in FEATURES},
        }
        for i in range(size)
    ]


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def reference(rng):
    records = draw(rng, 700)
    predicted = [record["predicted_class"] for record in records]
    return {
        "model_version": VERSION,
        "samples": {
            "n_samples": len(records),
            **{name: [r[name] for r in records] for name in (*FEATURES, "confidence")},
            "predicted_class_counts": {name: predicted.count(name) for name in CLASS_NAMES},
        },
    }


def test_no_drift(reference, rng):
    report = compute_drift_report(reference, draw(rng, 300))
    assert report["status"] == "ok"
    assert report["reason"] is None
    assert report["drift_detected"] is False
    assert report["global_drift_detected"] is False
    assert report["n_records"] == 300


def test_false_alerts_are_rare(reference, rng):
    alerts = [
        compute_drift_report(reference, draw(rng, 200))["drift_detected"] for _ in range(100)
    ]
    assert sum(alerts) <= 10


def test_brightness_drift(reference, rng):
    report = compute_drift_report(reference, draw(rng, 100, brightness_shift=-0.2))
    assert report["global_drift_detected"] is True
    brightness = report["features"]["mean_brightness"]
    assert brightness["drift_detected"] is True
    assert brightness["p_value"] < 0.001
    assert brightness["production_mean"] < brightness["reference_mean"]
    assert report["outputs"]["predicted_class"]["p_value"] > 0.001


def test_class_drift(reference, rng):
    report = compute_drift_report(
        reference, draw(rng, 100, frequencies=[0.02, 0.02, 0.02, 0.02, 0.9, 0.02])
    )
    assert report["global_drift_detected"] is True
    assert report["outputs"]["predicted_class"]["drift_detected"] is True


def test_classes_with_zero_frequency(reference, rng):
    # "trash" is absent from both sides, "plastic" only from the reference.
    reference["samples"]["predicted_class_counts"].update(trash=0, plastic=0)
    report = compute_drift_report(
        reference, draw(rng, 100, frequencies=[0.2, 0.2, 0.2, 0.2, 0.2, 0.0])
    )
    result = report["outputs"]["predicted_class"]
    assert np.isfinite(result["statistic"])
    assert result["drift_detected"] is True


def test_single_class_everywhere(reference, rng):
    reference["samples"]["predicted_class_counts"] = {"glass": 700}
    report = compute_drift_report(reference, draw(rng, 100, frequencies=[0, 1, 0, 0, 0, 0]))
    assert report["outputs"]["predicted_class"]["p_value"] == pytest.approx(1)


@pytest.mark.parametrize("size", [0, 1, MIN_RECORDS - 1])
def test_not_enough_data(reference, rng, size):
    report = compute_drift_report(reference, draw(rng, size))
    assert report["reason"] == "insufficient_data"
    assert report["drift_detected"] is None
    assert report["features"]["mean_r"]["p_value"] is None


def test_other_model_is_excluded_from_output_tests(reference, rng):
    report = compute_drift_report(reference, draw(rng, 100, version="dummy-0.1.0"))
    assert report["status"] == "ok"
    assert report["n_records_same_model"] == 0
    assert report["outputs"]["confidence"]["drift_detected"] is None
    assert report["features"]["mean_r"]["p_value"] is not None


def test_reference_without_samples(rng):
    report = compute_drift_report({"model_version": VERSION, "features": {}}, draw(rng, 100))
    assert report["reason"] == "reference_samples_missing"
    assert report["drift_detected"] is None


def test_report_is_json_serializable(reference, rng):
    json.dumps(compute_drift_report(reference, draw(rng, 100)), allow_nan=False)
