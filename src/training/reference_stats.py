"""Build models/reference_stats.json, the reference used for drift detection.

Format: CONTRACT.md, section 3. The "samples" key is an addition for the KS and
Chi-2 tests. It comes from validation and test images: on the training images,
the model is overconfident.
"""

import json
from pathlib import Path

import numpy as np

from src.api.config import CLASS_NAMES

FEATURES = ("mean_r", "mean_g", "mean_b", "mean_brightness")
BIN_EDGES = np.linspace(0, 1, 11)


def build_reference_stats(
    model_version: str,
    train_stats: list[dict[str, float]],
    train_labels: np.ndarray,
    holdout_stats: list[dict[str, float]],
    holdout_probabilities: np.ndarray,
) -> dict:
    features = {}
    for name in FEATURES:
        values = np.array([row[name] for row in train_stats])
        features[name] = {
            "mean": round(float(values.mean()), 6),
            "std": round(float(values.std()), 6),
            "bin_edges": [round(float(edge), 1) for edge in BIN_EDGES],
            "bin_counts": np.histogram(values, bins=BIN_EDGES)[0].tolist(),
        }
    label_counts = np.bincount(train_labels, minlength=len(CLASS_NAMES))
    predicted_counts = np.bincount(holdout_probabilities.argmax(1), minlength=len(CLASS_NAMES))
    return {
        "model_version": model_version,
        "is_dummy": False,
        "n_samples": len(train_stats),
        "features": features,
        "class_distribution": {
            name: round(float(count / label_counts.sum()), 6)
            for name, count in zip(CLASS_NAMES, label_counts, strict=True)
        },
        "samples": {
            "source": "validation and test sets",
            "n_samples": len(holdout_stats),
            **{name: [round(row[name], 5) for row in holdout_stats] for name in FEATURES},
            "confidence": [round(float(value), 5) for value in holdout_probabilities.max(1)],
            "predicted_class_counts": {
                name: int(count) for name, count in zip(CLASS_NAMES, predicted_counts, strict=True)
            },
        },
    }


def save_reference_stats(stats: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
