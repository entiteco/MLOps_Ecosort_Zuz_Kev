"""Drift detection skeleton. Statistical tests are added in Phase 2.

The signature and the top-level keys of the report are fixed by CONTRACT.md.
"""

from statistics import fmean

FEATURES = ("mean_r", "mean_g", "mean_b", "mean_brightness")
MIN_RECORDS = 30


def compute_drift_report(reference_stats: dict, prod_records: list[dict]) -> dict:
    """Compare production records with the training reference.

    Until Phase 2, the status is always "pending_implementation" and
    "drift_detected" is None: the means are descriptive, not a verdict.
    """
    reference_features = reference_stats.get("features", {})
    features = {
        name: {
            "reference_mean": reference_features.get(name, {}).get("mean"),
            "production_mean": (
                fmean(record[name] for record in prod_records) if prod_records else None
            ),
        }
        for name in FEATURES
    }
    enough_data = len(prod_records) >= MIN_RECORDS
    return {
        "status": "pending_implementation",
        "reason": "drift_test_not_implemented" if enough_data else "insufficient_data",
        "drift_detected": None,
        "n_records": len(prod_records),
        "min_records": MIN_RECORDS,
        "features": features,
    }
