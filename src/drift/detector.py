"""Data drift detection: compare production predictions with the reference samples.

Input drift: Kolmogorov-Smirnov (KS) tests on the image colors and brightness.
Output drift: KS test on the confidence and Chi-2 test on the predicted classes.

The signature and the top-level keys of the report are fixed by CONTRACT.md.
"""

import numpy as np
from scipy.stats import chi2_contingency, ks_2samp

FEATURES = ("mean_r", "mean_g", "mean_b", "mean_brightness")
OUTPUTS = ("confidence", "predicted_class")
MIN_RECORDS = 30
ALPHA = 0.05
# Six tests at 5% would raise a false global alert far more often than 5% of the time.
# The global verdict therefore uses the Bonferroni correction.
GLOBAL_ALPHA = ALPHA / (len(FEATURES) + len(OUTPUTS))


def _summary(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "median": float(np.median(values)),
        "max": float(np.max(values)),
    }


def _verdict(test: str, statistic: float | None, p_value: float | None) -> dict:
    return {
        "test": test,
        "statistic": statistic,
        "p_value": p_value,
        "drift_detected": None if p_value is None else p_value < ALPHA,
    }


def _ks_report(reference: list[float], production: list[float], enough_data: bool) -> dict:
    statistic = p_value = None
    if enough_data and reference:
        result = ks_2samp(reference, production)
        statistic, p_value = float(result.statistic), float(result.pvalue)
    reference_summary, production_summary = _summary(reference), _summary(production)
    return {
        **_verdict("ks", statistic, p_value),
        "reference_mean": reference_summary["mean"] if reference_summary else None,
        "production_mean": production_summary["mean"] if production_summary else None,
        "reference": reference_summary,
        "production": production_summary,
    }


def _chi2_report(reference: dict[str, int], production: list[str], enough_data: bool) -> dict:
    classes = sorted(set(reference) | set(production))
    counts = np.array(
        [
            [reference.get(name, 0) for name in classes],
            [production.count(name) for name in classes],
        ]
    )
    statistic = p_value = None
    if enough_data and counts[0].sum() > 0:
        # A class absent from both sides has an expected count of zero.
        used = counts[:, counts.sum(axis=0) > 0]
        # Homogeneity test: unlike a goodness-of-fit test, it takes into account that the
        # reference is itself a sample, which avoids false alerts.
        result = chi2_contingency(used, correction=False)
        statistic, p_value = float(result.statistic), float(result.pvalue)

    def frequencies(row: np.ndarray) -> dict[str, float]:
        total = max(int(row.sum()), 1)
        return {name: int(count) / total for name, count in zip(classes, row, strict=True)}

    return {
        **_verdict("chi2", statistic, p_value),
        "reference": frequencies(counts[0]),
        "production": frequencies(counts[1]),
    }


def compute_drift_report(reference_stats: dict, prod_records: list[dict]) -> dict:
    """Compare production records with the reference samples.

    The status is "ok" when the tests could run. Otherwise it is "pending_implementation",
    "reason" says why, and the verdicts are None.

    Output tests only use the records of the reference model: another model has other
    confidences, which would look like drift.
    """
    samples = reference_stats.get("samples", {})
    reference_version = reference_stats.get("model_version")
    same_model = [
        record
        for record in prod_records
        if record.get("model_version", reference_version) == reference_version
    ]
    enough_inputs = len(prod_records) >= MIN_RECORDS
    enough_outputs = len(same_model) >= MIN_RECORDS

    features = {
        name: _ks_report(
            samples.get(name, []), [record[name] for record in prod_records], enough_inputs
        )
        for name in FEATURES
    }
    outputs = {
        "confidence": _ks_report(
            samples.get("confidence", []),
            [record["confidence"] for record in same_model],
            enough_outputs,
        ),
        "predicted_class": _chi2_report(
            samples.get("predicted_class_counts", {}),
            [record["predicted_class"] for record in same_model],
            enough_outputs,
        ),
    }

    if not samples:
        reason = "reference_samples_missing"
    elif not enough_inputs:
        reason = "insufficient_data"
    else:
        reason = None
    p_values = [
        metric["p_value"]
        for metric in (*features.values(), *outputs.values())
        if metric["p_value"] is not None
    ]
    drift_detected = min(p_values) < GLOBAL_ALPHA if reason is None else None
    return {
        "status": "ok" if reason is None else "pending_implementation",
        "reason": reason,
        "drift_detected": drift_detected,
        "global_drift_detected": drift_detected,
        "n_records": len(prod_records),
        "n_records_same_model": len(same_model),
        "n_reference": samples.get("n_samples", 0),
        "min_records": MIN_RECORDS,
        "alpha": ALPHA,
        "global_alpha": GLOBAL_ALPHA,
        "features": features,
        "outputs": outputs,
    }
