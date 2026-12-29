"""Export the trained model to ONNX, quantize it to INT8 and compare both versions.

Usage, from the repository root: python -m src.training.quantize_and_benchmark
"""

import argparse
import os
import platform
import tempfile
import time
from pathlib import Path

import mlflow
import numpy as np
import onnx
import onnxruntime as ort
import torch
from mlflow.models import infer_signature
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from sklearn.metrics import accuracy_score, f1_score

from src.api.config import CLASS_NAMES
from src.api.model import INPUT_NAME, OUTPUT_NAME, WasteClassifier
from src.api.preprocessing import IMAGE_SIZE
from src.training.data import DATA_DIR, load_split, normalize
from src.training.reference_stats import build_reference_stats, save_reference_stats
from src.training.train import (
    EXPERIMENT,
    REGISTERED_MODEL,
    TRACKING_URI,
    build_model,
    check_tracking_server,
)

OPSET = 17
# The first blocks have activation ranges too wide for 8 bits: quantizing any of them
# breaks the model. They stay in float32 and hold very few weights.
FLOAT_BLOCKS = tuple(f"/features/features.{index}/" for index in range(4))
# Largest accepted loss of validation macro F1 between FP32 and INT8.
MAX_F1_LOSS = 0.05


class CalibrationReader(CalibrationDataReader):
    def __init__(self, inputs: np.ndarray) -> None:
        self._batches = iter([{INPUT_NAME: image[np.newaxis]} for image in inputs])

    def get_next(self) -> dict | None:
        return next(self._batches, None)


def set_version(path: Path, version: str) -> None:
    """Write the metadata that the API reports as model_version."""
    model = onnx.load(path)
    onnx.helper.set_model_props(model, {"model_version": version})
    onnx.checker.check_model(model)
    onnx.save(model, path)


def export_fp32(checkpoint: dict, path: Path) -> None:
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    torch.onnx.export(
        model,
        (torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE),),
        str(path),
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        opset_version=OPSET,
        dynamo=False,
    )


def make_candidates(fp32: Path, calibration: np.ndarray, folder: Path) -> dict[str, Path]:
    prepared = folder / "prepared.onnx"
    quant_pre_process(str(fp32), str(prepared))
    float_nodes = [
        node.name for node in onnx.load(prepared).graph.node if node.name.startswith(FLOAT_BLOCKS)
    ]
    # Activation functions also stay in float32: in 8 bits, they break the model.
    partial = {"op_types_to_quantize": ["Conv", "Gemm"], "nodes_to_exclude": float_nodes}
    candidates = {}
    for name, method, options in (
        ("static_full", CalibrationMethod.Percentile, {}),
        ("static_partial_minmax", CalibrationMethod.MinMax, partial),
        ("static_partial_percentile", CalibrationMethod.Percentile, partial),
    ):
        candidates[name] = folder / f"{name}.onnx"
        quantize_static(
            str(prepared),
            str(candidates[name]),
            CalibrationReader(calibration),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            # Avoids integer saturation on servers without VNNI instructions.
            reduce_range=True,
            calibrate_method=method,
            **options,
        )
    candidates["dynamic"] = folder / "dynamic.onnx"
    quantize_dynamic(
        str(prepared),
        str(candidates["dynamic"]),
        weight_type=QuantType.QUInt8,
        per_channel=True,
        reduce_range=True,
    )
    return candidates


def predict_logits(path: Path, inputs: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.concatenate(
        [session.run([OUTPUT_NAME], {INPUT_NAME: image[np.newaxis]})[0] for image in inputs]
    )


def score(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    predicted = logits.argmax(1)
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "f1_macro": float(f1_score(labels, predicted, average="macro")),
    }


def measure_latency(
    paths: dict[str, Path], inputs: np.ndarray, runs: int, threads: int = 0
) -> dict[str, dict]:
    """Time single-image inferences. By default (0 threads), sessions are set as in the API.

    Models are timed in alternating blocks so that a busy machine affects them equally.
    """
    timings: dict[str, list[float]] = {name: [] for name in paths}
    block = 25
    for start in range(0, runs, block):
        for name, path in paths.items():
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            for step in range(-20, min(block, runs - start)):
                tensor = inputs[(start + step) % len(inputs)][np.newaxis]
                begin = time.perf_counter()
                session.run([OUTPUT_NAME], {INPUT_NAME: tensor})
                if step >= 0:  # Negative steps are the warmup.
                    timings[name].append((time.perf_counter() - begin) * 1000)
            del session
    return {
        name: {
            "latency_mean_ms": float(np.mean(values)),
            "latency_p50_ms": float(np.median(values)),
            "latency_p95_ms": float(np.percentile(values, 95)),
        }
        for name, values in timings.items()
    }


def write_report(path: Path, args, version, results, candidates, selected, counts) -> None:
    fp32, int8 = results["fp32"], results["int8"]

    def row(label: str, key: str, digits: int, scale: float = 1.0) -> str:
        a, b = fp32[key] * scale, int8[key] * scale
        return f"| {label} | {a:.{digits}f} | {b:.{digits}f} | {b - a:+.{digits}f} |"

    lines = [
        "# Benchmark de quantization : FP32 vs INT8",
        "",
        f"Modèle : MobileNetV3-Small, version {version}. Rapport généré par "
        "`python -m src.training.quantize_and_benchmark`.",
        "",
        "| Mesure | FP32 | INT8 | Écart |",
        "|---|---|---|---|",
        row("Taille (Mo)", "size_mb", 2),
        row("Accuracy (%)", "accuracy", 2, 100),
        row("F1-macro", "f1_macro", 4),
        row("Latence moyenne (ms)", "latency_mean_ms", 2),
        row("Latence médiane (ms)", "latency_p50_ms", 2),
        row("Latence P95 (ms)", "latency_p95_ms", 2),
        row("Latence médiane, 1 thread (ms)", "latency_1thread_p50_ms", 2),
        "",
        f"- Taux de compression : {fp32['size_mb'] / int8['size_mb']:.2f}x",
        "- Facteur d'accélération (latence médiane) : "
        f"{fp32['latency_p50_ms'] / int8['latency_p50_ms']:.2f}x "
        f"({fp32['latency_1thread_p50_ms'] / int8['latency_1thread_p50_ms']:.2f}x sur 1 thread). "
        "Au-dessous de 1x, la version INT8 est plus lente.",
        "",
        "## Choix de la méthode",
        "",
        "Méthodes comparées sur le jeu de validation. La meilleure en F1-macro est retenue : "
        f"`{selected}`. Le script échoue si elle perd plus de {MAX_F1_LOSS} de F1-macro face au "
        f"modèle FP32 ({counts['fp32_val_f1']:.4f}).",
        "",
        "- `static_full` et `dynamic` quantifient tout le réseau : la qualité s'effondre.",
        "- `static_partial_*` gardent en FP32 les blocs 0 à 3 et les fonctions d'activation. Une "
        "analyse couche par couche a montré que les premières convolutions produisent des valeurs "
        "trop étalées pour 8 bits. Ces blocs contiennent très peu de poids : la taille du fichier "
        "ne change presque pas.",
        "- Contrepartie : les conversions entre FP32 et INT8 autour des activations coûtent du "
        "temps, ce qui limite ou annule le gain de vitesse sur un modèle aussi petit.",
        "",
        "| Méthode | F1-macro (validation) | Latence médiane (ms) | Taille (Mo) |",
        "|---|---|---|---|",
        *(
            f"| `{name}` | {values['f1_macro']:.4f} | {values['latency_p50_ms']:.2f} "
            f"| {values['size_mb']:.2f} |"
            for name, values in candidates.items()
        ),
        "",
        "## Protocole",
        "",
        f"- Qualité mesurée sur le jeu de test complet ({counts['test']} images), qui n'intervient "
        "ni dans l'entraînement ni dans le choix de la méthode.",
        f"- Calibration statique : {counts['calibration']} images d'entraînement.",
        f"- Latence : {args.runs} inférences d'une image par modèle après échauffement, "
        "inférence ONNX seule, modèles mesurés en alternance.",
        f"- Machine : {platform.processor()}, {os.cpu_count()} processeurs logiques, "
        f"{platform.system()}, ONNX Runtime {ort.__version__}, CPU uniquement.",
        "- La latence dépend du processeur : le gain est à remesurer sur la VM de production.",
        "",
        "## Limite",
        "",
        "TrashNet contient des photos presque identiques d'un même objet. Au moins 7 des 378 "
        "images de test ont une quasi-jumelle dans l'entraînement, ce qui peut avantager "
        "légèrement les deux modèles.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def log_to_mlflow(paths, results, selected, version, report, stats, example, logits) -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"quantization-{version}"):
        mlflow.log_params({"model_version": version, "int8_method": selected, "opset": OPSET})
        for precision, values in results.items():
            mlflow.log_metrics({f"{precision}_{key}": value for key, value in values.items()})
        mlflow.log_artifact(str(report))
        mlflow.log_artifact(str(stats))
        signature = infer_signature(example, logits)
        mlflow.onnx.log_model(onnx.load(paths["fp32"]), name="model_fp32", signature=signature)
        info = mlflow.onnx.log_model(
            onnx.load(paths["int8"]),
            name="model_int8",
            signature=signature,
            registered_model_name=REGISTERED_MODEL,
        )
    client = mlflow.MlflowClient()
    registered = str(info.registered_model_version)
    client.set_registered_model_alias(REGISTERED_MODEL, "production", registered)
    client.set_model_version_tag(REGISTERED_MODEL, registered, "stage", "production")
    client.set_model_version_tag(REGISTERED_MODEL, registered, "precision", "int8")
    print(f"MLflow: {REGISTERED_MODEL} version {registered} is now 'production'")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--report", type=Path, default=Path("reports/quantization_benchmark.md"))
    parser.add_argument("--calibration-per-class", type=int, default=30)
    parser.add_argument("--runs", type=int, default=300)
    args = parser.parse_args()
    check_tracking_server(TRACKING_URI)

    checkpoint = torch.load(args.models_dir / "best_model.pt", weights_only=True)
    version = checkpoint["model_version"]
    train, val, test = (load_split(args.data_dir, name) for name in ("train", "val", "test"))
    val_inputs, test_inputs = normalize(val.images).numpy(), normalize(test.images).numpy()
    rng = np.random.default_rng(0)
    train_labels = train.labels.numpy()
    chosen = np.concatenate(
        [
            rng.choice(np.flatnonzero(train_labels == i), args.calibration_per_class, replace=False)
            for i in range(len(CLASS_NAMES))
        ]
    )
    calibration = normalize(train.images[torch.from_numpy(chosen)]).numpy()
    print("Data loaded", flush=True)

    paths = {name: args.models_dir / f"model_{name}.onnx" for name in ("fp32", "int8")}
    export_fp32(checkpoint, paths["fp32"])
    set_version(paths["fp32"], f"{version}-fp32")

    val_labels = val.labels.numpy()
    fp32_val_f1 = score(predict_logits(paths["fp32"], val_inputs), val_labels)["f1_macro"]
    with tempfile.TemporaryDirectory() as folder:
        files = make_candidates(paths["fp32"], calibration, Path(folder))
        latencies = measure_latency(files, val_inputs, 100)
        candidates = {
            name: {
                **score(predict_logits(file, val_inputs), val_labels),
                **latencies[name],
                "size_mb": file.stat().st_size / 1e6,
            }
            for name, file in files.items()
        }
        for name, values in candidates.items():
            print(name, {key: round(value, 4) for key, value in values.items()}, flush=True)
        selected = max(candidates, key=lambda name: candidates[name]["f1_macro"])
        print(f"Selected: {selected}", flush=True)
        if candidates[selected]["f1_macro"] < fp32_val_f1 - MAX_F1_LOSS:
            raise SystemExit(f"INT8 model rejected: F1 too far below FP32 ({fp32_val_f1:.4f})")
        paths["int8"].write_bytes(files[selected].read_bytes())
    set_version(paths["int8"], f"{version}-int8")

    # Same checks as the API at startup.
    for path in paths.values():
        WasteClassifier(path)

    logits = {name: predict_logits(path, test_inputs) for name, path in paths.items()}
    latencies = measure_latency(paths, test_inputs, args.runs)
    single_thread = measure_latency(paths, test_inputs, args.runs, threads=1)
    results = {
        name: {
            "size_mb": path.stat().st_size / 1e6,
            **score(logits[name], test.labels.numpy()),
            **latencies[name],
            "latency_1thread_p50_ms": single_thread[name]["latency_p50_ms"],
        }
        for name, path in paths.items()
    }
    counts = {
        "test": len(test.labels),
        "calibration": len(chosen),
        "fp32_val_f1": fp32_val_f1,
    }
    write_report(args.report, args, version, results, candidates, selected, counts)

    # Drift detection compares production with the model that is really deployed.
    holdout_logits = np.concatenate([predict_logits(paths["int8"], val_inputs), logits["int8"]])
    stats_path = args.models_dir / "reference_stats.json"
    save_reference_stats(
        build_reference_stats(
            f"{version}-int8",
            train.stats,
            train_labels,
            val.stats + test.stats,
            torch.from_numpy(holdout_logits).softmax(1).numpy(),
        ),
        stats_path,
    )
    print(args.report.read_text(encoding="utf-8"), flush=True)
    log_to_mlflow(
        paths, results, selected, version, args.report, stats_path, test_inputs[:1],
        logits["int8"][:1],
    )


if __name__ == "__main__":
    main()
