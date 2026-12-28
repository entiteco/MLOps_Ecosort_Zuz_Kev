"""Generate a placeholder ONNX model and reference statistics.

The model respects the tensor contract but has random weights: its predictions
are meaningless. The training pipeline replaces both files.

Usage: python scripts/create_dummy_model.py [--force]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
MODEL_VERSION = "dummy-0.1.0"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def build_model() -> onnx.ModelProto:
    """Global average pooling followed by a linear layer with int8 weights."""
    rng = np.random.default_rng(42)
    weights = rng.integers(-127, 128, size=(3, len(CLASS_NAMES)), dtype=np.int8)
    graph = helper.make_graph(
        nodes=[
            helper.make_node("GlobalAveragePool", ["input"], ["pooled"]),
            helper.make_node("Flatten", ["pooled"], ["flat"], axis=1),
            helper.make_node("DequantizeLinear", ["weights_int8", "scale", "zero"], ["weights"]),
            helper.make_node("MatMul", ["flat", "weights"], ["output"]),
        ],
        name="ecosort_dummy",
        inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])],
        outputs=[helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, len(CLASS_NAMES)])],
        initializer=[
            numpy_helper.from_array(weights, "weights_int8"),
            numpy_helper.from_array(np.array(1 / 127, dtype=np.float32), "scale"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "zero"),
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="ecosort",
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    helper.set_model_props(
        model, {"model_version": MODEL_VERSION, "classes": ",".join(CLASS_NAMES)}
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def build_reference_stats() -> dict:
    """Synthetic values in the format described by CONTRACT.md."""
    rng = np.random.default_rng(42)
    n_samples = 1000
    red, green, blue = (
        np.clip(rng.normal(mean, 0.12, n_samples), 0, 1) for mean in (0.66, 0.63, 0.59)
    )
    samples = {
        "mean_r": red,
        "mean_g": green,
        "mean_b": blue,
        "mean_brightness": 0.299 * red + 0.587 * green + 0.114 * blue,
    }
    bin_edges = np.linspace(0, 1, 11)
    return {
        "model_version": MODEL_VERSION,
        "is_dummy": True,
        "n_samples": n_samples,
        "features": {
            name: {
                "mean": round(float(values.mean()), 6),
                "std": round(float(values.std()), 6),
                "bin_edges": [round(float(edge), 1) for edge in bin_edges],
                "bin_counts": np.histogram(values, bins=bin_edges)[0].tolist(),
            }
            for name, values in samples.items()
        },
        "class_distribution": {name: round(1 / len(CLASS_NAMES), 6) for name in CLASS_NAMES},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite existing files")
    args = parser.parse_args()

    model_path = MODELS_DIR / "model_int8.onnx"
    stats_path = MODELS_DIR / "reference_stats.json"
    existing = [path.name for path in (model_path, stats_path) if path.exists()]
    if existing and not args.force:
        parser.error(f"{', '.join(existing)} already present in models/; use --force to overwrite")

    MODELS_DIR.mkdir(exist_ok=True)
    onnx.save(build_model(), model_path)
    stats = json.dumps(build_reference_stats(), indent=2) + "\n"
    stats_path.write_text(stats, encoding="utf-8")
    print(f"Written: {model_path}")
    print(f"Written: {stats_path}")


if __name__ == "__main__":
    main()
