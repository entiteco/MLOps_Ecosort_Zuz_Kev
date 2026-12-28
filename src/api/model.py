"""ONNX model loading and inference."""

import hashlib
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.api.config import CLASS_NAMES
from src.api.preprocessing import IMAGE_SIZE

INPUT_NAME = "input"
OUTPUT_NAME = "output"


class ModelContractError(RuntimeError):
    """The ONNX file does not respect CONTRACT.md."""


def softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


class WasteClassifier:
    def __init__(self, path: Path) -> None:
        self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._check_contract()
        metadata = self._session.get_modelmeta().custom_metadata_map
        self.version = metadata.get("model_version") or (
            "sha256-" + hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        )

    def _check_contract(self) -> None:
        inputs = [item.name for item in self._session.get_inputs()]
        outputs = [item.name for item in self._session.get_outputs()]
        if inputs != [INPUT_NAME] or OUTPUT_NAME not in outputs:
            raise ModelContractError(f"Unexpected tensors: inputs={inputs}, outputs={outputs}")
        # Also warms up the session before the first request.
        logits = self._run(np.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32))
        if logits.shape != (1, len(CLASS_NAMES)) or logits.dtype != np.float32:
            raise ModelContractError(f"Unexpected output: {logits.shape} {logits.dtype}")

    def _run(self, tensor: np.ndarray) -> np.ndarray:
        return self._session.run([OUTPUT_NAME], {INPUT_NAME: tensor})[0]

    def predict(self, tensor: np.ndarray) -> tuple[dict[str, float], float]:
        """Return the probability of each class and the inference latency in ms."""
        start = time.perf_counter()
        logits = self._run(tensor)
        latency_ms = (time.perf_counter() - start) * 1000
        probabilities = softmax(logits[0].astype(np.float64))
        return dict(zip(CLASS_NAMES, probabilities.tolist(), strict=True)), latency_ms
