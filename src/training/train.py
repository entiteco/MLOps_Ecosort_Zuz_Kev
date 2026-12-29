"""Fine-tune MobileNetV3-Small on TrashNet and track the run in MLflow.

Usage, from the repository root: python -m src.training.train
"""

import argparse
import copy
import os
import time
import urllib.request
from pathlib import Path

import matplotlib
import mlflow
import numpy as np
import torch
from mlflow.models import infer_signature
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision.transforms import v2

from src.api.config import CLASS_NAMES
from src.training.data import DATA_DIR, AugmentedDataset, Split, load_split, normalize
from src.training.reference_stats import build_reference_stats, save_reference_stats

matplotlib.use("Agg")

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT = "ecosort-training"
REGISTERED_MODEL = "ecosort-classifier"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def check_tracking_server(uri: str) -> None:
    """Fail right away instead of after the training if MLflow is not running."""
    if not uri.startswith("http"):
        return
    try:
        urllib.request.urlopen(f"{uri.rstrip('/')}/health", timeout=5).close()
    except OSError as exc:
        raise SystemExit(
            f"MLflow is unreachable at {uri} ({exc}). Start it with: docker compose up -d mlflow"
        ) from exc


def build_model(pretrained: bool = True) -> nn.Module:
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASS_NAMES))
    return model


@torch.inference_mode()
def predict_logits(model: nn.Module, images: torch.Tensor, device: torch.device) -> torch.Tensor:
    model.eval()
    return torch.cat([model(normalize(batch.to(device))).cpu() for batch in images.split(64)])


def evaluate(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    predicted = logits.argmax(1).numpy()
    return {
        "loss": nn.functional.cross_entropy(logits, labels).item(),
        "accuracy": float(accuracy_score(labels, predicted)),
        "f1_macro": float(f1_score(labels, predicted, average="macro")),
    }


def fit(model: nn.Module, train: Split, val: Split, args, device: torch.device) -> dict:
    """Train the model and return the weights with the best validation macro F1."""
    transform = v2.Compose(
        [
            v2.RandomResizedCrop(224, scale=(0.7, 1.0), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ]
    )
    loader = DataLoader(
        AugmentedDataset(train, transform),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )
    # Rare classes weigh more, so that "trash" is not ignored.
    counts = torch.bincount(train.labels, minlength=len(CLASS_NAMES))
    criterion = nn.CrossEntropyLoss(
        weight=(len(train.labels) / (len(CLASS_NAMES) * counts)).float().to(device),
        label_smoothing=args.label_smoothing,
    )
    # The pretrained layers only need small adjustments, the new head learns faster.
    head = list(model.classifier.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": args.lr},
            {"params": head, "lr": args.lr * args.head_lr_factor},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[group["lr"] for group in optimizer.param_groups],
        total_steps=args.epochs * len(loader),
        pct_start=0.2,
    )

    best = {"f1_macro": -1.0, "epoch": 0, "state": None}
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        losses, predicted, expected = [], [], []
        for images, labels in loader:
            logits = model(normalize(images.to(device)))
            loss = criterion(logits, labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
            predicted.append(logits.detach().argmax(1).cpu())
            expected.append(labels)
        predicted, expected = torch.cat(predicted), torch.cat(expected)

        val_metrics = evaluate(predict_logits(model, val.images, device), val.labels)
        metrics = {
            "train_loss": float(np.mean(losses)),
            "train_accuracy": float(accuracy_score(expected, predicted)),
            "train_f1_macro": float(f1_score(expected, predicted, average="macro")),
            **{f"val_{name}": value for name, value in val_metrics.items()},
        }
        mlflow.log_metrics(metrics, step=epoch)
        print(
            f"epoch {epoch:>2}/{args.epochs}  train_loss={metrics['train_loss']:.3f}  "
            f"val_loss={metrics['val_loss']:.3f}  val_acc={metrics['val_accuracy']:.3f}  "
            f"val_f1={metrics['val_f1_macro']:.3f}  ({time.perf_counter() - start:.0f}s)",
            flush=True,
        )
        if metrics["val_f1_macro"] > best["f1_macro"]:
            best = {
                "f1_macro": metrics["val_f1_macro"],
                "epoch": epoch,
                "state": copy.deepcopy(model.state_dict()),
            }
        elif epoch - best["epoch"] >= args.patience:
            print(f"No improvement for {args.patience} epochs, stopping")
            break
    return best


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--model-version", default="1.0.0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--head-lr-factor", type=float, default=4.0)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-per-class", type=int, help="quick trial on a few images")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    check_tracking_server(TRACKING_URI)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    torch.manual_seed(args.seed)
    device = pick_device()

    train, val, test = (
        load_split(args.data_dir, name, args.limit_per_class) for name in ("train", "val", "test")
    )
    print(f"device={device}  train={len(train.labels)}  val={len(val.labels)}  "
          f"test={len(test.labels)}")

    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "architecture": "mobilenet_v3_small",
                "device": device.type,
                "n_train": len(train.labels),
                "n_val": len(val.labels),
                "n_test": len(test.labels),
                **{k: v for k, v in vars(args).items() if k not in ("data_dir", "output_dir")},
            }
        )
        model = build_model().to(device)
        best = fit(model, train, val, args, device)
        model.load_state_dict(best["state"])

        # The test set is used only once, after the best epoch has been chosen.
        test_logits = predict_logits(model, test.images, device)
        test_metrics = evaluate(test_logits, test.labels)
        mlflow.log_metrics({f"test_{name}": value for name, value in test_metrics.items()})
        mlflow.log_metric("best_epoch", best["epoch"])

        predicted = test_logits.argmax(1)
        report = classification_report(
            test.labels, predicted, target_names=CLASS_NAMES, zero_division=0
        )
        mlflow.log_text(report, "classification_report.txt")
        display = ConfusionMatrixDisplay.from_predictions(
            test.labels, predicted, display_labels=CLASS_NAMES, xticks_rotation=45, cmap="Blues"
        )
        display.figure_.tight_layout()
        mlflow.log_figure(display.figure_, "confusion_matrix.png")

        val_logits = predict_logits(model, val.images, device)
        stats_path = args.output_dir / "reference_stats.json"
        save_reference_stats(
            build_reference_stats(
                args.model_version,
                train.stats,
                train.labels.numpy(),
                val.stats + test.stats,
                torch.cat([val_logits, test_logits]).softmax(1).numpy(),
            ),
            stats_path,
        )
        mlflow.log_artifact(str(stats_path))

        model.cpu().eval()
        checkpoint = args.output_dir / "best_model.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "model_version": args.model_version,
                "run_id": run.info.run_id,
            },
            checkpoint,
        )
        example = normalize(test.images[:1])
        with torch.inference_mode():
            signature = infer_signature(example.numpy(), model(example).numpy())
        mlflow.pytorch.log_model(
            model,
            name="model",
            signature=signature,
            input_example=example.numpy(),
            registered_model_name=REGISTERED_MODEL,
        )

    print(f"\nBest epoch: {best['epoch']}\n{report}")
    print(f"Saved {checkpoint} and {stats_path}")


if __name__ == "__main__":
    main()
