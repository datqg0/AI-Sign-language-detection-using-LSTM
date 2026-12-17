"""Evaluation utilities, confusion matrix visualization, and CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader

from .dataset import SignSequenceDataset, generate_synthetic_dataset, load_dataset_from_dir
from .model import load_checkpoint


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    actions: Sequence[str],
    device: str | torch.device = "cpu",
    criterion: nn.Module | None = None,
) -> dict[str, Any]:
    """Evaluate a model on a dataloader and return accuracy, F1, loss, and confusion matrix."""
    model.eval()
    loss_fn = criterion or nn.CrossEntropyLoss()

    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss = loss_fn(logits, targets)

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = torch.argmax(logits, dim=-1)
            y_true.extend(targets.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    label_indices = list(range(len(actions)))
    cm = confusion_matrix(y_true, y_pred, labels=label_indices)
    report = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=list(actions),
        output_dict=True,
        zero_division=0,
    )

    return {
        "loss": total_loss / max(total_samples, 1),
        "accuracy": float(accuracy_score(y_true, y_pred)) if total_samples else 0.0,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "num_samples": total_samples,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    actions: Sequence[str],
    out_path: str | Path,
) -> Path:
    """Save an annotated confusion matrix heatmap image."""
    cm_arr = np.asarray(cm, dtype=int)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ticks = np.arange(len(actions))
    ax.set(
        xticks=ticks,
        yticks=ticks,
        xticklabels=list(actions),
        yticklabels=list(actions),
        ylabel="True Label",
        xlabel="Predicted Label",
        title="Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(
                j,
                i,
                format(cm_arr[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained SignLSTM checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to model .pt file.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory of test data.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Evaluate on synthetic benchmark sequences matching checkpoint actions.",
    )
    parser.add_argument("--samples-per-class", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    model, config, _ = load_checkpoint(args.checkpoint, device=args.device)

    if args.data_dir is not None:
        X, y, _ = load_dataset_from_dir(
            args.data_dir,
            actions=config.actions,
            sequence_length=config.sequence_length,
            normalize=True,
        )
    elif args.synthetic:
        X, y, _ = generate_synthetic_dataset(
            actions=config.actions,
            samples_per_class=args.samples_per_class,
            sequence_length=config.sequence_length,
            seed=args.seed,
            normalize=True,
        )
    else:
        raise ValueError("Specify either --data-dir or --synthetic for evaluation.")

    loader = DataLoader(SignSequenceDataset(X, y, augment=False), batch_size=args.batch_size)
    metrics = evaluate_model(model, loader, config.actions, device=args.device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "eval_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm_path = plot_confusion_matrix(
        metrics["confusion_matrix"],
        config.actions,
        args.output_dir / "confusion_matrix.png",
    )
    print(
        f"Accuracy: {metrics['accuracy']:.4f} | Macro F1: {metrics['macro_f1']:.4f} | "
        f"Loss: {metrics['loss']:.4f}"
    )
    print(f"Saved metrics to {metrics_path} and confusion matrix to {cm_path}")
    return metrics


if __name__ == "__main__":
    main()
