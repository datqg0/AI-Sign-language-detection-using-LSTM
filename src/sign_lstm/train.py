"""Training pipeline with early stopping, LR scheduling, and test evaluation."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import ProjectConfig
from .dataset import (
    SignSequenceDataset,
    generate_synthetic_dataset,
    load_dataset_from_dir,
    stratified_splits,
)
from .evaluate import evaluate_model, plot_confusion_matrix
from .model import build_model, load_checkpoint, save_checkpoint


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def plot_training_curves(history: dict[str, list[float]], out_path: str | Path) -> Path:
    """Plot train/validation loss and accuracy curves to PNG."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train Acc")
    axes[1].plot(epochs, history["val_acc"], label="Val Acc")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str | torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        correct += int((torch.argmax(logits, dim=-1) == targets).sum().item())
        total += batch_size

    return total_loss / max(total, 1), correct / max(total, 1)


def train_pipeline(
    config: ProjectConfig,
    X: np.ndarray,
    y: np.ndarray,
    output_dir: str | Path = "outputs",
    device: str = "cpu",
) -> dict[str, Any]:
    """Run full train/val/test split, optimization, early stopping, and evaluation."""
    set_seed(config.seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test = stratified_splits(
        X, y, val_size=config.val_size, test_size=config.test_size, seed=config.seed
    )

    train_loader = DataLoader(
        SignSequenceDataset(
            X_train, y_train, augment=config.augment, noise_std=config.noise_std, seed=config.seed
        ),
        batch_size=config.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        SignSequenceDataset(X_val, y_val, augment=False),
        batch_size=config.batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        SignSequenceDataset(X_test, y_test, augment=False),
        batch_size=config.batch_size,
        shuffle=False,
    )

    model = build_model(config).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(config.patience // 3, 2)
    )

    ckpt_path = out_dir / "best_model.pt"
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
    }

    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc = _run_train_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate_model(
            model, val_loader, config.actions, device=device, criterion=criterion
        )
        val_loss = val_metrics["loss"]
        val_acc = val_metrics["accuracy"]
        val_f1 = val_metrics["macro_f1"]
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            save_checkpoint(
                ckpt_path,
                model,
                config,
                metrics={"best_epoch": epoch, "best_val_loss": best_val_loss, "val_acc": val_acc},
            )
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 10 == 0 or epochs_without_improvement == config.patience:
            print(
                f"Epoch {epoch:03d}/{config.epochs:03d} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} val_f1={val_f1:.3f}"
            )

        if epochs_without_improvement >= config.patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    best_model, _, ckpt_meta = load_checkpoint(ckpt_path, device=device)
    test_metrics = evaluate_model(
        best_model, test_loader, config.actions, device=device, criterion=criterion
    )
    save_checkpoint(ckpt_path, best_model, config, metrics={**ckpt_meta, "test": test_metrics})

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    plot_training_curves(history, out_dir / "training_curves.png")
    plot_confusion_matrix(
        test_metrics["confusion_matrix"], config.actions, out_dir / "confusion_matrix.png"
    )

    print(
        f"Test Results -> Accuracy: {test_metrics['accuracy']:.4f}, "
        f"Macro F1: {test_metrics['macro_f1']:.4f}, Loss: {test_metrics['loss']:.4f}"
    )
    return {
        "checkpoint": str(ckpt_path),
        "history": history,
        "test_metrics": test_metrics,
        "num_parameters": best_model.count_parameters(),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SignLSTM model.")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config file.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Dataset folder (<action>/*.npy or video).",
    )
    parser.add_argument("--synthetic", action="store_true", help="Train on synthetic demo data.")
    parser.add_argument("--samples-per-class", type=int, default=40)
    parser.add_argument("--actions", nargs="+", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--sequence-length", type=int, default=None)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    config = ProjectConfig.from_yaml(args.config) if args.config else ProjectConfig()

    if args.actions is not None:
        config.actions = list(args.actions)
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.lr is not None:
        config.learning_rate = args.lr
    if args.hidden_size is not None:
        config.hidden_size = args.hidden_size
    if args.sequence_length is not None:
        config.sequence_length = args.sequence_length
    if args.no_augment:
        config.augment = False
    if args.seed is not None:
        config.seed = args.seed

    if args.data_dir is not None:
        X, y, discovered_actions = load_dataset_from_dir(
            args.data_dir,
            actions=args.actions,
            sequence_length=config.sequence_length,
            normalize=True,
        )
        config.actions = discovered_actions
    elif args.synthetic:
        X, y, actions = generate_synthetic_dataset(
            actions=config.actions,
            samples_per_class=args.samples_per_class,
            sequence_length=config.sequence_length,
            seed=config.seed,
            normalize=True,
        )
        config.actions = actions
    else:
        raise ValueError("Provide either --data-dir <path> or --synthetic to run training.")

    return train_pipeline(config, X, y, output_dir=args.output_dir, device=args.device)


if __name__ == "__main__":
    main()
