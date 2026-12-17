"""End-to-end integration tests for training, evaluation, and sequence inference."""

from pathlib import Path

import numpy as np

from sign_lstm import evaluate, infer, train
from sign_lstm.config import ProjectConfig
from sign_lstm.dataset import generate_synthetic_dataset
from sign_lstm.infer import SequencePredictor
from sign_lstm.model import load_checkpoint


def test_end_to_end_train_eval_and_infer(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    config = ProjectConfig(
        actions=["hello", "love", "eat"],
        sequence_length=20,
        hidden_size=48,
        num_layers=1,
        epochs=25,
        batch_size=12,
        learning_rate=2e-3,
        patience=10,
        seed=42,
    )
    X, y, _ = generate_synthetic_dataset(
        actions=config.actions,
        samples_per_class=25,
        sequence_length=config.sequence_length,
        seed=config.seed,
    )

    result = train.train_pipeline(config, X, y, output_dir=out_dir, device="cpu")
    ckpt = Path(result["checkpoint"])
    assert ckpt.exists()
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "history.json").exists()
    assert (out_dir / "training_curves.png").exists()
    assert (out_dir / "confusion_matrix.png").exists()
    assert result["test_metrics"]["accuracy"] >= 0.85

    eval_metrics = evaluate.main(
        [
            "--checkpoint",
            str(ckpt),
            "--synthetic",
            "--samples-per-class",
            "10",
            "--output-dir",
            str(tmp_path / "eval"),
        ]
    )
    assert eval_metrics["accuracy"] >= 0.85

    # Test SequencePredictor sliding window & CLI inference on .npy
    model, loaded_cfg, _ = load_checkpoint(ckpt)
    predictor = SequencePredictor(
        model=model,
        actions=loaded_cfg.actions,
        sequence_length=loaded_cfg.sequence_length,
        confidence_threshold=0.5,
        smoothing_window=3,
    )
    sample_seq = X[0]
    for i in range(loaded_cfg.sequence_length - 1):
        assert predictor.push_frame(sample_seq[i]) is None
    pred_window = predictor.push_frame(sample_seq[-1])
    assert pred_window is not None
    assert pred_window["action"] == loaded_cfg.actions[y[0]]

    seq_path = tmp_path / "sample.npy"
    np.save(seq_path, sample_seq)
    cli_pred = infer.main(["--checkpoint", str(ckpt), "--sequence-path", str(seq_path)])
    assert isinstance(cli_pred, dict)
    assert cli_pred["action"] == loaded_cfg.actions[y[0]]
