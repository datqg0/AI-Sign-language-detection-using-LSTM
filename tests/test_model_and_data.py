"""Unit tests for SignLSTM model, checkpoints, synthetic data, and dataset loading."""

from pathlib import Path

import numpy as np
import torch

from sign_lstm.config import ProjectConfig
from sign_lstm.dataset import (
    generate_synthetic_dataset,
    load_dataset_from_dir,
    stratified_splits,
)
from sign_lstm.landmarks import FEATURE_DIM
from sign_lstm.model import SignLSTM, build_model, load_checkpoint, save_checkpoint


def test_sign_lstm_forward_and_attention_weights() -> None:
    model = SignLSTM(
        input_dim=FEATURE_DIM,
        hidden_size=32,
        num_layers=2,
        num_classes=4,
        bidirectional=True,
        use_attention=True,
    )
    x = torch.randn(5, 20, FEATURE_DIM)
    logits, attn = model.forward_with_attention(x)
    assert logits.shape == (5, 4)
    assert attn is not None and attn.shape == (5, 20)
    assert torch.allclose(attn.sum(dim=1), torch.ones(5), atol=1e-5)

    plain_model = SignLSTM(
        input_dim=FEATURE_DIM,
        hidden_size=32,
        num_layers=1,
        num_classes=3,
        bidirectional=False,
        use_attention=False,
    )
    logits_plain, attn_plain = plain_model.forward_with_attention(x)
    assert logits_plain.shape == (5, 3)
    assert attn_plain is None


def test_checkpoint_roundtrip_matches_outputs(tmp_path: Path) -> None:
    cfg = ProjectConfig(actions=["hello", "love", "eat"], hidden_size=32, num_layers=1)
    model = build_model(cfg)
    model.eval()
    ckpt_file = save_checkpoint(tmp_path / "model.pt", model, cfg, metrics={"acc": 0.95})

    loaded, loaded_cfg, meta = load_checkpoint(ckpt_file)
    assert loaded_cfg.actions == cfg.actions
    assert meta["acc"] == 0.95

    x = torch.randn(2, cfg.sequence_length, FEATURE_DIM)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x), atol=1e-6)


def test_synthetic_dataset_and_stratified_splits() -> None:
    X, y, actions = generate_synthetic_dataset(
        actions=["hello", "love", "eat"], samples_per_class=20, sequence_length=25, seed=12
    )
    assert actions == ["hello", "love", "eat"]
    assert X.shape == (60, 25, FEATURE_DIM)
    assert y.shape == (60,)

    X_tr, X_va, X_te, y_tr, y_va, y_te = stratified_splits(X, y, val_size=0.15, test_size=0.15)
    assert len(X_tr) + len(X_va) + len(X_te) == 60
    assert set(y_te.tolist()) == {0, 1, 2}
    assert set(y_va.tolist()) == {0, 1, 2}


def test_load_dataset_from_dir_variable_length_npy(tmp_path: Path) -> None:
    for action, length in [("hello", 12), ("eat", 45)]:
        action_dir = tmp_path / action
        action_dir.mkdir()
        for idx in range(3):
            seq = np.random.default_rng(idx).normal(0.5, 0.1, size=(length, FEATURE_DIM)).astype(
                np.float32
            )
            np.save(action_dir / f"{idx}.npy", seq)

    X, y, actions = load_dataset_from_dir(tmp_path, sequence_length=30)
    assert actions == ["eat", "hello"]
    assert X.shape == (6, 30, FEATURE_DIM)
    assert y.shape == (6,)
