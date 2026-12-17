"""Dataset loading, stratified splitting, and synthetic sequence generation."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from .landmarks import (
    COORDS_PER_LANDMARK,
    FEATURE_DIM,
    HAND_DIM,
    NUM_HAND_LANDMARKS,
    VIDEO_EXTENSIONS,
    _import_mediapipe,
    augment_sequence,
    extract_video_landmarks,
    normalize_sequence,
    resample_sequence,
)


class SignSequenceDataset(Dataset):
    """PyTorch Dataset wrapping (N, T, 126) landmark sequences and integer labels."""

    def __init__(
        self,
        sequences: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        noise_std: float = 0.015,
        seed: int = 42,
    ) -> None:
        self.sequences = np.asarray(sequences, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.augment = augment
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq = self.sequences[idx]
        if self.augment:
            seq = augment_sequence(seq, self.rng, noise_std=self.noise_std)
        return torch.from_numpy(seq.copy()), torch.tensor(self.labels[idx], dtype=torch.long)


def _discover_actions(data_dir: Path, actions: Sequence[str] | None) -> list[str]:
    if actions:
        return list(actions)
    discovered = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    if not discovered:
        raise FileNotFoundError(f"No action subdirectories found in {data_dir}")
    return discovered


def load_dataset_from_dir(
    data_dir: str | Path,
    actions: Sequence[str] | None = None,
    sequence_length: int = 30,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load sequences from `<data_dir>/<action>/*.npy` or video files.

    Reuses a single MediaPipe Holistic detector across all video files when videos are present.
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    action_list = _discover_actions(root, actions)
    sequences: list[np.ndarray] = []
    labels: list[int] = []
    detector = None

    try:
        for class_idx, action in enumerate(action_list):
            action_dir = root / action
            if not action_dir.exists():
                warnings.warn(f"Missing directory for action '{action}': {action_dir}")
                continue

            files = sorted(p for p in action_dir.iterdir() if p.is_file())
            for file_path in files:
                suffix = file_path.suffix.lower()
                if suffix == ".npy":
                    seq = np.load(file_path).astype(np.float32)
                    seq = resample_sequence(seq, sequence_length)
                    if normalize:
                        seq = normalize_sequence(seq)
                    sequences.append(seq)
                    labels.append(class_idx)
                elif suffix in VIDEO_EXTENSIONS:
                    if detector is None:
                        mp = _import_mediapipe()
                        detector = mp.solutions.holistic.Holistic(
                            min_detection_confidence=0.5,
                            min_tracking_confidence=0.5,
                        )
                    seq = extract_video_landmarks(
                        file_path,
                        target_len=sequence_length,
                        detector=detector,
                        normalize=normalize,
                    )
                    sequences.append(seq)
                    labels.append(class_idx)
    finally:
        if detector is not None:
            detector.close()

    if not sequences:
        raise ValueError(f"No valid .npy or video samples found in {root}")

    return (
        np.stack(sequences, axis=0).astype(np.float32),
        np.array(labels, dtype=np.int64),
        action_list,
    )


def _base_hand_skeleton() -> np.ndarray:
    """Construct a canonical 21-landmark hand skeleton (21, 3) centered at wrist."""
    pts = np.zeros((NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK), dtype=np.float32)
    finger_x = [-0.24, -0.12, 0.0, 0.12, 0.24]
    for f_idx, x_base in enumerate(finger_x):
        start_idx = 1 + f_idx * 4
        for j in range(4):
            pts[start_idx + j] = [x_base, -(j + 1) * 0.18, 0.02 * (j - 1)]
    return pts


def generate_synthetic_dataset(
    actions: Sequence[str] = ("hello", "love", "eat"),
    samples_per_class: int = 40,
    sequence_length: int = 30,
    seed: int = 42,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Generate deterministic synthetic 2-hand gesture sequences for demo & testing.

    Each class has a distinct temporal trajectory & hand-spread signature while varying
    camera offset, scale, speed, and landmark jitter across samples.
    """
    rng = np.random.default_rng(seed)
    action_list = list(actions)
    base_hand = _base_hand_skeleton()

    sequences: list[np.ndarray] = []
    labels: list[int] = []
    t_grid = np.linspace(0.0, 1.0, sequence_length, dtype=np.float32)

    for class_idx, _ in enumerate(action_list):
        freq = 1.0 + 0.7 * (class_idx % 4)
        phase = class_idx * (np.pi / 3.0)
        two_handed = (class_idx % 2) == 1

        for _ in range(samples_per_class):
            seq = np.zeros((sequence_length, FEATURE_DIM), dtype=np.float32)
            global_scale = float(rng.uniform(0.65, 1.45))
            wrist_offset_r = rng.uniform(0.25, 0.75, size=(1, 3)).astype(np.float32)
            wrist_offset_l = rng.uniform(0.25, 0.75, size=(1, 3)).astype(np.float32)
            speed_jitter = float(rng.uniform(0.88, 1.12))
            phase_jitter = float(rng.uniform(-0.2, 0.2))

            for t_i, tau in enumerate(t_grid):
                theta = 2.0 * np.pi * freq * speed_jitter * tau + phase + phase_jitter

                # Right hand trajectory + finger articulation unique per class
                rh = base_hand.copy()
                if class_idx % 3 == 0:
                    # Lateral wave
                    rh[:, 0] += 0.15 * np.sin(theta)
                    rh[5:, 0] *= 1.0 + 0.25 * np.cos(theta)
                elif class_idx % 3 == 1:
                    # Vertical / cross-chest pulse with pinched fingers
                    rh[:, 1] += 0.18 * np.sin(theta)
                    rh[5:, 0] *= 0.45
                else:
                    # Circular / inward curl motion
                    rh[:, 0] += 0.12 * np.cos(theta)
                    rh[:, 1] += 0.12 * np.sin(theta)
                    rh[9:, 1] *= 0.65 + 0.25 * np.sin(theta)

                rh = rh * global_scale + wrist_offset_r
                rh += rng.normal(0.0, 0.008 * global_scale, size=rh.shape).astype(np.float32)
                seq[t_i, HAND_DIM:] = rh.reshape(HAND_DIM)

                if two_handed:
                    lh = base_hand.copy()
                    lh[:, 0] *= -1.0
                    lh[:, 0] -= 0.12 * np.cos(theta)
                    lh[:, 1] += 0.12 * np.sin(theta)
                    lh = lh * global_scale + wrist_offset_l
                    lh += rng.normal(0.0, 0.008 * global_scale, size=lh.shape).astype(np.float32)
                    seq[t_i, :HAND_DIM] = lh.reshape(HAND_DIM)

            if normalize:
                seq = normalize_sequence(seq)
            sequences.append(seq)
            labels.append(class_idx)

    return (
        np.stack(sequences, axis=0).astype(np.float32),
        np.array(labels, dtype=np.int64),
        action_list,
    )


def stratified_splits(
    X: np.ndarray,
    y: np.ndarray,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split arrays into stratified train/val/test sets with graceful small-dataset fallback."""
    if not (0.0 < test_size < 1.0) or not (0.0 < val_size < 1.0) or (val_size + test_size >= 1.0):
        raise ValueError("val_size and test_size must be in (0, 1) and sum to < 1.0")

    num_classes = len(np.unique(y))
    n_test = max(int(round(len(y) * test_size)), num_classes)
    use_stratify = min(np.bincount(y)) >= 3 and n_test >= num_classes

    if not use_stratify:
        warnings.warn(
            "Dataset too small for full 3-way stratified split; falling back to unstratified split."
        )

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=max(test_size, num_classes / len(y)) if use_stratify else test_size,
        random_state=seed,
        stratify=y if use_stratify else None,
    )

    rel_val = val_size / (1.0 - (len(y_test) / len(y)))
    use_val_stratify = (
        use_stratify
        and min(np.bincount(y_train_val)) >= 2
        and int(round(len(y_train_val) * rel_val)) >= num_classes
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=max(rel_val, num_classes / len(y_train_val)) if use_val_stratify else rel_val,
        random_state=seed,
        stratify=y_train_val if use_val_stratify else None,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
