"""Unit tests for landmark extraction, normalization, resampling, and augmentation."""

from types import SimpleNamespace

import numpy as np
import pytest

from sign_lstm.landmarks import (
    FEATURE_DIM,
    HAND_DIM,
    augment_sequence,
    extract_hand_keypoints,
    normalize_hand,
    normalize_sequence,
    resample_sequence,
)


def _make_hand_landmarks(coords: np.ndarray) -> SimpleNamespace:
    return SimpleNamespace(
        landmark=[SimpleNamespace(x=float(x), y=float(y), z=float(z)) for x, y, z in coords]
    )


def test_extract_hand_keypoints_holistic_missing_and_present() -> None:
    empty_res = SimpleNamespace(left_hand_landmarks=None, right_hand_landmarks=None)
    kp_empty = extract_hand_keypoints(empty_res)
    assert kp_empty.shape == (FEATURE_DIM,)
    assert np.all(kp_empty == 0.0)

    rh_coords = np.arange(63, dtype=np.float32).reshape(21, 3) * 0.01
    rh_only = SimpleNamespace(
        left_hand_landmarks=None,
        right_hand_landmarks=_make_hand_landmarks(rh_coords),
    )
    kp = extract_hand_keypoints(rh_only)
    assert np.all(kp[:HAND_DIM] == 0.0)
    assert np.allclose(kp[HAND_DIM:], rh_coords.flatten())


def test_normalize_hand_invariance_and_idempotence() -> None:
    rng = np.random.default_rng(0)
    pts = rng.uniform(0.1, 0.9, size=(21, 3)).astype(np.float32)

    norm_base = normalize_hand(pts.flatten())
    norm_shifted = normalize_hand((pts + np.array([1.5, -0.8, 0.3], dtype=np.float32)).flatten())
    norm_scaled = normalize_hand((pts * 3.25).flatten())
    norm_twice = normalize_hand(norm_base)

    assert np.allclose(norm_base, norm_shifted, atol=1e-5)
    assert np.allclose(norm_base, norm_scaled, atol=1e-5)
    assert np.allclose(norm_base, norm_twice, atol=1e-5)
    assert np.allclose(norm_base[:3], 0.0, atol=1e-6)  # Wrist centered at origin


def test_normalize_sequence_preserves_missing_hand_zeros() -> None:
    seq = np.zeros((10, FEATURE_DIM), dtype=np.float32)
    seq[:, HAND_DIM:] = np.random.default_rng(1).normal(0.5, 0.1, size=(10, HAND_DIM))
    norm = normalize_sequence(seq)
    assert norm.shape == (10, FEATURE_DIM)
    assert np.all(norm[:, :HAND_DIM] == 0.0)
    assert np.any(norm[:, HAND_DIM:] != 0.0)


def test_resample_sequence_handles_variable_lengths() -> None:
    short_seq = np.ones((12, FEATURE_DIM), dtype=np.float32)
    long_seq = np.ones((65, FEATURE_DIM), dtype=np.float32)
    empty_seq = np.zeros((0, FEATURE_DIM), dtype=np.float32)

    assert resample_sequence(short_seq, 30).shape == (30, FEATURE_DIM)
    assert resample_sequence(long_seq, 30).shape == (30, FEATURE_DIM)
    resampled_empty = resample_sequence(empty_seq, 30)
    assert resampled_empty.shape == (30, FEATURE_DIM)
    assert np.all(resampled_empty == 0.0)

    with pytest.raises(ValueError):
        resample_sequence(short_seq, 0)


def test_augment_sequence_mirror_and_zero_mask() -> None:
    seq = np.zeros((16, FEATURE_DIM), dtype=np.float32)
    seq[:, HAND_DIM:] = 0.25  # Only right hand present
    rng = np.random.default_rng(7)
    aug = augment_sequence(seq, rng, noise_std=0.0, scale_range=(1.0, 1.0), flip_prob=1.0)
    # After 100% horizontal flip, right hand moves to left slot and x is negated
    assert np.all(aug[:, HAND_DIM:] == 0.0)
    assert np.allclose(aug[:, :HAND_DIM][:, 0::3], -0.25)
    assert np.allclose(aug[:, :HAND_DIM][:, 1::3], 0.25)
