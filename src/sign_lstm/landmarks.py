"""Hand landmark extraction, normalization, temporal resampling, and augmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

NUM_HAND_LANDMARKS = 21
COORDS_PER_LANDMARK = 3
HAND_DIM = NUM_HAND_LANDMARKS * COORDS_PER_LANDMARK  # 63
FEATURE_DIM = HAND_DIM * 2  # 126 (left hand + right hand)
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _import_mediapipe() -> Any:
    """Lazily import mediapipe so landmark-only workflows do not require it."""
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise ImportError(
            "mediapipe is required for raw video or webcam landmark extraction. "
            "Install it with `pip install mediapipe` (Python 3.10-3.12 recommended) "
            "or run training/evaluation on pre-extracted .npy landmark files."
        ) from exc
    return mp


def extract_hand_keypoints(results: Any) -> np.ndarray:
    """Extract concatenated left+right hand coordinates of shape (126,)."""
    if hasattr(results, "left_hand_landmarks") or hasattr(results, "right_hand_landmarks"):
        lh = (
            np.array(
                [[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark],
                dtype=np.float32,
            ).flatten()
            if getattr(results, "left_hand_landmarks", None)
            else np.zeros(HAND_DIM, dtype=np.float32)
        )
        rh = (
            np.array(
                [[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark],
                dtype=np.float32,
            ).flatten()
            if getattr(results, "right_hand_landmarks", None)
            else np.zeros(HAND_DIM, dtype=np.float32)
        )
        return np.concatenate([lh, rh]).astype(np.float32)

    lh = np.zeros(HAND_DIM, dtype=np.float32)
    rh = np.zeros(HAND_DIM, dtype=np.float32)
    multi_lms = getattr(results, "multi_hand_landmarks", None) or []
    multi_handed = getattr(results, "multi_handedness", None) or []
    for hand_lms, handedness in zip(multi_lms, multi_handed):
        label = handedness.classification[0].label.lower()
        coords = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_lms.landmark],
            dtype=np.float32,
        ).flatten()
        if label == "left":
            lh = coords
        else:
            rh = coords
    return np.concatenate([lh, rh]).astype(np.float32)


def normalize_hand(hand: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalize a single hand (..., 63) to be wrist-centered and scale-invariant.

    Missing hands (all zeros) are left as zeros.
    """
    arr = np.asarray(hand, dtype=np.float32)
    if arr.shape[-1] != HAND_DIM:
        raise ValueError(f"Expected last dimension {HAND_DIM}, got {arr.shape[-1]}")

    pts = arr.reshape(*arr.shape[:-1], NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK)
    active = np.any(np.abs(pts) > eps, axis=(-2, -1), keepdims=True)

    wrist = pts[..., 0:1, :]
    centered = pts - wrist
    dists = np.linalg.norm(centered, axis=-1)
    scale = np.max(dists, axis=-1, keepdims=True)[..., None]
    safe_scale = np.where(scale > eps, scale, 1.0)

    normalized = np.where(active, centered / safe_scale, 0.0)
    return normalized.reshape(arr.shape).astype(np.float32)


def normalize_sequence(sequence: np.ndarray) -> np.ndarray:
    """Normalize a landmark sequence of shape (T, 126) frame-by-frame per hand."""
    seq = np.asarray(sequence, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected shape (T, {FEATURE_DIM}), got {seq.shape}")
    left = normalize_hand(seq[:, :HAND_DIM])
    right = normalize_hand(seq[:, HAND_DIM:])
    return np.concatenate([left, right], axis=-1).astype(np.float32)


def resample_sequence(sequence: np.ndarray, target_len: int) -> np.ndarray:
    """Uniformly resample a variable-length (T, D) sequence to (target_len, D)."""
    if target_len <= 0:
        raise ValueError(f"target_len must be positive, got {target_len}")
    seq = np.asarray(sequence, dtype=np.float32)
    if seq.ndim != 2:
        raise ValueError(f"Expected 2D sequence, got shape {seq.shape}")
    num_frames = seq.shape[0]
    if num_frames == 0:
        return np.zeros((target_len, seq.shape[1]), dtype=np.float32)
    if num_frames == target_len:
        return seq.copy()
    indices = np.round(np.linspace(0, num_frames - 1, target_len)).astype(int)
    return seq[indices].astype(np.float32)


def _scale_and_jitter_hand(
    hand: np.ndarray,
    rng: np.random.Generator,
    scale: float,
    noise_std: float,
) -> np.ndarray:
    """Apply scale and Gaussian jitter only to active (non-zero) frames."""
    active = np.any(hand != 0.0, axis=-1, keepdims=True)
    noise = rng.normal(0.0, noise_std, size=hand.shape).astype(np.float32)
    augmented = hand * scale + noise
    return np.where(active, augmented, 0.0).astype(np.float32)


def augment_sequence(
    sequence: np.ndarray,
    rng: np.random.Generator,
    noise_std: float = 0.015,
    scale_range: tuple[float, float] = (0.9, 1.1),
    time_shift_max: int = 3,
    flip_prob: float = 0.5,
) -> np.ndarray:
    """Apply spatial and temporal augmentations to a (T, 126) hand sequence."""
    seq = np.asarray(sequence, dtype=np.float32).copy()
    num_frames = seq.shape[0]

    if time_shift_max > 0 and num_frames > 1:
        shift = int(rng.integers(-time_shift_max, time_shift_max + 1))
        if shift > 0:
            seq = np.pad(seq, ((shift, 0), (0, 0)), mode="edge")[:num_frames]
        elif shift < 0:
            seq = np.pad(seq, ((0, -shift), (0, 0)), mode="edge")[-shift:]

    if rng.random() < flip_prob:
        left = seq[:, :HAND_DIM].copy()
        right = seq[:, HAND_DIM:].copy()
        left[:, 0::COORDS_PER_LANDMARK] *= -1.0
        right[:, 0::COORDS_PER_LANDMARK] *= -1.0
        seq = np.concatenate([right, left], axis=-1)

    scale = float(rng.uniform(*scale_range))
    left = _scale_and_jitter_hand(seq[:, :HAND_DIM], rng, scale, noise_std)
    right = _scale_and_jitter_hand(seq[:, HAND_DIM:], rng, scale, noise_std)
    return np.concatenate([left, right], axis=-1).astype(np.float32)


def detect_frame_landmarks(frame_bgr: np.ndarray, detector: Any) -> tuple[np.ndarray, Any]:
    """Run MediaPipe detection on a BGR frame and return (keypoints, raw_results)."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = detector.process(rgb)
    rgb.flags.writeable = True
    return extract_hand_keypoints(results), results


def extract_video_landmarks(
    video_path: str | Path,
    target_len: int = 30,
    resize: tuple[int, int] = (640, 480),
    detector: Any | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Extract and optionally normalize hand keypoints of shape (target_len, 126) from video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {video_path}")

    owns_detector = detector is None
    if owns_detector:
        mp = _import_mediapipe()
        detector = mp.solutions.holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    frames_kp: list[np.ndarray] = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if resize is not None:
                frame = cv2.resize(frame, resize)
            kp, _ = detect_frame_landmarks(frame, detector)
            frames_kp.append(kp)
    finally:
        cap.release()
        if owns_detector:
            detector.close()

    seq = (
        np.stack(frames_kp, axis=0)
        if frames_kp
        else np.zeros((0, FEATURE_DIM), dtype=np.float32)
    )
    seq = resample_sequence(seq, target_len)
    return normalize_sequence(seq) if normalize else seq


def draw_hand_landmarks(image_bgr: np.ndarray, results: Any) -> np.ndarray:
    """Draw left and right hand landmarks onto a BGR frame if MediaPipe is available."""
    mp = _import_mediapipe()
    mp_drawing = mp.solutions.drawing_utils
    mp_holistic = mp.solutions.holistic
    if getattr(results, "left_hand_landmarks", None):
        mp_drawing.draw_landmarks(
            image_bgr, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS
        )
    if getattr(results, "right_hand_landmarks", None):
        mp_drawing.draw_landmarks(
            image_bgr, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS
        )
    return image_bgr
