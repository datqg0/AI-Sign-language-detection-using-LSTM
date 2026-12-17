"""Inference utilities for .npy landmark sequences, video files, and live webcam streams."""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch

from .landmarks import (
    _import_mediapipe,
    detect_frame_landmarks,
    draw_hand_landmarks,
    normalize_sequence,
    resample_sequence,
)
from .model import load_checkpoint


class SequencePredictor:
    """Sliding-window predictor with temporal probability smoothing."""

    def __init__(
        self,
        model: torch.nn.Module,
        actions: Sequence[str],
        sequence_length: int = 30,
        confidence_threshold: float = 0.7,
        smoothing_window: int = 5,
        normalize: bool = True,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model
        self.model.eval()
        self.actions = list(actions)
        self.sequence_length = sequence_length
        self.confidence_threshold = confidence_threshold
        self.normalize = normalize
        self.device = device
        self.frame_buffer: deque[np.ndarray] = deque(maxlen=sequence_length)
        self.prob_history: deque[np.ndarray] = deque(maxlen=max(smoothing_window, 1))

    def reset(self) -> None:
        """Clear sliding window and smoothing buffers."""
        self.frame_buffer.clear()
        self.prob_history.clear()

    def _raw_predict(self, sequence: np.ndarray) -> np.ndarray:
        seq = resample_sequence(sequence, self.sequence_length)
        if self.normalize:
            seq = normalize_sequence(seq)
        tensor = torch.from_numpy(seq).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        return probs

    def _format_prediction(self, probs: np.ndarray) -> dict[str, Any]:
        best_idx = int(np.argmax(probs))
        confidence = float(probs[best_idx])
        return {
            "action": self.actions[best_idx],
            "confidence": confidence,
            "accepted": confidence >= self.confidence_threshold,
            "probabilities": {
                label: float(prob) for label, prob in zip(self.actions, probs)
            },
        }

    def predict_sequence(self, sequence: np.ndarray) -> dict[str, Any]:
        """Predict action for a complete (T, 126) landmark sequence."""
        probs = self._raw_predict(sequence)
        return self._format_prediction(probs)

    def push_frame(self, keypoints: np.ndarray) -> dict[str, Any] | None:
        """Push one frame's (126,) keypoints; return smoothed prediction once buffer is full."""
        self.frame_buffer.append(np.asarray(keypoints, dtype=np.float32))
        if len(self.frame_buffer) < self.sequence_length:
            return None
        window = np.stack(list(self.frame_buffer), axis=0)
        probs = self._raw_predict(window)
        self.prob_history.append(probs)
        smoothed = np.mean(np.stack(list(self.prob_history), axis=0), axis=0)
        return self._format_prediction(smoothed)


def _draw_overlay(
    frame: np.ndarray,
    prediction: dict[str, Any] | None,
    actions: Sequence[str],
    fps: float,
) -> np.ndarray:
    """Render prediction banner, confidence bars, and FPS onto a BGR frame."""
    h, w, _ = frame.shape
    cv2.rectangle(frame, (0, 0), (w, 46), (24, 24, 24), -1)

    if prediction is None:
        status_text = "Collecting frames..."
    elif prediction["accepted"]:
        status_text = f"{prediction['action'].upper()} ({prediction['confidence']:.0%})"
    else:
        status_text = f"Uncertain ({prediction['action']}: {prediction['confidence']:.0%})"

    cv2.putText(
        frame,
        status_text,
        (14, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"{fps:.1f} FPS",
        (w - 130, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (180, 230, 180),
        2,
        cv2.LINE_AA,
    )

    if prediction is not None:
        probs = prediction["probabilities"]
        for idx, action in enumerate(actions):
            y_top = 60 + idx * 30
            prob = probs.get(action, 0.0)
            bar_w = int(prob * 180)
            cv2.rectangle(frame, (14, y_top), (14 + bar_w, y_top + 20), (46, 160, 67), -1)
            cv2.putText(
                frame,
                f"{action}: {prob:.2f}",
                (204, y_top + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
    return frame


def run_stream_inference(
    checkpoint: str | Path,
    video_path: str | Path | None = None,
    camera_index: int = 0,
    display: bool = True,
    output_video: str | Path | None = None,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Run real-time MediaPipe + SignLSTM sliding-window inference on a video or webcam."""
    mp = _import_mediapipe()
    model, config, _ = load_checkpoint(checkpoint, device=device)
    predictor = SequencePredictor(
        model=model,
        actions=config.actions,
        sequence_length=config.sequence_length,
        confidence_threshold=config.confidence_threshold,
        smoothing_window=config.smoothing_window,
        normalize=True,
        device=device,
    )

    source: int | str = str(video_path) if video_path is not None else camera_index
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {source}")

    writer = None
    predictions: list[dict[str, Any]] = []
    prev_time = time.perf_counter()

    try:
        with mp.solutions.holistic.Holistic(
            min_detection_confidence=0.5, min_tracking_confidence=0.5
        ) as holistic:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                kp, results = detect_frame_landmarks(frame, holistic)
                draw_hand_landmarks(frame, results)
                pred = predictor.push_frame(kp)
                if pred is not None:
                    predictions.append(pred)

                now = time.perf_counter()
                fps = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now
                annotated = _draw_overlay(frame, pred, config.actions, fps)

                if output_video is not None:
                    if writer is None:
                        out_path = Path(output_video)
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        h, w, _ = annotated.shape
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(out_path), fourcc, 30.0, (w, h))
                    writer.write(annotated)

                if display:
                    cv2.imshow("Sign Language Detection (LSTM)", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    return predictions


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SignLSTM inference.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to model .pt file.")
    parser.add_argument("--sequence-path", type=Path, default=None, help="Path to .npy sequence.")
    parser.add_argument("--video-path", type=Path, default=None, help="Path to input video file.")
    parser.add_argument("--webcam", action="store_true", help="Run live webcam inference.")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--output-video", type=Path, default=None)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any] | list[dict[str, Any]]:
    args = parse_args(argv)
    if args.sequence_path is not None:
        model, config, _ = load_checkpoint(args.checkpoint, device=args.device)
        predictor = SequencePredictor(
            model=model,
            actions=config.actions,
            sequence_length=config.sequence_length,
            confidence_threshold=config.confidence_threshold,
            smoothing_window=config.smoothing_window,
            normalize=True,
            device=args.device,
        )
        seq = np.load(args.sequence_path)
        result = predictor.predict_sequence(seq)
        print(
            f"Prediction: {result['action']} "
            f"(confidence={result['confidence']:.4f}, accepted={result['accepted']})"
        )
        print("Probabilities:", result["probabilities"])
        return result

    if args.video_path is not None or args.webcam:
        return run_stream_inference(
            checkpoint=args.checkpoint,
            video_path=args.video_path,
            camera_index=args.camera_index,
            display=not args.no_display,
            output_video=args.output_video,
            device=args.device,
        )

    raise ValueError("Specify one of --sequence-path, --video-path, or --webcam.")


if __name__ == "__main__":
    main()
