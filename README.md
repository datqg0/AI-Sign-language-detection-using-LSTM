# Sign Language Detection using Normalized Hand Landmarks & Attention BiLSTM

A modular PyTorch pipeline for dynamic sign-language action recognition from hand landmark sequences (`126`-dim MediaPipe Left + Right Hand keypoints) using a **Bidirectional LSTM with Temporal Attention**.

## Key Improvements

- **Translation & Scale-Invariant Normalization**: Centers each hand on its wrist landmark and normalizes by hand span (`normalize_hand` / `normalize_sequence`), keeping missing hands cleanly zero-masked.
- **Variable-Length Video Support**: Uniform temporal resampling (`resample_sequence`) handles videos shorter or longer than `sequence_length` without shape errors.
- **Sign-Aware Data Augmentation**: Temporal shifts, isotropic scaling, Gaussian landmark jitter, and symmetric left/right horizontal mirroring (`x -> -x` + hand swap).
- **Bidirectional Attention-LSTM (`SignLSTM`)**: LayerNorm + multi-layer BiLSTM + additive `TemporalAttention` pooling + `GELU` classifier head, trained with `AdamW`, `ReduceLROnPlateau`, gradient clipping, label smoothing, and early stopping.
- **End-to-End Evaluation & Inference**: Stratified train/val/test splits, Accuracy, Macro-F1, confusion matrix & training-curve plots, `.npy` sequence inference, and real-time OpenCV/MediaPipe sliding-window inference with probability smoothing.

## Project Structure

```text
├── configs/
│   └── default.yaml              # Default model & training hyperparameters
├── notebooks/
│   └── sign_language_lstm.ipynb  # Interactive walkthrough notebook
├── src/sign_lstm/
│   ├── config.py                 # Dataclass & YAML config loader
│   ├── landmarks.py              # MediaPipe extraction, normalization, resampling, augmentation
│   ├── dataset.py                # Dataset loader (.npy / video), stratified splits, synthetic demo generator
│   ├── model.py                  # SignLSTM + TemporalAttention + checkpoint save/load
│   ├── train.py                  # Training CLI & artifact exporter
│   ├── evaluate.py               # Evaluation CLI & confusion matrix generator
│   └── infer.py                  # Sliding-window inference (.npy / video / webcam)
└── tests/                        # Unit & end-to-end integration tests
```

## Installation

```bash
pip install -e ".[dev]"
```

For raw video extraction or live webcam inference (Python 3.10–3.12 recommended for MediaPipe):

```bash
pip install -e ".[mediapipe,dev]"
```

## Quick Start

### 1. Train & Evaluate on the Built-in Synthetic Demo

You can verify the full pipeline immediately without external video files:

```bash
python -m sign_lstm.train --synthetic --output-dir outputs/demo
```

This generates `outputs/demo/best_model.pt`, `metrics.json`, `history.json`, `training_curves.png`, and `confusion_matrix.png`.

### 2. Train on Your Own Dataset

Organize either `.npy` landmark sequences `(T, 126)` or video files (`.mp4`, `.avi`, `.mov`) by class directory:

```text
data/
├── hello/
│   ├── 1.mp4
│   └── ...
├── love/
│   └── ...
└── eat/
    └── ...
```

Then run:

```bash
python -m sign_lstm.train --data-dir data --config configs/default.yaml --output-dir outputs/custom
```

### 3. Evaluate a Saved Checkpoint

```bash
python -m sign_lstm.evaluate --checkpoint outputs/demo/best_model.pt --synthetic --output-dir outputs/eval
```

### 4. Run Inference

On a saved `.npy` landmark sequence:

```bash
python -m sign_lstm.infer --checkpoint outputs/demo/best_model.pt --sequence-path path/to/sequence.npy
```

On a video file or live webcam (requires `mediapipe`):

```bash
python -m sign_lstm.infer --checkpoint outputs/custom/best_model.pt --video-path sample.mp4
python -m sign_lstm.infer --checkpoint outputs/custom/best_model.pt --webcam
```

## Testing & Linting

```bash
pytest -v
ruff check src tests
```
