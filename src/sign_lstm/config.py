"""Configuration dataclass and YAML serialization helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ProjectConfig:
    """Hyperparameters and pipeline configuration for sign language recognition."""

    actions: list[str] = field(default_factory=lambda: ["hello", "love", "eat"])
    sequence_length: int = 30
    input_dim: int = 126

    # Model architecture
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.3
    bidirectional: bool = True
    use_attention: bool = True

    # Training
    epochs: int = 80
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 15
    val_size: float = 0.15
    test_size: float = 0.15
    seed: int = 42

    # Augmentation & inference
    augment: bool = True
    noise_std: float = 0.015
    confidence_threshold: float = 0.7
    smoothing_window: int = 5

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ProjectConfig":
        """Load configuration from a YAML file, ignoring unknown keys."""
        with open(path, "r", encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}
        valid_fields = {k for k in cls.__dataclass_fields__}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)
