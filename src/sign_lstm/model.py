"""PyTorch Bidirectional Attention-LSTM model and checkpoint utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .config import ProjectConfig


class TemporalAttention(nn.Module):
    """Additive attention pooling over temporal hidden states."""

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        hidden = max(feature_dim // 2, 16)
        self.proj = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool sequence tensor (B, T, D) into (context (B, D), weights (B, T))."""
        scores = self.proj(x).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), x).squeeze(1)
        return context, weights


class SignLSTM(nn.Module):
    """Sign language action classifier using LayerNorm, multi-layer LSTM, and attention."""

    def __init__(
        self,
        input_dim: int = 126,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.3,
        bidirectional: bool = True,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        lstm_out_dim = hidden_size * (2 if bidirectional else 1)
        self.output_norm = nn.LayerNorm(lstm_out_dim)
        self.attention = TemporalAttention(lstm_out_dim) if use_attention else None
        head_hidden = max(lstm_out_dim // 2, 32)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_out_dim, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_classes),
        )

    def forward_with_attention(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return class logits (B, C) and optional attention weights (B, T)."""
        x = self.input_norm(x)
        seq_out, _ = self.lstm(x)
        seq_out = self.output_norm(seq_out)
        if self.attention is not None:
            pooled, attn_weights = self.attention(seq_out)
        else:
            pooled = seq_out.mean(dim=1)
            attn_weights = None
        logits = self.classifier(pooled)
        return logits, attn_weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning unnormalized class logits of shape (B, C)."""
        logits, _ = self.forward_with_attention(x)
        return logits

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(config: ProjectConfig) -> SignLSTM:
    """Instantiate SignLSTM from ProjectConfig."""
    return SignLSTM(
        input_dim=config.input_dim,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        num_classes=len(config.actions),
        dropout=config.dropout,
        bidirectional=config.bidirectional,
        use_attention=config.use_attention,
    )


def save_checkpoint(
    path: str | Path,
    model: SignLSTM,
    config: ProjectConfig,
    metrics: dict[str, Any] | None = None,
) -> Path:
    """Save model weights, label mapping, config, and metrics into a single checkpoint."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "config": config.to_dict(),
        "actions": list(config.actions),
        "metrics": metrics or {},
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[SignLSTM, ProjectConfig, dict[str, Any]]:
    """Restore SignLSTM, ProjectConfig, and saved metrics from a checkpoint file."""
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg_dict = payload["config"]
    valid_fields = {k for k in ProjectConfig.__dataclass_fields__}
    config = ProjectConfig(**{k: v for k, v in cfg_dict.items() if k in valid_fields})
    model = build_model(config)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, config, payload.get("metrics", {})
