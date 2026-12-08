"""PyTorch CNN feature extractor + ConvLSTM temporal anomaly classification network."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    """Single 2D Convolutional LSTM cell preserving spatial grid structure."""

    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.hidden_channels = hidden_channels
        self.gates_conv = nn.Conv2d(
            in_channels=in_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, height, width = x.shape
        if state is None:
            h_prev = torch.zeros(batch, self.hidden_channels, height, width, device=x.device, dtype=x.dtype)
            c_prev = torch.zeros(batch, self.hidden_channels, height, width, device=x.device, dtype=x.dtype)
        else:
            h_prev, c_prev = state

        combined = torch.cat([x, h_prev], dim=1)
        gates = self.gates_conv(combined)
        i_gate, f_gate, o_gate, g_gate = torch.chunk(gates, 4, dim=1)

        i = torch.sigmoid(i_gate)
        f = torch.sigmoid(f_gate)
        o = torch.sigmoid(o_gate)
        g = torch.tanh(g_gate)

        c_next = f * c_prev + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class ConvLSTM(nn.Module):
    """Single-layer ConvLSTM running sequentially over (B, T, C, H, W) feature maps."""

    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.cell = ConvLSTMCell(in_channels, hidden_channels, kernel_size=kernel_size)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Process (B, T, C, H, W) tensor and return final hidden state (B, hidden, H, W)."""
        if x_seq.ndim != 5:
            raise ValueError(f"Expected 5D tensor (B, T, C, H, W), got shape {tuple(x_seq.shape)}")
        state: tuple[torch.Tensor, torch.Tensor] | None = None
        for t in range(x_seq.shape[1]):
            state = self.cell(x_seq[:, t], state)
        assert state is not None
        return state[0]


class SpatialCNNEncoder(nn.Module):
    """Lightweight 2D CNN spatial feature extractor optimized for CPU edge inference."""

    def __init__(self, in_channels: int = 3, feat_channels: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 40, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.ReLU(inplace=True),
            nn.Conv2d(40, feat_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feat_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class CNNConvLSTMAnomalyNet(nn.Module):
    """Research temporal architecture: Spatial CNN -> ConvLSTM -> Binary Anomaly Classifier."""

    def __init__(
        self,
        in_channels: int = 3,
        feat_channels: int = 48,
        hidden_channels: int = 48,
        dropout: float = 0.25,
        use_motion_channel: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.hidden_channels = hidden_channels
        self.use_motion_channel = bool(use_motion_channel)

        cnn_in = in_channels + (1 if self.use_motion_channel else 0)
        self.cnn = SpatialCNNEncoder(in_channels=cnn_in, feat_channels=feat_channels)
        self.convlstm = ConvLSTM(in_channels=feat_channels, hidden_channels=hidden_channels, kernel_size=3)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(hidden_channels * 2, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def _augment_with_motion(self, clips: torch.Tensor) -> torch.Tensor:
        """Append amplified frame-difference motion channel |I_t - I_{t-1}|."""
        if not self.use_motion_channel:
            return clips
        diffs = torch.zeros(
            clips.shape[0],
            clips.shape[1],
            1,
            clips.shape[3],
            clips.shape[4],
            device=clips.device,
            dtype=clips.dtype,
        )
        if clips.shape[1] > 1:
            delta = torch.abs(clips[:, 1:] - clips[:, :-1]).mean(dim=2, keepdim=True)
            diffs[:, 1:] = torch.clamp(delta * 6.0, 0.0, 1.0)
        return torch.cat([clips, diffs], dim=2)

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        """Run forward pass on (B, T, C, H, W) clips and return anomaly logits (B, 1)."""
        st_clips = self._augment_with_motion(clips)
        b, t, c, h, w = st_clips.shape
        flat = st_clips.view(b * t, c, h, w)
        feats = self.cnn(flat)
        _, fc, fh, fw = feats.shape
        seq_feats = feats.view(b, t, fc, fh, fw)
        hidden = self.convlstm(seq_feats)
        pooled = torch.cat(
            [self.avg_pool(hidden).flatten(1), self.max_pool(hidden).flatten(1)],
            dim=1,
        )
        return self.classifier(pooled)

    def predict_proba(self, clips: torch.Tensor) -> torch.Tensor:
        """Return sigmoid anomaly probabilities in [0, 1] of shape (B,)."""
        logits = self.forward(clips).squeeze(-1)
        return torch.sigmoid(logits)

    def save_checkpoint(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        """Persist trained weights, model hyperparameters, and provenance metadata."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.state_dict(),
            "arch": {
                "in_channels": self.in_channels,
                "feat_channels": self.feat_channels,
                "hidden_channels": self.hidden_channels,
                "use_motion_channel": self.use_motion_channel,
            },
            "trained": True,
            "metadata": metadata or {},
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: str = "cpu",
    ) -> tuple["CNNConvLSTMAnomalyNet", dict[str, Any]]:
        """Load trained CNNConvLSTMAnomalyNet and return (model, metadata)."""
        ckpt_path = Path(path)
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        arch = payload.get("arch", {})
        model = cls(
            in_channels=int(arch.get("in_channels", 3)),
            feat_channels=int(arch.get("feat_channels", 48)),
            hidden_channels=int(arch.get("hidden_channels", 48)),
            use_motion_channel=bool(arch.get("use_motion_channel", False)),
        )
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        meta = dict(payload.get("metadata", {}))
        meta["trained"] = bool(payload.get("trained", False))
        return model, meta
