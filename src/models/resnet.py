from __future__ import annotations

import torch
from torch import nn
from collections.abc import Callable
from torch.nn import functional as F

from ._curves import _validate_curve, _validate_pair

EMBEDDING_SIZE = 32


class ResNetBasicBlock1D(nn.Module):
    """Residual block 1-D: Conv-BatchNorm-ReLU-Conv-BatchNorm cộng shortcut."""
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.norm2 = nn.BatchNorm1d(out_channels)
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels and stride == 1
            else nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels),
            )
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(values)
        hidden = F.relu(self.norm1(self.conv1(values)))
        hidden = self.norm2(self.conv2(hidden))
        return F.relu(hidden + residual)


class ResNet1DVoltageEncoder(nn.Module):
    """
    Encoder ResNet-2M cho đường cong (B,128).

    Stem Conv1d 7 tạo 16 kênh; ba residual block tạo đặc trưng 32 kênh,
    sau đó AdaptiveAvgPool1d và Flatten tạo embedding (B,32).
    """
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            ResNetBasicBlock1D(16, 16),
            ResNetBasicBlock1D(16, 32, stride=2),
            ResNetBasicBlock1D(32, 32),
        )
        self.pool = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten())

    def forward(self, curve: torch.Tensor) -> torch.Tensor:
        _validate_curve(curve)
        return self.pool(self.blocks(self.stem(curve.unsqueeze(1))))


class LateConcatenationFusion(nn.Module):
    def forward(self, *embeddings: torch.Tensor) -> torch.Tensor:
        if not embeddings:
            raise ValueError("Late concatenation requires at least one embedding.")
        if any(embedding.ndim != 2 for embedding in embeddings):
            raise ValueError("Fusion embeddings must each have shape (batch, features).")
        batch_sizes = {embedding.shape[0] for embedding in embeddings}
        if len(batch_sizes) != 1:
            raise ValueError("All fusion embeddings must have the same batch size.")
        return torch.cat(embeddings, dim=1)


class TwoModalitySoH(nn.Module):
    """
    Hai modality discharge/charge dùng cùng kiểu Encoder ResNet độc lập.

    Hai embedding (B,32) được late-concatenate thành (B,64), sau đó Regression
    Head 64->64->32->1 dự đoán SoH normalized. TCN, DenseNet và ConvNeXt dùng
    cơ chế hai Encoder riêng tương ứng từng lớp trừ khi ghi chú kiến trúc.
    """
    def __init__(self, encoder: Callable[[], nn.Module]) -> None:
        super().__init__()
        self.discharge_encoder = encoder()
        self.charge_encoder = encoder()
        self.fusion = LateConcatenationFusion()
        self.fusion_head = nn.Sequential(
            nn.Linear(2 * EMBEDDING_SIZE, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, discharge: torch.Tensor, charge: torch.Tensor) -> torch.Tensor:
        _validate_pair(discharge, charge)
        fused = self.fusion(
            self.discharge_encoder(discharge),
            self.charge_encoder(charge),
        )
        return self.fusion_head(fused)
