from __future__ import annotations

import torch
from torch import nn

from ._curves import _validate_curve, _validate_pair


class LayerNorm1D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.norm(values.transpose(1, 2)).transpose(1, 2)


class ConvNeXtBlock1D(nn.Module):
    """Block ConvNeXt 1-D: depthwise convolution, LayerNorm, MLP và residual."""
    def __init__(self, channels: int, expansion: int = 4) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=7,
            padding=3,
            groups=channels,
        )
        self.norm = nn.LayerNorm(channels)
        self.pointwise1 = nn.Linear(channels, expansion * channels)
        self.activation = nn.GELU()
        self.pointwise2 = nn.Linear(expansion * channels, channels)
        self.layer_scale = nn.Parameter(torch.full((channels,), 1e-6))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        residual = values
        hidden = self.depthwise(values).transpose(1, 2)
        hidden = self.norm(hidden)
        hidden = self.pointwise1(hidden)
        hidden = self.activation(hidden)
        hidden = self.pointwise2(hidden) * self.layer_scale
        return residual + hidden.transpose(1, 2)


class ConvNeXtVoltageEncoder1D(nn.Module):
    """
    Encoder ConvNeXt-2M cho đường cong (B,128).

    Stem Conv1d stride 2 giảm độ dài chuỗi, stage depthwise residual giữ
    đặc trưng 16 kênh, downsample tạo 32 kênh và stage cuối pool/projection
    trả embedding (B,32). Layer scale khởi tạo 1e-6 ổn định residual.
    """
    embedding_size = 32

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3),
            LayerNorm1D(16),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(ConvNeXtBlock1D(16), ConvNeXtBlock1D(16))
        self.downsample = nn.Sequential(
            LayerNorm1D(16),
            nn.Conv1d(16, 32, kernel_size=2, stride=2),
        )
        self.stage2 = nn.Sequential(ConvNeXtBlock1D(32))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, self.embedding_size),
        )

    def forward(self, curve: torch.Tensor) -> torch.Tensor:
        _validate_curve(curve)
        values = self.stem(curve.unsqueeze(1))
        values = self.stage1(values)
        values = self.downsample(values)
        values = self.stage2(values)
        return self.projection(self.pool(values))


class ConvNeXt2MSoH(nn.Module):
    """
    ConvNeXt-2M nối hai representation discharge/charge thành (B,64).

    Regression Head Linear-GELU-Dropout-GELU-Linear 64->64->32->1 trả
    giá trị SoH normalized trong tensor shape (B,1).
    """
    def __init__(self) -> None:
        super().__init__()
        self.discharge_encoder = ConvNeXtVoltageEncoder1D()
        self.charge_encoder = ConvNeXtVoltageEncoder1D()
        self.fusion_head = nn.Sequential(
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, discharge: torch.Tensor, charge: torch.Tensor) -> torch.Tensor:
        _validate_pair(discharge, charge)
        fused = torch.cat(
            (self.discharge_encoder(discharge), self.charge_encoder(charge)), dim=1
        )
        return self.fusion_head(fused)
