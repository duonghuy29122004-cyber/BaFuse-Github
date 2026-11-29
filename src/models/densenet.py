from __future__ import annotations

import torch
from torch import nn

from ._curves import _validate_curve, _validate_pair


class DenseLayer1D(nn.Module):
    """Dense layer 1-D ghép đầu ra mới vào toàn bộ đặc trưng đầu vào."""
    def __init__(
        self, in_channels: int, growth_rate: int, dropout: float = 0.05
    ) -> None:
        super().__init__()
        bottleneck_channels = 4 * growth_rate
        self.layers = nn.Sequential(
            nn.BatchNorm1d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(in_channels, bottleneck_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(bottleneck_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(
                bottleneck_channels,
                growth_rate,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.Dropout1d(dropout),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.cat((values, self.layers(values)), dim=1)


class DenseBlock1D(nn.Module):
    """Dense block cho phép tái sử dụng đặc trưng bằng concatenation liên tầng."""
    def __init__(
        self,
        in_channels: int,
        layer_count: int,
        growth_rate: int,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = in_channels
        for _ in range(layer_count):
            layers.append(DenseLayer1D(channels, growth_rate, dropout))
            channels += growth_rate
        self.layers = nn.Sequential(*layers)
        self.out_channels = channels

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values)


class TransitionBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.BatchNorm1d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.AvgPool1d(kernel_size=2, stride=2),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values)


class DenseNetVoltageEncoder1D(nn.Module):
    """
    Encoder DenseNet-2M cho đường cong (B,128).

    Stem tạo 16 kênh, dense block 3 tầng (growth 8), transition giảm chiều,
    dense block tiếp theo và linear projection tạo embedding (B,32).
    """
    embedding_size = 32

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv1d(1, 16, kernel_size=7, padding=3, bias=False)
        self.block1 = DenseBlock1D(16, layer_count=3, growth_rate=8)
        self.transition1 = TransitionBlock1D(self.block1.out_channels, 24)
        self.block2 = DenseBlock1D(24, layer_count=3, growth_rate=8)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.block2.out_channels, self.embedding_size),
            nn.ReLU(inplace=True),
        )

    def forward(self, curve: torch.Tensor) -> torch.Tensor:
        _validate_curve(curve)
        values = self.stem(curve.unsqueeze(1))
        values = self.block1(values)
        values = self.transition1(values)
        values = self.block2(values)
        return self.projection(self.pool(values))


class DenseNet2MSoH(nn.Module):
    """
    DenseNet-2M kết hợp discharge/charge bằng late concatenation (B,64).

    Regression Head dùng Linear-GELU-Dropout-GELU-Linear 64->64->32->1.
    Dropout 0.1 chỉ áp dụng trong training; inference chuyển sang eval mode.
    """
    def __init__(self) -> None:
        super().__init__()
        self.discharge_encoder = DenseNetVoltageEncoder1D()
        self.charge_encoder = DenseNetVoltageEncoder1D()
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
