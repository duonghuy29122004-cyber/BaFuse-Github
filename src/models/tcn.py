import torch
from torch import nn
from torch.nn import functional as F

from ._curves import _validate_curve, _validate_pair

EMBEDDING_SIZE = 32


class _CausalResidualBlock(nn.Module):
    """Residual block causal: pad phía trước bảo toàn thứ tự đường cong."""
    def __init__(self, in_channels: int, out_channels: int, dilation: int) -> None:
        super().__init__()
        self.padding = 2 * dilation
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size=3, dilation=dilation
        )
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=3, dilation=dilation
        )
        self.projection = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        residual = self.projection(values)
        hidden = F.relu(self.conv1(F.pad(values, (self.padding, 0))))
        hidden = self.conv2(F.pad(hidden, (self.padding, 0)))
        return F.relu(hidden + residual)


class TCNVoltageEncoder(nn.Module):
    """
    Encoder Temporal Convolutional Network cho đường cong (B,128).

    Hai causal residual block có dilation 1 và 2, receptive field ghi nhận
    tối thiểu 13 điểm. AdaptiveAvgPool1d/Flatten trả embedding (B,32).
    Receptive field thực tế đo theo chuỗi 128 nhưng padding causal không lật
    xu hướng thời gian của đường cong.
    """
    receptive_field = 13

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            _CausalResidualBlock(1, 16, dilation=1),
            _CausalResidualBlock(16, EMBEDDING_SIZE, dilation=2),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

    def forward(self, curve: torch.Tensor) -> torch.Tensor:
        _validate_curve(curve)
        return self.layers(curve.unsqueeze(1))


class TCN2MSoH(nn.Module):
    """
    Kiến trúc benchmark frozen TCN-2M.

    Encoder độc lập xử lý discharge và charge, mỗi tensor đầu ra shape (B,32).
    Ghép late-fusion (B,64) và Regression Head 64->64->32->1.
    TCN có 18,465 tham số trong provenance chính thức.
    """
    def __init__(self) -> None:
        super().__init__()
        self.discharge_encoder = TCNVoltageEncoder()
        self.charge_encoder = TCNVoltageEncoder()
        self.fusion_head = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        discharge: torch.Tensor,
        charge: torch.Tensor,
    ) -> torch.Tensor:
        _validate_pair(discharge, charge)
        fused = torch.cat(
            (self.discharge_encoder(discharge), self.charge_encoder(charge)),
            dim=1,
        )
        return self.fusion_head(fused)
