from __future__ import annotations

import torch
from torch import nn
from collections.abc import Callable

from ._curves import _validate_curve

PHYSICS_FEATURE_COUNT = 5
EMBEDDING_SIZE = 32


class CNNVoltageEncoder(nn.Module):
    """
    Encoder CNN 1-D cho một đường cong điện áp 128 điểm.

    Tensor đầu vào shape (B,128) được thêm kênh thành (B,1,128). Hai Conv1d
    (16 kênh kernel 9, sau đó 32 kênh kernel 5), ReLU và AdaptiveAvgPool1d
    trích embedding shape (B,32). Encoder tách riêng được dùng cho discharge
    và charge, cho phép hai chiều suy thoái được học khác nhau.
    """
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=9, padding=4),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(16, EMBEDDING_SIZE, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

    def forward(self, curve: torch.Tensor) -> torch.Tensor:
        _validate_curve(curve)
        return self.layers(curve.unsqueeze(1))


class BaFuseSoH(nn.Module):
    """
    Kiến trúc chính thức CNN-3M public name BaFuse.

    Discharge Encoder và Charge Encoder tạo hai embedding (B,32). Physics
    Encoder biến 5 đặc trưng vật lý thành embedding (B,32). Feature Fusion
    ghép 96 đặc trưng thành vector (B,96), rồi Regression Head 96->64->32->1
    trả giá trị SoH trong không gian Z-score. Forward Pass không tự inverse
    Z-score; tầng inference/training thực hiện inverse bằng Train target scaler.
    """
    def __init__(self, curve_encoder: Callable[[], nn.Module]) -> None:
        super().__init__()
        self.discharge_encoder = curve_encoder()
        self.charge_encoder = curve_encoder()
        self.physics_encoder = nn.Sequential(
            nn.Linear(PHYSICS_FEATURE_COUNT, EMBEDDING_SIZE),
            nn.ReLU(),
            nn.Linear(EMBEDDING_SIZE, EMBEDDING_SIZE),
            nn.ReLU(),
        )
        self.fusion_head = nn.Sequential(
            nn.Linear(3 * EMBEDDING_SIZE, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        discharge: torch.Tensor,
        charge: torch.Tensor,
        physics: torch.Tensor,
    ) -> torch.Tensor:
        """Thực hiện Feature extraction, Fusion và Regression cho ba modality."""
        _validate_inputs(discharge, charge, physics)
        fused = torch.cat(
            (
                self.discharge_encoder(discharge),
                self.charge_encoder(charge),
                self.physics_encoder(physics),
            ),
            dim=1,
        )
        return self.fusion_head(fused)


def _validate_inputs(
    discharge: torch.Tensor, charge: torch.Tensor, physics: torch.Tensor
) -> None:
    _validate_curve(discharge)
    _validate_curve(charge)
    if physics.ndim != 2 or physics.shape[1] != PHYSICS_FEATURE_COUNT:
        raise ValueError(
            f"Expected physics input with shape (batch, {PHYSICS_FEATURE_COUNT}), "
            f"got {tuple(physics.shape)}."
        )
    if not (discharge.shape[0] == charge.shape[0] == physics.shape[0]):
        raise ValueError("All three modalities must have the same batch size.")
