import torch

CURVE_POINTS = 128


def _validate_curve(curve: torch.Tensor) -> None:
    """Kiểm tra tensor đường cong có shape (batch, 128) trước Forward Pass."""
    if curve.ndim != 2 or curve.shape[1] != CURVE_POINTS:
        raise ValueError(
            f"Expected voltage curve shape (batch, {CURVE_POINTS}), "
            f"got {tuple(curve.shape)}."
        )


def _validate_pair(discharge: torch.Tensor, charge: torch.Tensor) -> None:
    _validate_curve(discharge)
    _validate_curve(charge)
    if discharge.shape[0] != charge.shape[0]:
        raise ValueError("Discharge and charge curves must have matching batch sizes.")
