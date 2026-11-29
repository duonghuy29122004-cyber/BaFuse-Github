from typing import Any

import numpy as np


def metric_values(actual: np.ndarray, predicted: np.ndarray, cells: int) -> dict[str, Any]:
    """
    Tính MAE, RMSE và R² trên SoH theo phần trăm.

    Với residual r = predicted - actual:
        MAE = mean(|r|), đơn vị percentage points (pp).
        RMSE = sqrt(mean(r^2)), đơn vị pp.
        R2 = 1 - sum(r^2)/sum((actual-mean(actual))^2).

    Tham số actual/predicted có tổng mẫu N; cells là số physical cell trong
    miền đánh giá. R² trả None khi mẫu thực có phương sai bằng 0.
    """
    actual = np.asarray(actual, dtype=np.float64).reshape(-1)
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    if actual.shape != predicted.shape or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metric inputs are misaligned or contain non-finite values.")
    residual = predicted - actual
    denominator = float(np.sum((actual - np.mean(actual)) ** 2))
    return {
        "N": int(actual.size),
        "N_cells": int(cells),
        "MAE": float(np.mean(np.abs(residual))),
        "RMSE": float(np.sqrt(np.mean(residual**2))),
        "R2": None if denominator <= 0 else float(1.0 - np.sum(residual**2) / denominator),
    }
