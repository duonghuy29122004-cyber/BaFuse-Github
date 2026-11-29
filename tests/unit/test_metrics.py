import numpy as np
import pytest

from src.evaluation.metrics import metric_values


def test_metrics_in_percentage_points():
    """Hai sai số bằng ±1 điểm phần trăm cho MAE = RMSE = 1 và R² = 0,75."""
    assert metric_values([80, 84], [81, 83], 2) == dict(N=2, N_cells=2, MAE=1, RMSE=1, R2=0.75)
    assert metric_values([80, 80], [81, 83], 1)["R2"] is None
    with pytest.raises(ValueError):
        metric_values([80], [np.nan], 1)
