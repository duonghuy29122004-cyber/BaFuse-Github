import numpy as np
import pytest

from src.data.preprocessing import resample_curve


def test_interpolation_uses_row_progress():
    """Hai mốc điện áp cho đường thẳng 128 điểm, giữ nguyên hai đầu."""
    np.testing.assert_allclose(resample_curve([4.2, 2.5]), np.linspace(4.2, 2.5, 128))


@pytest.mark.parametrize("curve", [[], [1], [1, float("nan")]])
def test_invalid_curve(curve):
    with pytest.raises(ValueError):
        resample_curve(curve)
