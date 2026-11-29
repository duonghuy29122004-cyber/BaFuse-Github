import numpy as np
import pytest

from src.data.normalization import PopulationZScore, fit_population_zscore


def test_train_statistics_are_frozen():
    """Validation và External lệch xa Train để phát hiện việc fit lại hoặc rò rỉ."""
    scaler = fit_population_zscore(np.array([[1, 7], [3, 7]]), minimum_std=1e-8)
    restored = PopulationZScore.from_dict(scaler.to_dict())
    np.testing.assert_equal(restored.mean, [2, 7])
    np.testing.assert_equal(restored.scale, [1, 1])
    for values in (np.array([[4, 8]]), np.array([[10, 9]])):
        np.testing.assert_allclose(restored.transform(values), values - [2, 7])
        np.testing.assert_allclose(restored.inverse_transform(restored.transform(values)), values)
    with pytest.raises(ValueError):
        PopulationZScore.from_dict({**scaler.to_dict(), "fit_partition": "validation"})
