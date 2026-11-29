import json

import numpy as np
import pytest
import torch

from src.data.preprocessing import resample_curve
from src.inference.runtime import PHYSICS_FEATURES, SoHEstimator
from src.models.registry import MODEL_NAMES


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_preprocessing_to_packaged_checkpoint(repo, name):
    """Nạp checkpoint và scaler thật, kiểm tra SoH bằng phép inverse transform độc lập."""
    config = json.loads((repo / "configs" / f"{name.lower()}.json").read_bytes())
    for name_key in ("checkpoint", "scaler"):
        if not (repo / config[name_key]).is_file():
            pytest.skip(f"Missing {name_key} artifact for {name}")
    model = SoHEstimator(name)
    discharge = np.array([resample_curve([4.2, 3.5, 2.5])])
    charge = np.array([resample_curve([3.0, 4.2])])
    inputs = [discharge, charge]
    if name == "BaFuse":
        assert model.scalers["physics"].mean.shape == (len(PHYSICS_FEATURES),)
        inputs.append(model.scalers["physics"].mean[None, :])
    actual = model.predict(*inputs)
    assert actual.shape == (1, 1) and np.isfinite(actual).all()
    target = model.scalers["target"]
    names = ("discharge", "charge", "physics")
    tensors = []
    for key, values in zip(names, inputs):
        scaler = model.scalers[key]
        tensors.append(torch.from_numpy(((values - scaler.mean) / scaler.scale).astype(np.float32)))
    with torch.inference_mode():
        expected = model.model(*tensors).numpy() * target.scale + target.mean
    np.testing.assert_allclose(actual, expected, rtol=1e-6)
    with pytest.raises(ValueError):
        model.predict(discharge[:, :-1], charge, *inputs[2:])
