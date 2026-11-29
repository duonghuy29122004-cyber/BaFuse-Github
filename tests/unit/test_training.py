import random

import numpy as np
import torch

from src.models.registry import build_model
from src.training.train import _atomic_torch_save, _predict_percent, seed_everything
from src.data.normalization import fit_population_zscore


def test_seed_repeats_random_state():
    """Cùng seed phải khởi tạo lại cả Python, NumPy và Torch."""
    def draws():
        seed_everything(42)
        return random.random(), np.random.rand(), torch.rand(1).item()
    assert draws() == draws()


def test_synthetic_optimizer_step_checkpoint_and_validation(tmp_path):
    """Một bước AdamW trên tensor tổng hợp kiểm tra gradient, checkpoint và inference Validation."""
    seed_everything(42)
    model = build_model("BaFuse")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    curve, physics = torch.randn(2, 128), torch.randn(2, 5)
    prediction = model(curve, curve, physics)
    target = prediction.detach() + 1
    loss = torch.nn.functional.mse_loss(prediction, target)
    torch.testing.assert_close(loss, torch.tensor(1.0))
    before = model.fusion_head[-1].bias.detach().clone()
    loss.backward()
    optimizer.step()
    assert not torch.equal(before, model.fusion_head[-1].bias)
    path = tmp_path / "sample.pt"
    _atomic_torch_save(path, model.state_dict())
    restored = build_model("BaFuse")
    restored.load_state_dict(torch.load(path, weights_only=True), strict=True)
    inputs = dict(X_discharge=curve, X_charge=curve, X_physics=physics)
    scaler = fit_population_zscore(np.array([[80], [84]]), minimum_std=1e-8)
    params = [p.detach().clone() for p in restored.parameters()]
    expected = _predict_percent(model, "BaFuse", inputs, scaler, torch.device("cpu"), False)
    actual = _predict_percent(restored, "BaFuse", inputs, scaler, torch.device("cpu"), False)
    np.testing.assert_allclose(actual, expected)
    assert not restored.training
    assert all(torch.equal(a, b) for a, b in zip(params, restored.parameters()))
