import pytest
import torch

from src.models.registry import MODEL_NAMES, build_model
from src.models.tcn import TCN2MSoH


@pytest.mark.parametrize("name,count", list(zip((*MODEL_NAMES, "TCN-2M"), [15073, 32929, 33121, 37505, 18465])))
def test_encoders_and_forward(name, count):
    """Kiểm tra hai bộ mã hóa độc lập, kích thước fusion và một SoH hữu hạn."""
    model = (TCN2MSoH() if name == "TCN-2M" else build_model(name)).eval()
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == count
    assert not set(map(id, model.discharge_encoder.parameters())) & set(map(id, model.charge_encoder.parameters()))
    curve = torch.linspace(4.2, 2.5, 128).repeat(2, 1)
    physics = [torch.ones(2, 5)] if name == "BaFuse" else []
    with torch.inference_mode():
        for encoder in (model.discharge_encoder, model.charge_encoder):
            assert encoder(curve).shape == (2, 32)
        if physics:
            assert model.physics_encoder(*physics).shape == (2, 32)
        assert model.fusion_head[0].in_features == (96 if physics else 64)
        output = model(curve, curve.flip(1), *physics)
        assert output.shape == (2, 1) and torch.isfinite(output).all()
        with pytest.raises(ValueError):
            model(curve[:, :-1], curve, *physics)
        if physics:
            with pytest.raises(ValueError):
                model(curve, curve, torch.ones(2, 4))
