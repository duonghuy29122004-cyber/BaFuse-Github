import numpy as np
import pytest

from src.features.physics import PHYSICS_FEATURES, discharge_descriptors, nominal_age, pulse_droop, rest_and_pulse


def test_physics_vector_for_linear_discharge():
    """Đường xả tuyến tính cho đạo hàm hằng, MAD bằng 0 và độ tương phản xác định được."""
    row = dict(dataset_part="3", group="10", rpt_index="2", guide_stage="RPT2",
               physical_cell_id="G10-Cell2", identity_provenance="identity confirmed by project owner")
    age, _ = nominal_age(row, None)
    assert rest_and_pulse(3) == (19, 20)
    pulse = [(1 + second / 60, second / 60, -1.5, 4.0 - 0.01 * second) for second in range(12)]
    droop, *_ = pulse_droop([(1 - 1 / 60, 0, 0, 4.1)], pulse)
    assert PHYSICS_FEATURES == (
        "nominal_cycle_age", "voltage_droop_50_soc", "discharge_voltage_slope_20_80",
        "discharge_voltage_derivative_mad_10_90", "discharge_voltage_segment_contrast_10_30_vs_70_90",
    )
    np.testing.assert_allclose([age, droop, *discharge_descriptors([4, 3])],
                               [96, 0.2, -1, 0, 76 / 127], atol=1e-10)


def test_missing_pulse_and_discharge_are_rejected():
    with pytest.raises(ValueError):
        pulse_droop([], [])
    with pytest.raises(ValueError):
        discharge_descriptors([4, float("nan")])
