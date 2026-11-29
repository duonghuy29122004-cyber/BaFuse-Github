import pytest

from src.data.soh_labels import compute_soh_percent, integrate_step4_capacity


def test_step4_integral_and_ratio(tmp_path):
    """Chỉ hai hàng Step 4 tham gia tích phân: dòng trung bình 3 A trong 2 phút."""
    path = tmp_path / "cell.csv"
    path.write_text("Step,TestTime,Amps,Volts\n4,0,-2,4.2\n4,2,-4,3.5\n10,3,0.1,3.6\n")
    result = integrate_step4_capacity(path, "cell.csv#step4:rows2-3", expected_source_name=path.name)
    assert result["capacity_native_current_time"] == 6
    assert compute_soh_percent(6, 8) == 75
    with pytest.raises(ValueError):
        integrate_step4_capacity(path, "cell.csv#step4:rows2-4", expected_source_name=path.name)
    with pytest.raises(ValueError):
        compute_soh_percent(6, 0)
