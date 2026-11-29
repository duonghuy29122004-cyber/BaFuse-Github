import hashlib

import numpy as np
import pytest

from src.degradation.pydma_charge import fit_oxford_charge, read_charge


def _charge_rows():
    return "".join(f"10,{i},{i / 10},0.125,{3 + i / 10}\n" for i in range(1, 12))


def test_charge_alignment_and_direction(tmp_path):
    """Chỉ các cặp Q/V của Step 10 dòng dương thuộc cửa sổ được chọn."""
    path = tmp_path / "charge.csv"
    path.write_text("Step,TestTime,Amphr,Amps,Volts\n10,0,0,-0.1,2.9\n" + _charge_rows())
    q, v = read_charge(path, (2, 13))
    np.testing.assert_allclose(q, np.arange(1, 12) / 10)
    np.testing.assert_allclose(v, 3 + q)
    with pytest.raises(ValueError):
        read_charge(path, (2, 3))


def test_verified_bol_block_is_required(tmp_path):
    """Sai checksum đoạn BoL phải dừng trước khi gọi PyDMA."""
    header = "Step,TestTime,Amphr,Amps,Volts\n"
    current = tmp_path / "rpt.csv"
    current.write_text(header + _charge_rows())
    (tmp_path / "bol.csv").write_text(header + "4,0,0,-1,4.2\n" + _charge_rows())
    row = dict(source_file="rpt.csv", bol_source_file="bol.csv",
               step10_source_sha256_snapshot=hashlib.sha256(current.read_bytes()).hexdigest(),
               bol_segment_reference="bol.csv:rows2-2", bol_block_sha256="wrong")
    with pytest.raises(ValueError, match="BoL"):
        fit_oxford_charge(row, tmp_path, tmp_path)
