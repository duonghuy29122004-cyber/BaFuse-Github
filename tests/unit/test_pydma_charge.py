from types import SimpleNamespace

import numpy as np
import pytest

from src.degradation import pydma_charge as charge


@pytest.mark.parametrize("rmse,runs,attempts,accepted,expected", [
    (0.014, 3, 10, True, True), (0.015, 3, 10, True, False),
    (0.014, 2, 10, True, False), (0.014, 3, 11, True, False),
    (0.014, 3, 10, False, False),
])
def test_fit_quality_and_signed_estimates(monkeypatch, tmp_path, rmse, runs, attempts, accepted, expected):
    """Giả lập kết quả tối ưu, kiểm tra các ngưỡng QC và giữ dấu của ước lượng."""
    references = []
    calls = []

    def load_reference(path, **kwargs):
        references.append((path.name, kwargs))
        return path.name

    def fit(q, v, anode, cathode, **kwargs):
        calls.append((kwargs["context"], q, v, anode, cathode))
        return SimpleNamespace(rmse=rmse, n_accepted_runs=runs, n_total_runs=attempts,
                               is_accepted=accepted, fitted_params=kwargs["context"],
                               measured_capacity=q, measured_voltage=v,
                               soc_reconstructed=q, ocv_reconstructed=v)

    class Analyzer:
        def __init__(self, **kwargs):
            pass

        def compare_with_reference(self, **kwargs):
            assert kwargs["reference_params"] == "BoL"
            assert kwargs["current_params"] == "RPT"
            assert kwargs["reference_capacity"] == 2
            assert kwargs["current_capacity"] == 1
            return SimpleNamespace(lli=-0.01, lam_anode=0.02, lam_cathode=0.03)

    monkeypatch.setattr(charge, "load_ocp", load_reference)
    monkeypatch.setattr(charge, "_fit_one", fit)
    monkeypatch.setattr(charge, "DMAAnalyzer", Analyzer)
    voltage = np.array([3.0, 4.0])
    result = charge.fit_charge((np.array([0, 1]), voltage), (np.array([0, 2]), voltage), "RPT", tmp_path)
    assert [name for name, _ in references] == ["CH_HC_anode.csv", "CH_HC_cathode.csv"]
    assert [fields["electrode_type"] for _, fields in references] == ["anode", "cathode"]
    assert result["fit_details"]["BoL"]["fit_rmse_mV"] == pytest.approx(rmse * 1000)
    if expected:
        assert result["status"] == "accepted_charge_runtime"
        assert [result[key] for key in ("LLI_percent", "Anode_LAM_percent", "Cathode_LAM_percent")] == [-1, 2, 3]
        assert [call[0] for call in calls] == ["BoL", "RPT"]
    else:
        assert result["status"] == "runtime_charge_fit_unavailable"
        assert "LLI_percent" not in result
        assert len(calls) == 1
