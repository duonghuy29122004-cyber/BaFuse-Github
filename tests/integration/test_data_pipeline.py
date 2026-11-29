import json
from itertools import combinations

from src.data.mapping import validate_source_cell


def test_frozen_split_is_cell_disjoint(repo):
    """Kiểm tra danh tính cell và split từ manifest phát hành, không cần dữ liệu thô."""
    split = json.loads((repo / "data/manifests/split_integrity.json").read_bytes())
    cells = {key: set(values) for key, values in split["accepted_cell_ids_by_partition"].items()}
    assert {key: len(values) for key, values in cells.items()} == {"train": 9, "validation": 3, "external_test": 12}
    assert all(left.isdisjoint(right) for left, right in combinations(cells.values(), 2))
    for cell in set.union(*cells.values()):
        group, identity = cell.split("-")
        validate_source_cell(f"TPG{group[1:]}.1-{identity}.csv", cell)


import csv
from hashlib import sha256

import numpy as np
import pytest

from app import dashboard


@pytest.mark.parametrize("status,cell,rpt,expected", [
    ("diagnostic_estimate_accepted", "G10-Cell2", "2", True),
    ("review", "G10-Cell2", "2", False),
    ("diagnostic_estimate_accepted", "G10-Cell1", "2", False),
    ("diagnostic_estimate_accepted", "G10-Cell2", "1", False),
])
def test_inference_joins_only_accepted_same_rpt_diagnosis(repo, tmp_path, monkeypatch, status, cell, rpt, expected):
    """Giữ inference thật và thay bảng chẩn đoán tạm để phát hiện ghép sai cell/RPT."""
    import shutil

    from src.inference.runtime import ROOT

    if not (ROOT / "artifacts/checkpoints/ResNet-2M/seed_2026_best.pt").is_file():
        pytest.skip("Missing distributed ResNet-2M checkpoint")
    if not (ROOT / "artifacts/scalers/shared-2M/normalization_parameters.json").is_file():
        pytest.skip("Missing distributed shared-2M scaler")
    monkeypatch.setattr(dashboard, "ROOT", tmp_path)
    results = tmp_path / "results"
    results.mkdir()
    shutil.copyfile(repo / "results/benchmark.csv", results / "benchmark.csv")
    with (results / "degradation.csv").open("w", newline="", encoding="utf-8") as stream:
        row = dict(physical_cell_id=cell, rpt_index=rpt, quality_control_status=status,
                   lli_percent=-1, lam_anode_percent=2, lam_cathode_percent=3, fit_rmse_mV=8)
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    arrays = tmp_path / "external_test.npz"
    np.savez(arrays, dataset_part=[3], physical_cell_id=["G10-Cell2"], rpt_index=[2],
             X_discharge=np.linspace(4.2, 2.5, 128)[None, :],
             X_charge=np.linspace(3.0, 4.2, 128)[None, :], y_soh=[[90.0]])
    observation = dict(dataset_part="3", group="10", physical_cell_id="G10-Cell2",
                       rpt_index="2", final2_partition="external_test")
    result = dashboard._prediction(observation, "ResNet-2M", tmp_path,
                                   {arrays.name: sha256(arrays.read_bytes()).hexdigest()})
    assert np.isfinite(result["predicted_soh_percent"])
    if expected:
        assert result["degradation"]["LLI (%)"] == -1
    else:
        assert result["degradation"] == {}
        assert result["degradation_details"]["reason"]
