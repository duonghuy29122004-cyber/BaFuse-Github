import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.inference.runtime import PHYSICS_FEATURES, SoHEstimator
from src.models.registry import DEFAULT_MODEL, MODEL_NAMES

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metrics(target, predicted):
    residual = predicted - target
    squared = np.square(residual)
    return {
        "MAE": np.abs(residual).mean(),
        "RMSE": np.sqrt(squared.mean()),
        "R2": 1 - squared.sum() / np.square(target - target.mean()).sum(),
    }


def main():
    """
    Xác thực checksum, split integrity và kích thước tensor của frozen dataset.

    Split chính thức gồm 99 Train/9 cell, 40 Validation/3 cell và 74 External/
    12 cell; các tập có physical cell rời nhau. External bị giới hạn ở Part 3
    trong khi Train/Validation dùng Part 1/2.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("frozen_dataset", type=Path)
    parser.add_argument("bafuse_physics", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    folder = args.frozen_dataset
    freeze = json.loads((ROOT / "data/manifests/frozen_dataset.json").read_bytes())
    for name, checksum in freeze["dataset_artifact_sha256"].items():
        assert _sha256(folder / name) == checksum, name
    with (folder / "observation_manifest.csv").open(newline="", encoding="utf-8") as stream:
        partitions = {}
        for row in csv.DictReader(stream):
            if row["status"] == "ACCEPTED":
                partitions.setdefault(row["final2_partition"], []).append(row)
    counts = {"train": (99, 9), "validation": (40, 3), "external_test": (74, 12)}
    assert set(partitions) == set(counts)
    cells = set()
    for name, (samples, cell_count) in counts.items():
        rows = partitions[name]
        keys = {(row["dataset_part"], row["physical_cell_id"], row["rpt_index"]) for row in rows}
        part_cells = {key[1] for key in keys}
        assert len(rows) == len(keys) == samples
        assert len(part_cells) == cell_count and not cells.intersection(part_cells)
        assert {key[0] for key in keys} <= ({"3"} if name == "external_test" else {"1", "2"})
        cells.update(part_cells)
        with np.load(folder / f"{name}.npz", allow_pickle=False) as arrays:
            for field, width in {"X_discharge": 128, "X_charge": 128, "X_physics_raw": 5, "y_soh": 1}.items():
                assert arrays[field].shape == (samples, width)
    print("Frozen checksums, split, and input dimensions: PASS")

    with args.predictions.open(newline="", encoding="utf-8") as stream:
        predictions = list(csv.DictReader(stream))
    external = {
        (row["dataset_part"], row["physical_cell_id"], row["rpt_index"]): float(row["soh_percent"])
        for row in partitions["external_test"]
    }
    for name in MODEL_NAMES[1:]:
        rows = [row for row in predictions if row["model"] == name]
        keys = [(row["dataset_part"], row["physical_cell_id"], row["rpt_index"]) for row in rows]
        assert len(keys) == len(external) and set(keys) == set(external)
        target = np.array([float(row["target_soh_percent"]) for row in rows])
        values = np.array([float(row["predicted_soh_percent"]) for row in rows])
        np.testing.assert_allclose(target, [external[key] for key in keys], atol=1e-5)
        expected = json.loads((ROOT / "results/metrics" / f"{name.lower()}.json").read_bytes())["external"]
        for metric, result in _metrics(target, values).items():
            np.testing.assert_allclose(result, float(expected[metric]), atol=1e-6)
        print(f"{name} frozen External metrics: PASS")

    config = json.loads((ROOT / "configs/provenance/bafuse.json").read_bytes())
    assert _sha256(args.bafuse_physics) == config["development_physics_sha256"]
    with np.load(folder / "train.npz", allow_pickle=False) as arrays, np.load(args.bafuse_physics, allow_pickle=False) as physics:
        assert tuple(physics["feature_names"]) == PHYSICS_FEATURES
        discharge = arrays["X_discharge"][:1]
        charge = arrays["X_charge"][:1]
        for name in MODEL_NAMES:
            output = SoHEstimator(name).predict(discharge, charge, physics["train"][:1] if name == DEFAULT_MODEL else None)
            assert output.shape == (1, 1) and np.isfinite(output).all()
            print(f"{name} single frozen Train RPT forward: PASS")


if __name__ == "__main__":
    main()
