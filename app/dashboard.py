import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import streamlit as st

from app.presentation import nominal_rpt_cycles, render_prediction
from rag.rag_ui import render_rag_page
from src.features.physics import PHYSICS_FEATURES
from src.inference.runtime import ROOT, SoHEstimator
from src.models.registry import DEFAULT_MODEL, MODEL_NAMES


def _verified(path, checksum):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return payload


def _rows(payload):
    return list(csv.DictReader(StringIO(payload.decode("utf-8-sig"))))


def _observation_key(row):
    return row["dataset_part"], row["physical_cell_id"], row["rpt_index"]


def _prediction(row, model, folder, checksums):
    """
    Tải một observation đóng băng, chạy checkpoint và lookup degradation.

    Luồng:
        1. Xác định key (Part, physical cell, RPT) và verify artifact checksum.
        2. Lấy đúng 128-point discharge/charge, label SoH đã lưu.
        3. BaFuse tải 5 physics features đã verified; mô hình khác không dùng.
        4. SoHEstimator nạp checkpoint/scaler và suy ra SoH.
        5. Chỉ lookup PyDMA saved result cho G10-Cell2 (Part 3) ở trạng thái accepted.
        6. Gộp dữ liệu đầu ra cho visualization và RAG; không cập nhật model hay scaler.
    """
    started = perf_counter()
    part, cell, rpt = _observation_key(row)
    filename = f"{row['final2_partition']}.npz"
    with np.load(BytesIO(_verified(folder / filename, checksums[filename])), allow_pickle=False) as arrays:
        selected = np.flatnonzero(
            (arrays["dataset_part"] == int(part))
            & (arrays["physical_cell_id"] == cell)
            & (arrays["rpt_index"] == int(rpt))
        )
        if len(selected) != 1:
            raise ValueError("Expected one frozen observation for the selected Cell/RPT.")
        discharge = arrays["X_discharge"][selected]
        charge = arrays["X_charge"][selected]
        label = float(arrays["y_soh"][selected[0], 0])

    physics = None
    if model == DEFAULT_MODEL:
        config = json.loads((ROOT / "configs/provenance/bafuse.json").read_bytes())
        coverage = _rows(_verified(Path(os.environ["BAFUSE_PHYSICS_COVERAGE"]), config["coverage_sha256"]))
        matches = [record for record in coverage if _observation_key(record) == (part, cell, rpt)]
        if len(matches) != 1 or matches[0]["status"] != "verified" or matches[0]["missing_reason"]:
            raise ValueError("The selected RPT lacks verified physics features.")
        physics = [[float(matches[0][field]) for field in PHYSICS_FEATURES]]
    predicted = float(SoHEstimator(model).predict(discharge, charge, physics)[0, 0])
    diagnosis = next(
        (entry for entry in _rows((ROOT / "results/degradation.csv").read_bytes())
         if (part, entry["physical_cell_id"], entry["rpt_index"]) == ("3", cell, rpt)
         and part == "3" and entry["quality_control_status"] == "diagnostic_estimate_accepted"),
        None,
    )
    degradation = {}
    details = {"reason": "No corresponding saved Charge diagnosis is distributed."}
    if diagnosis:
        degradation = {
            title: float(diagnosis[field])
            for title, field in (("LLI (%)", "lli_percent"), ("LAM Anode (%)", "lam_anode_percent"),
                                 ("LAM Cathode (%)", "lam_cathode_percent"))
        }
        details = {
            "verified_saved_charge_result": True,
            "status": diagnosis["quality_control_status"],
            "fit_rmse_mV": float(diagnosis["fit_rmse_mV"]),
        }
    benchmark = _rows((ROOT / "results/benchmark.csv").read_bytes())
    metrics = {}
    for entry in benchmark:
        if entry["model"] != model or entry["split"] not in {"validation", "external"}:
            continue
        split = entry["split"]
        metrics[f"{split}_metrics"] = {
            f"{split}_mae_pp": float(entry["MAE"]),
            f"{split}_rmse_pp": float(entry["RMSE"]),
            f"{split}_r2": float(entry["R2"]),
        }
    return {
        "identity": {"part": part, "group": row["group"], "physical_cell_id": cell, "rpt_index": rpt},
        "model_name": model,
        "prediction_status": "frozen_checkpoint_inference",
        "predicted_soh_percent": predicted,
        "label_soh_percent": label,
        "mae_percentage_points": abs(predicted - label),
        "step4_curve": discharge[0].tolist(),
        "step10_curve": charge[0].tolist(),
        "soh_processing_s": perf_counter() - started,
        "degradation": degradation,
        "degradation_details": details,
        **metrics,
    }


def main():
    """Điều phối UI: chọn observation/model, chạy prediction và hiển thị kết quả."""
    st.set_page_config(page_title="BaFuse", layout="wide")
    st.title("BaFuse")
    pending = st.session_state.pop("pending_main_navigation", None)
    if pending:
        st.session_state["main_navigation"] = pending
    section = st.radio("Section", ("Battery Analysis", "RAG Assistant"), horizontal=True, key="main_navigation")
    if section == "RAG Assistant":
        context = st.session_state.get("rag_battery_context")
        cycles = nominal_rpt_cycles(context["part"], context["group"], context["rpt"]) if context else None
        render_rag_page(context, nominal_cycles=cycles)
        return

    folder = os.environ.get("BAFUSE_FROZEN_DATASET")
    if not folder:
        st.info("Set BAFUSE_FROZEN_DATASET to an authorized local frozen dataset directory.")
        return
    folder = Path(folder)
    try:
        manifest = json.loads((ROOT / "data/manifests/frozen_dataset.json").read_bytes())
        checksums = manifest["dataset_artifact_sha256"]
        rows = [
            row for row in _rows(_verified(folder / "observation_manifest.csv", checksums["observation_manifest.csv"]))
            if row["status"] == "ACCEPTED"
        ]
    except (KeyError, OSError, ValueError) as error:
        st.error(f"Frozen dataset unavailable: {error}")
        return
    keyed = {_observation_key(row): row for row in rows}
    key = st.selectbox("Observation", list(keyed), format_func=lambda item: f"Oxford Part {item[0]} ? {item[1]} ? RPT{item[2]} (cycle {48 * int(item[2])})")
    model = st.selectbox("Model", MODEL_NAMES)
    if st.button("Run Prediction", type="primary"):
        st.session_state.pop("prediction_result", None)
        try:
            with st.spinner(text=""):
                st.session_state["prediction_result"] = (key, model, _prediction(keyed[key], model, folder, checksums))
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            st.error(f"Prediction unavailable: {error}")
    saved = st.session_state.get("prediction_result")
    if saved and saved[:2] == (key, model):
        render_prediction(saved[2])


if __name__ == "__main__":
    main()
