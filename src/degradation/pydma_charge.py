from __future__ import annotations

import csv
import hashlib
import re
import time
from contextlib import nullcontext
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from pydma import DMAAnalyzer, DMAConfig
from pydma.electrodes.electrode import ElectrodeOCP
from pydma.preprocessing.loader import load_ocp

PYDMA_RMSE_THRESHOLD_MV = 15.0
FIT_LOCK = Lock()


def _sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_pocv_with_audit(
    path: Path,
    *,
    row_bounds: tuple[int, int] | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray] | None, dict[str, Any]]:
    """
    Lọc và chọn Step 10 pseudo-OCV Charge cùng audit khả năng sử dụng.

    Nguồn được đọc theo chunk: giữ Step=10, dòng charge I>0 và
    |I|<=0.2 A, đồng thời giới hạn theo row_bounds nếu có. Amphr là trục
    capacity (Ah) và Volts là điện áp (V). Dữ liệu hữu hạn được chia thành
    segment khi Amphr tăng dừng/reset. Chỉ segment có ít nhất 10 điểm,
    Amphr tăng nghiêm ngặt và span dương mới được chọn; segment dài nhất được
    chọn, sai khác <1% vẫn chọn segment đầu theo thứ tự file.

    Tách segment thay vì nối qua reset Amphr là cần thiết để tránh artificial
    curve. TestTime bắt buộc tăng nghiêm ngặt ở read_charge; hàm audit ở đây
    ghi trạng thái nhưng không tự thêm dữ liệu thiếu.
    """
    step_number = 10
    direction = "charge"
    capacity_chunks: list[np.ndarray] = []
    voltage_chunks: list[np.ndarray] = []
    testtime_chunks: list[np.ndarray] = []
    source_row_chunks: list[np.ndarray] = []
    try:
        available_columns = set(pd.read_csv(path, nrows=0).columns)
        has_testtime = "TestTime" in available_columns
        columns = ["Step", "Amphr", "Amps", "Volts"]
        if has_testtime:
            columns.append("TestTime")
        source_row_offset = 0
        for chunk in pd.read_csv(
            path,
            usecols=columns,
            chunksize=250_000,
        ):
            source_rows = np.arange(
                source_row_offset + 2,
                source_row_offset + len(chunk) + 2,
                dtype=np.int64,
            )
            source_row_offset += len(chunk)
            mask = (
                    chunk["Step"].eq(step_number)
                    & chunk["Amps"].gt(0)
                    & chunk["Amps"].abs().le(0.2)
                )
            if row_bounds is not None:
                first, last = row_bounds
                mask &= (source_rows >= first) & (source_rows <= last)
            selected = chunk.loc[mask, ["Amphr", "Volts"]]
            if selected.empty:
                if row_bounds is not None and source_rows[-1] >= row_bounds[1]:
                    break
                continue
            capacity_chunks.append(selected["Amphr"].to_numpy(dtype=np.float64))
            voltage_chunks.append(selected["Volts"].to_numpy(dtype=np.float64))
            source_row_chunks.append(source_rows[np.flatnonzero(mask.to_numpy())])
            if has_testtime:
                testtime_chunks.append(
                    chunk.loc[mask, "TestTime"].to_numpy(dtype=np.float64)
                )
            if row_bounds is not None and source_rows[-1] >= row_bounds[1]:
                break
    except Exception as error:
        return None, {
            "status": "read_error",
            "source_file": str(path),
            "step": step_number,
            "direction": direction,
            "error": f"{type(error).__name__}: {error}",
            "segments": [],
            "selected_segment": None,
        }
    if not capacity_chunks:
        return None, {
            "status": "no_direction_filtered_rows",
            "source_file": str(path),
            "step": step_number,
            "direction": direction,
            "error": "No rows matched the Step/current direction filter.",
            "segments": [],
            "selected_segment": None,
        }
    capacity = np.concatenate(capacity_chunks)
    voltage = np.concatenate(voltage_chunks)
    source_rows = np.concatenate(source_row_chunks)
    testtime = np.concatenate(testtime_chunks) if testtime_chunks else None
    valid = np.isfinite(capacity) & np.isfinite(voltage)
    capacity, voltage = capacity[valid], voltage[valid]
    source_rows = source_rows[valid]
    if testtime is not None:
        testtime = testtime[valid]
    boundaries = np.flatnonzero(np.diff(capacity) <= 0) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, capacity.size]
    segments = []
    for index, (start, end) in enumerate(zip(starts, ends), 1):
        segment_capacity = capacity[start:end]
        segment_voltage = voltage[start:end]
        is_valid = bool(
            segment_capacity.size >= 10
            and np.all(np.diff(segment_capacity) > 0)
            and np.ptp(segment_capacity) > 0
        )
        segments.append(
            {
                "segment_index": index,
                "selected_order_start": int(start),
                "selected_order_end": int(end - 1),
                "sample_count": int(segment_capacity.size),
                "source_row_start": int(source_rows[start]),
                "source_row_end": int(source_rows[end - 1]),
                "capacity_min": float(segment_capacity.min()),
                "capacity_max": float(segment_capacity.max()),
                "voltage_min": float(segment_voltage.min()),
                "voltage_max": float(segment_voltage.max()),
                "capacity_span": float(np.ptp(segment_capacity)),
                "valid": is_valid,
            }
        )
    valid_segments = [segment for segment in segments if segment["valid"]]
    if not valid_segments:
        return None, {
            "status": "no_valid_monotone_segment",
            "source_file": str(path),
            "step": step_number,
            "direction": direction,
            "filtered_finite_samples": int(capacity.size),
            "segments": segments,
            "selected_segment": None,
            "selection_rule": "Require at least 10 finite pairs and strictly increasing Amphr within one contiguous segment.",
        }

    longest = max(segment["sample_count"] for segment in valid_segments)
    # Near-equal full-length segments are repeated curves; keep the first in file order.
    selected_segment = next(
        segment
        for segment in valid_segments
        if segment["sample_count"] >= 0.99 * longest
    )
    start = selected_segment["selected_order_start"]
    end = selected_segment["selected_order_end"] + 1
    selected_time = testtime[start:end] if testtime is not None else None
    if selected_time is None:
        time_audit: dict[str, Any] = {
            "status": "unavailable",
            "nonfinite_count": None,
            "nonincreasing_interval_count": None,
            "time_start": None,
            "time_end": None,
            "min_positive_interval": None,
            "max_interval": None,
        }
    else:
        finite_time = np.isfinite(selected_time)
        intervals = np.diff(selected_time)
        finite_intervals = np.isfinite(intervals)
        nonincreasing_count = int(
            np.count_nonzero(finite_intervals & (intervals <= 0))
            + np.count_nonzero(~finite_intervals)
        )
        positive_intervals = intervals[finite_intervals & (intervals > 0)]
        time_audit = {
            "status": (
                "verified_strictly_increasing"
                if finite_time.all() and nonincreasing_count == 0
                else "invalid_or_nonfinite"
            ),
            "nonfinite_count": int(np.count_nonzero(~finite_time)),
            "nonincreasing_interval_count": nonincreasing_count,
            "time_start": float(selected_time[0]) if finite_time[0] else None,
            "time_end": float(selected_time[-1]) if finite_time[-1] else None,
            "min_positive_interval": (
                float(positive_intervals.min()) if positive_intervals.size else None
            ),
            "max_interval": (
                float(intervals[finite_intervals].max())
                if finite_intervals.any()
                else None
            ),
        }
    return (capacity[start:end], voltage[start:end]), {
        "status": "selected_monotone_segment",
        "source_file": str(path),
        "step": step_number,
        "direction": direction,
        "filtered_finite_samples": int(capacity.size),
        "segments": segments,
        "selected_segment": selected_segment["segment_index"],
        "selected_sample_count": int(end - start),
        "selected_capacity_span": float(np.ptp(capacity[start:end])),
        "selected_source_row_start": int(source_rows[start]),
        "selected_source_row_end": int(source_rows[end - 1]),
        "selected_testtime_audit": time_audit,
        "selection_rule": "Select the longest valid monotone segment; if multiple are within 1% of longest, select the earliest in file order. Never concatenate across an Amphr reset.",
    }


def _fit_one(
    capacity: np.ndarray,
    voltage: np.ndarray,
    anode: ElectrodeOCP,
    cathode: ElectrodeOCP,
    seed: int,
    context: str = "",
    use_cuda: bool = False,
    maxiter: int = 50,
    popsize: int = 30,
    max_tries: int = 10,
) -> Any:
    """
    Chạy một fitting PyDMA Charge và áp dụng gate tham số chính thức.

    Dùng DMAConfig: direction charge, data_length 500, weight_ocv 100,
    weight_dva/ICA 0, speed fast, 3 accepted runs, tối đa 10 attempts,
    RMSE threshold 15 mV, seed 211 và tắt first-cycle inhomogeneity.
    Thiết lập inhomogeneity ban đầu bị tắt. Differential Evolution được chạy
    trên CPU hoặc backend CUDA audit tương thích; output fit là model result.
    """
    direction = "charge"
    config = DMAConfig(
        direction=direction,
        data_length=500,
        weight_ocv=100.0,
        weight_dva=0.0,
        weight_ica=0.0,
        speed_preset="fast",
        req_accepted=3,
        max_tries_overall=max_tries,
        rmse_threshold=PYDMA_RMSE_THRESHOLD_MV / 1000.0,
        random_seed=seed,
        print_progress=False,
        allow_first_cycle_inhomogeneity=False,
    )
    started = time.perf_counter()
    print(
        f"PyDMA fit start {context} direction={direction} points={capacity.size}",
        flush=True,
    )
    try:
        backend = nullcontext()
        if use_cuda:
            from .torch_pydma import use_cuda_optimizer

            backend = use_cuda_optimizer()
        with backend:
            result = DMAAnalyzer(config=config, anode=anode, cathode=cathode).analyze(
                measured_capacity=capacity,
                measured_voltage=voltage,
                maxiter=maxiter,
                popsize=popsize,
                polish=True,
            )
    except Exception as error:
        print(
            f"PyDMA fit error {context} direction={direction} "
            f"elapsed_s={time.perf_counter() - started:.1f}: {type(error).__name__}: {error}",
            flush=True,
        )
        raise
    print(
        f"PyDMA fit done {context} direction={direction} "
        f"elapsed_s={time.perf_counter() - started:.1f} "
        f"rmse_mV={result.rmse * 1000:.3f} accepted_runs={result.n_accepted_runs}/"
        f"{result.n_total_runs}",
        flush=True,
    )
    return result


def fit_charge(current, bol, source: str, half_cell: Path, *, use_cuda: bool = False) -> dict:
    """
    Phù hợp cùng-cell BoL và RPT bằng PyDMA Charge pseudo-OCV.

    Đầu vào:
        current: (Q_cur, V_cur) tại RPT, capacity Amphr và voltage V.
        bol: (Q_bol, V_bol) của RPT BoL cùng cell.
        half_cell: thư mục chứa CH_HC_anode/cathode OCP.

    Dùng half-cell OCP tham chiếu để khớp full-cell pseudo-OCV. Fitting tách
    fit BoL và RPT bằng cùng seed/điều kiện, sau đó compare_with_reference:
        - LLI là loss lithium inventory model-derived.
        - LAMa là loss active material anode model-derived.
        - LAMc là loss active material cathode model-derived.

    Mỗi fit phải accepted, RMSE < 15 mV, accepted_runs >=3 và tổng attempts
    <=10. Giá trị LLI/LAM nhân 100 để báo phần trăm. Các estimate là kết quả
    fitting PyDMA, không phải ground truth đo trực tiếp. Mục QA ghi REVIEW khi
    runtime fitting không đạt gate.
    """
    started = perf_counter()
    fit_details = {}
    try:
        anode, cathode = (
            load_ocp(half_cell / f"CH_HC_{kind}.csv", electrode_type=kind, soc_col="SoC", voltage_col="Volts")
            for kind in ("anode", "cathode")
        )
        with FIT_LOCK:
            fits = []
            for label, (q, v) in (("BoL", bol), ("RPT", current)):
                fit = _fit_one(q, v, anode, cathode, seed=211, context=label, use_cuda=use_cuda)
                fit_details[label] = dict(fit_rmse_mV=float(fit.rmse * 1000),
                                          accepted_runs=int(fit.n_accepted_runs), total_attempts=int(fit.n_total_runs))
                if not (fit.is_accepted and fit.rmse < .015 and fit.n_accepted_runs >= 3 and fit.n_total_runs <= 10):
                    raise ValueError(f"{label} Charge fit failed the 15 mV / 3 accepted runs gate.")
                fits.append(fit)
        estimates = DMAAnalyzer(config=DMAConfig(direction="charge"), anode=anode, cathode=cathode).compare_with_reference(
            reference_params=fits[0].fitted_params, current_params=fits[1].fitted_params,
            reference_capacity=float(np.ptp(bol[0])), current_capacity=float(np.ptp(current[0])),
        )
        values = np.asarray([estimates.lli, estimates.lam_anode, estimates.lam_cathode]) * 100
        if not np.isfinite(values).all():
            raise ValueError("PyDMA returned non-finite estimates.")
        return dict(status="accepted_charge_runtime", charge_source_file=source, source_direction="charge",
                    LLI_percent=float(values[0]), Anode_LAM_percent=float(values[1]), Cathode_LAM_percent=float(values[2]),
                    **fit_details["RPT"], elapsed_s=perf_counter()-started, fit_details=fit_details,
                    fit_curve={
                        "measured_q": np.asarray(fits[1].measured_capacity).tolist(),
                        "measured_v": np.asarray(fits[1].measured_voltage).tolist(),
                        "fitted_q": np.asarray(fits[1].soc_reconstructed).tolist(),
                        "fitted_v": np.asarray(fits[1].ocv_reconstructed).tolist(),
                    })
    except Exception as error:
        return dict(status="runtime_charge_fit_unavailable", reason=str(error), elapsed_s=perf_counter()-started,
                    fit_details=fit_details, **fit_details.get("RPT", {}))


def read_charge(path: Path, bounds: tuple[int, int]):
    """Kiểm tra pseudo-OCV Charge có đủ; TestTime phải tăng và V cuối > V đầu."""
    curve, audit = _read_pocv_with_audit(path, row_bounds=bounds)
    time_status = (audit.get("selected_testtime_audit") or {}).get("status")
    if curve is None or time_status != "verified_strictly_increasing" or curve[1][-1] <= curve[1][0]:
        raise ValueError("Charge pseudo-OCV unavailable or failed capacity, time or voltage validation.")
    return curve


def _bounds(reference: str) -> tuple[int, int]:
    match = re.search(r":rows(\d+)-(\d+)(?::.*)?$", reference)
    if not match:
        raise ValueError("Missing verified segment bounds.")
    return tuple(map(int, match.groups()))


def _bol_charge_bounds(path: Path, reference: str, expected_block_hash: str) -> tuple[int, int]:
    """
    Xác định đúng Step 10 Charge ngay sau Step 4 BoL đã kiểm tra.

    Bước BoL được ràng buộc bởi source_block hash và reference row bounds.
    Sau bước Step 4, chỉ một chuỗi Step 10 liên tiếp mới được chấp nhận.
    Điều kiện này ngăn chọn nhầm Step charge của file hoặc run khác.
    """
    first, last = _bounds(reference)
    digest = hashlib.sha256()
    charge_runs = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        step_idx = next(reader).index("Step")
        for number, fields in enumerate(reader, 2):
            if first <= number <= last:
                digest.update(("\x1f".join(fields) + "\n").encode("utf-8"))
            if number <= last:
                continue
            step = int(float(fields[step_idx]))
            if step == 4:
                break
            if step == 10:
                if not charge_runs or number != charge_runs[-1][1] + 1:
                    charge_runs.append([number, number])
                else:
                    charge_runs[-1][1] = number
    if digest.hexdigest() != expected_block_hash or len(charge_runs) != 1:
        raise ValueError("BoL requires a matching Step 4 source block and one subsequent Charge Step 10.")
    return tuple(charge_runs[0])


def fit_oxford_charge(row: dict, data_root: Path, half_cell: Path, *, use_cuda: bool = False):
    """
    Điều phối đầy đủ fitting PyDMA cho một quan sát Oxford.

    Kiểm tra SHA-256 file RPT/BoL, xác định BoL row bounds và Step 10 bounds,
    lọc pseudo-OCV cả hai side, rồi gọi fit_charge. Missing, checksum sai,
    thiếu segment hoặc TestTime invalid trở thành unavailable/review thay vì
    fabricating degradation estimate.
    """
    path = data_root / row["source_file"]
    bol_path = data_root / row["bol_source_file"]
    expected = row.get("step10_source_sha256_snapshot")
    if not expected or _sha256(path) != expected:
        raise ValueError("Oxford Charge source failed checksum verification.")
    if row.get("bol_source_sha256") and _sha256(bol_path) != row["bol_source_sha256"]:
        raise ValueError("Oxford BoL source failed checksum verification.")
    bol_bounds = _bol_charge_bounds(bol_path, row["bol_segment_reference"], row["bol_block_sha256"])
    return fit_charge(read_charge(path, _bounds(row["step10_segment_reference"])),
                       read_charge(bol_path, bol_bounds), path.name, half_cell, use_cuda=use_cuda)
