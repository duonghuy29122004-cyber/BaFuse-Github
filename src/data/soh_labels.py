import csv
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from .mapping import segment_signature


def compute_soh_percent(q_rpt: float, q_bol: float) -> float:
    """
    Tính nhãn SoH bằng công thức chính thức của release.

    Công thức:
        SoH = 100 * Q_RPT / Q_BoL.

    Tham số:
        q_rpt: Dung lượng tích phân Step 4 tại RPT hiện tại.
        q_bol: Dung lượng Step 4 Beginning-of-Life (BoL) của cùng cell.

    Trả về:
        SoH theo phần trăm (%). Hai đại lượng dung lượng cần cùng đơn vị;
        phép chia này làm tỷ lệ không phụ thuộc đơn vị hiện hành.

    Hai giá trị phải hữu hạn và dương. Hàm không lấy BoL trung bình giữa các
    cell và không dùng công thức SoH khác với historical experiment.
    """
    values = (float(q_rpt), float(q_bol))
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Step 4 capacity integrals must be finite.")
    if values[0] <= 0 or values[1] <= 0:
        raise ValueError("Step 4 capacity integrals must be positive.")
    return 100.0 * values[0] / values[1]


def expected_bol_source_part(dataset_part: int, group: int) -> int | None:
    if dataset_part == 1:
        return 1
    if dataset_part == 2:
        return 1 if group in {1, 2, 3, 4} else None
    if dataset_part == 3:
        return 3
    raise ValueError(f"Unsupported dataset part: {dataset_part}.")


def integrate_step4_capacity(
    source_csv: Path,
    reference: str,
    *,
    expected_source_name: str,
) -> dict[str, Any]:
    """
    Tích phân dung lượng discharge từ đoạn Step 4 đã được xác thực.

    Tham số:
        source_csv: File Oxford chứa TestTime, Amps, Volts và Step.
        reference: Tham chiếu đóng băng dạng segment, bắt buộc là Step 4.
        expected_source_name: Tên file nguồn được phép để chống ánh xạ sai.

    Trả về:
        Dung lượng tích phân trapezoidal và các vector điện áp/dòng để kiểm toán.

    Công thức:
        Q = sum((|I_k| + |I_(k+1)|)/2 * (t_(k+1) - t_k)).

    TestTime phải tăng nghiêm ngặt, dòng phải là discharge (I < 0), Step phải
    bằng 4, số dòng và source block phải khớp tham chiếu đóng băng. Giá trị
    TestTime/dòng có thể giữ đơn vị thô của file; để so BoL với RPT cùng cell,
    cùng quy ước đo là bắt buộc. Hàm không suy ra BoL hay nhãn Split tại đây.
    """
    source, start, end = segment_signature(reference, 4)
    if Path(source).name.casefold() != expected_source_name.casefold():
        raise ValueError(
            f"Step 4 segment source does not match {expected_source_name}: {reference}"
        )
    try:
        with source_csv.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, None)
            if not header:
                raise ValueError(f"Step 4 source has no header: {source_csv}")
            indices: dict[str, int] = {}
            for index, name in enumerate(header):
                key = name.strip().casefold()
                if key in indices:
                    raise ValueError(
                        f"Step 4 source has duplicate column: {name}"
                    )
                indices[key] = index
            missing = {"step", "testtime", "amps", "volts"} - set(indices)
            if missing:
                raise ValueError(
                    "Step 4 source is missing columns: " + ", ".join(sorted(missing))
                )

            row_count = 0
            previous_time: float | None = None
            previous_current: float | None = None
            integral = 0.0
            testtime_values: list[float] = []
            current_values: list[float] = []
            voltage_values: list[float] = []
            delta_times: list[float] = []
            digest = hashlib.sha256()
            for values in reader:
                line_number = reader.line_num
                if line_number < start:
                    continue
                if line_number > end:
                    break
                row_count += 1
                digest.update(
                    ("\x1f".join(values) + "\n").encode(
                        "utf-8", errors="replace"
                    )
                )
                try:
                    step = float(values[indices["step"]])
                    testtime = float(values[indices["testtime"]])
                    current = float(values[indices["amps"]])
                    voltage = float(values[indices["volts"]])
                except (IndexError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"Step 4 source has an invalid value at line {line_number}."
                    ) from error
                if not all(
                    np.isfinite(value)
                    for value in (step, testtime, current, voltage)
                ):
                    raise ValueError(
                        f"Step 4 source has a non-finite value at line {line_number}."
                    )
                if step != 4 or current >= 0:
                    raise ValueError(
                        f"Step 4 identity/current direction is invalid at line {line_number}."
                    )
                if previous_time is not None:
                    delta_time = testtime - previous_time
                    if delta_time <= 0:
                        raise ValueError(
                            f"Step 4 TestTime is not strictly increasing at line {line_number}."
                        )
                    delta_times.append(delta_time)
                    integral += (
                        (abs(previous_current) + abs(current))
                        * 0.5
                        * delta_time
                    )
                previous_time = testtime
                previous_current = current
                testtime_values.append(testtime)
                current_values.append(current)
                voltage_values.append(voltage)
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise ValueError(
            f"Could not read Step 4 source {source_csv}: {error}"
        ) from error

    expected_rows = end - start + 1
    if row_count != expected_rows or row_count < 2:
        raise ValueError(
            f"Step 4 segment row count mismatch: expected {expected_rows}, read {row_count}."
        )
    if not np.isfinite(integral) or integral <= 0:
        raise ValueError("Step 4 trapezoidal capacity integral is invalid.")
    return {
        "capacity_native_current_time": float(integral),
        "row_count": row_count,
        "source_block_sha256": digest.hexdigest(),
        "testtime_strictly_increasing": True,
        "testtime_delta_min": min(delta_times),
        "testtime_delta_median": float(np.median(delta_times)),
        "testtime_delta_max": max(delta_times),
        "testtime_values": testtime_values,
        "current_values": current_values,
        "voltage_values": voltage_values,
    }
