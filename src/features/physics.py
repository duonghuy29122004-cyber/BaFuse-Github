import math
import re
import statistics
from collections.abc import Sequence

from src.data.preprocessing import resample_curve

PHYSICS_FEATURES = (
    "nominal_cycle_age",
    "voltage_droop_50_soc",
    "discharge_voltage_slope_20_80",
    "discharge_voltage_derivative_mad_10_90",
    "discharge_voltage_segment_contrast_10_30_vs_70_90",
)


def nominal_age(row, mapped):
    """
    Xác định tuổi chu kỳ danh nghĩa từ RPT ordinal đã đóng băng.

    Đại lượng đầu ra là số chu kỳ danh nghĩa, công thức 48 * RPT index theo
    lịch Oxford verified. Hàm không đếm cột Cyc thô vì danh sách Guide mới là
    nguồn chronology được xác minh. mapped và identity_provenance phải khớp
    provenance; nếu thiếu, hàm báo lỗi thay vì suy đoán tuổi.
    """
    part = int(row["dataset_part"])
    group = int(row["group"])
    rpt = int(row["rpt_index"])
    if rpt <= 0 or not (
        (part in (1, 2) and 1 <= group <= 4) or (part == 3 and 7 <= group <= 10)
    ):
        raise ValueError("Unsupported nominal 48-cycle schedule")
    stage = re.fullmatch(r"RPT\s*(\d+)", row["guide_stage"].strip(), re.IGNORECASE)
    if stage is None or int(stage[1]) != rpt:
        raise ValueError("Guide stage does not independently identify the RPT ordinal")
    if mapped is not None:
        age = 48 * rpt
        if (mapped["procedure"] != row["source_tpg"]
                or mapped["cycle_age_status"] != "nominal_48_cycles_per_RPT"
                or mapped["chronology_basis"] != "guide_rpt_ordinal"
                or float(mapped["nominal_cycle_age"]) != age):
            raise ValueError("Unified age provenance does not match the frozen RPT")
        return age, "verified Guide ordinal and Oxford 48-cycle schedule"
    if (part == 3 and group == 10 and row["physical_cell_id"] == "G10-Cell2"
            and "identity confirmed by project owner" in row["identity_provenance"]):
        return 48 * rpt, "owner-confirmed frozen G10-Cell2 mapping and Oxford Part 3 schedule"
    raise ValueError("No independent RPT age provenance")


def rest_and_pulse(part):
    """Trả về cặp chỉ số Step nghỉ/pulse tương ứng với từng Part Oxford."""
    return {1: (21, 22), 2: (21, 22), 3: (19, 20)}[int(part)]


def pulse_droop(rest, pulse):
    """
    Tính sức tụt điện áp pulse sau khi đặt load bằng 1.5 A xấp xỉ.

    Đầu vào rest/pulse:
        Mỗi hàng có (TestTime phút, StepTime phút, Amps, Volts); điện áp đơn vị V.
    Công thức:
        droop = V_rest - V_pulse(10 s).

    V_pulse(10 s) được nội suy tuyến tính trong hai mẫu pulse bao quanh 10 s.
    rest phải gần zero-current (|I| <= 0.01 A), pulse xấp xỉ -1.5 A
    (-1.55 đến -1.45 A). Khoảng dữ liệu bắt buộc là mốc StepTime 10 s.
    Thiếu rest/pulse, gaps hoặc kết quả ngoài [0, 1] V đều bị coi là invalid.
    """
    if not rest or len(pulse) < 2:
        raise ValueError("Missing adjacent rest or pulse samples")
    if not all(math.isfinite(v) for row in rest + pulse for v in row):
        raise ValueError("Non-finite pulse measurements")
    if any(abs(r[2]) > 0.01 for r in rest) or any(not -1.55 <= p[2] <= -1.45 for p in pulse):
        raise ValueError("Rest or nominal -1.5 A discharge-current check failed")
    if any(b[0] <= a[0] for a, b in zip(rest + pulse, (rest + pulse)[1:])):
        raise ValueError("Non-increasing TestTime at rest-to-pulse transition")
    if (pulse[0][0] - rest[-1][0]) * 60 > 1.5:
        raise ValueError("Rest-to-pulse sampling gap exceeds 1.5 s")
    times = [60 * p[1] for p in pulse]
    if not 0 <= times[0] <= 1.5 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Pulse onset or StepTime monotonicity check failed")
    for i, (left, right) in enumerate(zip(times, times[1:])):
        if left <= 10 <= right:
            if right - left > 1.5:
                raise ValueError("10 s sample is not covered at the expected one-second cadence")
            v0, v1 = pulse[i][3], pulse[i + 1][3]
            drop = rest[-1][3] - (v0 + (v1 - v0) * (10 - left) / (right - left))
            if not 0 <= drop <= 1:
                raise ValueError("Abnormal discharge droop outside 0?1 V")
            return drop, times[-1], left, right
    raise ValueError("Pulse does not bracket 10 s")


def _linear_slope(x_values: Sequence[float], y_values: Sequence[float]) -> float:
    """Ước lượng slope tuyến tính y = a*x + b bằng least squares."""
    if len(x_values) != len(y_values) or len(x_values) < 2:
        raise ValueError("A linear slope requires two equally sized sequences.")
    x_mean = statistics.mean(x_values)
    y_mean = statistics.mean(y_values)
    denominator = sum((value - x_mean) ** 2 for value in x_values)
    if denominator <= 0:
        raise ValueError("Slope progress values have no variation.")
    return sum(
        (x - x_mean) * (y - y_mean) for x, y in zip(x_values, y_values)
    ) / denominator


def discharge_descriptors(step4_voltage: Sequence[float]) -> tuple[float, float, float]:
    """
    Tạo ba trong năm đặc trưng vật lý từ đường cong Step 4 discharge.

    Đầu vào:
        step4_voltage: Điện áp discharge theo trình tự đo, đơn vị V.
    Tiền xử lý:
        Tái lấy mẫu tuyến tính về 128 điểm; trục progress p chạy 0--1.

    Ba đặc trưng:
        1. slope trong p thuộc [0.20, 0.80]:
           slope = Cov(p, V)/Var(p), đơn vị V/progress (đã chuẩn hóa).
        2. derivative MAD trong p thuộc [0.10, 0.90]:
           derivative = (V[i+1]-V[i-1])/(p[i+1]-p[i-1]),
           MAD được scale 1.4826 để xấp xỉ deviation chuẩn.
        3. segment contrast:
           mean(V ở p [0.10,0.30]) - mean(V ở p [0.70,0.90]), đơn vị V.

    Bốn đầu ra khác của hộp physics là tuổi danh nghĩa và voltage droop.
    Thiếu hoặc không đủ dữ liệu Step 4 làm provenance tổng thể báo missing,
    thay vì trả số 0 có thể bị hiểu nhầm là đo thực.
    """
    voltage = resample_curve(step4_voltage, n_points=128)
    progress = [index / 127 for index in range(128)]

    central_indices = [
        index for index, value in enumerate(progress) if 0.20 <= value <= 0.80
    ]
    slope = _linear_slope(
        [progress[index] for index in central_indices],
        [voltage[index] for index in central_indices],
    )

    derivatives = [
        (voltage[index + 1] - voltage[index - 1])
        / (progress[index + 1] - progress[index - 1])
        for index in range(1, 127)
        if 0.10 <= progress[index] <= 0.90
    ]
    derivative_median = statistics.median(derivatives)
    derivative_mad = 1.4826 * statistics.median(
        abs(value - derivative_median) for value in derivatives
    )

    early_indices = [
        index for index, value in enumerate(progress) if 0.10 <= value <= 0.30
    ]
    late_indices = [
        index for index, value in enumerate(progress) if 0.70 <= value <= 0.90
    ]
    contrast = (
        statistics.mean(voltage[index] for index in early_indices)
        - statistics.mean(voltage[index] for index in late_indices)
    )
    return slope, derivative_mad, contrast
