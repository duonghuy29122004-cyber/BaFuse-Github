import math
from collections.abc import Sequence


def resample_curve(values: Sequence[float], n_points: int = 128) -> list[float]:
    """
    Tái lấy mẫu đường cong điện áp về số điểm cố định phục vụ mô hình.

    Tham số:
        values: Điện áp theo trình tự đo, đơn vị V.
        n_points: Số điểm đầu ra; cấu hình chính thức là 128.

    Trả về:
        Danh sách điện áp có index chuẩn hóa đều trong khoảng 0--1.

    Hàm nội suy tuyến tính theo vị trí index, không theo thời gian hay dung
    lượng. Điều này làm mọi mô hình nhận tensor cố định, nhưng không giả định
    rằng các vị trí tương ứng có cùng tiến trình dung lượng thực tế.
    """
    if n_points < 2 or len(values) < 2:
        raise ValueError("Curve resampling requires at least two input and output points.")
    if any(not math.isfinite(float(value)) for value in values):
        raise ValueError("Curve contains a non-finite voltage value.")
    last = len(values) - 1
    result: list[float] = []
    for index in range(n_points):
        position = index * last / (n_points - 1)
        lower = math.floor(position)
        upper = min(lower + 1, last)
        fraction = position - lower
        result.append(
            float(values[lower]) * (1 - fraction)
            + float(values[upper]) * fraction
        )
    return result
