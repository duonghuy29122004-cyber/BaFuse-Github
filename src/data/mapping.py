"""Ánh xạ và xác thực danh tính dữ liệu Oxford trong bộ đóng băng.

Các hàm ở đây kiểm tra Part, physical cell, RPT và đoạn (segment) nguồn trước
khi dữ liệu được tích hợp hoặc lấy làm mẫu. Chúng không đọc dữ liệu pin thô.
"""

import re
from typing import Any


def _field(row: dict[str, str], *names: str, default: str = "") -> str:
    """Lấy trường theo tên không phân biệt hoa/thường và loại bỏ khoảng trắng."""
    lookup = {str(key).casefold(): value for key, value in row.items()}
    for name in names:
        value = lookup.get(name.casefold())
        if value is not None:
            return str(value).strip()
    return default


def _parse_part(value: str) -> int:
    """Chuẩn hóa Oxford Part và chỉ chấp nhận Part 1, 2 hoặc 3."""
    text = str(value).strip()
    match = re.search(r"(?:part\s*)?([123])", text, re.IGNORECASE)
    if not match:
        raise ValueError(f"Unrecognized dataset part: {value!r}.")
    return int(match.group(1))


def _parse_group(cell_id: str, group_value: str = "") -> int:
    """Lấy group từ group_value hoặc tiền tố G<number>- trong physical_cell_id."""
    if group_value:
        return int(group_value)
    match = re.match(r"G(\d+)-", cell_id, re.IGNORECASE)
    if not match:
        raise ValueError(f"Cannot determine group for physical cell {cell_id!r}.")
    return int(match.group(1))


def validate_source_cell(source_file: str, cell_id: str) -> None:
    """
    Khớp identity Cell và TPG trong tên file nguồn với physical cell đã mapping.

    Sai Cell hoặc group là dữ liệu identity invalid; không tự sửa tên để tránh
    ghép nhầm segment của cell khác.
    """
    source_cell = re.search(r"Cell[_ -]?(\d+)", source_file, re.IGNORECASE)
    expected_cell = re.search(r"Cell[_ -]?(\d+)", cell_id, re.IGNORECASE)
    source_group = re.search(r"TPG(\d+)", source_file, re.IGNORECASE)
    expected_group = re.match(r"G(\d+)-", cell_id, re.IGNORECASE)
    if not (source_cell and expected_cell and source_group and expected_group):
        raise ValueError(f"Cannot verify source identity for {source_file!r} and {cell_id!r}.")
    if source_cell.group(1) != expected_cell.group(1):
        raise ValueError(f"Source file cell identity differs from {cell_id!r}.")
    if source_group.group(1) != expected_group.group(1):
        raise ValueError(f"Source file group identity differs from {cell_id!r}.")


def observation_key(row: dict[str, str], *, part_field: str = "dataset_part") -> tuple[int, str, int]:
    """
    Tạo khóa quan sát (Part, physical_cell_id, RPT) sau khi validate RPT dương.

    Khóa này là đơn vị đối chiếu frozen dataset, ngăn trùng hoặc ghép nhầm RPT.
    """
    part = _parse_part(_field(row, part_field, "part"))
    cell_id = _field(row, "physical_cell_id", "cell_id")
    if not cell_id:
        raise ValueError("Observation key is missing physical_cell_id.")
    try:
        rpt = int(_field(row, "rpt_index"))
    except ValueError as error:
        raise ValueError(f"Invalid RPT index for {cell_id!r}.") from error
    if rpt <= 0:
        raise ValueError(f"RPT index must be positive for {cell_id!r}.")
    return part, cell_id, rpt


def _norm(value: Any) -> str:
    return str(value).strip().replace("\\", "/").casefold()


def segment_signature(reference: str, expected_step: int) -> tuple[str, int, int]:
    """
    Giải mã tham chiếu segment đóng băng thành source, start line, end line.

    Reference phải ghi đúng #step expected_step hoặc row range; nguồn được
    chuẩn hóa path casefold để kiểm tra tên file mà không phụ thuộc Windows/Linux.
    """
    text = str(reference).strip().replace("\\", "/")
    if "#step" in text.casefold():
        source, suffix = re.split(r"#step", text, maxsplit=1, flags=re.IGNORECASE)
        match = re.match(r"(\d+):.*?rows(\d+)-(\d+)", suffix, re.IGNORECASE)
        if not match or int(match.group(1)) != expected_step:
            raise ValueError(
                f"Frozen segment reference is not Step {expected_step}: {reference}"
            )
        return _norm(source), int(match.group(2)), int(match.group(3))
    match = re.match(r"(.+):rows(\d+)-(\d+)(?::.*)?$", text, re.IGNORECASE)
    if not match:
        raise ValueError(f"Malformed frozen segment reference: {reference}")
    return _norm(match.group(1)), int(match.group(2)), int(match.group(3))
