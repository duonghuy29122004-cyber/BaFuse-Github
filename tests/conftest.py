from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="session")
def repo():
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    """Giới hạn số luồng để kiểm thử tensor nhỏ ổn định và nhanh."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)
