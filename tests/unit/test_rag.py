import numpy as np
import pytest
import requests

from rag import rag_service as rag


def test_missing_configuration_and_embedding_contract():
    """Thiếu cấu hình phải dừng; vector nhúng phải đúng chiều và được chuẩn hóa."""
    assert rag.load_api_config({}) is None
    assert rag._tokenize("Cell, voltage!") == ["cell", "voltage"]
    with pytest.raises(rag.RagResponseError):
        rag._embedding_vector({"embedding": [1]}, 2)
    np.testing.assert_allclose(rag._embedding_vector({"embedding": [3, 4]}, 2), [0.6, 0.8])


def test_transport_failure_is_reported(monkeypatch):
    def unavailable(*args, **kwargs):
        raise requests.ConnectionError("fixture")
    monkeypatch.setattr(rag.requests, "post", unavailable)
    with pytest.raises(rag.RagServiceUnavailable):
        rag._post_json("http://127.0.0.1:9/embed", {}, api_key=None, timeout=1)
