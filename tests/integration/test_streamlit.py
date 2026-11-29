import json
import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


def test_app_explains_missing_frozen_assets(repo, monkeypatch):
    """App vẫn mở khi người đọc chưa có artifact Oxford cục bộ."""
    monkeypatch.delenv("BAFUSE_FROZEN_DATASET", raising=False)
    app = AppTest.from_file(str(repo / "app/dashboard.py")).run()
    assert not app.exception
    assert any("BAFUSE_FROZEN_DATASET" in item.value for item in app.info)


def test_actual_rpt_to_app_and_rag_context(repo):
    """Kiểm tra luồng RPT thật với checkpoint release nếu có artifact được cấp."""
    for name in ("BAFUSE_FROZEN_DATASET", "BAFUSE_PHYSICS_COVERAGE"):
        if not os.getenv(name) or not Path(os.environ[name]).exists():
            pytest.skip(f"Authorized external artifact unavailable: {name}")
    config = json.loads((repo / "configs/bafuse.json").read_bytes())
    for key in ("checkpoint", "scaler"):
        if not (repo / config[key]).is_file():
            pytest.skip(f"BaFuse {key} is unavailable")
    count = 60
    app = AppTest.from_file(str(repo / "app/dashboard.py"), default_timeout=count).run()
    assert not app.exception and not app.error
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert any(item.label == "Predicted SoH (%)" for item in app.metric)
    app.button[1].click().run()
    assert not app.exception
    assert any(item.value == "Battery Analysis Context" for item in app.subheader)
