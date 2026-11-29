from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from src.data.normalization import PopulationZScore
from src.features.physics import PHYSICS_FEATURES
from src.models.registry import DEFAULT_MODEL, MODEL_NAMES, build_model

ROOT = Path(__file__).resolve().parents[2]

def _verified_bytes(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return data


class SoHEstimator:
    """
    Runtime inference đóng gói checkpoint và scaler đã checksum.

    Training xây mô hình và cập nhật tham số bằng Train/Validation. Inference
    này chỉ nạp state_dict đã chọn, chuyển eval/inference mode, chuẩn hóa
    tensor discharge/charge và (BaFuse) 5 physics features bằng scaler.
    """
    def __init__(self, name=DEFAULT_MODEL):
        """
        Khởi tạo mô hình theo registry và xác thực artifact.

        Checkpoint/scaler phải khớp SHA-256, dataset ID, seed, epoch, model,
        training config và kích thước. BaFuse yêu cầu 5 physics features;
        ba 2M runtime chỉ yêu cầu discharge/charge 128 điểm.
        """
        if name not in MODEL_NAMES:
            raise ValueError(f"Unknown model: {name}")
        self.name = name
        self.config = json.loads((ROOT / "configs" / f"{name.lower()}.json").read_bytes())
        scaler = json.loads(_verified_bytes(ROOT / self.config["scaler"], self.config["scaler_sha256"]))
        if scaler["dataset_identifier"] != self.config["dataset_identifier"]:
            raise ValueError("Scaler dataset does not match the checkpoint configuration")
        if name == DEFAULT_MODEL and tuple(scaler["feature_names"]) != PHYSICS_FEATURES:
            raise ValueError("Unexpected physics feature order")
        widths = {"discharge": 128, "charge": 128, "target": 1}
        if name == DEFAULT_MODEL:
            widths["physics"] = 5
        self.scalers = {key: PopulationZScore.from_dict(scaler[key]) for key in widths}
        if any(block.mean.size != widths[key] or block.fit_row_count != 99 for key, block in self.scalers.items()):
            raise ValueError("Unexpected scaler dimensions or Train sample count")

        from io import BytesIO

        checkpoint = _verified_bytes(ROOT / self.config["checkpoint"], self.config["checkpoint_sha256"])
        payload = torch.load(BytesIO(checkpoint), map_location="cpu", weights_only=True)
        for field in ("model", "seed", "best_epoch", "dataset_identifier", "training_config_sha256"):
            expected = self.config["checkpoint_model" if field == "model" else field]
            if payload[field] != expected:
                raise ValueError(f"Unexpected checkpoint {field}")
        self.model = build_model(name)
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, discharge, charge, physics=None):
        """
        Chạy inference và chuyển SoH output về phần trăm.

        Đầu vào discharge/charge có shape (B,128), physics cho BaFuse có
        shape (B,5). Discharge/charge/target đều qua Population Z-score đã lưu;
        output normalized (B,1) được inverse_transform thành SoH (%).
        Tensor được chuyển sang CPU map; torch.inference_mode tắt gradient.
        Mọi input thiếu, sai chiều, sai checksum hoặc artifact không hợp lệ
        phải báo lỗi thay vì giả định dữ liệu mặc định.
        """
        if (physics is not None) != (self.name == DEFAULT_MODEL):
            raise ValueError("Five physics features are required for BaFuse only")
        inputs = {"discharge": discharge, "charge": charge}
        if physics is not None:
            inputs["physics"] = physics
        tensors = [
            torch.from_numpy(self.scalers[key].transform(np.asarray(values)))
            for key, values in inputs.items()
        ]
        prediction = self.model(*tensors).numpy().reshape(-1, 1)
        return self.scalers["target"].inverse_transform(prediction)
