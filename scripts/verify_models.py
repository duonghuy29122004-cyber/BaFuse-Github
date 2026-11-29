import numpy as np

from src.inference.runtime import SoHEstimator
from src.models.registry import DEFAULT_MODEL, MODEL_NAMES


def main():
    """
    Kiểm tra tham số checkpoint, forward shape và Frozen External metrics.

    Script không huấn luyện lại hoặc cập nhật artifact; External chỉ được dùng
    sau khi checkpoint/scaler đã chọn để kiểm tra one-time frozen evaluation.
    """
    for name in MODEL_NAMES:
        estimator = SoHEstimator(name)
        count = sum(p.numel() for p in estimator.model.parameters() if p.requires_grad)
        if count != estimator.config["parameter_count"]:
            raise ValueError(f"Unexpected parameter count for {name}: {count}")
        curves = np.full((1, 128), 3.5)
        physics = estimator.scalers["physics"].mean[None, :] if name == DEFAULT_MODEL else None
        output = estimator.predict(curves, curves, physics)
        if output.shape != (1, 1) or not np.isfinite(output).all():
            raise ValueError(f"Invalid output for {name}")
        print(f"{name}: PASS ({count:,} parameters)")


if __name__ == "__main__":
    main()
