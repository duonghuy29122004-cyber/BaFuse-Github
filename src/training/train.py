from __future__ import annotations

import csv
import hashlib
import math
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ContextManager

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.normalization import PopulationZScore
from src.evaluation.metrics import metric_values as _metric_values
from src.models.registry import build_model
from src.models.tcn import TCN2MSoH

DATASET_IDENTIFIER = "bafuse-final2-p5-g10-guide-verified-v2"


@dataclass(frozen=True)
class Partition:
    """Nhãn và danh tính các quan sát trong một split Train/Validation."""
    y_soh: np.ndarray
    physical_cell_id: np.ndarray
    keys: tuple[str, ...]

    @property
    def cell_count(self) -> int:
        return len(set(self.physical_cell_id.astype(str)))


def _build_benchmark_model(name: str) -> nn.Module:
    return TCN2MSoH() if name == "TCN-2M" else build_model(name)


def _forward(model, name, discharge, charge, physics):
    return model(discharge, charge, physics) if name == "BaFuse" else model(discharge, charge)


def seed_everything(seed: int) -> None:
    """
    Cố định random seed cho Python, NumPy và PyTorch.

    Trên CUDA seed tất cả GPU, bật deterministic và tắt cudnn benchmark để
    giảm sai lệch lặp lại. Việc cố định seed không loại bỏ mọi nguồn biến động
    phần cứng nhưng làm quá trình checkpoint nhất quán hơn.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")
    if seed < 0 or seed > 2**32 - 1:
        raise ValueError("seed must be between 0 and 2**32 - 1.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def autocast_context(
    device: torch.device, *, enabled: bool = False
) -> ContextManager[object]:
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty artifact: {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _optimizer_state_to_cpu(state: dict[str, Any]) -> dict[str, Any]:
    return {
        key: (
            value.detach().cpu().clone()
            if isinstance(value, torch.Tensor)
            else value
        )
        for key, value in state.items()
    }


def _predict_percent(
    model: nn.Module,
    name: str,
    inputs: dict[str, torch.Tensor],
    target_scaler: PopulationZScore,
    device: torch.device,
    amp_enabled: bool,
) -> np.ndarray:
    """
    Đưa tensor qua Forward Pass bằng batch 64 và inverse target Z-score.

    Tensor đầu ra normalized được inverse_transform với PopulationZScore fitted
    trên Train, trả numpy SoH theo phần trăm. torch.inference_mode tắt gradient
    và mô hình eval tắt Dropout/BatchNorm training behavior.
    """
    model.eval()
    output: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(inputs["X_discharge"]), 64):
            stop = min(start + 64, len(inputs["X_discharge"]))
            discharge = inputs["X_discharge"][start:stop].to(device)
            charge = inputs["X_charge"][start:stop].to(device)
            physics = inputs["X_physics"][start:stop].to(device)
            with autocast_context(device, enabled=amp_enabled):
                prediction = _forward(model, name, discharge, charge, physics)
            normalized = prediction.detach().float().cpu().numpy()
            output.append(
                np.asarray(target_scaler.inverse_transform(normalized)).reshape(-1)
            )
    return np.concatenate(output)


def _per_cell_rows(
    *,
    name: str,
    seed: int | str,
    partition_name: str,
    partition: Partition,
    actual: np.ndarray,
    predicted: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    indexes: defaultdict[str, list[int]] = defaultdict(list)
    for index, cell in enumerate(partition.physical_cell_id.astype(str)):
        indexes[cell].append(index)
    rows: list[dict[str, Any]] = []
    for cell, indices in sorted(indexes.items()):
        selected = np.asarray(indices, dtype=np.int64)
        rows.append(
            {
                "model": name,
                "seed": seed,
                "partition": partition_name,
                "physical_cell_id": cell,
                **_metric_values(actual[selected], predicted[selected], 1),
            }
        )
    macro = {
        "model": name,
        "seed": seed,
        "partition": partition_name,
        "N_cells": len(rows),
        "macro_MAE": statistics.mean(row["MAE"] for row in rows),
        "macro_RMSE": statistics.mean(row["RMSE"] for row in rows),
        "macro_R2": (
            statistics.mean(row["R2"] for row in rows if row["R2"] is not None)
            if any(row["R2"] is not None for row in rows)
            else None
        ),
    }
    return rows, macro


def train_one_seed(
    *,
    name: str,
    seed: int,
    train: Partition,
    validation: Partition,
    train_inputs: dict[str, torch.Tensor],
    validation_inputs: dict[str, torch.Tensor],
    train_targets_normalized: torch.Tensor,
    target_scaler: PopulationZScore,
    output_dir: Path,
    dataset_manifest_sha256: str,
    config_sha256: str,
    device: torch.device,
    amp_enabled: bool,
    training: dict[str, Any],
    selection_metric: str | None = None,
    print_progress: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Huấn luyện một seed rồi chọn checkpoint bằng chỉ tiêu Validation.

    TensorDataset và DataLoader shuffle 16 mẫu/batch cho Train. Tập Validation
    không tham gia gradient. Loss là MSE giữa dự đoán SoH normalized và target
    normalized; optimizer là AdamW với learning rate 0.001, weight decay
    0.0001 theo cấu hình release. Hỗ trợ AMP/GradScaler trên CUDA.

    Sau mỗi epoch Forward Pass và backward pass trên Train, hàm tính MAE/RMSE/R²
    Validation. Checkpoint được lưu khi MAE cải thiện cho BaFuse hoặc RMSE cho
    2M, kèm min_delta=0.0. Early stopping dừng sau 35 epoch không cải thiện,
    giới hạn tối đa 300 epoch. External không được đọc trong vòng huấn luyện
    hoặc model selection.
    """
    selection_metric = selection_metric or ("MAE" if name == "BaFuse" else "RMSE")
    seed_everything(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    model = _build_benchmark_model(name).to(device)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    training_dataset = TensorDataset(
        train_inputs["X_discharge"],
        train_inputs["X_charge"],
        train_inputs["X_physics"],
        train_targets_normalized,
    )
    loader = DataLoader(
        training_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=True,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    stem = f"{name.replace('-', '_')}_seed_{seed}"
    checkpoint_dir = output_dir / "checkpoints" / name
    best_path = checkpoint_dir / f"seed_{seed}_best.pt"
    last_path = checkpoint_dir / f"seed_{seed}_last.pt"
    best_rmse = math.inf
    best_score = math.inf
    best_epoch = 0
    stale_epochs = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_optimizer_state: dict[str, Any] | None = None
    best_grad_scaler_state: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    for epoch in range(1, int(training["max_epochs"]) + 1):
        # Forward/Backward Pass chỉ dùng dữ liệu Train; Validation không tạo gradient.
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for discharge, charge, physics, target in loader:
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, enabled=amp_enabled):
                prediction = _forward(
                    model,
                    name,
                    discharge.to(device),
                    charge.to(device),
                    physics.to(device),
                ).squeeze(1)
                loss = nn.functional.mse_loss(prediction, target.to(device))
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(
                    f"Non-finite training loss for {name}, seed {seed}, epoch {epoch}."
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += float(loss.detach()) * len(target)
            train_count += len(target)

        validation_prediction = _predict_percent(
            model,
            name,
            validation_inputs,
            target_scaler,
            device,
            amp_enabled,
        )
        actual_validation = validation.y_soh.reshape(-1)
        validation_metrics = _metric_values(
            actual_validation,
            validation_prediction,
            validation.cell_count,
        )
        validation_rmse = float(validation_metrics["RMSE"])
        if not math.isfinite(validation_rmse):
            raise FloatingPointError(
                f"Non-finite Validation RMSE for {name}, seed {seed}, epoch {epoch}."
            )
        if print_progress:
            val_actual_z = target_scaler.transform(actual_validation.reshape(-1, 1))
            val_pred_z = target_scaler.transform(validation_prediction.reshape(-1, 1))
            val_loss = float(np.mean((val_actual_z - val_pred_z) ** 2))
            print(
                f"{name} seed={seed} epoch={epoch:03d} "
                f"train_loss={train_loss_sum / train_count:.6f} "
                f"validation_loss={val_loss:.6f} "
                f"validation_MAE_pp={float(validation_metrics['MAE']):.6f} "
                f"lr={optimizer.param_groups[0]['lr']:.6g}",
                flush=True,
            )
        history.append(
            {
                "epoch": epoch,
                "train_mse_loss_normalized": train_loss_sum / train_count,
                "validation_MAE_pp": validation_metrics["MAE"],
                "validation_RMSE_pp": validation_rmse,
                "validation_R2": validation_metrics["R2"],
            }
        )
        score = float(validation_metrics[selection_metric])
        if not math.isfinite(score):
            raise FloatingPointError(f"Non-finite Validation {selection_metric}.")
        if score + float(training["early_stopping_min_delta"]) < best_score:
            best_score = score
            best_rmse = validation_rmse
            best_epoch = epoch
            stale_epochs = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_optimizer_state = _optimizer_state_to_cpu(optimizer.state_dict())
            best_grad_scaler_state = scaler.state_dict()
        else:
            stale_epochs += 1
            if stale_epochs >= int(training["early_stopping_patience"]):
                break

    if (
        best_state is None
        or best_optimizer_state is None
        or best_grad_scaler_state is None
    ):
        raise RuntimeError(f"No Validation checkpoint was selected for {name}, seed {seed}.")
    payload = {
        "model_state_dict": best_state,
        "optimizer_state_dict": best_optimizer_state,
        "grad_scaler_state_dict": best_grad_scaler_state,
        "model": "CNN-3M" if name == "BaFuse" else name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_RMSE_pp": best_rmse,
        "parameter_count": parameter_count,
        "training_configuration": training,
        "dataset_identifier": DATASET_IDENTIFIER,
        "dataset_sha256_manifest_sha256": dataset_manifest_sha256,
        "training_config_sha256": config_sha256,
        "target_transform": "Final2 Train-only population z-score; inverse-transform for metrics",
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_torch_save(best_path, payload)
    last_payload = {
        "model_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        },
        "optimizer_state_dict": _optimizer_state_to_cpu(optimizer.state_dict()),
        "grad_scaler_state_dict": scaler.state_dict(),
        "model": "CNN-3M" if name == "BaFuse" else name,
        "seed": seed,
        "last_epoch": len(history),
        "parameter_count": parameter_count,
        "training_configuration": training,
        "dataset_identifier": DATASET_IDENTIFIER,
        "dataset_sha256_manifest_sha256": dataset_manifest_sha256,
        "training_config_sha256": config_sha256,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_torch_save(last_path, last_payload)

    model.load_state_dict(best_state)
    model.eval()
    best_validation = _predict_percent(
        model,
        name,
        validation_inputs,
        target_scaler,
        device,
        amp_enabled,
    )
    best_model = _build_benchmark_model(name).to(device)
    loaded = torch.load(best_path, map_location="cpu", weights_only=True)
    best_model.load_state_dict(loaded["model_state_dict"])
    best_model.eval()
    reloaded_validation = _predict_percent(
        best_model,
        name,
        validation_inputs,
        target_scaler,
        device,
        amp_enabled,
    )
    validation_delta = float(np.max(np.abs(best_validation - reloaded_validation)))
    if validation_delta > 1e-6:
        raise RuntimeError(
            f"Checkpoint reload mismatch for {name}, seed {seed}: {validation_delta}."
        )
    train_prediction = _predict_percent(
        best_model,
        name,
        train_inputs,
        target_scaler,
        device,
        amp_enabled,
    )
    train_actual = train.y_soh.reshape(-1)
    train_metrics = _metric_values(train_actual, train_prediction, train.cell_count)
    validation_metrics = _metric_values(
        actual_validation, reloaded_validation, validation.cell_count
    )
    prediction_rows: list[dict[str, Any]] = []
    per_cell_rows: list[dict[str, Any]] = []
    macro_rows: list[dict[str, Any]] = []
    for partition_name, partition, actual, predicted in (
        ("train", train, train_actual, train_prediction),
        ("validation", validation, actual_validation, reloaded_validation),
    ):
        cells, macro = _per_cell_rows(
            name=name,
            seed=seed,
            partition_name=partition_name,
            partition=partition,
            actual=actual,
            predicted=predicted,
        )
        per_cell_rows.extend(cells)
        macro_rows.append(macro)
        for index, key in enumerate(partition.keys):
            part, cell, rpt = key.split("|")
            prediction_rows.append(
                {
                    "model": name,
                    "seed": seed,
                    "partition": partition_name,
                    "dataset_part": part,
                    "physical_cell_id": cell,
                    "rpt_index": rpt,
                    "target_soh_percent": float(actual[index]),
                    "predicted_soh_percent": float(predicted[index]),
                    "residual_prediction_minus_actual_pp": float(
                        predicted[index] - actual[index]
                    ),
                }
            )
    run_metrics = {
        "model": name,
        "seed": seed,
        "parameter_count": parameter_count,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "duration_seconds": time.perf_counter() - started,
        "best_validation_RMSE_pp": best_rmse,
        "train": train_metrics,
        "validation": validation_metrics,
        "checkpoint_path": best_path.relative_to(output_dir).as_posix(),
        "last_checkpoint_path": last_path.relative_to(output_dir).as_posix(),
        "checkpoint_sha256": _sha256(best_path),
        "last_checkpoint_sha256": _sha256(last_path),
        "validation_reload_max_abs_delta_pp": validation_delta,
    }
    _write_csv(output_dir / "history" / f"{stem}.csv", history)
    return run_metrics, prediction_rows, per_cell_rows, macro_rows
