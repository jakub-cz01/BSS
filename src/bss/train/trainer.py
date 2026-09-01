from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from asteroid.losses import PITLossWrapper
from torch import nn
from torch.cuda.amp import GradScaler
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from bss.data import Libri2MixDynamicNoisyDataset, Libri2MixEvalDataset
from bss.models import build_model, model_label


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _to_device(batch: tuple[torch.Tensor, torch.Tensor], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    mixture, sources = batch
    return mixture.to(device, non_blocking=True), sources.to(device, non_blocking=True)


def _align_est_ref(est_sources: torch.Tensor, ref_sources: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    target_len = min(est_sources.shape[-1], ref_sources.shape[-1])
    return est_sources[..., :target_len], ref_sources[..., :target_len]


def _pairwise_neg_sisdr_eps(
    est_sources: torch.Tensor,
    ref_sources: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    # Pairwise (est_i vs ref_j) negative SI-SDR matrix; PITLossWrapper picks the
    # speaker permutation that minimizes total loss, so channel order doesn't matter.
    est = est_sources.unsqueeze(2)
    ref = ref_sources.unsqueeze(1)

    ref_energy = torch.sum(ref * ref, dim=-1, keepdim=True) + eps
    proj = (torch.sum(est * ref, dim=-1, keepdim=True) * ref) / ref_energy
    noise = est - proj

    proj_energy = torch.sum(proj * proj, dim=-1) + eps
    noise_energy = torch.sum(noise * noise, dim=-1) + eps

    sisdr = 10.0 * torch.log10(proj_energy / noise_energy + eps)
    return -sisdr


def _collate_trim_to_shortest(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    # Eval samples have variable length; trim the batch to its shortest item
    # instead of padding, since SI-SDR is sensitive to padded silence.
    min_len = min(item[0].shape[-1] for item in batch)
    mixtures = torch.stack([item[0][..., :min_len] for item in batch], dim=0)
    sources = torch.stack([item[1][..., :min_len] for item in batch], dim=0)
    return mixtures, sources


def _make_dataloaders(config: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    data_cfg = config["data"]
    train_cfg = config["training"]

    train_dataset = Libri2MixDynamicNoisyDataset(
        manifest_path=data_cfg["train_manifest"],
        sample_rate=data_cfg["sample_rate"],
        segment_seconds=data_cfg["segment_seconds"],
        snr_db_min=data_cfg["snr_db_min"],
        snr_db_max=data_cfg["snr_db_max"],
        source_gain_db_min=data_cfg["source_gain_db_min"],
        source_gain_db_max=data_cfg["source_gain_db_max"],
        target_dbfs_min=data_cfg["target_dbfs_min"],
        target_dbfs_max=data_cfg["target_dbfs_max"],
        use_manifest_noise=data_cfg["use_manifest_noise"],
        extra_noise_dir=data_cfg.get("extra_noise_dir"),
        musan_noise_dir=data_cfg.get("musan_noise_dir"),
        musan_mix_probability=float(data_cfg.get("musan_mix_probability", 0.0)),
        musan_num_noises_min=int(data_cfg.get("musan_num_noises_min", 1)),
        musan_num_noises_max=int(data_cfg.get("musan_num_noises_max", 2)),
        training=True,
    )

    val_dataset = Libri2MixEvalDataset(
        manifest_path=data_cfg["val_manifest"],
        sample_rate=data_cfg["sample_rate"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg["num_workers"],
        pin_memory=train_cfg["pin_memory"],
        drop_last=True,
        persistent_workers=train_cfg["num_workers"] > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(train_cfg.get("validation_batch_size", 1)),
        shuffle=False,
        num_workers=max(1, train_cfg["num_workers"] // 2),
        pin_memory=train_cfg["pin_memory"],
        persistent_workers=train_cfg["num_workers"] > 0,
        collate_fn=_collate_trim_to_shortest,
    )
    return train_loader, val_loader


def _run_validation(
    model: nn.Module,
    loader: DataLoader,
    criterion: PITLossWrapper,
    device: torch.device,
    use_amp: bool,
) -> float:
    model.eval()
    running_loss = 0.0
    count = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation", leave=False):
            mixture, sources = _to_device(batch, device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                estimates = model(mixture)
                estimates, sources = _align_est_ref(estimates, sources)
            loss = criterion(estimates.float(), sources.float())
            if not torch.isfinite(loss):
                continue
            running_loss += float(loss.item())
            count += 1
    if count == 0:
        return float("inf")
    return running_loss / count


def _plot_training_sisnr(metrics: list[dict[str, float]], output_path: Path, model_label: str) -> None:
    if not metrics:
        return

    try:
        epochs = [int(m["epoch"]) for m in metrics]
        train_sisnr = [-float(m["train_loss"]) for m in metrics]
        val_sisnr = [-float(m["val_loss"]) for m in metrics]

        plt.figure(figsize=(10, 5))
        plt.plot(epochs, train_sisnr, label="Train SI-SNR (dB)", linewidth=2)
        plt.plot(epochs, val_sisnr, label="Val SI-SNR (dB)", linewidth=2)
        plt.xlabel("Epoka")
        plt.ylabel("SI-SNR [dB]")
        plt.title(f"{model_label}: SI-SNR wg epoki")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150)
        plt.close()
    except Exception as error:
        print(f"Warning: plot generation failed: {error}")


def _save_last_checkpoint(
    path: Path,
    *,
    epoch: int,
    model: nn.Module,
    optimizer: AdamW,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    scaler: GradScaler,
    config: dict[str, Any],
    val_loss: float,
    best_val: float,
    epochs_without_improvement: int,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "config": config,
            "val_loss": val_loss,
            "best_val": best_val,
            "epochs_without_improvement": epochs_without_improvement,
        },
        path,
    )


def _get_vram_percent(device: torch.device, mode: str = "allocated") -> float:
    if device.type != "cuda":
        return 0.0
    total_mem = float(torch.cuda.get_device_properties(device).total_memory)
    used = float(torch.cuda.memory_allocated(device))
    if mode == "reserved":
        used = float(torch.cuda.memory_reserved(device))
    if total_mem <= 0:
        return 0.0
    return 100.0 * used / total_mem


def _maybe_trim_cuda_cache(device: torch.device, step: int, train_cfg: dict[str, Any]) -> None:
    if device.type != "cuda":
        return
    interval = int(train_cfg.get("cuda_cache_trim_interval_steps", 0))
    if interval <= 0 or step % interval != 0:
        return
    threshold = float(train_cfg.get("cuda_cache_trim_threshold_pct", 94.0))
    if _get_vram_percent(device, mode="reserved") >= threshold:
        torch.cuda.empty_cache()


def _pause_signal_path(train_cfg: dict[str, Any], exp_dir: Path) -> Path:
    # Dropping a file named PAUSE (default) into exp_dir lets you stop training
    # gracefully after the current batch, without killing the process.
    pause_file_name = str(train_cfg.get("pause_file_name", "PAUSE"))
    return exp_dir / pause_file_name


def train_model(config_path: str, resume: bool = False) -> None:
    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    _seed_everything(config["training"]["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = _make_dataloaders(config)

    model = build_model(config).to(device)
    current_model_label = model_label(config)
    print(f"Training model: {current_model_label}")
    loss_eps = float(config["training"].get("loss_eps", 1e-8))
    criterion = PITLossWrapper(
        lambda est, ref: _pairwise_neg_sisdr_eps(est, ref, loss_eps),
        pit_from="pw_mtx",
    )

    train_cfg = config["training"]
    optimizer = AdamW(model.parameters(), lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=train_cfg["lr_reduce_factor"],
        patience=train_cfg["lr_patience_epochs"],
    )

    scaler = GradScaler(enabled=train_cfg["use_amp"] and device.type == "cuda")

    exp_dir = Path(train_cfg["exp_dir"]) 
    exp_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = exp_dir / "best.pt"
    last_ckpt = exp_dir / "last.pt"
    metrics_path = exp_dir / "metrics.json"
    plot_path = exp_dir / "sisnr_by_epoch.png"
    pause_path = _pause_signal_path(train_cfg, exp_dir)

    best_val = float("inf")
    epochs_without_improvement = 0
    metrics: list[dict[str, float]] = []

    start_epoch = 1
    if resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state"])

        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        if "scaler_state" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state"])

        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val = float(ckpt.get("best_val", ckpt.get("val_loss", best_val)))
        epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0))

        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as file:
                loaded_metrics = json.load(file)
            metrics = [
                {
                    "epoch": float(item["epoch"]),
                    "train_loss": float(item["train_loss"]),
                    "val_loss": float(item["val_loss"]),
                    "lr": float(item["lr"]),
                }
                for item in loaded_metrics
            ]

        print(f"Resuming from epoch {start_epoch} (best val loss: {best_val:.4f})")

    if metrics:
        _plot_training_sisnr(metrics, plot_path, current_model_label)

    paused = False
    last_completed_epoch = start_epoch - 1
    try:
        for epoch in range(start_epoch, train_cfg["epochs"] + 1):
            model.train()
            running_train_loss = 0.0
            train_steps = 0
            skipped_steps = 0
            optimizer.zero_grad(set_to_none=True)

            progress = tqdm(train_loader, desc=f"Epoch {epoch}/{train_cfg['epochs']}")
            total_steps = max(len(train_loader), 1)
            pause_requested = False

            for step, batch in enumerate(progress, start=1):
                if pause_path.exists():
                    pause_requested = True
                    try:
                        pause_path.unlink()
                    except OSError:
                        pass
                    print("Pause requested via signal file. Stopping after current batch.")

                mixture, sources = _to_device(batch, device)

                with torch.autocast(device_type=device.type, enabled=train_cfg["use_amp"] and device.type == "cuda"):
                    estimates = model(mixture)
                    estimates, sources = _align_est_ref(estimates, sources)
                raw_loss = criterion(estimates.float(), sources.float())

                if not torch.isfinite(raw_loss):
                    skipped_steps += 1
                    optimizer.zero_grad(set_to_none=True)
                    continue

                loss = raw_loss / train_cfg["grad_accum_steps"]

                scaler.scale(loss).backward()

                if step % train_cfg["grad_accum_steps"] == 0:
                    scaler.unscale_(optimizer)

                    if train_cfg["grad_clip_norm"] > 0:
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip_norm"])
                        if not torch.isfinite(grad_norm):
                            # A non-finite gradient norm means the AMP scaler produced
                            # garbage this step; skip the update rather than corrupt the model.
                            skipped_steps += 1
                            optimizer.zero_grad(set_to_none=True)
                            scaler.update()
                            continue

                    scaler.step(optimizer)
                    scaler.update()

                    optimizer.zero_grad(set_to_none=True)

                _maybe_trim_cuda_cache(device, step, train_cfg)

                running_train_loss += float(raw_loss.item())
                train_steps += 1

                epoch_progress = 100.0 * step / total_steps
                postfix = {
                    "train_loss": running_train_loss / max(train_steps, 1),
                    "epoch_%": f"{epoch_progress:.1f}",
                    "skipped": skipped_steps,
                }
                if device.type == "cuda":
                    postfix["vram_%"] = f"{_get_vram_percent(device, mode='allocated'):.1f}"
                    postfix["vram_res%"] = f"{_get_vram_percent(device, mode='reserved'):.1f}"
                progress.set_postfix(postfix)

                if pause_requested:
                    break

            if pause_requested:
                _save_last_checkpoint(
                    last_ckpt,
                    epoch=epoch - 1,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    config=config,
                    val_loss=metrics[-1]["val_loss"] if metrics else best_val,
                    best_val=best_val,
                    epochs_without_improvement=epochs_without_improvement,
                )
                paused = True
                break

            val_loss = _run_validation(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                use_amp=train_cfg["use_amp"] and device.type == "cuda",
            )
            scheduler.step(val_loss)

            epoch_metrics = {
                "epoch": float(epoch),
                "train_loss": running_train_loss / max(train_steps, 1),
                "val_loss": val_loss,
                "lr": optimizer.param_groups[0]["lr"],
            }
            metrics.append(epoch_metrics)

            if val_loss < best_val:
                best_val = val_loss
                epochs_without_improvement = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state": model.state_dict(),
                        "config": config,
                        "val_loss": val_loss,
                    },
                    best_ckpt,
                )
            else:
                epochs_without_improvement += 1

            _save_last_checkpoint(
                last_ckpt,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                config=config,
                val_loss=val_loss,
                best_val=best_val,
                epochs_without_improvement=epochs_without_improvement,
            )
            last_completed_epoch = epoch

            with open(metrics_path, "w", encoding="utf-8") as file:
                json.dump(metrics, file, indent=2)

            _plot_training_sisnr(metrics, plot_path, current_model_label)

            if epochs_without_improvement >= train_cfg["early_stopping_patience_epochs"]:
                print(f"Early stopping at epoch {epoch}.")
                break
    except KeyboardInterrupt:
        print("KeyboardInterrupt received. Saving last checkpoint and exiting.")
        _save_last_checkpoint(
            last_ckpt,
            epoch=max(last_completed_epoch, 0),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            config=config,
            val_loss=metrics[-1]["val_loss"] if metrics else best_val,
            best_val=best_val,
            epochs_without_improvement=epochs_without_improvement,
        )
        paused = True

    if paused:
        print(f"Training paused. Resume with: python scripts/train.py --config {config_path} --resume")
        return

    print(f"Training completed. Best validation loss: {best_val:.4f}")
