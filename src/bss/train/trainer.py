"""Training loop for the v2 experiments (configs/v2/*.yaml).

* Training data: dynamic LibriSpeech(+WHAM!) mixing (`bss.data.dynamic_mix`).
* Validation: full-length Libri2Mix dev utterances, batch 1, per-utterance mean
  SI-SDR / SI-SDRi every epoch; model selection on val SI-SDRi.
* Quality evaluation (PESQ-NB, STOI, ESTOI, SDRi, SI-SDRi) on a fixed random
  dev subset at epoch 1, every `quality_every` epochs and at the last epoch,
  written to `quality_metrics.json`.
* bf16 autocast (no GradScaler needed), PIT neg-SI-SDR loss in fp32, AdamW,
  linear warmup + cosine decay per optimizer step, gradient clipping.
* Resumable at any step: a `PAUSE` file in the run directory (or Ctrl+C) saves
  `last.pt` including the position inside the epoch; `--resume` continues
  exactly there (the data stream is a pure function of seed/epoch/index).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import apply_overrides, load_config
from ..data.dynamic_mix import DynamicMixConfig, DynamicMixDataset, EpochIndexSampler
from ..data.libri2mix_eval import Libri2MixEval, collate_single
from ..inference import evaluate_loader
from ..losses import build_pit_loss, pit_neg_sisdr
from ..metrics import summarize
from ..models.factory import build_model, model_label, resolve_model_type


# --------------------------------------------------------------------------- utils
def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def metadata_csv(data_cfg: dict, split: str, condition: str) -> str:
    """Libri2Mix metadata for `split` (dev/test) and condition (clean -> mix_clean,
    noisy -> mix_both)."""
    mix_type = "mix_clean" if condition == "clean" else "mix_both"
    return str(Path(data_cfg["metadata_dir"]) / f"mixture_{split}_{mix_type}.csv")


def _lr_lambda(warmup: int, total: int, min_ratio: float):
    def fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return fn


def _amp_dtype(name: str | None) -> torch.dtype | None:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, None: None, "none": None}[name]


# --------------------------------------------------------------------------- main
def train_model(
    config_path: str,
    resume: bool = False,
    smoke: bool = False,
    overrides: list[str] | None = None,
) -> Path:
    """Train one run. `smoke=True` shrinks epochs/data for a pipeline check
    (writes to <exp_root>/smoke/<run_name>)."""
    cfg = apply_overrides(load_config(config_path), overrides or [])
    data_cfg, train_cfg, model_cfg = cfg["data"], cfg["training"], cfg["model"]
    if smoke:
        smoke_cfg = train_cfg.get("smoke", {})
        train_cfg = {**train_cfg, **smoke_cfg}
        data_cfg = {**data_cfg, **cfg["data"].get("smoke", {})}

    run_name = cfg["run_name"]
    exp_dir = Path(train_cfg["exp_root"]) / ("smoke" if smoke else "") / run_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    variant = data_cfg["variant"]
    sr = int(data_cfg["sample_rate"])
    seed = int(train_cfg["seed"])
    _seed_everything(seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    total_mem = torch.cuda.get_device_properties(0).total_memory
    cap_gb = float(train_cfg.get("memory_cap_gb", 7.0))
    # Hard allocator cap: on Windows/WDDM an over-allocation would otherwise
    # silently spill into shared system RAM instead of failing.
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gb * 1024**3 / total_mem))
    amp_dtype = _amp_dtype(train_cfg.get("amp_dtype", "bf16"))

    # ---------------------------------------------------------------- data
    train_set = DynamicMixDataset(
        DynamicMixConfig(
            speech_index=data_cfg["speech_index"],
            noise_index=data_cfg.get("noise_index"),
            variant=variant,
            sample_rate=sr,
            segment_seconds=float(data_cfg["segment_seconds"]),
            epoch_size=int(data_cfg["epoch_size"]),
            seed=seed,
            min_utterance_seconds=float(data_cfg.get("min_utterance_seconds", 1.0)),
            clean_rel_level_db=float(data_cfg.get("clean_rel_level_db", 2.5)),
            noisy_gain_db_min=float(data_cfg.get("noisy_gain_db_min", -6.0)),
            noisy_gain_db_max=float(data_cfg.get("noisy_gain_db_max", 6.0)),
            snr_db_min=float(data_cfg.get("snr_db_min", -5.0)),
            snr_db_max=float(data_cfg.get("snr_db_max", 10.0)),
            target_dbfs_min=float(data_cfg.get("target_dbfs_min", -30.0)),
            target_dbfs_max=float(data_cfg.get("target_dbfs_max", -18.0)),
        )
    )
    batch_size = int(train_cfg["batch_size"])
    sampler = EpochIndexSampler(len(train_set))
    num_workers = int(train_cfg.get("num_workers", 4))
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
    )
    steps_per_epoch = len(train_set) // batch_size

    val_csv = metadata_csv(data_cfg, data_cfg.get("val_split", "dev"), variant)
    # Per-epoch validation (model selection): fixed random dev subset.
    val_set = Libri2MixEval(val_csv, max_items=data_cfg.get("val_max_items"), subset_seed=seed + 1)
    # Full dev set, scored together with PESQ/STOI every `quality_every` epochs.
    full_val_set = Libri2MixEval(val_csv, max_items=data_cfg.get("full_val_max_items"))
    quality_set = Libri2MixEval(val_csv, max_items=int(data_cfg.get("quality_items", 300)), subset_seed=seed)
    eval_workers = int(train_cfg.get("eval_loader_workers", 2))

    def _eval_loader(ds):
        return DataLoader(ds, batch_size=1, shuffle=False, num_workers=eval_workers, collate_fn=collate_single)

    val_loader, quality_loader = _eval_loader(val_set), _eval_loader(quality_set)
    full_val_loader = _eval_loader(full_val_set)

    # ---------------------------------------------------------------- model / optim
    model = build_model({"model": model_cfg}).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    epochs = int(train_cfg["epochs"])
    total_steps = epochs * steps_per_epoch
    lr = float(train_cfg["learning_rate"])
    beta1, beta2 = (float(b) for b in train_cfg.get("betas", (0.9, 0.999)))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(beta1, beta2),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        _lr_lambda(int(train_cfg.get("warmup_steps", 0)), total_steps, float(train_cfg.get("min_lr", 0.0)) / lr),
    )
    loss_fn = build_pit_loss()
    clip = float(train_cfg.get("grad_clip_norm", 5.0))

    # ---------------------------------------------------------------- state / resume
    metrics_path = exp_dir / "metrics.json"
    quality_path = exp_dir / "quality_metrics.json"
    last_path, best_path = exp_dir / "last.pt", exp_dir / "best.pt"
    pause_file = exp_dir / train_cfg.get("pause_file_name", "PAUSE")
    # Pauses every run of the experiment at once (created by the user, removed by run_all.py).
    pause_all_file = Path(train_cfg["exp_root"]) / ("smoke" if smoke else "") / "PAUSE_ALL"

    state = {
        "epoch": 1,
        "step_in_epoch": 0,
        "global_step": 0,
        "best_val_si_sdri": -float("inf"),
        "best_epoch": None,
        "loss_sum": 0.0,
        "loss_count": 0,
        "skipped_steps": 0,
        "epoch_train_seconds": 0.0,
    }
    metrics = {
        "run_name": run_name,
        "model": model_label({"model": model_cfg}),
        "model_type": resolve_model_type(model_cfg),
        "variant": variant,
        "params_m": round(n_params / 1e6, 3),
        "steps_per_epoch": steps_per_epoch,
        "val_metadata": val_csv,
        "status": "running",
        "config": cfg,
        "epochs": [],
    }
    quality = {
        "run_name": run_name,
        "variant": variant,
        "subset": {"metadata": val_csv, "n": len(quality_set), "seed": seed,
                   "ids": [r["mixture_ID"] for r in quality_set.rows]},
        "metrics_note": "pesq_nb: ITU-T P.862 narrow-band (8 kHz); stoi/estoi: pystoi; sdr: BSS-eval style "
                        "(torchmetrics, 512-tap); *_i: improvement over the unprocessed mixture; means over "
                        "utterances, each utterance averaged over its 2 sources (PIT-aligned).",
        "baseline_mixture": None,
        "evaluations": [],
    }

    if resume and last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        state.update(ckpt["state"])
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            metrics["epochs"] = [e for e in metrics["epochs"] if e["epoch"] < state["epoch"]]
            metrics["status"] = "running"
        if quality_path.exists():
            quality = json.loads(quality_path.read_text(encoding="utf-8"))
            quality["evaluations"] = [e for e in quality["evaluations"] if e["epoch"] < state["epoch"]]
        print(f"[{run_name}] resumed at epoch {state['epoch']} step {state['step_in_epoch']}/{steps_per_epoch}")
    elif not resume and last_path.exists():
        raise FileExistsError(f"{last_path} exists; pass --resume or remove the run directory")

    (exp_dir / "config_resolved.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def save_last() -> None:
        _atomic_torch_save(
            last_path,
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "state": state,
                "config": cfg,
            },
        )

    quality_every = int(train_cfg.get("quality_every", 10))
    pool = ProcessPoolExecutor(max_workers=int(train_cfg.get("metric_workers", 8)))
    interactive = os.isatty(2)

    try:
        while state["epoch"] <= epochs:
            epoch = state["epoch"]
            sampler.set_epoch(epoch, start=state["step_in_epoch"] * batch_size)
            model.train()
            torch.cuda.reset_peak_memory_stats()
            t_start = time.perf_counter()
            bar = tqdm(
                train_loader,
                total=steps_per_epoch,
                initial=state["step_in_epoch"],
                desc=f"{run_name} ep {epoch}/{epochs}",
                dynamic_ncols=True,
                mininterval=1.0 if interactive else 60.0,
            )
            paused = False
            for mix, src in bar:
                if pause_file.exists() or pause_all_file.exists():
                    paused = True
                    break
                mix = mix.to(device, non_blocking=True)
                src = src.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    est = model(mix)
                loss = pit_neg_sisdr(loss_fn, est, src)
                if not torch.isfinite(loss):
                    state["skipped_steps"] += 1
                else:
                    loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                    if torch.isfinite(grad_norm):
                        optimizer.step()
                        state["loss_sum"] += loss.item()
                        state["loss_count"] += 1
                    else:
                        state["skipped_steps"] += 1
                # The schedule follows data position, not successful updates, so a
                # skipped step never shifts the LR curve.
                scheduler.step()
                state["step_in_epoch"] += 1
                state["global_step"] += 1
                if state["step_in_epoch"] % 50 == 0:
                    bar.set_postfix(
                        loss=f"{state['loss_sum'] / max(1, state['loss_count']):.3f}",
                        lr=f"{scheduler.get_last_lr()[0]:.2e}",
                        vram=f"{torch.cuda.max_memory_reserved() / 1024**3:.2f}G",
                        # In a log file (non-TTY) only tqdm's periodic refresh may print,
                        # otherwise every postfix update repeats a stale step counter.
                        refresh=interactive,
                    )
            bar.close()
            state["epoch_train_seconds"] += time.perf_counter() - t_start
            peak_train_mb = torch.cuda.max_memory_reserved() / 1024**2
            if paused:
                save_last()
                pause_file.unlink(missing_ok=True)
                print(f"[{run_name}] paused at epoch {epoch} step {state['step_in_epoch']}; saved {last_path}")
                return exp_dir

            # ------------------------------------------------ validation
            t_val = time.perf_counter()
            val_rows = evaluate_loader(model, val_loader, device, sr, amp_dtype=amp_dtype)
            val = summarize(val_rows)
            entry = {
                "epoch": epoch,
                "train_loss": state["loss_sum"] / max(1, state["loss_count"]),
                "train_si_sdr": -state["loss_sum"] / max(1, state["loss_count"]),
                "val_si_sdr": val["si_sdr"]["mean"],
                "val_si_sdri": val["si_sdri"]["mean"],
                "val_n": val["si_sdri"]["n"],
                "lr_end": scheduler.get_last_lr()[0],
                "skipped_steps": state["skipped_steps"],
                "epoch_train_s": round(state["epoch_train_seconds"], 1),
                "val_s": round(time.perf_counter() - t_val, 1),
                "peak_vram_train_mb": round(peak_train_mb, 1),
                "peak_vram_total_mb": round(torch.cuda.max_memory_reserved() / 1024**2, 1),
            }

            # ------------------------------------------------ quality (PESQ/STOI)
            if epoch == 1 or epoch == epochs or epoch % quality_every == 0:
                t_q = time.perf_counter()
                q_rows = evaluate_loader(
                    model, quality_loader, device, sr, with_sdr=True, with_perceptual=True,
                    with_mixture_perceptual=quality["baseline_mixture"] is None, pool=pool, amp_dtype=amp_dtype,
                )
                q = summarize(q_rows)
                if quality["baseline_mixture"] is None:
                    quality["baseline_mixture"] = {
                        k[len("mix_"):]: q[k]["mean"] for k in ("mix_pesq_nb", "mix_stoi", "mix_estoi")
                    }
                q_entry = {"epoch": epoch, "n": q["si_sdri"]["n"]}
                for k in ("pesq_nb", "stoi", "estoi", "si_sdr", "si_sdri", "sdr", "sdri"):
                    q_entry[k] = q[k]["mean"]
                    q_entry[f"{k}_std"] = q[k]["std"]
                q_entry["pesq_valid_n"] = q["pesq_nb"]["n"]
                q_entry["eval_s"] = round(time.perf_counter() - t_q, 1)
                quality["evaluations"].append(q_entry)
                _atomic_json(quality_path, quality)
                entry.update({f"q_{k}": q_entry[k] for k in ("pesq_nb", "stoi", "estoi", "sdri")})
                if len(full_val_set) > len(val_set):
                    t_f = time.perf_counter()
                    full = summarize(evaluate_loader(model, full_val_loader, device, sr, amp_dtype=amp_dtype))
                    entry.update(full_val_si_sdr=full["si_sdr"]["mean"], full_val_si_sdri=full["si_sdri"]["mean"],
                                 full_val_n=full["si_sdri"]["n"], full_val_s=round(time.perf_counter() - t_f, 1))

            improved = entry["val_si_sdri"] > state["best_val_si_sdri"]
            if improved:
                state["best_val_si_sdri"] = entry["val_si_sdri"]
                state["best_epoch"] = epoch
                _atomic_torch_save(
                    best_path,
                    {"model": model.state_dict(), "config": cfg, "epoch": epoch, "val_si_sdri": entry["val_si_sdri"]},
                )
            entry["best_epoch"] = state["best_epoch"]
            metrics["epochs"].append(entry)
            metrics["best_epoch"] = state["best_epoch"]
            metrics["best_val_si_sdri"] = state["best_val_si_sdri"]

            print(
                f"[{run_name}] epoch {epoch}/{epochs} loss {entry['train_loss']:.3f} "
                f"val SI-SDRi {entry['val_si_sdri']:.2f} dB (best {state['best_val_si_sdri']:.2f} @ {state['best_epoch']}) "
                f"train {entry['epoch_train_s']:.0f}s val {entry['val_s']:.0f}s peak {entry['peak_vram_train_mb']:.0f} MB"
                + (f" | PESQ {entry['q_pesq_nb']:.2f} STOI {entry['q_stoi']:.3f}" if "q_pesq_nb" in entry else ""),
                flush=True,
            )

            state.update(epoch=epoch + 1, step_in_epoch=0, loss_sum=0.0, loss_count=0,
                         skipped_steps=0, epoch_train_seconds=0.0)
            if state["epoch"] > epochs:
                metrics["status"] = "completed"
            _atomic_json(metrics_path, metrics)
            save_last()
    except KeyboardInterrupt:
        save_last()
        print(f"[{run_name}] interrupted; saved {last_path} (epoch {state['epoch']} step {state['step_in_epoch']})")
        raise
    finally:
        pool.shutdown(cancel_futures=True)
    return exp_dir
