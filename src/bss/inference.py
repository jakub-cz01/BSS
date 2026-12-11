"""Shared inference helpers (validation, test evaluation, demos)."""

from __future__ import annotations

import itertools
from concurrent.futures import ProcessPoolExecutor
from typing import Iterable

import numpy as np
import torch
from torch import nn

from .metrics import perceptual_metrics, signal_metrics, si_sdr, pit_align


def _fit_length(est: torch.Tensor, length: int) -> torch.Tensor:
    if est.shape[-1] >= length:
        return est[..., :length]
    return torch.nn.functional.pad(est, (0, length - est.shape[-1]))


@torch.no_grad()
def separate(
    model: nn.Module,
    mixture: torch.Tensor,
    amp_dtype: torch.dtype | None = torch.bfloat16,
    chunk_seconds: float = 20.0,
    sample_rate: int = 8000,
) -> torch.Tensor:
    """mixture (B, T) on the model device -> estimates (B, n_src, T) in fp32.

    Utterances longer than `chunk_seconds` are processed in half-overlapping
    chunks with linear cross-fades; each chunk's source order is aligned to the
    previous chunk on the overlap (SI-SDR) so speakers don't swap mid-file.
    Libri2Mix dev/test utterances are < 20 s, so this path is only a safeguard.
    """
    length = mixture.shape[-1]
    chunk = int(chunk_seconds * sample_rate)

    def run(x: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None and x.is_cuda):
            out = model(x)
        return _fit_length(out.float(), x.shape[-1])

    if length <= chunk:
        return run(mixture)

    hop = chunk // 2
    starts = list(range(0, length - chunk + 1, hop))
    if starts[-1] + chunk < length:
        starts.append(length - chunk)
    ramp = torch.linspace(0.0, 1.0, hop + 2, device=mixture.device)[1:-1]
    out = None
    weight = torch.zeros(length, device=mixture.device)
    for i, start in enumerate(starts):
        end = start + chunk
        piece = run(mixture[..., start:end])
        if out is None:
            out = torch.zeros(piece.shape[0], piece.shape[1], length, device=mixture.device)
        else:
            # Align source order with what has been reconstructed on the overlap.
            ov_end = min(end, starts[i - 1] + chunk)
            done = out[..., start:ov_end] / weight[start:ov_end].clamp_min(1e-6)
            for b in range(piece.shape[0]):
                piece[b] = _align_full(piece[b], done[b], ov_end - start)
        w = torch.ones(chunk, device=mixture.device)
        if i > 0:
            w[:hop] = torch.minimum(w[:hop], ramp)
        if i < len(starts) - 1:
            w[-hop:] = torch.minimum(w[-hop:], ramp.flip(0))
        out[..., start:end] += piece * w
        weight[start:end] += w
    return out / weight.clamp_min(1e-6)


def _align_full(piece: torch.Tensor, reference: torch.Tensor, ov: int) -> torch.Tensor:
    """Permute the sources of `piece` (n_src, T) by the order that best matches
    `reference` (n_src, >=ov) on the first `ov` samples."""
    n_src = piece.shape[0]
    best, best_score = None, -float("inf")
    for perm in itertools.permutations(range(n_src)):
        score = si_sdr(piece[list(perm), :ov], reference[:, :ov]).mean().item()
        if score > best_score:
            best, best_score = perm, score
    return piece[list(best)]


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: Iterable,
    device: torch.device,
    sample_rate: int,
    with_sdr: bool = False,
    with_perceptual: bool = False,
    with_mixture_perceptual: bool = False,
    pool: ProcessPoolExecutor | None = None,
    amp_dtype: torch.dtype | None = torch.bfloat16,
    progress=None,
) -> list[dict]:
    """Per-utterance metrics over a Libri2MixEval loader (batch_size=1).

    Always: si_sdr, si_sdri. Optional: sdr, sdri (BSS-eval style) and
    pesq_nb / stoi / estoi (CPU, in `pool`), plus mixture baselines.
    """
    model.eval()
    # Every utterance has a different length: cuDNN autotuning would re-run for
    # each one, so it is switched off for evaluation (restored afterwards).
    prev_benchmark = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False
    try:
        return _evaluate(model, loader, device, sample_rate, with_sdr, with_perceptual,
                         with_mixture_perceptual, pool, amp_dtype, progress)
    finally:
        torch.backends.cudnn.benchmark = prev_benchmark


def _evaluate(model, loader, device, sample_rate, with_sdr, with_perceptual,
              with_mixture_perceptual, pool, amp_dtype, progress) -> list[dict]:
    rows: list[dict] = []
    jobs = []
    iterator = progress(loader) if progress else loader
    for mix, src, ids in iterator:
        mix = mix.to(device, non_blocking=True)
        src = src.to(device, non_blocking=True)
        est = separate(model, mix, amp_dtype=amp_dtype, sample_rate=sample_rate)
        if with_sdr:
            row, est_aligned = signal_metrics(mix[0], src[0], est[0])
        else:
            est_aligned = pit_align(est[0], src[0])
            mix_rep = mix[0].unsqueeze(0).expand_as(src[0])
            s_est, s_mix = si_sdr(est_aligned, src[0]), si_sdr(mix_rep, src[0])
            row = {"si_sdr": s_est.mean().item(), "si_sdri": (s_est - s_mix).mean().item()}
        row["id"] = ids[0]
        rows.append(row)
        if with_perceptual:
            jobs.append(
                (
                    mix[0].cpu().numpy().astype(np.float64),
                    src[0].cpu().numpy().astype(np.float64),
                    est_aligned.cpu().numpy().astype(np.float64),
                    sample_rate,
                    with_mixture_perceptual,
                )
            )
    if with_perceptual:
        if pool is None:
            perceptual = [perceptual_metrics(j) for j in jobs]
        else:
            perceptual = list(pool.map(perceptual_metrics, jobs, chunksize=4))
        for row, extra in zip(rows, perceptual):
            row.update(extra)
    return rows
