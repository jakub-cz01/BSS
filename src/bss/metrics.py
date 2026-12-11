"""Separation metrics: SI-SDR(i), SDR(i) (BSS-eval style), PESQ-NB, STOI, ESTOI.

Conventions
-----------
* Estimates are permutation-aligned to references by SI-SDR before scoring.
* "...i" (improvement) = metric(estimate, ref) - metric(mixture, ref), averaged
  over the two sources.
* PESQ narrow-band (ITU-T P.862) is used because the data is 8 kHz. Estimates
  are RMS-matched to the reference before PESQ (SI-trained models have
  arbitrary output gain; PESQ itself is only partly level-invariant).
* PESQ/STOI run on CPU; `perceptual_metrics` is a top-level function so it can
  be mapped over a process pool.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import torch

EPS = 1e-8


def si_sdr(est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Zero-mean scale-invariant SDR in dB over the last axis."""
    est = est - est.mean(dim=-1, keepdim=True)
    ref = ref - ref.mean(dim=-1, keepdim=True)
    alpha = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + EPS)
    target = alpha * ref
    noise = est - target
    return 10 * torch.log10(target.pow(2).sum(-1) / (noise.pow(2).sum(-1) + EPS) + EPS)


def pit_align(est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Reorder sources of `est` (n_src, T) to best match `ref` (n_src, T) by mean SI-SDR."""
    n_src = ref.shape[0]
    best_perm, best_score = None, -math.inf
    for perm in itertools.permutations(range(n_src)):
        score = si_sdr(est[list(perm)], ref).mean().item()
        if score > best_score:
            best_perm, best_score = perm, score
    return est[list(best_perm)]


def sdr(est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """BSS-eval v4 style SDR (512-tap distortion filter) via torchmetrics."""
    from torchmetrics.functional import signal_distortion_ratio

    return signal_distortion_ratio(est.double(), ref.double(), zero_mean=False)


@torch.no_grad()
def signal_metrics(mix: torch.Tensor, ref: torch.Tensor, est: torch.Tensor) -> tuple[dict[str, float], torch.Tensor]:
    """mix (T,), ref (n_src, T), est (n_src, T) -> SI-SDR/SDR metrics, aligned estimates."""
    est = pit_align(est.float(), ref.float())
    mix_rep = mix.float().unsqueeze(0).expand_as(ref)
    si_est, si_mix = si_sdr(est, ref), si_sdr(mix_rep, ref)
    sd_est, sd_mix = sdr(est, ref), sdr(mix_rep, ref)
    out = {
        "si_sdr": si_est.mean().item(),
        "si_sdri": (si_est - si_mix).mean().item(),
        "sdr": sd_est.mean().item(),
        "sdri": (sd_est - sd_mix).mean().item(),
    }
    return out, est


def _rms_match(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return x * (np.sqrt(np.mean(ref**2) + EPS) / np.sqrt(np.mean(x**2) + EPS))


def _pesq_nb(ref: np.ndarray, deg: np.ndarray, sr: int) -> float:
    from pesq import pesq

    try:
        return float(pesq(sr, ref, deg, "nb"))
    except Exception:  # NoUtterancesError / BufferTooShortError on silent or tiny inputs
        return float("nan")


def perceptual_metrics(job: tuple[np.ndarray, np.ndarray, np.ndarray, int, bool]) -> dict[str, float]:
    """job = (mix (T,), ref (n_src,T), est_aligned (n_src,T), sr, with_mixture_baseline)."""
    from pystoi import stoi

    mix, ref, est, sr, with_mix = job
    res: dict[str, list[float]] = {"pesq_nb": [], "stoi": [], "estoi": []}
    base: dict[str, list[float]] = {"pesq_nb": [], "stoi": [], "estoi": []}
    for r, e in zip(ref, est):
        e = _rms_match(e, r)
        res["pesq_nb"].append(_pesq_nb(r, e, sr))
        res["stoi"].append(float(stoi(r, e, sr, extended=False)))
        res["estoi"].append(float(stoi(r, e, sr, extended=True)))
        if with_mix:
            m = _rms_match(mix, r)
            base["pesq_nb"].append(_pesq_nb(r, m, sr))
            base["stoi"].append(float(stoi(r, m, sr, extended=False)))
            base["estoi"].append(float(stoi(r, m, sr, extended=True)))
    out = {k: float(np.nanmean(v)) if not all(np.isnan(v)) else float("nan") for k, v in res.items()}
    if with_mix:
        for k, v in base.items():
            out[f"mix_{k}"] = float(np.nanmean(v)) if not all(np.isnan(v)) else float("nan")
    return out


def summarize(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Mean / std / count per metric over per-utterance result dicts (NaNs ignored)."""
    keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, (int, float))})
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.asarray([r[k] for r in rows if k in r], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        out[k] = {
            "mean": float(vals.mean()) if vals.size else float("nan"),
            "std": float(vals.std()) if vals.size else float("nan"),
            "n": int(vals.size),
        }
    return out
