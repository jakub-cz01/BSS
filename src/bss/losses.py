"""Training objective shared by all models: utterance-level PIT with negative
zero-mean SI-SDR (asteroid's `pairwise_neg_sisdr`), computed in fp32."""

from __future__ import annotations

import torch
from asteroid.losses import PITLossWrapper, pairwise_neg_sisdr


def build_pit_loss() -> PITLossWrapper:
    return PITLossWrapper(pairwise_neg_sisdr, pit_from="pw_mtx")


def pit_neg_sisdr(loss_fn: PITLossWrapper, est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """est, ref: (B, n_src, T). Lengths are matched defensively (some decoders
    return a few samples more/less than the input)."""
    t = min(est.shape[-1], ref.shape[-1])
    return loss_fn(est[..., :t].float(), ref[..., :t].float())
