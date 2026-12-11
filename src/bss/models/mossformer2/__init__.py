"""MossFormer2 speech separation (vendored from ClearerVoice-Studio, Apache-2.0; see NOTICE)."""

from __future__ import annotations

import torch
from torch import nn

from .mossformer2 import MossFormer


class MossFormer2Separator(nn.Module):
    """Adapter exposing MossFormer2 with the (batch, time) -> (batch, n_src, time) convention.

    Parameter names follow the official ClearerVoice training configs
    (`MossFormer2_SS_8K.yaml`: kernel 16, embedding 512, sequence dim 512, 24 layers).
    """

    def __init__(
        self,
        n_src: int = 2,
        encoder_kernel_size: int = 16,
        encoder_embedding_dim: int = 512,
        mossformer_sequence_dim: int = 512,
        num_mossformer_layer: int = 24,
        sample_rate: int | None = None,
    ) -> None:
        super().__init__()
        self.n_src = n_src
        self.sample_rate = sample_rate
        self.model = MossFormer(
            in_channels=encoder_embedding_dim,
            out_channels=mossformer_sequence_dim,
            num_blocks=num_mossformer_layer,
            kernel_size=encoder_kernel_size,
            norm="ln",
            num_spks=n_src,
            skip_around_intra=True,
            use_global_pos_enc=True,
            max_length=20000,
        )

    def forward(self, mixture: torch.Tensor) -> torch.Tensor:
        if mixture.ndim == 3:
            mixture = mixture.squeeze(1)
        outputs = self.model(mixture)
        return torch.stack(outputs, dim=1)


__all__ = ["MossFormer2Separator"]
