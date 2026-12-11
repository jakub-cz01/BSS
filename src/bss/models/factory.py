from __future__ import annotations

import inspect
from typing import Any

import torch
from asteroid.models import ConvTasNet, DPRNNTasNet
from torch import nn


def resolve_model_type(model_cfg: dict[str, Any]) -> str:
    # Accept a few spellings/underscore variants so config files stay readable.
    model_type = str(model_cfg.get("type", "convtasnet")).strip().lower()
    aliases = {
        "convtasnet": "convtasnet",
        "conv_tasnet": "convtasnet",
        "conv-tasnet": "convtasnet",
        "dprnn": "dprnn",
        "dprnntasnet": "dprnn",
        "dprnn-tasnet": "dprnn",
        "sepformer": "sepformer",
        "sepformer_tasnet": "sepformer",
        "sepformer-tasnet": "sepformer",
        "mossformer2": "mossformer2",
        "mossformer_2": "mossformer2",
        "mossformer-2": "mossformer2",
    }
    canonical = aliases.get(model_type)
    if canonical is None:
        supported = "convtasnet, dprnn, sepformer, mossformer2"
        raise ValueError(f"Unsupported model.type='{model_type}'. Supported values: {supported}")
    return canonical


def model_label(config: dict[str, Any]) -> str:
    model_cfg = dict(config["model"])
    model_type = resolve_model_type(model_cfg)
    labels = {
        "convtasnet": "Conv-TasNet",
        "dprnn": "DPRNN-TasNet",
        "sepformer": "SepFormer (SpeechBrain)",
        "mossformer2": "MossFormer2",
    }
    return labels[model_type]


def _pop_model_type(model_cfg: dict[str, Any]) -> dict[str, Any]:
    model_kwargs = dict(model_cfg)
    model_kwargs.pop("type", None)
    return model_kwargs


class _SpeechBrainSepFormerAdapter(nn.Module):
    """Wraps SpeechBrain's SepFormer so its output matches the (batch, n_src, time)
    convention used by Asteroid models and the rest of this codebase."""

    def __init__(self, sepformer: nn.Module) -> None:
        super().__init__()
        self.sepformer = sepformer

    def forward(self, mixture: torch.Tensor) -> torch.Tensor:
        estimates = self.sepformer(mixture)
        if estimates.ndim != 3:
            raise RuntimeError(f"Unexpected SepFormer output shape: {tuple(estimates.shape)}")
        # SpeechBrain returns (batch, time, n_src); transpose to (batch, n_src, time).
        return estimates.permute(0, 2, 1).contiguous()


def _ensure_speechbrain_torchaudio_compat() -> None:
    # Newer torchaudio releases dropped list_audio_backends(); SpeechBrain still
    # calls it at import time, so patch in a harmless shim if it's missing.
    import torchaudio

    if not hasattr(torchaudio, "list_audio_backends"):
        setattr(torchaudio, "list_audio_backends", lambda: ["soundfile"])


def _enable_sdpa_for_speechbrain_mha() -> None:
    """SpeechBrain's MultiheadAttention always calls nn.MultiheadAttention with
    need_weights=True, which materialises every (L x L) attention matrix and
    disables PyTorch's fused SDPA (flash / memory-efficient) kernels. SepFormer
    never uses the returned weights, so request none: the output is the same,
    only activation memory and runtime drop."""
    from speechbrain.nnet import attention as sb_attention

    cls = sb_attention.MultiheadAttention
    if getattr(cls, "_bss_sdpa_patched", False):
        return
    original_forward = cls.forward

    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None,
                return_attn_weights=True, pos_embs=None):
        output = original_forward(
            self, query, key, value, attn_mask=attn_mask, key_padding_mask=key_padding_mask,
            return_attn_weights=False, pos_embs=pos_embs,
        )
        return (output, None) if return_attn_weights else output

    cls.forward = forward
    setattr(cls, "_bss_sdpa_patched", True)


def _build_speechbrain_sepformer(model_kwargs: dict[str, Any]) -> nn.Module:
    _ensure_speechbrain_torchaudio_compat()
    _enable_sdpa_for_speechbrain_mha()

    try:
        from speechbrain.lobes.models.dual_path import SepformerWrapper
    except ImportError as error:
        raise ImportError(
            "SepFormer requires SpeechBrain. Install with: pip install speechbrain>=1.0.0"
        ) from error

    kwargs = dict(model_kwargs)
    kwargs.pop("sample_rate", None)

    # Translate our Asteroid-style config keys (shared with ConvTasNet/DPRNN)
    # into SpeechBrain's SepformerWrapper parameter names.
    if "n_src" in kwargs and "masknet_numspks" not in kwargs:
        kwargs["masknet_numspks"] = kwargs.pop("n_src")
    if "chunk_size" in kwargs and "masknet_chunksize" not in kwargs:
        kwargs["masknet_chunksize"] = kwargs.pop("chunk_size")
    if "n_repeats" in kwargs and "masknet_numlayers" not in kwargs:
        kwargs["masknet_numlayers"] = kwargs.pop("n_repeats")
    if "n_heads" in kwargs:
        heads = kwargs.pop("n_heads")
        kwargs.setdefault("intra_nhead", heads)
        kwargs.setdefault("inter_nhead", heads)
    if "ff_hid" in kwargs:
        d_ffn = kwargs.pop("ff_hid")
        kwargs.setdefault("intra_dffn", d_ffn)
        kwargs.setdefault("inter_dffn", d_ffn)
    if "norm_type" in kwargs and "masknet_norm" not in kwargs:
        kwargs["masknet_norm"] = str(kwargs.pop("norm_type")).lower()
    if "kernel_size" in kwargs and "encoder_kernel_size" not in kwargs:
        kwargs["encoder_kernel_size"] = kwargs.pop("kernel_size")
    if "n_filters" in kwargs and "encoder_out_nchannels" not in kwargs:
        kwargs["encoder_out_nchannels"] = kwargs.pop("n_filters")

    valid_params = set(inspect.signature(SepformerWrapper).parameters.keys())
    kwargs = {key: value for key, value in kwargs.items() if key in valid_params}

    sepformer = SepformerWrapper(**kwargs)
    return _SpeechBrainSepFormerAdapter(sepformer)


def build_model(config: dict[str, Any]) -> nn.Module:
    # Single entry point used by training, evaluation and inference scripts so
    # all three stay in sync when a new architecture is added.
    model_cfg = dict(config["model"])
    model_type = resolve_model_type(model_cfg)
    model_kwargs = _pop_model_type(model_cfg)

    if model_type == "convtasnet":
        return ConvTasNet(**model_kwargs)
    if model_type == "dprnn":
        return DPRNNTasNet(**model_kwargs)
    if model_type == "mossformer2":
        from .mossformer2 import MossFormer2Separator

        return MossFormer2Separator(**model_kwargs)
    return _build_speechbrain_sepformer(model_kwargs)
