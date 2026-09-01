from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Optional

import pandas as pd
import soundfile as sf
import torch
import torchaudio.functional as F
from torch.utils.data import Dataset


def _load_audio(path: str) -> tuple[torch.Tensor, int]:
    waveform, sample_rate = sf.read(path, always_2d=False)
    tensor = torch.tensor(waveform, dtype=torch.float32)
    if tensor.ndim == 2:
        tensor = tensor.mean(dim=1)
    return tensor, sample_rate


def _resample_if_needed(waveform: torch.Tensor, source_sr: int, target_sr: int) -> torch.Tensor:
    if source_sr == target_sr:
        return waveform
    return F.resample(waveform.unsqueeze(0), source_sr, target_sr).squeeze(0)


def _match_length(waveform: torch.Tensor, target_length: int) -> torch.Tensor:
    # Longer than needed: take a random crop (acts as data augmentation during training).
    # Shorter than needed: loop-tile the signal so every batch item has equal length.
    length = waveform.shape[-1]
    if length == target_length:
        return waveform
    if length > target_length:
        start = random.randint(0, length - target_length)
        return waveform[start : start + target_length]
    repeat = math.ceil(target_length / max(length, 1))
    tiled = waveform.repeat(repeat)
    return tiled[:target_length]


def _rms(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt(torch.mean(x**2) + eps)


def _apply_gain_db(x: torch.Tensor, gain_db: float) -> torch.Tensor:
    return x * (10 ** (gain_db / 20.0))


def _normalize_dbfs(x: torch.Tensor, target_dbfs: float, eps: float = 1e-8) -> torch.Tensor:
    current = 20.0 * torch.log10(_rms(x, eps))
    gain_db = target_dbfs - current
    return _apply_gain_db(x, float(gain_db))


def _compute_gain_to_target_dbfs(x: torch.Tensor, target_dbfs: float, eps: float = 1e-8) -> float:
    # Returns a linear gain factor (not dB) so the caller can apply the *same*
    # scale to the mixture and both sources, keeping the target consistent.
    current = 20.0 * torch.log10(_rms(x, eps))
    gain_db = target_dbfs - current
    return float(10 ** (float(gain_db) / 20.0))


def _safe_clip_rescale(x: torch.Tensor, max_abs: float = 0.95) -> torch.Tensor:
    # Guards against int16/float clipping after random gain/SNR augmentation.
    peak = x.abs().max()
    if peak > max_abs:
        x = x * (max_abs / peak)
    return x


class Libri2MixDynamicNoisyDataset(Dataset):
    """
    Training dataset that re-mixes Libri2Mix sources on the fly with randomized
    gain, SNR and loudness, so the model never sees the exact same mixture twice.
    """

    def __init__(
        self,
        manifest_path: str,
        sample_rate: int,
        segment_seconds: float,
        snr_db_min: float,
        snr_db_max: float,
        source_gain_db_min: float,
        source_gain_db_max: float,
        target_dbfs_min: float,
        target_dbfs_max: float,
        use_manifest_noise: bool = True,
        extra_noise_dir: Optional[str] = None,
        musan_noise_dir: Optional[str] = None,
        musan_mix_probability: float = 0.0,
        musan_num_noises_min: int = 1,
        musan_num_noises_max: int = 2,
        training: bool = True,
    ) -> None:
        self.df = pd.read_csv(manifest_path)
        self.sample_rate = sample_rate
        self.segment_samples = int(segment_seconds * sample_rate)
        self.snr_db_min = snr_db_min
        self.snr_db_max = snr_db_max
        self.source_gain_db_min = source_gain_db_min
        self.source_gain_db_max = source_gain_db_max
        self.target_dbfs_min = target_dbfs_min
        self.target_dbfs_max = target_dbfs_max
        self.use_manifest_noise = use_manifest_noise
        self.training = training
        self.musan_mix_probability = musan_mix_probability
        self.musan_num_noises_min = max(1, musan_num_noises_min)
        self.musan_num_noises_max = max(self.musan_num_noises_min, musan_num_noises_max)

        self.extra_noise_files: list[str] = []
        if extra_noise_dir:
            noise_root = Path(extra_noise_dir)
            self.extra_noise_files = [str(p) for p in noise_root.rglob("*.wav")]

        self.musan_noise_files: list[str] = []
        if musan_noise_dir:
            musan_root = Path(musan_noise_dir)
            self.musan_noise_files = [str(p) for p in musan_root.rglob("*.wav")]

    def __len__(self) -> int:
        return len(self.df)

    def _random_gain(self) -> float:
        if not self.training:
            return 0.0
        return random.uniform(self.source_gain_db_min, self.source_gain_db_max)

    def _target_dbfs(self) -> float:
        if not self.training:
            return (self.target_dbfs_min + self.target_dbfs_max) / 2.0
        return random.uniform(self.target_dbfs_min, self.target_dbfs_max)

    def _target_snr(self) -> float:
        if not self.training:
            return (self.snr_db_min + self.snr_db_max) / 2.0
        return random.uniform(self.snr_db_min, self.snr_db_max)

    def _choose_extra_noise(self) -> Optional[torch.Tensor]:
        if not self.extra_noise_files:
            return None
        chosen = random.choice(self.extra_noise_files)
        noise, sr = _load_audio(chosen)
        noise = _resample_if_needed(noise, sr, self.sample_rate)
        return noise

    def _choose_musan_noises(self) -> list[torch.Tensor]:
        if not self.musan_noise_files:
            return []
        if self.training and random.random() > self.musan_mix_probability:
            return []

        n_noises = random.randint(self.musan_num_noises_min, self.musan_num_noises_max)
        chosen_files = random.choices(self.musan_noise_files, k=n_noises)

        chosen_noises: list[torch.Tensor] = []
        for file_path in chosen_files:
            noise, sr = _load_audio(file_path)
            noise = _resample_if_needed(noise, sr, self.sample_rate)
            noise = _match_length(noise, self.segment_samples)
            local_gain_db = random.uniform(-6.0, 3.0) if self.training else 0.0
            noise = _apply_gain_db(noise, local_gain_db)
            chosen_noises.append(noise)
        return chosen_noises

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[index]

        s1, sr1 = _load_audio(row["s1_path"])
        s2, sr2 = _load_audio(row["s2_path"])
        s1 = _resample_if_needed(s1, sr1, self.sample_rate)
        s2 = _resample_if_needed(s2, sr2, self.sample_rate)

        s1 = _match_length(s1, self.segment_samples)
        s2 = _match_length(s2, self.segment_samples)

        # Randomize the relative loudness of the two speakers before mixing.
        s1 = _apply_gain_db(s1, self._random_gain())
        s2 = _apply_gain_db(s2, self._random_gain())
        speech_mix = s1 + s2

        # Noise can come from three independent sources; all get summed and then
        # rescaled together to hit the sampled target SNR.
        noise_components: list[torch.Tensor] = []
        if self.use_manifest_noise and "noise_path" in self.df.columns and isinstance(row["noise_path"], str) and row["noise_path"]:
            noise, noise_sr = _load_audio(row["noise_path"])
            noise = _resample_if_needed(noise, noise_sr, self.sample_rate)
            noise = _match_length(noise, self.segment_samples)
            noise_components.append(noise)

        extra_noise = self._choose_extra_noise()
        if extra_noise is not None:
            extra_noise = _match_length(extra_noise, self.segment_samples)
            noise_components.append(extra_noise)

        musan_noises = self._choose_musan_noises()
        noise_components.extend(musan_noises)

        if noise_components:
            noise_sum = torch.stack(noise_components, dim=0).sum(dim=0)
            target_snr_db = self._target_snr()
            speech_rms = _rms(speech_mix)
            noise_rms = _rms(noise_sum)
            wanted_noise_rms = speech_rms / (10 ** (target_snr_db / 20.0))
            noise_scale = wanted_noise_rms / noise_rms
            noise_sum = noise_sum * noise_scale
        else:
            noise_sum = torch.zeros_like(speech_mix)

        mixture = speech_mix + noise_sum
        target_dbfs = self._target_dbfs()
        # Apply one shared gain to mixture and both clean sources: the training
        # target (clean speech) must stay perfectly consistent with the input.
        gain = _compute_gain_to_target_dbfs(mixture, target_dbfs)
        mixture = mixture * gain
        sources = torch.stack([s1 * gain, s2 * gain], dim=0)

        mixture = _safe_clip_rescale(mixture)
        sources = _safe_clip_rescale(sources)

        return mixture, sources


class Libri2MixEvalDataset(Dataset):
    """Deterministic dataset (no augmentation) used for validation, test and inference."""

    def __init__(self, manifest_path: str, sample_rate: int) -> None:
        self.df = pd.read_csv(manifest_path)
        self.sample_rate = sample_rate

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[index]

        # Prefer the pre-rendered mixture file when the manifest provides one;
        # otherwise fall back to summing the clean sources (e.g. "_clean" manifests).
        if "mix_path" in self.df.columns and isinstance(row["mix_path"], str):
            mixture, mix_sr = _load_audio(row["mix_path"])
            mixture = _resample_if_needed(mixture, mix_sr, self.sample_rate)
        else:
            s1_tmp, sr1_tmp = _load_audio(row["s1_path"])
            s2_tmp, sr2_tmp = _load_audio(row["s2_path"])
            s1_tmp = _resample_if_needed(s1_tmp, sr1_tmp, self.sample_rate)
            s2_tmp = _resample_if_needed(s2_tmp, sr2_tmp, self.sample_rate)
            min_len = min(s1_tmp.shape[-1], s2_tmp.shape[-1])
            mixture = s1_tmp[:min_len] + s2_tmp[:min_len]

        s1, sr1 = _load_audio(row["s1_path"])
        s2, sr2 = _load_audio(row["s2_path"])
        s1 = _resample_if_needed(s1, sr1, self.sample_rate)
        s2 = _resample_if_needed(s2, sr2, self.sample_rate)

        min_len = min(mixture.shape[-1], s1.shape[-1], s2.shape[-1])
        mixture = mixture[:min_len]
        sources = torch.stack([s1[:min_len], s2[:min_len]], dim=0)

        mixture = _safe_clip_rescale(mixture)
        sources = _safe_clip_rescale(sources)
        return mixture, sources
