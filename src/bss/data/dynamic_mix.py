"""On-the-fly two-speaker mixture generation from LibriSpeech (+ WHAM! noise).

Every training example draws two utterances of *different* speakers at random,
so the model sees new speaker pairings, offsets and gains each epoch (dynamic
mixing), which is the main lever for generalisation on a 100 h corpus.

Randomness is a pure function of (seed, global index). The sampler below hands
out `epoch * epoch_size + i`, so runs are reproducible, resumable mid-epoch and
safe with persistent dataloader workers.

Variants
--------
clean : s1, s2 RMS-normalised, relative level U(-rel, +rel) dB, no noise
        (classic Libri2Mix `sep_clean` conditions).
noisy : independent per-speaker gain U(gain_min, gain_max) dB + a random
        WHAM! noise excerpt at SNR U(snr_min, snr_max) dB w.r.t. the speech sum
        (simulated real-world conditions).

In both variants the whole example (mixture + targets [+ noise]) is scaled by
one common factor to a random loudness and, if needed, by one common factor to
avoid clipping, so `mixture == s1 + s2 (+ noise)` holds exactly.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, Sampler

from ..paths import resolve

EPS = 1e-8


@dataclass
class DynamicMixConfig:
    speech_index: str
    noise_index: str | None
    variant: str = "clean"  # "clean" | "noisy"
    sample_rate: int = 8000
    segment_seconds: float = 4.0
    epoch_size: int = 13900
    seed: int = 42
    min_utterance_seconds: float = 1.0
    clean_rel_level_db: float = 2.5
    noisy_gain_db_min: float = -6.0
    noisy_gain_db_max: float = 6.0
    snr_db_min: float = -5.0
    snr_db_max: float = 10.0
    target_dbfs_min: float = -30.0
    target_dbfs_max: float = -18.0
    peak_limit: float = 0.99


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + EPS))


def _read_crop(path: str, frames: int, seg: int, rng: np.random.Generator, channel: int | None = None) -> np.ndarray:
    """Random `seg`-sample excerpt. Shorter files are zero-padded at a random
    offset (no looping, so targets never contain artificial repeats)."""
    if frames >= seg:
        start = int(rng.integers(0, frames - seg + 1))
        audio, _ = sf.read(path, start=start, stop=start + seg, dtype="float32", always_2d=True)
    else:
        audio, _ = sf.read(path, dtype="float32", always_2d=True)
    audio = audio[:, channel] if channel is not None else audio.mean(axis=1)
    if audio.shape[0] < seg:
        out = np.zeros(seg, dtype=np.float32)
        offset = int(rng.integers(0, seg - audio.shape[0] + 1))
        out[offset : offset + audio.shape[0]] = audio
        audio = out
    return audio.astype(np.float32, copy=False)


def _read_noise(path: str, frames: int, channels: int, seg: int, rng: np.random.Generator) -> np.ndarray:
    """Random-channel noise excerpt of length `seg`. Noise is (quasi-)stationary,
    so short files are tiled with random offsets instead of zero-padded."""
    channel = int(rng.integers(0, channels))
    if frames >= seg:
        return _read_crop(path, frames, seg, rng, channel)
    audio, _ = sf.read(path, dtype="float32", always_2d=True)
    audio = audio[:, channel]
    reps = int(np.ceil(seg / audio.shape[0])) + 1
    tiled = np.tile(audio, reps)
    start = int(rng.integers(0, tiled.shape[0] - seg + 1))
    return tiled[start : start + seg].astype(np.float32, copy=False)


class DynamicMixDataset(Dataset):
    def __init__(self, cfg: DynamicMixConfig) -> None:
        if cfg.variant not in ("clean", "noisy"):
            raise ValueError(f"variant must be 'clean' or 'noisy', got {cfg.variant!r}")
        if cfg.variant == "noisy" and not cfg.noise_index:
            raise ValueError("noisy variant requires noise_index")
        self.cfg = cfg
        self.seg = int(round(cfg.segment_seconds * cfg.sample_rate))
        min_frames = int(cfg.min_utterance_seconds * cfg.sample_rate)

        self.utts: list[tuple[str, str, int]] = []
        with open(resolve(cfg.speech_index), newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                frames = int(row["frames"])
                if frames >= min_frames:
                    self.utts.append((resolve(row["path"]), row["speaker"], frames))
        if not self.utts:
            raise RuntimeError(f"No utterances in {cfg.speech_index}")
        by_speaker: dict[str, list[int]] = defaultdict(list)
        for i, (_, spk, _) in enumerate(self.utts):
            by_speaker[spk].append(i)
        self.speakers = sorted(by_speaker)
        self.by_speaker = {spk: np.asarray(idx) for spk, idx in by_speaker.items()}
        self.utt_speaker = np.asarray([self.speakers.index(spk) for _, spk, _ in self.utts])

        self.noises: list[tuple[str, int, int]] = []
        if cfg.variant == "noisy":
            with open(resolve(cfg.noise_index), newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    self.noises.append((resolve(row["path"]), int(row["frames"]), int(row["channels"])))

    def __len__(self) -> int:
        return self.cfg.epoch_size

    def _speech(self, utt_idx: int, rng: np.random.Generator) -> np.ndarray:
        path, _, frames = self.utts[utt_idx]
        crop = _read_crop(path, frames, self.seg, rng)
        # Avoid near-silent crops (rare: long pauses); retry a couple of times.
        for _ in range(3):
            if _rms(crop) > 1e-3:
                break
            crop = _read_crop(path, frames, self.seg, rng)
        return crop

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        rng = np.random.default_rng([cfg.seed, int(index)])

        u1 = int(rng.integers(0, len(self.utts)))
        spk1 = self.utt_speaker[u1]
        spk2 = int(rng.integers(0, len(self.speakers) - 1))
        if spk2 >= spk1:
            spk2 += 1
        u2 = int(rng.choice(self.by_speaker[self.speakers[spk2]]))

        sources = np.stack([self._speech(u1, rng), self._speech(u2, rng)])
        sources /= np.sqrt(np.mean(np.square(sources), axis=1, keepdims=True) + EPS)

        if cfg.variant == "clean":
            rel = rng.uniform(-cfg.clean_rel_level_db, cfg.clean_rel_level_db)
            gains_db = np.array([rel / 2.0, -rel / 2.0])
        else:
            gains_db = rng.uniform(cfg.noisy_gain_db_min, cfg.noisy_gain_db_max, size=2)
        sources *= (10.0 ** (gains_db / 20.0))[:, None]
        mixture = sources.sum(axis=0)

        if cfg.variant == "noisy":
            n_path, n_frames, n_ch = self.noises[int(rng.integers(0, len(self.noises)))]
            noise = _read_noise(n_path, n_frames, n_ch, self.seg, rng)
            snr_db = rng.uniform(cfg.snr_db_min, cfg.snr_db_max)
            noise *= _rms(mixture) / (_rms(noise) * 10.0 ** (snr_db / 20.0))
            mixture = mixture + noise

        target_dbfs = rng.uniform(cfg.target_dbfs_min, cfg.target_dbfs_max)
        scale = 10.0 ** (target_dbfs / 20.0) / _rms(mixture)
        peak = max(np.abs(mixture).max(), np.abs(sources).max()) * scale
        if peak > cfg.peak_limit:
            scale *= cfg.peak_limit / peak
        mixture = (mixture * scale).astype(np.float32)
        sources = (sources * scale).astype(np.float32)
        return torch.from_numpy(mixture), torch.from_numpy(sources)


class EpochIndexSampler(Sampler[int]):
    """Yields global indices `epoch * epoch_size + i` for i in [start, epoch_size).

    The dataset derives all randomness from the index, so each epoch is a fresh,
    reproducible draw, and training can resume from any step of an epoch."""

    def __init__(self, epoch_size: int) -> None:
        self.epoch_size = epoch_size
        self.epoch = 0
        self.start = 0

    def set_epoch(self, epoch: int, start: int = 0) -> None:
        self.epoch = epoch
        self.start = start

    def __iter__(self):
        base = self.epoch * self.epoch_size
        return iter(range(base + self.start, base + self.epoch_size))

    def __len__(self) -> int:
        return self.epoch_size - self.start
