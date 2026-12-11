"""Data / metric sanity tests for the v2 pipeline (need D:/Datasets + cache_8k)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bss.config import load_config  # noqa: E402
from bss.paths import resolve  # noqa: E402
from bss.data.dynamic_mix import DynamicMixConfig, DynamicMixDataset, EpochIndexSampler  # noqa: E402
from bss.data.libri2mix_eval import Libri2MixEval  # noqa: E402
from bss.metrics import perceptual_metrics, pit_align, si_sdr  # noqa: E402
from bss.train.trainer import metadata_csv  # noqa: E402

CFG = load_config(ROOT / "configs/v2/convtasnet_noisy.yaml")
DATA = CFG["data"]


def _ds(variant: str) -> DynamicMixDataset:
    return DynamicMixDataset(DynamicMixConfig(
        speech_index=DATA["speech_index"], noise_index=DATA["noise_index"], variant=variant,
        sample_rate=DATA["sample_rate"], segment_seconds=DATA["segment_seconds"], epoch_size=100, seed=42,
        snr_db_min=DATA["snr_db_min"], snr_db_max=DATA["snr_db_max"],
    ))


def _db(x: np.ndarray) -> float:
    return 10 * np.log10(np.mean(x.astype(np.float64) ** 2) + 1e-12)


@pytest.mark.parametrize("variant", ["clean", "noisy"])
def test_shapes_determinism_and_mixture_consistency(variant):
    ds = _ds(variant)
    mix, src = ds[7]
    assert mix.shape == (32000,) and src.shape == (2, 32000)
    mix2, src2 = ds[7]
    assert torch.equal(mix, mix2) and torch.equal(src, src2)
    assert not torch.equal(ds[8][0], mix)
    residual = (mix - src.sum(0)).numpy()
    if variant == "clean":
        assert np.abs(residual).max() < 1e-5
    else:
        assert _db(residual) > -80  # noise present
    assert mix.abs().max() <= 0.99 + 1e-6 and src.abs().max() <= 0.99 + 1e-6


def test_noisy_snr_and_gain_ranges():
    ds = _ds("noisy")
    snrs, rel = [], []
    for i in range(60):
        mix, src = ds[i]
        speech = src.sum(0).numpy()
        noise = mix.numpy() - speech
        snrs.append(_db(speech) - _db(noise))
        rel.append(_db(src[0].numpy()) - _db(src[1].numpy()))
    assert -5.01 <= min(snrs) and max(snrs) <= 10.01
    assert max(abs(r) for r in rel) <= 12.01
    assert np.std(rel) > 2.0  # per-speaker gains really vary


def test_clean_relative_level():
    ds = _ds("clean")
    rel = [_db(s[0].numpy()) - _db(s[1].numpy()) for s in (ds[i][1] for i in range(40))]
    assert max(abs(r) for r in rel) <= 2.51


def test_two_distinct_speakers():
    ds = _ds("clean")
    for i in range(50):
        rng = np.random.default_rng([42, i])
        u1 = int(rng.integers(0, len(ds.utts)))
        # replicate the speaker draw
        spk1 = ds.utt_speaker[u1]
        spk2 = int(rng.integers(0, len(ds.speakers) - 1))
        spk2 += spk2 >= spk1
        assert spk1 != spk2


def test_sampler_epochs_and_resume():
    s = EpochIndexSampler(10)
    s.set_epoch(3)
    assert list(s) == list(range(30, 40))
    s.set_epoch(3, start=4)
    assert list(s) == list(range(34, 40)) and len(s) == 6


def test_no_speaker_overlap_between_train_and_eval():
    with open(resolve(DATA["speech_index"]), newline="", encoding="utf-8") as fh:
        train_spk = {r["speaker"] for r in csv.DictReader(fh)}
    for split in ("dev", "test"):
        for cond in ("clean", "noisy"):
            ds = Libri2MixEval(metadata_csv(DATA, split, cond))
            assert len(ds) == 3000
            spk = {u.split("-")[0] for r in ds.rows for u in r["mixture_ID"].split("_")}
            assert not (spk & train_spk), f"{split}/{cond} shares speakers with training"


def test_eval_dataset_alignment():
    ds = Libri2MixEval(metadata_csv(DATA, "dev", "clean"), max_items=3)
    for i in range(3):
        mix, src, _ = ds[i]
        assert (mix - src.sum(0)).abs().max() < 1e-3  # mix_clean = s1 + s2


def test_metric_sanity():
    ds = Libri2MixEval(metadata_csv(DATA, "dev", "noisy"), max_items=2)
    mix, src, _ = ds[0]
    ref = src.numpy().astype(np.float64)
    perfect = perceptual_metrics((mix.numpy().astype(np.float64), ref, ref.copy(), 8000, True))
    assert perfect["pesq_nb"] > 4.4 and perfect["stoi"] > 0.999 and perfect["estoi"] > 0.999
    assert perfect["mix_pesq_nb"] < 3.0 and perfect["mix_stoi"] < 0.95
    assert si_sdr(src, src).min() > 60
    swapped = src.flip(0) * 0.3
    aligned = pit_align(swapped, src)
    assert torch.allclose(aligned, src * 0.3)
