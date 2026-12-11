# Two-Speaker Speech Separation on Libri2Mix (Conv-TasNet / DPRNN / SepFormer / MossFormer2)

This repository contains a complete, self-contained pipeline for training and
evaluating _blind speech separation_ (BSS) models in a two-speaker, noisy
background setting (`Libri2Mix + WHAM`, `sep_noisy` variant). The project was
built around a single consumer-grade GPU (developed and tested on an
`RTX 3060 Ti 8GB`), hence the emphasis on configurable VRAM usage (mixed
precision, gradient accumulation, cache trimming) and the ability to safely
pause and resume training.

Supported separator architectures (selected via `model.type` in the config):

| `model.type` | Implementation                                        | Notes                                        |
| ------------ | ----------------------------------------------------- | -------------------------------------------- |
| `convtasnet` | `asteroid.models.ConvTasNet`                          | lightest, fastest to train, solid baseline   |
| `dprnn`      | `asteroid.models.DPRNNTasNet`                         | dual-path RNN, better quality at higher cost |
| `sepformer`  | `speechbrain.lobes.models.dual_path.SepformerWrapper` | dual-path transformer (SDPA attention patch) |
| `mossformer2`| `src/bss/models/mossformer2` (vendored, Apache-2.0)   | MossFormer2 from ClearerVoice-Studio         |

All models share the same data pipeline, the same loss function
(permutation-invariant SI-SDR) and the same training/evaluation/inference
scripts — switching architecture is just a matter of swapping the config file.

> **v2 experiments (current).** `configs/v2/` defines 8 runs — the 4 models ×
> {`clean`, `noisy`} — with identical hyperparameters and model sizes tuned so
> that every model uses the same peak VRAM (~5.7 GB) at batch size 4. See
> [section 4](#4-v2-experiment-design) for the design and
> [section 5](#5-training) for how to run it. The older runs in
> `exp/{convtasnet*,dprnn,sepformer}` come from the previous (v1) trainer;
> their configs are kept for reference in `configs/legacy/` and are not
> compatible with the current trainer.

## Table of contents

1. [Repository layout](#1-repository-layout)
2. [Environment setup](#2-environment-setup)
3. [Data preparation (Libri2Mix + WHAM)](#3-data-preparation-libri2mix--wham)
4. [v2 experiment design](#4-v2-experiment-design)
5. [Training](#5-training)
6. [Evaluation (SI-SDRi, SDRi, PESQ, STOI)](#6-evaluation-si-sdri-sdri-pesq-stoi)
7. [Inference on a single file](#7-inference-on-a-single-file)
8. [Visualization: spectrograms and waveforms](#8-visualization-spectrograms-and-waveforms)
9. [Troubleshooting](#9-troubleshooting)
10. [Possible extensions](#10-possible-extensions)

## 1) Repository layout

```text
configs/v2/         v2 experiment configs (base.yaml + 8 runs) and the VRAM profile
configs/legacy/     v1 configs (reference only)
data/manifests/     locally generated CSV manifests (not tracked by git)
exp/                checkpoints, metrics and plots from training (partially tracked, see .gitignore)
external/LibriMix/  official Libri2Mix generation tool (cloned separately)
scripts/            CLI entry points: train / evaluate / infer / visualizations
src/bss/
  data/             dynamic LibriSpeech+WHAM mixing (training), Libri2Mix eval reader
  models/           shared model builder (Conv-TasNet, DPRNN, SepFormer, MossFormer2)
  train/            training loop, validation, PESQ/STOI tracking, checkpointing
  metrics.py        SI-SDR(i), SDR(i), PESQ-NB, STOI, ESTOI
  inference.py      separation (with chunking for long files) + metric loops
tests/              data / metric sanity tests (pytest)
  viz/              spectrograms and waveforms for qualitative evaluation
```

Library code lives under `src/bss` (a _src_ layout), while every runnable
script lives in `scripts/` — this way `import bss...` behaves identically in
scripts, notebooks and the editor (see `python.analysis.extraPaths` in
`.vscode/settings.json`).

`exp/` is tracked in git, but only the curated, review-worthy artifacts:
`best.pt` checkpoints, `metrics.json`, training plots and generated
inference/visualization outputs. Resume-only `last.pt` checkpoints, old manual
backups and throwaway smoke-test runs are excluded — see the comments in
`.gitignore` for the exact rules and the size reasoning behind them (GitHub
rejects any single file over 100 MB).

## 2) Environment setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

The project was developed on Windows + PowerShell, but nothing in the
training/evaluation code itself is platform-specific beyond the dataset
generation step (see section 3), so running it on Linux only requires a
`torch`/`torchaudio` build matching your CUDA driver.

## 3) Data preparation (Libri2Mix + WHAM)

The pipeline assumes the `sep_noisy` variant: two LibriSpeech speakers mixed
together with WHAM noise. The dataset is generated with the official
[LibriMix](https://github.com/JorisCos/LibriMix) tool, cloned into
`external/LibriMix` (that directory is intentionally excluded from version
control — see `.gitignore`).

```powershell
git clone https://github.com/JorisCos/LibriMix external/LibriMix
```

### Standard route (Linux/macOS, official bash script)

```bash
cd external/LibriMix
bash generate_librimix.sh storage_dir
```

### Windows route

`generate_librimix.sh` relies on Unix tooling, so on Windows it's more
convenient to use `scripts/generate_librimix_windows.py`, which downloads
LibriSpeech + WHAM and calls the same Python scripts from
`external/LibriMix/scripts` without going through bash:

```powershell
python scripts/generate_librimix_windows.py `
  --storage_dir D:/Datasets `
  --librimix_repo external/LibriMix `
  --n_src 2
```

Either route produces a directory structured like:

```text
<LIBRI2MIX_ROOT>/wav8k/min/metadata/
  mixture_train-100_mix_both.csv
  mixture_dev_mix_both.csv
  mixture_test_mix_both.csv
```

### Project manifests

The official LibriMix metadata uses a slightly different column schema than
this project expects, so `scripts/prepare_librimix.py` normalizes it into a
common format (`mix_path, s1_path, s2_path, noise_path`):

```powershell
python scripts/prepare_librimix.py `
  --librimix_root D:/Datasets/Libri2Mix `
  --sample_rate wav8k `
  --subset min `
  --mix_type mix_both `
  --train_split train-100 `
  --output_dir data/manifests
```

This produces `data/manifests/{train,val,test}.csv`, which the `data.*_manifest`
config sections point to. The manifests contain absolute, local-disk paths to
audio files, so they are not version-controlled — anyone cloning the
repository regenerates them locally.

### Extra noise (optional)

`scripts/build_noises_index.py` indexes any directory of `.wav` files (e.g. the
MUSAN corpus) into a CSV that the training dataset can mix in on top of the
WHAM noise already present in the manifest (see `data.musan_noise_dir` /
`data.musan_mix_probability` in the config).

```powershell
python scripts/build_noises_index.py --noise_dir D:/Datasets/musan/noise --output_csv data/noise_index.csv
```

## 4) v2 experiment design

**Runs.** `configs/v2/{convtasnet,dprnn,sepformer,mossformer2}_{clean,noisy}.yaml`,
each inheriting `configs/v2/base.yaml` (`base:` key, deep-merged).

**Training data: dynamic mixing.** Every example pairs two random utterances of
*different* LibriSpeech `train-clean-100` speakers (251 speakers, disjoint from
dev/test), random 4 s excerpts; a fresh draw every epoch (13 900 examples per
epoch = size of Libri2Mix train-100). Randomness is a pure function of
`(seed, epoch, index)`, so runs are reproducible and resumable mid-epoch.

| variant | speakers | noise | 
|---|---|---|
| `clean` | equal RMS, relative level U(−2.5, 2.5) dB | none (classic `sep_clean`) |
| `noisy` | independent gain per speaker U(−6, 6) dB | random WHAM! `tr` excerpt (random channel), SNR U(−5, 10) dB vs. speech sum |

Both: random mixture loudness −30…−18 dBFS; one common scale for mixture and
targets (anti-clipping), so `mix == s1 + s2 (+ noise)` holds exactly. Targets
are the clean speakers (the noisy variant learns separation + denoising).

**Validation / test.** Pre-rendered Libri2Mix 8k-min from
`D:/Datasets/Libri2Mix_clean_20260319` — `mix_clean` for clean runs,
`mix_both` (WHAM noise) for noisy runs — full-length utterances, batch 1.

**Shared hyperparameters** (identical for all 8 runs): batch 4, segment 4 s @
8 kHz, AdamW (lr 2.5e-4, wd 0.01), linear warmup 2000 steps + cosine decay to
1e-6 over 150 epochs, grad-clip 5, bf16 autocast, PIT negative SI-SDR loss
(zero-mean), seed 42, no early stopping.

**Equal VRAM budget.** `scripts/profile_vram.py` measured peak reserved VRAM
of candidate sizes (real training steps, batch 4 × 4 s, bf16; grid in
`configs/v2/vram_grid.yaml`, results in `configs/v2/vram_profile.json`). The
selected sizes all land at ~5.7 GB (±2 %); with the CUDA context and the
desktop the 8 GB card is not exceeded, and `training.memory_cap_gb: 7.0` caps
the allocator so nothing can spill into shared system RAM.

| model | size | params | peak VRAM |
|---|---|---|---|
| Conv-TasNet | N=512, L=16, B=160, H=640, X=8, R=3 | 7.8 M | 5.80 GB |
| DPRNN | N=64, L=8, hidden 128 BiLSTM, chunk 100, 8 blocks | 4.8 M | 5.72 GB |
| SepFormer | N=192, L=16, 2 × (4 intra + 4 inter) layers, 6 heads, d_ffn 768 | 7.3 M | 5.61 GB |
| MossFormer2 | N=256, L=16, 8 MossFormer2 layers | 7.5 M | 5.63 GB |

Paper-size SepFormer (256-d, 2×(8+8)) and MossFormer2 (512-d, 24 layers) do not
fit 8 GB at this batch/segment size, hence the reduced widths/depths.

SpeechBrain's attention wrapper always asks PyTorch for the attention weights,
which disables fused SDPA kernels; `factory.py` patches it to request none
(identical outputs, ~2× less activation memory).

## 5) Training

One-off preparation (8 kHz cache for fast random-access reads, ~2 min):

```powershell
python scripts/cache_8k.py        # -> D:/Datasets/cache_8k/{librispeech_train-clean-100,wham_tr}(.csv)
python -m pytest -q tests         # data / metric sanity checks
```

All 8 runs, sequentially, followed by test evaluation and a summary:

```powershell
python scripts/run_all.py                 # resumable; finished steps are skipped
python scripts/run_all.py --smoke         # 2-epoch pipeline check -> exp/v2/smoke/
python scripts/train.py --config configs/v2/sepformer_noisy.yaml --resume   # single run
```

**Several runs on one large GPU:** `--parallel N` trains N runs at once,
each in its own process with the same per-run memory cap (`memory_cap_gb`),
so results do not depend on N (only wall-clock timings do). Each run logs to
`exp/v2/<run>/run.log`. Lower the CPU workers per run so they fit the machine:

```bash
python scripts/run_all.py --parallel 4 --set training.num_workers=2 training.metric_workers=3 --eval_workers 3
python scripts/profile_vram.py --concurrent 4     # measured throughput gain vs. sequential on this GPU
```

`--set` accepts only runtime keys (workers, memory cap), never hyperparameters.
`exp/v2/PAUSE_ALL` pauses all running runs at once. Google Cloud scripts
(upload, VM setup, NVIDIA MPS, auto-resume after Spot preemption) are in
`scripts/gcp/`; dataset paths are remapped with `BSS_DATA_ROOT` (see `src/bss/paths.py`).

**Pausing:** create `exp/v2/<run>/PAUSE`. The trainer saves `last.pt` with the
exact position inside the epoch and exits; re-running with `--resume` (or
`run_all.py`) continues from that step. `Ctrl+C` does the same.

Outputs in `exp/v2/<run>/`:

- `metrics.json` — per epoch: train loss / SI-SDR, **val SI-SDR and SI-SDRi on
  a fixed random subset of 1000 dev mixtures** (used for `best.pt`), LR,
  skipped steps, train/val time, peak VRAM; on the PESQ/STOI epochs also
  `full_val_si_sdri` on all 3000 dev mixtures and the PESQ/STOI means,
- `quality_metrics.json` — **PESQ-NB, STOI, ESTOI, SI-SDRi, SDRi** (mean and
  std) on a fixed random subset of 300 dev mixtures at epoch 1, every 10 epochs
  and at epoch 150, plus the unprocessed-mixture baseline and the subset IDs,
- `best.pt` (best val SI-SDRi), `last.pt` (full resume state), `config_resolved.json`.

## 6) Evaluation (SI-SDRi, SDRi, PESQ, STOI)

```powershell
python scripts/evaluate.py --run_dir exp/v2/convtasnet_noisy
```

Scores `best.pt` on all 3000 Libri2Mix **test** mixtures in **both** conditions
(clean and noisy), so each model is also measured on the condition it was not
trained on. Writes `test_metrics.json` (mean/std/n per metric and condition,
including mixture baselines) and `test_per_utterance_<cond>.csv`.

Metric conventions: estimates are PIT-aligned to references by SI-SDR;
`*_i` = improvement over the unprocessed mixture; per utterance the two
sources are averaged. PESQ is ITU-T P.862 narrow-band (8 kHz data); estimates
are RMS-matched to the reference before PESQ. SDR is BSS-eval style
(torchmetrics, 512-tap distortion filter).

## 7) Inference on a single file

```powershell
python scripts/infer.py `
  --config configs/convtasnet_3.yaml `
  --checkpoint exp/convtasnet_3/best.pt `
  --input_wav D:/Samples/mix.wav `
  --output_dir exp/convtasnet_3/infer `
  --save_spectrograms `
  --save_waveforms
```

The script loads any WAV file (resampling to the config's sample rate if
needed), writes the separated tracks (`{prefix}_s1.wav`, `{prefix}_s2.wav`),
and optionally generates the comparison plots described in section 8. It does
not require reference files, so it works on any recording, not just samples
from Libri2Mix.

## 8) Visualization: spectrograms and waveforms

The `src/bss/viz/spectrogram.py` module generates two kinds of plots with the
same layout: the first row is always the mixture, and every following row
corresponds to one speaker, laid out as **original source | separated source
| difference**. All Y-axes (waveforms) share a single, fixed scale within one
figure, so amplitudes are directly comparable, while difference spectrograms
use a separate, symmetric dB scale (-30...+30 dB) so small differences aren't
lost against the scale of the actual signal (-80...0 dB).

Models trained with permutation-invariant SI-SDR have an arbitrary output
order and scale — before anything is plotted, `_align_sources_to_reference()`
picks the permutation that minimizes scale-invariant MSE between estimates
and references (via `scipy.optimize.linear_sum_assignment`) and rescales each
separated source to the reference's amplitude using least squares. Without
this step, the difference plots would mostly show a random channel swap or a
gain mismatch, rather than actual separation errors.

**Single file** — the `--save_spectrograms` / `--save_waveforms` flags in
`scripts/infer.py` (see section 7). Since `infer.py` works on any file without
references, the comparison is limited to mixture vs. estimates (no reference
column, no permutation correction).

**Multiple test-set samples** (with references, so with full permutation/scale
correction):

```powershell
python scripts/visualize_spectrogram.py `
  --config configs/convtasnet_3.yaml `
  --checkpoint exp/convtasnet_3/best.pt `
  --output_dir exp/convtasnet_3/visualizations `
  --num_samples 10 `
  --save_waveforms
```

Generates `sample_000_spectrogram_comparison.png`, `sample_000_waveform_comparison.png`,
etc. for `--num_samples` consecutive examples from `data.test_manifest`. Every
plot title includes the architecture name (`model_label()`), which makes it
easier to caption figures when comparing models.

## 9) Troubleshooting

- **`ValueError: Unsupported model.type=...`** — check for a typo in
  `model.type`; the allowed values and aliases are printed in the error
  message (see `resolve_model_type()` in `src/bss/models/factory.py`).
- **SepFormer + `AttributeError: module 'torchaudio' has no attribute
'list_audio_backends'`** — newer `torchaudio` releases dropped this
  function, but SpeechBrain still expects it at import time; `factory.py`
  injects a safe shim automatically, so this error shouldn't occur, but if it
  does, check your installed `torchaudio` version against `requirements.txt`.
- **Training fills up VRAM / OOM** — lower `batch_size` or raise
  `grad_accum_steps` (the effective batch size stays the same), or lower
  `cuda_cache_trim_threshold_pct` so the trainer frees the CUDA cache more
  often.
- **`external/LibriMix/scripts/create_librimix_from_metadata.py --types mix_clean`
  crashes** — a known issue in the official script (it tries to write into
  `noise/` without creating the directory first); the simplest workaround is
  to generate `--types mix_clean mix_both` right away.

## 10) Possible extensions

- Adding more architectures to `src/bss/models/factory.py` — just add a
  branch in `build_model()` and a new config; the rest of the pipeline
  (dataset, trainer, evaluation, visualizations) works unchanged.
- Support for more than 2 speakers — `n_src=2` is currently hardcoded into the
  datasets (`Libri2MixDynamicNoisyDataset`, `Libri2MixEvalDataset`) and into
  `evaluate.py` (`best_perm_sisnr` only checks two permutations); for
  Libri3Mix this would need to be generalized to `itertools.permutations`.
- Automatically generating a model comparison table (SI-SNRi + training time +
  parameter count) from the `eval_metrics.json` files under each `exp/<model>/`.
