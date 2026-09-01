# Two-Speaker Speech Separation on Libri2Mix (Conv-TasNet / DPRNN / SepFormer)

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
| `sepformer`  | `speechbrain.lobes.models.dual_path.SepformerWrapper` | dual-path transformer, most memory-hungry    |

All three models share the same data pipeline, the same loss function
(permutation-invariant SI-SDR) and the same training/evaluation/inference
scripts — switching architecture is just a matter of swapping the config file.

## Table of contents

1. [Repository layout](#1-repository-layout)
2. [Environment setup](#2-environment-setup)
3. [Data preparation (Libri2Mix + WHAM)](#3-data-preparation-libri2mix--wham)
4. [Configuration files](#4-configuration-files)
5. [Training](#5-training)
6. [Evaluation (SI-SNRi)](#6-evaluation-si-snri)
7. [Inference on a single file](#7-inference-on-a-single-file)
8. [Visualization: spectrograms and waveforms](#8-visualization-spectrograms-and-waveforms)
9. [Troubleshooting](#9-troubleshooting)
10. [Possible extensions](#10-possible-extensions)

## 1) Repository layout

```text
configs/            YAML files with hyperparameters (data / model / training)
data/manifests/     locally generated CSV manifests (not tracked by git)
exp/                checkpoints, metrics and plots from training (partially tracked, see .gitignore)
external/LibriMix/  official Libri2Mix generation tool (cloned separately)
scripts/            CLI entry points: train / evaluate / infer / visualizations
src/bss/
  data/             PyTorch dataset with augmentation (gain, SNR, loudness, noise)
  models/           shared model builder (Conv-TasNet, DPRNN, SepFormer)
  train/            training loop, checkpointing, early stopping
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

## 4) Configuration files

Every config under `configs/*.yaml` has three sections:

- **`data`** — manifest paths, sample rate, training segment length, and
  random augmentation ranges (SNR, per-speaker gain, target loudness in
  dBFS, MUSAN mix-in probability).
- **`model`** — `type` (`convtasnet` / `dprnn` / `sepformer`) plus
  architecture parameters passed directly to the model constructor (see
  `src/bss/models/factory.py`).
- **`training`** — optimization hyperparameters (LR, scheduler, early
  stopping), AMP/VRAM settings, and `exp_dir`, the output directory for
  checkpoints and metrics.

Ready-made presets: `configs/convtasnet_3.yaml`, `configs/dprnn.yaml`,
`configs/sepformer.yaml` (full-scale training runs) plus `configs/*_smoke.yaml`
(tiny datasets for quickly verifying the pipeline runs at all).

## 5) Training

```powershell
python scripts/train.py --config configs/convtasnet_3.yaml
```

The loss is permutation-invariant negative SI-SDR (`asteroid.losses.PITLossWrapper`
with a custom cost implementation in `src/bss/train/trainer.py`) — the model
is not penalized for swapping speaker order on its outputs, since the loss is
computed for the best-matching assignment between estimates and references.

What gets written to `training.exp_dir`:

- `best.pt` / `last.pt` — the checkpoint with the best validation loss, and
  the most recent state (for resuming training),
- `metrics.json` — loss and LR history per epoch,
- `sisnr_by_epoch.png` — a plot of SI-SNR (train/val) over epochs.

**Resuming after an interruption:**

```powershell
python scripts/train.py --config configs/convtasnet_3.yaml --resume
```

**Safely stopping training mid-run** (as an alternative to `Ctrl+C`, which is
also handled and saves a checkpoint): create a `PAUSE` file inside `exp_dir`
— the trainer checks for it after every step and finishes the epoch by saving
state, instead of being interrupted mid-batch.

`scripts/train_dprnn.py` and `scripts/train_sepformer.py` are thin wrappers
around the same `train_model()` with a different default config — convenient
for batch-launching runs, but functionally equivalent to calling
`scripts/train.py --config <matching_config>`.

## 6) Evaluation (SI-SNRi)

```powershell
python scripts/evaluate.py `
  --config configs/convtasnet_3.yaml `
  --checkpoint exp/convtasnet_3/best.pt `
  --output exp/convtasnet_3/eval_metrics.json
```

The quality metric is **SI-SNRi** (SI-SNR improvement): the difference between
the SI-SNR achieved after separation and the SI-SNR of a "do nothing" baseline
(the raw mixture compared against each speaker individually). A positive value
means the model provides a genuine improvement over that trivial baseline.
Evaluation picks the output permutation that best matches the references on
its own (with 2 speakers, both possible pairings are checked), so the result
does not depend on which output channel the network "decided" to place which
speaker on.

The result is written to a JSON file with `mean_sisnri_db`, `min_sisnri_db`,
`max_sisnri_db`, and the number of evaluated samples — this is the number
worth reporting when comparing architectures.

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
