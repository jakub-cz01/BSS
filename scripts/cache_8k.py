"""One-off preprocessing for dynamic mixing.

Resamples LibriSpeech (flac, 16 kHz) and WHAM! noise (wav, 16 kHz, stereo) to
8 kHz PCM-16 WAV so the training dataloader can do cheap random-offset reads
(`soundfile.read(start=..., stop=...)`) without decoding/resampling on the fly.

Writes two index CSVs next to the cached audio:
  <out>/librispeech_<subset>.csv : path,speaker,chapter,frames
  <out>/wham_<split>.csv         : path,frames,channels
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm

TARGET_SR = 8000


def _convert(job: tuple[str, str]) -> tuple[str, int, int]:
    src, dst = job
    dst_path = Path(dst)
    if dst_path.exists():
        info = sf.info(dst)
        return dst, info.frames, info.channels
    audio, sr = sf.read(src, dtype="float32", always_2d=True)
    if sr != TARGET_SR:
        g = np.gcd(sr, TARGET_SR)
        audio = resample_poly(audio, TARGET_SR // g, sr // g, axis=0).astype(np.float32)
    audio = np.clip(audio, -1.0, 1.0)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_suffix(".tmp.wav")
    sf.write(tmp, audio, TARGET_SR, subtype="PCM_16")
    tmp.replace(dst_path)
    return dst, audio.shape[0], audio.shape[1]


def _run(jobs: list[tuple[str, str]], workers: int, desc: str) -> list[tuple[str, int, int]]:
    results: list[tuple[str, int, int]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in tqdm(pool.map(_convert, jobs, chunksize=32), total=len(jobs), desc=desc):
            results.append(res)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--librispeech_root", default="D:/Datasets/LibriSpeech")
    parser.add_argument("--librispeech_subsets", nargs="+", default=["train-clean-100"])
    parser.add_argument("--wham_root", default="D:/Datasets/wham_noise")
    parser.add_argument("--wham_splits", nargs="+", default=["tr"])
    parser.add_argument("--out", default="D:/Datasets/cache_8k")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for subset in args.librispeech_subsets:
        src_root = Path(args.librispeech_root) / subset
        files = sorted(src_root.rglob("*.flac"))
        jobs = [
            (str(f), str(out / f"librispeech_{subset}" / f.relative_to(src_root).with_suffix(".wav")))
            for f in files
        ]
        results = _run(jobs, args.workers, f"LibriSpeech {subset}")
        with open(out / f"librispeech_{subset}.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["path", "speaker", "chapter", "frames"])
            for path, frames, _ in results:
                speaker, chapter, _ = Path(path).stem.split("-")
                writer.writerow([path, speaker, chapter, frames])
        print(f"{subset}: {len(results)} files")

    for split in args.wham_splits:
        src_root = Path(args.wham_root) / split
        files = sorted(src_root.glob("*.wav"))
        jobs = [(str(f), str(out / f"wham_{split}" / f.name)) for f in files]
        results = _run(jobs, args.workers, f"WHAM {split}")
        with open(out / f"wham_{split}.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["path", "frames", "channels"])
            for path, frames, channels in results:
                writer.writerow([path, frames, channels])
        print(f"wham {split}: {len(results)} files")


if __name__ == "__main__":
    main()
