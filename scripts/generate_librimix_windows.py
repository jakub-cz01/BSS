from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from urllib.request import urlretrieve


def download_if_missing(url: str, dst: Path) -> None:
    if dst.exists():
        print(f"[skip] already downloaded: {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url} -> {dst}")
    urlretrieve(url, dst)


def extract_targz(archive_path: Path, target_dir: Path, expected_path: Path) -> None:
    if expected_path.exists():
        print(f"[skip] already extracted: {expected_path}")
        return
    print(f"[extract] {archive_path} -> {target_dir}")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=target_dir)


def extract_zip(archive_path: Path, target_dir: Path, expected_path: Path) -> None:
    if expected_path.exists():
        print(f"[skip] already extracted: {expected_path}")
        return
    print(f"[extract] {archive_path} -> {target_dir}")
    with zipfile.ZipFile(archive_path, "r") as zip_file:
        zip_file.extractall(path=target_dir)


def run_create_librimix(
    python_exe: str,
    librimix_repo: Path,
    storage_dir: Path,
    n_src: int,
    train_split: str,
    include_mix_clean: bool,
) -> None:
    metadata_dir = librimix_repo / "metadata" / f"Libri{n_src}Mix"
    csv_name = {
        "train-100": "libri2mix_train-clean-100.csv",
        "train-360": "libri2mix_train-clean-360.csv",
    }[train_split]

    tmp_metadata_dir = storage_dir / "tmp_metadata" / f"Libri{n_src}Mix"
    tmp_metadata_dir.mkdir(parents=True, exist_ok=True)

    keep = {
        csv_name,
        "libri2mix_dev-clean.csv",
        "libri2mix_test-clean.csv",
    }

    for csv_file in metadata_dir.glob("*.csv"):
        if csv_file.name in keep:
            shutil.copy2(csv_file, tmp_metadata_dir / csv_file.name)

    types = ["mix_both"]
    if include_mix_clean:
        types.append("mix_clean")

    cmd = [
        python_exe,
        str(librimix_repo / "scripts" / "create_librimix_from_metadata.py"),
        "--librispeech_dir",
        str(storage_dir / "LibriSpeech"),
        "--wham_dir",
        str(storage_dir / "wham_noise"),
        "--metadata_dir",
        str(tmp_metadata_dir),
        "--librimix_outdir",
        str(storage_dir),
        "--n_src",
        str(n_src),
        "--freqs",
        "8k",
        "--modes",
        "min",
        "--types",
        *types,
    ]
    print("[run]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Libri2Mix on Windows (minimal subset)")
    parser.add_argument("--storage_dir", type=str, default="D:/Datasets", help="Root for LibriSpeech/wham_noise/Libri2Mix")
    parser.add_argument("--librimix_repo", type=str, default="external/LibriMix", help="Path to cloned LibriMix repo")
    parser.add_argument("--train_split", type=str, default="train-100", choices=["train-100", "train-360"])
    parser.add_argument("--include_mix_clean", action="store_true", help="Also generate mix_clean")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    storage_dir = Path(args.storage_dir).resolve()
    librimix_repo = Path(args.librimix_repo).resolve()

    storage_dir.mkdir(parents=True, exist_ok=True)

    libs = [
        ("dev-clean", "http://www.openslr.org/resources/12/dev-clean.tar.gz"),
        ("test-clean", "http://www.openslr.org/resources/12/test-clean.tar.gz"),
        ("train-clean-100", "http://www.openslr.org/resources/12/train-clean-100.tar.gz"),
    ]
    if args.train_split == "train-360":
        libs.append(("train-clean-360", "http://www.openslr.org/resources/12/train-clean-360.tar.gz"))

    for subset, url in libs:
        archive_path = storage_dir / f"{subset}.tar.gz"
        expected_path = storage_dir / "LibriSpeech" / subset
        download_if_missing(url, archive_path)
        extract_targz(archive_path, storage_dir, expected_path)

    wham_zip = storage_dir / "wham_noise.zip"
    wham_url = "https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/wham_noise.zip"
    expected_wham = storage_dir / "wham_noise"
    download_if_missing(wham_url, wham_zip)
    extract_zip(wham_zip, storage_dir, expected_wham)

    run_create_librimix(
        python_exe=sys.executable,
        librimix_repo=librimix_repo,
        storage_dir=storage_dir,
        n_src=2,
        train_split=args.train_split,
        include_mix_clean=args.include_mix_clean,
    )

    print("[done] Generated dataset in:", storage_dir / "Libri2Mix" / "wav8k" / "min")


if __name__ == "__main__":
    main()
