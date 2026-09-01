from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str:
    # Official LibriMix metadata column names vary slightly across releases,
    # so match case-insensitively against a list of known aliases.
    lower_map = {c.lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    raise ValueError(f"Cannot find any expected columns: {candidates}. Found columns: {list(df.columns)}")


def _extract_manifest(metadata_csv: Path, output_csv: Path) -> None:
    # Collapse LibriMix's official metadata into the minimal schema the rest
    # of this project expects: mix_path, s1_path, s2_path, (optional) noise_path.
    df = pd.read_csv(metadata_csv)

    s1_col = _find_col(df, ["source_1_path", "s1_path", "s1"])
    s2_col = _find_col(df, ["source_2_path", "s2_path", "s2"])
    mix_col = _find_col(df, ["mixture_path", "mix_path", "mix_wav"])

    noise_col = None
    for candidate in ["noise_path", "noise", "noise_wav"]:
        if candidate.lower() in {c.lower() for c in df.columns}:
            noise_col = _find_col(df, [candidate])
            break

    out = pd.DataFrame(
        {
            "mix_path": df[mix_col].astype(str),
            "s1_path": df[s1_col].astype(str),
            "s2_path": df[s2_col].astype(str),
        }
    )

    if noise_col:
        out["noise_path"] = df[noise_col].astype(str)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build unified train/val/test manifests from Libri2Mix metadata")
    parser.add_argument("--librimix_root", type=str, required=True, help="Path to Libri2Mix root")
    parser.add_argument("--sample_rate", type=str, default="wav8k", choices=["wav8k", "wav16k"])
    parser.add_argument("--subset", type=str, default="min", choices=["min", "max"])
    parser.add_argument("--mix_type", type=str, default="mix_both", choices=["mix_clean", "mix_both", "mix_single"])
    parser.add_argument("--train_split", type=str, default="train-100", choices=["train-100", "train-360"])
    parser.add_argument("--output_dir", type=str, default="data/manifests")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    root = Path(args.librimix_root)
    metadata_dir = root / args.sample_rate / args.subset / "metadata"
    if not metadata_dir.exists():
        raise FileNotFoundError(f"Metadata directory not found: {metadata_dir}")

    output_dir = Path(args.output_dir)

    split_to_filename = {
        "train": f"mixture_{args.train_split}_{args.mix_type}.csv",
        "val": f"mixture_dev_{args.mix_type}.csv",
        "test": f"mixture_test_{args.mix_type}.csv",
    }

    for split, filename in split_to_filename.items():
        source_csv = metadata_dir / filename
        if not source_csv.exists():
            raise FileNotFoundError(
                f"Missing expected metadata file: {source_csv}. "
                "Sprawdź czy wygenerowano Libri2Mix dla poprawnego split/mix_type."
            )
        target_csv = output_dir / f"{split}.csv"
        _extract_manifest(source_csv, target_csv)
        print(f"Saved {split} manifest: {target_csv}")


if __name__ == "__main__":
    main()
