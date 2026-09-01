from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Index external noise wav files (np. MUSAN) do augmentacji")
    parser.add_argument("--noise_dir", type=str, required=True)
    parser.add_argument("--output_csv", type=str, default="data/noise_index.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    noise_dir = Path(args.noise_dir)
    if not noise_dir.exists():
        raise FileNotFoundError(f"Noise directory not found: {noise_dir}")

    files = [str(path) for path in noise_dir.rglob("*.wav")]
    if not files:
        raise RuntimeError(f"No wav files found under {noise_dir}")

    out = pd.DataFrame({"path": files})
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    print(f"Saved {len(files)} noise files into {output_path}")


if __name__ == "__main__":
    main()
