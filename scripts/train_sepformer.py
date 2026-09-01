from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bss.train import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train SepFormer (SpeechBrain backend) on Libri2Mix noisy"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sepformer_3060ti.yaml",
        help="Path to YAML config",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from exp_dir/last.pt if available",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_model(args.config, resume=args.resume)


if __name__ == "__main__":
    main()
