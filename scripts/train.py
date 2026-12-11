"""Train one v2 run: python scripts/train.py --config configs/v2/<model>_<variant>.yaml [--resume] [--smoke]"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bss.train import train_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="configs/v2/<model>_<variant>.yaml")
    parser.add_argument("--resume", action="store_true", help="continue from <run>/last.pt if present")
    parser.add_argument("--smoke", action="store_true", help="tiny pipeline check (2 epochs x 200 examples)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="runtime-only overrides, e.g. training.num_workers=2 training.metric_workers=3")
    args = parser.parse_args()
    train_model(args.config, resume=args.resume, smoke=args.smoke, overrides=args.set)


if __name__ == "__main__":
    main()
