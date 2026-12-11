"""Test-set evaluation of a v2 run.

Scores a checkpoint on the full Libri2Mix test set in BOTH conditions
(clean = mix_clean, noisy = mix_both), so every model is also measured on the
condition it was not trained on (cross-condition generalisation).

Writes to the run directory:
  test_metrics.json            mean/std/n of SI-SDR, SI-SDRi, SDR, SDRi, PESQ-NB, STOI, ESTOI
                               (+ unprocessed-mixture PESQ/STOI/ESTOI) per condition
  test_per_utterance_<cond>.csv

Usage:
  python scripts/evaluate.py --run_dir exp/v2/convtasnet_noisy [--checkpoint best.pt] [--max_items N]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bss.data.libri2mix_eval import Libri2MixEval, collate_single  # noqa: E402
from bss.inference import evaluate_loader  # noqa: E402
from bss.metrics import summarize  # noqa: E402
from bss.models.factory import build_model, model_label  # noqa: E402
from bss.train.trainer import metadata_csv  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--conditions", nargs="+", default=["clean", "noisy"], choices=["clean", "noisy"])
    parser.add_argument("--split", default=None, help="default: data.test_split from the run config")
    parser.add_argument("--max_items", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8, help="CPU processes for PESQ/STOI")
    parser.add_argument("--out_name", default="test_metrics.json")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    ckpt = torch.load(run_dir / args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    data_cfg = cfg["data"]
    sr = int(data_cfg["sample_rate"])
    split = args.split or data_cfg.get("test_split", "test")

    device = torch.device("cuda")
    model = build_model({"model": cfg["model"]}).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    result = {
        "run_name": cfg.get("run_name", run_dir.name),
        "model": model_label({"model": cfg["model"]}),
        "trained_variant": data_cfg["variant"],
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": ckpt.get("epoch", ckpt.get("state", {}).get("epoch")),
        "split": split,
        "conditions": {},
    }
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for cond in args.conditions:
            csv_path = metadata_csv(data_cfg, split, cond)
            ds = Libri2MixEval(csv_path, max_items=args.max_items)
            loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_single)
            t0 = time.perf_counter()
            rows = evaluate_loader(
                model, loader, device, sr, with_sdr=True, with_perceptual=True, with_mixture_perceptual=True,
                pool=pool, progress=lambda it: tqdm(it, total=len(ds), desc=f"{run_dir.name} [{cond}]"),
            )
            summary = summarize(rows)
            result["conditions"][cond] = {
                "metadata": csv_path,
                "seconds": round(time.perf_counter() - t0, 1),
                "metrics": summary,
            }
            keys = list(rows[0].keys())
            with open(run_dir / f"test_per_utterance_{cond}.csv", "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=keys)
                writer.writeheader()
                writer.writerows(rows)
            m = summary
            print(
                f"[{run_dir.name}] {cond}: SI-SDRi {m['si_sdri']['mean']:.2f} dB, SDRi {m['sdri']['mean']:.2f} dB, "
                f"PESQ {m['pesq_nb']['mean']:.3f} (mix {m['mix_pesq_nb']['mean']:.3f}), "
                f"STOI {m['stoi']['mean']:.3f} (mix {m['mix_stoi']['mean']:.3f})",
                flush=True,
            )

    (run_dir / args.out_name).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
