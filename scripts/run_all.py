"""Run the v2 experiment queue (resumable), sequentially or several runs at once.

Order: all clean runs first, then all noisy runs. Each run is trained (resuming
from last.pt when present), then evaluated on the test set (both conditions);
finished steps are skipped on re-launch. At the end exp/v2/summary.json
collects everything.

Parallel mode (`--parallel N`) keeps N runs going at the same time on the same
GPU (each in its own process, each capped at `training.memory_cap_gb`, so the
per-run memory budget is unchanged). Each run then logs to exp/v2/<run>/run.log.
Results do not depend on N; only the wall-clock timings in metrics.json do.

Stopping:
  exp/v2/<run>/PAUSE   pauses that run (saves its exact position); no new run starts
  exp/v2/PAUSE_ALL     pauses every running run; removed automatically on re-launch
Re-launching this script continues where it stopped.

Usage:
  python scripts/run_all.py                          # sequential, all 8
  python scripts/run_all.py --parallel 4 --set training.num_workers=2 training.metric_workers=3
  python scripts/run_all.py --only sepformer_clean dprnn_noisy
  python scripts/run_all.py --smoke                  # 2-epoch pipeline check
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["convtasnet", "dprnn", "sepformer", "mossformer2"]
VARIANTS = ["clean", "noisy"]
_print_lock = threading.Lock()


def _log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def _run(cmd: list[str], log_path: Path | None) -> int:
    _log(">> " + " ".join(cmd) + (f"   (log: {log_path})" if log_path else ""))
    if log_path is None:
        return subprocess.call(cmd, cwd=str(ROOT))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        return subprocess.call(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)


def _completed(metrics_path: Path) -> bool:
    return metrics_path.exists() and json.loads(metrics_path.read_text(encoding="utf-8"))["status"] == "completed"


def _summary(exp_root: Path, runs: list[str]) -> dict:
    out = {}
    for run in runs:
        d = exp_root / run
        entry: dict = {}
        if (d / "metrics.json").exists():
            m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            entry.update(
                model=m["model"], variant=m["variant"], params_m=m["params_m"], status=m["status"],
                epochs_done=len(m["epochs"]), best_epoch=m.get("best_epoch"),
                best_val_si_sdri=m.get("best_val_si_sdri"),
                peak_vram_train_mb=max((e["peak_vram_train_mb"] for e in m["epochs"]), default=None),
                train_hours=round(sum(e["epoch_train_s"] + e["val_s"] for e in m["epochs"]) / 3600, 2),
            )
        if (d / "quality_metrics.json").exists():
            q = json.loads((d / "quality_metrics.json").read_text(encoding="utf-8"))
            entry["dev_quality_last"] = q["evaluations"][-1] if q["evaluations"] else None
            entry["dev_baseline_mixture"] = q["baseline_mixture"]
        if (d / "test_metrics.json").exists():
            t = json.loads((d / "test_metrics.json").read_text(encoding="utf-8"))
            entry["test"] = {
                cond: {k: v["mean"] for k, v in c["metrics"].items()} for cond, c in t["conditions"].items()
            }
        out[run] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--parallel", type=int, default=1, help="number of runs trained at the same time")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="runtime-only overrides passed to train.py (workers, memory cap)")
    parser.add_argument("--eval_workers", type=int, default=None, help="PESQ/STOI processes for evaluate.py")
    args = parser.parse_args()

    runs = [f"{m}_{v}" for v in VARIANTS for m in MODELS]
    if args.only:
        runs = [r for r in runs if r in args.only]
    exp_root = ROOT / "exp" / "v2" / ("smoke" if args.smoke else "")
    exp_root.mkdir(parents=True, exist_ok=True)
    (exp_root / "PAUSE_ALL").unlink(missing_ok=True)
    py = sys.executable
    parallel = max(1, args.parallel)
    halted = threading.Event()

    def job(run: str) -> None:
        if halted.is_set():
            return
        cfg = f"configs/v2/{run}.yaml"
        run_dir = exp_root / run
        metrics_path = run_dir / "metrics.json"
        log_path = run_dir / "run.log" if parallel > 1 else None
        if not _completed(metrics_path):
            cmd = [py, "scripts/train.py", "--config", cfg, "--resume"] + (["--smoke"] if args.smoke else [])
            if args.set:
                cmd += ["--set", *args.set]
            rc = _run(cmd, log_path)
            if rc != 0 or not _completed(metrics_path):
                halted.set()
                _log(f"[run_all] {run} stopped (exit {rc}); no new runs will start; queue halted.")
                return
        if not args.skip_eval and not (run_dir / "test_metrics.json").exists():
            cmd = [py, "scripts/evaluate.py", "--run_dir", str(run_dir)]
            if args.smoke:
                cmd += ["--max_items", "20"]
            if args.eval_workers:
                cmd += ["--workers", str(args.eval_workers)]
            if _run(cmd, log_path) != 0:
                halted.set()
                _log(f"[run_all] evaluation of {run} failed; queue halted.")
                return
        _log(f"[run_all] {run} done.")

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        list(pool.map(job, runs))

    summary = _summary(exp_root, [f"{m}_{v}" for v in VARIANTS for m in MODELS])
    (exp_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _log(f"[run_all] summary -> {exp_root / 'summary.json'}")
    if halted.is_set():
        sys.exit(1)


if __name__ == "__main__":
    main()
