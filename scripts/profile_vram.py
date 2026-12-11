"""Empirical VRAM / speed profiling of model size candidates.

Each candidate runs in a fresh subprocess (clean CUDA allocator stats, OOMs
isolated): a few full training steps (bf16 autocast forward, fp32 PIT-SI-SDR
loss, backward, grad clipping, AdamW step) at the shared batch size and segment
length. Peak `torch.cuda.max_memory_reserved` is what the caching allocator
actually holds on the card; the CUDA context (~0.3-0.5 GB) comes on top.

Usage
-----
  python scripts/profile_vram.py --grid configs/v2/vram_grid.yaml --out configs/v2/vram_profile.json
  python scripts/profile_vram.py --grid ... --only sepformer          # one family
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _worker(spec: dict) -> dict:
    import torch

    from bss.losses import build_pit_loss, pit_neg_sisdr
    from bss.models.factory import build_model

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, spec["memory_cap_gb"] * 1024**3 / total))

    model = build_model({"model": spec["model"]}).to(device).train()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = build_pit_loss()
    seg = int(spec["segment_seconds"] * spec["sample_rate"])
    bs = spec["batch_size"]
    mix = torch.randn(bs, seg, device=device) * 0.05
    src = torch.randn(bs, 2, seg, device=device) * 0.05

    def step() -> None:
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            est = model(mix)
        loss = pit_neg_sisdr(loss_fn, est, src)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

    for _ in range(spec["warmup_steps"]):
        step()
    torch.cuda.synchronize()
    barrier = spec.get("barrier_dir")
    if barrier:  # concurrent mode: start timing only when every worker is warmed up
        Path(barrier, f"ready_{spec['tag']}").touch()
        while len(list(Path(barrier).glob("ready_*"))) < spec["n_workers"]:
            time.sleep(0.05)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(spec["timed_steps"]):
        step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / spec["timed_steps"]
    return {
        "params_m": round(n_params / 1e6, 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "step_s": round(dt, 4),
    }


def _run_candidate(spec: dict) -> dict:
    proc = subprocess.run(
        [sys.executable, __file__, "--worker", json.dumps(spec)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    for line in proc.stdout.splitlines()[::-1]:
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    err = (proc.stderr or "").strip().splitlines()
    oom = any("OutOfMemory" in l or "out of memory" in l for l in err)
    return {"error": "OOM" if oom else (err[-1] if err else f"exit {proc.returncode}")}


def _concurrent(args, grid: dict) -> None:
    """Train the selected models simultaneously on one GPU and compare the step
    time with each model alone -> aggregate throughput gain of parallel runs."""
    import tempfile

    profile = json.loads(Path(args.out).read_text(encoding="utf-8")) if Path(args.out).exists() else {}
    selected = profile.get("selected") or json.loads(
        (ROOT / "configs/v2/vram_profile.json").read_text(encoding="utf-8"))["selected"]
    names = list(selected)[: args.concurrent]
    common = {**grid["common"], "warmup_steps": 5, "timed_steps": args.timed_steps}

    alone = {n: _run_candidate({**common, "model": selected[n]["model"]}) for n in names}
    with tempfile.TemporaryDirectory() as barrier:
        procs = {
            n: subprocess.Popen(
                [sys.executable, __file__, "--worker", json.dumps(
                    {**common, "model": selected[n]["model"], "barrier_dir": barrier, "tag": n,
                     "n_workers": len(names)})],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(ROOT))
            for n in names
        }
        together = {}
        for n, p in procs.items():
            out, err = p.communicate()
            line = next((l for l in out.splitlines()[::-1] if l.startswith("RESULT ")), None)
            together[n] = json.loads(line[7:]) if line else {"error": (err.strip().splitlines() or ["?"])[-1]}

    rows, seq_time, par_time = [], 0.0, 0.0
    for n in names:
        a, t = alone[n].get("step_s"), together[n].get("step_s")
        rows.append({"model": n, "alone_step_s": a, "concurrent_step_s": t,
                     "slowdown": round(t / a, 2) if a and t else None})
        if a and t:
            seq_time += a
            par_time = max(par_time, t)
    # Same number of steps for every model: sequential needs sum(alone), parallel max(concurrent).
    result = {"n_concurrent": len(names), "rows": rows,
              "throughput_gain_vs_sequential": round(seq_time / par_time, 2) if par_time else None}
    print(json.dumps(result, indent=2))
    profile["concurrency"] = result
    Path(args.out).write_text(json.dumps(profile, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", default=str(ROOT / "configs/v2/vram_grid.yaml"))
    parser.add_argument("--out", default=str(ROOT / "configs/v2/vram_profile.json"))
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--concurrent", type=int, default=0,
                        help="benchmark N selected models training at once on this GPU")
    parser.add_argument("--timed_steps", type=int, default=40)
    parser.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        print("RESULT " + json.dumps(_worker(json.loads(args.worker))), flush=True)
        return

    with open(args.grid, encoding="utf-8") as fh:
        grid = yaml.safe_load(fh)
    if args.concurrent:
        _concurrent(args, grid)
        return
    common = grid["common"]
    out_path = Path(args.out)
    report = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    report["common"] = common
    steps_per_epoch = common["epoch_size"] // common["batch_size"]

    for family, cands in grid["families"].items():
        if args.only and family not in args.only:
            continue
        results = []
        for name, model_cfg in cands.items():
            spec = {**common, "model": model_cfg}
            res = _run_candidate(spec)
            if "step_s" in res:
                res["est_epoch_train_min"] = round(res["step_s"] * steps_per_epoch / 60, 1)
            results.append({"name": name, "model": model_cfg, **res})
            print(f"{family:12s} {name:14s} {json.dumps(res)}", flush=True)
        report.setdefault("families", {})[family] = results
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
