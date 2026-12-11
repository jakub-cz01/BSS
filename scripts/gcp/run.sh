#!/usr/bin/env bash
# Starts (or resumes) the experiment queue on the VM inside tmux session "bss".
#   scripts/gcp/run.sh                       # all 8 runs
#   scripts/gcp/run.sh --only dprnn_noisy    # any scripts/run_all.py arguments
#   scripts/gcp/run.sh --profile             # measure step time / VRAM and 2-4 parallel runs on this GPU
#   scripts/gcp/run.sh --parallel 4 --set training.num_workers=2 training.metric_workers=3 --eval_workers 3
# Attach: tmux attach -t bss   (detach: Ctrl+B, then D)
#
# exp/v2 is synced to gs://<bucket>/bss/exp_v2 every 15 min and at the end, so
# progress survives a Spot preemption or a deleted VM. When the queue finishes
# the VM powers itself off (AUTO_SHUTDOWN=0 to disable) so it stops burning credits.
set -uo pipefail
cd "$HOME/BSS"
BUCKET="$(cat "$HOME/.bss_bucket")"

# Remember the queue arguments so the startup script resumes the same way after
# a Spot preemption / VM restart (it calls this script without arguments).
ARGS_FILE="$HOME/.bss_run_args"
if [ $# -gt 0 ] && [ "$1" != "--profile" ] && [[ " $* " != *" --smoke "* ]]; then
    printf '%s\n' "$*" > "$ARGS_FILE"
elif [ $# -eq 0 ] && [ -f "$ARGS_FILE" ]; then
    # shellcheck disable=SC2046
    set -- $(cat "$ARGS_FILE")
fi

if [ -z "${TMUX:-}" ]; then
    SESSION=bss
    [ "${1:-}" = "--profile" ] && SESSION=bss-profile
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        if pgrep -f "scripts/(run_all|profile_vram|train|evaluate).py" >/dev/null; then
            echo "Already running: tmux attach -t $SESSION"; exit 0
        fi
        tmux kill-session -t "$SESSION"   # leftover shell of a finished/paused queue
    fi
    tmux new-session -d -s "$SESSION" \
        "AUTO_SHUTDOWN=${AUTO_SHUTDOWN:-1} BSS_MPS=${BSS_MPS:-1} bash $0 $*; exec bash"
    echo "Started in tmux. Attach with: tmux attach -t $SESSION"
    exit 0
fi

export BSS_DATA_ROOT="$HOME/data"
export PYTHONWARNINGS=ignore
PY=.venv/bin/python
mkdir -p exp/v2

start_mps() {
    # NVIDIA MPS lets kernels of several processes run on the GPU at the same
    # time (instead of time-slicing), which is what makes parallel runs pay off.
    export CUDA_MPS_PIPE_DIRECTORY="$HOME/.mps/pipe" CUDA_MPS_LOG_DIRECTORY="$HOME/.mps/log"
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d 2>/dev/null && echo "MPS started" || echo "MPS not started (continuing without)"
}
stop_mps() { echo quit | nvidia-cuda-mps-control 2>/dev/null || true; }

if [ "${1:-}" = "--profile" ]; then
    $PY scripts/profile_vram.py --out exp/v2/vram_profile_this_gpu.json
    for n in 2 3 4; do
        $PY scripts/profile_vram.py --concurrent $n --out exp/v2/concurrency_${n}_nomps.json
    done
    start_mps
    for n in 2 3 4; do
        $PY scripts/profile_vram.py --concurrent $n --out exp/v2/concurrency_${n}_mps.json
    done
    stop_mps
    echo "== throughput gain vs. sequential (higher is better) =="
    for f in exp/v2/concurrency_*.json; do
        echo "$f: $($PY -c "import json,sys;print(json.load(open(sys.argv[1]))['concurrency']['throughput_gain_vs_sequential'])" "$f")"
    done
    exit 0
fi

if [ "${BSS_MPS:-1}" = "1" ] && [[ " $* " == *" --parallel "* ]]; then
    start_mps
fi

sync_exp() { gcloud storage rsync exp/v2 "gs://$BUCKET/bss/exp_v2" --recursive --exclude="^smoke/" >/dev/null 2>&1 || true; }
( while true; do sleep 900; sync_exp; done ) &
SYNC_PID=$!

$PY scripts/run_all.py "$@" 2>&1 | tee -a exp/v2/run_all_gcp.log
RC=${PIPESTATUS[0]}

kill $SYNC_PID 2>/dev/null
stop_mps
sync_exp
echo "run_all exited with $RC; results synced to gs://$BUCKET/bss/exp_v2"

# Power off only if everything requested is finished (not after a PAUSE/crash).
if [ "${AUTO_SHUTDOWN:-1}" = "1" ] && [ "$RC" = "0" ] && [[ " $* " != *" --smoke "* ]]; then
    echo "Queue complete -> powering off in 60 s (Ctrl+C to cancel)"; sleep 60; sudo poweroff
fi
