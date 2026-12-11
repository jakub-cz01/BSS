#!/usr/bin/env bash
# VM startup script (passed as metadata `startup-script`, runs as root on every boot).
# After setup_vm.sh has run once, every (re)start of the VM -- e.g. after a Spot
# preemption -- resumes the queue automatically from the last saved step.
BSS_USER="$(ls /home | while read u; do [ -f "/home/$u/.bss_ready" ] && echo "$u"; done | head -n1)"
[ -n "$BSS_USER" ] || exit 0
# Only resume a real queue that was started at least once with run.sh <args>.
[ -f "/home/$BSS_USER/.bss_run_args" ] || exit 0
# Give the NVIDIA driver a moment after boot.
for i in $(seq 1 30); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done
sudo -u "$BSS_USER" -i bash -lc 'bash ~/BSS/scripts/gcp/run.sh'
