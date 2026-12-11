#!/usr/bin/env bash
# One-time setup on the GCP VM (run as your normal user, not root):
#   gcloud storage cp gs://<bucket>/bss/code/scripts/gcp/setup_vm.sh . && bash setup_vm.sh <bucket>
# Installs Python 3.13 + exact package versions, downloads code and data,
# runs the sanity tests and marks the VM ready for scripts/gcp/run.sh.
set -euo pipefail
BUCKET="${1:?usage: setup_vm.sh <bucket>}"
echo "$BUCKET" > "$HOME/.bss_bucket"

nvidia-smi >/dev/null || { echo "NVIDIA driver missing (use a Deep Learning VM image / install-nvidia-driver=True)"; exit 1; }
sudo apt-get update -qq && sudo apt-get install -y -qq tmux build-essential >/dev/null

# Code
mkdir -p "$HOME/BSS"
gcloud storage rsync "gs://$BUCKET/bss/code" "$HOME/BSS" --recursive
sed -i 's/\r$//' "$HOME/BSS/scripts/gcp/"*.sh   # CRLF from Windows would break bash
chmod +x "$HOME/BSS/scripts/gcp/"*.sh

# Data (~14 GB) on the boot disk
mkdir -p "$HOME/data"
if [ ! -f "$HOME/data/.extracted" ]; then
    gcloud storage cp "gs://$BUCKET/bss/data.tar" "$HOME/data/data.tar"
    tar -xf "$HOME/data/data.tar" -C "$HOME/data" && rm "$HOME/data/data.tar"
    touch "$HOME/data/.extracted"
fi

# Previous progress, if uploaded with -WithExp
mkdir -p "$HOME/BSS/exp/v2"
gcloud storage rsync "gs://$BUCKET/bss/exp_v2" "$HOME/BSS/exp/v2" --recursive 2>/dev/null || true

# Python 3.13 via uv (same interpreter version as the reference machine)
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
cd "$HOME/BSS"
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements-lock.txt

# Sanity checks with remapped dataset paths
export BSS_DATA_ROOT="$HOME/data"
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
.venv/bin/python -m pytest -q tests -p no:cacheprovider

touch "$HOME/.bss_ready"
echo "Setup OK. Next: scripts/gcp/run.sh --profile  (speed/VRAM on this GPU), then scripts/gcp/run.sh"
