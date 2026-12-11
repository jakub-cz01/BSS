from __future__ import annotations

import argparse
from pathlib import Path
import sys

import soundfile as sf
import torch
import torchaudio.functional as F


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bss.config import load_config
from bss.inference import separate
from bss.models import build_model, model_label
from bss.viz import plot_spectrogram_comparison, plot_waveform_comparison


def _load_audio(path: str) -> tuple[torch.Tensor, int]:
    waveform, sample_rate = sf.read(path, always_2d=False)
    tensor = torch.tensor(waveform, dtype=torch.float32)
    if tensor.ndim == 2:
        tensor = tensor.mean(dim=1)
    return tensor, sample_rate


def _safe_peak_normalize(x: torch.Tensor, max_abs: float = 0.95) -> torch.Tensor:
    peak = x.abs().max()
    if peak > max_abs:
        x = x * (max_abs / peak)
    return x


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Separate 2-speaker mixture WAV with trained model")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (best.pt)")
    parser.add_argument("--input_wav", type=str, required=True, help="Path to input mixture wav")
    parser.add_argument("--output_dir", type=str, default="exp/infer", help="Output directory")
    parser.add_argument("--prefix", type=str, default=None, help="Optional output filename prefix")
    parser.add_argument("--save_input_copy", action="store_true", help="Save resampled mixture copy")
    parser.add_argument("--save_spectrograms", action="store_true", help="Save spectrogram comparison plots")
    parser.add_argument("--save_waveforms", action="store_true", help="Save waveform comparison plots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = load_config(args.config)

    print(f"Using model: {model_label(config)}")

    sample_rate = int(config["data"]["sample_rate"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    # v2 checkpoints store weights under "model", v1 (legacy) under "model_state".
    model.load_state_dict(checkpoint["model"] if "model" in checkpoint else checkpoint["model_state"])
    model.eval()

    mixture, mix_sr = _load_audio(args.input_wav)
    if mix_sr != sample_rate:
        mixture = F.resample(mixture.unsqueeze(0), mix_sr, sample_rate).squeeze(0)

    with torch.no_grad():
        mix_dev = mixture.unsqueeze(0).to(device)
        est_sources = separate(model, mix_dev, amp_dtype=torch.bfloat16 if device.type == "cuda" else None,
                               sample_rate=sample_rate)[0].cpu()

    est_sources = _safe_peak_normalize(est_sources)
    mixture = _safe_peak_normalize(mixture)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prefix = args.prefix if args.prefix else Path(args.input_wav).stem
    s1_path = output_dir / f"{prefix}_s1.wav"
    s2_path = output_dir / f"{prefix}_s2.wav"
    sf.write(s1_path, est_sources[0].numpy(), sample_rate)
    sf.write(s2_path, est_sources[1].numpy(), sample_rate)

    if args.save_input_copy:
        mix_out = output_dir / f"{prefix}_mix.wav"
        sf.write(mix_out, mixture.numpy(), sample_rate)

    print(f"Saved: {s1_path}")
    print(f"Saved: {s2_path}")

    # Generate visualization plots if requested
    model_name = model_label(config)
    if args.save_spectrograms:
        spec_path = output_dir / f"{prefix}_spectrogram_comparison.png"
        plot_spectrogram_comparison(
            mixture=mixture,
            est_sources=est_sources,
            sample_rate=sample_rate,
            output_path=spec_path,
            title=f"Porównanie spektrogramów - {model_name} - {prefix}",
        )

    if args.save_waveforms:
        waveform_path = output_dir / f"{prefix}_waveform_comparison.png"
        plot_waveform_comparison(
            mixture=mixture,
            est_sources=est_sources,
            sample_rate=sample_rate,
            output_path=waveform_path,
            title=f"Porównanie przebiegów czasowych - {model_name} - {prefix}",
        )


if __name__ == "__main__":
    main()
