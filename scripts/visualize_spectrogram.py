"""
Script to generate detailed spectrogram comparisons for speech separation results.
Supports comparing estimated separation with reference sources from evaluation datasets.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import soundfile as sf
import torch
import torchaudio.functional as F
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bss.data import Libri2MixEvalDataset
from bss.models import build_model, model_label
from bss.viz import plot_spectrogram_comparison, plot_waveform_comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate spectrogram comparisons for speech separation results"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to training config YAML")
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint (best.pt)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="exp/visualizations",
        help="Output directory for spectrogram plots",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=5,
        help="Number of samples to visualize from test set",
    )
    parser.add_argument(
        "--save_waveforms",
        action="store_true",
        help="Also save waveform comparison plots",
    )
    parser.add_argument(
        "--spectrogram_only",
        action="store_true",
        help="Only save spectrogram plots (faster)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    print(f"Using model: {model_label(config)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sample_rate = int(config["data"]["sample_rate"])

    # Load model
    model = build_model(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    # Load evaluation dataset
    dataset = Libri2MixEvalDataset(
        manifest_path=config["data"]["test_manifest"],
        sample_rate=sample_rate,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process samples
    num_samples = min(args.num_samples, len(dataset))
    print(f"Generating visualizations for {num_samples} samples...")

    with torch.no_grad():
        for idx, (mixture, ref_sources) in enumerate(loader):
            if idx >= num_samples:
                break

            mixture = mixture.to(device)
            ref_sources = ref_sources.to(device)

            # Model inference
            est_sources = model(mixture).cpu()

            # Align lengths
            max_len = min(est_sources.shape[-1], ref_sources.shape[-1], mixture.shape[-1])
            est_sources = est_sources[..., :max_len]
            ref_sources = ref_sources[..., :max_len]
            mixture = mixture[..., :max_len].cpu()

            # Extract batch element
            mixture_sample = mixture[0]
            est_sources_sample = est_sources[0]
            ref_sources_sample = ref_sources[0]

            prefix = f"sample_{idx:03d}"
            model_name = model_label(config)

            # Generate spectrogram comparison (with reference)
            spec_path = output_dir / f"{prefix}_spectrogram_comparison.png"
            plot_spectrogram_comparison(
                mixture=mixture_sample,
                est_sources=est_sources_sample,
                ref_sources=ref_sources_sample,
                sample_rate=sample_rate,
                output_path=spec_path,
                title=f"Porównanie spektrogramów - {model_name} - Próbka {idx}",
                figsize=(18, 12),
            )

            # Generate waveform comparison if requested
            if args.save_waveforms and not args.spectrogram_only:
                waveform_path = output_dir / f"{prefix}_waveform_comparison.png"
                plot_waveform_comparison(
                    mixture=mixture_sample,
                    est_sources=est_sources_sample,
                    ref_sources=ref_sources_sample,
                    sample_rate=sample_rate,
                    output_path=waveform_path,
                    title=f"Porównanie przebiegów czasowych - {model_name} - Próbka {idx}",
                    figsize=(16, 12),
                )

            print(f"  [{idx + 1}/{num_samples}] Generated visualizations for {prefix}")

    print(f"Visualizations saved to {output_dir}")


if __name__ == "__main__":
    main()
