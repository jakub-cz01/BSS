from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bss.data import Libri2MixEvalDataset
from bss.models import build_model, model_label


def si_snr(estimate: torch.Tensor, reference: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    estimate = estimate - torch.mean(estimate)
    reference = reference - torch.mean(reference)
    reference_energy = torch.sum(reference**2) + eps
    projection = torch.sum(estimate * reference) * reference / reference_energy
    noise = estimate - projection
    ratio = (torch.sum(projection**2) + eps) / (torch.sum(noise**2) + eps)
    return 10.0 * torch.log10(ratio + eps)


def best_perm_sisnr(est_sources: torch.Tensor, ref_sources: torch.Tensor) -> torch.Tensor:
    # Only 2 speakers, so just compare both possible pairings directly instead
    # of a general assignment solver.
    est_12 = si_snr(est_sources[0], ref_sources[0]) + si_snr(est_sources[1], ref_sources[1])
    est_21 = si_snr(est_sources[0], ref_sources[1]) + si_snr(est_sources[1], ref_sources[0])
    return torch.maximum(est_12, est_21) / 2.0


def compute_sisnri(est_sources: torch.Tensor, ref_sources: torch.Tensor, mixture: torch.Tensor) -> torch.Tensor:
    # SI-SNR improvement: separated quality minus the "do nothing" baseline
    # (treating the raw mixture itself as the estimate for each speaker).
    separated = best_perm_sisnr(est_sources, ref_sources)
    baseline_s1 = si_snr(mixture, ref_sources[0])
    baseline_s2 = si_snr(mixture, ref_sources[1])
    baseline = (baseline_s1 + baseline_s2) / 2.0
    return separated - baseline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate speech separation model on Libri2Mix test manifest")
    parser.add_argument("--config", type=str, required=True, help="Path to training config YAML")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--output", type=str, default="exp/eval_metrics.json", help="Where to save eval metrics")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    print(f"Using model: {model_label(config)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = Libri2MixEvalDataset(
        manifest_path=config["data"]["test_manifest"],
        sample_rate=config["data"]["sample_rate"],
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=1)

    model = build_model(config).to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    sisnri_values: list[float] = []
    with torch.no_grad():
        for mixture, ref_sources in tqdm(loader, desc="Evaluating"):
            mixture = mixture.to(device)
            ref_sources = ref_sources.to(device)
            est_sources = model(mixture)

            max_len = min(est_sources.shape[-1], ref_sources.shape[-1], mixture.shape[-1])
            est_sources = est_sources[..., :max_len]
            ref_sources = ref_sources[..., :max_len]
            mixture = mixture[..., :max_len]

            sample_sisnri = compute_sisnri(est_sources[0], ref_sources[0], mixture[0])
            sisnri_values.append(float(sample_sisnri.item()))

    result = {
        "num_samples": len(sisnri_values),
        "mean_sisnri_db": float(sum(sisnri_values) / max(len(sisnri_values), 1)),
        "min_sisnri_db": float(min(sisnri_values) if sisnri_values else 0.0),
        "max_sisnri_db": float(max(sisnri_values) if sisnri_values else 0.0),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
