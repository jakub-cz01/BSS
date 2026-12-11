"""Pre-rendered Libri2Mix mixtures (validation / test), read from the official
LibriMix metadata CSV (`mixture_ID,mixture_path,source_1_path,source_2_path,...`)."""

from __future__ import annotations

import csv

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from ..paths import resolve


class Libri2MixEval(Dataset):
    """Full-length utterances, no cropping. Use with batch_size=1."""

    def __init__(self, metadata_csv: str, max_items: int | None = None, subset_seed: int | None = None) -> None:
        with open(resolve(metadata_csv), newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for row in rows:
            for key in ("mixture_path", "source_1_path", "source_2_path", "noise_path"):
                if row.get(key):
                    row[key] = resolve(row[key])
        if max_items is not None and max_items < len(rows):
            if subset_seed is None:
                rows = rows[:max_items]
            else:
                pick = np.random.default_rng(subset_seed).choice(len(rows), size=max_items, replace=False)
                rows = [rows[i] for i in sorted(pick)]
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        row = self.rows[index]
        mix, _ = sf.read(row["mixture_path"], dtype="float32")
        s1, _ = sf.read(row["source_1_path"], dtype="float32")
        s2, _ = sf.read(row["source_2_path"], dtype="float32")
        n = min(len(mix), len(s1), len(s2))
        sources = np.stack([s1[:n], s2[:n]])
        return torch.from_numpy(mix[:n]), torch.from_numpy(sources), row["mixture_ID"]


def collate_single(batch):
    mix, src, ids = zip(*batch)
    return torch.stack(mix), torch.stack(src), list(ids)
