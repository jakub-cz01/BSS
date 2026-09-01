"""Spectrogram visualization utilities for speech separation results."""

from __future__ import annotations

from itertools import permutations
from pathlib import Path

import librosa
import librosa.display
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

matplotlib.use("Agg")


def _si_distance(est: np.ndarray, ref: np.ndarray) -> float:
    """Scale-invariant MSE: error after optimally rescaling `est` to match `ref`'s amplitude."""
    energy = np.dot(est, est) + 1e-8
    scale = np.dot(est, ref) / energy
    return float(np.mean((scale * est - ref) ** 2))


def _solve_assignment(cost: np.ndarray) -> np.ndarray:
    """Find permutation minimizing total cost; perm[j] = est index matched to ref index j."""
    n = cost.shape[0]
    try:
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(cost)
        perm = np.empty(n, dtype=int)
        perm[col_ind] = row_ind
        return perm
    except ImportError:
        best_perm, best_cost = None, np.inf
        for candidate in permutations(range(n)):
            total = sum(cost[candidate[j], j] for j in range(n))
            if total < best_cost:
                best_cost, best_perm = total, candidate
        return np.array(best_perm)


def _align_sources_to_reference(
    est_sources_np: np.ndarray, ref_sources_np: np.ndarray
) -> np.ndarray:
    """
    Reorder and rescale estimated sources to best match reference sources.

    Separation models are typically trained with permutation- and scale-invariant
    losses (e.g. SI-SDR), so the output channel order and amplitude are arbitrary.
    Before comparing/plotting, we find the permutation minimizing scale-invariant
    MSE against the references, then rescale each estimate to the reference's
    amplitude so the resulting difference plots reflect actual separation errors
    rather than an arbitrary channel swap or gain mismatch.

    Args:
        est_sources_np: Estimated sources, shape (n_speakers, n_samples)
        ref_sources_np: Reference sources, shape (n_speakers, n_samples)

    Returns:
        Aligned estimated sources, shape (n_speakers, n_samples), reordered and
        rescaled so that index j corresponds to ref_sources_np[j].
    """
    n = est_sources_np.shape[0]
    cost = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            cost[i, j] = _si_distance(est_sources_np[i], ref_sources_np[j])

    perm = _solve_assignment(cost)

    aligned = np.zeros_like(est_sources_np)
    for j in range(n):
        i = perm[j]
        energy = np.dot(est_sources_np[i], est_sources_np[i]) + 1e-8
        scale = np.dot(est_sources_np[i], ref_sources_np[j]) / energy
        aligned[j] = scale * est_sources_np[i]
    return aligned


def plot_spectrogram_comparison(
    mixture: torch.Tensor | np.ndarray,
    est_sources: torch.Tensor | np.ndarray,
    ref_sources: torch.Tensor | np.ndarray | None = None,
    sample_rate: int = 16000,
    output_path: Path | str | None = None,
    title: str = "Porównanie spektrogramów: Mieszanina vs Odseparowane Źródła",
    figsize: tuple[int, int] = (14, 12),
    dpi: int = 150,
    vmin: float = -80,
    vmax: float = 0,
) -> None:
    """
    Generate spectrogram comparison plots showing mixture and separated sources.
    Structure: Mixture row, then for each source: Reference | Estimated | Difference

    Args:
        mixture: Input mixture waveform, shape (n_samples,)
        est_sources: Estimated separated sources, shape (n_speakers, n_samples)
        ref_sources: Optional reference sources for comparison, shape (n_speakers, n_samples)
        sample_rate: Audio sample rate in Hz
        output_path: Path to save the figure. If None, displays the plot
        title: Title for the figure
        figsize: Figure size as (width, height)
        dpi: DPI for saved figure
        vmin: Minimum dB value for spectrogram colormap
        vmax: Maximum dB value for spectrogram colormap

    Returns:
        None. Saves figure to disk if output_path is provided.

    Raises:
        ValueError: If input shapes are invalid
    """
    # Convert to numpy if needed
    mixture_np = mixture.cpu().numpy() if isinstance(mixture, torch.Tensor) else mixture
    est_sources_np = est_sources.cpu().numpy() if isinstance(est_sources, torch.Tensor) else est_sources
    ref_sources_np = (
        ref_sources.cpu().numpy() if isinstance(ref_sources, torch.Tensor) else ref_sources
    )

    # Validate shapes
    if mixture_np.ndim != 1:
        raise ValueError(f"mixture must be 1D, got shape {mixture_np.shape}")
    if est_sources_np.ndim != 2:
        raise ValueError(f"est_sources must be 2D (n_speakers, n_samples), got shape {est_sources_np.shape}")
    if ref_sources_np is not None and ref_sources_np.ndim != 2:
        raise ValueError(
            f"ref_sources must be 2D (n_speakers, n_samples), got shape {ref_sources_np.shape}"
        )

    # Fix permutation/scale ambiguity: match estimated sources to references before plotting
    if ref_sources_np is not None:
        est_sources_np = _align_sources_to_reference(est_sources_np, ref_sources_np)

    n_speakers = est_sources_np.shape[0]
    # New structure: 1 row for mixture + 1 row per source (3 columns: ref, est, diff)
    n_rows = 1 + n_speakers
    n_cols = 3  # Reference | Estimated | Difference

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    # Compute spectrograms
    mixture_spec = _compute_spectrogram(mixture_np, sample_rate)
    est_specs = [_compute_spectrogram(est_sources_np[i], sample_rate) for i in range(n_speakers)]
    ref_specs = (
        [_compute_spectrogram(ref_sources_np[i], sample_rate) for i in range(n_speakers)]
        if ref_sources_np is not None
        else None
    )

    # Row 0: Mixture (span across columns)
    _plot_spectrogram(
        axes[0, 0], mixture_spec, sample_rate, "Mieszanina", vmin, vmax
    )
    # Hide columns 1 and 2 for mixture row
    axes[0, 1].set_visible(False)
    axes[0, 2].set_visible(False)

    # Rows 1+: For each source - Reference | Estimated | Difference
    diff_vmin = -30
    diff_vmax = 30

    for i in range(n_speakers):
        # Column 0: Reference source
        if ref_specs is not None:
            _plot_spectrogram(
                axes[1 + i, 0], ref_specs[i], sample_rate, f"Źródło {i + 1} (oryginalne)", vmin, vmax
            )
        else:
            axes[1 + i, 0].set_visible(False)

        # Column 1: Estimated source
        _plot_spectrogram(
            axes[1 + i, 1], est_specs[i], sample_rate, f"Źródło {i + 1} (odseparowane)", vmin, vmax
        )

        # Column 2: Difference (estimated - reference or mixture - estimated)
        if ref_specs is not None:
            diff_spec = est_specs[i] - ref_specs[i]
            diff_title = f"Różnica (Sep-Ory) {i + 1}"
        else:
            diff_spec = mixture_spec - est_specs[i]
            diff_title = f"Różnica (Mix-Sep) {i + 1}"

        _plot_spectrogram(
            axes[1 + i, 2], diff_spec, sample_rate, diff_title, vmin=diff_vmin, vmax=diff_vmax
        )

    plt.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
        print(f"Saved spectrogram comparison to {output_path}")
    else:
        plt.show()

    plt.close()


def plot_waveform_comparison(
    mixture: torch.Tensor | np.ndarray,
    est_sources: torch.Tensor | np.ndarray,
    ref_sources: torch.Tensor | np.ndarray | None = None,
    sample_rate: int = 16000,
    output_path: Path | str | None = None,
    title: str = "Porównanie przebiegów: Mieszanina vs Odseparowane Źródła",
    figsize: tuple[int, int] = (14, 12),
    dpi: int = 150,
) -> None:
    """
    Generate waveform comparison plots showing mixture and separated sources.
    Structure: Mixture row, then for each source: Reference | Estimated | Difference

    Args:
        mixture: Input mixture waveform, shape (n_samples,)
        est_sources: Estimated separated sources, shape (n_speakers, n_samples)
        ref_sources: Optional reference sources for comparison, shape (n_speakers, n_samples)
        sample_rate: Audio sample rate in Hz
        output_path: Path to save the figure. If None, displays the plot
        title: Title for the figure
        figsize: Figure size as (width, height)
        dpi: DPI for saved figure

    Returns:
        None. Saves figure to disk if output_path is provided.
    """
    # Convert to numpy if needed
    mixture_np = mixture.cpu().numpy() if isinstance(mixture, torch.Tensor) else mixture
    est_sources_np = est_sources.cpu().numpy() if isinstance(est_sources, torch.Tensor) else est_sources
    ref_sources_np = (
        ref_sources.cpu().numpy() if isinstance(ref_sources, torch.Tensor) else ref_sources
    )

    # Fix permutation/scale ambiguity: match estimated sources to references before plotting
    if ref_sources_np is not None:
        est_sources_np = _align_sources_to_reference(est_sources_np, ref_sources_np)

    n_speakers = est_sources_np.shape[0]
    # New structure: 1 row for mixture + 1 row per source (3 columns: ref, est, diff)
    n_rows = 1 + n_speakers
    n_cols = 3  # Reference | Estimated | Difference

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    time = np.arange(len(mixture_np)) / sample_rate

    # Precompute differences and a shared amplitude range so all waveforms are comparable
    diffs = []
    for i in range(n_speakers):
        if ref_sources_np is not None:
            diffs.append(est_sources_np[i] - ref_sources_np[i])
        else:
            diffs.append(mixture_np - est_sources_np[i])

    all_values = [mixture_np, est_sources_np]
    if ref_sources_np is not None:
        all_values.append(ref_sources_np)
    all_values.extend(diffs)
    y_max = max(np.max(np.abs(v)) for v in all_values) * 1.05
    y_max = max(y_max, 1e-6)

    # Row 0: Mixture (span across columns)
    axes[0, 0].plot(time, mixture_np, linewidth=0.5, color="steelblue")
    axes[0, 0].set_title("Mieszanina", fontweight="bold", fontsize=10)
    axes[0, 0].set_ylabel("Amplituda")
    axes[0, 0].set_ylim(-y_max, y_max)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 1].set_visible(False)
    axes[0, 2].set_visible(False)

    # Rows 1+: For each source - Reference | Estimated | Difference
    for i in range(n_speakers):
        # Column 0: Reference source
        if ref_sources_np is not None:
            axes[1 + i, 0].plot(time, ref_sources_np[i], linewidth=0.5, color="coral")
            axes[1 + i, 0].set_title(f"Źródło {i + 1} (oryginalne)", fontweight="bold", fontsize=10)
        else:
            axes[1 + i, 0].set_visible(False)

        # Column 1: Estimated source
        axes[1 + i, 1].plot(time, est_sources_np[i], linewidth=0.5, color="forestgreen")
        axes[1 + i, 1].set_title(f"Źródło {i + 1} (odseparowane)", fontweight="bold", fontsize=10)

        # Column 2: Difference (estimated - reference or mixture - estimated)
        if ref_sources_np is not None:
            diff_title = f"Różnica (Sep-Ory) {i + 1}"
        else:
            diff_title = f"Różnica (Mix-Sep) {i + 1}"

        axes[1 + i, 2].plot(time, diffs[i], linewidth=0.5, color="darkred")
        axes[1 + i, 2].set_title(diff_title, fontweight="bold", fontsize=10)

        # Set y-labels and shared amplitude range
        for col in range(n_cols):
            if axes[1 + i, col].get_visible():
                axes[1 + i, col].set_ylabel("Amplituda", fontsize=9)
                axes[1 + i, col].set_ylim(-y_max, y_max)
                axes[1 + i, col].grid(True, alpha=0.3)

    # Set x-labels on bottom row
    axes[-1, 0].set_xlabel("Czas (s)", fontsize=9)
    axes[-1, 1].set_xlabel("Czas (s)", fontsize=9)
    axes[-1, 2].set_xlabel("Czas (s)", fontsize=9)

    plt.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
        print(f"Saved waveform comparison to {output_path}")
    else:
        plt.show()

    plt.close()


def _compute_spectrogram(waveform: np.ndarray, sample_rate: int, n_fft: int = 512) -> np.ndarray:
    """
    Compute log magnitude spectrogram using librosa.

    Args:
        waveform: Input waveform, shape (n_samples,)
        sample_rate: Sample rate in Hz
        n_fft: FFT window size

    Returns:
        Log magnitude spectrogram in dB, shape (n_mels, time_steps)
    """
    # Compute mel-spectrogram
    S = librosa.feature.melspectrogram(y=waveform, sr=sample_rate, n_fft=n_fft, n_mels=128)
    S_db = librosa.power_to_db(S, ref=np.max)
    return S_db


def _plot_spectrogram(
    ax,
    spectrogram: np.ndarray,
    sample_rate: int,
    title: str = "",
    vmin: float = -80,
    vmax: float = 0,
):
    """
    Plot a spectrogram on the given axis.

    Args:
        ax: Matplotlib axis to plot on
        spectrogram: Log magnitude spectrogram in dB
        sample_rate: Sample rate in Hz
        title: Title for the subplot
        vmin: Minimum dB value for colormap
        vmax: Maximum dB value for colormap

    Returns:
        Image object from imshow
    """
    img = librosa.display.specshow(
        spectrogram, sr=sample_rate, x_axis="time", y_axis="mel", ax=ax, vmin=vmin, vmax=vmax
    )
    ax.set_title(title, fontweight="bold", fontsize=10)
    plt.colorbar(img, ax=ax, format="%+2.0f dB")
    return img
