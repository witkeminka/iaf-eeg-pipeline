from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from iaf_pipeline.config import PipelineConfig
from iaf_pipeline.estimate import IAFResult
from iaf_pipeline.scores import BandScore


def plot_segment_report(
    freqs: np.ndarray,
    psd: np.ndarray,
    iaf_results: list[IAFResult],
    recommended_iaf_hz: float,
    band_scores: list[BandScore],
    config: PipelineConfig,
    subject: int,
    segment_id: int,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax_psd = axes[0]
    ax_psd.semilogy(freqs, psd, color="#1f4e79", linewidth=1.5)
    ax_psd.axvspan(
        config.alpha_search_fmin,
        config.alpha_search_fmax,
        color="#d9e8f5",
        alpha=0.5,
        label="Alpha search band",
    )
    for result in iaf_results:
        ax_psd.axvline(
            result.iaf_hz,
            linestyle="--",
            linewidth=1.2,
            label=f"{result.method}: {result.iaf_hz:.2f} Hz",
        )
    ax_psd.axvline(
        recommended_iaf_hz,
        color="#c0392b",
        linewidth=2.0,
        label=f"Recommended IAF: {recommended_iaf_hz:.2f} Hz",
    )
    personalized = next(item for item in band_scores if item.band_name == "personalized_upper_alpha")
    fixed = next(item for item in band_scores if item.band_name == "fixed_10_12_hz")
    ax_psd.axvspan(personalized.fmin, personalized.fmax, color="#27ae60", alpha=0.15, label="Personalized band")
    ax_psd.axvspan(fixed.fmin, fixed.fmax, color="#f39c12", alpha=0.15, label="Fixed 10–12 Hz")
    ax_psd.set_xlim(config.psd_fmin, config.psd_fmax)
    ax_psd.set_xlabel("Frequency (Hz)")
    ax_psd.set_ylabel("Power")
    ax_psd.set_title(f"Subject {subject:02d} | Eyes-closed segment {segment_id}")
    ax_psd.legend(fontsize=8, loc="upper right")

    ax_bar = axes[1]
    names = ["Personalized\nupper alpha", "Fixed\n10–12 Hz"]
    values = [personalized.power, fixed.power]
    colors = ["#27ae60", "#f39c12"]
    ax_bar.bar(names, values, color=colors)
    ratio = personalized.power / fixed.power if fixed.power > 0 else np.nan
    ax_bar.set_title(f"Band power comparison (ratio={ratio:.2f})")
    ax_bar.set_ylabel("Integrated PSD power")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
