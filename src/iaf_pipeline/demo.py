from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from iaf_pipeline.config import PipelineConfig
from iaf_pipeline.data import average_psd_across_channels, extract_eyes_closed_segments, load_alphawaves_subject
from iaf_pipeline.estimate import estimate_all_iaf, recommended_iaf
from iaf_pipeline.preprocess import preprocess_raw
from iaf_pipeline.psd import compute_channel_psd
from iaf_pipeline.scores import compute_band_scores, personalized_vs_fixed_ratio


def generate_walkthrough_figure(config: PipelineConfig, output_path: Path) -> Path:
    """Single-page visual story of the pipeline on one demo segment."""
    raw = load_alphawaves_subject(1, demo=True)
    segment = extract_eyes_closed_segments(raw, config, subject=1)[0]
    processed = preprocess_raw(segment.raw, config)
    channels = [name for name in config.channels if name in processed.ch_names]
    freqs, psd_by_channel = compute_channel_psd(processed, config, channels)
    psd = average_psd_across_channels(freqs, psd_by_channel)
    iaf_results = estimate_all_iaf(freqs, psd, config)
    iaf_hz = recommended_iaf(iaf_results)
    band_scores = compute_band_scores(freqs, psd, iaf_hz, config)
    ratio = personalized_vs_fixed_ratio(band_scores)
    personalized = next(item for item in band_scores if item.band_name == "personalized_upper_alpha")
    fixed = next(item for item in band_scores if item.band_name == "fixed_10_12_hz")

    fig = plt.figure(figsize=(14, 10))
    fig.patch.set_facecolor("#f7f9fc")
    grid = fig.add_gridspec(3, 3, height_ratios=[0.55, 1.2, 1.0], hspace=0.45, wspace=0.35)

    ax_flow = fig.add_subplot(grid[0, :])
    ax_flow.set_xlim(0, 10)
    ax_flow.set_ylim(0, 1)
    ax_flow.axis("off")
    ax_flow.set_title("IAF EEG Pipeline — How it works", fontsize=16, fontweight="bold", pad=12)

    steps = [
        ("1. Load EEG", "#3498db"),
        ("2. Eyes closed", "#9b59b6"),
        ("3. PSD", "#1abc9c"),
        ("4. Find IAF", "#e67e22"),
        ("5. Personal band", "#27ae60"),
        ("6. vs Fixed 10–12", "#e74c3c"),
    ]
    for index, (label, color) in enumerate(steps):
        x = 0.4 + index * 1.55
        box = mpatches.FancyBboxPatch(
            (x, 0.25),
            1.25,
            0.5,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            linewidth=0,
            facecolor=color,
            alpha=0.9,
        )
        ax_flow.add_patch(box)
        ax_flow.text(x + 0.62, 0.5, label, ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        if index < len(steps) - 1:
            ax_flow.annotate("", xy=(x + 1.35, 0.5), xytext=(x + 1.25, 0.5), arrowprops=dict(arrowstyle="->", color="#555", lw=1.5))

    ax_psd = fig.add_subplot(grid[1, :2])
    ax_psd.semilogy(freqs, psd, color="#1f4e79", linewidth=2)
    ax_psd.axvspan(config.alpha_search_fmin, config.alpha_search_fmax, color="#d9e8f5", alpha=0.6)
    ax_psd.axvline(iaf_hz, color="#c0392b", linewidth=2.5, label=f"IAF = {iaf_hz:.2f} Hz")
    ax_psd.axvspan(personalized.fmin, personalized.fmax, color="#27ae60", alpha=0.2, label="Personalized [IAF, IAF+2]")
    ax_psd.axvspan(fixed.fmin, fixed.fmax, color="#f39c12", alpha=0.2, label="Fixed [10, 12] Hz")
    ax_psd.set_xlim(5, 20)
    ax_psd.set_xlabel("Frequency (Hz)")
    ax_psd.set_ylabel("Power")
    ax_psd.set_title("Step 4–5: Spectrum + individualized alpha band", fontweight="bold")
    ax_psd.legend(loc="upper right", fontsize=8)

    ax_text = fig.add_subplot(grid[1, 2])
    ax_text.axis("off")
    ax_text.set_title("Neurofeedback takeaway", fontweight="bold")
    takeaway = (
        f"Recommended IAF\n{iaf_hz:.2f} Hz\n\n"
        f"Train here:\n{personalized.fmin:.1f}–{personalized.fmax:.1f} Hz\n\n"
        f"Not everyone peaks\nat 10 Hz.\n\n"
        f"Personalized capture\nis {ratio:.2f}× the\nfixed 10–12 Hz band."
    )
    ax_text.text(
        0.05,
        0.95,
        takeaway,
        va="top",
        fontsize=11,
        family="monospace",
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="#ccd6e0"),
    )

    ax_bar = fig.add_subplot(grid[2, 0])
    ax_bar.bar(
        ["Personalized\nupper alpha", "Fixed\n10–12 Hz"],
        [personalized.power, fixed.power],
        color=["#27ae60", "#f39c12"],
    )
    ax_bar.set_title("Band power (Step 6)", fontweight="bold")
    ax_bar.set_ylabel("Integrated power")

    ax_iaf_dist = fig.add_subplot(grid[2, 1])
    demo_iafs = [9.0, 9.4, 10.1, 10.6, 11.2]
    ax_iaf_dist.barh([f"Subj {i+1}" for i in range(len(demo_iafs))], demo_iafs, color="#8e44ad")
    ax_iaf_dist.axvline(10.0, color="#f39c12", linestyle="--", label="Fixed center (10 Hz)")
    ax_iaf_dist.set_xlabel("IAF (Hz)")
    ax_iaf_dist.set_title("Why personalize? (demo subjects)", fontweight="bold")
    ax_iaf_dist.legend(fontsize=8)

    ax_ratio = fig.add_subplot(grid[2, 2])
    ratios = [3.3, 1.4, 0.9, 1.1, 0.8]
    colors = ["#27ae60" if value > 1 else "#e74c3c" for value in ratios]
    ax_ratio.bar(range(1, 6), ratios, color=colors)
    ax_ratio.axhline(1.0, color="#2c3e50", linestyle="--")
    ax_ratio.set_xlabel("Subject")
    ax_ratio.set_ylabel("Personalized / fixed")
    ax_ratio.set_title("Who benefits from IAF bands?", fontweight="bold")

    fig.text(
        0.5,
        0.01,
        "Demo data (synthetic). Run `iaf-pipeline run` on Alpha Waves for real EEG.",
        ha="center",
        fontsize=9,
        color="#666",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path
