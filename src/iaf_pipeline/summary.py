from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_summary_dashboard(
    iaf_df: pd.DataFrame,
    score_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    if iaf_df.empty or score_df.empty:
        raise ValueError("Need non-empty IAF and band-score tables to plot summary.")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("IAF Neurofeedback Pipeline — Summary", fontsize=14, fontweight="bold")

    peak_df = iaf_df[iaf_df["method"] == "peak_max"].copy()
    subject_iaf = peak_df.groupby("subject", as_index=False)["iaf_hz"].mean()

    ax_iaf = axes[0, 0]
    bars = ax_iaf.bar(
        subject_iaf["subject"].astype(str),
        subject_iaf["iaf_hz"],
        color="#1f4e79",
        edgecolor="white",
    )
    ax_iaf.axhline(subject_iaf["iaf_hz"].mean(), color="#c0392b", linestyle="--", label="Mean IAF")
    ax_iaf.set_xlabel("Subject")
    ax_iaf.set_ylabel("IAF (Hz)")
    ax_iaf.set_title("Mean Individual Alpha Frequency")
    ax_iaf.legend()

    for bar, value in zip(bars, subject_iaf["iaf_hz"], strict=True):
        ax_iaf.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax_ratio = axes[0, 1]
    colors = ["#27ae60" if ratio > 1 else "#e74c3c" for ratio in score_df["personalized_to_fixed_ratio"]]
    ax_ratio.bar(
        np.arange(len(score_df)),
        score_df["personalized_to_fixed_ratio"],
        color=colors,
        edgecolor="white",
    )
    ax_ratio.axhline(1.0, color="#2c3e50", linestyle="--", linewidth=1.2, label="Equal power")
    ax_ratio.set_xlabel("Eyes-closed segment")
    ax_ratio.set_ylabel("Personalized / fixed power")
    ax_ratio.set_title("Upper-alpha capture: personalized vs fixed 10–12 Hz")
    ax_ratio.legend()

    ax_scatter = axes[1, 0]
    ax_scatter.scatter(
        score_df["recommended_iaf_hz"],
        score_df["personalized_to_fixed_ratio"],
        c=score_df["subject"],
        cmap="viridis",
        s=70,
        edgecolors="white",
        linewidths=0.6,
    )
    ax_scatter.axhline(1.0, color="#2c3e50", linestyle="--", linewidth=1.0)
    ax_scatter.set_xlabel("Recommended IAF (Hz)")
    ax_scatter.set_ylabel("Personalized / fixed ratio")
    ax_scatter.set_title("IAF vs benefit of personalization")

    ax_hist = axes[1, 1]
    ax_hist.hist(peak_df["iaf_hz"], bins=12, color="#8e44ad", edgecolor="white", alpha=0.9)
    ax_hist.axvline(10.0, color="#f39c12", linestyle="--", linewidth=2, label="Fixed band center (10 Hz)")
    ax_hist.axvline(peak_df["iaf_hz"].mean(), color="#c0392b", linestyle="-", linewidth=2, label="Mean IAF")
    ax_hist.set_xlabel("IAF (Hz)")
    ax_hist.set_ylabel("Segment count")
    ax_hist.set_title("IAF distribution (all eyes-closed segments)")
    ax_hist.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def load_outputs(output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    iaf_path = output_dir / "iaf_results.csv"
    score_path = output_dir / "band_scores.csv"
    if not iaf_path.exists() or not score_path.exists():
        raise FileNotFoundError(
            f"Missing outputs in {output_dir}. Run `iaf-pipeline run --demo --limit 5` first."
        )
    return pd.read_csv(iaf_path), pd.read_csv(score_path)
