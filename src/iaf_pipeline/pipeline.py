from __future__ import annotations

from pathlib import Path

import pandas as pd

from iaf_pipeline.config import PipelineConfig
from iaf_pipeline.data import (
    average_psd_across_channels,
    extract_eyes_closed_segments,
    load_alphawaves_subject,
)
from iaf_pipeline.estimate import estimate_all_iaf, recommended_iaf
from iaf_pipeline.plots import plot_segment_report
from iaf_pipeline.preprocess import preprocess_raw
from iaf_pipeline.psd import compute_channel_psd
from iaf_pipeline.scores import compute_band_scores, personalized_vs_fixed_ratio
from iaf_pipeline.session import save_session_reports


def default_subjects(limit: int | None = None) -> list[int]:
    subjects = list(range(1, 21))
    if limit is not None:
        return subjects[:limit]
    return subjects


def run_pipeline(
    config: PipelineConfig,
    subjects: list[int],
    *,
    demo: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = config.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    iaf_rows: list[dict[str, object]] = []
    score_rows: list[dict[str, object]] = []

    for subject in subjects:
        raw = load_alphawaves_subject(subject, demo=demo)
        segments = extract_eyes_closed_segments(raw, config, subject)

        for segment in segments:
            processed = preprocess_raw(segment.raw, config)
            freqs, psd_by_channel = compute_channel_psd(
                processed,
                config,
                [name for name in config.channels if name in processed.ch_names],
            )
            psd = average_psd_across_channels(freqs, psd_by_channel)
            iaf_results = estimate_all_iaf(freqs, psd, config)
            iaf_hz = recommended_iaf(iaf_results)
            band_scores = compute_band_scores(freqs, psd, iaf_hz, config)
            ratio = personalized_vs_fixed_ratio(band_scores)

            for result in iaf_results:
                iaf_rows.append(
                    {
                        "subject": subject,
                        "segment_id": segment.segment_id,
                        "start_s": segment.start_s,
                        "stop_s": segment.stop_s,
                        "method": result.method,
                        "iaf_hz": result.iaf_hz,
                        "confidence": result.confidence,
                        **result.details,
                    }
                )

            personalized = next(item for item in band_scores if item.band_name == "personalized_upper_alpha")
            fixed = next(item for item in band_scores if item.band_name == "fixed_10_12_hz")
            score_rows.append(
                {
                    "subject": subject,
                    "segment_id": segment.segment_id,
                    "recommended_iaf_hz": iaf_hz,
                    "personalized_fmin": personalized.fmin,
                    "personalized_fmax": personalized.fmax,
                    "personalized_power": personalized.power,
                    "fixed_fmin": fixed.fmin,
                    "fixed_fmax": fixed.fmax,
                    "fixed_power": fixed.power,
                    "personalized_to_fixed_ratio": ratio,
                }
            )

            figure_path = figures_dir / f"subject_{subject:02d}_segment_{segment.segment_id:02d}.png"
            plot_segment_report(
                freqs=freqs,
                psd=psd,
                iaf_results=iaf_results,
                recommended_iaf_hz=iaf_hz,
                band_scores=band_scores,
                config=config,
                subject=subject,
                segment_id=segment.segment_id,
                output_path=figure_path,
            )

    iaf_df = pd.DataFrame(iaf_rows)
    score_df = pd.DataFrame(score_rows)
    iaf_df.to_csv(config.output_dir / "iaf_results.csv", index=False)
    score_df.to_csv(config.output_dir / "band_scores.csv", index=False)
    save_session_reports(score_df, config.output_dir)
    return iaf_df, score_df


def summarize_scores(score_df: pd.DataFrame) -> dict[str, float]:
    if score_df.empty:
        return {}
    better_personalized = (score_df["personalized_to_fixed_ratio"] > 1.0).mean()
    return {
        "segments": float(len(score_df)),
        "mean_personalized_to_fixed_ratio": float(score_df["personalized_to_fixed_ratio"].mean()),
        "fraction_personalized_better": float(better_personalized),
        "mean_recommended_iaf_hz": float(score_df["recommended_iaf_hz"].mean()),
    }
