from __future__ import annotations

from pathlib import Path

import pandas as pd

TARGET_FRACTION = 0.75


def build_session_reports(scores: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-subject session metrics: baseline vs training blocks."""
    if scores.empty:
        return pd.DataFrame()

    reports: list[dict[str, object]] = []

    for subject, group in scores.groupby("subject"):
        ordered = group.sort_values("segment_id").reset_index(drop=True)
        if ordered.empty:
            continue

        calibration = ordered.iloc[0]
        training = ordered.iloc[1:] if len(ordered) > 1 else ordered.iloc[0:0]

        locked_iaf = float(calibration["recommended_iaf_hz"])
        baseline_power = float(calibration["personalized_power"])
        baseline_fixed = float(calibration["fixed_power"])

        if training.empty:
            mean_train_power = baseline_power
            mean_train_fixed = baseline_fixed
            on_target_rate = 1.0 if baseline_power > 0 else 0.0
            n_training_blocks = 0
        else:
            best_power = float(ordered["personalized_power"].max())
            target_power = best_power * TARGET_FRACTION
            on_target = training["personalized_power"] >= target_power
            mean_train_power = float(training["personalized_power"].mean())
            mean_train_fixed = float(training["fixed_power"].mean())
            on_target_rate = float(on_target.mean())
            n_training_blocks = int(len(training))

        lift_pct = ((mean_train_power - baseline_power) / baseline_power * 100) if baseline_power > 0 else 0.0
        fixed_lift_pct = ((mean_train_fixed - baseline_fixed) / baseline_fixed * 100) if baseline_fixed > 0 else 0.0

        personalized_better = (ordered["personalized_to_fixed_ratio"] > 1.0).mean()

        reports.append(
            {
                "subject": int(subject),
                "locked_iaf_hz": locked_iaf,
                "training_band": f"{locked_iaf:.1f}–{locked_iaf + 2:.1f} Hz",
                "baseline_personalized_power": baseline_power,
                "baseline_fixed_power": baseline_fixed,
                "mean_training_personalized_power": mean_train_power,
                "mean_training_fixed_power": mean_train_fixed,
                "alpha_lift_pct": lift_pct,
                "fixed_band_lift_pct": fixed_lift_pct,
                "on_target_rate": on_target_rate,
                "n_calibration_blocks": 1,
                "n_training_blocks": n_training_blocks,
                "personalized_better_fraction": float(personalized_better),
                "mean_personalized_to_fixed_ratio": float(ordered["personalized_to_fixed_ratio"].mean()),
            }
        )

    return pd.DataFrame(reports).sort_values("subject").reset_index(drop=True)


def save_session_reports(scores: pd.DataFrame, output_dir: Path) -> Path:
    report_df = build_session_reports(scores)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "session_report.csv"
    report_df.to_csv(path, index=False)
    return path
