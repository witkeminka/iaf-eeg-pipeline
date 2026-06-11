from __future__ import annotations

import json
from pathlib import Path

from iaf_pipeline.config import PipelineConfig
from iaf_pipeline.data import average_psd_across_channels
from iaf_pipeline.estimate import estimate_all_iaf, recommended_iaf
from iaf_pipeline.file_io import load_raw_file, pick_available_channels
from iaf_pipeline.plots import plot_segment_report
from iaf_pipeline.preprocess import preprocess_raw
from iaf_pipeline.psd import compute_channel_psd
from iaf_pipeline.scores import compute_band_scores, personalized_vs_fixed_ratio


def run_iaf_on_file(
    file_path: str | Path,
    config: PipelineConfig,
    *,
    tmin: float | None = 0.0,
    tmax: float | None = None,
    label: str | None = None,
) -> dict[str, object]:
    """
    Estimate IAF from any eyes-closed (or resting) EEG file.

    Crop with tmin/tmax to the eyes-closed window before calling.
    """
    raw = load_raw_file(file_path)
    duration = float(raw.times[-1])

    start = 0.0 if tmin is None else max(0.0, tmin)
    stop = duration if tmax is None else min(duration, tmax)
    if stop - start < config.min_segment_s:
        raise ValueError(
            f"Segment too short ({stop - start:.1f}s). "
            f"Need at least {config.min_segment_s}s of eyes-closed EEG."
        )

    cropped = raw.copy().crop(tmin=start, tmax=stop)
    channels = pick_available_channels(cropped, config.channels)
    processed = preprocess_raw(cropped, config)

    freqs, psd_by_channel = compute_channel_psd(processed, config, channels)
    psd = average_psd_across_channels(freqs, psd_by_channel)
    iaf_results = estimate_all_iaf(freqs, psd, config)
    iaf_hz = recommended_iaf(iaf_results)
    band_scores = compute_band_scores(freqs, psd, iaf_hz, config)
    ratio = personalized_vs_fixed_ratio(band_scores)

    personalized = next(item for item in band_scores if item.band_name == "personalized_upper_alpha")
    fixed = next(item for item in band_scores if item.band_name == "fixed_10_12_hz")

    stem = label or Path(file_path).stem
    out_dir = config.output_dir / "custom"
    out_dir.mkdir(parents=True, exist_ok=True)
    figure_path = out_dir / f"{stem}_iaf.png"

    plot_segment_report(
        freqs=freqs,
        psd=psd,
        iaf_results=iaf_results,
        recommended_iaf_hz=iaf_hz,
        band_scores=band_scores,
        config=config,
        subject=0,
        segment_id=0,
        output_path=figure_path,
    )

    result: dict[str, object] = {
        "file": str(Path(file_path).resolve()),
        "label": stem,
        "tmin_s": start,
        "tmax_s": stop,
        "channels_used": channels,
        "recommended_iaf_hz": iaf_hz,
        "training_band_hz": [personalized.fmin, personalized.fmax],
        "personalized_power": personalized.power,
        "fixed_power": fixed.power,
        "personalized_to_fixed_ratio": ratio,
        "methods": [
            {
                "method": item.method,
                "iaf_hz": item.iaf_hz,
                "confidence": item.confidence,
                **item.details,
            }
            for item in iaf_results
        ],
        "figure": str(figure_path),
    }

    json_path = out_dir / f"{stem}_iaf.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["json"] = str(json_path)
    return result
