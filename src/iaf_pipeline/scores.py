from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from iaf_pipeline.config import PipelineConfig


@dataclass(frozen=True)
class BandScore:
    band_name: str
    fmin: float
    fmax: float
    power: float


def band_power(freqs: np.ndarray, psd: np.ndarray, fmin: float, fmax: float) -> float:
    mask = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(mask):
        return 0.0
    return float(np.trapezoid(psd[mask], freqs[mask]))


def personalized_upper_alpha_band(iaf_hz: float, config: PipelineConfig) -> tuple[float, float]:
    return iaf_hz, iaf_hz + config.upper_alpha_offset_hz


def compute_band_scores(
    freqs: np.ndarray,
    psd: np.ndarray,
    iaf_hz: float,
    config: PipelineConfig,
) -> list[BandScore]:
    personalized_fmin, personalized_fmax = personalized_upper_alpha_band(iaf_hz, config)
    return [
        BandScore(
            band_name="personalized_upper_alpha",
            fmin=personalized_fmin,
            fmax=personalized_fmax,
            power=band_power(freqs, psd, personalized_fmin, personalized_fmax),
        ),
        BandScore(
            band_name="fixed_10_12_hz",
            fmin=config.fixed_band_fmin,
            fmax=config.fixed_band_fmax,
            power=band_power(freqs, psd, config.fixed_band_fmin, config.fixed_band_fmax),
        ),
    ]


def personalized_vs_fixed_ratio(scores: list[BandScore]) -> float:
    personalized = next(item for item in scores if item.band_name == "personalized_upper_alpha")
    fixed = next(item for item in scores if item.band_name == "fixed_10_12_hz")
    if fixed.power <= 0:
        return float("inf")
    return personalized.power / fixed.power
