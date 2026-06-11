from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit

from iaf_pipeline.config import PipelineConfig


@dataclass(frozen=True)
class IAFResult:
    method: str
    iaf_hz: float
    confidence: str
    details: dict[str, float]


def _alpha_mask(freqs: np.ndarray, config: PipelineConfig) -> np.ndarray:
    return (freqs >= config.alpha_search_fmin) & (freqs <= config.alpha_search_fmax)


def _gaussian(freqs: np.ndarray, mu: float, sigma: float, amp: float, offset: float) -> np.ndarray:
    return offset + amp * np.exp(-0.5 * ((freqs - mu) / sigma) ** 2)


def estimate_iaf_peak_max(
    freqs: np.ndarray,
    psd: np.ndarray,
    config: PipelineConfig,
) -> IAFResult:
    mask = _alpha_mask(freqs, config)
    band_freqs = freqs[mask]
    band_psd = psd[mask]
    peak_index = int(np.argmax(band_psd))
    peak_freq = float(band_freqs[peak_index])
    peak_power = float(band_psd[peak_index])
    median_power = float(np.median(band_psd))
    prominence = peak_power / max(median_power, 1e-12)
    confidence = "high" if prominence >= 1.5 else "low"

    return IAFResult(
        method="peak_max",
        iaf_hz=peak_freq,
        confidence=confidence,
        details={
            "peak_power": peak_power,
            "prominence_ratio": prominence,
        },
    )


def estimate_iaf_gaussian(
    freqs: np.ndarray,
    psd: np.ndarray,
    config: PipelineConfig,
) -> IAFResult:
    mask = _alpha_mask(freqs, config)
    band_freqs = freqs[mask]
    band_psd = psd[mask]
    peak_index = int(np.argmax(band_psd))
    initial_mu = float(band_freqs[peak_index])
    initial_amp = float(band_psd[peak_index] - band_psd.min())
    initial_offset = float(band_psd.min())
    p0 = [initial_mu, 1.0, max(initial_amp, 1e-12), initial_offset]
    bounds = (
        [config.alpha_search_fmin, 0.2, 0.0, 0.0],
        [config.alpha_search_fmax, 4.0, np.inf, np.inf],
    )

    try:
        params, _ = curve_fit(
            _gaussian,
            band_freqs,
            band_psd,
            p0=p0,
            bounds=bounds,
            maxfev=10_000,
        )
        mu, sigma, amp, offset = params
        fitted = _gaussian(band_freqs, mu, sigma, amp, offset)
        ss_res = float(np.sum((band_psd - fitted) ** 2))
        ss_tot = float(np.sum((band_psd - band_psd.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        confidence = "high" if r2 >= 0.6 and amp > 0 else "low"
        return IAFResult(
            method="gaussian_fit",
            iaf_hz=float(mu),
            confidence=confidence,
            details={
                "r2": r2,
                "sigma_hz": float(sigma),
                "amplitude": float(amp),
            },
        )
    except RuntimeError:
        fallback = estimate_iaf_peak_max(freqs, psd, config)
        return IAFResult(
            method="gaussian_fit",
            iaf_hz=fallback.iaf_hz,
            confidence="low",
            details={"r2": 0.0, "fit_failed": 1.0},
        )


def estimate_all_iaf(
    freqs: np.ndarray,
    psd: np.ndarray,
    config: PipelineConfig,
) -> list[IAFResult]:
    return [
        estimate_iaf_peak_max(freqs, psd, config),
        estimate_iaf_gaussian(freqs, psd, config),
    ]


def recommended_iaf(results: list[IAFResult]) -> float:
    gaussian = next((item for item in results if item.method == "gaussian_fit"), None)
    if gaussian and gaussian.confidence == "high":
        return gaussian.iaf_hz
    peak = next(item for item in results if item.method == "peak_max")
    return peak.iaf_hz
