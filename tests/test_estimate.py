import numpy as np

from iaf_pipeline.config import PipelineConfig
from iaf_pipeline.estimate import estimate_all_iaf, recommended_iaf
from iaf_pipeline.scores import compute_band_scores, personalized_vs_fixed_ratio


def _config() -> PipelineConfig:
    return PipelineConfig(
        dataset="alphawaves",
        channels=["O1", "O2", "Oz", "Pz"],
        alpha_search_fmin=7.0,
        alpha_search_fmax=13.0,
        l_freq=1.0,
        h_freq=40.0,
        notch=None,
        psd_method="welch",
        psd_fmin=1.0,
        psd_fmax=40.0,
        psd_n_fft=512,
        eyes_closed_event_id=1,
        fixed_band_fmin=10.0,
        fixed_band_fmax=12.0,
        upper_alpha_offset_hz=2.0,
        output_dir=__import__("pathlib").Path("outputs"),
    )


def test_gaussian_iaf_near_true_peak():
    config = _config()
    freqs = np.linspace(1, 40, 400)
    true_iaf = 10.5
    psd = np.exp(-0.5 * ((freqs - true_iaf) / 0.8) ** 2) + 0.01

    results = estimate_all_iaf(freqs, psd, config)
    recommended = recommended_iaf(results)

    assert abs(recommended - true_iaf) < 0.5
    scores = compute_band_scores(freqs, psd, recommended, config)
    assert personalized_vs_fixed_ratio(scores) > 0
