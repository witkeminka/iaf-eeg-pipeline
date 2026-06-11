from __future__ import annotations

import mne
import numpy as np

from iaf_pipeline.config import PipelineConfig


def compute_channel_psd(
    raw: mne.io.BaseRaw,
    config: PipelineConfig,
    channels: list[str],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    missing = [name for name in channels if name not in raw.ch_names]
    if missing:
        raise ValueError(f"Missing channels in recording: {missing}")

    spectrum = raw.compute_psd(
        method=config.psd_method,
        fmin=config.psd_fmin,
        fmax=config.psd_fmax,
        n_fft=config.psd_n_fft,
        picks=channels,
        verbose=False,
    )
    freqs = spectrum.freqs
    data = spectrum.get_data()
    psd_by_channel = {name: data[index] for index, name in enumerate(channels)}
    return freqs, psd_by_channel
