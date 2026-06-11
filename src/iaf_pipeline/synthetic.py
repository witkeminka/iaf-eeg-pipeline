from __future__ import annotations

import mne
import numpy as np


CHANNELS = [
    "Fp1",
    "Fp2",
    "Fc5",
    "Fz",
    "Fc6",
    "T7",
    "Cz",
    "T8",
    "P7",
    "P3",
    "Pz",
    "P4",
    "P8",
    "O1",
    "Oz",
    "O2",
]


def create_synthetic_alphawaves_raw(subject: int, sfreq: float = 512.0) -> mne.io.BaseRaw:
    """Synthetic eyes open/closed recording for offline pipeline testing."""
    rng = np.random.default_rng(subject)
    iaf_hz = 9.0 + (subject % 7) * 0.4
    block_s = 10.0
    n_blocks = 10
    duration_s = block_s * n_blocks
    n_samples = int(duration_s * sfreq)
    times = np.arange(n_samples) / sfreq

    data = rng.normal(0.0, 5e-6, size=(len(CHANNELS), n_samples))
    stim = np.zeros(n_samples)

    eyes_closed_index = 0
    for block in range(n_blocks):
        start = int(block * block_s * sfreq)
        stop = int((block + 1) * block_s * sfreq)
        eyes_closed = block % 2 == 0
        stim[start:stop] = 1.0 if eyes_closed else 2.0

        if eyes_closed:
            # Simulate neurofeedback learning curve:
            # calibration block = weaker alpha, later blocks = gradual increase + noise
            progress = eyes_closed_index / max(n_blocks // 2 - 1, 1)
            amplitude_scale = 0.55 + 0.45 * progress
            block_noise = rng.normal(0.0, 0.04)
            amplitude_scale = max(0.45, amplitude_scale + block_noise)
            eyes_closed_index += 1

            occipital = [CHANNELS.index(name) for name in ("O1", "Oz", "O2", "Pz")]
            alpha = np.sin(2 * np.pi * iaf_hz * times[start:stop])
            for channel in occipital:
                amp = (25e-6 + channel * 1e-6) * amplitude_scale
                data[channel, start:stop] += amp * alpha

    info = mne.create_info(
        ch_names=CHANNELS + ["stim"],
        sfreq=sfreq,
        ch_types=["eeg"] * len(CHANNELS) + ["stim"],
        verbose=False,
    )
    combined = np.vstack([data, stim[None, :]])
    return mne.io.RawArray(combined, info, verbose=False)
