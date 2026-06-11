from __future__ import annotations

import mne

from iaf_pipeline.config import PipelineConfig


def preprocess_raw(raw: mne.io.BaseRaw, config: PipelineConfig) -> mne.io.BaseRaw:
    prepared = raw.copy().load_data()
    picks = mne.pick_types(prepared.info, eeg=True, stim=False, exclude="bads")
    prepared.pick(picks)

    prepared.filter(
        l_freq=config.l_freq,
        h_freq=config.h_freq,
        picks="eeg",
        verbose=False,
    )

    if config.notch:
        prepared.notch_filter(
            freqs=config.notch,
            picks="eeg",
            verbose=False,
        )

    prepared.set_eeg_reference("average", projection=False, verbose=False)
    return prepared
