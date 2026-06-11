from __future__ import annotations

from dataclasses import dataclass

import mne
import numpy as np
from iaf_pipeline.config import PipelineConfig
from iaf_pipeline.synthetic import create_synthetic_alphawaves_raw


@dataclass(frozen=True)
class EyesClosedSegment:
    subject: int
    segment_id: int
    start_s: float
    stop_s: float
    raw: mne.io.BaseRaw


def load_alphawaves_subject(subject: int, *, demo: bool = False) -> mne.io.BaseRaw:
    if demo:
        return create_synthetic_alphawaves_raw(subject)

    from moabb.datasets import Rodrigues2017

    dataset = Rodrigues2017()
    subject_data = dataset.get_data(subjects=[subject])
    session = subject_data[subject]
    run_key = next(iter(session))
    return session[run_key]


def extract_eyes_closed_segments(
    raw: mne.io.BaseRaw,
    config: PipelineConfig,
    subject: int,
) -> list[EyesClosedSegment]:
    if "stim" not in raw.ch_names:
        raise ValueError("Expected a 'stim' channel for eyes open/closed labels.")

    stim_idx = raw.ch_names.index("stim")
    stim = raw.get_data(picks=[stim_idx])[0]
    sfreq = raw.info["sfreq"]
    min_samples = int(config.min_segment_s * sfreq)

    segments: list[EyesClosedSegment] = []
    segment_id = 0
    start = None

    for index, value in enumerate(stim):
        is_closed = int(round(value)) == config.eyes_closed_event_id
        if is_closed and start is None:
            start = index
        elif not is_closed and start is not None:
            if index - start >= min_samples:
                tmin = start / sfreq
                tmax = index / sfreq
                cropped = raw.copy().crop(tmin=tmin, tmax=tmax)
                segments.append(
                    EyesClosedSegment(
                        subject=subject,
                        segment_id=segment_id,
                        start_s=tmin,
                        stop_s=tmax,
                        raw=cropped,
                    )
                )
                segment_id += 1
            start = None

    if start is not None and len(stim) - start >= min_samples:
        tmin = start / sfreq
        tmax = len(stim) / sfreq
        cropped = raw.copy().crop(tmin=tmin, tmax=tmax)
        segments.append(
            EyesClosedSegment(
                subject=subject,
                segment_id=segment_id,
                start_s=tmin,
                stop_s=tmax,
                raw=cropped,
            )
        )

    if not segments:
        raise ValueError(
            f"No eyes-closed segments found for subject {subject} "
            f"(event_id={config.eyes_closed_event_id})."
        )

    return segments


def average_psd_across_channels(
    freqs: np.ndarray,
    psd_by_channel: dict[str, np.ndarray],
) -> np.ndarray:
    if not psd_by_channel:
        raise ValueError("No PSD channels provided.")
    stacked = np.vstack([psd_by_channel[name] for name in psd_by_channel])
    return np.mean(stacked, axis=0)
