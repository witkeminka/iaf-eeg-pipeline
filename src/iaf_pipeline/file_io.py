from __future__ import annotations

from pathlib import Path

import mne

SUPPORTED_EXTENSIONS = {".edf", ".bdf", ".fif", ".set", ".vhdr", ".cnt", ".egi", ".mff"}


def load_raw_file(path: str | Path) -> mne.io.BaseRaw:
    """Load a raw EEG file into MNE (EDF, BDF, FIF, EEGLAB, BrainVision, …)."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"EEG file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".edf":
        raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    elif suffix == ".bdf":
        raw = mne.io.read_raw_bdf(file_path, preload=True, verbose=False)
    elif suffix in {".fif", ".fif.gz"}:
        raw = mne.io.read_raw_fif(file_path, preload=True, verbose=False)
    elif suffix == ".set":
        raw = mne.io.read_raw_eeglab(file_path, preload=True, verbose=False)
    elif suffix == ".vhdr":
        raw = mne.io.read_raw_brainvision(file_path, preload=True, verbose=False)
    elif suffix == ".cnt":
        raw = mne.io.read_raw_cnt(file_path, preload=True, verbose=False)
    else:
        raw = mne.io.read_raw(file_path, preload=True, verbose=False)

    return raw


def pick_available_channels(raw: mne.io.BaseRaw, requested: list[str]) -> list[str]:
    """Return channel names from `requested` that exist in the recording."""
    available = [name for name in requested if name in raw.ch_names]
    if available:
        return available

    fallback_sets = [
        ["O1", "O2", "Oz", "Pz"],
        ["PO3", "PO4", "POz", "Pz"],
        ["EEG O1", "EEG O2", "EEG Oz", "EEG Pz"],
    ]
    for group in fallback_sets:
        available = [name for name in group if name in raw.ch_names]
        if available:
            return available

    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    if len(eeg_picks) == 0:
        raise ValueError(
            f"No matching channels found. Requested: {requested}. "
            f"Available: {raw.ch_names[:20]}{'...' if len(raw.ch_names) > 20 else ''}"
        )
    return [raw.ch_names[i] for i in eeg_picks[:4]]
