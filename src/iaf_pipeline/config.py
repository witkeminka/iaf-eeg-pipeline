from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PipelineConfig:
    dataset: str
    channels: list[str]
    alpha_search_fmin: float
    alpha_search_fmax: float
    l_freq: float
    h_freq: float
    notch: float | None
    psd_method: str
    psd_fmin: float
    psd_fmax: float
    psd_n_fft: int
    eyes_closed_event_id: int
    fixed_band_fmin: float
    fixed_band_fmax: float
    upper_alpha_offset_hz: float
    output_dir: Path
    min_segment_s: float = 5.0

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        with open(path, encoding="utf-8") as handle:
            raw: dict[str, Any] = yaml.safe_load(handle)

        alpha = raw["alpha_search"]
        preprocess = raw["preprocess"]
        psd = raw["psd"]
        fixed = raw["fixed_band"]

        return cls(
            dataset=raw["dataset"],
            channels=list(raw["channels"]),
            alpha_search_fmin=float(alpha["fmin"]),
            alpha_search_fmax=float(alpha["fmax"]),
            l_freq=float(preprocess["l_freq"]),
            h_freq=float(preprocess["h_freq"]),
            notch=preprocess.get("notch"),
            psd_method=str(psd["method"]),
            psd_fmin=float(psd["fmin"]),
            psd_fmax=float(psd["fmax"]),
            psd_n_fft=int(psd["n_fft"]),
            eyes_closed_event_id=int(raw["eyes_closed_event_id"]),
            fixed_band_fmin=float(fixed["fmin"]),
            fixed_band_fmax=float(fixed["fmax"]),
            upper_alpha_offset_hz=float(raw["upper_alpha_offset_hz"]),
            output_dir=Path(raw["output_dir"]),
            min_segment_s=float(raw.get("min_segment_s", 5.0)),
        )
