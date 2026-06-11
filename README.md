# IAF EEG Pipeline

Reproducible pipeline for estimating **Individual Alpha Frequency (IAF)** from resting-state EEG and comparing **personalized upper-alpha neurofeedback bands** against a fixed **10–12 Hz** band.

Inspired by personalized neurofeedback practice (e.g. training around a subject-specific alpha peak rather than a one-size-fits-all frequency).

## What it does

1. Loads the public **Alpha Waves** dataset (eyes open / eyes closed resting EEG).
2. Extracts **eyes-closed** segments.
3. Preprocesses EEG (band-pass filter, average reference).
4. Estimates IAF using:
   - **peak maximum** in the alpha search band (7–13 Hz)
   - **Gaussian fit** to the alpha peak (recommended when fit quality is good)
5. Computes band-power scores for:
   - **Personalized upper alpha**: `[IAF, IAF + 2 Hz]`
   - **Fixed band**: `[10, 12 Hz]`
6. Saves CSV tables and per-segment PSD figures.
7. Builds a **session report** (baseline vs training alpha power).

See **[protocol.md](protocol.md)** for the full Calibrate → Train → Report neurofeedback protocol.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install ".[dashboard]"

# One-command demo + visual walkthrough + HTML page
iaf-pipeline demo
open demo/index.html

# Interactive dashboard — Guided session (Calibrate → Train → Report)
iaf-pipeline dashboard

# Offline smoke test (synthetic EEG, no download)
iaf-pipeline run --demo --limit 2

# Quick run on real data (downloads from Zenodo on first use)
iaf-pipeline run --limit 2

# Full dataset (20 subjects)
iaf-pipeline run

# Any eyes-closed EEG file (EDF, BDF, FIF, …)
iaf-pipeline iaf --file /path/to/recording.edf --tmin 0 --tmax 120
```

Outputs are written to `outputs/`:

- `iaf_results.csv` — IAF estimates per subject/segment/method
- `band_scores.csv` — personalized vs fixed band-power comparison
- `session_report.csv` — per-subject baseline vs training summary
- `figures/` — PSD plots with IAF markers and band highlights
- `summary_dashboard.png` — 4-panel overview (IAF per subject, band comparison, scatter, histogram)

Regenerate only the summary figure from existing CSVs:

```bash
iaf-pipeline visualize
```

## Configuration

Edit `configs/alphawaves.yaml` to change channels, alpha search range, PSD settings, or output directory.

## Dataset

This project uses the **EEG Alpha Waves** dataset (Rodrigues et al., 2017), accessed via [MOABB](https://github.com/NeuroTechX/moabb) (`Rodrigues2017`).

- Zenodo: https://zenodo.org/records/2348892
- Reference implementation: https://github.com/plcrodrigues/Alpha-Waves-Dataset

The first run downloads subject files automatically.

## Why IAF matters for neurofeedback

Many consumer neurofeedback tools track alpha peak / cognitive readiness using a person-specific frequency rather than a fixed 10 Hz target. This pipeline demonstrates the offline analogue of that workflow:

1. Calibrate IAF from a short eyes-closed resting segment.
2. Define a personalized training band around that peak.
3. Compare how much alpha power would be captured vs a generic 10–12 Hz window.

## Session protocol

1. **Calibrate** (1–2 min, eyes closed) — estimate IAF, lock `[IAF, IAF+2 Hz]`
2. **Train** (5–7 min) — promote alpha in personalized band; ON TARGET ≥ 75% of session best
3. **Report** — baseline vs training lift, on-target rate, personalized vs fixed 10–12 Hz

Details: [protocol.md](protocol.md)

## Project layout

```text
protocol.md
configs/alphawaves.yaml
dashboard/app.py
src/iaf_pipeline/
  cli.py
  config.py
  data.py
  estimate.py
  pipeline.py
  plots.py
  preprocess.py
  psd.py
  scores.py
  session.py
outputs/
```

## Future work

- Real-time streaming adapter (OpenBCI / Muse)
- Test-retest stability metrics across sessions
- Optional `specparam` peak parameterization
- Additional datasets (meditation, MEMA attention states)

## License

Code: MIT (add license file if publishing). Dataset: follow the Alpha Waves / MOABB dataset license terms.

## Citation

If you use the Alpha Waves dataset, cite the original dataset publication and MOABB as appropriate.
