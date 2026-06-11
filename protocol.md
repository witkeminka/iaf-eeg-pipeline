# Personalized Alpha Neurofeedback Protocol (IAF-based)

This document describes the **session protocol** implemented by the IAF EEG Pipeline and dashboard.

The goal is not generic “10 Hz alpha training”, but **promoting alpha power in your individualized upper-alpha band**:

```text
Training band = [IAF, IAF + 2 Hz]
```

Where **IAF (Individual Alpha Frequency)** is estimated from a short eyes-closed calibration window.

---

## Session overview (~8–10 minutes)

| Phase | Duration | Goal |
|-------|----------|------|
| **1. Calibrate** | 1–2 min | Estimate and lock IAF + training band |
| **2. Train** | 5–7 min | Increase/maintain alpha in personalized band |
| **3. Report** | 1 min | Review before/after metrics and session summary |

---

## Phase 1 — Calibrate (eyes closed)

**Duration:** 60–120 seconds  
**Posture:** seated, back supported, feet flat  
**Eyes:** closed  
**Muscle tone:** jaw unclenched, shoulders dropped

### Instructions (read to participant)

1. Sit comfortably and reduce visual stimulation.
2. Close your eyes and look slightly downward behind the eyelids.
3. Breathe slowly through the nose (inhale 4 s, exhale 6 s).
4. Do not deliberately “force” alpha — aim for relaxed wakefulness.
5. Minimize swallowing and forehead tension.

### What the system does

- Records resting EEG (occipital channels: O1, O2, Oz, Pz).
- Computes power spectrum (PSD).
- Estimates **IAF** using:
  - peak maximum in 7–13 Hz, and
  - Gaussian fit (preferred when fit quality is good).
- Locks:
  - `IAF_locked`
  - `band = [IAF_locked, IAF_locked + 2 Hz]`

### Success criteria

- Single clear alpha peak in PSD.
- IAF typically between 8–12 Hz in healthy adults.
- If no stable peak: repeat calibration once.

---

## Phase 2 — Train (alpha promotion in personalized band)

**Duration:** 5–7 minutes (3–6 blocks × 60–90 s)  
**Eyes:** closed (recommended) or soft gaze downward  
**Task:** maintain relaxed alertness while receiving feedback

### Feedback rules (dashboard / future live app)

| Signal | Meaning | User action |
|--------|---------|-------------|
| **ON TARGET** | Alpha power in `[IAF, IAF+2]` ≥ 75% of session best | Maintain state |
| **BELOW TARGET** | Power under threshold | Slower breathing, release tension |

### Breathing cue (4–7–8 optional)

- Inhale 4 s → hold 7 s → exhale 8 s  
- Use only if comfortable; otherwise simple 4 s / 6 s breathing.

### What *not* to do

- Do not grind teeth or clench fists.
- Do not try to “push” alpha with effort (counterproductive).
- Avoid checking phone between blocks.

### Block structure

```text
Block 1 (60–90 s) → short feedback
Block 2 (60–90 s) → short feedback
...
Block N           → end training
```

Between blocks: 10 s pause, eyes still closed.

---

## Phase 3 — Report (session summary)

After training, review:

1. **Locked IAF** (Hz)
2. **Training band** (Hz)
3. **Baseline alpha power** (calibration block)
4. **Mean training alpha power** (personalized band)
5. **Lift vs baseline** (%)
6. **On-target rate** (% blocks above threshold)
7. **Personalized vs fixed 10–12 Hz** (was personalization worth it?)

Export: `outputs/session_report.csv` and dashboard **Report** tab.

---

## Why personalized band beats fixed 10–12 Hz

Many apps assume alpha peak ≈ 10 Hz for everyone. In practice IAF varies (e.g. 9.0, 10.6, 11.2 Hz).

If IAF = 9 Hz:

- Personalized band: **9–11 Hz** (captures the real peak)
- Fixed band: **10–12 Hz** (may miss the peak)

This pipeline quantifies that difference using band-power integration.

---

## Safety and limitations

- **Research / wellness demo only** — not a medical device.
- Do not use for diagnosis or treatment without clinical supervision.
- Epilepsy, recent head injury, or active psychiatric crisis → do not use without clinician approval.
- Demo mode uses synthetic or public dataset replay — not a substitute for live clinical neurofeedback.

---

## Mapping to code / dashboard

| Protocol step | Implementation |
|---------------|----------------|
| Calibrate | `segment_id == 0`, dashboard phase **Calibrate** |
| Train | `segment_id >= 1`, dashboard phase **Train** |
| Report | `session_report.csv`, dashboard phase **Report** |
| On-target rule | power ≥ 75% of session best in personalized band |
| Band definition | `[IAF, IAF + 2 Hz]` from `configs/alphawaves.yaml` |

---

## References (conceptual)

- Klimesch — upper alpha (IAF … IAF+2 Hz) and cognitive performance
- Consumer NF: Muse Alpha Peak (personalized alpha peak tracking)
- IAF reliability: short eyes-closed resting recordings (Grandy et al.; calibration literature)
