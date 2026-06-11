"""User-facing session dashboard (Streamlit).

Run:
    streamlit run dashboard/app.py

Or:
    iaf-pipeline dashboard
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "protocol.md"
TARGET_FRACTION = 0.75
LIVE_HISTORY_LEN = 60
CALIBRATION_TICKS = 8
SEGMENT_TICKS = 10


@st.cache_data
def load_data(output_dir: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    root = Path(output_dir)
    iaf = pd.read_csv(root / "iaf_results.csv")
    scores = pd.read_csv(root / "band_scores.csv")
    report_path = root / "session_report.csv"
    report = pd.read_csv(report_path) if report_path.exists() else None
    return iaf, scores, report


def subject_session(scores: pd.DataFrame, subject: int) -> pd.DataFrame:
    session = scores[scores["subject"] == subject].sort_values("segment_id").reset_index(drop=True)
    if session.empty:
        return session

    locked_iaf = float(session.loc[0, "recommended_iaf_hz"])
    session = session.copy()
    session["locked_iaf_hz"] = locked_iaf
    session["locked_band"] = session.apply(
        lambda row: f"{row['locked_iaf_hz']:.1f}–{row['locked_iaf_hz'] + 2:.1f} Hz",
        axis=1,
    )
    session["phase"] = session["segment_id"].apply(
        lambda sid: "Calibrate" if sid == 0 else "Train"
    )
    best_power = float(session["personalized_power"].max())
    session["target_power"] = best_power * TARGET_FRACTION
    session["on_target"] = session["personalized_power"] >= session["target_power"]
    session["power_pct"] = (session["personalized_power"] / best_power * 100).clip(0, 100)
    return session


def _session_report_for_subject(report: pd.DataFrame | None, subject: int) -> pd.Series | None:
    if report is None or report.empty:
        return None
    row = report[report["subject"] == subject]
    if row.empty:
        return None
    return row.iloc[0]


def _protocol_excerpt(phase: str) -> str:
    excerpts = {
        "Calibrate": (
            "**Calibrate (1–2 min)** — eyes closed, slow breathing, minimal tension. "
            "We estimate your alpha peak (IAF) and lock the training band `[IAF, IAF+2 Hz]`."
        ),
        "Train": (
            "**Train (5–7 min)** — maintain relaxed wakefulness. "
            "Goal: keep alpha power in your personalized band. "
            "ON TARGET = power ≥ 75% of your best block this session."
        ),
        "Report": (
            "**Report** — review baseline vs training alpha power, on-target rate, "
            "and whether your personalized band outperformed fixed 10–12 Hz."
        ),
    }
    return excerpts.get(phase, "")


def render_guided_session(
    session: pd.DataFrame,
    subject: int,
    report: pd.Series | None,
    root: Path,
) -> None:
    if "guided_phase" not in st.session_state:
        st.session_state.guided_phase = "Calibrate"
    if "train_block" not in st.session_state:
        st.session_state.train_block = 1

    phase = st.session_state.guided_phase
    training_blocks = session[session["segment_id"] > 0]

    st.subheader("Guided session protocol")
    st.caption("Calibrate → Train → Report — personalized alpha promotion in `[IAF, IAF+2 Hz]`")

    steps = st.columns(3)
    labels = ["1 Calibrate", "2 Train", "3 Report"]
    phase_keys = ["Calibrate", "Train", "Report"]
    for col, label, key in zip(steps, labels, phase_keys, strict=True):
        with col:
            active = phase == key
            st.markdown(f"**{label}** {'✓' if active else ''}")

    st.info(_protocol_excerpt(phase))

    nav1, nav2, nav3 = st.columns(3)
    with nav1:
        if st.button("Go to Calibrate", use_container_width=True):
            st.session_state.guided_phase = "Calibrate"
            st.session_state.train_block = 1
            st.rerun()
    with nav2:
        if st.button("Go to Train", use_container_width=True, disabled=len(training_blocks) == 0):
            st.session_state.guided_phase = "Train"
            st.rerun()
    with nav3:
        if st.button("Go to Report", use_container_width=True):
            st.session_state.guided_phase = "Report"
            st.rerun()

    st.divider()

    if phase == "Calibrate":
        row = session.iloc[0]
        locked_iaf = float(row["locked_iaf_hz"])

        st.markdown("### Phase 1 — Calibrate")
        c1, c2, c3 = st.columns(3)
        c1.metric("Estimated IAF", f"{locked_iaf:.2f} Hz")
        c2.metric("Locked training band", f"{locked_iaf:.1f}–{locked_iaf + 2:.1f} Hz")
        c3.metric("Baseline alpha power", f"{row['personalized_power']:.2e}")

        fig = root / "figures" / f"subject_{subject:02d}_segment_00.png"
        if fig.exists():
            st.image(str(fig), caption="Calibration spectrum — alpha peak defines your IAF")

        if st.button("Calibration complete → Start training", type="primary"):
            st.session_state.guided_phase = "Train"
            st.session_state.train_block = 1
            st.rerun()

    elif phase == "Train":
        if training_blocks.empty:
            st.warning("No training blocks available.")
            return

        block_ids = training_blocks["segment_id"].tolist()
        block_idx = min(st.session_state.train_block - 1, len(block_ids) - 1)
        row = training_blocks.iloc[block_idx]
        locked_iaf = float(session.iloc[0]["locked_iaf_hz"])
        on_target = bool(row["on_target"])

        st.markdown(f"### Phase 2 — Train (block {block_idx + 1} / {len(block_ids)})")

        if on_target:
            st.success("ON TARGET — alpha in your personalized band")
        else:
            st.warning("BELOW TARGET — slow breathing, release jaw/shoulders, eyes closed")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("IAF (locked)", f"{locked_iaf:.2f} Hz")
        m2.metric("Band", f"{locked_iaf:.1f}–{locked_iaf + 2:.1f} Hz")
        m3.metric("Alpha capture", f"{row['power_pct']:.0f}%")
        m4.metric("vs fixed 10–12", f"{row['personalized_to_fixed_ratio']:.2f}×")

        if block_idx > 0:
            prev = training_blocks.iloc[block_idx - 1]
            delta_pwr = (row["personalized_power"] - prev["personalized_power"]) / prev["personalized_power"] * 100
            st.caption(
                f"vs previous block: power **{delta_pwr:+.1f}%**, "
                f"capture {prev['power_pct']:.0f}% → {row['power_pct']:.0f}%"
            )

        compare = pd.DataFrame(
            {
                "Power": [row["personalized_power"], row["fixed_power"]],
            },
            index=["Personalized", "Fixed 10–12"],
        )
        st.bar_chart(compare, height=200)

        chart = session[session["segment_id"] > 0][["segment_id", "personalized_power", "target_power"]].copy()
        chart = chart.set_index("segment_id")
        chart.columns = ["Your alpha", "Target"]
        st.line_chart(chart, height=220)
        st.caption(f"Current block highlighted: **{int(row['segment_id'])}** (values differ per block in CSV)")

        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("Previous block", disabled=block_idx == 0):
                st.session_state.train_block = max(1, block_idx)
                st.rerun()
        with b2:
            if st.button("Next block", disabled=block_idx >= len(block_ids) - 1):
                st.session_state.train_block = block_idx + 2
                st.rerun()
        with b3:
            if st.button("Finish training → Report", type="primary"):
                st.session_state.guided_phase = "Report"
                st.rerun()

    else:
        st.markdown("### Phase 3 — Session report")
        baseline = session.iloc[0]
        train = session[session["segment_id"] > 0]
        locked_iaf = float(baseline["locked_iaf_hz"])

        if report is not None:
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("IAF", f"{report['locked_iaf_hz']:.2f} Hz")
            r2.metric("Alpha lift vs baseline", f"{report['alpha_lift_pct']:.1f}%")
            r3.metric("On-target rate", f"{report['on_target_rate'] * 100:.0f}%")
            r4.metric("Personalized vs fixed", f"{report['mean_personalized_to_fixed_ratio']:.2f}×")
        else:
            mean_train = float(train["personalized_power"].mean()) if not train.empty else 0.0
            base_pwr = float(baseline["personalized_power"])
            lift = (mean_train - base_pwr) / base_pwr * 100 if base_pwr else 0
            on_rate = float(train["on_target"].mean()) if not train.empty else 0
            r1, r2, r3 = st.columns(3)
            r1.metric("IAF", f"{locked_iaf:.2f} Hz")
            r2.metric("Alpha lift vs baseline", f"{lift:.1f}%")
            r3.metric("On-target rate", f"{on_rate * 100:.0f}%")

        before_after = pd.DataFrame(
            {
                "Baseline (calibration)": [
                    float(baseline["personalized_power"]),
                    float(baseline["fixed_power"]),
                ],
                "Training mean": [
                    float(train["personalized_power"].mean()) if not train.empty else 0,
                    float(train["fixed_power"].mean()) if not train.empty else 0,
                ],
            },
            index=["Personalized band", "Fixed 10–12 Hz"],
        )
        st.markdown("**Before vs after (band power)**")
        st.bar_chart(before_after, height=280)

        st.markdown("**Training blocks over time**")
        st.line_chart(
            session.set_index("segment_id")[["personalized_power", "fixed_power"]].rename(
                columns={"personalized_power": "Personalized", "fixed_power": "Fixed 10–12"}
            ),
            height=220,
        )

        report_path = root / "session_report.csv"
        if report_path.exists():
            st.download_button(
                "Download session report (CSV)",
                data=report_path.read_text(),
                file_name=f"session_report_subject_{subject:02d}.csv",
                mime="text/csv",
            )

        st.success(
            f"Session complete. Train alpha in **{locked_iaf:.1f}–{locked_iaf + 2:.1f} Hz**, "
            "not generic 10–12 Hz, when promoting individualized neurofeedback."
        )


def _init_live_state() -> None:
    defaults = {
        "live_running": False,
        "live_tick": 0,
        "live_segment_idx": 0,
        "live_power_history": [],
        "live_wave_phase": 0.0,
        "live_iaf_locked": False,
        "live_locked_iaf": None,
        "live_phase_name": "Calibrate",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_live_state() -> None:
    st.session_state.live_running = False
    st.session_state.live_tick = 0
    st.session_state.live_segment_idx = 0
    st.session_state.live_power_history = []
    st.session_state.live_wave_phase = 0.0
    st.session_state.live_iaf_locked = False
    st.session_state.live_locked_iaf = None
    st.session_state.live_phase_name = "Calibrate"


def _simulate_live_power(base_power: float, target_power: float, tick: int, on_target: bool) -> float:
    rng = np.random.default_rng(tick + int(base_power * 1e12))
    drift = rng.normal(0.0, base_power * 0.06)
    pulse = base_power * 0.04 * np.sin(tick / 2.5) if on_target else -base_power * 0.03 * abs(np.sin(tick / 4.0))
    return float(max(base_power + drift + pulse, target_power * 0.35))


def _live_alpha_wave(iaf_hz: float, phase: float, n_points: int = 120) -> pd.DataFrame:
    t = np.arange(n_points) / 32.0
    wave = np.sin(2 * np.pi * iaf_hz * t + phase)
    noise = np.random.default_rng(int(phase * 1000)).normal(0, 0.12, n_points)
    return pd.DataFrame({"EEG (arb.)": wave + noise})


def render_live_mode(session: pd.DataFrame, subject: int) -> None:
    _init_live_state()
    n_train = max(len(session) - 1, 1)
    total_ticks = CALIBRATION_TICKS + SEGMENT_TICKS * n_train + 5

    st.subheader("Live session simulation")
    st.caption("Animated protocol: Calibrate → Train → Report")

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4)
    with ctrl1:
        if st.button("Start session", type="primary", use_container_width=True):
            _reset_live_state()
            st.session_state.live_running = True
            st.rerun()
    with ctrl2:
        if st.button("Pause", use_container_width=True):
            st.session_state.live_running = False
            st.rerun()
    with ctrl3:
        if st.button("Resume", use_container_width=True):
            st.session_state.live_running = True
            st.rerun()
    with ctrl4:
        if st.button("Reset", use_container_width=True):
            _reset_live_state()
            st.rerun()

    if st.session_state.live_running:
        live_tick_panel(session, subject, total_ticks)
    elif st.session_state.live_tick > 0:
        st.warning("Session paused.")
    else:
        st.info("Press **Start session** for animated Calibrate → Train → Report.")


@st.fragment(run_every=timedelta(seconds=1))
def live_tick_panel(session: pd.DataFrame, subject: int, total_ticks: int) -> None:
    if not st.session_state.live_running:
        return

    tick = st.session_state.live_tick
    segment_idx = st.session_state.live_segment_idx
    row = session.iloc[min(segment_idx, len(session) - 1)]
    n_train = max(len(session) - 1, 1)

    if tick < CALIBRATION_TICKS:
        phase = "Calibrate"
        locked_iaf = None
        on_target = False
    elif tick < CALIBRATION_TICKS + SEGMENT_TICKS * n_train:
        phase = "Train"
        if not st.session_state.live_iaf_locked:
            st.session_state.live_iaf_locked = True
            st.session_state.live_locked_iaf = float(row["locked_iaf_hz"])
        locked_iaf = float(st.session_state.live_locked_iaf)
        base_power = float(row["personalized_power"])
        target_power = float(row["target_power"])
        live_power = _simulate_live_power(base_power, target_power, tick, base_power >= target_power)
        on_target = live_power >= target_power
        st.session_state.live_power_history.append(
            {"t": tick - CALIBRATION_TICKS, "power": live_power, "target": target_power}
        )
        st.session_state.live_power_history = st.session_state.live_power_history[-LIVE_HISTORY_LEN:]
        training_tick = tick - CALIBRATION_TICKS
        if training_tick > 0 and training_tick % SEGMENT_TICKS == 0 and segment_idx < len(session) - 1:
            st.session_state.live_segment_idx += 1
    else:
        phase = "Report"
        locked_iaf = float(st.session_state.live_locked_iaf or row["locked_iaf_hz"])
        on_target = False
        st.session_state.live_running = False

    st.session_state.live_phase_name = phase
    st.session_state.live_tick += 1
    st.session_state.live_wave_phase += 0.55

    st.markdown(f"### Phase: **{phase}**")
    if phase == "Calibrate":
        st.progress(min(tick / CALIBRATION_TICKS, 1.0))
        st.caption("Eyes closed — estimating IAF…")
    elif phase == "Train":
        st.success("ON TARGET") if on_target else st.error("BELOW TARGET")
    else:
        st.balloons()
        st.success("Session complete — open **Guided session → Report** for full summary.")

    if locked_iaf:
        st.metric("Band", f"{locked_iaf:.1f}–{locked_iaf + 2:.1f} Hz")

    if st.session_state.live_power_history:
        hist = pd.DataFrame(st.session_state.live_power_history).set_index("t")
        st.line_chart(hist, height=200)

    if phase == "Train" and locked_iaf:
        st.line_chart(_live_alpha_wave(locked_iaf, st.session_state.live_wave_phase), height=140)


def render_replay_mode(session: pd.DataFrame, subject: int, root: Path) -> None:
    segment_idx = st.sidebar.slider("Segment", 0, len(session) - 1, 0)
    row = session.iloc[segment_idx]
    locked_iaf = float(row["locked_iaf_hz"])

    st.metric("IAF", f"{locked_iaf:.2f} Hz")
    st.metric("Alpha capture", f"{row['power_pct']:.0f}%")

    chart_df = session.set_index("segment_id")[["personalized_power", "fixed_power", "target_power"]]
    chart_df.columns = ["Personalized", "Fixed 10–12", "Target"]
    st.line_chart(chart_df, height=280)

    fig_path = root / "figures" / f"subject_{subject:02d}_segment_{int(row['segment_id']):02d}.png"
    if fig_path.exists():
        st.image(str(fig_path))


def main() -> None:
    st.set_page_config(page_title="IAF Neurofeedback", page_icon="🧠", layout="wide")
    st.title("IAF Neurofeedback Dashboard")
    st.caption("Personalized alpha protocol: Calibrate IAF → Train in [IAF, IAF+2 Hz] → Report")

    output_dir = st.sidebar.text_input("Outputs folder", value=str(OUTPUT_DIR))
    root = Path(output_dir)

    if not (root / "band_scores.csv").exists():
        st.error("Run first: `iaf-pipeline demo`")
        st.stop()

    _, scores, report_df = load_data(str(root))
    subjects = sorted(scores["subject"].unique().tolist())
    subject = st.sidebar.selectbox("Subject", subjects, format_func=lambda s: f"Subject {s:02d}")

    session = subject_session(scores, subject)
    report_row = _session_report_for_subject(report_df, subject)

    view_mode = st.sidebar.radio(
        "View mode",
        ["Guided session", "Live simulation", "Segment replay"],
        index=0,
    )

    if PROTOCOL_PATH.exists():
        with st.sidebar.expander("Full protocol (protocol.md)"):
            st.markdown(PROTOCOL_PATH.read_text())

    if view_mode == "Guided session":
        render_guided_session(session, subject, report_row, root)
    elif view_mode == "Live simulation":
        render_live_mode(session, subject)
    else:
        render_replay_mode(session, subject, root)


if __name__ == "__main__":
    main()
