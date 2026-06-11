from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import click

from iaf_pipeline.config import PipelineConfig
from iaf_pipeline.pipeline import default_subjects, run_pipeline, summarize_scores
from iaf_pipeline.demo import generate_walkthrough_figure
from iaf_pipeline.single_file import run_iaf_on_file
from iaf_pipeline.summary import load_outputs, plot_summary_dashboard


@click.group()
def main() -> None:
    """Individual Alpha Frequency (IAF) estimation pipeline."""


@main.command("run")
@click.option(
    "--config",
    "config_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    default=Path("configs/alphawaves.yaml"),
    show_default=True,
    help="Path to YAML configuration file.",
)
@click.option(
    "--subjects",
    multiple=True,
    type=int,
    help="Subject IDs to process. Defaults to all subjects in the dataset.",
)
@click.option(
    "--limit",
    type=int,
    default=None,
    help="Process only the first N subjects (useful for quick runs).",
)
@click.option(
    "--demo",
    is_flag=True,
    help="Use synthetic EEG instead of downloading the Alpha Waves dataset.",
)
def run_command(
    config_path: Path,
    subjects: tuple[int, ...],
    limit: int | None,
    demo: bool,
) -> None:
    """Estimate IAF and compare personalized vs fixed alpha bands."""
    config = PipelineConfig.from_yaml(config_path)
    selected_subjects = list(subjects) if subjects else default_subjects(limit=limit)

    mode = "demo (synthetic EEG)" if demo else "Alpha Waves dataset"
    click.echo(f"Running IAF pipeline [{mode}] for subjects: {selected_subjects}")
    iaf_df, score_df = run_pipeline(config, selected_subjects, demo=demo)
    summary = summarize_scores(score_df)

    click.echo(f"Saved IAF table: {config.output_dir / 'iaf_results.csv'}")
    click.echo(f"Saved band scores: {config.output_dir / 'band_scores.csv'}")
    click.echo(f"Saved session report: {config.output_dir / 'session_report.csv'}")
    click.echo(f"Saved figures: {config.output_dir / 'figures'}")
    click.echo("Summary:")
    click.echo(json.dumps(summary, indent=2))

    if not iaf_df.empty:
        click.echo("\nSample IAF rows:")
        click.echo(iaf_df.head().to_string(index=False))

    summary_path = plot_summary_dashboard(
        iaf_df,
        score_df,
        config.output_dir / "summary_dashboard.png",
    )
    click.echo(f"Saved summary dashboard: {summary_path}")


@main.command("demo")
@click.option(
    "--config",
    "config_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    default=Path("configs/alphawaves.yaml"),
    show_default=True,
)
@click.option("--limit", type=int, default=5, show_default=True)
def demo_command(config_path: Path, limit: int) -> None:
    """Generate demo outputs and HTML-ready figures."""
    config = PipelineConfig.from_yaml(config_path)
    subjects = default_subjects(limit=limit)

    click.echo("Generating demo run (synthetic EEG)...")
    iaf_df, score_df = run_pipeline(config, subjects, demo=True)
    summary_path = plot_summary_dashboard(iaf_df, score_df, config.output_dir / "summary_dashboard.png")
    walkthrough_path = generate_walkthrough_figure(config, config.output_dir / "demo_walkthrough.png")

    click.echo("")
    click.echo("Demo ready!")
    click.echo(f"  Walkthrough figure: {walkthrough_path}")
    click.echo(f"  Summary dashboard:  {summary_path}")
    click.echo(f"  Segment figures:    {config.output_dir / 'figures'}")
    click.echo(f"  HTML demo page:     demo/index.html")
    click.echo("")
    click.echo("Open static demo:")
    click.echo("  open demo/index.html")
    click.echo("")
    click.echo("Open interactive user dashboard:")
    click.echo("  iaf-pipeline dashboard")


@main.command("dashboard")
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=Path("outputs"),
    show_default=True,
)
def dashboard_command(output_dir: Path) -> None:
    """Launch Streamlit user dashboard (session progress + on-target status)."""
    app_path = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
    if not app_path.exists():
        app_path = Path.cwd() / "dashboard" / "app.py"
    if not (output_dir / "band_scores.csv").exists():
        click.echo("No outputs found. Running demo first...")
        ctx = click.get_current_context()
        ctx.invoke(demo_command, config_path=Path("configs/alphawaves.yaml"), limit=5)

    click.echo("Starting dashboard at http://localhost:8501")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], check=False)


@main.command("iaf")
@click.option(
    "--file",
    "file_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Path to raw EEG file (.edf, .bdf, .fif, .set, .vhdr, …).",
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    default=Path("configs/alphawaves.yaml"),
    show_default=True,
)
@click.option("--tmin", type=float, default=0.0, show_default=True, help="Start time (seconds).")
@click.option("--tmax", type=float, default=None, help="End time (seconds). Default: end of file.")
@click.option("--label", type=str, default=None, help="Output label (default: filename stem).")
def iaf_command(
    file_path: Path,
    config_path: Path,
    tmin: float,
    tmax: float | None,
    label: str | None,
) -> None:
    """Estimate IAF from any eyes-closed EEG recording file."""
    config = PipelineConfig.from_yaml(config_path)
    result = run_iaf_on_file(file_path, config, tmin=tmin, tmax=tmax, label=label)

    iaf_hz = float(result["recommended_iaf_hz"])
    band = result["training_band_hz"]
    click.echo("")
    click.echo(f"File:     {result['file']}")
    click.echo(f"Window:   {result['tmin_s']} – {result['tmax_s']} s")
    click.echo(f"Channels: {', '.join(result['channels_used'])}")
    click.echo("")
    click.echo(f"Recommended IAF:     {iaf_hz:.2f} Hz")
    click.echo(f"Training band:       {band[0]:.1f} – {band[1]:.1f} Hz")
    click.echo(f"Personalized / fixed: {result['personalized_to_fixed_ratio']:.2f}×")
    click.echo("")
    click.echo(f"Figure: {result['figure']}")
    click.echo(f"JSON:   {result['json']}")


@main.command("visualize")
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False, exists=True),
    default=Path("outputs"),
    show_default=True,
    help="Directory containing iaf_results.csv and band_scores.csv.",
)
def visualize_command(output_dir: Path) -> None:
    """Build summary dashboard from existing pipeline outputs."""
    iaf_df, score_df = load_outputs(output_dir)
    summary_path = plot_summary_dashboard(iaf_df, score_df, output_dir / "summary_dashboard.png")
    click.echo(f"Saved summary dashboard: {summary_path}")
    click.echo(f"Per-segment figures: {output_dir / 'figures'}")


if __name__ == "__main__":
    main()
