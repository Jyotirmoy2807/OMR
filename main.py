"""Typer CLI entrypoint for OMR evaluation, benchmarking, and dataset generation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from src.config import get_logger, get_settings
from src.pipeline import evaluate_batch

app = typer.Typer(
    name="omr-evaluator",
    help="Modular Optical Mark Recognition (OMR) image processing and evaluation CLI.",
    add_completion=False,
)
LOGGER = get_logger("omr_cli")


@app.command("evaluate")
def cmd_evaluate(
    input_path: Path = typer.Option(
        ..., "--input", "-i", help="Path to a scanned OMR file or directory."
    ),
    output_dir: Path = typer.Option(
        Path("outputs/run"), "--output", "-o", help="Directory for reports and overlays."
    ),
    template: Optional[Path] = typer.Option(
        None, "--template", "-t", help="Path to template.json."
    ),
    answer_key: Optional[Path] = typer.Option(
        None, "--answer-key", "-k", help="Path to answer_key.json."
    ),
    code_map: Optional[Path] = typer.Option(
        None, "--code-map", "-m", help="Path to code_to_rollno.csv."
    ),
    workers: int = typer.Option(
        0, "--workers", "-w", help="Number of worker processes (0 = auto)."
    ),
    no_overlays: bool = typer.Option(
        False, "--no-overlays", help="Skip writing visual audit overlay PNGs."
    ),
) -> None:
    """Evaluate single or batched scanned OMR sheets."""
    settings = get_settings()
    results = evaluate_batch(
        input_path=input_path,
        output_dir=output_dir,
        template_path=template,
        answer_key_path=answer_key,
        code_map_path=code_map,
        workers=workers,
        save_overlays=not no_overlays,
        settings=settings,
    )
    flagged = sum(1 for r in results if r.needs_review)
    typer.echo(
        f"Evaluated {len(results)} sheet(s); {flagged} flagged for review. "
        f"Outputs written to {Path(output_dir).resolve()}"
    )


@app.command("generate-data")
def cmd_generate_data(
    seed: int = typer.Option(42, "--seed", help="Deterministic random seed."),
) -> None:
    """Build canonical configurations and clean/stress benchmark datasets."""
    from scripts.generate_benchmark_data import generate_all

    generate_all(seed=seed)
    typer.echo("Benchmark datasets and configuration files created.")


@app.command("benchmark")
def cmd_benchmark(
    output_dir: Path = typer.Option(
        Path("benchmarks"), "--output", "-o", help="Directory for benchmark metrics and plots."
    ),
    workers: int = typer.Option(
        0, "--workers", "-w", help="Worker count for throughput profiling (0 = auto)."
    ),
) -> None:
    """Run accuracy, stress-test, and throughput benchmarks."""
    from benchmarks.run_benchmarks import run_all_benchmarks

    metrics = run_all_benchmarks(output_dir=output_dir, workers=workers)
    clean_acc = metrics.get("clean", {}).get("question_accuracy", 0.0)
    typer.echo(
        f"Benchmarks complete. Clean question accuracy: {clean_acc:.4f}. "
        f"Artifacts saved to {Path(output_dir).resolve()}"
    )


if __name__ == "__main__":
    app()
