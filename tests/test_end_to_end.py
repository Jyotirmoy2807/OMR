"""End-to-end pipeline and CLI verification tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from typer.testing import CliRunner

from main import app
from src.config import BASE_DIR
from src.pipeline import evaluate_batch
from src.schemas import EvaluationResult


def test_end_to_end_clean_subset_and_cli(tmp_path: Path) -> None:
    out_dir = tmp_path / "clean_e2e"
    clean_dir = BASE_DIR / "data" / "synthetic_benchmark" / "clean"

    # Run batch evaluation via pipeline on full clean dataset using multiprocessing
    results = evaluate_batch(
        input_path=clean_dir,
        output_dir=out_dir,
        workers=4,
        save_overlays=True,
    )
    assert len(results) == 100

    with (BASE_DIR / "data" / "ground_truth.csv").open("r", encoding="utf-8") as f:
        gt_by_id = {
            r["sheet_id"]: r for r in csv.DictReader(f) if r["split"] == "clean"
        }

    for res in results:
        gt = gt_by_id[res.sheet_id]
        assert res.code_mapping.decoded_code == gt["sheet_code"]
        assert res.code_mapping.rollno == gt["rollno"]
        assert res.paper_set == gt["paper_set"]
        assert abs(res.total_score - float(gt["expected_score"])) < 1e-6
        assert not res.needs_review
        overlay_file = out_dir / "audit_overlays" / f"{res.sheet_id}.png"
        assert overlay_file.exists() and overlay_file.stat().st_size > 10000

    assert (out_dir / "results.csv").exists()
    assert (out_dir / "results.json").exists()
    assert (out_dir / "review_queue.csv").exists()

    parsed_json = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert len(parsed_json) == 100
    EvaluationResult.model_validate(parsed_json[0])


def test_cli_single_sheet_and_review_queue(tmp_path: Path) -> None:
    runner = CliRunner()
    single_sheet = (
        BASE_DIR / "data" / "synthetic_benchmark" / "stress" / "stress_0049.png"
    )
    out_dir = tmp_path / "cli_single"
    res = runner.invoke(
        app,
        ["evaluate", "--input", str(single_sheet), "--output", str(out_dir)],
    )
    assert res.exit_code == 0, res.output
    assert "Evaluated 1 sheet(s)" in res.output

    with (out_dir / "review_queue.csv").open("r", encoding="utf-8") as f:
        review_rows = list(csv.DictReader(f))
    assert len(review_rows) == 1
    assert "UNREADABLE_CODE" in review_rows[0]["flags"]
