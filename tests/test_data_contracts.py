"""Data contract and corpus integrity tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.config import BASE_DIR, get_settings
from src.schemas import AnswerKeyConfig, CodeMapEntry, TemplateConfig


def test_settings_env_override(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OMR_OUTPUT_DIR", str(tmp_path / "custom_out"))
    monkeypatch.setenv("OMR_TARGET_DPI", "300")
    settings = get_settings()
    assert settings.output_dir == (tmp_path / "custom_out").resolve()
    assert settings.target_dpi == 300


def test_canonical_and_public_templates_valid() -> None:
    for rel in ("configs/template.json", "configs/public_template.json"):
        data = json.loads((BASE_DIR / rel).read_text(encoding="utf-8"))
        tpl = TemplateConfig.model_validate(data)
        assert tpl.page_width > 0 and tpl.page_height > 0
        assert len(tpl.fiducials) == 4

    canonical = TemplateConfig.model_validate_json(
        (BASE_DIR / "configs" / "template.json").read_text(encoding="utf-8")
    )
    assert len(canonical.questions) == 50
    assert all(len(q.bubbles) == 4 for q in canonical.questions)


def test_answer_keys_valid() -> None:
    key = AnswerKeyConfig.model_validate_json(
        (BASE_DIR / "configs" / "answer_key.json").read_text(encoding="utf-8")
    )
    assert set(key.sets.keys()) == {"SET_A", "SET_B", "SET_C"}
    assert key.rules.correct_weight == 4.0
    assert key.rules.incorrect_weight == -1.0
    for q_map in key.sets.values():
        assert len(q_map) == 50

    pub_key = AnswerKeyConfig.model_validate_json(
        (BASE_DIR / "configs" / "public_answer_key.json").read_text(encoding="utf-8")
    )
    assert "DEFAULT" in pub_key.sets
    assert len(pub_key.sets["DEFAULT"]) == 5


def test_code_to_rollno_and_ground_truth_corpus() -> None:
    with (BASE_DIR / "configs" / "code_to_rollno.csv").open("r", encoding="utf-8") as f:
        code_rows = list(csv.DictReader(f))
    entries = [CodeMapEntry.model_validate(r) for r in code_rows]
    assert len(entries) >= 150
    assert not any(e.sheet_code.startswith("OMR-UNMAP-") for e in entries)

    with (BASE_DIR / "data" / "ground_truth.csv").open("r", encoding="utf-8") as f:
        gt_rows = list(csv.DictReader(f))
    assert len(gt_rows) == 160
    clean_rows = [r for r in gt_rows if r["split"] == "clean"]
    stress_rows = [r for r in gt_rows if r["split"] == "stress"]
    assert len(clean_rows) == 100
    assert len(stress_rows) == 60

    for row in gt_rows:
        img_file = BASE_DIR / row["image_path"]
        assert img_file.exists(), f"Missing benchmark image: {img_file}"


def test_public_dataset_present() -> None:
    adrian = BASE_DIR / "data" / "raw_public" / "adrian" / "adrian_omr.png"
    adrian_pdf = BASE_DIR / "data" / "raw_public" / "adrian" / "AdrianSample.pdf"
    upsc = BASE_DIR / "data" / "raw_public" / "upsc_mock" / "angle-1.jpg"
    assert adrian.exists()
    assert adrian_pdf.exists()
    assert upsc.exists()
