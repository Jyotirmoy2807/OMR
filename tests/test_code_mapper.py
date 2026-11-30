"""Embedded code decoding and roll-number mapping verification tests."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from src.alignment import align_sheet
from src.code_mapper import extract_and_map_code, load_code_map, mark_duplicate_rollnos
from src.config import BASE_DIR
from src.ingestion import load_document
from src.schemas import (
    BoundingBox,
    BubbleIDGridSpec,
    CodeMapEntry,
    CodeROISpec,
    ReviewFlag,
    TemplateConfig,
)


def test_clean_sheets_100pct_decode_and_mapping() -> None:
    template = TemplateConfig.model_validate_json(
        (BASE_DIR / "configs" / "template.json").read_text(encoding="utf-8")
    )
    code_map = load_code_map(BASE_DIR / "configs" / "code_to_rollno.csv")

    with (BASE_DIR / "data" / "ground_truth.csv").open("r", encoding="utf-8") as f:
        clean_rows = [r for r in csv.DictReader(f) if r["split"] == "clean"]

    # Verify a deterministic slice across all 100 clean sheets (every 5th sheet = 20 sheets, or full 100)
    # Full 100 clean sheets check ensures 100% decode/mapping accuracy on the clean corpus.
    for row in clean_rows:
        img_path = BASE_DIR / row["image_path"]
        page = load_document(img_path)[0]
        aligned = align_sheet(page.image_bgr, template, source_path=str(img_path))
        mapping = extract_and_map_code(
            aligned.warped_norm,
            template,
            code_map,
            warped_gray=aligned.warped_gray,
        )
        assert mapping.decoded_code == row["sheet_code"]
        assert mapping.rollno == row["rollno"]
        assert mapping.paper_set == row["paper_set"]
        assert mapping.flags == []


def test_anomaly_flags_unreadable_unmapped_and_duplicate() -> None:
    template = TemplateConfig.model_validate_json(
        (BASE_DIR / "configs" / "template.json").read_text(encoding="utf-8")
    )
    code_map = load_code_map(BASE_DIR / "configs" / "code_to_rollno.csv")

    with (BASE_DIR / "data" / "ground_truth.csv").open("r", encoding="utf-8") as f:
        stress_rows = list(csv.DictReader(f))

    # 1. Corrupted QR -> UNREADABLE_CODE
    corrupt_rows = [r for r in stress_rows if r["perturbation_type"] == "corrupted_qr"]
    assert len(corrupt_rows) == 3
    for row in corrupt_rows:
        page = load_document(BASE_DIR / row["image_path"])[0]
        aligned = align_sheet(page.image_bgr, template)
        mapping = extract_and_map_code(
            aligned.warped_norm, template, code_map, warped_gray=aligned.warped_gray
        )
        assert ReviewFlag.UNREADABLE_CODE in mapping.flags
        assert mapping.decoded_code is None

    # 2. Unmapped sheet code -> UNMAPPED_CODE
    unmapped_rows = [r for r in stress_rows if r["perturbation_type"] == "unmapped_code"]
    assert len(unmapped_rows) == 3
    for row in unmapped_rows:
        page = load_document(BASE_DIR / row["image_path"])[0]
        aligned = align_sheet(page.image_bgr, template)
        mapping = extract_and_map_code(
            aligned.warped_norm, template, code_map, warped_gray=aligned.warped_gray
        )
        assert mapping.decoded_code == row["sheet_code"]
        assert ReviewFlag.UNMAPPED_CODE in mapping.flags
        assert mapping.rollno is None

    # 3. Duplicate roll numbers across batch -> DUPLICATE_ROLLNO
    dup_rows = [r for r in stress_rows if r["perturbation_type"] == "duplicate_rollno"]
    clean_match_rows = [r for r in stress_rows if r["sheet_id"] in {"clean_0001", "clean_0002", "clean_0003"}]
    batch_mappings = []
    for row in clean_match_rows + dup_rows:
        page = load_document(BASE_DIR / row["image_path"])[0]
        aligned = align_sheet(page.image_bgr, template)
        batch_mappings.append(
            extract_and_map_code(
                aligned.warped_norm, template, code_map, warped_gray=aligned.warped_gray
            )
        )
    mark_duplicate_rollnos(batch_mappings)
    for mapping in batch_mappings:
        assert ReviewFlag.DUPLICATE_ROLLNO in mapping.flags


def test_bubble_id_decoder_mode() -> None:
    base_template = TemplateConfig.model_validate_json(
        (BASE_DIR / "configs" / "template.json").read_text(encoding="utf-8")
    )
    grid = BubbleIDGridSpec(
        columns=4,
        alphabet=["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
        origin_x=100.0,
        origin_y=100.0,
        dx=60.0,
        dy=50.0,
        radius=16.0,
    )
    bubble_template = base_template.model_copy(
        update={
            "code_roi": CodeROISpec(
                mode="bubble_id",
                roi=BoundingBox(x=70, y=70, width=260, height=520),
                padding_ratio=0.05,
                bubble_grid=grid,
            )
        }
    )

    canvas = np.full((bubble_template.page_height, bubble_template.page_width), 245, dtype=np.uint8)
    target_digits = ["4", "0", "7", "9"]
    for col_idx, ch in enumerate(target_digits):
        cx = int(round(grid.origin_x + col_idx * grid.dx))
        for row_idx, sym in enumerate(grid.alphabet):
            cy = int(round(grid.origin_y + row_idx * grid.dy))
            cv2.circle(canvas, (cx, cy), int(grid.radius), 50, 2)
            if sym == ch:
                cv2.circle(canvas, (cx, cy), int(grid.radius - 2), 25, -1)

    code_map = {
        "4079": CodeMapEntry(
            sheet_code="4079",
            rollno="20264079",
            candidate_name="Bubble Candidate",
            paper_set="SET_A",
        )
    }
    res = extract_and_map_code(canvas, bubble_template, code_map)
    assert res.decoded_code == "4079"
    assert res.decoder_used == "bubble_id"
    assert res.rollno == "20264079"
    assert res.flags == []
