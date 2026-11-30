"""Adaptive bubble reader unit and validation-split F1 tests."""

from __future__ import annotations

import csv

import cv2
import numpy as np
from sklearn.metrics import f1_score

from src.alignment import align_sheet
from src.bubble_reader import read_bubbles
from src.config import BASE_DIR
from src.ingestion import load_document
from src.schemas import QuestionStatus, TemplateConfig


def test_clean_validation_bubble_f1_above_target() -> None:
    template = TemplateConfig.model_validate_json(
        (BASE_DIR / "configs" / "template.json").read_text(encoding="utf-8")
    )
    with (BASE_DIR / "data" / "ground_truth.csv").open("r", encoding="utf-8") as f:
        clean_rows = [r for r in csv.DictReader(f) if r["split"] == "clean"]

    # Evaluate across 25 deterministic clean validation sheets (5,000 bubbles)
    val_rows = clean_rows[::4]
    y_true: list[int] = []
    y_pred: list[int] = []

    for row in val_rows:
        page = load_document(BASE_DIR / row["image_path"])[0]
        aligned = align_sheet(page.image_bgr, template)
        summary = read_bubbles(aligned.warped_norm, template)

        for q_read in summary.questions:
            gt_opts = set(filter(None, row[q_read.question_id].split("|")))
            for b_score in q_read.bubble_scores:
                y_true.append(1 if b_score.option in gt_opts else 0)
                y_pred.append(1 if b_score.is_marked else 0)

    bubble_f1 = float(f1_score(y_true, y_pred))
    assert bubble_f1 >= 0.995, f"Expected bubble F1 >= 0.995, got {bubble_f1:.4f}"


def test_blank_multi_mark_and_ambiguous_separation() -> None:
    template = TemplateConfig.model_validate_json(
        (BASE_DIR / "configs" / "template.json").read_text(encoding="utf-8")
    )
    with (BASE_DIR / "data" / "ground_truth.csv").open("r", encoding="utf-8") as f:
        stress_rows = [r for r in csv.DictReader(f) if r["perturbation_type"] == "multi_mark"]

    # 1. Verify MULTI_MARK and BLANK on multi_mark stress sheets
    for row in stress_rows:
        page = load_document(BASE_DIR / row["image_path"])[0]
        aligned = align_sheet(page.image_bgr, template)
        summary = read_bubbles(aligned.warped_norm, template)
        for q_read in summary.questions:
            gt_opts = [o for o in row[q_read.question_id].split("|") if o]
            if len(gt_opts) > 1:
                assert q_read.status == QuestionStatus.MULTI_MARK
                assert set(q_read.selected_options) == set(gt_opts)
            elif len(gt_opts) == 0:
                assert q_read.status == QuestionStatus.BLANK

    # 2. Verify AMBIGUOUS band triggers on borderline fill scores
    canvas = np.full((template.page_height, template.page_width), 248, dtype=np.uint8)
    for idx, q in enumerate(template.questions):
        for b in q.bubbles:
            cv2.circle(canvas, (int(b.x), int(b.y)), int(b.radius), 55, 2)
        if idx == 0:
            # Clear single mark on Q01-A
            b0 = q.bubbles[0]
            cv2.circle(canvas, (int(b0.x), int(b0.y)), int(b0.radius - 2), 25, -1)
        elif idx == 1:
            # Borderline partial fill inside Q02-B landing inside [tau - 0.06, tau + 0.06]
            b1 = q.bubbles[1]
            cv2.circle(canvas, (int(b1.x), int(b1.y)), int(b1.radius * 0.56), 115, -1)
        elif idx < 12:
            # Additional clear marks so dynamic threshold settles cleanly
            b_ok = q.bubbles[idx % 4]
            cv2.circle(canvas, (int(b_ok.x), int(b_ok.y)), int(b_ok.radius - 2), 25, -1)

    summary = read_bubbles(canvas, template)
    assert summary.questions[0].status == QuestionStatus.SINGLE_MARK
    assert summary.questions[0].selected_option == "A"
    assert summary.questions[1].status == QuestionStatus.AMBIGUOUS
    assert summary.questions[12].status == QuestionStatus.BLANK
