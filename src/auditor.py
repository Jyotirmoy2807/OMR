"""Visual audit overlay renderer and tabular/JSON report exporters."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.alignment import AlignedSheet
from src.schemas import (
    BubbleReadSummary,
    EvaluationResult,
    QuestionStatus,
    TemplateConfig,
)

# BGR colors for visual audit overlays
COLOR_GREEN = (0, 190, 0)
COLOR_RED = (0, 0, 230)
COLOR_YELLOW = (0, 220, 255)
COLOR_BLUE = (255, 130, 0)
COLOR_GRAY = (160, 160, 160)


def render_audit_overlay(
    aligned: AlignedSheet,
    template: TemplateConfig,
    bubble_summary: BubbleReadSummary,
    evaluation: EvaluationResult,
) -> np.ndarray:
    """Render color-coded fiducial, code ROI, and question grading audit overlay."""
    canvas = aligned.warped_bgr.copy()

    # Blue overlays for detected/canonical fiducials and code ROI
    for pt in evaluation.alignment.canonical_corners:
        cx, cy = int(round(pt.x)), int(round(pt.y))
        cv2.rectangle(canvas, (cx - 34, cy - 34), (cx + 34, cy + 34), COLOR_BLUE, 3)

    roi = template.code_roi.roi
    cv2.rectangle(
        canvas,
        (roi.x, roi.y),
        (roi.x + roi.width, roi.y + roi.height),
        COLOR_BLUE,
        3,
    )
    code_label = evaluation.code_mapping.decoded_code or "UNREADABLE"
    cv2.putText(
        canvas,
        f"CODE: {code_label}",
        (roi.x, max(24, roi.y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        COLOR_BLUE,
        2,
        cv2.LINE_AA,
    )

    grade_by_qid = {g.question_id: g for g in evaluation.question_grades}
    read_by_qid = {q.question_id: q for q in bubble_summary.questions}

    for q_spec in template.questions:
        q_read = read_by_qid[q_spec.question_id]
        grade = grade_by_qid[q_spec.question_id]
        bubble_map = {b.option: b for b in q_spec.bubbles}

        if grade.outcome == "CORRECT" and q_read.selected_option in bubble_map:
            b = bubble_map[q_read.selected_option]
            cv2.circle(canvas, (int(round(b.x)), int(round(b.y))), int(round(b.radius + 3)), COLOR_GREEN, 3)
        elif grade.outcome == "INCORRECT":
            if q_read.selected_option in bubble_map:
                b_sel = bubble_map[q_read.selected_option]
                cv2.circle(
                    canvas,
                    (int(round(b_sel.x)), int(round(b_sel.y))),
                    int(round(b_sel.radius + 3)),
                    COLOR_RED,
                    3,
                )
            if grade.expected_option in bubble_map:
                b_exp = bubble_map[grade.expected_option]
                cv2.circle(
                    canvas,
                    (int(round(b_exp.x)), int(round(b_exp.y))),
                    int(round(b_exp.radius + 5)),
                    COLOR_GREEN,
                    2,
                )
        elif q_read.status in (QuestionStatus.MULTI_MARK, QuestionStatus.AMBIGUOUS):
            flagged = set(q_read.selected_options) | {
                bs.option for bs in q_read.bubble_scores if bs.is_ambiguous
            }
            for opt in flagged:
                if opt in bubble_map:
                    b_flag = bubble_map[opt]
                    cv2.circle(
                        canvas,
                        (int(round(b_flag.x)), int(round(b_flag.y))),
                        int(round(b_flag.radius + 4)),
                        COLOR_YELLOW,
                        3,
                    )
        elif grade.expected_option in bubble_map:
            b_exp = bubble_map[grade.expected_option]
            cv2.circle(
                canvas,
                (int(round(b_exp.x)), int(round(b_exp.y))),
                int(round(b_exp.radius + 3)),
                COLOR_GRAY,
                2,
            )

    # Top audit summary bar
    roll = evaluation.code_mapping.rollno or "N/A"
    pset = evaluation.paper_set or "N/A"
    flags_str = ",".join(f.value for f in evaluation.flags) if evaluation.flags else "NONE"
    summary_text = (
        f"ID: {evaluation.sheet_id} | ROLL: {roll} | SET: {pset} | "
        f"SCORE: {evaluation.total_score:.1f}/{evaluation.max_score:.1f} | FLAGS: {flags_str}"
    )
    cv2.rectangle(canvas, (15, 5), (template.page_width - 15, 42), (245, 245, 245), -1)
    cv2.putText(
        canvas,
        summary_text,
        (25, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    return canvas


def export_batch_reports(results: list[EvaluationResult], output_dir: Path) -> dict[str, Path]:
    """Write results.csv, results.json, and review_queue.csv under output_dir."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    results_csv = out / "results.csv"
    results_json = out / "results.json"
    review_csv = out / "review_queue.csv"

    csv_fields = [
        "sheet_id",
        "source_path",
        "page_index",
        "sheet_code",
        "rollno",
        "candidate_name",
        "paper_set",
        "alignment_method",
        "reprojection_error_px",
        "alignment_confidence",
        "dynamic_threshold",
        "total_score",
        "max_score",
        "correct_count",
        "incorrect_count",
        "blank_count",
        "multi_mark_count",
        "ambiguous_count",
        "needs_review",
        "flags",
        "processing_time_ms",
    ]
    with results_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "sheet_id": r.sheet_id,
                    "source_path": r.source_path,
                    "page_index": r.page_index,
                    "sheet_code": r.code_mapping.decoded_code or "",
                    "rollno": r.code_mapping.rollno or "",
                    "candidate_name": r.code_mapping.candidate_name or "",
                    "paper_set": r.paper_set or "",
                    "alignment_method": r.alignment.method,
                    "reprojection_error_px": f"{r.alignment.reprojection_error_px:.4f}",
                    "alignment_confidence": f"{r.alignment.confidence:.4f}",
                    "dynamic_threshold": f"{r.dynamic_threshold:.4f}",
                    "total_score": f"{r.total_score:.2f}",
                    "max_score": f"{r.max_score:.2f}",
                    "correct_count": r.correct_count,
                    "incorrect_count": r.incorrect_count,
                    "blank_count": r.blank_count,
                    "multi_mark_count": r.multi_mark_count,
                    "ambiguous_count": r.ambiguous_count,
                    "needs_review": str(r.needs_review).lower(),
                    "flags": "|".join(flag.value for flag in r.flags),
                    "processing_time_ms": f"{r.processing_time_ms:.2f}",
                }
            )

    review_fields = [
        "sheet_id",
        "source_path",
        "page_index",
        "sheet_code",
        "rollno",
        "flags",
        "alignment_confidence",
        "multi_mark_count",
        "ambiguous_count",
    ]
    with review_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=review_fields)
        writer.writeheader()
        for r in results:
            if not r.needs_review:
                continue
            writer.writerow(
                {
                    "sheet_id": r.sheet_id,
                    "source_path": r.source_path,
                    "page_index": r.page_index,
                    "sheet_code": r.code_mapping.decoded_code or "",
                    "rollno": r.code_mapping.rollno or "",
                    "flags": "|".join(flag.value for flag in r.flags),
                    "alignment_confidence": f"{r.alignment.confidence:.4f}",
                    "multi_mark_count": r.multi_mark_count,
                    "ambiguous_count": r.ambiguous_count,
                }
            )

    payload = [r.model_dump(mode="json") for r in results]
    results_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {
        "results_csv": results_csv,
        "results_json": results_json,
        "review_queue_csv": review_csv,
    }
