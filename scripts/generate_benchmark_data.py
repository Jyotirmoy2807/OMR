"""Generate canonical OMR configs, ground truth, and clean/stress benchmark sheets."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import qrcode

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import get_logger
from src.schemas import (
    AnswerKeyConfig,
    BoundingBox,
    BubbleCoord,
    CodeROISpec,
    FiducialSpec,
    Point2D,
    QuestionSpec,
    ScoringRules,
    TemplateConfig,
)

LOGGER = get_logger("generate_benchmark_data")

PAGE_W = 1654
PAGE_H = 2339
DPI = 200
FIDUCIAL_SIZE = 64
BUBBLE_RADIUS = 18.0
OPTIONS = ["A", "B", "C", "D"]
SETS = ["SET_A", "SET_B", "SET_C"]


def build_canonical_template() -> TemplateConfig:
    """Create the canonical 50-question 200-DPI A4 OMR template specification."""
    fiducials = [
        FiducialSpec(
            name="TL",
            search_quadrant=BoundingBox(x=10, y=10, width=280, height=280),
            expected_center=Point2D(x=110.0, y=110.0),
            min_area=1200.0,
            max_area=12000.0,
            min_solidity=0.85,
        ),
        FiducialSpec(
            name="TR",
            search_quadrant=BoundingBox(x=PAGE_W - 290, y=10, width=280, height=280),
            expected_center=Point2D(x=float(PAGE_W - 110), y=110.0),
            min_area=1200.0,
            max_area=12000.0,
            min_solidity=0.85,
        ),
        FiducialSpec(
            name="BR",
            search_quadrant=BoundingBox(
                x=PAGE_W - 290, y=PAGE_H - 290, width=280, height=280
            ),
            expected_center=Point2D(x=float(PAGE_W - 110), y=float(PAGE_H - 110)),
            min_area=1200.0,
            max_area=12000.0,
            min_solidity=0.85,
        ),
        FiducialSpec(
            name="BL",
            search_quadrant=BoundingBox(x=10, y=PAGE_H - 290, width=280, height=280),
            expected_center=Point2D(x=110.0, y=float(PAGE_H - 110)),
            min_area=1200.0,
            max_area=12000.0,
            min_solidity=0.85,
        ),
    ]

    questions: list[QuestionSpec] = []
    for q_idx in range(50):
        q_num = q_idx + 1
        col = 0 if q_idx < 25 else 1
        row = q_idx % 25
        base_x = 260.0 if col == 0 else 1000.0
        y = 520.0 + row * 64.0
        bubbles = [
            BubbleCoord(
                option=opt,
                x=base_x + opt_idx * 100.0,
                y=y,
                radius=BUBBLE_RADIUS,
            )
            for opt_idx, opt in enumerate(OPTIONS)
        ]
        questions.append(
            QuestionSpec(
                question_id=f"Q{q_num:02d}",
                question_number=q_num,
                bubbles=bubbles,
            )
        )

    return TemplateConfig(
        name="canonical_50q_a4_200dpi",
        page_width=PAGE_W,
        page_height=PAGE_H,
        dpi=DPI,
        default_bubble_radius=BUBBLE_RADIUS,
        fiducials=fiducials,
        code_roi=CodeROISpec(
            mode="qr_barcode",
            roi=BoundingBox(x=1220, y=130, width=220, height=220),
            padding_ratio=0.05,
        ),
        questions=questions,
    )


def build_public_adrian_configs() -> tuple[TemplateConfig, AnswerKeyConfig]:
    """Create template and answer key aligned with Udayraj123/OMRChecker Adrian sample."""
    w, h = 300, 400
    fiducials = [
        FiducialSpec(
            name="TL",
            search_quadrant=BoundingBox(x=0, y=0, width=100, height=100),
            expected_center=Point2D(x=0.0, y=0.0),
            min_area=100.0,
            max_area=5000.0,
            min_solidity=0.85,
        ),
        FiducialSpec(
            name="TR",
            search_quadrant=BoundingBox(x=w - 100, y=0, width=100, height=100),
            expected_center=Point2D(x=float(w - 1), y=0.0),
            min_area=100.0,
            max_area=5000.0,
            min_solidity=0.85,
        ),
        FiducialSpec(
            name="BR",
            search_quadrant=BoundingBox(x=w - 100, y=h - 100, width=100, height=100),
            expected_center=Point2D(x=float(w - 1), y=float(h - 1)),
            min_area=100.0,
            max_area=5000.0,
            min_solidity=0.85,
        ),
        FiducialSpec(
            name="BL",
            search_quadrant=BoundingBox(x=0, y=h - 100, width=100, height=100),
            expected_center=Point2D(x=0.0, y=float(h - 1)),
            min_area=100.0,
            max_area=5000.0,
            min_solidity=0.85,
        ),
    ]
    opts = ["A", "B", "C", "D", "E"]
    questions = []
    for q_idx in range(5):
        y = 60.0 + 12.5 + q_idx * 52.0
        bubbles = [
            BubbleCoord(option=opt, x=65.0 + 12.5 + opt_idx * 41.0, y=y, radius=12.5)
            for opt_idx, opt in enumerate(opts)
        ]
        questions.append(
            QuestionSpec(question_id=f"q{q_idx + 1}", question_number=q_idx + 1, bubbles=bubbles)
        )
    template = TemplateConfig(
        name="omrchecker_adrian_5q",
        page_width=w,
        page_height=h,
        dpi=150,
        default_bubble_radius=12.5,
        fiducials=fiducials,
        code_roi=CodeROISpec(
            mode="qr_barcode",
            roi=BoundingBox(x=10, y=10, width=40, height=40),
            padding_ratio=0.05,
        ),
        questions=questions,
    )
    answer_key = AnswerKeyConfig(
        exam_name="OMRChecker_Adrian_Sample",
        rules=ScoringRules(
            correct_weight=1.0,
            incorrect_weight=0.0,
            blank_weight=0.0,
            multi_mark_weight=0.0,
            ambiguous_weight=0.0,
        ),
        sets={"DEFAULT": {"q1": "C", "q2": "E", "q3": "A", "q4": "B", "q5": "B"}},
    )
    return template, answer_key


def build_answer_key(seed: int = 42) -> AnswerKeyConfig:
    """Build deterministic multi-set answer key for 50 questions."""
    rng = np.random.default_rng(seed)
    sets: dict[str, dict[str, str]] = {}
    for set_name in SETS:
        choices = rng.choice(OPTIONS, size=50)
        sets[set_name] = {f"Q{idx + 1:02d}": str(choices[idx]) for idx in range(50)}
    return AnswerKeyConfig(
        exam_name="Standard_OMR_Evaluation_50Q",
        rules=ScoringRules(
            correct_weight=4.0,
            incorrect_weight=-1.0,
            blank_weight=0.0,
            multi_mark_weight=-1.0,
            ambiguous_weight=0.0,
        ),
        sets=sets,
    )


def _render_qr_patch(payload: str, size: int) -> np.ndarray:
    """Render a crisp grayscale QR code image resized cleanly with nearest-neighbor."""
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=2,
    )
    qr.add_data(payload)
    qr.make(fit=True)
    pil_img = qr.make_image(fill_color="black", back_color="white").convert("L")
    arr = np.array(pil_img, dtype=np.uint8)
    return cv2.resize(arr, (size, size), interpolation=cv2.INTER_NEAREST)


def _draw_filled_bubble(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    intensity: int,
    rng: np.random.Generator,
    fill_fraction: float = 1.0,
) -> None:
    """Draw a realistic hand-shaded circular mark inside a bubble."""
    ix, iy = int(round(cx)), int(round(cy))
    fill_r = max(4, int(round((radius - 2.0) * np.sqrt(np.clip(fill_fraction, 0.1, 1.0)))))
    if fill_fraction >= 0.9:
        cv2.circle(canvas, (ix, iy), fill_r, (intensity, intensity, intensity), -1, cv2.LINE_AA)
        # Add subtle graphite texture inside the mark
        y0, y1 = max(0, iy - fill_r), min(canvas.shape[0], iy + fill_r + 1)
        x0, x1 = max(0, ix - fill_r), min(canvas.shape[1], ix + fill_r + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask = (xx - ix) ** 2 + (yy - iy) ** 2 <= (fill_r - 1) ** 2
        tex = rng.normal(0.0, 8.0, size=(y1 - y0, x1 - x0))
        patch = canvas[y0:y1, x0:x1].astype(np.float32)
        for ch in range(3):
            patch[:, :, ch][mask] = np.clip(patch[:, :, ch][mask] + tex[mask], 8, 240)
        canvas[y0:y1, x0:x1] = patch.astype(np.uint8)
    else:
        # Partial erasure: patchy residual arc/center
        cv2.circle(canvas, (ix, iy), fill_r, (intensity, intensity, intensity), -1, cv2.LINE_AA)
        eraser_x = ix + int(round(radius * 0.2))
        cv2.circle(canvas, (eraser_x, iy), max(3, fill_r - 1), (225, 225, 225), -1, cv2.LINE_AA)


def render_sheet_image(
    template: TemplateConfig,
    sheet_code: str,
    responses: dict[str, list[str]],
    rng: np.random.Generator,
    *,
    faint_pencil: bool = False,
    erasure_map: Optional[dict[str, str]] = None,
    corrupt_qr: bool = False,
    ink_smudge: bool = False,
) -> np.ndarray:
    """Render an OMR sheet with fiducials, QR code, and marked bubbles."""
    base_val = int(rng.integers(242, 249))
    canvas = np.full((template.page_height, template.page_width, 3), base_val, dtype=np.uint8)

    # Low-frequency paper grain
    coarse = rng.normal(0.0, 2.2, size=(template.page_height // 8, template.page_width // 8)).astype(
        np.float32
    )
    grain = cv2.resize(coarse, (template.page_width, template.page_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.clip(canvas.astype(np.float32) + grain[:, :, None], 0, 255).astype(np.uint8)

    # Corner square fiducials
    half = FIDUCIAL_SIZE // 2
    for fid in template.fiducials:
        cx = int(round(fid.expected_center.x))
        cy = int(round(fid.expected_center.y))
        cv2.rectangle(
            canvas,
            (cx - half, cy - half),
            (cx + half, cy + half),
            (18, 18, 18),
            -1,
        )

    # Header block and divider
    cv2.rectangle(canvas, (220, 95), (1180, 355), (65, 65, 65), 2)
    cv2.putText(
        canvas,
        "OPTICAL MARK RECOGNITION EVALUATION SHEET",
        (250, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"SHEET REF: {sheet_code}   USE DARK INK OR HB PENCIL",
        (250, 210),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "FILL ONE CIRCLE COMPLETELY PER QUESTION",
        (250, 265),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )
    cv2.line(canvas, (150, 405), (template.page_width - 150, 405), (90, 90, 90), 2)

    # Column option headers
    for base_x in (260, 1000):
        for idx, opt in enumerate(OPTIONS):
            cv2.putText(
                canvas,
                opt,
                (int(base_x + idx * 100 - 8), 465),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (40, 40, 40),
                2,
                cv2.LINE_AA,
            )

    # Embedded QR code
    roi = template.code_roi.roi
    qr_gray = _render_qr_patch(sheet_code, roi.width)
    qr_bgr = cv2.cvtColor(qr_gray, cv2.COLOR_GRAY2BGR)
    canvas[roi.y : roi.y + roi.height, roi.x : roi.x + roi.width] = qr_bgr
    cv2.rectangle(
        canvas,
        (roi.x - 4, roi.y - 4),
        (roi.x + roi.width + 4, roi.y + roi.height + 4),
        (90, 90, 90),
        1,
    )
    if corrupt_qr:
        # Heavy occlusion blocks across finder patterns and payload
        cv2.rectangle(
            canvas,
            (roi.x + 15, roi.y + 15),
            (roi.x + roi.width - 15, roi.y + roi.height - 15),
            (25, 25, 25),
            -1,
        )
        cv2.line(
            canvas,
            (roi.x, roi.y),
            (roi.x + roi.width, roi.y + roi.height),
            (240, 240, 240),
            18,
        )

    # Question numbers and bubble outlines + fills
    erasure_map = erasure_map or {}
    for q in template.questions:
        first_b = q.bubbles[0]
        cv2.putText(
            canvas,
            f"{q.question_number:02d}.",
            (int(first_b.x - 88), int(first_b.y + 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (45, 45, 45),
            2,
            cv2.LINE_AA,
        )
        marked = set(responses.get(q.question_id, []))
        erased_opt = erasure_map.get(q.question_id)

        for b in q.bubbles:
            ix, iy = int(round(b.x)), int(round(b.y))
            cv2.circle(canvas, (ix, iy), int(round(b.radius)), (55, 55, 55), 2, cv2.LINE_AA)
            if b.option in marked:
                intensity = (
                    int(rng.integers(140, 165))
                    if faint_pencil
                    else int(rng.integers(24, 58))
                )
                _draw_filled_bubble(canvas, b.x, b.y, b.radius, intensity, rng, fill_fraction=1.0)
            elif erased_opt == b.option:
                # 25% residual fill from incomplete erasure
                _draw_filled_bubble(
                    canvas,
                    b.x,
                    b.y,
                    b.radius,
                    int(rng.integers(165, 190)),
                    rng,
                    fill_fraction=0.25,
                )

    if ink_smudge:
        # Smudge streaks in margin and near a couple of non-bubble gaps
        for sx, sy in [(690, 720), (730, 1280), (1410, 960)]:
            cv2.ellipse(canvas, (sx, sy), (36, 10), 22, 0, 360, (125, 125, 125), -1, cv2.LINE_AA)

    # Mild scanner blur + sensor noise
    blurred = cv2.GaussianBlur(canvas, (3, 3), 0.55)
    noise = rng.normal(0.0, 2.2, size=blurred.shape).astype(np.float32)
    return np.clip(blurred.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _apply_affine_rotation(
    image: np.ndarray,
    angle_deg: float,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    expand_canvas: bool = False,
) -> np.ndarray:
    h, w = image.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    if expand_canvas:
        cos_a = abs(mat[0, 0])
        sin_a = abs(mat[0, 1])
        out_w = int(np.ceil(h * sin_a + w * cos_a)) + 40
        out_h = int(np.ceil(h * cos_a + w * sin_a)) + 40
        mat[0, 2] += (out_w / 2.0) - (w / 2.0) + shift_x
        mat[1, 2] += (out_h / 2.0) - (h / 2.0) + shift_y
    else:
        out_w, out_h = w, h
        mat[0, 2] += shift_x
        mat[1, 2] += shift_y
    return cv2.warpAffine(
        image,
        mat,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(215, 215, 215),
    )


def _apply_projective_tilt(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = image.shape[:2]
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    jitter = np.float32(
        [
            [rng.uniform(20, 45), rng.uniform(15, 35)],
            [w - 1 - rng.uniform(30, 65), rng.uniform(25, 55)],
            [w - 1 - rng.uniform(15, 35), h - 1 - rng.uniform(20, 45)],
            [rng.uniform(25, 55), h - 1 - rng.uniform(15, 40)],
        ]
    )
    homography = cv2.getPerspectiveTransform(src, jitter)
    return cv2.warpPerspective(
        image,
        homography,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(210, 210, 210),
    )


def _apply_shadow_gradient(image: np.ndarray, direction: int) -> np.ndarray:
    h, w = image.shape[:2]
    if direction % 2 == 0:
        ramp = np.linspace(0.52, 1.04, w, dtype=np.float32)[None, :]
        grad = np.repeat(ramp, h, axis=0)
    else:
        ramp = np.linspace(1.03, 0.50, h, dtype=np.float32)[:, None]
        grad = np.repeat(ramp, w, axis=1)
    return np.clip(image.astype(np.float32) * grad[:, :, None], 0, 255).astype(np.uint8)


def _apply_brightness_shift(image: np.ndarray, factor: float) -> np.ndarray:
    shifted = image.astype(np.float32) * (1.0 + factor) + (factor * 30.0)
    return np.clip(shifted, 0, 255).astype(np.uint8)


def _apply_low_contrast(image: np.ndarray) -> np.ndarray:
    # Compress contrast around mid-light gray (alpha=0.45)
    f = image.astype(np.float32)
    compressed = 165.0 + 0.45 * (f - 165.0)
    return np.clip(compressed, 0, 255).astype(np.uint8)


def _apply_gaussian_noise(
    image: np.ndarray, sigma: float, rng: np.random.Generator
) -> np.ndarray:
    noise = rng.normal(0.0, sigma, size=image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _apply_low_resolution(image: np.ndarray, target_dpi: int = 150) -> np.ndarray:
    scale = target_dpi / float(DPI)
    h, w = image.shape[:2]
    small = cv2.resize(
        image, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA
    )
    return small


def compute_expected_score(
    responses: dict[str, list[str]],
    answer_key: AnswerKeyConfig,
    paper_set: str,
) -> float:
    """Compute ground-truth score using AnswerKeyConfig rules."""
    key_map = answer_key.sets[paper_set]
    rules = answer_key.rules
    total = 0.0
    for q_id, expected in key_map.items():
        chosen = responses.get(q_id, [])
        if len(chosen) == 0:
            total += rules.blank_weight
        elif len(chosen) > 1:
            total += rules.multi_mark_weight
        elif chosen[0] == expected:
            total += rules.correct_weight
        else:
            total += rules.incorrect_weight
    return float(total)


def _sample_responses(
    answer_key: AnswerKeyConfig,
    paper_set: str,
    rng: np.random.Generator,
    *,
    accuracy_rate: float = 0.72,
    blank_rate: float = 0.08,
    force_multi_mark_count: int = 0,
) -> dict[str, list[str]]:
    key_map = answer_key.sets[paper_set]
    responses: dict[str, list[str]] = {}
    multi_indices = set()
    if force_multi_mark_count > 0:
        multi_indices = set(
            int(i) for i in rng.choice(50, size=force_multi_mark_count, replace=False)
        )

    for idx in range(50):
        q_id = f"Q{idx + 1:02d}"
        correct = key_map[q_id]
        if idx in multi_indices:
            wrong_choices = [o for o in OPTIONS if o != correct]
            second = str(rng.choice(wrong_choices))
            responses[q_id] = sorted([correct, second])
            continue
        draw = float(rng.random())
        if draw < blank_rate:
            responses[q_id] = []
        elif draw < blank_rate + (1.0 - blank_rate) * accuracy_rate:
            responses[q_id] = [correct]
        else:
            wrong_choices = [o for o in OPTIONS if o != correct]
            responses[q_id] = [str(rng.choice(wrong_choices))]
    return responses


def generate_all(base_dir: Path | None = None, seed: int = 42) -> None:
    """Create configs, clean/stress benchmark sheets, and ground_truth.csv."""
    root = (base_dir or BASE_DIR).resolve()
    configs_dir = root / "configs"
    clean_dir = root / "data" / "synthetic_benchmark" / "clean"
    stress_dir = root / "data" / "synthetic_benchmark" / "stress"
    configs_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)
    stress_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    template = build_canonical_template()
    answer_key = build_answer_key(seed=seed)
    pub_template, pub_key = build_public_adrian_configs()

    (configs_dir / "template.json").write_text(template.model_dump_json(indent=2), encoding="utf-8")
    (configs_dir / "answer_key.json").write_text(
        answer_key.model_dump_json(indent=2), encoding="utf-8"
    )
    (configs_dir / "public_template.json").write_text(
        pub_template.model_dump_json(indent=2), encoding="utf-8"
    )
    (configs_dir / "public_answer_key.json").write_text(
        pub_key.model_dump_json(indent=2), encoding="utf-8"
    )

    code_map_rows: list[dict[str, str]] = []
    gt_rows: list[dict[str, str]] = []
    q_cols = [f"Q{i + 1:02d}" for i in range(50)]

    # 1. Clean benchmark split (100 sheets)
    for idx in range(1, 101):
        sheet_id = f"clean_{idx:04d}"
        sheet_code = f"OMR-2026-{idx:04d}"
        rollno = f"2026{idx:04d}"
        candidate_name = f"Candidate {idx:04d}"
        paper_set = SETS[(idx - 1) % len(SETS)]

        code_map_rows.append(
            {
                "sheet_code": sheet_code,
                "rollno": rollno,
                "candidate_name": candidate_name,
                "paper_set": paper_set,
            }
        )

        responses = _sample_responses(answer_key, paper_set, rng)
        img = render_sheet_image(template, sheet_code, responses, rng)
        # Mild realistic scan micro-shift/rotation on clean sheets
        img = _apply_affine_rotation(
            img,
            angle_deg=float(rng.uniform(-1.2, 1.2)),
            shift_x=float(rng.uniform(-6.0, 6.0)),
            shift_y=float(rng.uniform(-6.0, 6.0)),
        )
        img_path = clean_dir / f"{sheet_id}.png"
        cv2.imwrite(str(img_path), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])

        score = compute_expected_score(responses, answer_key, paper_set)
        row = {
            "sheet_id": sheet_id,
            "split": "clean",
            "perturbation_type": "none",
            "perturbation_level": "clean",
            "image_path": str(img_path.relative_to(root)).replace("\\", "/"),
            "sheet_code": sheet_code,
            "rollno": rollno,
            "paper_set": paper_set,
            "expected_flags": "",
            "expected_score": f"{score:.2f}",
        }
        for q_id in q_cols:
            row[q_id] = "|".join(responses[q_id])
        gt_rows.append(row)

    # 2. Stress-test split (60 sheets across perturbation families)
    stress_specs: list[tuple[str, str]] = [
        ("rotation", "+5deg"),
        ("rotation", "+5deg"),
        ("rotation", "-5deg"),
        ("rotation", "-5deg"),
        ("rotation", "+10deg"),
        ("rotation", "+10deg"),
        ("rotation", "-10deg"),
        ("rotation", "-10deg"),
        ("rotation", "+15deg"),
        ("rotation", "+15deg"),
        ("rotation", "-15deg"),
        ("rotation", "-15deg"),
        ("projective_tilt", "mild"),
        ("projective_tilt", "mild"),
        *[("shadow_gradient", f"dir_{i % 2}") for i in range(5)],
        *[("brightness_shift", "+30pct") for _ in range(3)],
        *[("brightness_shift", "-30pct") for _ in range(3)],
        *[("low_contrast", "compressed") for _ in range(3)],
        *[("faint_pencil", "hb_light") for _ in range(4)],
        *[("partial_erasure", "25pct_residual") for _ in range(4)],
        *[("ink_smudge", "margin_smudge") for _ in range(3)],
        ("gaussian_noise", "sigma_5"),
        ("gaussian_noise", "sigma_5"),
        ("gaussian_noise", "sigma_15"),
        ("gaussian_noise", "sigma_15"),
        ("gaussian_noise", "sigma_25"),
        ("gaussian_noise", "sigma_25"),
        *[("low_resolution", "150dpi") for _ in range(3)],
        *[("corrupted_qr", "occluded") for _ in range(3)],
        *[("unmapped_code", "missing_map") for _ in range(3)],
        *[("duplicate_rollno", "dup_roll") for _ in range(3)],
        *[("multi_mark", "multi_4q") for _ in range(3)],
    ]
    assert len(stress_specs) == 60

    unmapped_idx = 0
    dup_idx = 0
    for idx, (p_type, p_level) in enumerate(stress_specs, start=1):
        sheet_id = f"stress_{idx:04d}"
        paper_set = SETS[(idx - 1) % len(SETS)]
        expected_flags = ""

        if p_type == "unmapped_code":
            unmapped_idx += 1
            sheet_code = f"OMR-UNMAP-{unmapped_idx:04d}"
            rollno = ""
            expected_flags = "UNMAPPED_CODE"
        elif p_type == "duplicate_rollno":
            dup_idx += 1
            sheet_code = f"OMR-DUP-{dup_idx:04d}"
            rollno = f"2026{dup_idx:04d}"
            expected_flags = "DUPLICATE_ROLLNO"
            code_map_rows.append(
                {
                    "sheet_code": sheet_code,
                    "rollno": rollno,
                    "candidate_name": f"Duplicate Candidate {dup_idx:04d}",
                    "paper_set": paper_set,
                }
            )
        else:
            sheet_code = f"OMR-STR-{idx:04d}"
            rollno = f"20261{idx:03d}"
            code_map_rows.append(
                {
                    "sheet_code": sheet_code,
                    "rollno": rollno,
                    "candidate_name": f"Stress Candidate {idx:04d}",
                    "paper_set": paper_set,
                }
            )
            if p_type == "corrupted_qr":
                expected_flags = "UNREADABLE_CODE"
            elif p_type == "multi_mark":
                expected_flags = "MULTI_MARK_DETECTED"

        responses = _sample_responses(
            answer_key,
            paper_set,
            rng,
            force_multi_mark_count=4 if p_type == "multi_mark" else 0,
        )

        erasure_map: dict[str, str] = {}
        if p_type == "partial_erasure":
            # Add partial erasure marks on 6 single-marked questions
            single_qids = [q_id for q_id, val in responses.items() if len(val) == 1]
            for q_id in single_qids[:6]:
                wrong_opts = [o for o in OPTIONS if o != responses[q_id][0]]
                erasure_map[q_id] = str(rng.choice(wrong_opts))

        img = render_sheet_image(
            template,
            sheet_code,
            responses,
            rng,
            faint_pencil=(p_type == "faint_pencil"),
            erasure_map=erasure_map,
            corrupt_qr=(p_type == "corrupted_qr"),
            ink_smudge=(p_type == "ink_smudge"),
        )

        if p_type == "rotation":
            angle = float(p_level.replace("deg", ""))
            img = _apply_affine_rotation(img, angle_deg=angle, expand_canvas=True)
        elif p_type == "projective_tilt":
            img = _apply_projective_tilt(img, rng)
        elif p_type == "shadow_gradient":
            img = _apply_shadow_gradient(img, idx)
        elif p_type == "brightness_shift":
            factor = 0.30 if p_level == "+30pct" else -0.30
            img = _apply_brightness_shift(img, factor)
        elif p_type == "low_contrast":
            img = _apply_low_contrast(img)
        elif p_type == "gaussian_noise":
            sigma = float(p_level.split("_")[1])
            img = _apply_gaussian_noise(img, sigma, rng)
        elif p_type == "low_resolution":
            img = _apply_low_resolution(img, target_dpi=150)

        img_path = stress_dir / f"{sheet_id}.png"
        cv2.imwrite(str(img_path), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])

        score = (
            0.0
            if p_type in {"corrupted_qr", "unmapped_code"}
            else compute_expected_score(responses, answer_key, paper_set)
        )
        row = {
            "sheet_id": sheet_id,
            "split": "stress",
            "perturbation_type": p_type,
            "perturbation_level": p_level,
            "image_path": str(img_path.relative_to(root)).replace("\\", "/"),
            "sheet_code": sheet_code,
            "rollno": rollno,
            "paper_set": paper_set,
            "expected_flags": expected_flags,
            "expected_score": f"{score:.2f}",
        }
        for q_id in q_cols:
            row[q_id] = "|".join(responses[q_id])
        gt_rows.append(row)

    # Write code_to_rollno.csv
    with (configs_dir / "code_to_rollno.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["sheet_code", "rollno", "candidate_name", "paper_set"]
        )
        writer.writeheader()
        writer.writerows(code_map_rows)

    # Write ground_truth.csv
    gt_fieldnames = [
        "sheet_id",
        "split",
        "perturbation_type",
        "perturbation_level",
        "image_path",
        "sheet_code",
        "rollno",
        "paper_set",
        "expected_flags",
        "expected_score",
        *q_cols,
    ]
    with (root / "data" / "ground_truth.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=gt_fieldnames)
        writer.writeheader()
        writer.writerows(gt_rows)

    LOGGER.info(
        "Built benchmark dataset: %d clean sheets, %d stress sheets, %d code mappings",
        100,
        len(stress_specs),
        len(code_map_rows),
    )


if __name__ == "__main__":
    generate_all()
