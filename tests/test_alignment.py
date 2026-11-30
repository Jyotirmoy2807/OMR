"""Ingestion and geometric alignment verification tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.alignment import align_sheet
from src.config import BASE_DIR
from src.ingestion import load_document
from src.schemas import TemplateConfig


def _load_canonical_template() -> TemplateConfig:
    return TemplateConfig.model_validate_json(
        (BASE_DIR / "configs" / "template.json").read_text(encoding="utf-8")
    )


def _rotate_with_canvas(image: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = image.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    cos_a, sin_a = abs(mat[0, 0]), abs(mat[0, 1])
    out_w = int(np.ceil(h * sin_a + w * cos_a)) + 40
    out_h = int(np.ceil(h * cos_a + w * sin_a)) + 40
    mat[0, 2] += (out_w / 2.0) - (w / 2.0)
    mat[1, 2] += (out_h / 2.0) - (h / 2.0)
    return cv2.warpAffine(
        image,
        mat,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(215, 215, 215),
    )


def test_pdf_and_image_ingestion() -> None:
    pdf_path = BASE_DIR / "data" / "raw_public" / "adrian" / "AdrianSample.pdf"
    pages = load_document(pdf_path, target_dpi=150)
    assert len(pages) == 2
    assert pages[0].image_bgr.ndim == 3 and pages[0].image_bgr.shape[2] == 3

    img_path = BASE_DIR / "data" / "synthetic_benchmark" / "clean" / "clean_0001.png"
    img_pages = load_document(img_path, target_dpi=200)
    assert len(img_pages) == 1
    assert img_pages[0].image_bgr.shape[:2] == (2339, 1654)


def test_alignment_clean_and_rotated_reprojection_error() -> None:
    template = _load_canonical_template()
    sample_paths = [
        BASE_DIR / "data" / "synthetic_benchmark" / "clean" / f"clean_{i:04d}.png"
        for i in range(1, 6)
    ]

    clean_errors: list[float] = []
    rotated_errors: list[float] = []

    for path in sample_paths:
        page = load_document(path)[0]
        aligned = align_sheet(page.image_bgr, template, source_path=str(path))
        assert aligned.result.method == "fiducial_quad"
        assert aligned.warped_bgr.shape[:2] == (template.page_height, template.page_width)
        clean_errors.append(aligned.result.reprojection_error_px)

        for angle in (-12.0, 12.0):
            rot_bgr = _rotate_with_canvas(page.image_bgr, angle)
            rot_aligned = align_sheet(rot_bgr, template, source_path=f"{path.name}@{angle}")
            assert rot_aligned.result.method == "fiducial_quad"
            rotated_errors.append(rot_aligned.result.reprojection_error_px)

    assert float(np.mean(clean_errors)) < 2.0
    assert float(np.mean(rotated_errors)) < 2.0


def test_alignment_public_sheet_boundary_fallback() -> None:
    pub_template = TemplateConfig.model_validate_json(
        (BASE_DIR / "configs" / "public_template.json").read_text(encoding="utf-8")
    )
    adrian_path = BASE_DIR / "data" / "raw_public" / "adrian" / "adrian_omr.png"
    page = load_document(adrian_path)[0]
    aligned = align_sheet(page.image_bgr, pub_template, source_path=str(adrian_path))
    assert aligned.result.method == "sheet_boundary_fallback"
    assert aligned.warped_bgr.shape[:2] == (400, 300)
    assert aligned.result.reprojection_error_px < 2.0
