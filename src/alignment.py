"""Illumination normalization, fiducial detection, and homography rectification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.config import get_logger
from src.schemas import AlignmentResult, FiducialSpec, Point2D, TemplateConfig

LOGGER = get_logger(__name__)


@dataclass
class AlignedSheet:
    """Rectified canonical OMR sheet images and alignment diagnostics."""

    warped_bgr: np.ndarray
    warped_gray: np.ndarray
    warped_norm: np.ndarray
    warped_preprocessed: np.ndarray
    result: AlignmentResult


def normalize_illumination(gray: np.ndarray, bg_kernel_size: int = 85) -> np.ndarray:
    """Normalize uneven illumination using morphological closing background division."""
    h, w = gray.shape[:2]
    if min(w, h) < 1200:
        k = max(39, int(round(min(w, h) * 0.14)))
    else:
        k = max(39, bg_kernel_size)
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    norm = (gray.astype(np.float32) / (bg.astype(np.float32) + 1e-6)) * 255.0
    return np.clip(norm, 0.0, 255.0).astype(np.uint8)


def preprocess_gray(
    gray: np.ndarray, bg_kernel_size: int = 85
) -> tuple[np.ndarray, np.ndarray]:
    """Return (illumination_normalized, clahe_and_blurred) 8-bit grayscale images."""
    norm = normalize_illumination(gray, bg_kernel_size=bg_kernel_size)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(norm)
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
    return norm, blurred


def order_corners_clockwise(points: np.ndarray) -> np.ndarray:
    """Order 4 2D points clockwise as (TL, TR, BR, BL)."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    ordered[0] = pts[np.argmin(s)]  # TL
    ordered[2] = pts[np.argmax(s)]  # BR
    diff = np.diff(pts, axis=1).reshape(-1)
    ordered[1] = pts[np.argmin(diff)]  # TR
    ordered[3] = pts[np.argmax(diff)]  # BL
    return ordered


def _extract_square_candidates(
    binary_inv: np.ndarray,
    offset_x: int,
    offset_y: int,
    min_area: float,
    max_area: float,
    min_solidity: float,
) -> list[tuple[float, float, float, float]]:
    """Return (cx, cy, area, quality_score) for square solid contours."""
    contours, _ = cv2.findContours(binary_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[float, float, float, float]] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        if hull_area <= 1e-6:
            continue
        solidity = area / hull_area
        if solidity < min_solidity:
            continue

        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        if rw <= 1.0 or rh <= 1.0:
            continue
        aspect = min(rw, rh) / max(rw, rh)
        if aspect < 0.72:
            continue
        rect_extent = area / (rw * rh)
        # Reject circular bubbles (pi/4 ~ 0.785) and non-square blobs
        if rect_extent < 0.84:
            continue
        peri = float(cv2.arcLength(cnt, True))
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) < 4 or len(approx) > 6:
            continue

        moments = cv2.moments(cnt)
        if moments["m00"] <= 1e-6:
            continue
        cx = float(moments["m10"] / moments["m00"]) + offset_x
        cy = float(moments["m01"] / moments["m00"]) + offset_y
        quality = solidity * aspect * rect_extent
        candidates.append((cx, cy, area, quality))
    return candidates


def _binarize_for_fiducials(patch: np.ndarray) -> np.ndarray:
    """Create a dark-foreground binary mask combining Otsu and adaptive thresholding."""
    _, otsu = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    block = max(15, (min(patch.shape[:2]) // 6) | 1)
    adapt = cv2.adaptiveThreshold(
        patch,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        15,
    )
    combined = cv2.bitwise_and(otsu, adapt)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)


def _detect_quadrant_fiducials(
    preprocessed: np.ndarray,
    template: TemplateConfig,
) -> Optional[np.ndarray]:
    """Detect the 4 corner square fiducials within scaled template quadrants."""
    img_h, img_w = preprocessed.shape[:2]
    sx = img_w / float(template.page_width)
    sy = img_h / float(template.page_height)
    area_scale = sx * sy

    found: dict[str, tuple[float, float]] = {}
    for fid in template.fiducials:
        q = fid.search_quadrant
        x0 = max(0, int(np.floor(q.x * sx)))
        y0 = max(0, int(np.floor(q.y * sy)))
        x1 = min(img_w, int(np.ceil((q.x + q.width) * sx)))
        y1 = min(img_h, int(np.ceil((q.y + q.height) * sy)))
        if x1 - x0 < 20 or y1 - y0 < 20:
            continue

        patch = preprocessed[y0:y1, x0:x1]
        mask = _binarize_for_fiducials(patch)
        cands = _extract_square_candidates(
            mask,
            offset_x=x0,
            offset_y=y0,
            min_area=fid.min_area * area_scale * 0.45,
            max_area=fid.max_area * area_scale * 1.80,
            min_solidity=fid.min_solidity,
        )
        if not cands:
            continue
        exp_x = fid.expected_center.x * sx
        exp_y = fid.expected_center.y * sy
        best = max(
            cands,
            key=lambda c: c[3] - 0.0005 * float(np.hypot(c[0] - exp_x, c[1] - exp_y)),
        )
        found[fid.name] = (best[0], best[1])

    if len(found) == 4:
        return np.array(
            [found["TL"], found["TR"], found["BR"], found["BL"]], dtype=np.float32
        )
    return None


def _detect_global_fiducials(
    preprocessed: np.ndarray,
    template: TemplateConfig,
) -> Optional[np.ndarray]:
    """Fallback fiducial search across full image for larger rotations or shifts."""
    img_h, img_w = preprocessed.shape[:2]
    area_scale = (img_w / float(template.page_width)) * (img_h / float(template.page_height))
    min_a = min(f.min_area for f in template.fiducials) * min(area_scale, 1.0) * 0.50
    max_a = max(f.max_area for f in template.fiducials) * max(area_scale, 1.0) * 1.80
    min_sol = min(f.min_solidity for f in template.fiducials)

    _, otsu = cv2.threshold(preprocessed, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel)

    cands = _extract_square_candidates(
        mask,
        offset_x=0,
        offset_y=0,
        min_area=min_a,
        max_area=max_a,
        min_solidity=min_sol,
    )
    if len(cands) < 4:
        return None

    # Prefer largest consistent square candidates (avoid small artifacts winning median)
    cands_sorted = sorted(cands, key=lambda c: c[2], reverse=True)
    ref_area = cands_sorted[0][2]
    consistent = [c for c in cands_sorted if 0.50 * ref_area <= c[2] <= 1.65 * ref_area]
    if len(consistent) < 4:
        consistent = cands_sorted

    pts = np.array([[c[0], c[1]] for c in consistent], dtype=np.float32)
    image_corners = np.array(
        [[0.0, 0.0], [float(img_w), 0.0], [float(img_w), float(img_h)], [0.0, float(img_h)]],
        dtype=np.float32,
    )
    chosen_indices: list[int] = []
    for ic in image_corners:
        dists = np.linalg.norm(pts - ic[None, :], axis=1)
        for idx in np.argsort(dists):
            if int(idx) not in chosen_indices:
                chosen_indices.append(int(idx))
                break

    if len(chosen_indices) != 4:
        return None
    quad = order_corners_clockwise(pts[chosen_indices])
    quad_area = float(cv2.contourArea(quad))
    if quad_area < 0.25 * (img_w * img_h):
        return None
    return quad


def _detect_sheet_boundary_quad(preprocessed: np.ndarray) -> Optional[np.ndarray]:
    """Fallback quadrilateral detector using outer sheet border contours."""
    img_h, img_w = preprocessed.shape[:2]
    edges = cv2.Canny(cv2.GaussianBlur(preprocessed, (5, 5), 0), 50, 150)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    min_sheet_area = 0.25 * (img_w * img_h)
    for cnt in contours[:5]:
        area = float(cv2.contourArea(cnt))
        if area < min_sheet_area:
            break
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            return order_corners_clockwise(approx.reshape(4, 2))
    return None


def _measure_warped_fiducial_error(
    warped_preprocessed: np.ndarray,
    template: TemplateConfig,
) -> tuple[float, float]:
    """Verify warped alignment by measuring fiducial centroids against canonical targets."""
    fid_map: dict[str, FiducialSpec] = {f.name: f for f in template.fiducials}
    errors: list[float] = []
    for name in ("TL", "TR", "BR", "BL"):
        fid = fid_map[name]
        q = fid.search_quadrant
        x0 = max(0, q.x)
        y0 = max(0, q.y)
        x1 = min(template.page_width, q.x + q.width)
        y1 = min(template.page_height, q.y + q.height)
        patch = warped_preprocessed[y0:y1, x0:x1]
        mask = _binarize_for_fiducials(patch)
        cands = _extract_square_candidates(
            mask,
            offset_x=x0,
            offset_y=y0,
            min_area=fid.min_area * 0.45,
            max_area=fid.max_area * 1.80,
            min_solidity=fid.min_solidity,
        )
        if not cands:
            continue
        best = min(
            cands,
            key=lambda c: float(
                np.hypot(c[0] - fid.expected_center.x, c[1] - fid.expected_center.y)
            ),
        )
        err = float(
            np.hypot(best[0] - fid.expected_center.x, best[1] - fid.expected_center.y)
        )
        errors.append(err)

    if len(errors) == 4:
        mean_err = float(np.mean(errors))
        conf = float(np.clip(1.0 - (mean_err / 10.0), 0.1, 1.0))
        return mean_err, conf
    return 5.0, 0.5


def align_sheet(
    image_bgr: np.ndarray,
    template: TemplateConfig,
    source_path: str = "",
    page_index: int = 0,
    bg_kernel_size: int = 85,
) -> AlignedSheet:
    """Normalize illumination, locate registration landmarks, and warp to canonical size."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    _, pre = preprocess_gray(gray, bg_kernel_size=bg_kernel_size)

    fid_map: dict[str, FiducialSpec] = {f.name: f for f in template.fiducials}
    canonical_pts = np.array(
        [
            [fid_map["TL"].expected_center.x, fid_map["TL"].expected_center.y],
            [fid_map["TR"].expected_center.x, fid_map["TR"].expected_center.y],
            [fid_map["BR"].expected_center.x, fid_map["BR"].expected_center.y],
            [fid_map["BL"].expected_center.x, fid_map["BL"].expected_center.y],
        ],
        dtype=np.float32,
    )

    mode_req = template.alignment_mode
    method = "fiducial_quad"
    detected_pts: Optional[np.ndarray] = None

    if mode_req in ("auto", "fiducial_quad"):
        detected_pts = _detect_quadrant_fiducials(pre, template)
        if detected_pts is None:
            detected_pts = _detect_global_fiducials(pre, template)

    if detected_pts is None and mode_req in ("auto", "sheet_boundary"):
        boundary_pts = _detect_sheet_boundary_quad(gray)
        if boundary_pts is None:
            boundary_pts = _detect_sheet_boundary_quad(pre)
        if boundary_pts is not None:
            method = "sheet_boundary_fallback"
            detected_pts = boundary_pts
            canonical_pts = np.array(
                [
                    [0.0, 0.0],
                    [float(template.page_width - 1), 0.0],
                    [float(template.page_width - 1), float(template.page_height - 1)],
                    [0.0, float(template.page_height - 1)],
                ],
                dtype=np.float32,
            )

    if detected_pts is None:
        method = "identity_fallback"
        h, w = image_bgr.shape[:2]
        detected_pts = np.array(
            [[0.0, 0.0], [float(w - 1), 0.0], [float(w - 1), float(h - 1)], [0.0, float(h - 1)]],
            dtype=np.float32,
        )
        canonical_pts = np.array(
            [
                [0.0, 0.0],
                [float(template.page_width - 1), 0.0],
                [float(template.page_width - 1), float(template.page_height - 1)],
                [0.0, float(template.page_height - 1)],
            ],
            dtype=np.float32,
        )

    homography = cv2.getPerspectiveTransform(detected_pts, canonical_pts)
    out_size = (template.page_width, template.page_height)
    warped_bgr = cv2.warpPerspective(
        image_bgr,
        homography,
        out_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    warped_gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    warped_norm, warped_pre = preprocess_gray(warped_gray, bg_kernel_size=bg_kernel_size)

    if method == "fiducial_quad":
        reproj_err, confidence = _measure_warped_fiducial_error(warped_pre, template)
    elif method == "sheet_boundary_fallback":
        projected = cv2.perspectiveTransform(detected_pts.reshape(-1, 1, 2), homography).reshape(
            4, 2
        )
        reproj_err = float(np.mean(np.linalg.norm(projected - canonical_pts, axis=1)))
        confidence = 0.85
    else:
        reproj_err = 25.0
        confidence = 0.10

    result = AlignmentResult(
        source_path=source_path,
        page_index=page_index,
        method=method,
        detected_corners=[Point2D(x=float(p[0]), y=float(p[1])) for p in detected_pts],
        canonical_corners=[Point2D(x=float(p[0]), y=float(p[1])) for p in canonical_pts],
        reprojection_error_px=reproj_err,
        confidence=confidence,
        warped_width=template.page_width,
        warped_height=template.page_height,
    )

    return AlignedSheet(
        warped_bgr=warped_bgr,
        warped_gray=warped_gray,
        warped_norm=warped_norm,
        warped_preprocessed=warped_pre,
        result=result,
    )
