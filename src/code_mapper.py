"""Embedded QR/barcode and bubble-ID extraction mapped to candidate roll numbers."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.config import get_logger
from src.schemas import (
    BubbleIDGridSpec,
    CodeMapEntry,
    CodeMappingResult,
    ReviewFlag,
    TemplateConfig,
)

LOGGER = get_logger(__name__)

try:
    from pyzbar import pyzbar as _pyzbar
except Exception as exc:  # pragma: no cover - platform dependent shared lib
    _pyzbar = None
    LOGGER.debug("pyzbar unavailable (%s); using cv2.QRCodeDetector cascade", exc)


def load_code_map(csv_path: Path) -> dict[str, CodeMapEntry]:
    """Load code_to_rollno.csv indexed by sheet_code."""
    resolved = Path(csv_path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Code mapping file does not exist: {resolved}")
    mapping: dict[str, CodeMapEntry] = {}
    with resolved.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            entry = CodeMapEntry.model_validate(row)
            mapping[entry.sheet_code.strip()] = entry
    return mapping


def crop_code_roi(
    image: np.ndarray,
    template: TemplateConfig,
) -> np.ndarray:
    """Crop the embedded code ROI with the configured padding buffer."""
    roi = template.code_roi.roi
    pad_ratio = template.code_roi.padding_ratio
    pad_x = int(round(roi.width * pad_ratio))
    pad_y = int(round(roi.height * pad_ratio))
    h, w = image.shape[:2]
    x0 = max(0, roi.x - pad_x)
    y0 = max(0, roi.y - pad_y)
    x1 = min(w, roi.x + roi.width + pad_x)
    y1 = min(h, roi.y + roi.height + pad_y)
    return image[y0:y1, x0:x1]


def _decode_single_image(
    crop_gray: np.ndarray,
    qr_detector: cv2.QRCodeDetector,
) -> tuple[Optional[str], str]:
    """Try OpenCV QRCodeDetector and optional pyzbar on one preprocessed crop."""
    try:
        data, _, _ = qr_detector.detectAndDecode(crop_gray)
        if data and data.strip():
            return data.strip(), "cv2_qrcode"
    except cv2.error:
        pass

    if _pyzbar is not None:
        try:
            decoded_objs = _pyzbar.decode(crop_gray)
            for obj in decoded_objs:
                payload = obj.data.decode("utf-8", errors="ignore").strip()
                if payload:
                    return payload, "pyzbar"
        except Exception:
            pass

    return None, "none"


def decode_qr_cascade(crop: np.ndarray) -> tuple[Optional[str], str, str]:
    """Run multi-pass QR/barcode decoding across raw, Otsu, sharpened, and 2x crops."""
    if crop.size == 0:
        return None, "none", "none"

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    detector = cv2.QRCodeDetector()

    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.8)
    sharpened = cv2.addWeighted(gray, 1.6, blurred, -0.6, 0)
    up_2x = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    _, up_2x_otsu = cv2.threshold(up_2x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    passes: list[tuple[str, np.ndarray]] = [
        ("raw", gray),
        ("otsu", otsu),
        ("sharpened", sharpened),
        ("upscaled_2x", up_2x),
        ("upscaled_2x_otsu", up_2x_otsu),
    ]

    for pass_name, img_pass in passes:
        payload, decoder_used = _decode_single_image(img_pass, detector)
        if payload:
            return payload, decoder_used, pass_name

    return None, "none", "none"


def decode_bubble_id(
    warped_norm: np.ndarray,
    grid: BubbleIDGridSpec,
    core_ratio: float = 0.70,
) -> Optional[str]:
    """Decode a candidate code from a bubble-encoded ID matrix."""
    inv = 255.0 - warped_norm.astype(np.float32)
    h, w = inv.shape[:2]
    core_r = max(2.0, grid.radius * core_ratio)

    digits: list[str] = []
    for col_idx in range(grid.columns):
        cx = grid.origin_x + col_idx * grid.dx
        col_scores: list[float] = []
        for row_idx in range(len(grid.alphabet)):
            cy = grid.origin_y + row_idx * grid.dy
            x0 = max(0, int(np.floor(cx - core_r - 1)))
            x1 = min(w, int(np.ceil(cx + core_r + 2)))
            y0 = max(0, int(np.floor(cy - core_r - 1)))
            y1 = min(h, int(np.ceil(cy + core_r + 2)))
            if x1 <= x0 or y1 <= y0:
                col_scores.append(0.0)
                continue
            py, px = np.ogrid[y0:y1, x0:x1]
            mask = (px - cx) ** 2 + (py - cy) ** 2 <= (core_r**2)
            if not np.any(mask):
                col_scores.append(0.0)
                continue
            mean_val = float(np.mean(inv[y0:y1, x0:x1][mask])) / 255.0
            col_scores.append(mean_val)

        sorted_scores = sorted(col_scores, reverse=True)
        best_idx = int(np.argmax(col_scores))
        best_score = sorted_scores[0]
        second_score = sorted_scores[1] if len(sorted_scores) > 1 else 0.0
        if best_score < 0.28 or (best_score - second_score) < 0.08:
            return None
        digits.append(grid.alphabet[best_idx])

    return "".join(digits)


def extract_and_map_code(
    warped_norm: np.ndarray,
    template: TemplateConfig,
    code_map: dict[str, CodeMapEntry],
    warped_gray: Optional[np.ndarray] = None,
) -> CodeMappingResult:
    """Decode embedded sheet code and resolve candidate rollno and paper_set."""
    mode = template.code_roi.mode
    decoded_code: Optional[str] = None
    decoder_used = "none"
    decode_pass = "none"

    if mode in ("qr_barcode", "hybrid"):
        source_img = warped_gray if warped_gray is not None else warped_norm
        crop = crop_code_roi(source_img, template)
        decoded_code, decoder_used, decode_pass = decode_qr_cascade(crop)
        if decoded_code is None and warped_gray is not None:
            norm_crop = crop_code_roi(warped_norm, template)
            decoded_code, decoder_used, decode_pass = decode_qr_cascade(norm_crop)

    if decoded_code is None and mode in ("bubble_id", "hybrid"):
        grid = template.code_roi.bubble_grid
        if grid is not None:
            bubble_code = decode_bubble_id(warped_norm, grid)
            if bubble_code is not None:
                decoded_code = bubble_code
                decoder_used = "bubble_id"
                decode_pass = "bubble_grid"

    flags: list[ReviewFlag] = []
    if decoded_code is None:
        flags.append(ReviewFlag.UNREADABLE_CODE)
        return CodeMappingResult(
            decoded_code=None,
            decoder_used=decoder_used,
            decode_pass=decode_pass,
            flags=flags,
        )

    entry = code_map.get(decoded_code)
    if entry is None:
        flags.append(ReviewFlag.UNMAPPED_CODE)
        return CodeMappingResult(
            decoded_code=decoded_code,
            decoder_used=decoder_used,
            decode_pass=decode_pass,
            flags=flags,
        )

    return CodeMappingResult(
        decoded_code=decoded_code,
        decoder_used=decoder_used,
        decode_pass=decode_pass,
        rollno=entry.rollno,
        candidate_name=entry.candidate_name,
        paper_set=entry.paper_set,
        flags=flags,
    )


def mark_duplicate_rollnos(mappings: list[CodeMappingResult]) -> None:
    """Tag DUPLICATE_ROLLNO on every mapping sharing a roll number within a batch."""
    counts: dict[str, int] = {}
    for m in mappings:
        if m.rollno:
            counts[m.rollno] = counts.get(m.rollno, 0) + 1

    duplicates = {roll for roll, cnt in counts.items() if cnt > 1}
    if not duplicates:
        return

    for m in mappings:
        if m.rollno in duplicates and ReviewFlag.DUPLICATE_ROLLNO not in m.flags:
            m.flags.append(ReviewFlag.DUPLICATE_ROLLNO)
