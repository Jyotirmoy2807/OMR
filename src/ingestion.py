"""Document ingestion for scanned images and multi-page PDFs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium

from src.config import get_logger

LOGGER = get_logger(__name__)

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SUPPORTED_PDF_EXTS = {".pdf"}


@dataclass
class IngestedPage:
    """Normalized 8-bit BGR image and source metadata for a single page."""

    source_path: Path
    page_index: int
    image_bgr: np.ndarray
    original_width: int
    original_height: int
    target_dpi: int


def _normalize_channels_to_bgr(image: np.ndarray) -> np.ndarray:
    """Convert grayscale, BGRA, or 16-bit images to 8-bit 3-channel BGR."""
    if image.dtype == np.uint16:
        image = (image >> 8).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        bgr = image[:, :, :3].astype(np.float32)
        alpha = (image[:, :, 3:4].astype(np.float32)) / 255.0
        composited = bgr * alpha + 255.0 * (1.0 - alpha)
        return np.clip(composited, 0, 255).astype(np.uint8)
    if image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    return image[:, :, :3].copy()


def load_document(path: Path, target_dpi: int = 200) -> list[IngestedPage]:
    """Load an image or PDF file into normalized BGR IngestedPage objects."""
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Input file does not exist: {resolved}")

    ext = resolved.suffix.lower()
    if ext in SUPPORTED_IMAGE_EXTS:
        raw = cv2.imread(str(resolved), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError(f"Failed to decode image file: {resolved}")
        bgr = _normalize_channels_to_bgr(raw)
        h, w = bgr.shape[:2]
        return [
            IngestedPage(
                source_path=resolved,
                page_index=0,
                image_bgr=bgr,
                original_width=w,
                original_height=h,
                target_dpi=target_dpi,
            )
        ]

    if ext in SUPPORTED_PDF_EXTS:
        pages: list[IngestedPage] = []
        scale = float(target_dpi) / 72.0
        doc = pdfium.PdfDocument(str(resolved))
        try:
            for idx in range(len(doc)):
                page = doc[idx]
                bitmap = page.render(scale=scale)
                pil_image = bitmap.to_pil().convert("RGB")
                rgb = np.asarray(pil_image, dtype=np.uint8)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                h, w = bgr.shape[:2]
                pages.append(
                    IngestedPage(
                        source_path=resolved,
                        page_index=idx,
                        image_bgr=bgr,
                        original_width=w,
                        original_height=h,
                        target_dpi=target_dpi,
                    )
                )
        finally:
            doc.close()
        return pages

    raise ValueError(f"Unsupported file extension '{ext}' for {resolved}")


def discover_input_files(input_path: Path) -> list[Path]:
    """Return sorted supported image/PDF files from a file or directory."""
    resolved = Path(input_path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Input path does not exist: {resolved}")
    if resolved.is_file():
        return [resolved]

    supported = SUPPORTED_IMAGE_EXTS | SUPPORTED_PDF_EXTS
    files = [
        p
        for p in sorted(resolved.rglob("*"))
        if p.is_file() and p.suffix.lower() in supported
    ]
    LOGGER.info("Discovered %d input documents under %s", len(files), resolved)
    return files
