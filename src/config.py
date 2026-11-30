"""Environment-backed configuration and structured logging for the OMR system."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)


def _resolve_path(env_key: str, default_rel: str) -> Path:
    raw = os.environ.get(env_key)
    if raw:
        candidate = Path(raw)
        return candidate if candidate.is_absolute() else (BASE_DIR / candidate).resolve()
    return (BASE_DIR / default_rel).resolve()


def _get_float(env_key: str, default: float) -> float:
    raw = os.environ.get(env_key)
    return float(raw) if raw is not None else default


def _get_int(env_key: str, default: int) -> int:
    raw = os.environ.get(env_key)
    return int(raw) if raw is not None else default


@dataclass(frozen=True)
class OMRSettings:
    """Runtime settings resolved from environment variables with safe defaults."""

    base_dir: Path
    template_path: Path
    answer_key_path: Path
    code_map_path: Path
    output_dir: Path
    target_dpi: int
    bg_kernel_size: int
    bubble_core_ratio: float
    threshold_min: float
    threshold_max: float
    ambiguity_delta: float
    max_workers: int
    log_level: str
    random_seed: int


def get_settings() -> OMRSettings:
    """Build an OMRSettings instance from the current environment."""
    return OMRSettings(
        base_dir=BASE_DIR,
        template_path=_resolve_path("OMR_TEMPLATE_PATH", "configs/template.json"),
        answer_key_path=_resolve_path("OMR_ANSWER_KEY_PATH", "configs/answer_key.json"),
        code_map_path=_resolve_path("OMR_CODE_MAP_PATH", "configs/code_to_rollno.csv"),
        output_dir=_resolve_path("OMR_OUTPUT_DIR", "outputs"),
        target_dpi=_get_int("OMR_TARGET_DPI", 200),
        bg_kernel_size=_get_int("OMR_BG_KERNEL_SIZE", 51),
        bubble_core_ratio=_get_float("OMR_BUBBLE_CORE_RATIO", 0.70),
        threshold_min=_get_float("OMR_THRESHOLD_MIN", 0.25),
        threshold_max=_get_float("OMR_THRESHOLD_MAX", 0.55),
        ambiguity_delta=_get_float("OMR_AMBIGUITY_DELTA", 0.06),
        max_workers=_get_int("OMR_MAX_WORKERS", 0),
        log_level=os.environ.get("OMR_LOG_LEVEL", "INFO").upper(),
        random_seed=_get_int("OMR_RANDOM_SEED", 42),
    )


def get_logger(name: str, level: str | None = None) -> logging.Logger:
    """Return a clean, emoji-free logger with consistent formatting."""
    logger = logging.getLogger(name)
    resolved_level = (level or os.environ.get("OMR_LOG_LEVEL", "INFO")).upper()
    logger.setLevel(getattr(logging, resolved_level, logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False
    return logger
