"""End-to-end single-sheet and multiprocessing batch evaluation orchestrator."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

import cv2

from src.alignment import align_sheet
from src.auditor import export_batch_reports, render_audit_overlay
from src.bubble_reader import read_bubbles
from src.code_mapper import extract_and_map_code, load_code_map
from src.config import OMRSettings, get_logger, get_settings
from src.evaluator import apply_batch_duplicate_flags, evaluate_responses, load_answer_key
from src.ingestion import discover_input_files, load_document
from src.schemas import AnswerKeyConfig, CodeMapEntry, EvaluationResult, TemplateConfig

LOGGER = get_logger(__name__)


def load_template(path: Path) -> TemplateConfig:
    """Load and validate template.json."""
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Template file does not exist: {resolved}")
    return TemplateConfig.model_validate_json(resolved.read_text(encoding="utf-8"))


def evaluate_document(
    doc_path: Path,
    template: TemplateConfig,
    answer_key: AnswerKeyConfig,
    code_map: dict[str, CodeMapEntry],
    settings: Optional[OMRSettings] = None,
    overlay_dir: Optional[Path] = None,
) -> list[EvaluationResult]:
    """Ingest, align, decode, grade, and optionally render overlays for one document."""
    cfg = settings or get_settings()
    pages = load_document(doc_path, target_dpi=cfg.target_dpi)
    results: list[EvaluationResult] = []

    for page in pages:
        t0 = time.perf_counter()
        stem = doc_path.stem
        sheet_id = stem if len(pages) == 1 else f"{stem}_p{page.page_index + 1:02d}"

        aligned = align_sheet(
            page.image_bgr,
            template,
            source_path=str(doc_path),
            page_index=page.page_index,
            bg_kernel_size=cfg.bg_kernel_size,
        )
        code_res = extract_and_map_code(
            aligned.warped_norm,
            template,
            code_map,
            warped_gray=aligned.warped_gray,
        )
        bubble_summary = read_bubbles(
            aligned.warped_norm,
            template,
            core_ratio=cfg.bubble_core_ratio,
            threshold_min=cfg.threshold_min,
            threshold_max=cfg.threshold_max,
            ambiguity_delta=cfg.ambiguity_delta,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        evaluation = evaluate_responses(
            sheet_id=sheet_id,
            alignment=aligned.result,
            code_mapping=code_res,
            bubble_summary=bubble_summary,
            answer_key=answer_key,
            processing_time_ms=elapsed_ms,
        )
        if overlay_dir is not None:
            overlay_dir.mkdir(parents=True, exist_ok=True)
            overlay_img = render_audit_overlay(aligned, template, bubble_summary, evaluation)
            cv2.imwrite(
                str(overlay_dir / f"{sheet_id}.png"),
                overlay_img,
                [cv2.IMWRITE_PNG_COMPRESSION, 1],
            )
        results.append(evaluation)

    return results


def _worker_evaluate(
    task: tuple[
        str,
        str,
        str,
        str,
        Optional[str],
        int,
        int,
        float,
        float,
        float,
        float,
    ]
) -> list[dict]:
    """Process-safe worker entrypoint returning JSON-serializable result dicts."""
    (
        doc_str,
        tpl_str,
        key_str,
        map_str,
        overlay_str,
        target_dpi,
        bg_kernel,
        core_ratio,
        t_min,
        t_max,
        ambig_delta,
    ) = task
    base_cfg = get_settings()
    cfg = OMRSettings(
        base_dir=base_cfg.base_dir,
        template_path=Path(tpl_str),
        answer_key_path=Path(key_str),
        code_map_path=Path(map_str),
        output_dir=base_cfg.output_dir,
        target_dpi=target_dpi,
        bg_kernel_size=bg_kernel,
        bubble_core_ratio=core_ratio,
        threshold_min=t_min,
        threshold_max=t_max,
        ambiguity_delta=ambig_delta,
        max_workers=1,
        log_level=base_cfg.log_level,
        random_seed=base_cfg.random_seed,
    )
    tpl = load_template(Path(tpl_str))
    key = load_answer_key(Path(key_str))
    cmap = load_code_map(Path(map_str))
    ov_dir = Path(overlay_str) if overlay_str else None
    res = evaluate_document(
        Path(doc_str),
        tpl,
        key,
        cmap,
        settings=cfg,
        overlay_dir=ov_dir,
    )
    return [r.model_dump(mode="json") for r in res]


def evaluate_batch(
    input_path: Path,
    output_dir: Path,
    template_path: Optional[Path] = None,
    answer_key_path: Optional[Path] = None,
    code_map_path: Optional[Path] = None,
    *,
    workers: Optional[int] = None,
    save_overlays: bool = True,
    settings: Optional[OMRSettings] = None,
) -> list[EvaluationResult]:
    """Run OMR evaluation across a file or directory and export audit artifacts."""
    cfg = settings or get_settings()
    tpl_path = (template_path or cfg.template_path).resolve()
    key_path = (answer_key_path or cfg.answer_key_path).resolve()
    map_path = (code_map_path or cfg.code_map_path).resolve()
    out_path = Path(output_dir).resolve()
    overlay_dir = (out_path / "audit_overlays") if save_overlays else None

    files = discover_input_files(input_path)
    if not files:
        LOGGER.warning("No supported documents found under %s", input_path)
        export_batch_reports([], out_path)
        return []

    req_workers = cfg.max_workers if workers is None else workers
    if req_workers <= 0:
        req_workers = min(os.cpu_count() or 1, 8)
    effective_workers = min(req_workers, len(files))

    results: list[EvaluationResult] = []
    if effective_workers <= 1 or len(files) <= 2:
        tpl = load_template(tpl_path)
        key = load_answer_key(key_path)
        cmap = load_code_map(map_path)
        for doc_path in files:
            results.extend(
                evaluate_document(
                    doc_path,
                    tpl,
                    key,
                    cmap,
                    settings=cfg,
                    overlay_dir=overlay_dir,
                )
            )
    else:
        ov_str = str(overlay_dir) if overlay_dir is not None else None
        tasks = [
            (
                str(f),
                str(tpl_path),
                str(key_path),
                str(map_path),
                ov_str,
                cfg.target_dpi,
                cfg.bg_kernel_size,
                cfg.bubble_core_ratio,
                cfg.threshold_min,
                cfg.threshold_max,
                cfg.ambiguity_delta,
            )
            for f in files
        ]
        with ProcessPoolExecutor(max_workers=effective_workers) as pool:
            for chunk in pool.map(_worker_evaluate, tasks):
                for item in chunk:
                    results.append(EvaluationResult.model_validate(item))

    results.sort(key=lambda r: (r.source_path, r.page_index))
    apply_batch_duplicate_flags(results)
    export_batch_reports(results, out_path)
    LOGGER.info(
        "Evaluated %d sheets (%d flagged for review) -> %s",
        len(results),
        sum(1 for r in results if r.needs_review),
        out_path,
    )
    return results
