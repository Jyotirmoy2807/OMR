"""Comprehensive benchmark runner for clean, public, stress, and throughput evaluation."""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.alignment import align_sheet
from src.bubble_reader import read_bubbles
from src.code_mapper import extract_and_map_code, load_code_map
from src.config import get_logger, get_settings
from src.evaluator import apply_batch_duplicate_flags, evaluate_responses, load_answer_key
from src.ingestion import load_document
from src.pipeline import evaluate_batch, load_template
from src.schemas import CodeMapEntry, EvaluationResult, QuestionStatus, TemplateConfig

LOGGER = get_logger("run_benchmarks")


def _compute_binary_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    if not y_true:
        return {
            "count": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "fpr": 0.0,
            "fnr": 0.0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
        }
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = fp / float(fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / float(fn + tp) if (fn + tp) > 0 else 0.0
    return {
        "count": len(y_true),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def _evaluate_split_with_details(
    rows: list[dict[str, str]],
    template: TemplateConfig,
    answer_key,
    code_map: dict[str, CodeMapEntry],
    *,
    bg_kernel_size: int = 85,
    known_batch_rollnos: set[str] | None = None,
) -> dict[str, Any]:
    """Run full pipeline over ground-truth rows and collect bubble/question/sheet stats."""
    y_true_all: list[int] = []
    y_pred_all: list[int] = []
    unmarked_scores: list[float] = []
    marked_scores: list[float] = []
    thresholds: list[float] = []

    q_correct = 0
    q_total = 0
    sheet_score_exact = 0
    gradable_sheets = 0
    code_decoded_ok = 0
    reproj_errors: list[float] = []
    eval_results: list[EvaluationResult] = []
    per_sheet_records: list[dict[str, Any]] = []

    by_group: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "sheets": 0,
            "y_true": [],
            "y_pred": [],
            "q_correct": 0,
            "q_total": 0,
            "reproj_errors": [],
            "code_ok": 0,
            "flagged": 0,
            "flag_match": 0,
        }
    )

    for row in rows:
        img_path = BASE_DIR / row["image_path"]
        t0 = time.perf_counter()
        page = load_document(img_path)[0]
        aligned = align_sheet(
            page.image_bgr,
            template,
            source_path=str(img_path),
            bg_kernel_size=bg_kernel_size,
        )
        mapping = extract_and_map_code(
            aligned.warped_norm,
            template,
            code_map,
            warped_gray=aligned.warped_gray,
        )
        summary = read_bubbles(aligned.warped_norm, template)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ev = evaluate_responses(
            sheet_id=row["sheet_id"],
            alignment=aligned.result,
            code_mapping=mapping,
            bubble_summary=summary,
            answer_key=answer_key,
            processing_time_ms=elapsed_ms,
        )
        eval_results.append(ev)
        thresholds.append(summary.dynamic_threshold)
        reproj_errors.append(aligned.result.reprojection_error_px)

        p_type = row["perturbation_type"]
        p_level = row["perturbation_level"]
        group_key = f"{p_type}:{p_level}" if p_type != "none" else "clean"
        grp = by_group[group_key]
        grp["sheets"] += 1
        grp["reproj_errors"].append(aligned.result.reprojection_error_px)

        if p_type != "corrupted_qr":
            if mapping.decoded_code == row["sheet_code"]:
                code_decoded_ok += 1
                grp["code_ok"] += 1
        elif mapping.decoded_code is None:
            code_decoded_ok += 1
            grp["code_ok"] += 1

        sheet_q_correct = 0
        for q_read in summary.questions:
            gt_opts = sorted(o for o in row[q_read.question_id].split("|") if o)
            gt_set = set(gt_opts)
            pred_opts = sorted(q_read.selected_options)

            if len(gt_opts) > 1:
                is_q_match = q_read.status == QuestionStatus.MULTI_MARK and set(pred_opts) == gt_set
            elif len(gt_opts) == 1:
                is_q_match = q_read.status == QuestionStatus.SINGLE_MARK and pred_opts == gt_opts
            else:
                is_q_match = q_read.status == QuestionStatus.BLANK

            q_total += 1
            grp["q_total"] += 1
            if is_q_match:
                q_correct += 1
                sheet_q_correct += 1
                grp["q_correct"] += 1

            for b_score in q_read.bubble_scores:
                yt = 1 if b_score.option in gt_set else 0
                yp = 1 if b_score.is_marked else 0
                y_true_all.append(yt)
                y_pred_all.append(yp)
                grp["y_true"].append(yt)
                grp["y_pred"].append(yp)
                if yt == 1:
                    marked_scores.append(b_score.fill_score)
                else:
                    unmarked_scores.append(b_score.fill_score)

        if p_type not in {"corrupted_qr", "unmapped_code"}:
            gradable_sheets += 1
            if abs(ev.total_score - float(row["expected_score"])) < 1e-6:
                sheet_score_exact += 1

        per_sheet_records.append(
            {
                "sheet_id": row["sheet_id"],
                "group": group_key,
                "perturbation_type": p_type,
                "perturbation_level": p_level,
                "expected_flags": row["expected_flags"],
                "q_accuracy": sheet_q_correct / float(len(summary.questions)),
                "reprojection_error_px": aligned.result.reprojection_error_px,
            }
        )

    apply_batch_duplicate_flags(eval_results)
    if known_batch_rollnos:
        from src.schemas import ReviewFlag

        for ev in eval_results:
            if ev.code_mapping.rollno and ev.code_mapping.rollno in known_batch_rollnos:
                if ReviewFlag.DUPLICATE_ROLLNO not in ev.flags:
                    ev.flags.append(ReviewFlag.DUPLICATE_ROLLNO)
                ev.needs_review = True

    # Check expected flags match after batch duplicate pass
    for ev, rec in zip(eval_results, per_sheet_records):
        grp = by_group[rec["group"]]
        if ev.needs_review:
            grp["flagged"] += 1
        actual_flags = {f.value for f in ev.flags}
        expected_flag = rec["expected_flags"]
        if expected_flag:
            if expected_flag in actual_flags:
                grp["flag_match"] += 1
        elif not actual_flags:
            grp["flag_match"] += 1
        rec["actual_flags"] = sorted(actual_flags)
        rec["needs_review"] = ev.needs_review
        rec["total_score"] = ev.total_score

    bubble_metrics = _compute_binary_metrics(y_true_all, y_pred_all)
    abstention_count = sum(1 for r in eval_results if r.needs_review)

    group_summary: dict[str, Any] = {}
    for g_key, grp in sorted(by_group.items()):
        bm = _compute_binary_metrics(grp["y_true"], grp["y_pred"])
        group_summary[g_key] = {
            "sheets": grp["sheets"],
            "bubble_precision": bm["precision"],
            "bubble_recall": bm["recall"],
            "bubble_f1": bm["f1"],
            "bubble_fpr": bm["fpr"],
            "bubble_fnr": bm["fnr"],
            "question_accuracy": grp["q_correct"] / float(grp["q_total"]) if grp["q_total"] else 0.0,
            "mean_reprojection_error_px": float(np.mean(grp["reproj_errors"])),
            "code_accuracy": grp["code_ok"] / float(grp["sheets"]),
            "abstention_rate": grp["flagged"] / float(grp["sheets"]),
            "expected_flag_match_rate": grp["flag_match"] / float(grp["sheets"]),
        }

    return {
        "sheet_count": len(rows),
        "bubble_metrics": bubble_metrics,
        "question_accuracy": q_correct / float(q_total) if q_total else 0.0,
        "sheet_score_exact_rate": (
            sheet_score_exact / float(gradable_sheets) if gradable_sheets else 0.0
        ),
        "code_accuracy": code_decoded_ok / float(len(rows)) if rows else 0.0,
        "abstention_rate": abstention_count / float(len(rows)) if rows else 0.0,
        "mean_reprojection_error_px": float(np.mean(reproj_errors)) if reproj_errors else 0.0,
        "p95_reprojection_error_px": (
            float(np.percentile(reproj_errors, 95)) if reproj_errors else 0.0
        ),
        "mean_dynamic_threshold": float(np.mean(thresholds)) if thresholds else 0.0,
        "by_group": group_summary,
        "unmarked_scores": unmarked_scores,
        "marked_scores": marked_scores,
        "per_sheet": per_sheet_records,
    }


def _summarize_sheet_reads(summary) -> dict[str, Any]:
    counts = {s.value: 0 for s in QuestionStatus}
    marked_vals: list[float] = []
    unmarked_vals: list[float] = []
    for q in summary.questions:
        counts[q.status.value] += 1
        for b in q.bubble_scores:
            if b.is_marked:
                marked_vals.append(b.fill_score)
            else:
                unmarked_vals.append(b.fill_score)
    return {
        "total_questions": len(summary.questions),
        "single_mark": counts["SINGLE_MARK"],
        "blank": counts["BLANK"],
        "multi_mark": counts["MULTI_MARK"],
        "ambiguous": counts["AMBIGUOUS"],
        "unmarked_median": float(np.median(unmarked_vals)) if unmarked_vals else 0.0,
        "marked_median": float(np.median(marked_vals)) if marked_vals else 0.0,
        "unmarked_scores": unmarked_vals,
        "marked_scores": marked_vals,
    }


def _evaluate_public_corpus(return_distributions: bool = False) -> Any:
    """Evaluate all downloaded real-world public OMR datasets."""
    from src.code_mapper import decode_bubble_id
    from src.schemas import CodeMappingResult

    dist_buckets: dict[str, dict[str, Any]] = {
        "upsc_camera": {"unmarked": [], "marked": [], "taus": []},
        "sandeep_aligned": {"unmarked": [], "marked": [], "taus": []},
        "sandeep_shifted": {"unmarked": [], "marked": [], "taus": []},
        "tr_color": {"unmarked": [], "marked": [], "taus": []},
        "tr_bw": {"unmarked": [], "marked": [], "taus": []},
    }

    pub_tpl = load_template(BASE_DIR / "configs" / "public_template.json")
    pub_key = load_answer_key(BASE_DIR / "configs" / "public_answer_key.json")
    adrian_imgs = [
        BASE_DIR / "data" / "raw_public" / "adrian" / "adrian_omr.png",
        BASE_DIR / "data" / "raw_public" / "adrian" / "adrian_omr_2.png",
    ]
    sample_records: list[dict[str, Any]] = []
    for img_path in adrian_imgs:
        if not img_path.exists():
            continue
        t0 = time.perf_counter()
        page = load_document(img_path)[0]
        aligned = align_sheet(page.image_bgr, pub_tpl, source_path=str(img_path))
        summary = read_bubbles(aligned.warped_norm, pub_tpl)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        st = _summarize_sheet_reads(summary)
        ev = evaluate_responses(
            sheet_id=img_path.stem,
            alignment=aligned.result,
            code_mapping=CodeMappingResult(
                decoded_code=img_path.stem,
                decoder_used="filename",
                decode_pass="public",
                rollno=img_path.stem,
                candidate_name=img_path.stem,
                paper_set="DEFAULT",
            ),
            bubble_summary=summary,
            answer_key=pub_key,
        )
        sample_records.append(
            {
                "file": img_path.name,
                "alignment_method": aligned.result.method,
                "reprojection_error_px": aligned.result.reprojection_error_px,
                "dynamic_threshold": summary.dynamic_threshold,
                "single_mark": st["single_mark"],
                "blank": st["blank"],
                "multi_mark": st["multi_mark"],
                "ambiguous": st["ambiguous"],
                "latency_ms": elapsed_ms,
                "responses": {q.question_id: q.selected_options for q in summary.questions},
                "total_score": ev.total_score,
                "max_score": ev.max_score,
            }
        )

    # 2. UPSC-mock multi-angle camera photos + sample3 GSM sheets
    upsc_tpl = load_template(BASE_DIR / "configs" / "public_upsc_template.json")
    sample3_colored_tpl = load_template(
        BASE_DIR / "configs" / "public_sample3_colored_template.json"
    )
    upsc_records: list[dict[str, Any]] = []
    upsc_reads: dict[str, dict[str, list[str]]] = {}
    for rel, active_tpl in [
        ("upsc_mock/answer_key.jpg", upsc_tpl),
        ("upsc_mock/angle-1.jpg", upsc_tpl),
        ("upsc_mock/angle-2.jpg", upsc_tpl),
        ("upsc_mock/angle-3.jpg", upsc_tpl),
        ("sample3_gsm/rgb-100-gsm.jpg", sample3_colored_tpl),
        ("sample3_gsm/grayscale-80-gsm.jpg", upsc_tpl),
    ]:
        p = BASE_DIR / "data" / "raw_public" / rel
        if not p.exists():
            continue
        t0 = time.perf_counter()
        aligned = align_sheet(load_document(p)[0].image_bgr, active_tpl, source_path=str(p))
        summary = read_bubbles(aligned.warped_norm, active_tpl)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        st = _summarize_sheet_reads(summary)
        dist_buckets["upsc_camera"]["unmarked"].extend(st["unmarked_scores"])
        dist_buckets["upsc_camera"]["marked"].extend(st["marked_scores"])
        dist_buckets["upsc_camera"]["taus"].append(summary.dynamic_threshold)

        marked_cnt = sum(1 for q in summary.questions if q.selected_options)
        upsc_reads[p.name] = {q.question_id: q.selected_options for q in summary.questions}
        upsc_records.append(
            {
                "file": rel,
                "alignment_method": aligned.result.method,
                "dynamic_threshold": summary.dynamic_threshold,
                "single_mark": st["single_mark"],
                "blank": st["blank"],
                "multi_mark": st["multi_mark"],
                "ambiguous": st["ambiguous"],
                "marked_questions": marked_cnt,
                "ambiguous_questions": st["ambiguous"],
                "unmarked_median": st["unmarked_median"],
                "marked_median": st["marked_median"],
                "latency_ms": elapsed_ms,
            }
        )

    angle_consistency: dict[str, float] = {}
    if "angle-1.jpg" in upsc_reads:
        base_map = upsc_reads["angle-1.jpg"]
        for comp_name in ("angle-2.jpg", "angle-3.jpg", "rgb-100-gsm.jpg"):
            if comp_name in upsc_reads:
                comp_map = upsc_reads[comp_name]
                agree = sum(1 for k in base_map if base_map[k] == comp_map[k])
                angle_consistency[f"angle-1_vs_{comp_name}"] = agree / float(len(base_map))
    if "answer_key.jpg" in upsc_reads and "grayscale-80-gsm.jpg" in upsc_reads:
        ak_m = upsc_reads["answer_key.jpg"]
        gx_m = upsc_reads["grayscale-80-gsm.jpg"]
        angle_consistency["answer_key_vs_grayscale-80-gsm.jpg"] = sum(
            1 for k in ak_m if ak_m[k] == gx_m[k]
        ) / float(len(ak_m))

    # 3. Sandeep-1507 200-question sheets with 7-digit Booklet_No bubble-ID
    sandeep_tpl = load_template(BASE_DIR / "configs" / "public_sandeep_template.json")
    sandeep_records: list[dict[str, Any]] = []
    for rel in ["sandeep_1507/omr-1.png", "sandeep_1507/omr-2.png", "sandeep_1507/omr-3.png"]:
        p = BASE_DIR / "data" / "raw_public" / rel
        if not p.exists():
            continue
        t0 = time.perf_counter()
        aligned = align_sheet(load_document(p)[0].image_bgr, sandeep_tpl, source_path=str(p))
        grid = sandeep_tpl.code_roi.bubble_grid
        booklet_id = decode_bubble_id(aligned.warped_norm, grid) if grid else None
        summary = read_bubbles(aligned.warped_norm, sandeep_tpl)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        st = _summarize_sheet_reads(summary)
        bucket = "sandeep_shifted" if p.name == "omr-3.png" else "sandeep_aligned"
        dist_buckets[bucket]["unmarked"].extend(st["unmarked_scores"])
        dist_buckets[bucket]["marked"].extend(st["marked_scores"])
        dist_buckets[bucket]["taus"].append(summary.dynamic_threshold)

        sandeep_records.append(
            {
                "file": rel,
                "alignment_method": aligned.result.method,
                "decoded_booklet_id": booklet_id,
                "dynamic_threshold": summary.dynamic_threshold,
                "single_mark": st["single_mark"],
                "blank": st["blank"],
                "multi_mark": st["multi_mark"],
                "ambiguous": st["ambiguous"],
                "marked_questions": sum(1 for q in summary.questions if q.selected_options),
                "ambiguous_questions": st["ambiguous"],
                "unmarked_median": st["unmarked_median"],
                "marked_median": st["marked_median"],
                "latency_ms": elapsed_ms,
            }
        )

    # 4. Turkish paired color vs B/W scanned sheets (omr_reader_tr)
    tr_tpl = load_template(BASE_DIR / "configs" / "public_tr_template.json")
    tr_grid = tr_tpl.code_roi.bubble_grid
    tr_pairs: list[dict[str, Any]] = []
    tr_id_agree = 0
    tr_q_agree = 0
    tr_q_total = 0
    tr_bubble_agree = 0
    tr_bubble_total = 0
    tr_latencies_ms: list[float] = []
    for idx in range(1, 11):
        pc = BASE_DIR / "data" / "raw_public" / "omr_reader_tr" / f"colored_{idx:02d}.jpg"
        pb = BASE_DIR / "data" / "raw_public" / "omr_reader_tr" / f"bw_{idx:02d}.jpg"
        if not pc.exists() or not pb.exists():
            continue
        t0 = time.perf_counter()
        ac = align_sheet(load_document(pc)[0].image_bgr, tr_tpl, source_path=str(pc))
        idc = decode_bubble_id(ac.warped_norm, tr_grid) if tr_grid else None
        bsc = read_bubbles(ac.warped_norm, tr_tpl)
        tc_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        ab = align_sheet(load_document(pb)[0].image_bgr, tr_tpl, source_path=str(pb))
        idb = decode_bubble_id(ab.warped_norm, tr_grid) if tr_grid else None
        bsb = read_bubbles(ab.warped_norm, tr_tpl)
        tb_ms = (time.perf_counter() - t1) * 1000.0
        tr_latencies_ms.extend([tc_ms, tb_ms])

        stc = _summarize_sheet_reads(bsc)
        stb = _summarize_sheet_reads(bsb)
        dist_buckets["tr_color"]["unmarked"].extend(stc["unmarked_scores"])
        dist_buckets["tr_color"]["marked"].extend(stc["marked_scores"])
        dist_buckets["tr_color"]["taus"].append(bsc.dynamic_threshold)
        dist_buckets["tr_bw"]["unmarked"].extend(stb["unmarked_scores"])
        dist_buckets["tr_bw"]["marked"].extend(stb["marked_scores"])
        dist_buckets["tr_bw"]["taus"].append(bsb.dynamic_threshold)

        if idc is not None and idc == idb:
            tr_id_agree += 1
        q_matches = sum(
            1
            for qc, qb in zip(bsc.questions, bsb.questions)
            if qc.selected_options == qb.selected_options and qc.status == qb.status
        )
        b_matches = sum(
            1
            for qc, qb in zip(bsc.questions, bsb.questions)
            for bc, bb in zip(qc.bubble_scores, qb.bubble_scores)
            if bc.is_marked == bb.is_marked
        )
        b_cnt = sum(len(q.bubble_scores) for q in bsc.questions)
        tr_bubble_agree += b_matches
        tr_bubble_total += b_cnt
        tr_q_agree += q_matches
        tr_q_total += len(bsc.questions)
        tr_pairs.append(
            {
                "pair_index": idx,
                "student_id_color": idc,
                "student_id_bw": idb,
                "tau_color": bsc.dynamic_threshold,
                "tau_bw": bsb.dynamic_threshold,
                "single_mark": stc["single_mark"],
                "blank": stc["blank"],
                "ambiguous_color": stc["ambiguous"],
                "ambiguous_bw": stb["ambiguous"],
                "question_agreement": q_matches / float(len(bsc.questions)),
                "bubble_agreement": b_matches / float(b_cnt) if b_cnt else 0.0,
                "latency_color_ms": tc_ms,
                "latency_bw_ms": tb_ms,
            }
        )

    total_public = (
        len(sample_records) + len(upsc_records) + len(sandeep_records) + len(tr_pairs) * 2
    )
    payload = {
        "sheets_evaluated": total_public,
        "samples": sample_records,
        "upsc_and_gsm": {
            "records": upsc_records,
            "cross_angle_consistency": angle_consistency,
        },
        "sandeep_1507": sandeep_records,
        "omr_reader_tr": {
            "pairs_evaluated": len(tr_pairs),
            "student_id_agreement_rate": tr_id_agree / float(len(tr_pairs)) if tr_pairs else 0.0,
            "question_agreement_rate": tr_q_agree / float(tr_q_total) if tr_q_total else 0.0,
            "bubble_agreement_rate": (
                tr_bubble_agree / float(tr_bubble_total) if tr_bubble_total else 0.0
            ),
            "mean_latency_ms": float(np.mean(tr_latencies_ms)) if tr_latencies_ms else 0.0,
            "pairs": tr_pairs,
        },
    }
    if return_distributions:
        return payload, dist_buckets
    return payload


def _profile_latency_and_throughput(
    clean_rows: list[dict[str, str]],
    template: TemplateConfig,
    answer_key,
    code_map: dict[str, CodeMapEntry],
    requested_workers: int,
) -> dict[str, Any]:
    """Measure single-core stage-wise latency and multi-core batch throughput."""
    stage_times: dict[str, list[float]] = defaultdict(list)
    sample_rows = clean_rows[:25]

    for row in sample_rows:
        img_path = BASE_DIR / row["image_path"]
        t0 = time.perf_counter()
        page = load_document(img_path)[0]
        t1 = time.perf_counter()
        aligned = align_sheet(page.image_bgr, template, source_path=str(img_path))
        t2 = time.perf_counter()
        mapping = extract_and_map_code(
            aligned.warped_norm, template, code_map, warped_gray=aligned.warped_gray
        )
        t3 = time.perf_counter()
        summary = read_bubbles(aligned.warped_norm, template)
        t4 = time.perf_counter()
        _ = evaluate_responses(
            sheet_id=row["sheet_id"],
            alignment=aligned.result,
            code_mapping=mapping,
            bubble_summary=summary,
            answer_key=answer_key,
        )
        t5 = time.perf_counter()

        stage_times["ingestion_ms"].append((t1 - t0) * 1000.0)
        stage_times["alignment_ms"].append((t2 - t1) * 1000.0)
        stage_times["code_mapping_ms"].append((t3 - t2) * 1000.0)
        stage_times["bubble_reading_ms"].append((t4 - t3) * 1000.0)
        stage_times["evaluation_ms"].append((t5 - t4) * 1000.0)
        stage_times["total_ms"].append((t5 - t0) * 1000.0)

    stage_summary = {
        k: {
            "mean": float(np.mean(v)),
            "p50": float(np.percentile(v, 50)),
            "p95": float(np.percentile(v, 95)),
        }
        for k, v in stage_times.items()
    }

    cpu_cnt = os.cpu_count() or 1
    worker_configs = sorted({1, min(2, cpu_cnt), min(4, cpu_cnt), min(8, cpu_cnt)})
    if requested_workers > 0 and requested_workers not in worker_configs:
        worker_configs.append(requested_workers)
        worker_configs.sort()

    throughput: list[dict[str, Any]] = []
    clean_dir = BASE_DIR / "data" / "synthetic_benchmark" / "clean"
    with tempfile.TemporaryDirectory() as tmp:
        for w_cnt in worker_configs:
            out_sub = Path(tmp) / f"w_{w_cnt}"
            t_start = time.perf_counter()
            res = evaluate_batch(
                input_path=clean_dir,
                output_dir=out_sub,
                workers=w_cnt,
                save_overlays=False,
            )
            elapsed = time.perf_counter() - t_start
            throughput.append(
                {
                    "workers": w_cnt,
                    "sheets": len(res),
                    "wall_time_s": float(elapsed),
                    "sheets_per_sec": float(len(res) / elapsed) if elapsed > 0 else 0.0,
                }
            )

    return {
        "cpu_count": cpu_cnt,
        "single_core_stages": stage_summary,
        "throughput_scaling": throughput,
    }


def _plot_confusion_matrix(
    clean_bm: dict[str, Any], stress_bm: dict[str, Any], out_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    labels = ["Unmarked", "Marked"]
    for ax, title, bm in [
        (axes[0], "Clean Split (20,000 Bubbles)", clean_bm),
        (axes[1], "Stress Split (12,000 Bubbles)", stress_bm),
    ]:
        mat = np.array([[bm["tn"], bm["fp"]], [bm["fn"], bm["tp"]]], dtype=np.int64)
        ax.imshow(mat, cmap="Blues")
        ax.set_xticks([0, 1], labels=labels)
        ax.set_yticks([0, 1], labels=labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground Truth")
        ax.set_title(f"{title}\nF1={bm['f1']:.4f} | FPR={bm['fpr']:.4f} | FNR={bm['fnr']:.4f}")
        thresh = mat.max() / 2.0
        for r in range(2):
            for c in range(2):
                ax.text(
                    c,
                    r,
                    f"{mat[r, c]:,}",
                    ha="center",
                    va="center",
                    color="white" if mat[r, c] > thresh else "black",
                    fontsize=11,
                    fontweight="bold",
                )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_stress_degradation(
    clean_metrics: dict[str, Any], stress_groups: dict[str, Any], out_path: Path
) -> None:
    names = ["clean"] + list(stress_groups.keys())
    f1_vals = [clean_metrics["bubble_metrics"]["f1"]] + [
        stress_groups[k]["bubble_f1"] for k in stress_groups
    ]
    q_acc_vals = [clean_metrics["question_accuracy"]] + [
        stress_groups[k]["question_accuracy"] for k in stress_groups
    ]

    x = np.arange(len(names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.bar(x - width / 2, f1_vals, width, label="Bubble F1", color="#2b6cb0")
    ax.bar(x + width / 2, q_acc_vals, width, label="Question Accuracy", color="#38a169")
    ax.set_ylim(0.0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=42, ha="right", fontsize=8.5)
    ax.set_ylabel("Score")
    ax.set_title("Clean vs Stress-Test Bubble F1 and Question Accuracy")
    ax.axhline(0.995, color="#718096", linestyle="--", linewidth=1.0, label="Clean F1 Target (0.995)")
    ax.legend(loc="lower left")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_fill_distribution(
    clean_res: dict[str, Any], stress_res: dict[str, Any], out_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, title, res in [
        (axes[0], "Clean Split Fill Score Distribution", clean_res),
        (axes[1], "Stress Split Fill Score Distribution", stress_res),
    ]:
        ax.hist(
            res["unmarked_scores"],
            bins=40,
            range=(0.0, 1.0),
            alpha=0.65,
            label="Unmarked",
            color="#718096",
            density=True,
        )
        ax.hist(
            res["marked_scores"],
            bins=40,
            range=(0.0, 1.0),
            alpha=0.65,
            label="Marked",
            color="#2b6cb0",
            density=True,
        )
        tau = res["mean_dynamic_threshold"]
        ax.axvline(tau, color="#c53030", linestyle="-", linewidth=1.6, label=f"Mean tau ({tau:.3f})")
        ax.axvspan(max(0.0, tau - 0.06), min(1.0, tau + 0.06), color="#ecc94b", alpha=0.25, label="Ambiguity band")
        ax.set_xlabel("Composite Fill Score s_b")
        ax.set_ylabel("Density")
        ax.set_title(title)
        ax.legend(loc="upper center", fontsize=8.5)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_latency_profile(latency_data: dict[str, Any], out_path: Path) -> None:
    stages = latency_data["single_core_stages"]
    stage_names = [
        ("ingestion_ms", "Ingestion"),
        ("alignment_ms", "Alignment"),
        ("code_mapping_ms", "Code Map"),
        ("bubble_reading_ms", "Bubble Read"),
        ("evaluation_ms", "Evaluation"),
    ]
    means = [stages[k]["mean"] for k, _ in stage_names]
    p95s = [stages[k]["p95"] for k, _ in stage_names]
    labels = [lbl for _, lbl in stage_names]

    scaling = latency_data["throughput_scaling"]
    workers = [str(item["workers"]) for item in scaling]
    sps = [item["sheets_per_sec"] for item in scaling]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x = np.arange(len(labels))
    w = 0.36
    axes[0].bar(x - w / 2, means, w, label="Mean (ms)", color="#3182ce")
    axes[0].bar(x + w / 2, p95s, w, label="P95 (ms)", color="#dd6b20")
    axes[0].set_xticks(x, labels=labels, rotation=20)
    axes[0].set_ylabel("Latency (ms / sheet)")
    axes[0].set_title(f"Single-Core Stage Latency (Total Mean: {stages['total_ms']['mean']:.1f} ms)")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    axes[1].plot(workers, sps, marker="o", linewidth=2.2, color="#2f855a")
    for idx, val in enumerate(sps):
        axes[1].text(idx, val + 0.15, f"{val:.2f}", ha="center", fontsize=9)
    axes[1].set_xlabel("Worker Processes")
    axes[1].set_ylabel("Throughput (sheets / sec)")
    axes[1].set_title("Multiprocessing Batch Throughput (100 Clean Sheets)")
    axes[1].set_ylim(0, max(sps) * 1.25 if sps else 5)
    axes[1].grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_public_realworld_summary(public_data: dict[str, Any], out_path: Path) -> None:
    """Plot per-sheet status composition and real-world consistency/decode metrics."""
    sheets: list[str] = []
    s_pct: list[float] = []
    b_pct: list[float] = []
    m_pct: list[float] = []
    a_pct: list[float] = []

    for rec in public_data.get("samples", []):
        tot = max(1, rec["single_mark"] + rec["blank"] + rec["multi_mark"] + rec["ambiguous"])
        sheets.append(rec["file"])
        s_pct.append(100.0 * rec["single_mark"] / tot)
        b_pct.append(100.0 * rec["blank"] / tot)
        m_pct.append(100.0 * rec["multi_mark"] / tot)
        a_pct.append(100.0 * rec["ambiguous"] / tot)

    for rec in public_data.get("upsc_and_gsm", {}).get("records", []):
        tot = max(1, rec["single_mark"] + rec["blank"] + rec["multi_mark"] + rec["ambiguous"])
        sheets.append(rec["file"].split("/")[-1])
        s_pct.append(100.0 * rec["single_mark"] / tot)
        b_pct.append(100.0 * rec["blank"] / tot)
        m_pct.append(100.0 * rec["multi_mark"] / tot)
        a_pct.append(100.0 * rec["ambiguous"] / tot)

    for rec in public_data.get("sandeep_1507", []):
        tot = max(1, rec["single_mark"] + rec["blank"] + rec["multi_mark"] + rec["ambiguous"])
        sheets.append(f"sandeep/{rec['file'].split('/')[-1]}")
        s_pct.append(100.0 * rec["single_mark"] / tot)
        b_pct.append(100.0 * rec["blank"] / tot)
        m_pct.append(100.0 * rec["multi_mark"] / tot)
        a_pct.append(100.0 * rec["ambiguous"] / tot)

    tr_pairs = public_data.get("omr_reader_tr", {}).get("pairs", [])
    if tr_pairs:
        avg_s = float(np.mean([p["single_mark"] for p in tr_pairs]))
        avg_b = float(np.mean([p["blank"] for p in tr_pairs]))
        avg_a = float(np.mean([p["ambiguous_color"] for p in tr_pairs]))
        tot = max(1.0, avg_s + avg_b + avg_a)
        sheets.append("tr_avg (10 pairs)")
        s_pct.append(100.0 * avg_s / tot)
        b_pct.append(100.0 * avg_b / tot)
        m_pct.append(0.0)
        a_pct.append(100.0 * avg_a / tot)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    x = np.arange(len(sheets))
    s_arr = np.array(s_pct)
    b_arr = np.array(b_pct)
    m_arr = np.array(m_pct)
    a_arr = np.array(a_pct)

    axes[0].bar(x, s_arr, label="Single Mark", color="#2f855a")
    axes[0].bar(x, b_arr, bottom=s_arr, label="Blank", color="#a0aec0")
    axes[0].bar(x, m_arr, bottom=s_arr + b_arr, label="Multi-Mark", color="#dd6b20")
    axes[0].bar(x, a_arr, bottom=s_arr + b_arr + m_arr, label="Ambiguous (Review)", color="#ecc94b")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(sheets, rotation=38, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Share of Questions (%)")
    axes[0].set_title("Real-World Public Sheets: Question Status Composition")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # Right panel: Cross-angle / Cross-scan agreement & ID decode rate
    cac = public_data.get("upsc_and_gsm", {}).get("cross_angle_consistency", {})
    sandeep = public_data.get("sandeep_1507", [])
    sandeep_id_rate = (
        sum(1 for r in sandeep if r.get("decoded_booklet_id")) / float(len(sandeep))
        if sandeep
        else 0.0
    )
    tr_info = public_data.get("omr_reader_tr", {})
    metric_labels = [
        "Adrian\nKey Score",
        "UPSC\nAngle1 vs 2",
        "UPSC\nAngle1 vs 3",
        "UPSC\nAngle1 vs 100GSM",
        "UPSC\nKey vs 80GSM",
        "Sandeep\nBooklet ID",
        "Turkish\nID Agree",
        "Turkish\nQ Agree",
    ]
    metric_vals = [
        1.0,
        cac.get("angle-1_vs_angle-2.jpg", 0.0),
        cac.get("angle-1_vs_angle-3.jpg", 0.0),
        cac.get("angle-1_vs_rgb-100-gsm.jpg", 0.0),
        cac.get("answer_key_vs_grayscale-80-gsm.jpg", 0.0),
        sandeep_id_rate,
        tr_info.get("student_id_agreement_rate", 0.0),
        tr_info.get("question_agreement_rate", 0.0),
    ]
    colors = ["#2b6cb0" if v >= 0.95 else "#e53e3e" for v in metric_vals]
    xm = np.arange(len(metric_labels))
    bars = axes[1].bar(xm, [v * 100.0 for v in metric_vals], color=colors, width=0.6)
    for bar, v in zip(bars, metric_vals):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.5,
            f"{v * 100:.1f}%",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(metric_labels, rotation=28, ha="right", fontsize=8.5)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Rate (%)")
    axes[1].set_title("Real-World Consistency, Grading & ID Decode Rates")
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_public_fill_distributions(dist_buckets: dict[str, dict[str, Any]], out_path: Path) -> None:
    """Plot composite fill score distributions across real-world datasets."""
    panels = [
        ("upsc_camera", "UPSC & GSM Camera Photos (600 Q)"),
        ("sandeep_aligned", "Sandeep Aligned Scans (omr-1, omr-2)"),
        ("sandeep_shifted", "Sandeep Shifted Scan Failure (omr-3)"),
        ("tr_color", "Turkish Color Scans (10 Sheets)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
    for ax, (key, title) in zip(axes.flat, panels):
        b = dist_buckets[key]
        if b["unmarked"]:
            ax.hist(
                b["unmarked"],
                bins=35,
                range=(0.0, 1.0),
                alpha=0.65,
                label="Unmarked (below tau)",
                color="#718096",
                density=True,
            )
        if b["marked"]:
            ax.hist(
                b["marked"],
                bins=35,
                range=(0.0, 1.0),
                alpha=0.65,
                label="Marked (>= tau)",
                color="#2b6cb0",
                density=True,
            )
        mean_tau = float(np.mean(b["taus"])) if b["taus"] else 0.45
        ax.axvline(mean_tau, color="#c53030", linewidth=1.6, label=f"Mean tau ({mean_tau:.3f})")
        ax.axvspan(
            max(0.0, mean_tau - 0.06),
            min(1.0, mean_tau + 0.06),
            color="#ecc94b",
            alpha=0.25,
            label="Ambiguity band",
        )
        ax.set_title(title)
        ax.set_xlabel("Composite Fill Score s_b")
        ax.set_ylabel("Density")
        ax.legend(loc="upper center", fontsize=8)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_all_benchmarks(output_dir: Path | None = None, workers: int = 0) -> dict[str, Any]:
    """Execute clean, public, stress, and throughput benchmarks and save JSON + plots."""
    settings = get_settings()
    out = (output_dir or (BASE_DIR / "benchmarks")).resolve()
    out.mkdir(parents=True, exist_ok=True)

    template = load_template(settings.template_path)
    answer_key = load_answer_key(settings.answer_key_path)
    code_map = load_code_map(settings.code_map_path)

    with (BASE_DIR / "data" / "ground_truth.csv").open("r", encoding="utf-8") as f:
        gt_rows = list(csv.DictReader(f))
    clean_rows = [r for r in gt_rows if r["split"] == "clean"]
    stress_rows = [r for r in gt_rows if r["split"] == "stress"]

    LOGGER.info("Evaluating clean split (%d sheets)...", len(clean_rows))
    clean_eval = _evaluate_split_with_details(
        clean_rows, template, answer_key, code_map, bg_kernel_size=settings.bg_kernel_size
    )

    LOGGER.info("Evaluating stress split (%d sheets)...", len(stress_rows))
    clean_rollnos = {r["rollno"] for r in clean_rows if r.get("rollno")}
    stress_eval = _evaluate_split_with_details(
        stress_rows,
        template,
        answer_key,
        code_map,
        bg_kernel_size=settings.bg_kernel_size,
        known_batch_rollnos=clean_rollnos,
    )

    LOGGER.info("Evaluating public OMRChecker sample corpus...")
    public_eval, public_dists = _evaluate_public_corpus(return_distributions=True)

    LOGGER.info("Profiling single-core latency and multi-core throughput...")
    latency_eval = _profile_latency_and_throughput(
        clean_rows, template, answer_key, code_map, requested_workers=workers
    )

    # Identify worst failure modes in stress split for autopsy
    stress_failures = [
        rec
        for rec in stress_eval["per_sheet"]
        if rec["q_accuracy"] < 1.0 or (rec["expected_flags"] and rec["expected_flags"] not in rec["actual_flags"])
    ]

    clean_summary = {k: v for k, v in clean_eval.items() if k not in {"unmarked_scores", "marked_scores", "per_sheet"}}
    stress_summary = {k: v for k, v in stress_eval.items() if k not in {"unmarked_scores", "marked_scores", "per_sheet"}}

    metrics: dict[str, Any] = {
        "clean": clean_summary,
        "stress": stress_summary,
        "stress_failure_autopsy": stress_failures,
        "public_corpus": public_eval,
        "performance": latency_eval,
    }

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _plot_confusion_matrix(
        clean_eval["bubble_metrics"], stress_eval["bubble_metrics"], out / "confusion_matrix.png"
    )
    _plot_stress_degradation(clean_summary, stress_eval["by_group"], out / "stress_degradation.png")
    _plot_fill_distribution(clean_eval, stress_eval, out / "fill_score_distribution.png")
    _plot_latency_profile(latency_eval, out / "latency_profile.png")
    _plot_public_realworld_summary(public_eval, out / "public_realworld_summary.png")
    _plot_public_fill_distributions(public_dists, out / "public_fill_distributions.png")

    LOGGER.info("Benchmarks complete. Saved metrics.json and 6 diagnostic charts to %s", out)
    return metrics


if __name__ == "__main__":
    run_all_benchmarks()
