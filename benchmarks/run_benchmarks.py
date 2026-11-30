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


def _evaluate_public_corpus() -> dict[str, Any]:
    """Evaluate all downloaded real-world public OMR datasets."""
    from src.code_mapper import decode_bubble_id
    from src.schemas import CodeMappingResult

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
        page = load_document(img_path)[0]
        aligned = align_sheet(page.image_bgr, pub_tpl, source_path=str(img_path))
        summary = read_bubbles(aligned.warped_norm, pub_tpl)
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
        aligned = align_sheet(load_document(p)[0].image_bgr, active_tpl, source_path=str(p))
        summary = read_bubbles(aligned.warped_norm, active_tpl)
        marked_cnt = sum(1 for q in summary.questions if q.selected_options)
        ambig_cnt = sum(1 for q in summary.questions if q.status == QuestionStatus.AMBIGUOUS)
        upsc_reads[p.name] = {q.question_id: q.selected_options for q in summary.questions}
        upsc_records.append(
            {
                "file": rel,
                "alignment_method": aligned.result.method,
                "dynamic_threshold": summary.dynamic_threshold,
                "marked_questions": marked_cnt,
                "ambiguous_questions": ambig_cnt,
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

    # 3. Sandeep-1507 200-question sheets with 7-digit Booklet_No bubble-ID
    sandeep_tpl = load_template(BASE_DIR / "configs" / "public_sandeep_template.json")
    sandeep_records: list[dict[str, Any]] = []
    for rel in ["sandeep_1507/omr-1.png", "sandeep_1507/omr-2.png", "sandeep_1507/omr-3.png"]:
        p = BASE_DIR / "data" / "raw_public" / rel
        if not p.exists():
            continue
        aligned = align_sheet(load_document(p)[0].image_bgr, sandeep_tpl, source_path=str(p))
        grid = sandeep_tpl.code_roi.bubble_grid
        booklet_id = decode_bubble_id(aligned.warped_norm, grid) if grid else None
        summary = read_bubbles(aligned.warped_norm, sandeep_tpl)
        sandeep_records.append(
            {
                "file": rel,
                "alignment_method": aligned.result.method,
                "decoded_booklet_id": booklet_id,
                "dynamic_threshold": summary.dynamic_threshold,
                "marked_questions": sum(1 for q in summary.questions if q.selected_options),
                "ambiguous_questions": sum(
                    1 for q in summary.questions if q.status == QuestionStatus.AMBIGUOUS
                ),
            }
        )

    # 4. Turkish paired color vs B/W scanned sheets (omr_reader_tr)
    tr_tpl = load_template(BASE_DIR / "configs" / "public_tr_template.json")
    tr_grid = tr_tpl.code_roi.bubble_grid
    tr_pairs: list[dict[str, Any]] = []
    tr_id_agree = 0
    tr_q_agree = 0
    tr_q_total = 0
    for idx in range(1, 11):
        pc = BASE_DIR / "data" / "raw_public" / "omr_reader_tr" / f"colored_{idx:02d}.jpg"
        pb = BASE_DIR / "data" / "raw_public" / "omr_reader_tr" / f"bw_{idx:02d}.jpg"
        if not pc.exists() or not pb.exists():
            continue
        ac = align_sheet(load_document(pc)[0].image_bgr, tr_tpl, source_path=str(pc))
        ab = align_sheet(load_document(pb)[0].image_bgr, tr_tpl, source_path=str(pb))
        idc = decode_bubble_id(ac.warped_norm, tr_grid) if tr_grid else None
        idb = decode_bubble_id(ab.warped_norm, tr_grid) if tr_grid else None
        bsc = read_bubbles(ac.warped_norm, tr_tpl)
        bsb = read_bubbles(ab.warped_norm, tr_tpl)
        if idc is not None and idc == idb:
            tr_id_agree += 1
        q_matches = sum(
            1
            for qc, qb in zip(bsc.questions, bsb.questions)
            if qc.selected_options == qb.selected_options and qc.status == qb.status
        )
        tr_q_agree += q_matches
        tr_q_total += len(bsc.questions)
        tr_pairs.append(
            {
                "pair_index": idx,
                "student_id_color": idc,
                "student_id_bw": idb,
                "question_agreement": q_matches / float(len(bsc.questions)),
            }
        )

    total_public = (
        len(sample_records) + len(upsc_records) + len(sandeep_records) + len(tr_pairs) * 2
    )
    return {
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
            "pairs": tr_pairs,
        },
    }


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
    public_eval = _evaluate_public_corpus()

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

    LOGGER.info("Benchmarks complete. Saved metrics.json and 4 diagnostic charts to %s", out)
    return metrics


if __name__ == "__main__":
    run_all_benchmarks()
