"""Adaptive inner-core bubble scoring and bimodal dynamic thresholding."""

from __future__ import annotations

import cv2
import numpy as np

from src.schemas import (
    BubbleReadSummary,
    BubbleScore,
    QuestionRead,
    QuestionStatus,
    TemplateConfig,
)


def compute_dynamic_threshold(
    scores: np.ndarray,
    threshold_min: float = 0.25,
    threshold_max: float = 0.55,
) -> float:
    """Compute per-sheet bimodal threshold using 1D Otsu and gap centering."""
    if scores.size == 0:
        return float((threshold_min + threshold_max) / 2.0)

    s_min = float(np.min(scores))
    s_max = float(np.max(scores))
    if (s_max - s_min) < 0.14 and float(np.percentile(scores, 95)) < threshold_min + 0.05:
        # Unimodal blank sheet: stay safely above background noise floor
        return float(np.clip(0.40, threshold_min, threshold_max))

    # 1D Otsu over 256 bins across [0, 1]
    bins = 256
    hist, _ = np.histogram(np.clip(scores, 0.0, 1.0), bins=bins, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    total = float(np.sum(hist))
    if total <= 0.0:
        return float((threshold_min + threshold_max) / 2.0)

    bin_centers = (np.arange(bins, dtype=np.float64) + 0.5) / bins
    weight1 = np.cumsum(hist)
    weight2 = total - weight1
    mean1 = np.cumsum(hist * bin_centers)
    total_mean = mean1[-1]

    best_var = -1.0
    best_thresholds: list[float] = []
    for idx in range(bins - 1):
        w1 = weight1[idx]
        w2 = weight2[idx]
        if w1 <= 0.0 or w2 <= 0.0:
            continue
        m1 = mean1[idx] / w1
        m2 = (total_mean - mean1[idx]) / w2
        between_var = w1 * w2 * ((m1 - m2) ** 2)
        t_val = float((idx + 1) / bins)
        if between_var > best_var + 1e-12:
            best_var = between_var
            best_thresholds = [t_val]
        elif abs(between_var - best_var) <= 1e-12:
            best_thresholds.append(t_val)

    # Iteratively refine tau to the midpoint of the two cluster medians.
    # Using cluster medians makes tau invariant to isolated borderline marks.
    t_curr = float(np.mean(best_thresholds)) if best_thresholds else 0.40
    for _ in range(3):
        low_cluster = scores[scores < t_curr]
        high_cluster = scores[scores >= t_curr]
        if low_cluster.size == 0 or high_cluster.size == 0:
            break
        med_low = float(np.median(low_cluster))
        med_high = float(np.median(high_cluster))
        if (med_high - med_low) < 0.14:
            break
        t_next = 0.5 * (med_low + med_high)
        if abs(t_next - t_curr) < 1e-4:
            t_curr = t_next
            break
        t_curr = t_next

    return float(np.clip(t_curr, threshold_min, threshold_max))


def read_bubbles(
    warped_norm: np.ndarray,
    template: TemplateConfig,
    *,
    core_ratio: float = 0.70,
    threshold_min: float = 0.25,
    threshold_max: float = 0.55,
    ambiguity_delta: float = 0.06,
) -> BubbleReadSummary:
    """Score every template bubble via eroded inner core and classify each question row."""
    h, w = warped_norm.shape[:2]
    inv = (255.0 - warped_norm.astype(np.float32))

    block_size = max(51, int(round(template.default_bubble_radius * 4.5)) | 1)
    if block_size >= min(h, w):
        block_size = max(15, (min(h, w) // 3) | 1)

    adaptive_bin = cv2.adaptiveThreshold(
        warped_norm,
        1,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        18,
    )

    raw_measurements: list[tuple[str, int, list[tuple[str, float, float, float]]]] = []
    all_scores: list[float] = []

    for q in template.questions:
        q_bubbles: list[tuple[str, float, float, float]] = []
        for b in q.bubbles:
            core_r = max(2.0, b.radius * core_ratio)
            x0 = max(0, int(np.floor(b.x - core_r - 1)))
            x1 = min(w, int(np.ceil(b.x + core_r + 2)))
            y0 = max(0, int(np.floor(b.y - core_r - 1)))
            y1 = min(h, int(np.ceil(b.y + core_r + 2)))

            if x1 <= x0 or y1 <= y0:
                q_bubbles.append((b.option, 0.0, 0.0, 0.0))
                all_scores.append(0.0)
                continue

            py, px = np.ogrid[y0:y1, x0:x1]
            mask = (px - b.x) ** 2 + (py - b.y) ** 2 <= (core_r**2)
            area = int(np.count_nonzero(mask))
            if area == 0:
                q_bubbles.append((b.option, 0.0, 0.0, 0.0))
                all_scores.append(0.0)
                continue

            active_ratio = float(np.sum(adaptive_bin[y0:y1, x0:x1][mask])) / float(area)
            mean_inv = float(np.mean(inv[y0:y1, x0:x1][mask]))
            score = 0.6 * active_ratio + 0.4 * (mean_inv / 255.0)
            score = float(np.clip(score, 0.0, 1.0))

            q_bubbles.append((b.option, score, active_ratio, mean_inv))
            all_scores.append(score)
        raw_measurements.append((q.question_id, q.question_number, q_bubbles))

    tau = compute_dynamic_threshold(
        np.asarray(all_scores, dtype=np.float32),
        threshold_min=threshold_min,
        threshold_max=threshold_max,
    )
    tau_low = max(0.0, tau - ambiguity_delta)
    tau_high = min(1.0, tau + ambiguity_delta)

    questions_out: list[QuestionRead] = []
    for q_id, q_num, q_bubbles in raw_measurements:
        bubble_scores: list[BubbleScore] = []
        strictly_marked: list[str] = []
        ambiguous_opts: list[str] = []
        ge_tau_opts: list[str] = []

        for opt, score, active_ratio, mean_inv in q_bubbles:
            is_ambig = tau_low <= score <= tau_high
            is_marked = score >= tau
            if score > tau_high:
                strictly_marked.append(opt)
            if is_ambig:
                ambiguous_opts.append(opt)
            if is_marked:
                ge_tau_opts.append(opt)

            bubble_scores.append(
                BubbleScore(
                    option=opt,
                    fill_score=score,
                    active_pixel_ratio=active_ratio,
                    mean_inverted_intensity=mean_inv,
                    is_marked=is_marked,
                    is_ambiguous=is_ambig,
                )
            )

        if len(strictly_marked) > 1:
            status = QuestionStatus.MULTI_MARK
            selected_options = strictly_marked
            selected_option = None
        elif len(ambiguous_opts) >= 1:
            status = QuestionStatus.AMBIGUOUS
            selected_options = ge_tau_opts
            selected_option = None
        elif len(strictly_marked) == 1:
            status = QuestionStatus.SINGLE_MARK
            selected_options = strictly_marked
            selected_option = strictly_marked[0]
        else:
            status = QuestionStatus.BLANK
            selected_options = []
            selected_option = None

        questions_out.append(
            QuestionRead(
                question_id=q_id,
                question_number=q_num,
                status=status,
                selected_options=selected_options,
                selected_option=selected_option,
                bubble_scores=bubble_scores,
            )
        )

    return BubbleReadSummary(
        dynamic_threshold=tau,
        ambiguity_low=tau_low,
        ambiguity_high=tau_high,
        questions=questions_out,
    )
