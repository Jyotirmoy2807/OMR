"""Candidate scoring engine and batch anomaly aggregation."""

from __future__ import annotations

from pathlib import Path

from src.schemas import (
    AlignmentResult,
    AnswerKeyConfig,
    BubbleReadSummary,
    CodeMappingResult,
    EvaluationResult,
    QuestionGrade,
    QuestionStatus,
    ReviewFlag,
)


def load_answer_key(path: Path) -> AnswerKeyConfig:
    """Load and validate answer_key.json."""
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Answer key file does not exist: {resolved}")
    return AnswerKeyConfig.model_validate_json(resolved.read_text(encoding="utf-8"))


def evaluate_responses(
    sheet_id: str,
    alignment: AlignmentResult,
    code_mapping: CodeMappingResult,
    bubble_summary: BubbleReadSummary,
    answer_key: AnswerKeyConfig,
    *,
    processing_time_ms: float = 0.0,
    min_alignment_confidence: float = 0.65,
) -> EvaluationResult:
    """Score decoded question responses against the candidate's paper set key."""
    flags: list[ReviewFlag] = list(code_mapping.flags)
    if alignment.confidence < min_alignment_confidence:
        if ReviewFlag.LOW_ALIGNMENT_CONFIDENCE not in flags:
            flags.append(ReviewFlag.LOW_ALIGNMENT_CONFIDENCE)

    paper_set = code_mapping.paper_set
    if not paper_set or paper_set not in answer_key.sets:
        if (
            ReviewFlag.UNREADABLE_CODE not in flags
            and ReviewFlag.UNMAPPED_CODE not in flags
            and ReviewFlag.MISSING_PAPER_SET not in flags
        ):
            flags.append(ReviewFlag.MISSING_PAPER_SET)

        ungraded = [
            QuestionGrade(
                question_id=q.question_id,
                question_number=q.question_number,
                expected_option=None,
                selected_option=q.selected_option,
                status=q.status,
                outcome="UNGRADED",
                marks_awarded=0.0,
            )
            for q in bubble_summary.questions
        ]
        max_score = float(len(bubble_summary.questions) * answer_key.rules.correct_weight)
        return EvaluationResult(
            sheet_id=sheet_id,
            source_path=alignment.source_path,
            page_index=alignment.page_index,
            alignment=alignment,
            code_mapping=code_mapping,
            dynamic_threshold=bubble_summary.dynamic_threshold,
            paper_set=paper_set,
            total_score=0.0,
            max_score=max_score,
            needs_review=True,
            flags=flags,
            question_grades=ungraded,
            processing_time_ms=processing_time_ms,
        )

    key_map = answer_key.sets[paper_set]
    rules = answer_key.rules
    grades: list[QuestionGrade] = []
    total_score = 0.0
    correct_cnt = 0
    incorrect_cnt = 0
    blank_cnt = 0
    multi_cnt = 0
    ambig_cnt = 0

    for q in bubble_summary.questions:
        expected = key_map.get(q.question_id)
        if q.status == QuestionStatus.MULTI_MARK:
            outcome = "MULTI_MARK"
            marks = rules.multi_mark_weight
            multi_cnt += 1
        elif q.status == QuestionStatus.AMBIGUOUS:
            outcome = "AMBIGUOUS"
            marks = rules.ambiguous_weight
            ambig_cnt += 1
        elif q.status == QuestionStatus.BLANK:
            outcome = "BLANK"
            marks = rules.blank_weight
            blank_cnt += 1
        elif expected is None:
            outcome = "UNGRADED"
            marks = 0.0
        elif q.selected_option == expected:
            outcome = "CORRECT"
            marks = rules.correct_weight
            correct_cnt += 1
        else:
            outcome = "INCORRECT"
            marks = rules.incorrect_weight
            incorrect_cnt += 1

        total_score += marks
        grades.append(
            QuestionGrade(
                question_id=q.question_id,
                question_number=q.question_number,
                expected_option=expected,
                selected_option=q.selected_option,
                status=q.status,
                outcome=outcome,
                marks_awarded=float(marks),
            )
        )

    if multi_cnt > 0 and ReviewFlag.MULTI_MARK_DETECTED not in flags:
        flags.append(ReviewFlag.MULTI_MARK_DETECTED)
    if ambig_cnt > 0 and ReviewFlag.AMBIGUOUS_MARKS not in flags:
        flags.append(ReviewFlag.AMBIGUOUS_MARKS)

    max_score = float(len(key_map) * rules.correct_weight)
    return EvaluationResult(
        sheet_id=sheet_id,
        source_path=alignment.source_path,
        page_index=alignment.page_index,
        alignment=alignment,
        code_mapping=code_mapping,
        dynamic_threshold=bubble_summary.dynamic_threshold,
        paper_set=paper_set,
        total_score=float(total_score),
        max_score=max_score,
        correct_count=correct_cnt,
        incorrect_count=incorrect_cnt,
        blank_count=blank_cnt,
        multi_mark_count=multi_cnt,
        ambiguous_count=ambig_cnt,
        needs_review=len(flags) > 0,
        flags=flags,
        question_grades=grades,
        processing_time_ms=processing_time_ms,
    )


def apply_batch_duplicate_flags(results: list[EvaluationResult]) -> None:
    """Flag DUPLICATE_ROLLNO across all sheets in a batch sharing a roll number."""
    counts: dict[str, int] = {}
    for res in results:
        roll = res.code_mapping.rollno
        if roll:
            counts[roll] = counts.get(roll, 0) + 1

    duplicates = {roll for roll, cnt in counts.items() if cnt > 1}
    if not duplicates:
        return

    for res in results:
        if res.code_mapping.rollno in duplicates:
            if ReviewFlag.DUPLICATE_ROLLNO not in res.code_mapping.flags:
                res.code_mapping.flags.append(ReviewFlag.DUPLICATE_ROLLNO)
            if ReviewFlag.DUPLICATE_ROLLNO not in res.flags:
                res.flags.append(ReviewFlag.DUPLICATE_ROLLNO)
            res.needs_review = True
