"""Pydantic v2 data contracts for templates, answer keys, pipeline stages, and reports."""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class Point2D(BaseModel):
    """2D pixel coordinate."""

    x: float
    y: float


class BoundingBox(BaseModel):
    """Axis-aligned integer pixel rectangle (x, y, width, height)."""

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class FiducialSpec(BaseModel):
    """Corner registration marker specification within a quadrant ROI."""

    name: Literal["TL", "TR", "BR", "BL"]
    search_quadrant: BoundingBox
    expected_center: Point2D
    min_area: float = Field(gt=0.0)
    max_area: float = Field(gt=0.0)
    min_solidity: float = Field(default=0.85, ge=0.0, le=1.0)


class BubbleIDGridSpec(BaseModel):
    """Optional bubble-encoded candidate ID matrix specification."""

    columns: int = Field(gt=0)
    alphabet: list[str] = Field(min_length=2)
    origin_x: float
    origin_y: float
    dx: float = Field(gt=0.0)
    dy: float = Field(gt=0.0)
    radius: float = Field(gt=0.0)


class CodeROISpec(BaseModel):
    """Specification for embedded sheet code extraction."""

    mode: Literal["qr_barcode", "bubble_id", "hybrid"] = "qr_barcode"
    roi: BoundingBox
    padding_ratio: float = Field(default=0.05, ge=0.0, le=0.5)
    bubble_grid: Optional[BubbleIDGridSpec] = None


class BubbleCoord(BaseModel):
    """Single option bubble coordinate on the canonical rectified page."""

    option: str
    x: float
    y: float
    radius: float = Field(gt=0.0)


class QuestionSpec(BaseModel):
    """Question specification with ordered option bubbles."""

    question_id: str
    question_number: int = Field(ge=1)
    bubbles: list[BubbleCoord] = Field(min_length=2)


class TemplateConfig(BaseModel):
    """Canonical OMR sheet geometry and decoding template."""

    name: str
    page_width: int = Field(gt=0)
    page_height: int = Field(gt=0)
    dpi: int = Field(default=200, gt=0)
    default_bubble_radius: float = Field(default=14.0, gt=0.0)
    alignment_mode: Literal["auto", "fiducial_quad", "sheet_boundary", "resize"] = "auto"
    fiducials: list[FiducialSpec] = Field(min_length=4, max_length=4)
    code_roi: CodeROISpec
    questions: list[QuestionSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_fiducial_names(self) -> "TemplateConfig":
        names = {f.name for f in self.fiducials}
        expected = {"TL", "TR", "BR", "BL"}
        if names != expected:
            raise ValueError(f"Fiducials must contain exactly {expected}, got {names}")
        return self


class ScoringRules(BaseModel):
    """Marking scheme weights for candidate evaluation."""

    correct_weight: float = 4.0
    incorrect_weight: float = -1.0
    blank_weight: float = 0.0
    multi_mark_weight: float = -1.0
    ambiguous_weight: float = 0.0


class AnswerKeyConfig(BaseModel):
    """Multi-set exam answer key and marking weights."""

    exam_name: str
    rules: ScoringRules = Field(default_factory=ScoringRules)
    sets: dict[str, dict[str, str]] = Field(min_length=1)


class CodeMapEntry(BaseModel):
    """Row from code_to_rollno.csv linking embedded sheet codes to candidates."""

    sheet_code: str
    rollno: str
    candidate_name: str
    paper_set: str


class ReviewFlag(str, Enum):
    """Machine-readable audit and anomaly reason codes."""

    UNREADABLE_CODE = "UNREADABLE_CODE"
    UNMAPPED_CODE = "UNMAPPED_CODE"
    DUPLICATE_ROLLNO = "DUPLICATE_ROLLNO"
    LOW_ALIGNMENT_CONFIDENCE = "LOW_ALIGNMENT_CONFIDENCE"
    AMBIGUOUS_MARKS = "AMBIGUOUS_MARKS"
    MULTI_MARK_DETECTED = "MULTI_MARK_DETECTED"
    MISSING_PAPER_SET = "MISSING_PAPER_SET"


class AlignmentResult(BaseModel):
    """Geometric alignment diagnostics for a single sheet."""

    source_path: str
    page_index: int = 0
    method: Literal["fiducial_quad", "sheet_boundary_fallback", "identity_fallback"]
    detected_corners: list[Point2D]
    canonical_corners: list[Point2D]
    reprojection_error_px: float = Field(ge=0.0)
    confidence: float = Field(ge=0.0, le=1.0)
    warped_width: int = Field(gt=0)
    warped_height: int = Field(gt=0)


class CodeMappingResult(BaseModel):
    """Decoded sheet code and roll number mapping outcome."""

    decoded_code: Optional[str] = None
    decoder_used: str = "none"
    decode_pass: str = "none"
    rollno: Optional[str] = None
    candidate_name: Optional[str] = None
    paper_set: Optional[str] = None
    flags: list[ReviewFlag] = Field(default_factory=list)


class BubbleScore(BaseModel):
    """Fill measurement for an individual option bubble."""

    option: str
    fill_score: float = Field(ge=0.0, le=1.0)
    active_pixel_ratio: float = Field(ge=0.0, le=1.0)
    mean_inverted_intensity: float = Field(ge=0.0, le=255.0)
    is_marked: bool
    is_ambiguous: bool = False


class QuestionStatus(str, Enum):
    """Classification state of a single question row."""

    SINGLE_MARK = "SINGLE_MARK"
    BLANK = "BLANK"
    MULTI_MARK = "MULTI_MARK"
    AMBIGUOUS = "AMBIGUOUS"


class QuestionRead(BaseModel):
    """Decoded response and per-bubble scores for one question."""

    question_id: str
    question_number: int
    status: QuestionStatus
    selected_options: list[str] = Field(default_factory=list)
    selected_option: Optional[str] = None
    bubble_scores: list[BubbleScore] = Field(default_factory=list)


class BubbleReadSummary(BaseModel):
    """Sheet-level adaptive thresholding and all question reads."""

    dynamic_threshold: float = Field(ge=0.0, le=1.0)
    ambiguity_low: float = Field(ge=0.0, le=1.0)
    ambiguity_high: float = Field(ge=0.0, le=1.0)
    questions: list[QuestionRead] = Field(default_factory=list)


class QuestionGrade(BaseModel):
    """Graded outcome for a single question."""

    question_id: str
    question_number: int
    expected_option: Optional[str] = None
    selected_option: Optional[str] = None
    status: QuestionStatus
    outcome: Literal["CORRECT", "INCORRECT", "BLANK", "MULTI_MARK", "AMBIGUOUS", "UNGRADED"]
    marks_awarded: float


class EvaluationResult(BaseModel):
    """Complete per-sheet evaluation record."""

    sheet_id: str
    source_path: str
    page_index: int = 0
    alignment: AlignmentResult
    code_mapping: CodeMappingResult
    dynamic_threshold: float
    paper_set: Optional[str] = None
    total_score: float
    max_score: float
    correct_count: int = 0
    incorrect_count: int = 0
    blank_count: int = 0
    multi_mark_count: int = 0
    ambiguous_count: int = 0
    needs_review: bool = False
    flags: list[ReviewFlag] = Field(default_factory=list)
    question_grades: list[QuestionGrade] = Field(default_factory=list)
    processing_time_ms: float = 0.0
