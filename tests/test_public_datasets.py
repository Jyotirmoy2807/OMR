"""Real-world public OMR dataset verification tests."""

from __future__ import annotations

from src.alignment import align_sheet
from src.bubble_reader import read_bubbles
from src.code_mapper import decode_bubble_id
from src.config import BASE_DIR
from src.evaluator import evaluate_responses, load_answer_key
from src.ingestion import load_document
from src.pipeline import load_template
from src.schemas import CodeMappingResult


def test_public_adrian_exact_grading() -> None:
    tpl = load_template(BASE_DIR / "configs" / "public_template.json")
    key = load_answer_key(BASE_DIR / "configs" / "public_answer_key.json")

    for name in ("adrian_omr.png", "adrian_omr_2.png"):
        path = BASE_DIR / "data" / "raw_public" / "adrian" / name
        aligned = align_sheet(load_document(path)[0].image_bgr, tpl, str(path))
        summary = read_bubbles(aligned.warped_norm, tpl)
        ev = evaluate_responses(
            sheet_id=name,
            alignment=aligned.result,
            code_mapping=CodeMappingResult(
                decoded_code=name,
                decoder_used="filename",
                decode_pass="public",
                rollno=name,
                candidate_name=name,
                paper_set="DEFAULT",
            ),
            bubble_summary=summary,
            answer_key=key,
        )
        assert aligned.result.method == "sheet_boundary_fallback"
        assert ev.total_score == 5.0
        assert ev.correct_count == 5


def test_public_upsc_and_gsm_camera_photos() -> None:
    upsc_tpl = load_template(BASE_DIR / "configs" / "public_upsc_template.json")
    sample3_tpl = load_template(BASE_DIR / "configs" / "public_sample3_colored_template.json")

    ak_path = BASE_DIR / "data" / "raw_public" / "upsc_mock" / "answer_key.jpg"
    ak_aligned = align_sheet(load_document(ak_path)[0].image_bgr, upsc_tpl, str(ak_path))
    ak_summary = read_bubbles(ak_aligned.warped_norm, upsc_tpl)
    assert ak_aligned.result.method == "sheet_boundary_fallback"
    expected_first_5 = {"Q001": ["C"], "Q002": ["D"], "Q003": ["A"], "Q004": ["C"], "Q005": ["C"]}
    for q in ak_summary.questions[:5]:
        assert q.selected_options == expected_first_5[q.question_id]

    rgb_path = BASE_DIR / "data" / "raw_public" / "sample3_gsm" / "rgb-100-gsm.jpg"
    ang_path = BASE_DIR / "data" / "raw_public" / "upsc_mock" / "angle-1.jpg"
    ang2_path = BASE_DIR / "data" / "raw_public" / "upsc_mock" / "angle-2.jpg"
    ang3_path = BASE_DIR / "data" / "raw_public" / "upsc_mock" / "angle-3.jpg"
    rgb_sum = read_bubbles(
        align_sheet(load_document(rgb_path)[0].image_bgr, sample3_tpl, str(rgb_path)).warped_norm,
        sample3_tpl,
    )
    ang_sum = read_bubbles(
        align_sheet(load_document(ang_path)[0].image_bgr, upsc_tpl, str(ang_path)).warped_norm,
        upsc_tpl,
    )
    ang2_sum = read_bubbles(
        align_sheet(load_document(ang2_path)[0].image_bgr, upsc_tpl, str(ang2_path)).warped_norm,
        upsc_tpl,
    )
    ang3_sum = read_bubbles(
        align_sheet(load_document(ang3_path)[0].image_bgr, upsc_tpl, str(ang3_path)).warped_norm,
        upsc_tpl,
    )
    for qr, qa in zip(rgb_sum.questions[:10], ang_sum.questions[:10]):
        assert qr.selected_options == qa.selected_options

    agree_1_2 = sum(
        1 for q1, q2 in zip(ang_sum.questions, ang2_sum.questions) if q1.selected_options == q2.selected_options
    )
    agree_1_3 = sum(
        1 for q1, q3 in zip(ang_sum.questions, ang3_sum.questions) if q1.selected_options == q3.selected_options
    )
    assert agree_1_2 >= 95
    assert agree_1_3 >= 95


def test_public_sandeep_bubble_id_and_mcq() -> None:
    tpl = load_template(BASE_DIR / "configs" / "public_sandeep_template.json")
    assert tpl.code_roi.bubble_grid is not None

    expected_ids = {"omr-1.png": "1201901", "omr-2.png": "1033867"}
    for fname, exp_id in expected_ids.items():
        path = BASE_DIR / "data" / "raw_public" / "sandeep_1507" / fname
        aligned = align_sheet(load_document(path)[0].image_bgr, tpl, str(path))
        decoded = decode_bubble_id(aligned.warped_norm, tpl.code_roi.bubble_grid)
        assert decoded == exp_id
        summary = read_bubbles(aligned.warped_norm, tpl)
        assert sum(1 for q in summary.questions if q.selected_options) >= 175


def test_public_turkish_color_vs_bw_consistency() -> None:
    tpl = load_template(BASE_DIR / "configs" / "public_tr_template.json")
    assert tpl.code_roi.bubble_grid is not None

    for idx in range(1, 6):
        pc = BASE_DIR / "data" / "raw_public" / "omr_reader_tr" / f"colored_{idx:02d}.jpg"
        pb = BASE_DIR / "data" / "raw_public" / "omr_reader_tr" / f"bw_{idx:02d}.jpg"
        ac = align_sheet(load_document(pc)[0].image_bgr, tpl, str(pc))
        ab = align_sheet(load_document(pb)[0].image_bgr, tpl, str(pb))
        idc = decode_bubble_id(ac.warped_norm, tpl.code_roi.bubble_grid)
        idb = decode_bubble_id(ab.warped_norm, tpl.code_roi.bubble_grid)
        assert idc is not None and idc == idb

        bsc = read_bubbles(ac.warped_norm, tpl)
        bsb = read_bubbles(ab.warped_norm, tpl)
        for qc, qb in zip(bsc.questions, bsb.questions):
            assert qc.selected_options == qb.selected_options
            assert qc.status == qb.status
