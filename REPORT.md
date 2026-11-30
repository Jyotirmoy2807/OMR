# Technical Report: Modular Optical Mark Recognition (OMR) & Candidate Evaluation System

## 1. System Assumptions

The evaluation pipeline operates under the following explicit structural, photometric, and operational assumptions:

1. **Canonical Template Geometry (`configs/template.json`):**
   - Each sheet conforms to a known template defining canonical page dimensions (`1654 x 2339` px at `200 DPI` for the primary 50-question 4-option A4 layout, and `300 x 400` px for the `Udayraj123/OMRChecker` public sample layout in `configs/public_template.json`).
   - Registration relies on four solid square corner fiducial markers (`TL`, `TR`, `BR`, `BL`) within defined corner quadrants. When corner markers are absent (as in external border-cropped sheets), the aligner falls back to outer sheet-boundary quadrilateral detection.
2. **Embedded Code & Roll-Number Resolution (`configs/code_to_rollno.csv`):**
   - Each sheet embeds a `sheet_code` inside a designated QR/barcode ROI (with `5%` padding) or an optional bubble-encoded ID matrix (`bubble_id` / `hybrid` modes).
   - Candidate metadata (`rollno`, `candidate_name`, `paper_set`) is joined deterministically against `code_to_rollno.csv`. Sheets with unreadable QR payloads, missing mappings, or duplicate roll numbers across a batch are routed to `review_queue.csv` with machine-readable reason codes (`UNREADABLE_CODE`, `UNMAPPED_CODE`, `DUPLICATE_ROLLNO`) without halting batch execution.
3. **Marking Rules & Abstention Policy (`configs/answer_key.json`):**
   - Exam keys are keyed by `paper_set` (`SET_A`, `SET_B`, `SET_C`) with configurable scoring weights (`+4.0` correct, `-1.0` incorrect, `0.0` blank, `-1.0` multi-mark, `0.0` ambiguous).
   - Borderline marks falling inside the dynamic ambiguity band and rows with multi-marks, low alignment confidence (`< 0.65`), or code anomalies set `needs_review = true`.
4. **Runtime Dependencies & Platform Fallbacks:**
   - PDF ingestion uses `pypdfium2` so multi-page PDF documents rasterize cleanly without requiring external `poppler` binaries.
   - Code decoding cascades `cv2.QRCodeDetector` and `pyzbar` (when system `libzbar` shared libraries are present), ensuring reliable QR decoding on Windows and Linux environments without `libzbar`.

---

## 2. Architecture & Algorithm Implemented

### 2.1 Pipeline Architecture

```mermaid
flowchart LR
    A["Input Image / PDF"] --> B["Ingestion (src/ingestion.py)"]
    B --> C["Illumination Norm + Homography (src/alignment.py)"]
    C --> D["QR / Bubble-ID Mapper (src/code_mapper.py)"]
    C --> E["Adaptive Bubble Reader (src/bubble_reader.py)"]
    D --> F["Scoring Engine (src/evaluator.py)"]
    E --> F
    F --> G["Audit Overlays & Reports (src/auditor.py)"]
```

- **Ingestion (`src/ingestion.py`):** Normalizes 8/16-bit grayscale, BGRA, BGR images, and multi-page PDFs (`pypdfium2` scaled to `OMR_TARGET_DPI`) into uniform 8-bit 3-channel BGR arrays.
- **Geometric Alignment (`src/alignment.py`):**
  1. Converts input to 8-bit grayscale $I_{\text{gray}}$ and removes uneven lighting via morphological closing background estimation with an elliptical kernel $K_{\text{bg}}$ (`85 x 85` at full page scale, scaled down to `>= 39 x 39` for smaller sheets so foreground marks are never hollowed out):

$$I_{\text{norm}}(x,y) = \text{clip}\!\left(\frac{I_{\text{gray}}(x,y)}{\text{Close}(I_{\text{gray}}, K_{\text{bg}})(x,y) + \epsilon} \times 255,\; 0,\; 255\right)$$

  2. Enhances local contrast via CLAHE (`clipLimit=2.0, tileGridSize=(8,8)`) followed by a `3 x 3` Gaussian blur.
  3. Detects corner fiducials using combined Otsu + adaptive binary masks and contour filtering on area, `minAreaRect` aspect ratio (`>= 0.72`), rectangular extent (`>= 0.84` to reject circular bubbles whose $\pi/4 \approx 0.785$), polygon vertex count (`4..6`), and solidity (`>= 0.85`). If tight quadrant search misses (e.g., `±15°` scanner rotations), global consistent-square search and outer sheet-boundary quadrilateral detection run sequentially as fallbacks.
  4. Orders `(TL, TR, BR, BL)` clockwise, computes the projective transform via `cv2.getPerspectiveTransform`, warps to canonical dimensions $(W, H)$ via `cv2.warpPerspective`, and measures post-warp fiducial centroid reprojection error.
- **Embedded Code Decoding (`src/code_mapper.py`):** Crops the code ROI with `5%` padding and runs a five-pass cascade (`raw`, `otsu`, `sharpened`, `upscaled_2x`, `upscaled_2x_otsu`) across `cv2.QRCodeDetector` and optional `pyzbar`, with `bubble_id` matrix decoding available via template configuration.
- **Adaptive Bubble Classification (`src/bubble_reader.py`):**
  1. Computes $I_{\text{inv}} = 255 - I_{\text{norm}}$ and a Gaussian local adaptive binary mask $B(x,y) \in \{0, 1\}$ (block size scaled to `4.5 * R >= 51` to avoid hollow interiors).
  2. Samples each bubble's eroded inner circular core $\Omega_b$ of radius $0.70 R$ (excluding printed ring outlines) and computes the composite fill score:

$$s_b = 0.6 \cdot \frac{\sum_{(x,y) \in \Omega_b} \mathbb{I}(B(x,y)=1)}{|\Omega_b|} + 0.4 \cdot \frac{\mu_{\text{inv}}(\Omega_b)}{255}$$

  3. Computes a per-sheet dynamic threshold $\tau$ by initializing with 1D Otsu (mean across plateau-optimal bins) and iterating 3 steps of cluster-median midpoint refinement $\tau_{t+1} = 0.5(\text{median}(s < \tau_t) + \text{median}(s \ge \tau_t))$, clamped to $[0.25, 0.55]$ with ambiguity band $[\tau - 0.06, \tau + 0.06]$.
  4. Classifies each question row as `SINGLE_MARK`, `BLANK`, `MULTI_MARK`, or `AMBIGUOUS`.
- **Evaluation & Auditing (`src/evaluator.py`, `src/auditor.py`, `src/pipeline.py`):** Applies multi-set grading rules, batch-wide `DUPLICATE_ROLLNO` detection, exports `results.csv`, `results.json`, `review_queue.csv`, and renders color-coded audit overlays (green=correct, red=incorrect, yellow=multi-mark/ambiguous, blue=fiducials and code ROI).

---

## 3. Quantitative Performance Analysis

All metrics below were measured programmatically via `benchmarks/run_benchmarks.py` and persisted in `benchmarks/metrics.json`.

### 3.1 Aggregate Split Performance

| Corpus Split | Sheets | Bubbles | Bubble Precision | Bubble Recall | Bubble F1 | FPR | FNR | Question Accuracy | Exact Score Rate | Code Decode Accuracy | Abstention Rate | Mean Reproj Error (px) | P95 Reproj Error (px) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean Benchmark | 100 | 20,000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0052 | 0.0072 |
| Stress Benchmark | 60 | 12,000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.2000 | 0.0008 | 0.0033 |

- **Clean Confusion Matrix (`20,000` bubbles):** `TP = 4,610`, `TN = 15,390`, `FP = 0`, `FN = 0`; mean dynamic threshold $\tau = 0.4730$.
- **Stress Confusion Matrix (`12,000` bubbles):** `TP = 2,783`, `TN = 9,217`, `FP = 0`, `FN = 0`; mean dynamic threshold $\tau = 0.4584$.
- **Real-World Public Corpora (`31` sheets across `5` datasets):**
  - `Udayraj123/OMRChecker` (`adrian_omr.png`, `adrian_omr_2.png`): Both aligned via `sheet_boundary_fallback` (`reprojection_error_px = 3.40e-14`, $\tau = 0.4675$), decoded `q1=C, q2=E, q3=A, q4=B, q5=B`, and scored `5.0 / 5.0` against `omrchecker_answer_key.csv`.
  - `Udayraj123/OMRChecker` (`upsc_mock` & `sample3_gsm`, `6` mobile-camera photos of 100-question sheets): All `6` aligned via `sheet_boundary_fallback`. Cross-angle consistency measured `0.96` (`angle-1` vs `angle-2`), `0.98` (`angle-1` vs `angle-3`), and `0.98` (`angle-1` vs `sample3_gsm/rgb-100-gsm.jpg`).
  - `Udayraj123/OMRChecker` (`sandeep_1507`, `3` 200-question NEET/JEE scans): Decoded 7-digit `Booklet_No` bubble-IDs accurately on `omr-1.png` (`1201901`, `198` marked) and `omr-2.png` (`1033867`, `177` marked); `omr-3.png` abstained (`decoded_booklet_id = null`, `27` ambiguous) due to an unanchored ~50 px vertical crop shift on the source scan.
  - `suleymancangungor/omr-reader` (`omr_reader_tr`, `10` paired color vs monochrome B/W scans, `20` sheets total, `40` questions x `5` options + `10`-digit student ID bubble grid): Achieved `10 / 10` (`1.0000`) Student ID agreement and `400 / 400` (`1.0000`) question-level agreement across color and B/W scan pairs.

![Confusion Matrices](benchmarks/confusion_matrix.png)

![Fill Score Distributions](benchmarks/fill_score_distribution.png)

### 3.2 Perturbation Stress-Test Breakdown

| Perturbation Group | Sheets | Bubble F1 | Question Accuracy | Code Accuracy | Abstention Rate | Expected Flag Match | Mean Reproj Error (px) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `brightness_shift:+30pct` | 3 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| `brightness_shift:-30pct` | 3 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| `shadow_gradient:dir_0` | 3 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| `shadow_gradient:dir_1` | 2 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| `low_contrast:compressed` | 3 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| `faint_pencil:hb_light` | 4 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| `partial_erasure:25pct_residual` | 4 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| `ink_smudge:margin_smudge` | 3 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| `gaussian_noise:sigma_5` | 2 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| `gaussian_noise:sigma_15` | 2 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| `gaussian_noise:sigma_25` | 2 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| `low_resolution:150dpi` | 3 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| `projective_tilt:mild` | 2 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0118 |
| `rotation:+5deg` / `-5deg` | 4 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0008 |
| `rotation:+10deg` / `-10deg` | 4 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0027 |
| `rotation:+15deg` / `-15deg` | 4 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0025 |
| `corrupted_qr:occluded` | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| `unmapped_code:missing_map` | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| `duplicate_rollno:dup_roll` | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| `multi_mark:multi_4q` | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |

![Stress Degradation Chart](benchmarks/stress_degradation.png)

### 3.3 Latency & Multi-Core Throughput

Measured on a 16-CPU Windows host (`cpu_count = 16`):

| Pipeline Stage (Single-Core, 25 Clean Sheets) | Mean (ms) | P50 (ms) | P95 (ms) | Share of Mean |
|---|---:|---:|---:|---:|
| Ingestion (`load_document`) | 114.59 | 113.34 | 127.63 | 21.4% |
| Alignment (`align_sheet`) | 354.00 | 347.33 | 390.84 | 66.1% |
| Code Mapping (`extract_and_map_code`) | 14.71 | 14.46 | 16.27 | 2.7% |
| Bubble Reading (`read_bubbles`) | 52.31 | 51.52 | 60.33 | 9.8% |
| Evaluation (`evaluate_responses`) | 0.26 | 0.23 | 0.37 | 0.05% |
| **Total per Sheet** | **535.86** | **530.83** | **590.42** | **100.0%** |

Batch throughput scaling across all 100 clean sheets (with `--no-overlays` equivalent `save_overlays=False`):

| Worker Processes | Wall Time (s) | Throughput (sheets / sec) | Speedup vs 1 Worker |
|---:|---:|---:|---:|
| 1 | 52.02 | 1.92 | 1.00x |
| 2 | 39.13 | 2.56 | 1.33x |
| 4 | 31.98 | 3.13 | 1.63x |
| 8 | 30.18 | 3.31 | 1.72x |

![Latency and Throughput Profile](benchmarks/latency_profile.png)

### 3.4 Failure-Mode Autopsy & Engineering Diagnostics

In the final benchmark run (`benchmarks/metrics.json`), `stress_failure_autopsy` is empty (`0` misclassifications and `100%` expected review-flag matching across all `60` stress sheets, with `12 / 60 = 20.0%` abstained intentionally into human audit). However, stress testing surfaced four critical edge-case mechanisms and runtime bottlenecks that directly shaped the final design:

1. **Circle-vs-Square Fiducial Confusion Under Global Search:** When `±5°..±15°` rotations pushed corner fiducials outside tight quadrant boxes, an early global fallback accepted contours with `rect_extent >= 0.72` and filtered by median candidate area. Because 45+ filled circular bubbles have `rect_extent = pi / 4 ~ 0.785`, bubbles outnumbered the 4 square fiducials and hijacked the median filter. Raising `rect_extent >= 0.84`, adding polygon approximation bounds (`4..6` vertices), and anchoring global candidate filtering on the largest consistent square area eliminated this failure mode (`0.0025` px mean error at `±15°`).
2. **Morphological Kernel Scaling on Compact Sheets:** Scaling `bg_kernel_size` linearly with page width produced a `15 x 15` closing kernel on `300 x 400` public sheets, which was smaller than the `25 x 25` filled bubbles and caused hollow dark-bubble centers during illumination division. Enforcing a lower bound `max(39, int(round(0.14 * min(w, h))))` preserved full fill contrast on both compact public sheets and `1654 x 2339` A4 scans.
3. **Otsu Plateau Sensitivity to Isolated Borderline Marks:** On sheets with sharp bimodal separation, adding a single borderline mark shifts the flat Otsu valley edge by one side or the other. Initializing with mean plateau Otsu and running three cluster-median midpoint updates anchored $\tau$ cleanly around `0.45..0.48`.
4. **Throughput Bottleneck & Sub-Linear Scaling:** Morphological closing (`85 x 85` at full `1654 x 2339` resolution, invoked before and after warping) accounts for `66.1%` of single-core latency (`354.0 ms`), while OpenCV's internal thread pool and Windows `spawn` IPC overhead flatten multiprocessing gains past 4 workers (`3.13 -> 3.31 sheets/sec`).

---

## 4. Exact Reproduction Commands

```powershell
# 1. Install dependencies (already satisfied in active Python 3.13 environment)
pip install -r requirements.txt

# 2. Rebuild canonical configurations and clean/stress benchmark sheets (optional; already present)
python main.py generate-data --seed 42

# 3. Evaluate the clean corpus and generate audit overlays + reports
python main.py evaluate --input data/synthetic_benchmark/clean --output outputs/clean_run

# 4. Evaluate a single stressed sheet and inspect review_queue.csv
python main.py evaluate --input data/synthetic_benchmark/stress/stress_0049.png --output outputs/single_stress

# 5. Evaluate the downloaded public OMRChecker sample using its matching template/key
python main.py evaluate --input data/raw_public/adrian/adrian_omr.png --output outputs/public_adrian --template configs/public_template.json --answer-key configs/public_answer_key.json

# 6. Run full benchmark suite (outputs metrics.json and 4 PNG plots)
python main.py benchmark --output benchmarks

# 7. Run complete automated test suite
python -m pytest -v
```
