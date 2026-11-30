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

![Confusion Matrices](benchmarks/confusion_matrix.png)

![Fill Score Distributions](benchmarks/fill_score_distribution.png)

### 3.2 Real-World Public Dataset Evaluation (`31` Sheets Across `5` Datasets)

To evaluate generalization beyond controlled test sheets, the pipeline was tested on `31` real-world scanned and camera-captured OMR sheets collected from `Udayraj123/OMRChecker` and `suleymancangungor/omr-reader` (measured in `benchmarks/metrics.json` and verified in `tests/test_public_datasets.py`). Unlike the controlled benchmark splits, these real sheets exhibit paper curl, non-uniform mobile camera tilt, scan crop drift, and monochrome scanner thresholding, producing genuine ambiguities and failure cases:

#### Real-World Corpus Aggregate Overview

| Dataset | Capture Type | Sheets | Questions / Sheet | Alignment Mode | Key / Consistency / ID Metric | Mean Latency (ms) |
|---|---|---:|---:|---|---|---:|
| `adrian` | Flatbed / cropped photo | 2 | 5 (x5) | `sheet_boundary` | `5.0 / 5.0` (`100.0%`) key score | 48.7 |
| `upsc_mock` | Mobile camera photos (tilted) | 4 | 100 (x4) | `sheet_boundary` | `96.0%` (`angle-1` vs `2`), `98.0%` (`angle-1` vs `3`) | 439.7 |
| `sample3_gsm` | 100-GSM color & 80-GSM xerox | 2 | 100 (x4) | `sheet_boundary` | `98.0%` (`angle-1` vs `100-GSM`), `100.0%` (`key` vs `80-GSM`) | 387.1 |
| `sandeep_1507` | Flatbed scans + 7-digit bubble ID | 3 | 200 (x4) | `resize` | `2 / 3` (`66.7%`) `Booklet_No` decode (`omr-3` shifted) | 523.0 |
| `omr_reader_tr` | Paired Color vs B/W scans + 10-digit ID | 20 | 40 (x5) | `resize` | `100.0%` ID (`10/10`) & `100.0%` bubble/Q (`400/400`) | 896.8 |

![Real-World Public Dataset Summary](benchmarks/public_realworld_summary.png)

![Real-World Fill Score Distributions](benchmarks/public_fill_distributions.png)

#### A. `Udayraj123/OMRChecker` — `adrian` (`2` scans + `2`-page PDF, `5` questions x `5` options)

| File | Alignment Method | Reproj Error (px) | Dynamic $\tau$ | Single / Blank / Ambig | Decoded Responses | Score / Max | Latency (ms) |
|---|---|---:|---:|---|---|---:|---:|
| `adrian_omr.png` | `sheet_boundary_fallback` | `3.40e-14` | `0.4675` | `5 / 0 / 0` | `C, E, A, B, B` | `5.0 / 5.0` | `53.8` |
| `adrian_omr_2.png` | `sheet_boundary_fallback` | `3.40e-14` | `0.4675` | `5 / 0 / 0` | `C, E, A, B, B` | `5.0 / 5.0` | `43.6` |

#### B. `Udayraj123/OMRChecker` — `upsc_mock` & `sample3_gsm` (`6` real mobile-camera & xeroxed 100-question sheets)

| File | Capture Condition | Dynamic $\tau$ | Unmarked Med | Marked Med | Single | Blank | Ambiguous | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `upsc_mock/answer_key.jpg` | Mobile camera photo on dark desk | `0.4640` | `0.1470` | `0.7810` | `76` | `10` | `14` | `466.3` |
| `upsc_mock/angle-1.jpg` | Mobile camera, mild tilt | `0.4170` | `0.1560` | `0.6779` | `68` | `27` | `5` | `452.6` |
| `upsc_mock/angle-2.jpg` | Mobile camera, steep tilt | `0.3541` | `0.0764` | `0.6318` | `67` | `29` | `4` | `420.7` |
| `upsc_mock/angle-3.jpg` | Mobile camera, opposite tilt | `0.3803` | `0.0401` | `0.7205` | `67` | `27` | `6` | `419.1` |
| `sample3_gsm/rgb-100-gsm.jpg` | 100-GSM colored sheet photo | `0.5157` | `0.2448` | `0.7867` | `72` | `26` | `2` | `349.4` |
| `sample3_gsm/grayscale-80-gsm.jpg` | 80-GSM thin xeroxed scan | `0.4663` | `0.1463` | `0.7862` | `76` | `10` | `14` | `424.9` |

- **Cross-Angle & Cross-Paper Consistency:** `angle-1.jpg` vs `angle-2.jpg`: `96.0%` (`96/100`, with `9` total status/selection differences under steep tilt); `angle-1.jpg` vs `angle-3.jpg`: `98.0%` (`98/100`); `angle-1.jpg` vs `sample3_gsm/rgb-100-gsm.jpg`: `98.0%` (`98/100`); `answer_key.jpg` vs `grayscale-80-gsm.jpg`: `100.0%` (`100/100`).
- **Observed Real-World Limitation:** On `upsc_mock/answer_key.jpg` and `grayscale-80-gsm.jpg`, slight non-planar paper curl introduces `3-5` px local warp drift in interior columns, pushing `14` borderline marks into the ambiguity review band rather than emitting silent misclassifications.

#### C. `Udayraj123/OMRChecker` — `sandeep_1507` (`3` 200-question NEET/JEE scans with 7-digit `Booklet_No` bubble-ID)

| File | Decoded `Booklet_No` | Printed ID | Dynamic $\tau$ | Unmarked Med | Marked Med | Single / Blank / Multi / Ambig | Latency (ms) | Outcome |
|---|---|---|---:|---:|---:|---|---:|---|
| `omr-1.png` | `1201901` | `1201901` | `0.4896` | `0.1001` | `0.8791` | `195 / 2 / 1 / 2` | `512.3` | ID matched (`7/7` digits) |
| `omr-2.png` | `1033867` | `1033867` | `0.4849` | `0.0961` | `0.8737` | `167 / 20 / 0 / 13` | `536.8` | ID matched (`7/7` digits) |
| `omr-3.png` | `null` (abstained) | `1573944` | `0.3991` | `0.0767` | `0.7215` | `132 / 41 / 0 / 27` | `519.9` | Failed ID decode (~50 px vertical shift) |

- **Observed Real-World Failure (`omr-3.png`):** `omr-3.png` was scanned with a ~50 px vertical crop shift relative to `omr-1.png`. Because this layout lacks 4 corner square fiducials and `alignment_mode = "resize"` scales globally without local timing-track anchoring, the `Booklet_No` bubble grid drifted off-center and triggered a clean abstention (`null`) alongside `27` ambiguous questions.

#### D. `suleymancangungor/omr-reader` — `omr_reader_tr` (`20` paired color & monochrome B/W scans, `40` questions x `5` options + 10-digit Student ID)

| Pair | Color ID | B/W ID | Color $\tau$ | B/W $\tau$ | Single / Blank / Ambig | Q Agreement | Bubble Agreement | Color / B/W Latency (ms) |
|---:|---|---|---:|---:|---|---:|---:|---|
| 1 | `0244512054` | `0244512054` | `0.5404` | `0.5460` | `24 / 16 / 0` | `100.0%` | `100.0%` | `957.0 / 877.8` |
| 2 | `0244502046` | `0244502046` | `0.5500` | `0.5500` | `24 / 16 / 0` | `100.0%` | `100.0%` | `944.2 / 898.9` |
| 3 | `0244512352` | `0244512352` | `0.5435` | `0.5495` | `24 / 16 / 0` | `100.0%` | `100.0%` | `907.8 / 817.5` |
| 4 | `0244512042` | `0244512042` | `0.5271` | `0.5341` | `24 / 16 / 0` | `100.0%` | `100.0%` | `913.3 / 854.8` |
| 5 | `0244512045` | `0244512045` | `0.5500` | `0.5500` | `24 / 16 / 0` | `100.0%` | `100.0%` | `967.2 / 849.6` |
| 6 | `0244512028` | `0244512028` | `0.5051` | `0.5125` | `24 / 16 / 0` | `100.0%` | `100.0%` | `941.1 / 835.4` |
| 7 | `0244512371` | `0244512371` | `0.4621` | `0.4706` | `24 / 16 / 0` | `100.0%` | `100.0%` | `952.5 / 873.8` |
| 8 | `0244512058` | `0244512058` | `0.5368` | `0.5417` | `24 / 16 / 0` | `100.0%` | `100.0%` | `964.9 / 821.4` |
| 9 | `0244512031` | `0244512031` | `0.5500` | `0.5500` | `24 / 16 / 0` | `100.0%` | `100.0%` | `931.2 / 822.8` |
| 10 | `0244512370` | `0244512370` | `0.5500` | `0.5500` | `24 / 16 / 0` | `100.0%` | `100.0%` | `953.6 / 831.8` |
| **Total / Mean** | **10 / 10** | **10 / 10** | **0.5315** | **0.5354** | **240 / 160 / 0** | **400 / 400 (100%)** | **2,000 / 2,000 (100%)** | **896.8 ms mean** |

- Note that column 1 of the printed Turkish student ID grid uses character labels (`B, G, D, Y, ...` mapped to digits `0..9` in row order), so printed `B244512054` decodes deterministically to numeric `0244512054`.

### 3.3 Perturbation Stress-Test Breakdown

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

### 3.4 Latency & Multi-Core Throughput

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

### 3.5 Failure-Mode Autopsy & Engineering Diagnostics

Real-world testing and controlled stress testing surfaced concrete failure boundaries and calibration mechanisms:

1. **Unanchored Scan Crop Shift (`sandeep_1507/omr-3.png`):** When an OMR form lacks 4 corner square fiducials and is pre-cropped on a flatbed scanner with a ~50 px vertical margin offset (`omr-3.png`), `alignment_mode = "resize"` scales globally without correcting the vertical offset. This caused `Booklet_No` decoding to fail (`null` instead of `1573944`) and produced `27` ambiguous rows. Supporting timing-track or internal anchor-mark registration is the primary next improvement for fiducial-less flatbed scans.
2. **Non-Planar Paper Curl Under Mobile Camera Tilt (`upsc_mock` & `sample3_gsm`):** Planar homography from 4 outer page corners leaves `3-5` px residual distortion near interior bubble columns when thin `80-GSM` paper curls on a desk (`answer_key.jpg`: `14` ambiguous questions; `angle-1` vs `angle-2`: `9` status/selection differences out of `100`). The dynamic ambiguity band `[tau - 0.06, tau + 0.06]` routes these borderline detections to human review instead of emitting silent errors.
3. **Circle-vs-Square Fiducial Confusion Under Global Search:** When `±5°..±15°` rotations pushed corner fiducials outside tight quadrant boxes, an early global fallback accepted contours with `rect_extent >= 0.72` and filtered by median candidate area. Because 45+ filled circular bubbles have `rect_extent = pi / 4 ~ 0.785`, bubbles outnumbered the 4 square fiducials and hijacked the median filter. Raising `rect_extent >= 0.84`, adding polygon approximation bounds (`4..6` vertices), and anchoring global candidate filtering on the largest consistent square area eliminated this failure mode (`0.0025` px mean error at `±15°`).
4. **Morphological Kernel Scaling on Compact Sheets:** Scaling `bg_kernel_size` linearly with page width produced a `15 x 15` closing kernel on `300 x 400` public sheets, which was smaller than the `25 x 25` filled bubbles and caused hollow dark-bubble centers during illumination division. Enforcing a lower bound `max(39, int(round(0.14 * min(w, h))))` preserved full fill contrast on both compact public sheets and `1654 x 2339` A4 scans.
5. **Otsu Plateau Sensitivity & Throughput Bottleneck:** Initializing 1D Otsu across plateau-optimal bins plus 3 cluster-median midpoint updates stabilized $\tau$ against isolated borderline marks. On the runtime side, `85 x 85` morphological closing accounts for `66.1%` of single-core latency (`354.0 ms`), while OpenCV's internal thread pool and Windows `spawn` IPC overhead flatten multiprocessing scaling past 4 workers (`3.13 -> 3.31 sheets/sec`).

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

# 5. Evaluate real-world public OMR datasets
python main.py evaluate --input data/raw_public/adrian/adrian_omr.png --output outputs/public_adrian --template configs/public_template.json --answer-key configs/public_answer_key.json
python main.py evaluate --input data/raw_public/upsc_mock/angle-1.jpg --output outputs/public_upsc --template configs/public_upsc_template.json
python main.py evaluate --input data/raw_public/sandeep_1507/omr-1.png --output outputs/public_sandeep --template configs/public_sandeep_template.json
python main.py evaluate --input data/raw_public/omr_reader_tr/colored_01.jpg --output outputs/public_tr --template configs/public_tr_template.json

# 6. Run real-world public dataset tests specifically
python -m pytest tests/test_public_datasets.py -v

# 7. Run full benchmark suite (outputs metrics.json and 4 PNG plots)
python main.py benchmark --output benchmarks

# 8. Run complete automated test suite (19 tests)
python -m pytest -v
```
