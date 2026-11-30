# Modular Optical Mark Recognition (OMR) & Candidate Evaluation System

A modular, deterministic Python pipeline for Optical Mark Recognition (OMR) evaluation, geometric rectification, embedded sheet-code roll-number mapping, adaptive bubble classification, audit overlay rendering, and empirical stress-test benchmarking.

---

## Directory Layout

```text
OMR/
├── .gitignore
├── README.md
├── REPORT.md                         # System assumptions, algorithm details, and benchmark analysis
├── requirements.txt
├── main.py                           # Typer CLI: evaluate, benchmark, generate-data
├── configs/
│   ├── template.json                 # Canonical 200-DPI 50-question A4 OMR template
│   ├── answer_key.json               # Multi-set answer key and marking weights
│   ├── code_to_rollno.csv            # sheet_code -> rollno, candidate_name, paper_set
│   ├── public_template.json          # Template aligned to Udayraj123/OMRChecker Adrian sample
│   ├── public_answer_key.json        # Answer key for the public Adrian sample
│   ├── public_upsc_template.json     # Template for UPSC-mock camera-angle & 80-GSM scans
│   ├── public_sample3_colored_template.json # Template for 100-GSM colored mobile-camera sheet
│   ├── public_sandeep_template.json  # Template for 200-question NEET/JEE scans with Booklet_No ID
│   └── public_tr_template.json       # Template for 40-question color/BW Turkish exam scans
├── data/
│   ├── raw_public/                   # Real-world public OMR images, PDF, and reference configs
│   ├── synthetic_benchmark/          # Clean (100) and stress-test (60) OMR sheets
│   └── ground_truth.csv              # Ground-truth responses, codes, roll numbers, and scores
├── src/
│   ├── __init__.py
│   ├── config.py                     # Environment-variable-backed settings and logging
│   ├── schemas.py                    # Pydantic v2 models for templates, keys, and outputs
│   ├── ingestion.py                  # Image and PDF (pypdfium2) page loader and normalizer
│   ├── alignment.py                  # Illumination norm, fiducial/border detection, homography warp
│   ├── code_mapper.py                # QR/barcode cascade + bubble-ID decoder -> rollno lookup
│   ├── bubble_reader.py              # Inner-core fill scoring and dynamic bimodal thresholding
│   ├── evaluator.py                  # Multi-set grading engine and batch duplicate detection
│   ├── auditor.py                    # Audit overlay renderer and CSV/JSON exporters
│   └── pipeline.py                   # Single-sheet and multiprocessing batch orchestrator
├── scripts/
│   └── generate_benchmark_data.py    # Deterministic configs and clean/stress benchmark builder
├── benchmarks/
│   ├── run_benchmarks.py             # Accuracy, F1, FPR/FNR, latency, throughput, and plotting
│   ├── metrics.json                  # Measured benchmark and real-world public metrics
│   ├── confusion_matrix.png
│   ├── stress_degradation.png
│   ├── fill_score_distribution.png
│   ├── latency_profile.png
│   ├── public_realworld_summary.png  # Real-world status breakdown and consistency/ID rates
│   └── public_fill_distributions.png # Real-world composite fill score distributions
└── tests/
    ├── test_data_contracts.py
    ├── test_alignment.py
    ├── test_code_mapper.py
    ├── test_bubble_reader.py
    ├── test_end_to_end.py
    └── test_public_datasets.py
```

---

## Setup & Configuration

1. Install Python dependencies (Python 3.11+):
   ```powershell
   pip install -r requirements.txt
   ```
   - PDF ingestion uses `pypdfium2` (no external `poppler` installation required).
   - QR decoding uses `cv2.QRCodeDetector` with optional `pyzbar` acceleration when `libzbar` is installed.

2. Optional environment variables (via `.env` or shell environment):
   - `OMR_TEMPLATE_PATH` (default: `configs/template.json`)
   - `OMR_ANSWER_KEY_PATH` (default: `configs/answer_key.json`)
   - `OMR_CODE_MAP_PATH` (default: `configs/code_to_rollno.csv`)
   - `OMR_OUTPUT_DIR` (default: `outputs`)
   - `OMR_TARGET_DPI` (default: `200`)
   - `OMR_BG_KERNEL_SIZE` (default: `85`)
   - `OMR_BUBBLE_CORE_RATIO` (default: `0.70`)
   - `OMR_THRESHOLD_MIN` / `OMR_THRESHOLD_MAX` (defaults: `0.25` / `0.55`)
   - `OMR_AMBIGUITY_DELTA` (default: `0.06`)
   - `OMR_MAX_WORKERS` (default: `0`, auto-detected)

---

## CLI Usage

- **Batch evaluation on clean corpus:**
  ```powershell
  python main.py evaluate --input data/synthetic_benchmark/clean --output outputs/clean_run
  ```
- **Single-sheet evaluation:**
  ```powershell
  python main.py evaluate --input data/synthetic_benchmark/stress/stress_0049.png --output outputs/single_stress
  ```
- **Public sample evaluation (real-world datasets):**
  ```powershell
  python main.py evaluate --input data/raw_public/adrian/adrian_omr.png --output outputs/public_adrian --template configs/public_template.json --answer-key configs/public_answer_key.json
  python main.py evaluate --input data/raw_public/upsc_mock/angle-1.jpg --output outputs/public_upsc --template configs/public_upsc_template.json
  python main.py evaluate --input data/raw_public/sandeep_1507/omr-1.png --output outputs/public_sandeep --template configs/public_sandeep_template.json
  python main.py evaluate --input data/raw_public/omr_reader_tr/colored_01.jpg --output outputs/public_tr --template configs/public_tr_template.json
  ```
- **Run full benchmark suite and generate diagnostic charts:**
  ```powershell
  python main.py benchmark --output benchmarks
  ```
- **Rebuild benchmark datasets and configs:**
  ```powershell
  python main.py generate-data --seed 42
  ```

---

## Real-World Public Datasets Included (`data/raw_public/`)

| Dataset | Source | Sheets | Questions | Measured Metrics & Observed Real-World Issues |
|---|---|---:|---:|---|
| `adrian` | `Udayraj123/OMRChecker` | 2 + PDF | 5 (x5) | `5.0 / 5.0` (`100%`) key score via `sheet_boundary_fallback`; `48.7 ms` mean latency |
| `upsc_mock` | `Udayraj123/OMRChecker` | 4 | 100 (x4) | Tilted mobile-camera photos; `96.0%` (`angle-1` vs `2`) & `98.0%` (`angle-1` vs `3`) agreement; `4`–`14` ambiguous marks from paper curl |
| `sample3_gsm` | `Udayraj123/OMRChecker` | 2 | 100 (x4) | 100-GSM color photo (`98.0%` agreement with `angle-1`) & 80-GSM xerox (`100.0%` agreement with `answer_key.jpg`, `14` ambiguous) |
| `sandeep_1507` | `Udayraj123/OMRChecker` | 3 | 200 (x4) | Decoded `Booklet_No` on `omr-1` (`1201901`) & `omr-2` (`1033867`); **abstained on shifted `omr-3`** (`null`, `27` ambiguous due to ~50 px scan shift) |
| `omr_reader_tr` | `suleymancangungor/omr-reader` | 20 | 40 (x5) | `10` color vs B/W scan pairs; `10/10` (`100%`) Student ID & `400/400` (`100%`) question (`2,000/2,000` bubble) agreement; `896.8 ms` mean |

Diagnostic plots generated in [benchmarks/](file:///d:/Github/OMR/benchmarks):
- [public_realworld_summary.png](file:///d:/Github/OMR/benchmarks/public_realworld_summary.png)
- [public_fill_distributions.png](file:///d:/Github/OMR/benchmarks/public_fill_distributions.png)

Each evaluation run exports:
- `results.csv` and `results.json` (per-sheet scores, thresholds, alignment diagnostics, and question breakdowns)
- `review_queue.csv` (flagged sheets with machine-readable flags such as `UNREADABLE_CODE`, `UNMAPPED_CODE`, `DUPLICATE_ROLLNO`, `MULTI_MARK_DETECTED`, `AMBIGUOUS_MARKS`)
- `audit_overlays/<sheet_id>.png` (color-coded visual verification overlays)

---

## Testing

Run the full test suite (all `19` unit, integration, and real-world public dataset tests):
```powershell
python -m pytest -v
```

Run only the real-world public dataset verification tests:
```powershell
python -m pytest tests/test_public_datasets.py -v
```

For full algorithm details and empirical benchmark results, see [REPORT.md](REPORT.md).
