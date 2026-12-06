<div align="center">

# 🇹🇳 Tunisian ANPR — Hybrid Computer Vision & Bilingual Arabic/Latin Pipeline

**Reconnaissance Automatique des Plaques d'Immatriculation Tunisiennes (ANPR)**  
*Architecture 1 (Roboflow Cloud Workflows + Google Vision OCR) vs. Architecture 2 (Offline SOTA Python Pipeline)*

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](./arch2_pipeline)
[![YOLOv11](https://img.shields.io/badge/YOLOv11-Ultralytics-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)](./arch2_pipeline/stage2_vehicle_detector.py)
[![PaddleOCR](https://img.shields.io/badge/OCR-PP--OCRv5%20Arabic%2FLatin-059669?style=for-the-badge)](./arch2_pipeline/stage5_ocr_validator.py)
[![FastAPI](https://img.shields.io/badge/Web%20UI-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](./web_app/server.py)
[![Tests](https://img.shields.io/badge/Pytest-14%2F14%20Passed-16A34A?style=for-the-badge&logo=pytest&logoColor=white)](./tests/test_arch2_pipeline.py)

---

**Université de Sfax — Faculté des Sciences de Sfax (FSS)** · **Filière I3 Data Engineering**  
**Auteurs :** **Med Salim Gharsellaoui** & **Nour Abed** · **Encadrante :** **Mme Sahar Dammak**

[📄 Rapport Arch 1 (PDF)](./docs/pdf/Rapport_Architecture_1.pdf) · [🔗 Live Roboflow Workflow (Arch 1)](https://app.roboflow.com/workflows/embed/eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ3b3JrZmxvd0lkIjoiMXh4TmJJYVZWdlFCdGVicWZSWUMiLCJ3b3Jrc3BhY2VJZCI6Ik5YRThXTkdiZzRVZ3c4R1Nlb2ZkbWV1Q2ZxMDMiLCJ1c2VySWQiOiJOWEU4V05HYmc0VWd3OEdTZW9mZG1ldUNmcTAzIiwiaWF0IjoxNzk2NTMxODExfQ.gfCtSduZb-3Var0DuoPblxFVkLMb3hnkhtS-pxMjd8Q) · [📄 Rapport Arch 2 (PDF)](./docs/pdf/Rapport_Architecture_2.pdf) · [📊 Rapport Comparatif (PDF)](./docs/pdf/Rapport_Comparaison_Architecture_1_vs_2.pdf) · [🌐 Dashboard Comparatif HTML](./docs/Comparaison_Architecture_1_vs_2.html)

</div>

---

## 📋 Table of Contents

- [1. Project Overview](#-1-project-overview)
- [2. Visual Output Preview (Arabic BiDi Rendering)](#-2-visual-output-preview-arabic-bidi-rendering)
- [3. Compared Architectures](#-3-compared-architectures)
- [4. State-of-the-Art Computer Vision Enhancements](#-4-state-of-the-art-computer-vision-enhancements)
- [5. Measured Benchmark Results](#-5-measured-benchmark-results)
- [6. Repository Structure & File Links](#-6-repository-structure--file-links)
- [7. Quick Start (Installation, Tests & Web UI)](#-7-quick-start-installation-tests--web-ui)
- [8. Academic Reports & References](#-8-academic-reports--references)

---

## 🎯 1. Project Overview

Tunisian license plates combine **bidirectional Arabic tokens** (`تونس`, `ن ت`) and **Western/Eastern numeric groups** on high-contrast **white-on-black** backgrounds (as well as light-background series such as `RS` / Diplomatic / neighbor Libyan or European plates). Real-world traffic and car-meet footage introduces severe **shadows, headlight glare, oblique perspectives, motion blur, small distant targets, and inter-vehicle overlap duplicates**.

This repository implements, audits, and benchmarks **two complete end-to-end ANPR architectures** evaluated fairly under a **shared Tunisian syntactic validator** supporting 4 official formats:

| Format | Grammar Pattern | Example Output |
| :--- | :--- | :--- |
| **Série Normale** | `1–3 digits` + (`تونس` \| `TUNISIE` \| `TN`) + `1–4 digits` | `231 تونس 989` |
| **Régime Suspensif** | `RS` + `5–6 digits` | `RS 12340` |
| **Étatique** | `2 digits` + (`-` \| `/`) + `4–5 digits` | `12/3456` |
| **Série NT (Transit / Temporaire)** | `4–6 digits` + `ن ت` *(or reversed)* | `264716 ن ت` |

---

## 🖼️ 2. Visual Output Preview (Arabic BiDi Rendering)

Unlike OpenCV `cv2.putText` (which renders Arabic glyphs as `????`), Architecture 2 includes a dedicated **Pillow + `arabic_reshaper` + `python-bidi`** renderer (`_to_visual_text` in [`pipeline_runner.py`](./arch2_pipeline/pipeline_runner.py)) that reshapes Arabic segments in isolation while preserving exact left-to-right numeric order:

<div align="center">
<table>
  <tr>
    <td align="center">
      <img src="./outputs/preview_unicode_108s.jpg" width="420" alt="Preview 108s"/>
      <br/><sub><b>Série Normale :</b> <code>ID1 [Série Normale]: 80 تونس 2936</code></sub>
    </td>
    <td align="center">
      <img src="./outputs/preview_unicode_115s.jpg" width="420" alt="Preview 115s"/>
      <br/><sub><b>Série NT :</b> <code>ID1 [Série NT]: 267015 ن ت</code></sub>
    </td>
  </tr>
</table>
</div>

---

## 🏗️ 3. Compared Architectures

```mermaid
flowchart LR
    subgraph A1["Architecture 1 — Roboflow Cloud Workflows (13 Blocks)"]
        A1_IN["Raw Frame"] --> A1_V["coco/50 (>=0.40)"]
        A1_V --> A1_C["+10% Pad & Crop"]
        A1_C --> A1_P["lpr-rxg4e/4 (>=0.45)"]
        A1_P --> A1_OCR["Google Vision OCR (ar, en)"]
        A1_OCR --> A1_VAL["Validate_Plate (Python)"]
    end

    subgraph A2["Architecture 2 — Offline SOTA Python Pipeline (5 Stages + Tracking)"]
        A2_S1["1. Zero-DCE++ / Retinex / Glare / CLAHE"] --> A2_S2["2. YOLOv11n + SAHI 2x2"]
        A2_S2 --> A2_S3["3. Local Plate Weights + Bumper Sub-ROI + IoU/IoMin NMS"]
        A2_S3 --> A2_S4["4. 4-Pt Homography + Top-Hat/Polarity + Wiener + ECC MFSR"]
        A2_S4 --> A2_S5["5. PP-OCRv5_server + ar5/ar3 + MVCP + ByteTrack/Kalman"]
    end
```

### Architecture 1 — Roboflow Cloud Workflows
- **Interactive Workflow Diagram (Roboflow):** [Open Live Architecture 1 Workflow](https://app.roboflow.com/workflows/embed/eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ3b3JrZmxvd0lkIjoiMXh4TmJJYVZWdlFCdGVicWZSWUMiLCJ3b3Jrc3BhY2VJZCI6Ik5YRThXTkdiZzRVZ3c4R1Nlb2ZkbWV1Q2ZxMDMiLCJ1c2VySWQiOiJOWEU4V05HYmc0VWd3OEdTZW9mZG1ldUNmcTAzIiwiaWF0IjoxNzk2NTMxODExfQ.gfCtSduZb-3Var0DuoPblxFVkLMb3hnkhtS-pxMjd8Q)
- **Directory:** [`arch1_roboflow/`](./arch1_roboflow) (WebRTC runner [`run_roboflow_video.py`](./arch1_roboflow/run_roboflow_video.py) + interactive frame report [`arch1_roboflow/web_report/index.html`](./arch1_roboflow/web_report/index.html))
- **Strengths:** Fast prototyping, strong out-of-the-box Arabic recognition via `google_vision_ocr@v1`, clean `13 JsonField` diagnostic contract.
- **Documented Audit Findings:** Overlap duplicates due to `overlap_filtering_strategy: "none"` on adjacent `+10%` padded vehicles, external Cloud/credit dependency (`cycleCreditCap: 10`), no image restoration stage, and `StreamError` risk on empty frames.

### Architecture 2 — Offline Modular SOTA Pipeline
- **Directory:** [`arch2_pipeline/`](./arch2_pipeline) + FastAPI Web UI [`web_app/`](./web_app)
- **Core Highlights:** 100% offline, unlimited free execution, pre-OCR duplicate elimination (`IoU` + `IoMin`), empty-scene safe fallback (`0` crashes across all tested frames), and modern CV restoration & video tracking techniques.

---

## 🔬 4. State-of-the-Art Computer Vision Enhancements

Full French technical documentation is available in [`docs/Documentation_Ameliorations_Architecture_2.md`](./docs/Documentation_Ameliorations_Architecture_2.md) and [`docs/pdf/Rapport_Architecture_2.pdf`](./docs/pdf/Rapport_Architecture_2.pdf).

| Stage | Technique & Model | Purpose & Impact | Source File |
| :---: | :--- | :--- | :--- |
| **1** | **Zero-DCE++ Curve + Half-Res MSR Retinex + Glare Roll-off + LAB CLAHE** | Enhances dark bumpers & shadow-heavy daylight frames without overexposing highlights | [`stage1_enhancer.py`](./arch2_pipeline/stage1_enhancer.py) |
| **2** | **`yolo11n.pt` + Overlap SAHI (`2×2` tiling)** | Boosted vehicle recall on 41 key frames from `152` $\to$ **`197`** (`+29.6%`) | [`stage2_vehicle_detector.py`](./arch2_pipeline/stage2_vehicle_detector.py) |
| **3** | **Tunisian YOLO Weights + Bumper Sub-ROI + IoU/IoMin Pre-OCR NMS** | Eliminates nested/overlapping plate boxes before OCR (`44` duplicates suppressed on 41 frames) | [`stage3_plate_detector.py`](./arch2_pipeline/stage3_plate_detector.py) |
| **4** | **4-Corner Homography ($\ge 52\%$ area) + Auto-Polarity Top-Hat/Black-Hat + Wiener Deblur + ECC MFSR** | Converts white-on-black Tunisian plates to OCR-friendly dark-on-light and aligns multi-frame crops sub-pixelically | [`stage4_rectifier.py`](./arch2_pipeline/stage4_rectifier.py) |
| **5** | **`PP-OCRv5_server_rec` + `arabic_PP-OCRv5/v3` Ensemble + Gap Strip Reader + MVCP Voting** | Recovers faded central `تونس` tokens, guards against RTL digit swaps, and aggregates votes character-by-character | [`stage5_ocr_validator.py`](./arch2_pipeline/stage5_ocr_validator.py) |
| **Video** | **2-Pass ByteTrack + 8-State Kalman Filter + Sharpness-Driven OCR + Pillow BiDi** | Reduces OCR calls by **`-79.7%`** on 1,800 frames while locking crisp Arabic overlays | [`pipeline_runner.py`](./arch2_pipeline/pipeline_runner.py) |

---

## 📊 5. Measured Benchmark Results

### A. 41-Frame Keyframe Benchmark ([`outputs/comparison_41_frames.json`](./outputs/comparison_41_frames.json))

| Metric (41 Keyframes) | Architecture 1 (Roboflow) | Arch 2 (Baseline) | **Arch 2 (Upgraded SOTA)** |
| :--- | :---: | :---: | :---: |
| **Vehicles Detected** | `207` | `152` | **`197`** (`+29.6%` vs Base) |
| **Plates Retained Pre-OCR** | `59` *(includes duplicates)* | `32` | **`37`** |
| **Duplicates / Sub-boxes Suppressed Pre-OCR** | `0` | `26` | **`44`** (`+69.2%`) |
| **Strict Tunisian Syntax Matches** | — | `2` | **`7`** (**`× 3.5`**) |
| **Warm CPU Latency** | Cloud API | `574.46 ms` | `3,971.74 ms` *(with SAHI 2×2 + Server OCR)* |

**Validated Tunisian Plates on the 41 Frames:** `23 تونس 989`, `264716 ن ت`, `143 تونس 2555`, `91 تونس 5555`, `80 تونس 2936`, `267015 ن ت`, `211173 ن ت` *(plus clean Latin reads: `CT630HC`, `HH.NZ269`, `00044-120 07`, `BFY-543-HN`)*.

### B. Continuous 60s Video Processing (`1,800` frames @ `30 FPS`)

| Run Segment | Frames | Vehicles | Plates | Suppressed Pre-OCR | OCR Calls | Tracks | Summary File |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Arch 1 (`0:00–1:00`)** | `1,800` | — | — | `0` *(overlap observed)* | Every detection | Stateless | [`anpr_results.json`](./arch1_roboflow/web_report/anpr_results.json) |
| **Arch 2 SOTA Min 1 (`0:00–1:00`)** | `1,800` | `7,851` | `1,455` | `288` | **`296`** (`-79.7%`, `51` MFSR) | `80` | [`arch2_minute1_summary.json`](./outputs/arch2_minute1_summary.json) |
| **Arch 2 Min 2 (`1:00–2:00`)** | `1,800` | `4,651` | `1,330` | `393` | **`301`** (`-77.4%`) | `44` | [`arch2_minute2_summary.json`](./outputs/arch2_minute2_summary.json) |

---

## 📁 6. Repository Structure & File Links

```text
anpr-tunisia-hybrid-vision/
├── arch1_roboflow/                      # Architecture 1: Roboflow Workflows + Google Vision
│   ├── run_roboflow_video.py            # WebRTC / HTTP streaming runner (ROBOFLOW_API_KEY env)
│   └── web_report/                      # Interactive dashboard, 41 extracted frames & plate crops
├── arch2_pipeline/                      # Architecture 2: Modular 5-stage offline ANPR package
│   ├── config.py                        # Hyperparameters & SOTA toggles
│   ├── stage1_enhancer.py               # Zero-DCE++, Retinex MSR, Glare & CLAHE
│   ├── stage2_vehicle_detector.py       # YOLOv11n + SAHI 2x2 tiling
│   ├── stage3_plate_detector.py         # Tunisian plate ROI + Bumper zoom + IoU/IoMin NMS
│   ├── stage4_rectifier.py              # 4-pt Homography, Top-Hat/Polarity, Wiener & ECC MFSR
│   ├── stage5_ocr_validator.py          # PP-OCRv5 Server + Arabic v5/v3 + MVCP + Tunisian Regex
│   └── pipeline_runner.py               # Single-image & Video ByteTrack/Kalman orchestrator
├── evaluation/                          # Reproducible benchmark & video evaluation scripts
│   ├── compare_41_frames.py             # Direct Arch 1 vs Arch 2 comparison on 41 keyframes
│   ├── benchmark_video_60s.py           # Continuous video evaluation helper
│   ├── run_minute1_arch2.py             # Minute 1 (0:00-1:00) runner
│   └── run_minute2_arch2.py             # Minute 2 (1:00-2:00) runner
├── web_app/                             # FastAPI Web UI for interactive image/video testing
│   ├── server.py                        # REST API endpoints (/api/v1/anpr/analyze-image)
│   └── static/index.html                # Web frontend dashboard
├── tests/
│   └── test_arch2_pipeline.py           # 14 offline unit tests (all stages + Kalman + MVCP)
├── models/                              # Local YOLO weights (< 7 MB each)
│   ├── yolo11n.pt                       # Ultralytics YOLOv11n vehicle detector
│   └── last-weights-licence-plate-detection.pt  # Local Tunisian plate detector weights
├── data/
│   ├── sample_images/tn_1948952.jpg     # Sample Tunisian plate image
│   └── videos/                          # Ignored via .gitignore (> 60 MB source video)
├── notebooks/
│   └── Architecture_2_Tunisian_ANPR.ipynb  # Architecture 2 notebook
├── outputs/                             # Verified JSON summaries & Arabic BiDi JPG previews
├── docs/                                # Academic deliverables & presentations
│   ├── Projet.pdf                       # Project specification
│   ├── Documentation_Ameliorations_Architecture_2.md  # SOTA enhancement documentation (FR)
│   ├── Comparaison_Architecture_1_vs_2.html           # Interactive HTML comparison
│   ├── latex/                           # LaTeX sources (.tex) for all 3 reports
│   └── pdf/                             # Compiled academic PDF reports (FR)
├── requirements.txt                     # Python dependencies
└── README.md
```

---

## ⚡ 7. Quick Start (Installation, Tests & Web UI)

### Prerequisites & Installation
```bash
git clone https://github.com/MedSalimGh/anpr-tunisia-hybrid-vision.git
cd anpr-tunisia-hybrid-vision

python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### Run Unit Tests (No Network Required)
```bash
pytest -v tests/test_arch2_pipeline.py
# Expected: 14 passed
```

### Launch the FastAPI Web UI
```bash
uvicorn web_app.server:app --reload --port 8000
# Open http://127.0.0.1:8000
```

### Run the 41-Frame Benchmark
```bash
python evaluation/compare_41_frames.py
```

> **Note on Video Files & Local Archive:** Large `.mp4` videos (`> 60–108 MB`) and superseded drafts (`_archive_a_supprimer/`) are excluded via [`.gitignore`](./.gitignore) to keep the repository lightweight. Place your source `.mp4` inside `data/videos/` before running [`run_minute1_arch2.py`](./evaluation/run_minute1_arch2.py) or [`run_minute2_arch2.py`](./evaluation/run_minute2_arch2.py).

---

## 📚 8. Academic Reports & References

- **Full French Technical Reports (LaTeX + PDF):**
  - [`docs/pdf/Rapport_Architecture_1.pdf`](./docs/pdf/Rapport_Architecture_1.pdf) ([source `.tex`](./docs/latex/Rapport_Architecture_1.tex))
  - [`docs/pdf/Rapport_Architecture_2.pdf`](./docs/pdf/Rapport_Architecture_2.pdf) ([source `.tex`](./docs/latex/Rapport_Architecture_2.tex))
  - [`docs/pdf/Rapport_Comparaison_Architecture_1_vs_2.pdf`](./docs/pdf/Rapport_Comparaison_Architecture_1_vs_2.pdf) ([source `.tex`](./docs/latex/Rapport_Comparaison_Architecture_1_vs_2.tex))
  - [`docs/Projet.pdf`](./docs/Projet.pdf) — Original project specification
- **Core Scientific References:**
  - Li et al., *Zero-DCE++: Learning to Enhance Low-Light Image via Zero-Reference Deep Curve Estimation*, IEEE TPAMI 2021 (`DOI: 10.1109/TPAMI.2021.3063604`)
  - Jobson et al., *A Multiscale Retinex for Bridging the Gap Between Color Images and the Human Observation of Scenes*, IEEE TIP 1997
  - Zuiderveld, *Contrast Limited Adaptive Histogram Equalization (CLAHE)*, Graphics Gems IV, 1994
  - Akyon et al., *SAHI: Slicing Aided Hyper Inference*, IEEE ICIP 2022 (`arXiv:2202.06934`)
  - Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022 (`arXiv:2110.06864`)
  - Cui et al., *PaddleOCR 3.0 Technical Report (PP-OCRv5)*, 2025 (`arXiv:2507.05595`)
  - Nascimento, Laroca, Menotti et al., *UFPR-SR-Plates (MFSR & MVCP)*, 2025 (`arXiv:2505.06393`)

---

<div align="center">

<sub>Université de Sfax — FSS · I3 Data Engineering · Med Salim Gharsellaoui & Nour Abed</sub>

<details>
<summary>📌 Project Credits</summary>
<br/>

**Architecture & Engineering by Med Salim Gharsellaoui**  
*In proud collaboration with LOML ❤️*

</details>

</div>
