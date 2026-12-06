# Small-Object-Aware Adaptive Frame Sampling for Maritime SAR UAV Videos (Preliminary Study)

[![Status](https://img.shields.io/badge/Status-Preliminary%20Study-blue)](#research-context)
[![Program](https://img.shields.io/badge/T%C3%9CB%C4%B0TAK-2209--A%20(Under%20Evaluation)-orange)](#research-context)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green)](#installation)

Preliminary empirical study and simulation benchmark for **online (causal), risk-aware adaptive frame sampling** in maritime Search-and-Rescue (SAR) UAV video streams under strict compute budgets (1%–2% frame processing rates).

---

## Research Context

Running a deep object detector on every frame of high-resolution (4K, 30 FPS) maritime UAV video is computationally prohibitive on resource-constrained edge platforms. Uniform temporal subsampling reduces inference load, but risks missing persons in open water—especially small targets appearing across limited temporal windows or intermittent visibility conditions.

This repository provides the **preliminary experimental pipeline and simulation benchmark** motivating a risk-aware, strictly causal frame sampler that estimates the probability of missing a person if a frame is skipped using lightweight cues (motion, detection confidence, target scale, UAV altitude/gimbal metadata, and time since the last processed frame) under an exact frame-rate budget constraint.

> **Note:** The full research proposal building on these preliminary findings is currently **under evaluation within the TÜBİTAK 2209-A Undergraduate Research Projects Support Program**.

![Risk-Aware Adaptive Frame Sampling Pipeline](assets/yontem_sema.png)
*Conceptual overview of the proposed causal, risk-aware adaptive frame sampling pipeline with a credit-based budget controller.*

---

## Preliminary Experimental Findings

### Benchmark Setup

- **Dataset:** [SeaDronesSee](https://seadronessee.cs.uni-tuebingen.de/dataset) Multi-Object Tracking (MOT) validation split (Varga et al., WACV 2022).
- **Evaluated Subset:** **15 densely-annotated videos** containing persons — **8,216 frames** (3840×2160, ~30 FPS), **92 unique person tracks** (*swimmer* + *floater* merged as *person*), including **27 small-person tracks** (median bounding-box side $\sqrt{w \cdot h} < 32\text{ px}$). Median person visibility duration is **4.8 s**.
- **Detectors Evaluated:**
  1. Off-the-shelf COCO-pretrained `YOLOv8s` (`imgsz=1280`, person class).
  2. Domain fine-tuned `YOLOv8s` trained on the SeaDronesSee MOT training split (with all evaluation validation videos strictly excluded).
- **Primary Metric:** **Person-level recall** — fraction of unique person tracks detected in at least one processed frame (IoU ≥ 0.30, confidence ≥ 0.25), reported for *all persons* and *small persons* ($< 32\text{ px}$), alongside mean time-to-first-detection (TTFD).
- **Comparison Strategies:**
  - *All Frames (100%):* Detector ceiling when processing every frame.
  - *Greedy Oracle Upper Bound (non-causal):* Future-knowing greedy frame selector indicating the theoretical headroom achievable purely through frame selection at a given budget.
  - *Uniform Sampling:* Fixed-stride sampling averaged across all phase offsets.
  - *Random Sampling:* Uniform random frame selection averaged over 10 seeds.
  - *Simple Confidence-Triggered Adaptive Heuristic (causal):* Online credit-constrained rule that allocates extra nearby frames whenever a weak detection ($0.05 \le c < 0.25$) is observed, evaluated across four preset configurations (`focus_count × focus_step` ∈ `{2×5, 1×15, 2×30, 3×10}`).

### Summary Results (Fine-Tuned YOLOv8s)

All metrics below are directly reproducible from the archived simulation outputs in [`results/`](results/).

| Sampling Method | Frame Budget | All Persons Recall (n = 92) | Small Persons Recall (< 32 px, n = 27) | Mean TTFD (All, s) |
|---|---:|---:|---:|---:|
| **All Frames (Ceiling)** | 100% | **88.0%** | **74.1%** | 0.13 |
| Greedy Oracle Upper Bound *(non-causal)* | 1% | **88.0%** | **74.1%** | 1.22 |
| Uniform Sampling *(phase-averaged)* | 1% | **73.0%** ± 2.4% | **68.3%** ± 3.1% | 1.84 |
| Random Sampling *(10 seeds)* | 1% | 68.7% ± 3.3% | 66.3% ± 3.1% | 2.64 |
| Confidence-Triggered Heuristic *(4 settings)* | 1% | **65.1% – 71.1%** | 63.7% – 67.4% | 1.85 – 2.10 |
| Greedy Oracle Upper Bound *(non-causal)* | 2% | **88.0%** | **74.1%** | 1.22 |
| Uniform Sampling *(phase-averaged)* | 2% | **79.4%** ± 2.8% | **71.0%** ± 1.6% | 1.06 |
| Confidence-Triggered Heuristic *(4 settings)* | 2% | 74.0% – 76.9% | 70.3% – 71.0% | 1.01 – 1.16 |
| Uniform Sampling *(phase-averaged)* | 5% | 83.4% ± 1.6% | 72.2% ± 1.9% | 0.53 |

*With the COCO-pretrained detector (no domain fine-tuning), the all-frames ceiling is 45.7% (14.8% for small persons), dropping to 20.2% under 1% uniform sampling vs. 42.4% for the 1% greedy oracle.*

![Preliminary Budget vs. Person-Level Recall Comparison](assets/on_deney_karsilastirma.png)
*Budget vs. person-level recall across pretrained (top) and fine-tuned (bottom) detectors for all persons (left) and small persons < 32 px (right).*

### Key Takeaways & Methodological Notes

1. **Significant Headroom at Ultra-Low Budgets (1%–2%):** With a fine-tuned detector, uniform sampling approaches the 88.0% ceiling at 5% budget (83.4%, gap = 4.6 pp), whereas at **1% budget** a **15.0 percentage-point gap** remains (73.0% vs. 88.0%). This motivates targeting severe compute budgets (1%–2%, i.e., < 1 FPS on 30 FPS streams).
2. **Insufficiency of Single-Signal Confidence Heuristics:** Across all four preset parameterizations at 1% budget, the simple confidence-triggered rule scored **65.1%–71.1%**, consistently trailing uniform sampling (**73.0%**). Spending scarce frame credits on noisy low-confidence triggers delays subsequent coverage, motivating multi-cue learned risk scoring.
3. **Verified Budget & Causality Enforcement:** The credit-based online sampler is verified via **5,000 randomized automated test cases** (`tests/test_sampler.py`), confirming strict frame-budget compliance and zero future-frame leakage.
4. **Scope & Limitations (Preliminary Study):** In SeaDronesSee MOT, the official `train` and `val` splits include consecutive clips from overlapping flights, so fine-tuned recall should be interpreted as an optimistic preliminary estimate. The planned full study will enforce strict **flight-disjoint** train/dev/test splits, include end-to-end runtime profiling (detector + sampler overhead), and evaluate cross-dataset generalization.

---

## Repository Structure

```text
maritime-uav-adaptive-sampling/
├── assets/
│   ├── on_deney_karsilastirma.png    # 2x2 preliminary budget-recall benchmark plot
│   └── yontem_sema.png               # Proposed causal risk-aware sampling pipeline diagram
├── results/
│   ├── sonuclar_hazir/               # Pretrained YOLOv8s simulation CSV (focus=2, step=5)
│   ├── sonuclar_hazir_odak1_15/      # Pretrained YOLOv8s simulation CSV (focus=1, step=15)
│   ├── sonuclar_hazir_odak2_30/      # Pretrained YOLOv8s simulation CSV (focus=2, step=30)
│   ├── sonuclar_hazir_odak3_10/      # Pretrained YOLOv8s simulation CSV (focus=3, step=10)
│   ├── sonuclar_ince/                # Fine-tuned YOLOv8s simulation CSV (focus=2, step=5)
│   ├── sonuclar_ince_odak1_15/       # Fine-tuned YOLOv8s simulation CSV (focus=1, step=15)
│   ├── sonuclar_ince_odak2_30/       # Fine-tuned YOLOv8s simulation CSV (focus=2, step=30)
│   └── sonuclar_ince_odak3_10/       # Fine-tuned YOLOv8s simulation CSV (focus=3, step=10)
├── tests/
│   └── test_sampler.py               # 5,000 randomized budget & causality verification tests
├── data.yaml                         # Relative-path YOLO dataset config for fine-tuning
├── karsilastirma_grafik.py           # Generates the 2x2 comparison figure from CSV outputs
├── make_fig.py                       # Generates the methodology pipeline diagram
├── on_deney.py                       # Core CLI: inspect, YOLO export, detect, simulate
├── requirements.txt                  # Python dependencies
└── .gitignore                        # Excludes datasets, weights, caches, and local docs
```

---

## Installation

Python 3.10+ is recommended. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# Optional (recommended for GPU): install CUDA-enabled PyTorch first from https://pytorch.org/
pip install -r requirements.txt
```

Verify GPU availability (optional; simulation and unit tests run on CPU):

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

---

## Reproducing Results

### 1. Run Budget & Causality Verification Tests (No Dataset Required)

Verify strict budget adherence and online causality across 5,000 randomized synthetic sequences:

```bash
python -m unittest discover -s tests -v
```

### 2. Regenerate Figures from Archived Preliminary Results (No Dataset Required)

```bash
python karsilastirma_grafik.py \
  results/sonuclar_hazir/sonuclar.csv \
  results/sonuclar_ince/sonuclar.csv \
  assets/on_deney_karsilastirma.png

python make_fig.py assets/yontem_sema.png
```

### 3. Full Pipeline on SeaDronesSee MOT

Download the **SeaDronesSee Multi-Object Tracking** dataset images and COCO-format annotation JSONs (`instances_train_objects_in_water.json`, `instances_val_objects_in_water.json`) from the [official SeaDronesSee website](https://seadronessee.cs.uni-tuebingen.de/dataset).

#### Step A: Inspect Annotations & Label Density

```bash
python on_deney.py inceleme --etiket path/to/instances_val_objects_in_water.json
```

#### Step B: (Optional) Convert Training Split to YOLO Format & Fine-Tune

```bash
# Export training and validation subsets (never include evaluation videos in training)
python on_deney.py yolo_cevir \
  --etiket path/to/instances_train_objects_in_water.json \
  --resimler path/to/images/train \
  --cikti yolo_train \
  --adim 10

python on_deney.py yolo_cevir \
  --etiket path/to/instances_train_objects_in_water.json \
  --resimler path/to/images/train \
  --cikti yolo_dogrulama \
  --videolar 7 16 \
  --adim 10

# Fine-tune YOLOv8s (adjust batch size to available VRAM)
yolo detect train data=data.yaml model=yolov8s.pt imgsz=1280 epochs=20 batch=4
```

#### Step C: Cache Per-Frame Detections

Run the detector once over all frames of the evaluation videos (supports resuming if interrupted):

```bash
python on_deney.py tespit \
  --etiket path/to/instances_val_objects_in_water.json \
  --resimler path/to/images/val \
  --agirlik path/to/best.pt \
  --siniflar 0 \
  --imgsz 1280 \
  --guven 0.05 \
  --cikti tespitler_ince.jsonl
```

#### Step D: Simulate Sampling Strategies Across Budgets

```bash
python on_deney.py simulasyon \
  --etiket path/to/instances_val_objects_in_water.json \
  --tespitler tespitler_ince.jsonl \
  --butceler 0.01,0.02,0.05,0.1,0.2 \
  --iou 0.3 \
  --guven 0.25 \
  --kucuk-esik 32 \
  --zayif-alt 0.05 \
  --odak-say 2 \
  --odak-adim 5 \
  --cikti sonuclar_ince
```

---

## Dataset Citation

If you use the SeaDronesSee dataset, please cite the original benchmark paper:

```bibtex
@inproceedings{varga2022seadronessee,
  title     = {SeaDronesSee: A Maritime Benchmark for Detecting Humans in Open Water},
  author    = {Varga, Leon Amadeus and Kiefer, Benjamin and Messmer, Martin and Zell, Andreas},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  pages     = {2270--2280},
  year      = {2022}
}
```
