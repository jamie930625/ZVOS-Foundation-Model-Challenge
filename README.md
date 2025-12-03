[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/YIWZWoQd)
# 2025 DLCV Final Project: Challenge 2 - Layer Decomposition

**Collaboration with PicCollage**

**Slides:** https://docs.google.com/presentation/d/1wbZBPT7-C7j0wt5RqpNxZMWoqZKYw1fdizRz9hojfeQ/edit?usp=sharing

This repository contains the official evaluation framework and dataset utilities for Challenge 2 of the 2025 Deep Learning for Computer Vision (DLCV) final project.

## 📌 Task Overview

The goal of this challenge is **Layer Decomposition**. Given a single flattened input image, your model must decompose it into a sequence of layers (RGBA) that, when composited from bottom to top, reconstruct the original image.

Unlike standard layer decomposition tasks, this challenge involves:
* **Complex Samples:** High variability in element patterns and number of layers.
* **Overlapping Elements:** Significant occlusion between layers that requires inpainting/generation.
* **Ordering:** The output order matters (background → foreground).

#### Test Set Assumptions
1. **Opacity:** All layers are fully opaque (opacity = 1.0).  
2. **Background:** A background layer is always present.

---

## 📂 Dataset

The dataset contains raster graphic designs with metadata and pre-rendered elements.

**Download:** https://huggingface.co/datasets/WalkerHsu/DLCV2025_final_project_piccollage

### Data Structure

Each sample includes:

#### 1. Canvas-Level Information
- `canvas_width`, `canvas_height`
- `image`: fully-rendered RGB image (input)
- Metadata (format, tags)

#### 2. Element-Level Information
- Sequence of elements (image, SVG, text, background)
- Pre-rendered PNG with alpha
- Geometry: `left`, `top`, `width`, `height`, `rotation_angle`
- Ground Truth generation uses `src/utils/crello_utils.py`

---

## 📁 Repository Structure

```
.
├── eval.py                 # Main entry point for evaluation
├── pyproject.toml          # Project dependencies (uv)
├── uv.lock                 # Dependency lock file
├── src/
│   ├── evaluator.py        # Core evaluation logic
│   ├── match.py            # Layer matching algorithms
│   ├── render.py           # Compositing utilities
│   └── utils/
│       ├── crello_utils.py # Dataset processing
│       └── metrics.py      # Low-level metric functions
└── test/
    ├── test_evaluator.py             # Unit tests
    ├── test_evaluator_real_data.py   # Integration tests (Real Data)
    └── test_evaluator_performance.py # Performance & Stress tests
```

#### Source Code 

- **eval.py** — Loads dataset, generates GT, runs inference, prints scores  
- **src/evaluator.py** — Main evaluator (reconstruction score, layer scores, penalties)  
- **src/match.py** — Matching predicted → GT layers  
- **src/render.py** — Alpha compositing (to produce a single flattened image.)  
- **src/utils/metrics.py** — L1 loss & masked L1  
- **src/utils/crello_utils.py** — Transforms raw Crello metadata (x, y, rotation, width) into correctly positioned ground truth layers on the canvas.

#### Tests

- **test_evaluator.py** — Synthetic unit tests  
- **test_evaluator_real_data.py** — Real data tests  
- **test_evaluator_performance.py** — Stress/performance tests. Checks speed, memory usage, and stability.

---

## 🚀 Usage

#### Install (uv recommended)

```bash
uv sync
```

or

```bash
pip install -r requirements.txt
```

#### Run Evaluation

```bash
# Evaluate sample at index 0
uv run python eval.py --sample_index 0
```

#### Run Tests

```bash
# 1. Run standard unit tests (Synthetic data)
python -m unittest test/test_evaluator.py
# 2. Run real data tests (Requires downloaded dataset in output_test/)
python -m unittest test/test_evaluator_real_data.py
# 3. Run performance benchmarks (Stress testing)
python -m unittest test/test_evaluator_performance.py
```

---

## 🚫 Rules & Restrictions

Violations result in **0 score**.

- No recovering ground truth layer metadata  
- No external data  
- No paid/closed-source API models (GPT‑4o, Claude, Midjourney, etc.)  
- Must be fully reproducible  

---

# Submission Rules
### Deadline
114/12/22 (Mon.) 23:59 (GMT+8)
    
# Q&A
If you have any problems related to Final Project, you may
- Use TA hours
- Contact TAs by e-mail ([ntu-dlcv-2025-fall-ta@googlegroups.com](mailto:ntu-dlcv-2025-fall-ta@googlegroups.com))
- Post your question under Final Project FAQ section in NTU Cool Discussion
