# PicCollage Layer Decomposition

**1st place on Codabench** in Challenge 2 of the NTU Deep Learning for Computer Vision (DLCV) 2025 final project, a layer decomposition challenge run with PicCollage. Team project with four members.

Given one flattened design image, the system decomposes it into an ordered stack of RGBA layers (background to foreground) that reconstructs the original image when composited.

<img width="841" height="463" alt="Layer decomposition task" src="https://github.com/user-attachments/assets/11099541-2959-4a83-a28e-69efe3e8da7a" />
<img width="466" height="528" alt="Layer decomposition example" src="https://github.com/user-attachments/assets/4b279de0-5fb3-4d7e-bf9e-41fedcb923a7" />

## Method

The pipeline has two stages (`decompose.sh`):

1. **Element detection with a fine-tuned VLM.** Qwen-VL, fine-tuned with LoRA, predicts a bounding box and layer index for each design element. It replaced a YOLO detector, which missed elements that overlap. Qwen-VL also writes a caption for each image.
2. **Layer generation with diffusion.** [CLD (Controllable Layer Decomposition)](http://arxiv.org/abs/2511.16249), a FLUX-based multi-layer diffusion model with an MMDiT backbone, takes the image, the boxes, and the captions, and generates each RGBA layer, including the parts hidden behind other elements. CLD is used without fine-tuning.

## Results

| Configuration | Score |
|---|---|
| **Final system** | **86.53** |
| LoRA rank 64 → 32 | 84.54 |
| Without captions | 86.24 |

The poster (`poster.pdf`) also compares YOLO with Qwen-VL detection and low with high input resolution.

## Repository structure

```text
decompose.sh                  # end-to-end inference pipeline
vlm/                          # Qwen-VL data preparation, LoRA inference, captioning, data analysis
Qwen-VL-Series-Finetune/      # LoRA fine-tuning code (third-party, see Acknowledgements)
CLD/                          # layer generation model (third-party, see Acknowledgements)
src/, eval.py, test/          # official evaluation framework provided by the course
poster.pdf                    # project poster
```

## Installation

Two separate environments are needed: one for Qwen-VL and one for CLD.

**Qwen-VL**

```bash
cd Qwen-VL-Series-Finetune
conda create -n qwen python=3.12
conda activate qwen
pip install -r requirements.txt -f https://download.pytorch.org/whl/cu128
pip install qwen-vl-utils
pip install flash-attn --no-build-isolation
conda deactivate
cd ..
```

**CLD**

```bash
cd CLD
conda env create -f environment.yml
cd ..
```

## Training

CLD is not fine-tuned. Qwen-VL-Instruct is fine-tuned with LoRA for layer detection; see the README in `Qwen-VL-Series-Finetune/`. A GPU with at least 48 GB of memory is recommended.

## Pre-trained weights

**CLD:** accept the license on the [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) page, then run:

```bash
bash download_CLD.sh <your_hf_token> <path_to_save_CLD_weights>
```

**Qwen-VL LoRA:** [zhanzhongrui/dlcv-qwen-vl-finetune2000](https://huggingface.co/zhanzhongrui/dlcv-qwen-vl-finetune2000)

## Inference

Edit the paths at the top of `decompose.sh` (`INPUT_DIR`, `TEMP_OUT_DIR`, `FINAL_OUT_DIR`, `QWEN_LORA_PATH`, `CLD_PATH`), then run:

```bash
bash decompose.sh
```

A GPU with about 80 GB of memory is recommended.

## Acknowledgements

- [CLD](https://monkek123King.github.io/CLD_page): Controllable Layer Decomposition for Reversible Multi-Layer Image Generation (MIT License).
- [Qwen-VL-Series-Finetune](https://github.com/2U1/Qwen2-VL-Finetune) by 2U1 (Apache License 2.0).
- The dataset and evaluation framework were provided by the NTU DLCV 2025 course and PicCollage.

---

## Original challenge description

The goal of the challenge is **layer decomposition**. Given a single flattened input image, a model must decompose it into a sequence of RGBA layers that reconstruct the original image when composited from bottom to top.

The challenge involves:

- **Complex samples:** high variability in element patterns and number of layers.
- **Overlapping elements:** significant occlusion between layers, which requires inpainting or generation.
- **Ordering:** the output order matters (background to foreground).

Test-set assumptions: all layers are fully opaque, and a background layer is always present.

**Dataset:** raster graphic designs with metadata and pre-rendered elements, available on [Hugging Face](https://huggingface.co/datasets/WalkerHsu/DLCV2025_final_project_piccollage). Each sample includes the canvas size, the rendered input image, and a sequence of elements (image, SVG, text, background) with pre-rendered RGBA images and geometry.

**Evaluation framework** (provided by the course):

```text
eval.py                     # loads data, generates ground truth, runs inference, prints scores
src/evaluator.py            # reconstruction score, layer scores, penalties
src/match.py                # matches predicted layers to ground-truth layers
src/render.py               # alpha compositing
src/utils/metrics.py        # L1 and masked L1
src/utils/crello_utils.py   # builds ground-truth layers from Crello metadata
test/                       # unit, real-data, and performance tests
```

```bash
uv sync                                     # or: pip install -r requirements.txt
uv run python eval.py --sample_index 0      # evaluate one sample
python -m unittest test/test_evaluator.py   # unit tests
```
