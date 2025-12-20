#!/bin/bash

# ================= Configuration =================
# Modify paths centrally here
INPUT_DIR="/workspace/peer_review"
TEMP_OUT_DIR="/workspace/temp_out"
FINAL_OUT_DIR="/workspace/answer"
QWEN_LORA_PATH="/workspace/final-project-challenge-2-linuswillcarry/Qwen-VL-Series-Finetune/checkpoint-2000"
CLD_PATH="/workspace/final-project-challenge-2-linuswillcarry/CLD/FLUX_ckpt"
# ===========================================

PRETRAINED_MODEL_NAME_OR_PATH="${CLD_PATH%/}/FLUX.pth"
PRETRAINED_ADAPTER_PATH="${CLD_PATH%/}/Adapter.pth"
BBOXS_JSON_FILE="${TEMP_OUT_DIR%/}/all_results.json"
CAPTIONS_JSON_FILE="${TEMP_OUT_DIR%/}/piccollage_captions_qwen3.json"

# Record script start time
START_TOTAL=$(date +%s)

# Ensure Conda commands are available
source $(conda info --base)/etc/profile.d/conda.sh

# --- Stage 1: Qwen Inference ---
echo "------------------------------------------"
echo "[INFO] Starting Qwen inference stage..."
START_QWEN=$(date +%s)

conda activate qwen

# Run LoRA inference
python ./vlm/inference_lora.py \
    --lora_path "$QWEN_LORA_PATH" \
    --output_dir "$TEMP_OUT_DIR" \
    --input_dir "$INPUT_DIR"

# Generate captions
python ./vlm/gen_captions_qwen.py \
    --input_dir "$INPUT_DIR" \
    --output_dir "$TEMP_OUT_DIR"

END_QWEN=$(date +%s)
DURATION_QWEN=$((END_QWEN - START_QWEN))
echo "[DONE] Qwen stage completed. Duration: ${DURATION_QWEN} seconds"
echo "------------------------------------------"

# --- Stage 2: CLD Inference ---
echo "[INFO] Updating YAML configuration and starting CLD inference stage..."
START_CLD=$(date +%s)

YAML_PATH="./CLD/infer/infer.yaml"

# Update image_root, save_dir, and out_dir in the YAML file
sed -i "s@image_root:.*@image_root: $INPUT_DIR@g" "$YAML_PATH"
sed -i "s@save_dir:.*@save_dir: $TEMP_OUT_DIR@g" "$YAML_PATH"
sed -i "s@out_dir:.*@out_dir: $FINAL_OUT_DIR@g" "$YAML_PATH"
sed -i "s@pretrained_model_name_or_path:.*@pretrained_model_name_or_path: $PRETRAINED_MODEL_NAME_OR_PATH@g" "$YAML_PATH"
sed -i "s@pretrained_adapter_path:.*@pretrained_adapter_path: $PRETRAINED_ADAPTER_PATH@g" "$YAML_PATH"
sed -i "s@bboxs_json_file:.*@bboxs_json_file: $BBOXS_JSON_FILE@g" "$YAML_PATH"
sed -i "s@captions_json_file:.*@captions_json_file: $CAPTIONS_JSON_FILE@g" "$YAML_PATH"

conda activate CLD

cd CLD
python -m infer.infer -c infer/infer.yaml
cd ..

END_CLD=$(date +%s)
DURATION_CLD=$((END_CLD - START_CLD))
echo "[DONE] CLD stage completed. Duration: ${DURATION_CLD} seconds"
echo "------------------------------------------"


# --- Summary ---
END_TOTAL=$(date +%s)
DURATION_TOTAL=$((END_TOTAL - START_TOTAL))

MINUTES=$((DURATION_TOTAL / 60))
SECONDS=$((DURATION_TOTAL % 60))

echo "[SUMMARY] All tasks completed!"
echo "  - Qwen Duration: ${DURATION_QWEN}s"
echo "  - CLD Duration : ${DURATION_CLD}s"
echo "  - Total Time   : ${MINUTES} min ${SECONDS} sec"