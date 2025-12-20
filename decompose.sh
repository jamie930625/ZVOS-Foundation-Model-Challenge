#!/bin/bash

# ================= 配置區域 =================
# 在這裡統一修改路徑
INPUT_DIR="/workspace/peer_review"
TEMP_OUT_DIR="/workspace/temp_out"
FINAL_OUT_DIR="/workspace/answer"
QWEN_LORA_PATH="/workspace/final-project-challenge-2-linuswillcarry/Qwen-VL-Series-Finetune/checkpoint-2800"
# ===========================================

# 記錄整個腳本開始時間
START_TOTAL=$(date +%s)

# 確保 Conda 指令生效
source $(conda info --base)/etc/profile.d/conda.sh

# --- 第一階段：Qwen 推理 ---
echo "------------------------------------------"
echo "[INFO] 正在開始 Qwen 推理階段..."
START_QWEN=$(date +%s)

conda activate qwen

# 執行 LoRA 推理
python ./vlm/inference_lora.py \
    --lora_path "$QWEN_LORA_PATH" \
    --output_dir "$TEMP_OUT_DIR" \
    --input_dir "$INPUT_DIR"

# 執行 Caption 生成
python ./vlm/gen_captions_qwen.py \
    --input_dir "$INPUT_DIR" \
    --output_dir "$TEMP_OUT_DIR"

END_QWEN=$(date +%s)
DURATION_QWEN=$((END_QWEN - START_QWEN))
echo "[DONE] Qwen 階段完成，耗時: ${DURATION_QWEN} 秒"
echo "------------------------------------------"

# --- 第二階段：CLD 推理 ---
echo "[INFO] 正在修改 YAML 並開始 CLD 推理階段..."
START_CLD=$(date +%s)

YAML_PATH="./CLD/infer/infer.yaml"

# 修改 image_root, save_dir, out_dir
sed -i "s@image_root:.*@image_root: $INPUT_DIR@g" "$YAML_PATH"
sed -i "s@save_dir:.*@save_dir: $TEMP_OUT_DIR@g" "$YAML_PATH"
sed -i "s@out_dir:.*@out_dir: $FINAL_OUT_DIR@g" "$YAML_PATH"

conda activate CLD

cd CLD
python -m infer.infer -c infer/infer.yaml
cd ..

END_CLD=$(date +%s)
DURATION_CLD=$((END_CLD - START_CLD))
echo "[DONE] CLD 階段完成，耗時: ${DURATION_CLD} 秒"
echo "------------------------------------------"


END_TOTAL=$(date +%s)
DURATION_TOTAL=$((END_TOTAL - START_TOTAL))

MINUTES=$((DURATION_TOTAL / 60))
SECONDS=$((DURATION_TOTAL % 60))

echo "[SUMMARY] 所有任務已完成！"
echo "  - Qwen 耗時: ${DURATION_QWEN}s"
echo "  - CLD  耗時: ${DURATION_CLD}s"
echo "  - 總共耗時 : ${MINUTES} 分 ${SECONDS} 秒"