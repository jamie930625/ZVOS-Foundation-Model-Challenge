import torch
import json
import os
from tqdm import tqdm
from datasets import load_dataset
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

# ================= 設定區域 =================
# 【重要】請確認這是你要存檔的絕對路徑
SAVE_DIR = "/workspace/final-project-challenge-2-linuswillcarry/CLD"
OUTPUT_FILE = os.path.join(SAVE_DIR, "piccollage_captions_qwen.json")

# 模型名稱
MODEL_ID = "Qwen/Qwen2-VL-7B-Instruct"

# 【精簡版 Prompt】
# 針對 Table 8 的建議優化：要求精準 OCR、圖層描述，但限制長度
PROMPT_TEXT = (
    "Analyze the layout. List main foreground elements and transcribe text exactly. "
    "Describe the background style. Keep it dense, precise, and under 40 words."
    "Focus on layout and layer separation hints."
)
# ==========================================

def main():
    # 1. 準備環境
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    # 2. 載入模型
    print(f"[INFO] Loading Model: {MODEL_ID}...")
    try:
        # 嘗試載入完整版 (bfloat16)
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa", 
            device_map="auto",
        )
    except Exception as e:
        print(f"[WARN] Standard load failed or Flash Attn 2 missing: {e}")
        print("[INFO] Trying 4-bit quantization (Low VRAM mode)...")
        # 如果顯存不夠，自動切換到 4-bit 模式
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_ID,
            quantization_config=bnb_config,
            device_map="auto",
        )

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    # 3. 載入資料集
    print("[INFO] Loading PicCollage Dataset...")
    dataset = load_dataset("WalkerHsu/DLCV2025_final_project_piccollage", split="train")
    
    caption_mapping = {}
    print(f"[INFO] Start processing {len(dataset)} images...")

    # 4. 開始批次推論
    for idx, item in tqdm(enumerate(dataset), total=len(dataset)):
        try:
            # 確保是 RGB 格式
            image = item["preview"]
            if image.mode != "RGB":
                image = image.convert("RGB")

            # 建構輸入
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": PROMPT_TEXT},
                    ],
                }
            ]

            # 預處理
            text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[text_input],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(model.device)

            # 生成 (限制 max_new_tokens 避免廢話)
            generated_ids = model.generate(**inputs, max_new_tokens=128)
            
            # 解碼
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            caption_mapping[str(idx)] = output_text

            # (選用) 每 100 張存檔一次，避免程式崩潰全白跑
            if idx % 100 == 0:
                with open(OUTPUT_FILE, "w", encoding='utf-8') as f:
                    json.dump(caption_mapping, f, indent=4, ensure_ascii=False)

        except Exception as e:
            print(f"[ERROR] Index {idx} failed: {e}")
            caption_mapping[str(idx)] = "Graphic design layout with text and images."

    # 5. 最終存檔
    print(f"[SUCCESS] Saving final captions to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, "w", encoding='utf-8') as f:
        json.dump(caption_mapping, f, indent=4, ensure_ascii=False)

if __name__ == "__main__":
    main()