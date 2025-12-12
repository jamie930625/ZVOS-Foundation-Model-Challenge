import torch
import re
import random
import os
import json
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText, AutoProcessor
from qwen_vl_utils import process_vision_info
from datasets import load_dataset

# ================= 1. 設定區域 (Configuration) =================
# 模型設定
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"  # 或是 Qwen/Qwen2.5-VL-7B-Instruct
DATASET_ID = "WalkerHsu/DLCV2025_final_project_piccollage"

# 輸出設定
OUTPUT_DIR = "inference_results"
NUM_TEST_IMAGES = 10

# Prompt：維持之前的設定
PROMPT_TEXT = (
    "Perform layer decomposition on this image. "
    "Detect all layout elements and output their bounding boxes followed by their layer index (e.g., L0, L1) in json format. "
    "L0 represents the background/bottom layer. Higher indices indicate elements stacked on top."
)

# ================= 2. 解析與視覺化工具 (Utils) =================
# (這部分與之前相同，無需更動)

def get_color(layer_id):
    random.seed(layer_id * 999)
    return (
        random.randint(50, 200),
        random.randint(50, 200),
        random.randint(100, 250)
    )

def parse_qwen_output(output_text, img_width, img_height):
    results = []
    
    # 策略 A: 解析 JSON
    if "```json" in output_text or ("[" in output_text and "bbox_2d" in output_text):
        try:
            json_str = output_text
            if "```json" in output_text:
                json_str = output_text.split("```json")[1].split("```")[0].strip()
            elif "```" in output_text:
                json_str = output_text.split("```")[1].split("```")[0].strip()
            
            data = json.loads(json_str)
            if isinstance(data, dict): data = [data]
                
            for item in data:
                if "bbox_2d" in item:
                    x1_n, y1_n, x2_n, y2_n = item["bbox_2d"]
                    if x1_n > 1000 or y1_n > 1000:
                        x1, y1, x2, y2 = int(x1_n), int(y1_n), int(x2_n), int(y2_n)
                    else:
                        x1 = int(x1_n / 1000 * img_width)
                        y1 = int(y1_n / 1000 * img_height)
                        x2 = int(x2_n / 1000 * img_width)
                        y2 = int(y2_n / 1000 * img_height)
                    
                    label = item.get("label", "Element")
                    layer_id = item.get("layer_index", 0)
                    results.append({
                        "bbox": [x1, y1, x2, y2],
                        "label": f"{layer_id}: {label}",
                        "layer_id": layer_id
                    })
            return results
        except Exception:
            pass

    # 策略 B: 解析 Raw Token
    pattern = r"<\|box_start\|>\((\d+),(\d+)\),\((\d+),(\d+)\)<\|box_end\|>(.*?)(?=<\|box_start\|>|$)"
    matches = re.findall(pattern, output_text, re.DOTALL)
    
    if matches:
        for match in matches:
            y1_n, x1_n, y2_n, x2_n, label_raw = match
            y1 = int(int(y1_n) / 1000 * img_height)
            x1 = int(int(x1_n) / 1000 * img_width)
            y2 = int(int(y2_n) / 1000 * img_height)
            x2 = int(int(x2_n) / 1000 * img_width)
            
            label = label_raw.strip()
            layer_id = 0
            layer_match = re.search(r"Layer (\d+)", label, re.IGNORECASE)
            if layer_match:
                layer_id = int(layer_match.group(1))
            else:
                layer_id = hash(label) % 10

            results.append({
                "bbox": [x1, y1, x2, y2],
                "label": label,
                "layer_id": layer_id
            })
        
    return results

def visualize_result(image, output_text, save_path):
    if image.mode != "RGB":
        image = image.convert("RGB")
    vis_img = image.copy()
    draw = ImageDraw.Draw(vis_img)
    w, h = vis_img.size
    boxes = parse_qwen_output(output_text, w, h)
    
    if not boxes:
        print(f"[VIZ] No boxes found for {save_path}")
        vis_img.save(save_path)
        return

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    except:
        font = ImageFont.load_default()
    
    for box in boxes:
        x1, y1, x2, y2 = box["bbox"]
        label = box["label"]
        color = get_color(box["layer_id"])
        
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        
        text_origin = (x1, y1)
        if hasattr(draw, "textbbox"):
            bbox = draw.textbbox(text_origin, label, font=font)
            text_w, text_h = bbox[2]-bbox[0], bbox[3]-bbox[1]
        else:
            text_w, text_h = draw.textsize(label, font=font)
        
        draw.rectangle([x1, y1, x1 + text_w + 4, y1 + text_h + 4], fill=color)
        draw.text((x1+2, y1+2), label, fill="black", font=font)
        
    vis_img.save(save_path)
    print(f"[SUCCESS] Saved visualization to {save_path}")

# ================= 3. 主程式 (A40 Optimized) =================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"[INFO] Using Device: CUDA (Ampere A40)")
    print(f"[INFO] Model: {MODEL_ID}")
    
    # --- A. 載入模型 (原生 bfloat16 + Flash Attention 2) ---
    # A40 有 48GB VRAM，跑 8B 模型不需要量化 (佔用約 16-20GB)
    # 使用 bfloat16 可以獲得最佳性能與精度
    
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,            # A40 支援 bfloat16
            attn_implementation="flash_attention_2", # 開啟 Flash Attention 加速
            device_map="auto"
        )
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        print("[INFO] Model loaded with Flash Attention 2 & bfloat16.")
    except Exception as e:
        print(f"[ERROR] Model load failed: {e}")
        print("請確認已安裝 flash-attn: pip install flash-attn --no-build-isolation")
        return

    # --- B. 載入資料集 ---
    print(f"[INFO] Streaming dataset: {DATASET_ID}...")
    ds = load_dataset(DATASET_ID, split="train", streaming=True)

    # --- C. 批次推論 ---
    print(f"[INFO] Starting inference on first {NUM_TEST_IMAGES} images...")
    
    for i, example in enumerate(ds):
        if i >= NUM_TEST_IMAGES:
            break
            
        print(f"\n--- Processing Image {i+1}/{NUM_TEST_IMAGES} ---")
        
        image = example['preview']
        if image.mode != "RGB":
            image = image.convert("RGB")
            
        # 1. 建構輸入
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": PROMPT_TEXT},
            ],
        }]
        
        # 2. 預處理
        text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = processor(
            text=[text_input],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        
        # 3. 生成 (Inference)
        # 在 A40 上通常可以稍微加大 max_new_tokens
        generated_ids = model.generate(**inputs, max_new_tokens=1024)
        
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        
        # 4. 解碼
        output_text = processor.batch_decode(
            generated_ids_trimmed, 
            skip_special_tokens=False, 
            clean_up_tokenization_spaces=False
        )[0]
        
        print("Model Output Snippet:", output_text[:200] + "..." if len(output_text) > 200 else output_text)
        
        # 5. 視覺化
        save_filename = os.path.join(OUTPUT_DIR, f"result_{i:03d}.jpg")
        visualize_result(image, output_text, save_filename)

    print(f"\n[DONE] Check the '{OUTPUT_DIR}' folder for results.")

if __name__ == "__main__":
    main()