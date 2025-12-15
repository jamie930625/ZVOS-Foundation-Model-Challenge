import torch
import re
import random
import os
import json
import argparse
import glob
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText, AutoProcessor
from qwen_vl_utils import process_vision_info
from datasets import load_dataset
from peft import PeftModel

# ================= 1. 設定區域 =================
BASE_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"  # 你用的 Base Model
LORA_PATH = "./Qwen-VL-Series-Finetune/output/testing_lora/checkpoint-650"  # 你的 LoRA 路徑

DATASET_ID = "WalkerHsu/DLCV2025_final_project_piccollage"
OUTPUT_DIR = "inference_results_lora_test"
LOCAL_INPUT_DIR = "inputs"  # 本地圖片資料夾

# Prompt
PROMPT_TEXT = (
    "Perform layer decomposition on this image. "
    "Detect all layout elements and output their bounding boxes followed by their layer index (e.g., L0, L1) in json format. "
    "L0 represents the background/bottom layer. Higher indices indicate elements stacked on top."
)

# ================= 2. 工具函式 (Parser & Viz) =================

def get_args():
    parser = argparse.ArgumentParser(description="Qwen-VL Inference Switcher")
    parser.add_argument("--mode", type=str, default="local", choices=["dataset", "local"], 
                        help="Choose inference source: 'dataset' (HuggingFace) or 'local' (inputs folder)")
    parser.add_argument("--num_images", type=int, default=64, 
                        help="Number of images to test (only affects dataset mode)")
    return parser.parse_args()

def get_color(layer_id):
    random.seed(layer_id * 999)
    return (
        random.randint(50, 200),
        random.randint(50, 200),
        random.randint(100, 250)
    )

def parse_fine_tuned_json(output_text, img_width, img_height):
    results = []
    
    # 清理 Special Tokens
    clean_text = output_text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if "```json" in clean_text:
        clean_text = clean_text.split("```json")[1].split("```")[0].strip()
    elif "```" in clean_text:
        clean_text = clean_text.split("```")[1].split("```")[0].strip()
        
    try:
        match = re.search(r'\[.*\]', clean_text, re.DOTALL)
        if match:
            json_str = match.group(0)
        else:
            json_str = clean_text.strip()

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
                
                layer_str = item.get("layer_index", "L0")
                try:
                    clean_id = re.sub(r"[^0-9]", "", str(layer_str))
                    layer_id = int(clean_id) if clean_id else 0
                except ValueError:
                    layer_id = 0
                
                results.append({
                    "bbox": [x1, y1, x2, y2],
                    "label": str(layer_str),
                    "layer_id": layer_id
                })
        print(f"[PARSER] Successfully parsed {len(results)} elements.")
        return results

    except Exception as e:
        print(f"[ERROR] Parsing Error: {e}")
        return []

def visualize_result(image, output_text, save_path):
    if image.mode != "RGB":
        image = image.convert("RGB")
    vis_img = image.copy()
    draw = ImageDraw.Draw(vis_img)
    w, h = vis_img.size
    
    boxes = parse_fine_tuned_json(output_text, w, h)
    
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
        
        text_y = y1 - text_h - 5 if y1 > 20 else y1 + 5
        draw.rectangle([x1, text_y, x1 + text_w + 4, text_y + text_h + 4], fill=color)
        draw.text((x1+2, text_y+2), label, fill="black", font=font)
        
    vis_img.save(save_path)
    print(f"[SUCCESS] Saved to {save_path}")

# ================= 3. 資料讀取函式 =================

def load_local_images(input_dir):
    """讀取 inputs 資料夾下的所有圖片"""
    valid_exts = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.webp']
    image_paths = []
    for ext in valid_exts:
        image_paths.extend(glob.glob(os.path.join(input_dir, ext)))
    
    print(f"[INFO] Found {len(image_paths)} images in '{input_dir}'")
    
    # 建立一個 generator 模擬 dataset 格式
    for path in image_paths:
        try:
            img = Image.open(path)
            filename = os.path.basename(path)
            yield {"preview": img, "id": filename}
        except Exception as e:
            print(f"[WARN] Failed to load {path}: {e}")

# ================= 4. 主程式 =================

def main():
    args = get_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"[INFO] Mode: {args.mode}")
    print(f"[INFO] Using Device: CUDA (A40 Optimized)")
    
    # --- A. 載入模型 ---
    print(f"[INFO] Loading Base Model: {BASE_MODEL_ID}...")
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2", 
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)

    # --- B. 掛載 LoRA ---
    print(f"[INFO] Loading LoRA from: {LORA_PATH}...")
    model = PeftModel.from_pretrained(model, LORA_PATH)
    
    # --- C. 選擇資料來源 ---
    if args.mode == "dataset":
        print(f"[INFO] Streaming dataset: {DATASET_ID}...")
        ds = load_dataset(DATASET_ID, split="train", streaming=True)
        data_iterable = ds
        limit = args.num_images
    else:
        print(f"[INFO] Loading local images from: {LOCAL_INPUT_DIR}...")
        if not os.path.exists(LOCAL_INPUT_DIR):
            print(f"[ERROR] Directory '{LOCAL_INPUT_DIR}' not found! Please create it and put images inside.")
            return
        data_iterable = load_local_images(LOCAL_INPUT_DIR)
        limit = 99999 # 本地模式通常跑全部

    # --- D. 推論 ---
    print(f"[INFO] Starting inference...")
    
    for i, example in enumerate(data_iterable):
        if args.mode == "dataset" and i >= limit:
            break
            
        # 取得圖片與 ID
        image = example['preview']
        img_id = str(example.get('id', f'img_{i}'))
        # Remove extension and clean filename
        safe_id = os.path.splitext(img_id)[0]  # Remove extension
        safe_id = "".join([c for c in safe_id if c.isalnum() or c in ('-','_')])
        
        print(f"\n--- Processing Image {i+1} (ID: {safe_id}) ---")
        
        if image.mode != "RGB": image = image.convert("RGB")
            
        messages = [{
            "role": "user", 
            "content": [
                {"type": "image", "image": image}, 
                {"type": "text", "text": PROMPT_TEXT}
            ]
        }]
        
        text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = processor(
            text=[text_input],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        
        generated_ids = model.generate(**inputs, max_new_tokens=1440)
        generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        
        output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]
        
        # 存檔邏輯：區分 Dataset 輸出和 Local 輸出
        prefix = "dataset" if args.mode == "dataset" else "local"
        log_filename = os.path.join(OUTPUT_DIR, f"{prefix}_{safe_id}.txt")
        img_filename = os.path.join(OUTPUT_DIR, f"{prefix}_{safe_id}.png")
        
        with open(log_filename, "w", encoding="utf-8") as f:
            f.write(output_text)
        print(f"[LOG] Saved raw output to {log_filename}")
        
        visualize_result(image, output_text, img_filename)

    print(f"\n[DONE] All results saved to '{OUTPUT_DIR}'.")

if __name__ == "__main__":
    main()