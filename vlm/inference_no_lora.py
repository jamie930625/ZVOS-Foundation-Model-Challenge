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

# ================= 1. configuration =================
# model
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"  # or Qwen/Qwen2.5-VL-7B-Instruct
DATASET_ID = "WalkerHsu/DLCV2025_final_project_piccollage"

# output
OUTPUT_DIR = "inference_results"
LOCAL_INPUT_DIR = "inputs"  # local image folder

# prompt
PROMPT_TEXT = (
    "Perform layer decomposition on this image. "
    "Detect all layout elements and output their bounding boxes followed by their layer index (e.g., L0, L1) in json format. "
    "L0 represents the background/bottom layer. Higher indices indicate elements stacked on top."
)

# ================= 2. parsing and visualization utils =================

def get_args():
    parser = argparse.ArgumentParser(description="Qwen-VL Inference Switcher")
    parser.add_argument("--mode", type=str, default="dataset", choices=["dataset", "local"], 
                        help="Choose inference source: 'dataset' (HuggingFace) or 'local' (inputs folder)")
    parser.add_argument("--num_images", type=int, default=10, 
                        help="Number of images to test (only affects dataset mode)")
    return parser.parse_args()

def get_color(layer_id):
    random.seed(layer_id * 999)
    return (
        random.randint(50, 200),
        random.randint(50, 200),
        random.randint(100, 250)
    )

def parse_qwen_output(output_text, img_width, img_height):
    results = []
    
    # strategy A: parse JSON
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

    # strategy B: parse raw tokens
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

def load_local_images(input_dir):
    """Read all images in the inputs folder."""
    valid_exts = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.webp']
    image_paths = []
    for ext in valid_exts:
        image_paths.extend(glob.glob(os.path.join(input_dir, ext)))
    
    print(f"[INFO] Found {len(image_paths)} images in '{input_dir}'")
    
    for path in image_paths:
        try:
            img = Image.open(path)
            filename = os.path.basename(path)
            yield {"preview": img, "id": filename}
        except Exception as e:
            print(f"[WARN] Failed to load {path}: {e}")

# ================= 3. main (optimized for A40) =================

def main():
    args = get_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"[INFO] Mode: {args.mode}")
    print(f"[INFO] Using Device: CUDA (Ampere A40)")
    print(f"[INFO] Model: {MODEL_ID}")
    
    # --- A. load the model (bfloat16 + Flash Attention 2) ---
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map="auto"
        )
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        print("[INFO] Model loaded with Flash Attention 2 & bfloat16.")
    except Exception as e:
        print(f"[ERROR] Model load failed: {e}")
        print("Make sure flash-attn is installed: pip install flash-attn --no-build-isolation")
        return

    # --- B. select the data source ---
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
        limit = 99999

    # --- C. batch inference ---
    print(f"[INFO] Starting inference...")
    
    for i, example in enumerate(data_iterable):
        if args.mode == "dataset" and i >= limit:
            break
            
        image = example['preview']
        img_id = str(example.get('id', f'img_{i}'))
        # Remove extension and clean filename
        safe_id = os.path.splitext(img_id)[0]  # Remove extension
        safe_id = "".join([c for c in safe_id if c.isalnum() or c in ('-','_')])
        
        print(f"\n--- Processing Image {i+1} (ID: {safe_id}) ---")
        
        if image.mode != "RGB":
            image = image.convert("RGB")
            
        # 1. build inputs
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": PROMPT_TEXT},
            ],
        }]
        
        # 2. preprocess
        text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = processor(
            text=[text_input],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        
        # 3. generate
        generated_ids = model.generate(**inputs, max_new_tokens=1024)
        
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        
        # 4. decode
        output_text = processor.batch_decode(
            generated_ids_trimmed, 
            skip_special_tokens=False, 
            clean_up_tokenization_spaces=False
        )[0]
        
        print("Model Output Snippet:", output_text[:200] + "..." if len(output_text) > 200 else output_text)
        
        # 5. visualize and save
        prefix = "dataset" if args.mode == "dataset" else "local"
        save_filename = os.path.join(OUTPUT_DIR, f"{prefix}_{safe_id}.png")
        visualize_result(image, output_text, save_filename)

    print(f"\n[DONE] Check the '{OUTPUT_DIR}' folder for results.")

if __name__ == "__main__":
    main()