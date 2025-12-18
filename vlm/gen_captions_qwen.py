import torch
import json
import os
import glob
import argparse
import re
from tqdm import tqdm
from PIL import Image
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoProcessor
from qwen_vl_utils import process_vision_info

# ================= Configuration =================
# Updated to Qwen3 as requested
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct" 
MIN_RESOLUTION = 541

# Your Optimized Prompt for CLD
PROMPT_TEXT = (
   "Describe this image as a design deliverable (e.g., poster, flyer, card). "
    "1. Identify the design type and main subject. "
    "2. Briefly describe the visual style, colors, and key graphics. "
    "3. Naturally integrate the main text content into the sentence. "
    "Constraint: Keep the description concise (between 40-60 words). Avoid flowery language; focus on the main layout structure."
)

# ================= Tools =================

def get_args():
    parser = argparse.ArgumentParser(description="Qwen3-VL Captioning Tool")
    parser.add_argument("--mode", type=str, default="local", choices=["dataset", "local"],
                        help="Choose source: 'dataset' (HF) or 'local' (folders)")
    parser.add_argument("--input_dir", type=str, default="inputs",
                        help="Path to local images (used if mode=local)")
    parser.add_argument("--output_dir", type=str, default="./",
                        help="Directory to save the output json")
    parser.add_argument("--output_filename", type=str, default="piccollage_captions_qwen3.json",
                        help="Name of the output json file")
    return parser.parse_args()

def resize_image_smart(image, min_size=MIN_RESOLUTION):
    """
    If the shortest edge is smaller than min_size, resize dimensions by 2x.
    Using BICUBIC for better upscale quality.
    """
    w, h = image.size
    short_edge = min(w, h)
    
    if short_edge < min_size:
        new_w = w * 2
        new_h = h * 2
        return image.resize((new_w, new_h), Image.BICUBIC)
    
    return image

def load_local_images(input_dir):
    """Generator for local images"""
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

# ================= Main =================

def main():
    args = get_args()
    
    # 0. Setup Paths
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, args.output_filename)
    
    # 1. Setup Device
    print(f"[INFO] Mode: {args.mode}")
    print(f"[INFO] Using Device: CUDA")

    # 2. Load Model (Qwen3-VL uses AutoModelForImageTextToText)
    print(f"[INFO] Loading Model: {MODEL_ID}...")
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2", 
            device_map="auto",
        )
    except Exception as e:
        print(f"[WARN] Flash Attn 2 failed: {e}")
        print("[INFO] Falling back to standard float16...")
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            device_map="auto",
        )

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    # 3. Select Data Source
    if args.mode == "dataset":
        print("[INFO] Loading HF Dataset...")
        ds = load_dataset("WalkerHsu/DLCV2025_final_project_piccollage", split="train")
        data_iterable = ds
        total_items = len(ds)
    else:
        print(f"[INFO] Scanning local folder: {args.input_dir}")
        if not os.path.exists(args.input_dir):
            print(f"[ERROR] Input directory '{args.input_dir}' not found.")
            return
        data_iterable = list(load_local_images(args.input_dir)) 
        total_items = len(data_iterable)

    caption_mapping = {}
    print(f"[INFO] Start processing {total_items} images...")

    # 4. Inference Loop
    for i, item in tqdm(enumerate(data_iterable), total=total_items):
        try:
            # A. Get Image & Raw ID
            image = item["preview"]
            
            if args.mode == "local":
                raw_filename = item["id"]
            else:
                raw_filename = str(i)

            # === KEY FIX: Clean ID to match Layer script ===
            # 1. Remove extension
            safe_id = os.path.splitext(raw_filename)[0]
            # 2. Clean special characters (keep only alphanumeric, -, _)
            safe_id = "".join([c for c in safe_id if c.isalnum() or c in ('-','_')])
            # ===============================================

            # B. Format Check & Resize
            if image.mode != "RGB":
                image = image.convert("RGB")
            
            image = resize_image_smart(image)

            # C. Construct Prompt
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": PROMPT_TEXT},
                    ],
                }
            ]

            # D. Preprocess & Generate
            text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            
            inputs = processor(
                text=[text_input],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to("cuda")

            # Qwen3 usually allows longer context, but for captions 256 is plenty
            generated_ids = model.generate(**inputs, max_new_tokens=256) 
            
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            # Store result
            caption_mapping[safe_id] = output_text

            # F. Dynamic Saving (Every 50 images)
            if i % 50 == 0:
                with open(output_path, "w", encoding='utf-8') as f:
                    json.dump(caption_mapping, f, indent=4, ensure_ascii=False)

        except Exception as e:
            print(f"[ERROR] Item {i} failed: {e}")
            caption_mapping[safe_id] = "Error processing image."

    # 5. Final Save
    print(f"[SUCCESS] Saving final captions to {output_path}...")
    with open(output_path, "w", encoding='utf-8') as f:
        json.dump(caption_mapping, f, indent=4, ensure_ascii=False)

if __name__ == "__main__":
    main()