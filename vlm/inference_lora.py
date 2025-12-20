# import torch
# import re
# import random
# import os
# import json
# import argparse
# import glob
# from PIL import Image, ImageDraw, ImageFont
# from transformers import AutoModelForImageTextToText, AutoProcessor
# from qwen_vl_utils import process_vision_info
# from datasets import load_dataset
# from peft import PeftModel

# # ================= 1. Configuration =================
# BASE_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
# LORA_PATH = "./Qwen-VL-Series-Finetune/output/testing_lora/checkpoint-2000"

# DATASET_ID = "WalkerHsu/DLCV2025_final_project_piccollage"
# OUTPUT_DIR = "inference_results_lora_test"
# LOCAL_INPUT_DIR = "inputs"

# # Threshold: if shortest edge < 512, resize 2x
# MIN_RESOLUTION = 541

# PROMPT_TEXT = (
#     "Perform layer decomposition on this image. "
#     "Detect all layout elements and output their bounding boxes followed by their layer index (e.g., L0, L1) in json format. "
#     "L0 represents the background/bottom layer. Higher indices indicate elements stacked on top."
# )

# # ================= 2. Tools =================

# def get_args():
#     parser = argparse.ArgumentParser(description="Qwen-VL Inference Switcher")
#     parser.add_argument("--mode", type=str, default="local", choices=["dataset", "local"], 
#                         help="Choose inference source: 'dataset' (HuggingFace) or 'local' (inputs folder)")
#     parser.add_argument("--num_images", type=int, default=64, 
#                         help="Number of images to test (only affects dataset mode)")
#     return parser.parse_args()

# def get_color(layer_id):
#     random.seed(layer_id * 999)
#     return (
#         random.randint(50, 200),
#         random.randint(50, 200),
#         random.randint(100, 250)
#     )

# def resize_image_smart(image, min_size=MIN_RESOLUTION):
#     """
#     If the shortest edge is smaller than min_size, resize dimensions by 2x.
#     """
#     w, h = image.size
#     short_edge = min(w, h)
    
#     if short_edge < min_size:
#         new_w = w * 2
#         new_h = h * 2
#         print(f"[RESIZE] Image small ({w}x{h}). Scaling 2x to ({new_w}x{new_h})...")
#         return image.resize((new_w, new_h), Image.BICUBIC), True, (w, h)
    
#     return image, False, (w, h)

# def scale_boxes_to_original(boxes, orig_w, orig_h, curr_w, curr_h):
#     if (orig_w == curr_w) and (orig_h == curr_h):
#         return boxes

#     scale_x = orig_w / curr_w
#     scale_y = orig_h / curr_h
    
#     scaled_boxes = []
#     for box in boxes:
#         new_box = box.copy()
#         x1, y1, x2, y2 = box["bbox"]
#         new_box["bbox"] = [
#             int(x1 * scale_x),
#             int(y1 * scale_y),
#             int(x2 * scale_x),
#             int(y2 * scale_y)
#         ]
#         scaled_boxes.append(new_box)
#     return scaled_boxes

# def parse_fine_tuned_json(output_text, img_width, img_height):
#     results = []
    
#     clean_text = output_text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
#     if "```json" in clean_text:
#         clean_text = clean_text.split("```json")[1].split("```")[0].strip()
#     elif "```" in clean_text:
#         clean_text = clean_text.split("```")[1].split("```")[0].strip()
        
#     try:
#         match = re.search(r'\[.*\]', clean_text, re.DOTALL)
#         if match:
#             json_str = match.group(0)
#         else:
#             json_str = clean_text.strip()

#         data = json.loads(json_str)
#         if isinstance(data, dict): data = [data]
            
#         for item in data:
#             if "bbox_2d" in item:
#                 x1_n, y1_n, x2_n, y2_n = item["bbox_2d"]
                
#                 if x1_n > 1000 or y1_n > 1000:
#                     x1, y1, x2, y2 = int(x1_n), int(y1_n), int(x2_n), int(y2_n)
#                 else:
#                     x1 = int(x1_n / 1000 * img_width)
#                     y1 = int(y1_n / 1000 * img_height)
#                     x2 = int(x2_n / 1000 * img_width)
#                     y2 = int(y2_n / 1000 * img_height)
                
#                 layer_str = item.get("layer_index", "L0")
#                 try:
#                     clean_id = re.sub(r"[^0-9]", "", str(layer_str))
#                     layer_id = int(clean_id) if clean_id else 0
#                 except ValueError:
#                     layer_id = 0
                
#                 results.append({
#                     "bbox": [x1, y1, x2, y2],
#                     "label": str(layer_str), # Kept here for Viz, removed for JSON later
#                     "layer_id": layer_id
#                 })
#         return results

#     except Exception as e:
#         print(f"[ERROR] Parsing Error: {e}")
#         return []

# def visualize_result(image, boxes, save_path):
#     if image.mode != "RGB":
#         image = image.convert("RGB")
#     vis_img = image.copy()
#     draw = ImageDraw.Draw(vis_img)
    
#     if not boxes:
#         print(f"[VIZ] No boxes found for {save_path}")
#         vis_img.save(save_path)
#         return

#     try:
#         font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
#     except:
#         font = ImageFont.load_default()
    
#     for box in boxes:
#         x1, y1, x2, y2 = box["bbox"]
#         label = box.get("label", f"L{box['layer_id']}")
#         color = get_color(box["layer_id"])
        
#         draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        
#         text_origin = (x1, y1)
#         if hasattr(draw, "textbbox"):
#             bbox = draw.textbbox(text_origin, label, font=font)
#             text_w, text_h = bbox[2]-bbox[0], bbox[3]-bbox[1]
#         else:
#             text_w, text_h = draw.textsize(label, font=font)
        
#         text_y = y1 - text_h - 5 if y1 > 20 else y1 + 5
#         draw.rectangle([x1, text_y, x1 + text_w + 4, text_y + text_h + 4], fill=color)
#         draw.text((x1+2, text_y+2), label, fill="black", font=font)
        
#     vis_img.save(save_path)
#     print(f"[SUCCESS] Saved viz to {save_path}")

# # ================= 3. Data Loading =================

# def load_local_images(input_dir):
#     valid_exts = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.webp']
#     image_paths = []
#     for ext in valid_exts:
#         image_paths.extend(glob.glob(os.path.join(input_dir, ext)))
    
#     print(f"[INFO] Found {len(image_paths)} images in '{input_dir}'")
    
#     for path in image_paths:
#         try:
#             img = Image.open(path)
#             filename = os.path.basename(path)
#             yield {"preview": img, "id": filename}
#         except Exception as e:
#             print(f"[WARN] Failed to load {path}: {e}")

# # ================= 4. Main =================

# def main():
#     args = get_args()
#     os.makedirs(OUTPUT_DIR, exist_ok=True)
    
#     print(f"[INFO] Mode: {args.mode}")
#     print(f"[INFO] Using Device: CUDA")
    
#     print(f"[INFO] Loading Base Model: {BASE_MODEL_ID}...")
#     model = AutoModelForImageTextToText.from_pretrained(
#         BASE_MODEL_ID,
#         torch_dtype=torch.bfloat16,
#         attn_implementation="flash_attention_2", 
#         device_map="auto"
#     )
#     processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)

#     print(f"[INFO] Loading LoRA from: {LORA_PATH}...")
#     model = PeftModel.from_pretrained(model, LORA_PATH)
    
#     if args.mode == "dataset":
#         print(f"[INFO] Streaming dataset: {DATASET_ID}...")
#         ds = load_dataset(DATASET_ID, split="train", streaming=True)
#         data_iterable = ds
#         limit = args.num_images
#     else:
#         print(f"[INFO] Loading local images from: {LOCAL_INPUT_DIR}...")
#         if not os.path.exists(LOCAL_INPUT_DIR):
#             print(f"[ERROR] Directory '{LOCAL_INPUT_DIR}' not found!")
#             return
#         data_iterable = load_local_images(LOCAL_INPUT_DIR)
#         limit = 99999

#     results_accumulator = []

#     print(f"[INFO] Starting inference...")
    
#     for i, example in enumerate(data_iterable):
#         if args.mode == "dataset" and i >= limit:
#             break
            
#         image = example['preview']
#         img_id = str(example.get('id', f'img_{i}'))
        
#         safe_id = os.path.splitext(img_id)[0]
#         safe_id = "".join([c for c in safe_id if c.isalnum() or c in ('-','_')])
        
#         print(f"\n--- Processing Image {i+1} (ID: {safe_id}) ---")
        
#         if image.mode != "RGB": image = image.convert("RGB")
        
#         original_size = image.size 
#         processed_image, was_resized, orig_dims = resize_image_smart(image)
#         processed_size = processed_image.size
        
#         messages = [{
#             "role": "user", 
#             "content": [
#                 {"type": "image", "image": processed_image}, 
#                 {"type": "text", "text": PROMPT_TEXT}
#             ]
#         }]
        
#         text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#         image_inputs, video_inputs = process_vision_info(messages)
        
#         inputs = processor(
#             text=[text_input],
#             images=image_inputs,
#             videos=video_inputs,
#             padding=True,
#             return_tensors="pt",
#         ).to("cuda")
        
#         generated_ids = model.generate(**inputs, max_new_tokens=1440)
#         generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
#         output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]
        
#         parsed_boxes = parse_fine_tuned_json(output_text, processed_size[0], processed_size[1])
        
#         prefix = "dataset" if args.mode == "dataset" else "local"
#         img_filename = os.path.join(OUTPUT_DIR, f"{prefix}_{safe_id}_viz.png")
#         visualize_result(processed_image, parsed_boxes, img_filename)

#         final_boxes = scale_boxes_to_original(
#             parsed_boxes, 
#             orig_dims[0], orig_dims[1], 
#             processed_size[0], processed_size[1]
#         )

#         # === CLEAN UP FOR JSON ===
#         clean_json_boxes = []
#         for box in final_boxes:
#             clean_json_boxes.append({
#                 "bbox": box["bbox"],
#                 "layer_id": box["layer_id"]
#             })

#         result_entry = {
#             "id": safe_id,
#             "original_filename": img_id,
#             "original_size": {"width": orig_dims[0], "height": orig_dims[1]},
#             "parsed_layers": clean_json_boxes 
#         }
#         results_accumulator.append(result_entry)

#     if args.mode == "local":
#         json_output_path = os.path.join(OUTPUT_DIR, "all_results.json")
#         with open(json_output_path, "w", encoding="utf-8") as f:
#             json.dump(results_accumulator, f, indent=4, ensure_ascii=False)
#         print(f"\n[DONE] Saved aggregated JSON results to '{json_output_path}'")
        
#     print(f"[DONE] All visualization results saved to '{OUTPUT_DIR}'.")

# if __name__ == "__main__":
#     main()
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

# ================= 1. Configuration =================
BASE_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
DATASET_ID = "WalkerHsu/DLCV2025_final_project_piccollage"

# Threshold: if shortest edge < 541, resize 2x
MIN_RESOLUTION = 541

PROMPT_TEXT = (
    "Perform layer decomposition on this image. "
    "Detect all layout elements and output their bounding boxes followed by their layer index (e.g., L0, L1) in json format. "
    "L0 represents the background/bottom layer. Higher indices indicate elements stacked on top."
)

# ================= 2. Tools =================

def get_args():
    parser = argparse.ArgumentParser(description="Qwen-VL Inference Switcher")
    parser.add_argument("--lora_path", type=str, 
                        default="./Qwen-VL-Series-Finetune/output/testing_lora/checkpoint-2000",
                        help="Path to the trained LoRA adapter")
    parser.add_argument("--output_dir", type=str, 
                        default="inference_results_lora_test_2000",
                        help="Directory to save visualization and JSON results")
    parser.add_argument("--input_dir", type=str, 
                        default="input",
                        help="source images directory")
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

def resize_image_smart(image, min_size=MIN_RESOLUTION):
    """
    If the shortest edge is smaller than min_size, resize dimensions by 2x.
    """
    w, h = image.size
    short_edge = min(w, h)
    
    if short_edge < min_size:
        new_w = w * 2
        new_h = h * 2
        print(f"[RESIZE] Image small ({w}x{h}). Scaling 2x to ({new_w}x{new_h})...")
        return image.resize((new_w, new_h), Image.LANCZOS), True, (w, h)
    
    return image, False, (w, h)

def parse_fine_tuned_json(output_text):
    """
    Parses the model output and returns normalized coordinates (0-1000).
    """
    results = []
    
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
                
                # Ensure we strictly return 0-1000 integers
                x1_n, y1_n, x2_n, y2_n = int(x1_n), int(y1_n), int(x2_n), int(y2_n)

                layer_str = item.get("layer_index", "L0")
                try:
                    clean_id = re.sub(r"[^0-9]", "", str(layer_str))
                    layer_id = int(clean_id) if clean_id else 0
                except ValueError:
                    layer_id = 0
                
                results.append({
                    "bbox": [x1_n, y1_n, x2_n, y2_n], # Storing normalized 0-1000
                    "label": str(layer_str),
                    "layer_id": layer_id
                })
        return results

    except Exception as e:
        print(f"[ERROR] Parsing Error: {e}")
        return []

def visualize_result(image, boxes, save_path):
    if image.mode != "RGB":
        image = image.convert("RGB")
    vis_img = image.copy()
    draw = ImageDraw.Draw(vis_img)
    w, h = vis_img.size
    
    if not boxes:
        print(f"[VIZ] No boxes found for {save_path}")
        vis_img.save(save_path)
        return

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    except:
        font = ImageFont.load_default()
    
    for box in boxes:
        # Convert 0-1000 normalized coordinates to pixels for visualization
        n_x1, n_y1, n_x2, n_y2 = box["bbox"]
        
        x1 = int(n_x1 / 1000 * w)
        y1 = int(n_y1 / 1000 * h)
        x2 = int(n_x2 / 1000 * w)
        y2 = int(n_y2 / 1000 * h)

        label = box.get("label", f"L{box['layer_id']}")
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
    print(f"[SUCCESS] Saved viz to {save_path}")

# ================= 3. Data Loading =================

def load_local_images(input_dir):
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

# ================= 4. Main =================

def main():
    args = get_args()
    LORA_PATH = args.lora_path
    OUTPUT_DIR = args.output_dir
    LOCAL_INPUT_DIR = args.input_dir
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"[INFO] Mode: {args.mode}")
    print(f"[INFO] Using Device: CUDA")
    
    print(f"[INFO] Loading Base Model: {BASE_MODEL_ID}...")
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2", 
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)

    print(f"[INFO] Loading LoRA from: {LORA_PATH}...")
    model = PeftModel.from_pretrained(model, LORA_PATH)
    
    if args.mode == "dataset":
        print(f"[INFO] Streaming dataset: {DATASET_ID}...")
        ds = load_dataset(DATASET_ID, split="train", streaming=True)
        data_iterable = ds
        limit = args.num_images
    else:
        print(f"[INFO] Loading local images from: {LOCAL_INPUT_DIR}...")
        if not os.path.exists(LOCAL_INPUT_DIR):
            print(f"[ERROR] Directory '{LOCAL_INPUT_DIR}' not found!")
            return
        data_iterable = load_local_images(LOCAL_INPUT_DIR)
        limit = 99999

    results_accumulator = []

    print(f"[INFO] Starting inference...")
    
    for i, example in enumerate(data_iterable):
        if args.mode == "dataset" and i >= limit:
            break
            
        image = example['preview']
        img_id = str(example.get('id', f'img_{i}'))
        
        safe_id = os.path.splitext(img_id)[0]
        safe_id = "".join([c for c in safe_id if c.isalnum() or c in ('-','_')])
        
        print(f"\n--- Processing Image {i+1} (ID: {safe_id}) ---")
        
        if image.mode != "RGB": image = image.convert("RGB")
        
        original_size = image.size 
        processed_image, was_resized, orig_dims = resize_image_smart(image)
        # processed_size is unused for box calculation now, but used for inference context
        
        messages = [{
            "role": "user", 
            "content": [
                {"type": "image", "image": processed_image}, 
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
        
        generated_ids = model.generate(**inputs, max_new_tokens=2048)
        generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]
        
        preview_text = output_text.strip()
        if len(preview_text) > 300:
            print(f"[Raw Output Preview]: {preview_text[:300]} ... (truncated)")
        else:
            print(f"[Raw Output]: {preview_text}")
        # Get boxes in 0-1000 format directly
        parsed_boxes = parse_fine_tuned_json(output_text)
        
        # Visualize (calculates pixel coordinates internally using processed_image size)
        prefix = "dataset" if args.mode == "dataset" else "local"
        img_filename = os.path.join(OUTPUT_DIR, f"{prefix}_{safe_id}_viz.png")
        visualize_result(processed_image, parsed_boxes, img_filename)

        # Prepare Clean JSON with 0-1000 coordinates
        clean_json_boxes = []
        for box in parsed_boxes:
            clean_json_boxes.append({
                "bbox": box["bbox"], # This is [0-1000, 0-1000, 0-1000, 0-1000]
                "layer_id": box["layer_id"]
            })

        result_entry = {
            "id": safe_id,
            "original_filename": img_id,
            "original_size": {"width": orig_dims[0], "height": orig_dims[1]},
            "parsed_layers": clean_json_boxes 
        }
        results_accumulator.append(result_entry)

    if args.mode == "local":
        json_output_path = os.path.join(OUTPUT_DIR, "all_results.json")
        with open(json_output_path, "w", encoding="utf-8") as f:
            json.dump(results_accumulator, f, indent=4, ensure_ascii=False)
        print(f"\n[DONE] Saved aggregated JSON results to '{json_output_path}'")
        
    print(f"[DONE] All visualization results saved to '{OUTPUT_DIR}'.")

if __name__ == "__main__":
    main()