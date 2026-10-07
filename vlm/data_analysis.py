import os
import glob
import argparse
import statistics
from PIL import Image
from tqdm import tqdm

def get_args():
    parser = argparse.ArgumentParser(description="Analyze PNG image dimensions in a folder.")
    parser.add_argument("--folder", type=str, default="inputs", help="Path to the folder containing .png images")
    parser.add_argument("--min_threshold", type=int, default=336, help="Warning threshold for short edge (Qwen patch limit)")
    return parser.parse_args()

def analyze_folder(folder_path, min_threshold):
    # match .png and .PNG
    files = glob.glob(os.path.join(folder_path, "*.[pP][nN][gG]")) + \
            glob.glob(os.path.join(folder_path, "*.[jJ][pP][gG]"))
            
    if not files:
        print(f"[ERROR] No images found in '{folder_path}'")
        return

    print(f"[INFO] Found {len(files)} images. Analyzing dimensions...")

    widths = []
    heights = []
    areas = []  # total pixels per image
    short_edges = []
    
    # track extreme values
    too_small_files = []
    
    for f_path in tqdm(files):
        try:
            with Image.open(f_path) as img:
                w, h = img.size
                widths.append(w)
                heights.append(h)
                areas.append(w * h)
                short_edge = min(w, h)
                short_edges.append(short_edge)
                
                # flag images that are too small for Qwen-VL
                if short_edge < min_threshold:
                    too_small_files.append((os.path.basename(f_path), w, h))
                    
        except Exception as e:
            print(f"[WARN] Could not open {f_path}: {e}")

    if not widths:
        print("[ERROR] No valid images processed.")
        return

    # --- summary ---
    print("\n" + "="*40)
    print("Image Dimension Statistics")
    print("="*40)
    print(f"Total Images: {len(widths)}")
    print("-" * 40)
    
    print(f"Width  (Min / Avg / Max): {min(widths):4d} / {statistics.mean(widths):.1f} / {max(widths):4d}")
    print(f"Height (Min / Avg / Max): {min(heights):4d} / {statistics.mean(heights):.1f} / {max(heights):4d}")
    print(f"Short Edge (Avg)      : {statistics.mean(short_edges):.1f} px")
    print(f"Total Pixels (Avg)    : {statistics.mean(areas):.0f} (approx {int(statistics.mean(areas)**0.5)} x {int(statistics.mean(areas)**0.5)})")
    
    print("-" * 40)
    print("Risk Analysis (for Qwen-VL)")
    
    # check against Qwen's patch-size limit
    if too_small_files:
        print(f"[WARNING] Found {len(too_small_files)} images with short edge < {min_threshold}px:")
        for name, w, h in too_small_files[:10]:  # list the first 10
            print(f"  - {name}: {w}x{h}")
        if len(too_small_files) > 10:
            print(f"  ... and {len(too_small_files)-10} more.")
        print(">> Suggestion: upscale these images with smart_resize before inference.")
    else:
        print(f"[OK] All images have short edge >= {min_threshold}px. Good for model input.")

    # check whether max_pixels needs adjusting
    max_area = max(areas)
    print(f"\n>> Suggested training arguments (finetune.sh):")
    print(f"   --image_max_pixels {max_area}  (Covering largest image)")
    # suggested min_pixels (typically 256 tokens * 28 * 28)
    print(f"   --image_min_pixels {min(256*28*28, min(areas))}")

if __name__ == "__main__":
    args = get_args()
    if os.path.exists(args.folder):
        analyze_folder(args.folder, args.min_threshold)
    else:
        print(f"[ERROR] Folder '{args.folder}' does not exist.")