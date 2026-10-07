import json
import re
import os

# ================= settings =================
JSON_PATH = "./piccollage_qwen_ft.json"  # input file
OUTPUT_PATH = "./piccollage_qwen_ft_filtered1.json"  # output file
MAX_LAYER_INDEX = 30  
# =======================================

def extract_max_layer(gpt_value):
    """
    Parse the largest layer index from the assistant response string.
    """
    try:
        data = json.loads(gpt_value)
        
        max_layer = -1
        if isinstance(data, list):
            for item in data:
                layer_str = item.get("layer_index", "L0")
                try:
                    num_match = re.search(r'\d+', str(layer_str))
                    if num_match:
                        layer_idx = int(num_match.group())
                        if layer_idx > max_layer:
                            max_layer = layer_idx
                except:
                    pass
                    
        return max_layer
        
    except json.JSONDecodeError:
        layers = re.findall(r'"layer_index":\s*"L(\d+)"', gpt_value)
        if layers:
            return max([int(l) for l in layers])
        return -1

def main():
    if not os.path.exists(JSON_PATH):
        print(f"[ERROR] File not found: {JSON_PATH}")
        return

    print(f"[INFO] Loading {JSON_PATH} ...")
    with open(JSON_PATH, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    print(f"[INFO] Original dataset size: {len(dataset)} images")

    filtered_dataset = []
    removed_count = 0
    
    for item in dataset:
        gpt_response = ""
        for turn in item.get("conversations", []):
            if turn["from"] == "gpt":
                gpt_response = turn["value"]
                break
        
        max_l = extract_max_layer(gpt_response)
        
        # keep samples with max_layer_index <= 39
        if max_l <= MAX_LAYER_INDEX:
            filtered_dataset.append(item)
        else:
            removed_count += 1
            print(f"[REMOVED] Image with max layer L{max_l}")

    # save the filtered data
    print(f"\n[INFO] Saving filtered dataset to {OUTPUT_PATH} ...")
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(filtered_dataset, f, ensure_ascii=False, indent=2)

    print("\n" + "="*40)
    print(f"Filtering Complete")
    print("="*40)
    print(f"Original: {len(dataset)} images")
    print(f"Removed:  {removed_count} images (layers > L{MAX_LAYER_INDEX})")
    print(f"Kept:     {len(filtered_dataset)} images")
    print(f"Output:   {OUTPUT_PATH}")
    print("="*40)

if __name__ == "__main__":
    main()
