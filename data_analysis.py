import json
import re
import os
import numpy as np
from collections import Counter
import matplotlib.pyplot as plt

# ================= 設定 =================
JSON_PATH = "./piccollage_qwen_ft_filtered.json"  # 你的訓練資料路徑
# =======================================

def extract_max_layer(gpt_value):
    """
    從 GPT 的回應字串中解析出最大的 Layer Index
    輸入範例: '[{"layer_index": "L0"}, {"layer_index": "L5"}]'
    輸出: 5
    """
    try:
        # 1. 嘗試直接解析 JSON 字串
        data = json.loads(gpt_value)
        
        max_layer = -1
        if isinstance(data, list):
            for item in data:
                # 取得 "L0", "L5" 字串
                layer_str = item.get("layer_index", "L0")
                
                # 提取數字 (移除 'L')
                # 處理可能的例外狀況 (例如沒有 L 或格式錯誤)
                try:
                    # 使用 Regex 只抓數字部分
                    num_match = re.search(r'\d+', str(layer_str))
                    if num_match:
                        layer_idx = int(num_match.group())
                        if layer_idx > max_layer:
                            max_layer = layer_idx
                except:
                    pass
                    
        return max_layer
        
    except json.JSONDecodeError:
        # 如果 JSON 解析失敗，嘗試用 Regex 暴力搜尋 "L數字"
        # 這對應有些資料可能格式稍微跑掉的情況
        layers = re.findall(r'"layer_index":\s*"L(\d+)"', gpt_value)
        if layers:
            return max([int(l) for l in layers])
        return -1

def main():
    if not os.path.exists(JSON_PATH):
        print(f"[ERROR] 找不到檔案: {JSON_PATH}")
        return

    print(f"[INFO] Loading {JSON_PATH} ...")
    with open(JSON_PATH, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    print(f"[INFO] Analyzing {len(dataset)} images...")

    layer_counts = []
    error_count = 0
    
    for item in dataset:
        # 找到 GPT 的回答
        gpt_response = ""
        for turn in item.get("conversations", []):
            if turn["from"] == "gpt":
                gpt_response = turn["value"]
                break
        
        if not gpt_response:
            continue

        # 計算該圖的最大層數
        max_l = extract_max_layer(gpt_response)
        
        if max_l >= 0:
            # 層數 = Index + 1 (因為 L0 是第一層)
            # 例如 L5 代表有 0,1,2,3,4,5 共 6 層
            layer_counts.append(max_l + 1) 
        else:
            error_count += 1

    # --- 統計結果 ---
    if not layer_counts:
        print("[WARN] 沒有找到有效的層數資料。")
        return

    layer_counts = np.array(layer_counts)
    
    print("\n" + "="*40)
    print(f"📊 Dataset Layer Statistics")
    print("="*40)
    print(f"Total Images Processed: {len(dataset)}")
    print(f"Valid Samples: {len(layer_counts)}")
    print(f"Parse Errors/Empty: {error_count}")
    print("-" * 40)
    print(f"Min Layers: {np.min(layer_counts)} (Max Index: L{np.min(layer_counts)-1})")
    print(f"Max Layers: {np.max(layer_counts)} (Max Index: L{np.max(layer_counts)-1})")
    print(f"Avg Layers: {np.mean(layer_counts):.2f}")
    print(f"Median Layers: {np.median(layer_counts)}")
    print("="*40)

    # --- 分佈詳情 ---
    print("\n[Layer Count Distribution]")
    # 統計每個層數出現幾次
    counter = Counter(layer_counts)
    # 排序 (層數少 -> 層數多)
    for num_layers in sorted(counter.keys()):
        count = counter[num_layers]
        percentage = (count / len(layer_counts)) * 100
        # 繪製簡單的文字長條圖
        bar = "|" * int(percentage / 2) 
        print(f"Layer Count {num_layers:2d} (Max L{num_layers-1:2d}): {count:5d} images ({percentage:5.2f}%) {bar}")

if __name__ == "__main__":
    main()