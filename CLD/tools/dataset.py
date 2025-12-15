import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from datasets import load_dataset, concatenate_datasets
import torchvision.transforms as T
from collections import defaultdict
from tools.crello_utils import prepare_layers_from_crello_sample
import json
import os

def collate_fn(batch):
    pixels_RGBA = [torch.stack(item["pixel_RGBA"]) for item in batch]  # [L, C, H, W]
    pixels_RGB  = [torch.stack(item["pixel_RGB"])  for item in batch]  # [L, C, H, W]
    pixels_RGBA = torch.stack(pixels_RGBA)  # [B, L, C, H, W]
    pixels_RGB  = torch.stack(pixels_RGB)   # [B, L, C, H, W]

    return {
        "pixel_RGBA": pixels_RGBA,
        "pixel_RGB": pixels_RGB,
        "whole_img": [item["whole_img"] for item in batch],
        "caption": [item["caption"] for item in batch],
        "height": [item["height"] for item in batch],
        "width": [item["width"] for item in batch],
        "layout": [item["layout"] for item in batch],
    }

class LayoutTrainDataset(Dataset):
    def __init__(self, data_dir, split="train"):
        full_dataset = load_dataset(
            "artplus/PrismLayersPro",
            cache_dir=data_dir,
        )
        full_dataset = concatenate_datasets(list(full_dataset.values()))

        if "style_category" not in full_dataset.column_names:
            raise ValueError("Dataset must contain a 'style_category' field to split by class.")

        categories = np.array(full_dataset["style_category"])
        category_to_indices = defaultdict(list)
        for i, cat in enumerate(categories):
            category_to_indices[cat].append(i)

        subsets = []
        for cat, indices in category_to_indices.items():
            total_len = len(indices)
            idx_90 = int(total_len * 0.9)
            idx_95 = int(total_len * 0.95)

            if split == "train":
                selected_idx = indices[:idx_90]
            elif split == "test":
                selected_idx = indices[idx_90:idx_95]
            elif split == "val":
                selected_idx = indices[idx_95:]
            else:
                raise ValueError("split must be 'train', 'val', or 'test'")

            subsets.append(full_dataset.select(selected_idx))

        self.dataset = concatenate_datasets(subsets)
        self.to_tensor = T.ToTensor()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        def rgba2rgb(img_RGBA):
            img_RGB = Image.new("RGB", img_RGBA.size, (128, 128, 128))
            img_RGB.paste(img_RGBA, mask=img_RGBA.split()[3])
            return img_RGB

        def get_img(x):
            if isinstance(x, str):
                img_RGBA = Image.open(x).convert("RGBA")
                img_RGB = rgba2rgb(img_RGBA)
            else:
                img_RGBA = x.convert("RGBA")
                img_RGB = rgba2rgb(img_RGBA)
            return img_RGBA, img_RGB

        whole_img_RGBA, whole_img_RGB = get_img(item["whole_image"])
        whole_cap = item["whole_caption"]
        W, H = whole_img_RGBA.size
        base_layout = [0, 0, W - 1, H - 1]

        layer_image_RGBA = [self.to_tensor(whole_img_RGBA)]
        layer_image_RGB  = [self.to_tensor(whole_img_RGB)]
        layout = [base_layout]

        base_img_RGBA, base_img_RGB = get_img(item["base_image"])
        layer_image_RGBA.append(self.to_tensor(base_img_RGBA))
        layer_image_RGB.append(self.to_tensor(base_img_RGB))
        layout.append(base_layout)

        layer_count = item["layer_count"]
        for i in range(layer_count):
            key = f"layer_{i:02d}"
            img_RGBA, img_RGB = get_img(item[key])
            
            w0, h0, w1, h1 = item[f"{key}_box"]

            canvas_RGBA = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            canvas_RGB = Image.new("RGB", (W, H), (128, 128, 128))

            W_img, H_img = w1 - w0, h1 - h0
            if img_RGBA.size != (W_img, H_img):
                img_RGBA = img_RGBA.resize((W_img, H_img), Image.LANCZOS)
                img_RGB  = img_RGB.resize((W_img, H_img), Image.LANCZOS)

            canvas_RGBA.paste(img_RGBA, (w0, h0), img_RGBA)
            canvas_RGB.paste(img_RGB, (w0, h0))

            layer_image_RGBA.append(self.to_tensor(canvas_RGBA))
            layer_image_RGB.append(self.to_tensor(canvas_RGB))
            layout.append([w0, h0, w1, h1])

        return {
            "pixel_RGBA": layer_image_RGBA,
            "pixel_RGB": layer_image_RGB,
            "whole_img": whole_img_RGB,
            "caption": whole_cap,
            "height": H,
            "width": W,
            "layout": layout,
        }
    
class PicCollageDataset(Dataset):
    def __init__(self, split="train"):
        self.dataset = load_dataset("WalkerHsu/DLCV2025_final_project_piccollage", split=split)
        self.to_tensor = T.ToTensor()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        # 輔助函式：處理 RGBA 轉 RGB (背景填灰)
        def rgba2rgb(img_RGBA):
            img_RGB = Image.new("RGB", img_RGBA.size, (128, 128, 128))
            img_RGB.paste(img_RGBA, mask=img_RGBA.split()[3])
            return img_RGB

        # 輔助函式：讀取圖片
        def get_img(x):
            if isinstance(x, str):
                img_RGBA = Image.open(x).convert("RGBA")
            else:
                img_RGBA = x.convert("RGBA")
            img_RGB = rgba2rgb(img_RGBA)
            return img_RGBA, img_RGB

        # 1. 處理 Whole Image (Preview)
        whole_img_RGBA, whole_img_RGB = get_img(item["preview"])
        
        # 取得原始 preview 的尺寸
        W_preview, H_preview = whole_img_RGBA.size
        
        # 【重要修正 A】: 確保長寬是 32 的倍數 (DiT/VAE 模型需求)
        # 我們微調 preview 的尺寸，讓它能被 32 整除
        target_W = (W_preview // 32) * 32
        target_H = (H_preview // 32) * 32
        
        # 如果尺寸不是 32 倍數，進行微幅 Resize
        if (target_W != W_preview) or (target_H != H_preview):
            whole_img_RGBA = whole_img_RGBA.resize((target_W, target_H), Image.LANCZOS)
            whole_img_RGB = whole_img_RGB.resize((target_W, target_H), Image.LANCZOS)
            
        # 這是我們統一的目標畫布尺寸
        W, H = target_W, target_H

        # 取得原始 Canvas 資訊 (用來計算 Bbox 縮放比例)
        # 因為 preview 圖可能跟 canvas_width/height 不一樣大
        orig_canvas_H = item["canvas_height"]
        orig_canvas_W = item["canvas_width"]
        
        scale_w = W / orig_canvas_W
        scale_h = H / orig_canvas_H

        # 2. 初始化列表 (放入底圖)
        # 注意：這裡的 base_layout 也要用新尺寸
        base_layout = [0, 0, W - 1, H - 1] 

        layer_image_RGBA = [self.to_tensor(whole_img_RGBA)]
        layer_image_RGB  = [self.to_tensor(whole_img_RGB)]
        layout = [base_layout]

        # 3. 迴圈處理各個圖層
        for layer, bounding_box in prepare_layers_from_crello_sample(item):
            # 讀取原始素材小圖
            elem_RGBA, elem_RGB = get_img(layer)
            
            # 取得原始 BBox
            w0, h0, w1, h1 = bounding_box
            
            # 【重要修正 B】: 將 BBox 映射到我們的新畫布尺寸 (W, H)
            new_w0 = int(w0 * scale_w)
            new_h0 = int(h0 * scale_h)
            new_w1 = int(w1 * scale_w)
            new_h1 = int(h1 * scale_h)
            
            # 計算素材在畫面上的實際大小
            elem_w = new_w1 - new_w0
            elem_h = new_h1 - new_h0
            
            # 防呆：如果縮放後尺寸 <= 0，跳過
            if elem_w <= 0 or elem_h <= 0:
                continue

            # 將素材 Resize 到正確大小
            if elem_RGBA.size != (elem_w, elem_h):
                elem_RGBA = elem_RGBA.resize((elem_w, elem_h), Image.LANCZOS)
                elem_RGB = elem_RGB.resize((elem_w, elem_h), Image.LANCZOS)

            # 【核心修正 C】: 建立全尺寸透明畫布，並貼上素材
            # 這樣每個圖層輸出的 Tensor 都是 [C, H, W]，stack 就不會報錯
            canvas_RGBA = Image.new("RGBA", (W, H), (0, 0, 0, 0)) # 全透明背景
            canvas_RGB = Image.new("RGB", (W, H), (128, 128, 128)) # 灰色背景 (給 RGB 通道用)
            
            # 貼上圖片 (注意使用 mask 確保去背效果)
            canvas_RGBA.paste(elem_RGBA, (new_w0, new_h0), elem_RGBA)
            canvas_RGB.paste(elem_RGB, (new_w0, new_h0)) # RGB 層通常直接貼

            # 加入列表
            layer_image_RGBA.append(self.to_tensor(canvas_RGBA))
            layer_image_RGB.append(self.to_tensor(canvas_RGB))
            layout.append([new_w0, new_h0, new_w1, new_h1])

        return {
            "pixel_RGBA": layer_image_RGBA, # 修正後，這裡所有 Tensor 形狀都是 [4, H, W]
            "pixel_RGB": layer_image_RGB,   # 修正後，這裡所有 Tensor 形狀都是 [3, H, W]
            "whole_img": whole_img_RGB,
            "caption": "",
            "height": H,
            "width": W,
            "layout": layout, 
        }
    
class PicCollageTestingDataset(Dataset):
    def __init__(self, image_root, json_file):
        self.image_root = image_root
        self.dataset = json.load(json_file)
        self.to_tensor = T.ToTensor()
        self.min_resolution = 541
    def resize_image_smart(self, image, min_size=541):
        """
        If the shortest edge is smaller than min_size, resize dimensions by 2x.
        """
        w, h = image.size
        short_edge = min(w, h)
        
        if short_edge < min_size:
            w = w * 2
            h = h * 2
        
        return (w, h)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        # 輔助函式：處理 RGBA 轉 RGB (背景填灰)
        def rgba2rgb(img_RGBA):
            img_RGB = Image.new("RGB", img_RGBA.size, (128, 128, 128))
            img_RGB.paste(img_RGBA, mask=img_RGBA.split()[3])
            return img_RGB

        # 輔助函式：讀取圖片
        def get_img(x):
            if isinstance(x, str):
                img_RGBA = Image.open(x).convert("RGBA")
            else:
                img_RGBA = x.convert("RGBA")
            img_RGB = rgba2rgb(img_RGBA)
            return img_RGBA, img_RGB
        
        bounding_boxes = sorted(item["parsed_layers"], key=lambda item: item["layer_id"])

        # 1. 處理 Whole Image
        filename =item["original_filename"]
        image_path = os.path.join(self.image_root, filename)
        whole_img_RGBA, whole_img_RGB = get_img(image_path)

        
        
        # 取得原始 image 的尺寸
        orig_canvas_W, orig_canvas_H = whole_img_RGBA.size

        target_W, target_H = self.resize_image_smart(whole_img_RGBA)
        
        # 【重要修正 A】: 確保長寬是 32 的倍數 (DiT/VAE 模型需求)
        # 我們微調 preview 的尺寸，讓它能被 32 整除
        target_W = (target_W // 32) * 32
        target_H = (target_H // 32) * 32
        
        # 如果尺寸不是 32 倍數，進行微幅 Resize
        if (target_W != W) or (target_H != orig_canvas_H):
            H = whole_img_RGBA.resize((target_W, target_H), Image.LANCZOS)
            whole_img_RGB = whole_img_RGB.resize((target_W, target_H), Image.LANCZOS)
            
        # 這是我們統一的目標畫布尺寸
        W, H = target_W, target_H

        # 計算縮放比例 (bbox input range (0, 1000))
        scale_w = W / 1000
        scale_h = H / 1000

        # 2. 初始化列表 (放入底圖)
        # 注意：這裡的 base_layout 也要用新尺寸
        w0, h0, w1, h1 = bounding_boxes[0], bounding_boxes[1], bounding_boxes[2], bounding_boxes[3]
        base_layout = [0, 0, W - 1, H - 1]
        layout = [base_layout]
        if (0, 0, 1000, 1000) == (w0, h0, w1, h1):
            bounding_boxes = bounding_boxes[1:]
            layout = []

        # 3. 迴圈處理各個圖層
        for bounding_box in bounding_boxes:
            # 取得原始 BBox
            w0, h0, w1, h1 = bounding_box[0], bounding_box[1], bounding_box[2], bounding_box[3]
            
            # 【重要修正 B】: 將 BBox 映射到我們的新畫布尺寸 (W, H)
            new_w0 = int(w0 * scale_w)
            new_h0 = int(h0 * scale_h)
            new_w1 = int(w1 * scale_w)
            new_h1 = int(h1 * scale_h)
            
            # 計算素材在畫面上的實際大小
            elem_w = new_w1 - new_w0
            elem_h = new_h1 - new_h0
            
            # 防呆：如果縮放後尺寸 <= 0，跳過
            if elem_w <= 0 or elem_h <= 0:
                continue

            # 加入列表
            layout.append([new_w0, new_h0, new_w1, new_h1])

        return {
            "whole_img": whole_img_RGB,
            "caption": "",
            "height": H,
            "width": W,
            "layout": layout, 
            "orig_size": (orig_canvas_W, orig_canvas_H),
            "filename": filename
        }