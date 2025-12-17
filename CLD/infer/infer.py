import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch
import time

# 檢查 CUDA 是否可用
print(f"CUDA available: {torch.cuda.is_available()}")

# 檢查當前設備名稱
if torch.cuda.is_available():
    print(f"Device name: {torch.cuda.get_device_name(0)}")
import numpy as np
import torch
import argparse
from PIL import Image
from diffusers import FluxTransformer2DModel
from diffusers.configuration_utils import FrozenDict
from torch.utils.data import DataLoader

from models.multiLayer_adapter import MultiLayerAdapter
from models.mmdit import CustomFluxTransformer2DModel
from models.pipeline import CustomFluxPipeline, CustomFluxPipelineCfgLayer
from models.transp_vae import AutoencoderKLTransformerTraining as CustomVAE
from tools.tools import load_config, seed_everything
from tools.dataset import LayoutTrainDataset, PicCollageDataset, PicCollageTestingDataset, collate_fn
from tools.crello_utils import convert_alpha_to_binary


def get_cache_dir(config):
    """Generate a cache directory path based on config."""
    cache_base = config.get('pipeline_cache_dir', '/workspace/final-project-challenge-2-linuswillcarry/CLD/infer/pipeline_cache')
    return cache_base


def save_pipeline_cache(pipeline, multiLayer_adapter, transformer, config):
    """Save the initialized pipeline components to cache."""
    cache_dir = get_cache_dir(config)
    os.makedirs(cache_dir, exist_ok=True)
    
    print(f"[INFO] Saving pipeline cache to {cache_dir}...", flush=True)
    start = time.time()
    
    # Save transformer state dict (with fused LoRA)
    torch.save(transformer.state_dict(), os.path.join(cache_dir, "transformer_fused.pth"))
    
    # Save multiLayer_adapter state dict (with fused LoRA)
    torch.save(multiLayer_adapter.state_dict(), os.path.join(cache_dir, "multilayer_adapter_fused.pth"))
    
    # Save a marker file to indicate cache is complete
    with open(os.path.join(cache_dir, "cache_info.txt"), "w") as f:
        f.write(f"cached_at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"max_layer_num: {config['max_layer_num']}\n")
    
    print(f"[INFO] Pipeline cache saved. ({time.time() - start:.2f}s)", flush=True)

def load_pipeline_from_cache(config):
    cache_dir = get_cache_dir(config)
    cache_marker = os.path.join(cache_dir, "cache_info.txt")
    
    if not os.path.exists(cache_marker):
        return None
    
    print(f"[INFO] Found pipeline cache at {cache_dir}, loading...", flush=True)
    import gc 
    timings = {} # 【已補上】初始化計時字典

    try:
        # 1. 建立 Transformer 空殼
        start = time.time()
        print("[INFO] Building Transformer skeleton...", flush=True)
        transformer_orig = FluxTransformer2DModel.from_pretrained(
            config.get('transformer_varient', config['pretrained_model_name_or_path']),
            subfolder="" if 'transformer_varient' in config else "transformer",
            torch_dtype=torch.bfloat16,
            cache_dir=config.get('cache_dir', None),
            local_files_only=True, 
        )
        mmdit_config = dict(transformer_orig.config)
        mmdit_config["_class_name"] = "CustomSD3Transformer2DModel"
        mmdit_config["max_layer_num"] = config['max_layer_num']
        mmdit_config = FrozenDict(mmdit_config)
        del transformer_orig
        gc.collect()

        transformer = CustomFluxTransformer2DModel.from_config(mmdit_config).to(dtype=torch.bfloat16).to("cuda")
        timings['build_transformer_skeleton'] = time.time() - start # 計時結束

        # 2. 載入 "已 Fused" 的權重
        start = time.time()
        print("[INFO] Loading fused weights to CPU RAM first...", flush=True)
        state_dict = torch.load(os.path.join(cache_dir, "transformer_fused.pth"), map_location="cpu")
        
        print("[INFO] Copying weights from CPU to GPU...", flush=True)
        missing, unexpected = transformer.load_state_dict(state_dict, strict=False)
        
        del state_dict
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        timings['load_fused_transformer_weights'] = time.time() - start # 計時結束

        print("[INFO] Transformer loaded (Fused).", flush=True)
        
        # 3. 載入 Adapter
        start = time.time()
        print("[INFO] Loading Adapter...", flush=True)
        multiLayer_adapter = MultiLayerAdapter.from_pretrained(config['pretrained_adapter_path']).to(torch.bfloat16).to("cuda")
        adapter_state = torch.load(os.path.join(cache_dir, "multilayer_adapter_fused.pth"), map_location="cpu")
        multiLayer_adapter.load_state_dict(adapter_state, strict=False)
        del adapter_state
        gc.collect()
        
        multiLayer_adapter.set_layerPE(transformer.layer_pe, transformer.max_layer_num)
        timings['load_fused_adapter_weights'] = time.time() - start # 計時結束
        
        # 4. 組裝 Pipeline
        start = time.time()
        pipeline = CustomFluxPipelineCfgLayer.from_pretrained(
            config['pretrained_model_name_or_path'],
            transformer=transformer,
            torch_dtype=torch.bfloat16,
            cache_dir=config.get('cache_dir', None),
            local_files_only=True,
        ).to("cuda")
        pipeline.set_multiLayerAdapter(multiLayer_adapter)
        timings['init_pipeline'] = time.time() - start # 計時結束
        
        print("[INFO] Pipeline loaded from cache (LoRA is already fused).", flush=True)

        total_time = sum(timings.values())
        print("\n[INFO] ===== Pipeline Cache Load Timing Summary =====", flush=True)
        for step, duration in timings.items():
            print(f"  {step}: {duration:.2f}s ({duration/total_time*100:.1f}%)", flush=True)
        print(f"  Total: {total_time:.2f}s", flush=True)
        print("=" * 55, flush=True)
            
        return pipeline
        
    except Exception as e:
        print(f"[WARNING] Failed to load from cache: {e}")
        return None
        
# Initialize pipeline
def initialize_pipeline(config):
    timings = {}
    
    start = time.time()
    print("[INFO] Loading pretrained Transformer model...", flush=True)
    transformer_orig = FluxTransformer2DModel.from_pretrained(
        config.get('transformer_varient', config['pretrained_model_name_or_path']),
        subfolder="" if 'transformer_varient' in config else "transformer",
        revision=config.get('revision', None),
        variant=config.get('variant', None),
        torch_dtype=torch.bfloat16,
        cache_dir=config.get('cache_dir', None),
    )
    timings['load_pretrained_transformer'] = time.time() - start
    print(f"[INFO] Successfully loaded pretrained Transformer model. ({timings['load_pretrained_transformer']:.2f}s)", flush=True)

    start = time.time()
    print("[INFO] Loading custom Transformer configuration...", flush=True)
    mmdit_config = dict(transformer_orig.config)
    mmdit_config["_class_name"] = "CustomSD3Transformer2DModel"
    mmdit_config["max_layer_num"] = config['max_layer_num']
    mmdit_config = FrozenDict(mmdit_config)

    print("[INFO] Initializing custom Transformer model...", flush=True)
    transformer = CustomFluxTransformer2DModel.from_config(mmdit_config).to(dtype=torch.bfloat16).to("cuda")
    timings['init_custom_transformer'] = time.time() - start
    print(f"[INFO] Successfully initialized custom Transformer model. ({timings['init_custom_transformer']:.2f}s)", flush=True)

    start = time.time()
    print("[INFO] Loading Transformer weights...", flush=True)
    missing_keys, unexpected_keys = transformer.load_state_dict(transformer_orig.state_dict(), strict=False)
    if missing_keys:
        print(f"[WARNING] Missing keys: {missing_keys}", flush=True)
    if unexpected_keys:
        print(f"[WARNING] Unexpected keys: {unexpected_keys}", flush=True)
    timings['load_transformer_weights'] = time.time() - start
    print(f"[INFO] Successfully loaded Transformer weights. ({timings['load_transformer_weights']:.2f}s)", flush=True)

    # Load LoRA weights
    if 'pretrained_lora_dir' in config:
        start = time.time()
        print("[INFO] Loading LoRA weights...", flush=True)
        lora_state_dict = CustomFluxPipeline.lora_state_dict(config['pretrained_lora_dir'])
        CustomFluxPipeline.load_lora_into_transformer(lora_state_dict, None, transformer)
        transformer.fuse_lora(safe_fusing=True)
        transformer.unload_lora()
        timings['load_pretrained_lora'] = time.time() - start
        print(f"[INFO] Successfully loaded and fused LoRA weights. ({timings['load_pretrained_lora']:.2f}s)", flush=True)

    if 'artplus_lora_dir' in config:
        start = time.time()
        print("[INFO] Loading LoRA weights...", flush=True)
        lora_state_dict = CustomFluxPipeline.lora_state_dict(config['artplus_lora_dir'])
        CustomFluxPipeline.load_lora_into_transformer(lora_state_dict, None, transformer)
        transformer.fuse_lora(safe_fusing=True)
        transformer.unload_lora()
        timings['load_artplus_lora'] = time.time() - start
        print(f"[INFO] Successfully loaded and fused LoRA weights. ({timings['load_artplus_lora']:.2f}s)", flush=True)

    # Load layer_pe weights
    start = time.time()
    layer_pe_path = os.path.join(config['layer_ckpt'], "layer_pe.pth")
    if os.path.exists(layer_pe_path):
        print("[INFO] Loading layer_pe weights...", flush=True)
        layer_pe = torch.load(layer_pe_path)
        missing_keys, unexpected_keys = transformer.load_state_dict(layer_pe, strict=False)
        if unexpected_keys:
            print(f"[WARNING] Unexpected keys in layer_pe: {unexpected_keys}", flush=True)
        timings['load_layer_pe'] = time.time() - start
        print(f"[INFO] Successfully loaded layer_pe weights. ({timings['load_layer_pe']:.2f}s)", flush=True)
    else:
        print(f"[WARNING] Could not find layer_pe weights file: {layer_pe_path}", flush=True)

    # Load MultiLayer-Adapter
    start = time.time()
    print("[INFO] Loading MultiLayer-Adapter weights...", flush=True)
    multiLayer_adapter = MultiLayerAdapter.from_pretrained(config['pretrained_adapter_path']).to(torch.bfloat16).to(torch.device("cuda"))
    timings['load_multilayer_adapter'] = time.time() - start
    print(f"[INFO] Successfully loaded MultiLayer-Adapter weights. ({timings['load_multilayer_adapter']:.2f}s)", flush=True)
    
    if 'adapter_lora_dir' in config:
        start = time.time()
        print("[INFO] Loading MultiLayer-Adapter LoRA weights...", flush=True)
        lora_state_dict = CustomFluxPipeline.lora_state_dict(config['adapter_lora_dir'])
        CustomFluxPipeline.load_lora_into_transformer(lora_state_dict, None, multiLayer_adapter)
        multiLayer_adapter.fuse_lora(safe_fusing=True)
        multiLayer_adapter.unload_lora()
        timings['load_adapter_lora'] = time.time() - start
        print(f"[INFO] Successfully loaded and fused MultiLayer-Adapter LoRA weights. ({timings['load_adapter_lora']:.2f}s)", flush=True)        
    multiLayer_adapter.set_layerPE(transformer.layer_pe, transformer.max_layer_num)

    start = time.time()
    print("[INFO] Initializing CustomFluxPipeline...", flush=True)
    pipeline_type = CustomFluxPipelineCfgLayer
    pipeline = pipeline_type.from_pretrained(
        config['pretrained_model_name_or_path'],
        transformer=transformer,
        revision=config.get('revision', None),
        variant=config.get('variant', None),
        torch_dtype=torch.bfloat16,
        cache_dir=config.get('cache_dir', None),
    ).to(torch.device("cuda"))
    pipeline.set_multiLayerAdapter(multiLayer_adapter)
    timings['init_pipeline'] = time.time() - start
    print(f"[INFO] Successfully initialized CustomFluxPipeline. ({timings['init_pipeline']:.2f}s)", flush=True)

    start = time.time()
    print("[INFO] Loading pipeline LoRA weights...", flush=True)
    pipeline.load_lora_weights(config['lora_ckpt'], adapter_name="layer")
    timings['load_pipeline_lora'] = time.time() - start
    print(f"[INFO] Successfully loaded pipeline LoRA weights. ({timings['load_pipeline_lora']:.2f}s)", flush=True)
    
    # Save to cache for future runs
    if config.get('use_pipeline_cache', True):
        save_pipeline_cache(pipeline, multiLayer_adapter, transformer, config)
    
    # Print timing summary
    total_time = sum(timings.values())
    print("\n[INFO] ===== Pipeline Initialization Timing Summary =====", flush=True)
    for step, duration in timings.items():
        print(f"  {step}: {duration:.2f}s ({duration/total_time*100:.1f}%)", flush=True)
    print(f"  Total: {total_time:.2f}s", flush=True)
    print("=" * 55, flush=True)
    
    return pipeline

# Calculate layer boxes
def get_input_box(layer_boxes):
    list_layer_box = []
    for layer_box in layer_boxes:
        min_row, max_row = layer_box[1], layer_box[3]
        min_col, max_col = layer_box[0], layer_box[2]
        quantized_min_row = (min_row // 16) * 16
        quantized_min_col = (min_col // 16) * 16
        quantized_max_col = max_col if max_col % 16 == 0 else ((max_col // 16) + 1) * 16
        quantized_max_row = max_row if max_row % 16 == 0 else ((max_row // 16) + 1) * 16

        list_layer_box.append((quantized_min_col, quantized_min_row, quantized_max_col, quantized_max_row))
    return list_layer_box

@torch.no_grad()
def inference_layout(config):
    if config['seed'] is not None:
        seed_everything(config['seed'])

    os.makedirs(config['out_dir'], exist_ok=True)
    
    os.makedirs(config['save_dir'], exist_ok=True)
    os.makedirs(os.path.join(config['save_dir'], "merged"), exist_ok=True)
    os.makedirs(os.path.join(config['save_dir'], "merged_rgba"), exist_ok=True)

    # Load transparent VAE
    print("[INFO] Loading Transparent VAE...", flush=True)
    
    vae_args = argparse.Namespace(
        max_layers=config.get('max_layers', 48),
        decoder_arch=config.get('decoder_arch', 'vit'),
        pos_embedding=config.get('pos_embedding', 'rope'),
        layer_embedding=config.get('layer_embedding', 'rope'),
        single_layer_decoder=config.get('single_layer_decoder', None)
    )
    transp_vae = CustomVAE(vae_args)
    transp_vae_path = config.get('transp_vae_path')
    transp_vae_weights = torch.load(transp_vae_path, map_location=torch.device("cuda"))
    missing_keys, unexpected_keys = transp_vae.load_state_dict(transp_vae_weights['model'], strict=False)
    if missing_keys or unexpected_keys:
        print(f"[WARNING] Missing keys: {missing_keys}, Unexpected keys: {unexpected_keys}")
    transp_vae.eval()
    transp_vae = transp_vae.to(torch.device("cuda"))
    print("[INFO] Transparent VAE loaded successfully.", flush=True)

    # Try loading from cache first, then fall back to full initialization
    pipeline = None
    if config.get('use_pipeline_cache', True):
        pipeline = load_pipeline_from_cache(config)
    
    if pipeline is None:
        pipeline = initialize_pipeline(config)
    
    print("[INFO] Enabling VAE Tiling & Slicing...")
    pipeline.vae.enable_tiling()
    pipeline.vae.enable_slicing() 
    if hasattr(transp_vae, 'enable_tiling'):
        transp_vae.enable_tiling()
    if hasattr(transp_vae, 'enable_slicing'):
        transp_vae.enable_slicing()

    # dataset = LayoutTrainDataset(config['data_dir'], split="test")
    dataset = PicCollageTestingDataset(image_root=config["image_root"], bboxs_json_file=config["bboxs_json_file"], captions_json_file=config["captions_json_file"])
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0, collate_fn=collate_fn)

    generator = torch.Generator(device=torch.device("cuda")).manual_seed(config['seed'])

    idx = 0
    for batch in loader:
        print(f"Processing case {idx}", flush=True)

        height = int(batch["height"][0])
        width = int(batch["width"][0])
        adapter_img = batch["whole_img"][0]
        caption = batch["caption"][0]
        layer_boxes = get_input_box(batch["layout"][0]) 
        filename = batch["id"][0]
        orig_W, orig_H = batch["orig_width"][0], batch["orig_height"][0]

        # Generate layers using pipeline
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            x_hat, image, latents = pipeline(
                prompt=caption,
                adapter_image=adapter_img,
                adapter_conditioning_scale=0.9,
                validation_box=layer_boxes,
                generator=generator,
                height=height,
                width=width,
                guidance_scale=config.get('cfg', 4.0),
                num_layers=len(layer_boxes),
                sdxl_vae=transp_vae,  # Use transparent VAE
            )
        # Adjust x_hat range from [-1, 1] to [0, 1]
        x_hat = (x_hat + 1) / 2

        # Remove batch dimension and ensure float32 dtype
        x_hat = x_hat.squeeze(0).permute(1, 0, 2, 3).to(torch.float32)

        x_hat_layers = x_hat[1:]

        # 3. 【修正點 A】建立全透明畫布 (使用 orig_W, orig_H 原始尺寸！)
        # 我們不使用 image[1] 當底圖，因為它的尺寸是被模型 resize 過的
        final_composite = Image.new("RGBA", (orig_W, orig_H), (0, 0, 0, 0))

        # 4. 整合迴圈：同時做 Resize、存檔與合成 (解決效能與尺寸問題)
        for layer_idx in range(x_hat_layers.shape[0]):
            
            # --- 轉成圖片 ---
            layer_tensor = x_hat_layers[layer_idx]
            rgba_layer = (layer_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            rgba_image = Image.fromarray(rgba_layer, "RGBA")
            
            # --- 【修正點 B】統一 Resize ---
            # 所有的圖層(含背景)都在這裡被縮放回原始尺寸
            resized_layer = rgba_image.resize((orig_W, orig_H), Image.LANCZOS)
            
            # (選擇性) 二值化 Alpha，如果您需要銳利邊緣的話
            if 'convert_alpha_to_binary' in globals():
                save_layer = convert_alpha_to_binary(resized_layer)
            else:
                save_layer = resized_layer

            # --- 存單獨圖層 ---
            save_layer.save(os.path.join(config["out_dir"], f"{filename}_{layer_idx}.png"))

            # --- 【修正點 C】合成 ---
            # 現在 final_composite 和 save_layer 都是 (orig_W, orig_H)
            # 且 final_composite 是全透的，所以第一次迴圈就是把背景貼上去 (不會有重複疊加問題)
            final_composite = Image.alpha_composite(final_composite, save_layer)

        # 5. 儲存最終合成圖
        final_composite.convert('RGB').save(os.path.join(config['save_dir'], "merged", f"{filename}.png"))
        final_composite.save(os.path.join(config['save_dir'], "merged_rgba", f"{filename}.png"))
        
        print(f"  > Processed {filename} | Output Size: {orig_W}x{orig_H}")
        idx += 1

    del pipeline
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", "-c", type=str, required=True, help="Path to the YAML configuration file.")
    args = parser.parse_args()

    config = load_config(args.config_path)

    inference_layout(config)
