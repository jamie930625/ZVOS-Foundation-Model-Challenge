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
from tools.dataset import LayoutTrainDataset, PicCollageDataset, collate_fn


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
    """Load pipeline from cache if available."""
    cache_dir = get_cache_dir(config)
    cache_marker = os.path.join(cache_dir, "cache_info.txt")
    
    if not os.path.exists(cache_marker):
        return None
    
    print(f"[INFO] Found pipeline cache at {cache_dir}, loading...", flush=True)
    timings = {}
    
    try:
        # Load transformer
        start = time.time()
        print("[INFO] Loading cached Transformer model...", flush=True)
        transformer_orig = FluxTransformer2DModel.from_pretrained(
            config.get('transformer_varient', config['pretrained_model_name_or_path']),
            subfolder="" if 'transformer_varient' in config else "transformer",
            revision=config.get('revision', None),
            variant=config.get('variant', None),
            torch_dtype=torch.bfloat16,
            cache_dir=config.get('cache_dir', None),
        )
        
        mmdit_config = dict(transformer_orig.config)
        mmdit_config["_class_name"] = "CustomSD3Transformer2DModel"
        mmdit_config["max_layer_num"] = config['max_layer_num']
        mmdit_config = FrozenDict(mmdit_config)
        
        transformer = CustomFluxTransformer2DModel.from_config(mmdit_config).to(dtype=torch.bfloat16).to("cuda")
        
        # Load cached fused weights
        transformer_state = torch.load(os.path.join(cache_dir, "transformer_fused.pth"), map_location="cuda")
        transformer.load_state_dict(transformer_state, strict=False)
        del transformer_orig
        timings['load_cached_transformer'] = time.time() - start
        print(f"[INFO] Loaded cached Transformer. ({timings['load_cached_transformer']:.2f}s)", flush=True)
        
        # Load MultiLayer-Adapter
        start = time.time()
        print("[INFO] Loading cached MultiLayer-Adapter...", flush=True)
        multiLayer_adapter = MultiLayerAdapter.from_pretrained(config['pretrained_adapter_path']).to(torch.bfloat16).to("cuda")
        adapter_state = torch.load(os.path.join(cache_dir, "multilayer_adapter_fused.pth"), map_location="cuda")
        multiLayer_adapter.load_state_dict(adapter_state, strict=False)
        multiLayer_adapter.set_layerPE(transformer.layer_pe, transformer.max_layer_num)
        timings['load_cached_adapter'] = time.time() - start
        print(f"[INFO] Loaded cached MultiLayer-Adapter. ({timings['load_cached_adapter']:.2f}s)", flush=True)
        
        # Initialize pipeline
        start = time.time()
        print("[INFO] Initializing CustomFluxPipeline from cache...", flush=True)
        pipeline = CustomFluxPipelineCfgLayer.from_pretrained(
            config['pretrained_model_name_or_path'],
            transformer=transformer,
            revision=config.get('revision', None),
            variant=config.get('variant', None),
            torch_dtype=torch.bfloat16,
            cache_dir=config.get('cache_dir', None),
        ).to("cuda")
        pipeline.set_multiLayerAdapter(multiLayer_adapter)
        timings['init_pipeline'] = time.time() - start
        print(f"[INFO] Initialized CustomFluxPipeline. ({timings['init_pipeline']:.2f}s)", flush=True)
        
        # Load pipeline LoRA weights (not cached, needs to be loaded each time)
        start = time.time()
        print("[INFO] Loading pipeline LoRA weights...", flush=True)
        pipeline.load_lora_weights(config['lora_ckpt'], adapter_name="layer")
        timings['load_pipeline_lora'] = time.time() - start
        print(f"[INFO] Loaded pipeline LoRA weights. ({timings['load_pipeline_lora']:.2f}s)", flush=True)
        
        # Print timing summary
        total_time = sum(timings.values())
        print("\n[INFO] ===== Pipeline Cache Load Timing Summary =====", flush=True)
        for step, duration in timings.items():
            print(f"  {step}: {duration:.2f}s ({duration/total_time*100:.1f}%)", flush=True)
        print(f"  Total: {total_time:.2f}s", flush=True)
        print("=" * 55, flush=True)
        
        return pipeline
        
    except Exception as e:
        print(f"[WARNING] Failed to load from cache: {e}", flush=True)
        print("[INFO] Falling back to full initialization...", flush=True)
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

    # dataset = LayoutTrainDataset(config['data_dir'], split="test")
    dataset = PicCollageDataset(split = "train")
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
        
        this_index = f"case_{idx}"
        case_dir = os.path.join(config['save_dir'], this_index)
        os.makedirs(case_dir, exist_ok=True)
        
        # Save whole image_RGBA (X_hat[0]) and background_RGBA (X_hat[1])
        whole_image_layer = (x_hat[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        whole_image_rgba_image = Image.fromarray(whole_image_layer, "RGBA")
        whole_image_rgba_image.save(os.path.join(case_dir, "whole_image_rgba.png"))

        adapter_img.save(os.path.join(case_dir, "origin.png"))

        background_layer = (x_hat[1].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        background_rgba_image = Image.fromarray(background_layer, "RGBA")
        background_rgba_image.save(os.path.join(case_dir, "background_rgba.png"))

        x_hat = x_hat[2:]
        merged_image = image[1]
        image = image[2:]

        # Save transparent VAE decoded results
        for layer_idx in range(x_hat.shape[0]):
            layer = x_hat[layer_idx]
            rgba_layer = (layer.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            rgba_image = Image.fromarray(rgba_layer, "RGBA")
            rgba_image.save(os.path.join(case_dir, f"layer_{layer_idx}_rgba.png"))

        # Composite background and foreground layers
        for layer_idx in range(x_hat.shape[0]):
            rgba_layer = (x_hat[layer_idx].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            layer_image = Image.fromarray(rgba_layer, "RGBA")
            merged_image = Image.alpha_composite(merged_image.convert('RGBA'), layer_image)
        
        # Save final composite images
        merged_image.convert('RGB').save(os.path.join(config['save_dir'], "merged", f"{this_index}.png"))
        merged_image.convert('RGB').save(os.path.join(case_dir, f"{this_index}.png"))
        # Save final composite RGBA image
        merged_image.save(os.path.join(config['save_dir'], "merged_rgba", f"{this_index}.png"))

        print(f"Saved case {idx} to {case_dir}")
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
