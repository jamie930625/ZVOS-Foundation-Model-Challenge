import os
import json
import numpy as np
from datasets import load_dataset
from PIL import Image, ImageEnhance
from typing import List, Dict, Any, Tuple
from tqdm import tqdm
from src.render import render_layers
from src.utils.crello_utils import prepare_layers_from_crello_sample

# --- Configuration ---
DATASET_NAME = "WalkerHsu/DLCV2025_final_project_piccollage"
IMAGE_DIR = "./piccollage_qwen_images" # Directory to save composite images
JSON_OUTPUT_PATH = "./piccollage_qwen_ft_2.json"
INSTRUCTION_PROMPT = (
    "Perform layer decomposition on this image. "
    "Detect all layout elements and output their bounding boxes followed by their layer index (e.g., L0, L1) in json format. "
    "L0 represents the background/bottom layer. Higher indices indicate elements stacked on top."
)
# ---------------------


def paste_rotated_layer_on_canvas(
    canvas: Image.Image,
    layer_image: Image.Image,
    bounding_box: Tuple[int, int, int, int],
    rotation_angle: float,
    opacity: float,
) -> Image.Image:
    """
    Paste a rotated layer image onto a canvas at the specified position.

    The layer is positioned according to the bounding box, rotated by the specified
    angle, and composited with the given opacity.

    Args:
        canvas: Target PIL Image canvas to paste onto
        layer_image: Source PIL Image layer to be pasted
        bounding_box: Tuple (x, y, width, height) defining layer position and size
        rotation_angle: Rotation angle in degrees (counterclockwise)
        opacity: Layer opacity in range [0.0, 1.0]

    Returns:
        Canvas with the rotated layer pasted at the specified position

    Example:
        >>> canvas = Image.new("RGBA", (800, 600), (0, 0, 0, 0))
        >>> layer = Image.open("layer.png")
        >>> result = paste_rotated_layer_on_canvas(canvas, layer, (100, 100, 200, 150), 45.0, 0.8)
    """
    x_position, y_position, layer_width, layer_height = bounding_box
    center_x, center_y = x_position + layer_width / 2, y_position + layer_height / 2

    # Resize layer to fit bounding box dimensions
    resized_layer = layer_image.resize((layer_width, layer_height))

    # Ensure RGBA format and apply binary alpha conversion
    rgba_layer = resized_layer.convert("RGBA")
    rgba_layer = convert_alpha_to_binary(rgba_layer)

    # Apply opacity adjustment to alpha channel
    red, green, blue, alpha = rgba_layer.split()
    adjusted_alpha = ImageEnhance.Brightness(alpha).enhance(opacity)
    rgba_layer.putalpha(adjusted_alpha)

    # Create transparent background for rotation
    transparent_background = Image.new(
        "RGBA", (layer_width, layer_height), (0, 0, 0, 0)
    )
    transparent_background.paste(rgba_layer, (0, 0), rgba_layer)

    # Rotate layer with expansion to prevent cropping
    rotated_layer = transparent_background.rotate(
        -1 * rotation_angle,  # Negative for counterclockwise rotation
        resample=Image.BILINEAR,
        expand=True,
    )

    # Calculate paste position to center the rotated layer
    rotated_width, rotated_height = rotated_layer.size
    paste_x = int(center_x - rotated_width / 2)
    paste_y = int(center_y - rotated_height / 2)

    # Paste rotated layer onto canvas
    canvas.paste(rotated_layer, (paste_x, paste_y), rotated_layer)

    return canvas, paste_x, paste_y, rotated_width, rotated_height


def convert_alpha_to_binary(image: Image.Image) -> Image.Image:
    """
    Convert alpha channel to binary (0 or 255) while preserving RGB channels.

    Applies a threshold of 127 to the alpha channel: pixels with alpha > 127
    become fully opaque (255), others become fully transparent (0).

    Args:
        image: PIL Image with alpha channel (will be converted to RGBA if needed)

    Returns:
        PIL Image with binary alpha channel and unchanged RGB channels

    Example:
        >>> layer = Image.open("layer_with_gradual_alpha.png")
        >>> binary_layer = convert_alpha_to_binary(layer)
        >>> # Alpha channel now contains only 0 and 255 values
    """
    # Ensure image is in RGBA format
    if image.mode != "RGBA":
        image = image.convert("RGBA")

    # Split into individual channels
    red_channel, green_channel, blue_channel, alpha_channel = image.split()

    # Apply binary threshold to alpha channel
    ALPHA_THRESHOLD = 127
    binary_alpha = alpha_channel.point(
        lambda pixel_value: 255 if pixel_value > ALPHA_THRESHOLD else 0
    )

    # Recombine channels with binary alpha
    return Image.merge("RGBA", (red_channel, green_channel, blue_channel, binary_alpha))


def normalize_coordinates(
    x_abs: float, y_abs: float, w_abs: float, h_abs: float, w_canvas: int, h_canvas: int
) -> List[int]:
    """
    Converts absolute pixel coordinates to Qwen-VL's normalized [0, 1000] range.
    The bounding box format is [x1, y1, x2, y2].
    """
    NORM_MAX = 1000.0

    # Calculate normalized coordinates
    x1_norm = round((x_abs / w_canvas) * NORM_MAX)
    y1_norm = round((y_abs / h_canvas) * NORM_MAX)
    x2_norm = round(((x_abs + w_abs) / w_canvas) * NORM_MAX)
    y2_norm = round(((y_abs + h_abs) / h_canvas) * NORM_MAX)

    x1_norm = max(0, min(1000, x1_norm))
    y1_norm = max(0, min(1000, y1_norm))
    x2_norm = max(0, min(1000, x2_norm))
    y2_norm = max(0, min(1000, y2_norm))

    return [x1_norm, y1_norm, x2_norm, y2_norm]

def prepare_qwen_ground_truth(crello_sample: dict) -> List[Dict[str, Any]]:
    """
    Converts a Crello dataset sample into the Qwen3-VL structured JSON list format,
    including normalized bounding box coordinates and layer ordering (layer_index).

    The output format is a list of dicts, ready to be serialized to JSON:
    [
        {"bbox_2d": [x1, y1, x2, y2], "layer_index": 0},
        ...
    ]
    """
    canvas_width = crello_sample["canvas_width"]
    canvas_height = crello_sample["canvas_height"]
    num_layers = len(crello_sample["left"])
    layer_images = crello_sample["image"]

    qwen_layers_data = []

    # Combine layer parameters and iterate with index (for layer_index)
    # The list index implicitly provides the layer stacking order (layer_index)
    layer_data_stream = zip(
        range(num_layers),
        layer_images,
        crello_sample["left"],
        crello_sample["top"],
        crello_sample["width"],
        crello_sample["height"],
        crello_sample["angle"],
    )

    for layer_index, layer_image, left_pos, top_pos, width, height, rotation_angle in layer_data_stream:
        # Resize layer to specified dimensions
        target_w = max(1, int(round(width)))
        target_h = max(1, int(round(height)))
        resized_layer = layer_image.resize((int(target_w), int(target_h)))

        # Create transparent canvas
        canvas = Image.new("RGBA", (canvas_width, canvas_height), (0, 0, 0, 0))

        # 0. paste layer on canvas \
        positioned_canvas, l, t, w, h = paste_rotated_layer_on_canvas(
            canvas=canvas,
            layer_image=resized_layer,
            bounding_box=(int(left_pos), int(top_pos), target_w, target_h),
            rotation_angle=rotation_angle,
            opacity=1.0,
        )
        # 1. Calculate normalized bounding box
        bbox_norm = normalize_coordinates(
            float(l),
            float(t),
            float(w),
            float(h),
            canvas_width,
            canvas_height,
        )

        # 3. Create the Qwen3-VL structured dictionary
        layer_dict = {
            # Qwen3-VL Grounding Format
            "bbox_2d": bbox_norm,
            # Explicit Layer Ordering (requested)
            "layer_index": f"L{layer_index}",
        }

        qwen_layers_data.append(layer_dict)

    return qwen_layers_data

def save_image_and_prepare_annotation(sample: Dict[str, Any], index: int, image_dir: str) -> Dict[str, Any]:
    """
    Saves the composite image and returns the sample prepared for JSONL serialization.
    """
    # 1. Generate ID and Filename
    # Use the sample's 'id' if available, otherwise use a generic index-based ID
    sample_id = sample["id"]
    image_filename = f"{sample_id}.png"
    image_path = os.path.join(image_dir, image_filename)
    
    gt_layers = prepare_layers_from_crello_sample(sample)
    rendered_image = render_layers(gt_layers)
    
    rendered_image.save(image_path)
    
    # 3. Prepare Ground Truth (calling the function from crello_utils)
    ground_truth_data = prepare_qwen_ground_truth(sample)

    # 4. Create the final Qwen-VL conversational structure
    conversation_entry = {
        "id": sample_id,
        "image": image_filename, # This is the link to the image file saved above
        "conversations": [
            {
                "from": "human",
                "value": f"<image>\n{INSTRUCTION_PROMPT}",
            },
            {
                "from": "gpt",
                # The answer is the structured JSON string
                "value": json.dumps(ground_truth_data),
            }
        ]
    }
    
    return conversation_entry


def run_pipeline():
    print(f"Loading dataset: {DATASET_NAME}...")
    try:
        # Load the single 'train' split
        raw_dataset = load_dataset(DATASET_NAME, split="train")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    # Create Image Directory
    os.makedirs(IMAGE_DIR, exist_ok=True)
    print(f"Image saving directory created/ready: {IMAGE_DIR}")

    qwen_finetune_data = []
    
    print(f"Starting image saving and annotation generation...")
    for i, sample in enumerate(tqdm(raw_dataset, desc="Processing samples")):
        try:
            # 1. Save Image and prepare the Qwen annotation structure
            conversation = save_image_and_prepare_annotation(sample, i, IMAGE_DIR)
            
            # 2. Collect the entry
            qwen_finetune_data.append(conversation)

        except Exception as e:
            print(f"Skipping sample {sample.get('id', i)} due to error: {e}")
            continue
    
    # Write the JSON file
    with open(JSON_OUTPUT_PATH, "w") as f:
        json.dump(qwen_finetune_data, f, indent=2)
    
    print("-" * 50)
    print(f"Pipeline complete!")
    print(f"1. Images saved to: {os.path.abspath(IMAGE_DIR)}")
    print(f"2. Annotation file saved to: {os.path.abspath(JSON_OUTPUT_PATH)}")
    print("These two artifacts are required for Qwen3-VL fine-tuning.")
    print("-" * 50)

if __name__ == "__main__":
    run_pipeline()