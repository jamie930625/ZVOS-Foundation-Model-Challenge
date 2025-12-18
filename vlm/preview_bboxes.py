import json
import os
import re
import cv2
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def parse_bbox_from_text(text):
    """
    Parse bounding box coordinates from text.
    Expects format like: <box>x1, y1, x2, y2</box> or [x1, y1, x2, y2]
    Coordinates are typically normalized (0-1000 or 0-1 range)
    """
    bboxes = []
    
    # Pattern for <box>x1, y1, x2, y2</box> format
    box_pattern = r'<box>(\d+),\s*(\d+),\s*(\d+),\s*(\d+)</box>'
    matches = re.findall(box_pattern, text)
    for match in matches:
        bbox = [int(x) for x in match]
        bboxes.append(bbox)
    
    # Pattern for [x1, y1, x2, y2] format
    bracket_pattern = r'\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]'
    matches = re.findall(bracket_pattern, text)
    for match in matches:
        bbox = [int(x) for x in match]
        bboxes.append(bbox)
    
    return bboxes

def normalize_bbox(bbox, img_width, img_height, coord_max=1000):
    """
    Convert normalized coordinates to pixel coordinates.
    Assumes coordinates are in range [0, coord_max]
    """
    x1 = int(bbox[0] * img_width / coord_max)
    y1 = int(bbox[1] * img_height / coord_max)
    x2 = int(bbox[2] * img_width / coord_max)
    y2 = int(bbox[3] * img_height / coord_max)
    return [x1, y1, x2, y2]

def draw_bboxes(image, bboxes, color=(0, 255, 0), thickness=2):
    """Draw bounding boxes on image"""
    img_copy = image.copy()
    for bbox in bboxes:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, thickness)
    return img_copy

def preview_single_image(json_data, image_dir, index=0, coord_max=1000):
    """Preview bounding boxes for a single image"""
    entry = json_data[index]
    
    if not entry or 'image' not in entry:
        print(f"No valid entry at index {index}")
        return
    
    image_path = os.path.join(image_dir, entry['image'])
    
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Failed to load image: {image_path}")
        return
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_height, img_width = image.shape[:2]
    
    # Parse bounding boxes from conversations
    all_bboxes = []
    if 'conversations' in entry:
        for conv in entry['conversations']:
            if 'value' in conv:
                bboxes = parse_bbox_from_text(conv['value'])
                for bbox in bboxes:
                    # Normalize coordinates to pixel values
                    pixel_bbox = normalize_bbox(bbox, img_width, img_height, coord_max)
                    all_bboxes.append(pixel_bbox)
    
    # Draw bounding boxes
    annotated_image = draw_bboxes(image, all_bboxes)
    
    # Display
    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_image)
    plt.title(f"Image: {entry['image']} | ID: {entry.get('id', 'N/A')} | Boxes: {len(all_bboxes)}")
    plt.axis('off')
    plt.tight_layout()
    plt.show()
    
    return annotated_image, all_bboxes

def preview_multiple_images(json_data, image_dir, indices=None, num_images=5, coord_max=1000):
    """Preview bounding boxes for multiple images in a grid"""
    if indices is None:
        # Find entries with conversations (likely have bboxes)
        valid_indices = []
        for i, entry in enumerate(json_data):
            if entry and 'conversations' in entry and len(entry['conversations']) > 0:
                valid_indices.append(i)
            if len(valid_indices) >= num_images:
                break
        indices = valid_indices
    
    num_images = len(indices)
    cols = min(3, num_images)
    rows = (num_images + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 5*rows))
    if num_images == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for idx, ax in enumerate(axes):
        if idx >= len(indices):
            ax.axis('off')
            continue
            
        entry = json_data[indices[idx]]
        if not entry or 'image' not in entry:
            ax.axis('off')
            continue
        
        image_path = os.path.join(image_dir, entry['image'])
        
        if not os.path.exists(image_path):
            ax.set_title(f"Not found: {entry['image']}")
            ax.axis('off')
            continue
        
        image = cv2.imread(image_path)
        if image is None:
            ax.axis('off')
            continue
            
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_height, img_width = image.shape[:2]
        
        # Parse bounding boxes
        all_bboxes = []
        if 'conversations' in entry:
            for conv in entry['conversations']:
                if 'value' in conv:
                    bboxes = parse_bbox_from_text(conv['value'])
                    for bbox in bboxes:
                        pixel_bbox = normalize_bbox(bbox, img_width, img_height, coord_max)
                        all_bboxes.append(pixel_bbox)
        
        annotated_image = draw_bboxes(image, all_bboxes)
        
        ax.imshow(annotated_image)
        ax.set_title(f"{entry['image'][:20]}... ({len(all_bboxes)} boxes)")
        ax.axis('off')
    
    plt.tight_layout()
    plt.show()

def save_annotated_images(json_data, image_dir, output_dir, coord_max=1000, max_images=None):
    """Save all annotated images to output directory"""
    os.makedirs(output_dir, exist_ok=True)
    
    count = 0
    for entry in json_data:
        if max_images and count >= max_images:
            break
            
        if not entry or 'image' not in entry:
            continue
        
        image_path = os.path.join(image_dir, entry['image'])
        if not os.path.exists(image_path):
            continue
        
        image = cv2.imread(image_path)
        if image is None:
            continue
        
        img_height, img_width = image.shape[:2]
        
        # Parse bounding boxes
        all_bboxes = []
        if 'conversations' in entry:
            for conv in entry['conversations']:
                if 'value' in conv:
                    bboxes = parse_bbox_from_text(conv['value'])
                    for bbox in bboxes:
                        pixel_bbox = normalize_bbox(bbox, img_width, img_height, coord_max)
                        all_bboxes.append(pixel_bbox)
        
        if all_bboxes:  # Only save if there are bounding boxes
            annotated_image = draw_bboxes(image, all_bboxes, color=(0, 255, 0))
            output_path = os.path.join(output_dir, f"annotated_{entry['image']}")
            cv2.imwrite(output_path, annotated_image)
            count += 1
            print(f"Saved: {output_path}")
    
    print(f"Total annotated images saved: {count}")

if __name__ == "__main__":
    # Configuration - adjust these paths as needed
    JSON_FILE = "piccollage_qwen_ft.json"
    IMAGE_DIR = "piccollage_qwen_images"  # Directory containing the images
    OUTPUT_DIR = "annotated_images"  # Directory to save annotated images
    
    # Load JSON data
    with open(JSON_FILE, 'r') as f:
        json_data = json.load(f)
    
    print(f"Loaded {len(json_data)} entries from JSON")
    
    # Count entries with conversations
    entries_with_conv = sum(1 for e in json_data if e and 'conversations' in e and len(e['conversations']) > 0)
    print(f"Entries with conversations: {entries_with_conv}")
    
    # Preview options:
    
    # Option 1: Preview a single image by index
    # preview_single_image(json_data, IMAGE_DIR, index=0)
    
    # Option 2: Preview multiple images
    preview_multiple_images(json_data, IMAGE_DIR, num_images=20)
    
    # Option 3: Save all annotated images
    save_annotated_images(json_data, IMAGE_DIR, OUTPUT_DIR, max_images=20)
