import os
from PIL import Image
from pathlib import Path
from collections import defaultdict
from datetime import datetime

# Define resolution categories
RESOLUTION_RANGES = {
    'Tiny (< 64px)': lambda w, h: min(w, h) < 64,
    'Small (64-256px)': lambda w, h: 64 <= min(w, h) < 256,
    'Medium (256-512px)': lambda w, h: 256 <= min(w, h) < 512,
    'Large (512-1024px)': lambda w, h: 512 <= min(w, h) < 1024,
    'HD (1024-2048px)': lambda w, h: 1024 <= min(w, h) < 2048,
    '2K (2048-4096px)': lambda w, h: 2048 <= min(w, h) < 4096,
    '4K+ (>= 4096px)': lambda w, h: min(w, h) >= 4096,
}

def get_resolution_category(width, height):
    """Determine which resolution category an image belongs to."""
    for category, check in RESOLUTION_RANGES.items():
        if check(width, height):
            return category
    return 'Unknown'

def check_png_resolutions(directory="inputs"):
    """Check and display resolution of all PNG files in the specified directory."""
    input_path = Path(directory)
    
    if not input_path.exists():
        print(f"Directory '{directory}' does not exist.")
        return
    
    png_files = list(input_path.glob("*.png"))
    
    if not png_files:
        print(f"No PNG files found in '{directory}'")
        return
    
    # Collect data for analysis
    image_data = []
    resolution_categories = defaultdict(list)
    exact_resolutions = defaultdict(int)
    
    for png_file in sorted(png_files):
        try:
            with Image.open(png_file) as img:
                width, height = img.size
                file_size = os.path.getsize(png_file)
                category = get_resolution_category(width, height)
                
                data = {
                    'name': png_file.name,
                    'width': width,
                    'height': height,
                    'resolution': f"{width}x{height}",
                    'file_size': file_size,
                    'category': category
                }
                image_data.append(data)
                resolution_categories[category].append(data)
                exact_resolutions[f"{width}x{height}"] += 1
        except Exception as e:
            image_data.append({'name': png_file.name, 'error': str(e)})
    
    # Generate report
    report = generate_report(image_data, resolution_categories, exact_resolutions)
    
    # Print to terminal
    print(report)

def generate_report(image_data, resolution_categories, exact_resolutions):
    """Generate a detailed analysis report."""
    lines = []
    lines.append("=" * 80)
    lines.append("PNG IMAGE RESOLUTION ANALYSIS REPORT")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 80)
    
    valid_images = [d for d in image_data if 'error' not in d]
    total = len(valid_images)
    
    lines.append(f"\nTotal images analyzed: {total}")
    
    # Resolution range distribution
    lines.append("\n" + "=" * 80)
    lines.append("📊 DISTRIBUTION BY RESOLUTION RANGE")
    lines.append("=" * 80)
    
    for category in RESOLUTION_RANGES.keys():
        count = len(resolution_categories[category])
        percentage = (count / total * 100) if total > 0 else 0
        bar = "█" * int(percentage / 2)
        lines.append(f"\n{category}:")
        lines.append(f"  Count: {count} ({percentage:.1f}%)")
        lines.append(f"  {bar}")
        if resolution_categories[category]:
            # Show some example files
            examples = resolution_categories[category][:12]
            for ex in examples:
                lines.append(f"    - {ex['name']} ({ex['resolution']})")
            if len(resolution_categories[category]) > 12:
                lines.append(f"    ... and {len(resolution_categories[category]) - 12} more")
    
    # Exact resolution counts
    lines.append("\n" + "=" * 80)
    lines.append("📐 EXACT RESOLUTION COUNTS (Top 15)")
    lines.append("=" * 80)
    
    sorted_resolutions = sorted(exact_resolutions.items(), key=lambda x: x[1], reverse=True)[:15]
    for resolution, count in sorted_resolutions:
        percentage = (count / total * 100) if total > 0 else 0
        bar = "█" * int(percentage / 2)
        lines.append(f"  {resolution:<15} : {count:>4} images ({percentage:>5.1f}%) {bar}")
    
    # Summary table
    lines.append("\n" + "=" * 80)
    lines.append("📋 SUMMARY TABLE")
    lines.append("=" * 80)
    lines.append(f"{'Category':<25} {'Count':>8} {'Percentage':>12}")
    lines.append("-" * 50)
    
    for category in RESOLUTION_RANGES.keys():
        count = len(resolution_categories[category])
        percentage = (count / total * 100) if total > 0 else 0
        lines.append(f"{category:<25} {count:>8} {percentage:>11.1f}%")
    
    lines.append("-" * 50)
    lines.append(f"{'TOTAL':<25} {total:>8} {'100.0%':>12}")
    
    lines.append("\n" + "=" * 80)
    return "\n".join(lines)

if __name__ == "__main__":
    check_png_resolutions()
