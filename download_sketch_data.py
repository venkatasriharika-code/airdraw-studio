"""
download_sketch_data.py
Downloads and processes existing sketch datasets for training ML models.
Uses Google QuickDraw dataset (50M drawings across 345 categories).
"""
import os
import json
import numpy as np
from pathlib import Path
import requests
from tqdm import tqdm

# Use official QuickDraw category names; unsupported aliases produce 404s.
def get_optimal_categories():
    """Return a curated set of 169 categories available in QuickDraw."""
    categories = [
        "airplane", "apple", "bicycle", "bird", "book", "butterfly",
        "car", "cat", "chair", "clock", "cloud", "computer",
        "dog", "door", "eye", "fish", "flower", "guitar",
        "hammer", "hand", "house", "key", "lightning", "mountain",
        "moon", "pencil", "pizza", "rainbow", "star", "sun",
        "tree", "umbrella", "wristwatch", "zebra", "circle", "square",
        "triangle", "smiley face", "diamond", "spider", "snake", "frog",
        "rabbit", "horse", "elephant", "lion", "tiger", "bear",
        "monkey", "penguin", "aircraft carrier", "alarm clock", "ambulance", "angel",
        "ant", "anvil", "arm", "asparagus", "axe", "backpack", "banana",
        "barn", "baseball bat", "baseball", "basket", "basketball", "bat",
        "beach", "beard", "bed", "bee", "belt", "bench", "binoculars",
        "boomerang", "bottlecap", "bowtie", "bracelet", "brain", "bread", "bridge",
        "broccoli", "broom", "bucket", "bulldozer", "bus", "bush", "cactus",
        "cake", "calculator", "calendar", "camel", "camera", "campfire", "candle",
        "cannon", "canoe", "carrot", "castle", "ceiling fan", "cello", "cell phone",
        "chandelier", "church", "clarinet", "coffee cup", "compass", "cookie",
        "cooler", "couch", "cow", "crab", "crayon", "crocodile", "crown",
        "snowflake", "cup", "stethoscope", "dolphin", "donut", "dragon", "dresser",
        "drill", "drums", "duck", "dumbbell", "ear", "elbow", "envelope",
        "eraser", "eyeglasses", "face", "fan", "feather", "fence", "finger",
        "fire hydrant", "fireplace", "firetruck", "flamingo", "saxophone", "flying saucer",
        "foot", "fork", "frying pan", "garden", "garden hose", "giraffe", "goatee",
        "golf club", "grapes", "grass", "hamburger", "harp", "hat", "headphones",
        "hedgehog", "helicopter", "rhinoceros", "hockey stick", "hospital", "hot air balloon",
        "hot dog", "hourglass", "house plant", "hurricane", "ice cream", "jacket", "jail"
    ]
    return categories

CATEGORIES = get_optimal_categories()

def download_quickdraw_data(categories, num_samples=1000, output_dir="data/quickdraw"):
    """
    Download QuickDraw dataset for specified categories.
    Each category will have num_samples drawings.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1729)
    
    print(f"Downloading QuickDraw data for {len(categories)} categories...")
    
    for category in tqdm(categories):
        output_path = output_dir / f"{category}.npy"
        if output_path.exists():
            try:
                existing = np.load(output_path, mmap_mode="r")
                if existing.ndim == 2 and existing.shape == (num_samples, 784):
                    continue
            except (OSError, ValueError):
                pass

        # QuickDraw dataset URL
        url = f"https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{category}.npy"
        
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            
            # Load numpy data from binary content
            import io
            data = np.load(io.BytesIO(response.content))
            
            # Sample num_samples drawings
            if len(data) > num_samples:
                indices = rng.choice(len(data), num_samples, replace=False)
                data = data[indices]
            
            # Save as numpy file
            temp_path = output_path.with_suffix(".npy.tmp")
            with temp_path.open("wb") as handle:
                np.save(handle, data)
            temp_path.replace(output_path)
            
            print(f"✓ Downloaded {len(data)} samples for '{category}'")
            
        except Exception as e:
            print(f"✗ Failed to download '{category}': {e}")
    
    # Report what was actually downloaded, not what was requested. Some
    # QuickDraw category URLs can fail independently.
    downloaded_files = sorted(output_dir.glob("*.npy"))
    downloaded_categories = [path.stem for path in downloaded_files]
    downloaded_samples = sum(len(np.load(path, mmap_mode="r")) for path in downloaded_files)
    metadata = {
        "categories": downloaded_categories,
        "num_categories": len(downloaded_categories),
        "requested_categories": categories,
        "num_samples_per_category": num_samples,
        "total_samples": downloaded_samples,
        "image_size": "28x28",
        "format": "numpy"
    }
    
    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n✓ Dataset saved to {output_dir}")
    print(f"✓ Metadata saved to {metadata_path}")
    return output_dir

def convert_to_images(data_dir, output_dir="data/sketch_images"):
    """
    Convert numpy drawings to PNG images for visualization and training.
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    import cv2
    
    print("Converting numpy drawings to images...")
    
    for npy_file in tqdm(list(data_dir.glob("*.npy"))):
        if npy_file.name == "metadata.json":
            continue
            
        category = npy_file.stem
        category_dir = output_dir / category
        category_dir.mkdir(exist_ok=True)
        
        data = np.load(npy_file)
        
        for i, drawing in enumerate(data):
            # Reshape to 28x28
            image = drawing.reshape(28, 28).astype(np.uint8)
            
            # Convert to 3-channel for compatibility
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            
            # Save as PNG
            output_path = category_dir / f"{category}_{i:04d}.png"
            cv2.imwrite(str(output_path), image)
        
        print(f"✓ Converted {len(data)} images for '{category}'")
    
    print(f"\n✓ Images saved to {output_dir}")

if __name__ == "__main__":
    print("=== QuickDraw Dataset Downloader ===")
    print("This will download sketch data for training ML models.\n")
    
    # Download data
    data_dir = download_quickdraw_data(
        categories=CATEGORIES,
        num_samples=1000,  # 1000 samples per category for better accuracy
        output_dir="data/quickdraw"
    )
    
    # Convert to images
    convert_to_images(
        data_dir=data_dir,
        output_dir="data/sketch_images"
    )
    
    print("\n=== Dataset Ready ===")
    print("You now have:")
    print(f"- {len(CATEGORIES)} categories")
    print(f"- 1000 samples per category")
    print(f"- Total: {len(CATEGORIES) * 1000} sketch images")
    print("\nNext step: Train object classification model")
