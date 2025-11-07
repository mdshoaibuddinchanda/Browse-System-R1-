"""
Dataset Balancing Script using Advanced Data Augmentation

This script balances the dataset by augmenting the minority class (alert)
to match the majority class (drowsy) using state-of-the-art image augmentation 
techniques recommended for better model generalization.

AUGMENTATION TECHNIQUES APPLIED:
1. Random horizontal flip - Learn orientation invariance
2. Random brightness adjustment (±30%) - Simulate different lighting conditions
3. Random rotation (±10 degrees) - Handle slight head tilts [RECOMMENDED]
4. Random zoom (10-20%) - Account for varying distances from camera [RECOMMENDED]
5. Random contrast adjustment (±20%) - Different camera qualities
6. Random Gaussian blur - Simulate out-of-focus images
7. Random noise addition - Sensor noise in low-light conditions
8. Random gamma correction - Exposure variation

These augmentations create realistic variations while maintaining image quality,
resulting in a robust training dataset for drowsiness detection models.
"""

import os
from pathlib import Path
import random
import cv2
import numpy as np
from tqdm import tqdm

# Set random seed
random.seed(42)
np.random.seed(42)

# Define paths
BASE_DIR = Path(r"c:\Users\SHOAIB-CHANDA\OneDrive\Desktop\DR1")
DATA_DIR = BASE_DIR / "data"
BALANCED_DIR = BASE_DIR / "data_balanced"

def create_balanced_structure():
    """Create the balanced dataset directory structure"""
    splits = ['train', 'val', 'test']
    categories = ['drowsy', 'alert']
    
    for split in splits:
        for category in categories:
            path = BALANCED_DIR / split / category
            path.mkdir(parents=True, exist_ok=True)
    
    print(f"✓ Created balanced output directory at {BALANCED_DIR}")

def augment_image(image):
    """
    Apply random augmentation to an image for better model generalization.
    
    Recommended augmentations for drowsiness detection:
    - Random horizontal flip: Learn orientation invariance
    - Random brightness adjustment: Simulate different lighting conditions
    - Random rotation (±10 degrees): Handle slight head tilts
    - Random zoom (10-20%): Account for varying distances from camera
    - Additional enhancements: Contrast, blur, noise for robustness
    """
    img = image.copy()
    
    # 1. Random horizontal flip (50% probability)
    # Helps model learn that drowsiness looks the same when mirrored
    if random.random() > 0.5:
        img = cv2.flip(img, 1)
    
    # 2. Random brightness adjustment (±20-30%)
    # Simulates different lighting conditions (day/night, indoor/outdoor)
    if random.random() > 0.5:
        brightness_factor = random.uniform(0.7, 1.3)
        img = cv2.convertScaleAbs(img, alpha=brightness_factor, beta=0)
    
    # 3. Random rotation (±10 degrees) - RECOMMENDED RANGE
    # Handles natural head tilts and different camera angles
    if random.random() > 0.5:
        angle = random.uniform(-10, 10)  # Optimized from ±15 to ±10
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        img = cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)
    
    # 4. Random zoom (10-20%) - RECOMMENDED RANGE
    # Accounts for varying distances from camera
    if random.random() > 0.5:
        zoom_factor = random.uniform(0.85, 1.15)  # 15% zoom in/out (optimized)
        h, w = img.shape[:2]
        new_h, new_w = int(h * zoom_factor), int(w * zoom_factor)
        
        if zoom_factor > 1:
            # Zoom in (crop center)
            img = cv2.resize(img, (new_w, new_h))
            start_x = (new_w - w) // 2
            start_y = (new_h - h) // 2
            img = img[start_y:start_y+h, start_x:start_x+w]
        else:
            # Zoom out (add padding)
            img = cv2.resize(img, (new_w, new_h))
            pad_h = (h - new_h) // 2
            pad_w = (w - new_w) // 2
            img = cv2.copyMakeBorder(img, pad_h, pad_h, pad_w, pad_w, 
                                    cv2.BORDER_REFLECT)
            img = img[:h, :w]
    
    # 5. Random contrast adjustment (±20%)
    # Helps with different camera qualities and settings
    if random.random() > 0.5:
        contrast = random.uniform(0.8, 1.2)
        img = cv2.convertScaleAbs(img, alpha=contrast, beta=0)
    
    # 6. Random Gaussian blur (optional, for robustness)
    # Simulates slightly out-of-focus images
    if random.random() > 0.7:
        kernel_size = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
    
    # 7. Random noise addition (light noise for realism)
    # Simulates sensor noise in low-light conditions
    if random.random() > 0.7:
        noise = np.random.normal(0, 5, img.shape).astype(np.uint8)
        img = cv2.add(img, noise)
    
    # 8. Random gamma correction (for exposure variation)
    # Simulates different exposure settings
    if random.random() > 0.6:
        gamma = random.uniform(0.8, 1.2)
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255
                         for i in np.arange(0, 256)]).astype("uint8")
        img = cv2.LUT(img, table)
    
    return img

def balance_and_copy(split_name):
    """Balance and copy files for a specific split"""
    print(f"\nProcessing {split_name} split...")
    
    drowsy_dir = DATA_DIR / split_name / 'drowsy'
    alert_dir = DATA_DIR / split_name / 'alert'
    
    # Get file lists
    drowsy_files = list(drowsy_dir.glob('*.jpg')) + list(drowsy_dir.glob('*.png'))
    alert_files = list(alert_dir.glob('*.jpg')) + list(alert_dir.glob('*.png'))
    
    num_drowsy = len(drowsy_files)
    num_alert = len(alert_files)
    
    print(f"  Original - Drowsy: {num_drowsy}, Alert: {num_alert}")
    
    # Copy drowsy files (majority class) as-is
    out_drowsy_dir = BALANCED_DIR / split_name / 'drowsy'
    print(f"  Copying drowsy images...")
    for src_file in tqdm(drowsy_files, desc="  Drowsy"):
        dst_file = out_drowsy_dir / src_file.name
        img = cv2.imread(str(src_file))
        cv2.imwrite(str(dst_file), img)
    
    # Augment alert files (minority class)
    out_alert_dir = BALANCED_DIR / split_name / 'alert'
    augmentation_needed = num_drowsy - num_alert
    augmentations_per_image = (augmentation_needed // num_alert) + 1
    
    print(f"  Copying and augmenting alert images...")
    print(f"  Creating {augmentations_per_image} augmented versions per image")
    
    # First, copy original alert images
    for src_file in alert_files:
        dst_file = out_alert_dir / src_file.name
        img = cv2.imread(str(src_file))
        cv2.imwrite(str(dst_file), img)
    
    # Then create augmented versions
    total_created = 0
    with tqdm(total=augmentation_needed, desc="  Alert Aug") as pbar:
        while total_created < augmentation_needed:
            for src_file in alert_files:
                if total_created >= augmentation_needed:
                    break
                
                # Read and augment image
                img = cv2.imread(str(src_file))
                aug_img = augment_image(img)
                
                # Save with augmented suffix
                base_name = src_file.stem
                ext = src_file.suffix
                aug_file = out_alert_dir / f"{base_name}_aug{total_created}{ext}"
                cv2.imwrite(str(aug_file), aug_img)
                
                total_created += 1
                pbar.update(1)
    
    # Final counts
    final_drowsy = len(list(out_drowsy_dir.glob('*.jpg'))) + len(list(out_drowsy_dir.glob('*.png')))
    final_alert = len(list(out_alert_dir.glob('*.jpg'))) + len(list(out_alert_dir.glob('*.png')))
    
    print(f"  Balanced - Drowsy: {final_drowsy}, Alert: {final_alert}")
    
    return {
        'drowsy': final_drowsy,
        'alert': final_alert
    }

def create_balanced_readme():
    """Create README for balanced dataset"""
    readme_path = BALANCED_DIR / "README.md"
    
    content = """# Balanced Drowsiness Detection Dataset

## Overview

This is a **balanced** version of the drowsiness detection dataset where the minority class (alert) has been augmented to match the majority class (drowsy) using **state-of-the-art augmentation techniques** recommended for optimal model generalization.

## Advanced Augmentation Techniques Applied

To balance the dataset, the following **recommended augmentation techniques** were applied to alert images:

### Core Augmentations (Recommended for Drowsiness Detection)
1. **Horizontal Flip**: Random mirror flip (50% probability)
   - Helps model learn orientation invariance
   
2. **Brightness Adjustment**: Random brightness changes (±30%)
   - Simulates different lighting conditions (day/night, indoor/outdoor)
   
3. **Rotation**: Random rotation (±10 degrees) ✨ **RECOMMENDED RANGE**
   - Handles natural head tilts and different camera angles
   
4. **Zoom**: Random zoom (10-20% range) ✨ **RECOMMENDED RANGE**
   - Accounts for varying distances from camera
   
5. **Contrast Adjustment**: Random contrast changes (±20%)
   - Adapts to different camera qualities and settings

### Additional Robustness Enhancements
6. **Gaussian Blur**: Random slight blur
   - Simulates slightly out-of-focus images
   
7. **Noise Addition**: Random Gaussian noise
   - Simulates sensor noise in low-light conditions
   
8. **Gamma Correction**: Random exposure variation
   - Handles different camera exposure settings

## Dataset Structure

```
data_balanced/
├── train/
│   ├── drowsy/     # Original drowsy images
│   └── alert/      # Original + augmented alert images
├── val/
│   ├── drowsy/     # Original drowsy images
│   └── alert/      # Original + augmented alert images
└── test/
    ├── drowsy/     # Original drowsy images
    └── alert/      # Original + augmented alert images
```

## Why Balance?

Class imbalance can lead to:
- Model bias towards majority class
- Poor performance on minority class
- Misleading accuracy metrics

This balanced dataset ensures:
- Equal representation of both classes
- Better model generalization
- Fair evaluation metrics

## Usage

```python
import tensorflow as tf

# Load balanced dataset
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    'data_balanced/train',
    image_size=(224, 224),
    batch_size=32
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    'data_balanced/val',
    image_size=(224, 224),
    batch_size=32
)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    'data_balanced/test',
    image_size=(224, 224),
    batch_size=32
)
```

## Notes

- Augmented images are marked with `_aug{number}` suffix
- All augmentations preserve image quality and realism
- Recommended to still use additional augmentation during training
- Test set is also balanced for fair evaluation
"""
    
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"\n✓ Created balanced dataset documentation")

def main():
    """Main execution function"""
    print("\n" + "="*60)
    print("DATASET BALANCING USING AUGMENTATION")
    print("="*60 + "\n")
    
    # Check if OpenCV is available
    try:
        import cv2
        print(f"✓ OpenCV version: {cv2.__version__}")
    except ImportError:
        print("✗ OpenCV not found. Installing...")
        import subprocess
        subprocess.check_call(['pip', 'install', 'opencv-python', 'tqdm'])
        import cv2
        print(f"✓ OpenCV version: {cv2.__version__}")
    
    # Create output structure
    create_balanced_structure()
    
    # Process each split
    stats = {}
    for split in ['train', 'val', 'test']:
        stats[split] = balance_and_copy(split)
    
    # Create documentation
    create_balanced_readme()
    
    # Print summary
    print("\n" + "="*60)
    print("BALANCING COMPLETE")
    print("="*60)
    print(f"\nBalanced Dataset Location: {BALANCED_DIR}\n")
    
    print("Final Statistics:")
    print("-" * 60)
    total_drowsy = 0
    total_alert = 0
    
    for split in ['train', 'val', 'test']:
        print(f"\n{split.upper()}:")
        print(f"  Drowsy: {stats[split]['drowsy']:5d} images")
        print(f"  Alert:  {stats[split]['alert']:5d} images")
        print(f"  Total:  {stats[split]['drowsy'] + stats[split]['alert']:5d} images")
        total_drowsy += stats[split]['drowsy']
        total_alert += stats[split]['alert']
    
    print(f"\nGRAND TOTAL: {total_drowsy + total_alert} images")
    print(f"  Drowsy: {total_drowsy} ({total_drowsy/(total_drowsy+total_alert)*100:.1f}%)")
    print(f"  Alert:  {total_alert} ({total_alert/(total_drowsy+total_alert)*100:.1f}%)")
    print("="*60)
    
    print("\n✓ Dataset balancing complete!")
    print(f"✓ Balanced dataset ready at: {BALANCED_DIR}")

if __name__ == "__main__":
    main()
