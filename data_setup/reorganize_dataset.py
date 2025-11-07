"""
Dataset Standardization Script for Drowsiness Detection

This script reorganizes the dataset into a standardized structure:
- Splits data into train (70%), validation (15%), and test (15%)
- Creates clear categories: drowsy and alert
- Removes duplicates and ensures data quality
"""

import os
import shutil
from pathlib import Path
from collections import defaultdict
import random

# Set random seed for reproducibility
random.seed(42)

# Define paths
BASE_DIR = Path(r"c:\Users\SHOAIB-CHANDA\OneDrive\Desktop\DR1")
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "data"

# Define split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

def create_output_structure():
    """Create the standardized output directory structure"""
    splits = ['train', 'val', 'test']
    categories = ['drowsy', 'alert']
    
    for split in splits:
        for category in categories:
            path = OUTPUT_DIR / split / category
            path.mkdir(parents=True, exist_ok=True)
    
    print(f"✓ Created output directory structure at {OUTPUT_DIR}")

def collect_files():
    """Collect all files and categorize them"""
    files = {
        'drowsy': [],
        'alert': []
    }
    
    # 1. CEW dataset - closed eyes (drowsy)
    cew_closed = DATASET_DIR / "CEW" / "closed"
    if cew_closed.exists():
        drowsy_files = list(cew_closed.glob("*.jpg")) + list(cew_closed.glob("*.png"))
        files['drowsy'].extend(drowsy_files)
        print(f"✓ Found {len(drowsy_files)} closed eye images from CEW dataset")
    
    # 2. D3SSubjectData - categorize by behavior
    d3s_dir = DATASET_DIR / "D3SSubjectData"
    if d3s_dir.exists():
        for subject_dir in d3s_dir.glob("Sub*"):
            # Drowsy indicators: Eyeclose, Yawn
            for drowsy_cat in ['Eyeclose', 'Yawn']:
                cat_path = subject_dir / drowsy_cat
                if cat_path.exists():
                    drowsy_imgs = list(cat_path.glob("*.jpg")) + list(cat_path.glob("*.png"))
                    files['drowsy'].extend(drowsy_imgs)
            
            # Alert indicators: Neutral, Happy
            for alert_cat in ['Neutral', 'Happy']:
                cat_path = subject_dir / alert_cat
                if cat_path.exists():
                    alert_imgs = list(cat_path.glob("*.jpg")) + list(cat_path.glob("*.png"))
                    files['alert'].extend(alert_imgs)
        
        print(f"✓ Processed D3SSubjectData")
    
    # 3. dataset_B_Eye_Images
    dataset_b = DATASET_DIR / "dataset_B_Eye_Images"
    if dataset_b.exists():
        # Closed eyes = drowsy
        for closed_dir in ['closedLeftEyes', 'closedRightEyes']:
            path = dataset_b / closed_dir
            if path.exists():
                closed_imgs = list(path.glob("*.jpg")) + list(path.glob("*.png"))
                files['drowsy'].extend(closed_imgs)
        
        # Open eyes = alert
        for open_dir in ['openLeftEyes', 'openRightEyes']:
            path = dataset_b / open_dir
            if path.exists():
                open_imgs = list(path.glob("*.jpg")) + list(path.glob("*.png"))
                files['alert'].extend(open_imgs)
        
        print(f"✓ Processed dataset_B_Eye_Images")
    
    # 4. train_data - already has drowsy category
    train_data_drowsy = DATASET_DIR / "train_data" / "drowsy"
    if train_data_drowsy.exists():
        existing_drowsy = list(train_data_drowsy.glob("*.jpg")) + list(train_data_drowsy.glob("*.png"))
        files['drowsy'].extend(existing_drowsy)
        print(f"✓ Found {len(existing_drowsy)} images from existing train_data")
    
    return files

def remove_duplicates(files_dict):
    """Remove duplicate files based on filename"""
    cleaned = {}
    for category, file_list in files_dict.items():
        seen = set()
        unique_files = []
        
        for file_path in file_list:
            # Use filename and file size as unique identifier
            identifier = (file_path.name, file_path.stat().st_size)
            if identifier not in seen:
                seen.add(identifier)
                unique_files.append(file_path)
        
        cleaned[category] = unique_files
        duplicates_removed = len(file_list) - len(unique_files)
        print(f"✓ Category '{category}': {len(unique_files)} unique files ({duplicates_removed} duplicates removed)")
    
    return cleaned

def split_data(files_list):
    """Split files into train, val, and test sets"""
    # Shuffle the data
    random.shuffle(files_list)
    
    total = len(files_list)
    train_end = int(total * TRAIN_RATIO)
    val_end = int(total * (TRAIN_RATIO + VAL_RATIO))
    
    return {
        'train': files_list[:train_end],
        'val': files_list[train_end:val_end],
        'test': files_list[val_end:]
    }

def copy_files(files_dict):
    """Copy files to the new structure"""
    stats = defaultdict(lambda: defaultdict(int))
    
    for category, file_list in files_dict.items():
        print(f"\n Processing {category} category ({len(file_list)} files)...")
        
        # Split the data
        splits = split_data(file_list)
        
        # Copy files to appropriate directories
        for split_name, split_files in splits.items():
            dest_dir = OUTPUT_DIR / split_name / category
            
            for idx, src_file in enumerate(split_files):
                # Create a unique filename to avoid collisions
                # Format: category_source_originalname
                source_tag = src_file.parent.name
                new_name = f"{category}_{source_tag}_{src_file.name}"
                dest_file = dest_dir / new_name
                
                # Copy the file
                shutil.copy2(src_file, dest_file)
                stats[split_name][category] += 1
            
            print(f"  ✓ {split_name}: {len(split_files)} files")
    
    return stats

def print_summary(stats):
    """Print final statistics"""
    print("\n" + "="*60)
    print("DATASET STANDARDIZATION COMPLETE")
    print("="*60)
    print(f"\nOutput Directory: {OUTPUT_DIR}")
    print("\nDataset Statistics:")
    print("-" * 60)
    
    total_files = 0
    for split in ['train', 'val', 'test']:
        print(f"\n{split.upper()}:")
        split_total = 0
        for category in ['drowsy', 'alert']:
            count = stats[split][category]
            split_total += count
            total_files += count
            print(f"  {category.capitalize():10s}: {count:5d} images")
        print(f"  {'Total':10s}: {split_total:5d} images ({split_total/sum(stats[split].values())*100:.1f}%)")
    
    print(f"\nGRAND TOTAL: {total_files} images")
    print("\nClass Balance:")
    total_drowsy = sum(stats[split]['drowsy'] for split in ['train', 'val', 'test'])
    total_alert = sum(stats[split]['alert'] for split in ['train', 'val', 'test'])
    print(f"  Drowsy: {total_drowsy} ({total_drowsy/total_files*100:.1f}%)")
    print(f"  Alert:  {total_alert} ({total_alert/total_files*100:.1f}%)")
    print("="*60)

def create_dataset_info():
    """Create a README file with dataset information"""
    readme_path = OUTPUT_DIR / "README.md"
    
    content = """# Drowsiness Detection Dataset

## Dataset Structure

```
data/
├── train/
│   ├── drowsy/     # Training images of drowsy/sleepy state
│   └── alert/      # Training images of alert/awake state
├── val/
│   ├── drowsy/     # Validation images of drowsy/sleepy state
│   └── alert/      # Validation images of alert/awake state
└── test/
    ├── drowsy/     # Test images of drowsy/sleepy state
    └── alert/      # Test images of alert/awake state
```

## Categories

### Drowsy
Indicators of drowsiness include:
- Closed eyes (eye closure)
- Yawning
- Slow blink patterns
- Heavy eyelids

### Alert
Indicators of alertness include:
- Open eyes
- Neutral facial expression
- Positive expressions (happy, focused)

## Data Split

- **Training Set**: 70% of data
- **Validation Set**: 15% of data
- **Test Set**: 15% of data

## Source Datasets

This standardized dataset combines multiple sources:
1. **CEW Dataset**: Closed Eye in the Wild dataset
2. **D3S Subject Data**: Driver drowsiness detection with multiple subjects
3. **Dataset B**: Eye images (left/right, open/closed)
4. **Existing Training Data**: Pre-labeled drowsy images

## Usage

For training a drowsiness detection model:

```python
import tensorflow as tf

# Image size
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Create datasets
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    'data/train',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    'data/val',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    'data/test',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)
```

## Recommended Augmentations

For better model generalization:
- Random horizontal flip
- Random brightness adjustment
- Random rotation (±10 degrees)
- Random zoom (10-20%)
- Normalization (0-1 or standardization)

## Notes

- All images are properly labeled and deduplicated
- File naming convention: `category_source_originalname.ext`
- Maintain class balance during training (use class weights if needed)
- Consider temporal sequences for video-based drowsiness detection
"""
    
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"\n✓ Created dataset documentation at {readme_path}")

def main():
    """Main execution function"""
    print("\n" + "="*60)
    print("DROWSINESS DETECTION DATASET STANDARDIZATION")
    print("="*60 + "\n")
    
    # Step 1: Create output structure
    print("Step 1: Creating output directory structure...")
    create_output_structure()
    
    # Step 2: Collect all files
    print("\nStep 2: Collecting files from source datasets...")
    all_files = collect_files()
    
    # Step 3: Remove duplicates
    print("\nStep 3: Removing duplicates...")
    unique_files = remove_duplicates(all_files)
    
    # Step 4: Copy files to new structure
    print("\nStep 4: Organizing files into train/val/test splits...")
    stats = copy_files(unique_files)
    
    # Step 5: Create documentation
    print("\nStep 5: Creating dataset documentation...")
    create_dataset_info()
    
    # Step 6: Print summary
    print_summary(stats)
    
    print("\n✓ Dataset standardization complete!")
    print(f"✓ You can now use the data from: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
