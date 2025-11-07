"""
Paired RGB-IR Dataset Loader for Stage 2 Fusion Training
Handles modality separation, temporal stacking, and augmentation
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from pathlib import Path


class PairedModalityDataset(Dataset):
    """
    Dataset that separates RGB and IR modalities from mixed dataset
    Uses heuristics to classify images as RGB vs IR
    """
    def __init__(self, root_dir, split='train', transform=None, num_frames=1):
        """
        Args:
            root_dir: Path to data/ folder
            split: 'train', 'val', or 'test'
            transform: Augmentation transforms
            num_frames: Number of consecutive frames for temporal (1 = single frame)
        """
        self.root_dir = Path(root_dir) / split
        self.transform = transform
        self.num_frames = num_frames
        
        # Collect image pairs
        self.samples = []
        self._load_samples()
        
    def _load_samples(self):
        """Load and classify images into RGB/IR modalities"""
        for class_name in ['alert', 'drowsy']:
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                continue
                
            image_files = sorted(class_dir.glob('*.jpg')) + sorted(class_dir.glob('*.png'))
            
            for img_path in image_files:
                # Classify as RGB or IR using heuristics
                modality = self._classify_modality(img_path)
                
                label = 0 if class_name == 'alert' else 1
                
                self.samples.append({
                    'path': img_path,
                    'modality': modality,
                    'label': label,
                    'class': class_name
                })
                
        # Group by class and create pairs
        self._create_pairs()
        
    def _classify_modality(self, img_path):
        """
        Heuristic classification of image as RGB or IR
        - IR: Low saturation, grayscale-like, low brightness variation
        - RGB: Normal color saturation
        """
        try:
            img = Image.open(img_path).convert('RGB')
            img_np = np.array(img).astype(np.float32) / 255.0
            
            # Compute saturation (std of RGB channels)
            std_across_channels = np.std(img_np, axis=2).mean()
            
            # Compute brightness variation
            brightness = img_np.mean(axis=2)
            brightness_std = np.std(brightness)
            
            # Heuristic thresholds
            if std_across_channels < 0.05 or brightness_std > 0.3:
                return 'ir'  # Low saturation OR high contrast (IR/low-light)
            else:
                return 'rgb'
                
        except Exception:
            return 'rgb'  # Default to RGB if classification fails
            
    def _create_pairs(self):
        """Create RGB-IR pairs from samples"""
        # Separate by modality and class
        rgb_alert = [s for s in self.samples if s['modality'] == 'rgb' and s['class'] == 'alert']
        rgb_drowsy = [s for s in self.samples if s['modality'] == 'rgb' and s['class'] == 'drowsy']
        ir_alert = [s for s in self.samples if s['modality'] == 'ir' and s['class'] == 'alert']
        ir_drowsy = [s for s in self.samples if s['modality'] == 'ir' and s['class'] == 'drowsy']
        
        # Create pairs (RGB-IR from same class)
        self.pairs = []
        
        # Alert pairs
        for i in range(min(len(rgb_alert), len(ir_alert))):
            self.pairs.append({
                'rgb_path': rgb_alert[i]['path'],
                'ir_path': ir_alert[i]['path'],
                'label': 0
            })
            
        # Drowsy pairs
        for i in range(min(len(rgb_drowsy), len(ir_drowsy))):
            self.pairs.append({
                'rgb_path': rgb_drowsy[i]['path'],
                'ir_path': ir_drowsy[i]['path'],
                'label': 1
            })
            
        print(f"Created {len(self.pairs)} RGB-IR pairs")
        print(f"  RGB images: {len(rgb_alert) + len(rgb_drowsy)}")
        print(f"  IR images: {len(ir_alert) + len(ir_drowsy)}")
        
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        """
        Returns:
            rgb_img: [3, 224, 224] or [T, 3, 224, 224] for temporal
            ir_img: [3, 224, 224] or [T, 3, 224, 224] for temporal
            label: 0 or 1
        """
        pair = self.pairs[idx]
        
        # Load RGB image
        rgb_img = Image.open(pair['rgb_path']).convert('RGB')
        
        # Load IR image (convert to RGB for model compatibility)
        ir_img = Image.open(pair['ir_path']).convert('RGB')
        
        # Apply transforms
        if self.transform:
            rgb_img = self.transform(rgb_img)
            ir_img = self.transform(ir_img)
        else:
            # Default normalization
            to_tensor = transforms.ToTensor()
            normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                            std=[0.229, 0.224, 0.225])
            rgb_img = normalize(to_tensor(rgb_img))
            ir_img = normalize(to_tensor(ir_img))
            
        # Handle temporal stacking (duplicate single frame if needed)
        if self.num_frames > 1:
            rgb_img = rgb_img.unsqueeze(0).repeat(self.num_frames, 1, 1, 1)
            ir_img = ir_img.unsqueeze(0).repeat(self.num_frames, 1, 1, 1)
            
        label = torch.tensor(pair['label'], dtype=torch.float32)
        
        return rgb_img, ir_img, label


# === Data Augmentation ===

def get_train_transforms():
    """Training augmentation for fusion model"""
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

def get_val_transforms():
    """Validation/test transforms (no augmentation)"""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])


# === DataLoader Factory ===

def create_fusion_dataloaders(data_dir, batch_size=32, num_workers=4, num_frames=1):
    """
    Create train/val/test dataloaders for fusion model
    """
    train_dataset = PairedModalityDataset(
        root_dir=data_dir,
        split='train',
        transform=get_train_transforms(),
        num_frames=num_frames
    )
    
    val_dataset = PairedModalityDataset(
        root_dir=data_dir,
        split='val',
        transform=get_val_transforms(),
        num_frames=num_frames
    )
    
    test_dataset = PairedModalityDataset(
        root_dir=data_dir,
        split='test',
        transform=get_val_transforms(),
        num_frames=num_frames
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    print("=" * 70)
    print("Testing Paired Modality Dataset")
    print("=" * 70)
    
    # Test dataset creation - use dynamic path
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from config import PATHS
    
    data_dir = str(PATHS.DATA_ROOT)
    
    print(f"\n[1] Testing with data directory: {data_dir}")
    print("-" * 70)
    
    try:
        train_loader, val_loader, test_loader = create_fusion_dataloaders(
            data_dir=data_dir,
            batch_size=8,
            num_workers=0,  # Use 0 for testing
            num_frames=1
        )
        
        print(f"\n✓ Train batches: {len(train_loader)}")
        print(f"✓ Val batches:   {len(val_loader)}")
        print(f"✓ Test batches:  {len(test_loader)}")
        
        # Test a batch
        print("\n[2] Testing batch loading...")
        print("-" * 70)
        rgb_batch, ir_batch, labels = next(iter(train_loader))
        
        print(f"RGB batch shape:  {rgb_batch.shape}")
        print(f"IR batch shape:   {ir_batch.shape}")
        print(f"Labels shape:     {labels.shape}")
        print(f"Label distribution: {labels.sum().item():.0f} drowsy, {(len(labels) - labels.sum()).item():.0f} alert")
        
        print("\n" + "=" * 70)
        print("Dataset tests passed! ✓")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n⚠ Error during testing: {e}")
        print("This is expected if data/ folder is not properly organized.")
        print("Run data_setup/reorganize_dataset.py and data_setup/balance_dataset.py first.")
