"""
Knowledge Distillation Training Script
=====================================
Train lightweight student models using knowledge from the fusion teacher.

Usage:
    python knowledge_distillation/train_distillation.py
    python knowledge_distillation/train_distillation.py --student mobilenet_v3_small --temperature 3
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import json
from tqdm import tqdm
from datetime import datetime
import argparse

from config import PATHS, FUSION_CFG, setup_project
from knowledge_distillation.student_models import get_student_model
from knowledge_distillation.distillation_loss import get_distillation_loss


# ============================================================================
# SECTION 1: UTILITIES
# ============================================================================

def load_teacher_model(teacher_path: Path, device: torch.device) -> nn.Module:
    """
    Load frozen teacher model.
    
    Args:
        teacher_path: Path to teacher checkpoint
        device: Device to load model on
    
    Returns:
        Teacher model (frozen, eval mode)
    """
    from Fusion_Experiment_01.models.dual_stream_model import DualStreamFusionModel
    
    print(f"Loading teacher model from: {teacher_path.name}")
    
    # Create model with correct parameters
    teacher = DualStreamFusionModel(
        rgb_weights_path=None,
        num_classes=1,
        freeze_rgb=True,
        use_temporal=False,
        num_frames=3,
        temporal_method='conv',
        use_spatial_attention=False
    )
    
    # Load checkpoint
    checkpoint = torch.load(teacher_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        teacher.load_state_dict(checkpoint['model_state_dict'])
    else:
        teacher.load_state_dict(checkpoint)
    
    # Freeze and set to eval
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False
    
    teacher = teacher.to(device)
    
    print(f"✓ Teacher loaded ({sum(p.numel() for p in teacher.parameters()):,} params)")
    
    return teacher


def get_dataloaders(batch_size: int = 32, num_workers: int = 4, augment: str = 'standard'):
    """Get train/val/test dataloaders."""
    from torch.utils.data import Dataset
    from PIL import Image
    import os
    
    class SimpleDataset(Dataset):
        """Simple image dataset."""
        def __init__(self, root_dir, split='train', transform=None):
            self.root_dir = Path(root_dir) / split
            self.transform = transform
            
            # Load images
            self.samples = []
            for class_idx, class_name in enumerate(['alert', 'drowsy']):
                class_dir = self.root_dir / class_name
                if not class_dir.exists():
                    continue
                
                for img_path in class_dir.glob('*.jpg'):
                    self.samples.append((str(img_path), class_idx))
                for img_path in class_dir.glob('*.png'):
                    self.samples.append((str(img_path), class_idx))
        
        def __len__(self):
            return len(self.samples)
        
        def __getitem__(self, idx):
            img_path, label = self.samples[idx]
            image = Image.open(img_path).convert('RGB')
            
            if self.transform:
                image = self.transform(image)
            
            return image, torch.tensor([label], dtype=torch.float32)
    
    # Transforms
    if augment == 'strong':
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2)
        ])
    else:  # standard
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Datasets
    train_dataset = SimpleDataset(PATHS.DATA_ROOT, 'train', train_transform)
    val_dataset = SimpleDataset(PATHS.DATA_ROOT, 'val', val_transform)
    test_dataset = SimpleDataset(PATHS.DATA_ROOT, 'test', val_transform)
    
    # Dataloaders (num_workers=0 for Windows compatibility)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True
    )
    
    print(f"✓ Train: {len(train_dataset):,} samples ({len(train_loader)} batches)")
    print(f"✓ Val:   {len(val_dataset):,} samples ({len(val_loader)} batches)")
    print(f"✓ Test:  {len(test_dataset):,} samples ({len(test_loader)} batches)")
    
    return train_loader, val_loader, test_loader


def compute_metrics(outputs: torch.Tensor, labels: torch.Tensor) -> dict:
    """Compute evaluation metrics."""
    from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
    
    preds = (torch.sigmoid(outputs) > 0.5).cpu().numpy()
    labels = labels.cpu().numpy()
    
    return {
        'accuracy': accuracy_score(labels, preds),
        'precision': precision_score(labels, preds, zero_division=0),
        'recall': recall_score(labels, preds, zero_division=0),
        'f1': f1_score(labels, preds, zero_division=0)
    }


# ============================================================================
# SECTION 2: TRAINING & VALIDATION
# ============================================================================

def train_epoch(
    student: nn.Module,
    teacher: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_amp: bool = True,
    grad_clip: float = 1.0
) -> dict:
    """Train for one epoch."""
    student.train()
    teacher.eval()
    
    total_loss = 0.0
    hard_loss = 0.0
    soft_loss = 0.0
    all_outputs = []
    all_labels = []
    
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    
    pbar = tqdm(train_loader, desc="Training", leave=False)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        # Forward pass with mixed precision
        with torch.amp.autocast('cuda', enabled=use_amp):
            # Student predictions
            student_logits = student(images)
            
            # Teacher predictions (no grad)
            with torch.no_grad():
                # Teacher expects RGB+IR, but we only have single images
                # Use same image for both streams
                teacher_logits = teacher(images, images)
            
            # Distillation loss
            loss, loss_dict = criterion(student_logits, teacher_logits, labels)
        
        # Backward pass
        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            # Gradient clipping
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            # Gradient clipping
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), grad_clip)
            optimizer.step()
        
        # Track metrics
        total_loss += loss_dict['total']
        hard_loss += loss_dict['hard']
        soft_loss += loss_dict['soft']
        all_outputs.append(student_logits.detach())
        all_labels.append(labels)
        
        pbar.set_postfix({
            'loss': f"{loss_dict['total']:.4f}",
            'hard': f"{loss_dict['hard']:.4f}",
            'soft': f"{loss_dict['soft']:.4f}"
        })
    
    # Compute metrics
    all_outputs = torch.cat(all_outputs)
    all_labels = torch.cat(all_labels)
    metrics = compute_metrics(all_outputs, all_labels)
    
    metrics.update({
        'loss': total_loss / len(train_loader),
        'hard_loss': hard_loss / len(train_loader),
        'soft_loss': soft_loss / len(train_loader)
    })
    
    return metrics


@torch.no_grad()
def validate(
    student: nn.Module,
    val_loader: DataLoader,
    device: torch.device
) -> dict:
    """Validate student model."""
    student.eval()
    
    all_outputs = []
    all_labels = []
    total_loss = 0.0
    
    criterion = nn.BCEWithLogitsLoss()
    
    for images, labels in tqdm(val_loader, desc="Validation", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        outputs = student(images)
        loss = criterion(outputs, labels)
        
        total_loss += loss.item()
        all_outputs.append(outputs)
        all_labels.append(labels)
    
    # Compute metrics
    all_outputs = torch.cat(all_outputs)
    all_labels = torch.cat(all_labels)
    metrics = compute_metrics(all_outputs, all_labels)
    metrics['loss'] = total_loss / len(val_loader)
    
    return metrics


# ============================================================================
# SECTION 3: MAIN TRAINING LOOP
# ============================================================================

def main():
    """Main training function."""
    
    # Parse arguments
    parser = argparse.ArgumentParser(description='Knowledge Distillation Training')
    parser.add_argument('--student', type=str, default='mobilenet_v3_small',
                       choices=['mobilenet_v3_small', 'efficientnet_lite0', 'tiny_mobile'],
                       help='Student model architecture')
    parser.add_argument('--teacher', type=str, default=None,
                       help='Path to teacher model (default: best fusion model)')
    parser.add_argument('--temperature', type=float, default=3.0,
                       help='Distillation temperature')
    parser.add_argument('--alpha', type=float, default=0.7,
                       help='Weight for hard loss (1-alpha for soft loss)')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--scheduler', type=str, default='onecycle',
                       choices=['onecycle', 'cosine'],
                       help='Learning rate scheduler')
    parser.add_argument('--patience', type=int, default=8,
                       help='Early stopping patience')
    parser.add_argument('--grad-clip', type=float, default=1.0,
                       help='Gradient clipping value')
    parser.add_argument('--no-amp', action='store_true',
                       help='Disable mixed precision')
    parser.add_argument('--augment', type=str, default='standard',
                       choices=['standard', 'strong'],
                       help='Data augmentation strength')
    parser.add_argument('--optimizer', type=str, default='adamw',
                       choices=['adamw', 'adam', 'radam', 'sgd'],
                       help='Optimizer type')
    args = parser.parse_args()
    
    # Setup
    print("\n" + "=" * 80)
    print("STAGE 3: KNOWLEDGE DISTILLATION")
    print("=" * 80)
    
    setup_project()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")
    if device.type == 'cuda':
        print(f"    GPU: {torch.cuda.get_device_name(0)}")
    
    # Create experiment directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = PATHS.OUTPUTS / 'distillation' / f"{args.student}_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n📁 Experiment: {exp_dir.name}")
    
    # Load teacher
    print("\n" + "-" * 80)
    print("[1/5] LOADING TEACHER MODEL")
    print("-" * 80)
    
    if args.teacher:
        teacher_path = Path(args.teacher)
    else:
        # Find best fusion model
        fusion_checkpoints = list(PATHS.CHECKPOINTS.glob('fusion_exp_*/best_fusion_model.pt'))
        if not fusion_checkpoints:
            raise FileNotFoundError("No fusion model found. Train Stage 2 first.")
        teacher_path = sorted(fusion_checkpoints)[-1]  # Latest
    
    teacher = load_teacher_model(teacher_path, device)
    
    # Create student
    print("\n" + "-" * 80)
    print("[2/5] CREATING STUDENT MODEL")
    print("-" * 80)
    
    student = get_student_model(args.student, num_classes=1, pretrained=True, dropout=0.2)
    student = student.to(device)
    
    total_params = student.get_num_params()
    print(f"✓ Student: {args.student}")
    print(f"✓ Parameters: {total_params:,}")
    print(f"✓ Size: {total_params * 4 / (1024**2):.2f} MB (FP32)")
    
    if total_params > 3_000_000:
        print(f"⚠️  Warning: Exceeds 3M param target by {total_params - 3_000_000:,}")
    
    # Load data
    print("\n" + "-" * 80)
    print("[3/5] LOADING DATASETS")
    print("-" * 80)
    
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=4,
        augment=args.augment
    )
    
    # Setup training
    print("\n" + "-" * 80)
    print("[4/5] TRAINING SETUP")
    print("-" * 80)
    
    criterion = get_distillation_loss('standard', alpha=args.alpha, temperature=args.temperature)
    
    # Optimizer selection
    if args.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=5e-4)
    elif args.optimizer == 'adam':
        optimizer = torch.optim.Adam(student.parameters(), lr=args.lr, weight_decay=5e-4)
    elif args.optimizer == 'radam':
        optimizer = torch.optim.RAdam(student.parameters(), lr=args.lr, weight_decay=5e-4)
    elif args.optimizer == 'sgd':
        optimizer = torch.optim.SGD(student.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")
    
    # Learning rate scheduler
    if args.scheduler == 'onecycle':
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.lr,
            epochs=args.epochs,
            steps_per_epoch=len(train_loader),
            pct_start=0.1
        )
    elif args.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=1e-6
        )
    
    print(f"✓ Loss: Distillation (α={args.alpha}, T={args.temperature})")
    print(f"✓ Optimizer: {args.optimizer.upper()} (lr={args.lr}, wd=5e-4)")
    print(f"✓ Scheduler: {args.scheduler}")
    print(f"✓ Augmentation: {args.augment}")
    print(f"✓ Gradient Clip: {args.grad_clip}")
    print(f"✓ Mixed Precision: {'ENABLED' if not args.no_amp else 'DISABLED'}")
    print(f"✓ Early Stop Patience: {args.patience}")
    
    # Training loop
    print("\n" + "-" * 80)
    print("[5/5] TRAINING")
    print("-" * 80)
    print(f"\nTraining for {args.epochs} epochs...")
    
    best_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    
    history = {
        'train_loss': [],
        'train_f1': [],
        'val_loss': [],
        'val_f1': []
    }
    
    for epoch in range(1, args.epochs + 1):
        print(f"\n{'=' * 80}")
        
        # Train
        train_metrics = train_epoch(
            student, teacher, train_loader, criterion, optimizer, device,
            use_amp=not args.no_amp,
            grad_clip=args.grad_clip
        )
        
        # Validate
        val_metrics = validate(student, val_loader, device)
        
        # Update scheduler
        if args.scheduler == 'onecycle':
            scheduler.step()
        elif args.scheduler == 'cosine':
            scheduler.step()
        
        # Print metrics
        print(f"Epoch {epoch:02d}/{args.epochs}")
        print(f"  Train → Loss: {train_metrics['loss']:.4f} | F1: {train_metrics['f1']:.4f} | "
              f"Acc: {train_metrics['accuracy']:.4f}")
        print(f"  Val   → Loss: {val_metrics['loss']:.4f} | F1: {val_metrics['f1']:.4f} | "
              f"Acc: {val_metrics['accuracy']:.4f}")
        
        # Save history
        history['train_loss'].append(train_metrics['loss'])
        history['train_f1'].append(train_metrics['f1'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_f1'].append(val_metrics['f1'])
        
        # Save best model
        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            best_epoch = epoch
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': student.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': val_metrics,
                'args': vars(args)
            }, exp_dir / 'best_student_model.pt')
            
            print(f"  ★ NEW BEST F1: {best_f1:.4f} (saved)")
        else:
            patience_counter += 1
            print(f"  Patience: {patience_counter}/{args.patience}")
        
        # Early stopping
        if patience_counter >= args.patience:
            print(f"\n⏹ EARLY STOPPING triggered at epoch {epoch}")
            print(f"   Best validation F1: {best_f1:.4f} (epoch {best_epoch})")
            break
    
    # Final evaluation
    print("\n" + "=" * 80)
    print("FINAL EVALUATION")
    print("n" + "=" * 80)
    
    # Load best model
    checkpoint = torch.load(exp_dir / 'best_student_model.pt')
    student.load_state_dict(checkpoint['model_state_dict'])
    
    # Test
    test_metrics = validate(student, test_loader, device)
    
    print(f"\n📊 Best Student Model (Epoch {best_epoch}):")
    print(f"   Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"   Precision: {test_metrics['precision']:.4f}")
    print(f"   Recall:    {test_metrics['recall']:.4f}")
    print(f"   F1-Score:  {test_metrics['f1']:.4f}")
    
    # Save results
    results = {
        'student_model': args.student,
        'teacher_model': str(teacher_path),
        'temperature': args.temperature,
        'alpha': args.alpha,
        'total_params': total_params,
        'best_epoch': best_epoch,
        'test_metrics': test_metrics,
        'history': history
    }
    
    with open(exp_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved: {exp_dir / 'results.json'}")
    print(f"✓ Best model: {exp_dir / 'best_student_model.pt'}")
    
    # Check if meets target
    print("\n" + "=" * 80)
    if test_metrics['f1'] >= 0.96 and total_params <= 3_000_000:
        print("✅ SUCCESS! Student model meets targets:")
        print(f"   ✓ F1-Score: {test_metrics['f1']:.4f} ≥ 0.96")
        print(f"   ✓ Parameters: {total_params:,} ≤ 3,000,000")
    else:
        print("⚠️  Student model needs improvement:")
        if test_metrics['f1'] < 0.96:
            print(f"   ✗ F1-Score: {test_metrics['f1']:.4f} < 0.96")
        if total_params > 3_000_000:
            print(f"   ✗ Parameters: {total_params:,} > 3,000,000")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
