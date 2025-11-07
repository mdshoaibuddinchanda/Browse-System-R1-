"""
Stage 2: Dual-Stream RGB-IR Fusion Training
===========================================
Trains explicit multimodal fusion with Cross-Attention Fusion Block (CAFB).

Features:
- Dynamic path resolution (works on any machine)
- Gradient clipping + NaN protection
- Mixed precision training (AMP)
- Early stopping with validation monitoring
- Comprehensive metrics tracking
- Clean output organization

Usage:
    python Fusion_Experiment_01/train_fusion.py
    python Fusion_Experiment_01/train_fusion.py --experiment my_experiment_name
    python Fusion_Experiment_01/train_fusion.py --dry-run  # Test setup
"""

import argparse
import sys
from pathlib import Path
import time
import json

import torch
import torch.nn as nn
import torch.amp as amp
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).parent / 'models'))

from config import PATHS, FUSION_CFG, setup_project
from models.dual_stream_model import create_fusion_model
from models.paired_dataset import create_fusion_dataloaders


# ============================================================================
# UTILITIES
# ============================================================================

def get_experiment_dir(experiment_name=None):
    """Create experiment directory with timestamp"""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    
    if experiment_name:
        exp_name = f"{experiment_name}_{timestamp}"
    else:
        exp_name = f"fusion_exp_{timestamp}"
    
    exp_dir = PATHS.RESULTS / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    # Create checkpoint directory for this experiment
    ckpt_dir = PATHS.CHECKPOINTS / exp_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    return exp_dir, ckpt_dir


def compute_metrics(predictions, labels, threshold=0.5):
    """
    Compute classification metrics
    
    Returns:
        dict: accuracy, precision, recall, F1, confusion matrix values
    """
    preds_binary = (predictions > threshold).float()
    
    tp = ((preds_binary == 1) & (labels == 1)).sum().item()
    tn = ((preds_binary == 0) & (labels == 0)).sum().item()
    fp = ((preds_binary == 1) & (labels == 0)).sum().item()
    fn = ((preds_binary == 0) & (labels == 1)).sum().item()
    
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn
    }


# ============================================================================
# TRAINING & VALIDATION
# ============================================================================

def train_one_epoch(model, train_loader, criterion, optimizer, scheduler, 
                   scaler, device, config, epoch):
    """
    Train for one epoch with gradient clipping and NaN protection
    """
    model.train()
    
    running_loss = 0.0
    all_preds = []
    all_labels = []
    num_batches = len(train_loader)
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1:02d}/{config.num_epochs:02d} [TRAIN]")
    
    for batch_idx, (rgb_imgs, ir_imgs, labels) in enumerate(pbar):
        # Move to device
        rgb_imgs = rgb_imgs.to(device, non_blocking=True)
        ir_imgs = ir_imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).unsqueeze(1)
        
        optimizer.zero_grad(set_to_none=True)  # Faster than zero_grad()
        
        # === FORWARD PASS ===
        if config.use_amp:
            with amp.autocast(device_type=device.type):
                logits = model(rgb_imgs, ir_imgs)
                loss = criterion(logits, labels)
            
            # NaN/Inf detection
            if not torch.isfinite(loss):
                print(f"\n⚠ NaN/Inf loss at epoch {epoch+1}, batch {batch_idx+1}: {loss.item()}")
                if config.skip_nan_updates:
                    continue
            
            # === BACKWARD PASS (with gradient scaling) ===
            scaler.scale(loss).backward()
            
            # Unscale gradients before clipping
            if config.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            
            # Optimizer step
            scaler.step(optimizer)
            scaler.update()
            
        else:
            # Without AMP
            logits = model(rgb_imgs, ir_imgs)
            loss = criterion(logits, labels)
            
            if not torch.isfinite(loss):
                print(f"\n⚠ NaN/Inf loss at epoch {epoch+1}, batch {batch_idx+1}: {loss.item()}")
                if config.skip_nan_updates:
                    continue
            
            loss.backward()
            
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            
            optimizer.step()
        
        # Update learning rate
        scheduler.step()
        
        # === COLLECT PREDICTIONS ===
        with torch.no_grad():
            preds = torch.sigmoid(logits)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
        
        running_loss += loss.item()
        
        # Update progress bar
        if (batch_idx + 1) % config.print_freq == 0:
            avg_loss = running_loss / (batch_idx + 1)
            current_lr = optimizer.param_groups[0]['lr']
            pbar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'lr': f'{current_lr:.2e}'
            })
    
    # === COMPUTE EPOCH METRICS ===
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    metrics = compute_metrics(all_preds, all_labels)
    avg_loss = running_loss / num_batches
    
    return avg_loss, metrics


@torch.no_grad()
def validate(model, val_loader, criterion, device, config, split='VAL'):
    """
    Validation/Test evaluation
    """
    model.eval()
    
    running_loss = 0.0
    all_preds = []
    all_labels = []
    num_batches = len(val_loader)
    
    pbar = tqdm(val_loader, desc=f"[{split}]", leave=False)
    
    for rgb_imgs, ir_imgs, labels in pbar:
        rgb_imgs = rgb_imgs.to(device, non_blocking=True)
        ir_imgs = ir_imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).unsqueeze(1)
        
        # Forward pass
        if config.use_amp:
            with amp.autocast(device_type=device.type):
                logits = model(rgb_imgs, ir_imgs)
                loss = criterion(logits, labels)
        else:
            logits = model(rgb_imgs, ir_imgs)
            loss = criterion(logits, labels)
        
        # Predictions
        preds = torch.sigmoid(logits)
        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())
        running_loss += loss.item()
    
    # Compute metrics
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    metrics = compute_metrics(all_preds, all_labels)
    avg_loss = running_loss / num_batches
    
    return avg_loss, metrics


# ============================================================================
# MAIN TRAINING PIPELINE
# ============================================================================

def main():
    # === PARSE ARGUMENTS ===
    parser = argparse.ArgumentParser(description='Stage 2: Fusion Training')
    parser.add_argument('--experiment', type=str, default=None,
                       help='Experiment name (auto-timestamped)')
    parser.add_argument('--dry-run', action='store_true',
                       help='Test setup without training')
    parser.add_argument('--resume', action='store_true',
                       help='Resume from checkpoint (not implemented)')
    args = parser.parse_args()
    
    # === SETUP PROJECT ===
    print("\n" + "=" * 80)
    print("STAGE 2: DUAL-STREAM RGB-IR FUSION TRAINING")
    print("=" * 80)
    
    setup_project()
    
    # === DEVICE SETUP ===
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")
    if device.type == 'cuda':
        print(f"    GPU: {torch.cuda.get_device_name(0)}")
        print(f"    Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # === EXPERIMENT DIRECTORY ===
    exp_dir, ckpt_dir = get_experiment_dir(args.experiment)
    print(f"\n📁 Experiment: {exp_dir.name}")
    print(f"   Results  → {exp_dir}")
    print(f"   Checkpoints → {ckpt_dir}")
    
    # === LOAD DATA ===
    print("\n" + "-" * 80)
    print("[1/4] LOADING DATASETS")
    print("-" * 80)
    
    train_loader, val_loader, test_loader = create_fusion_dataloaders(
        data_dir=str(PATHS.DATA_ROOT),
        batch_size=FUSION_CFG.batch_size,
        num_workers=FUSION_CFG.num_workers,
        num_frames=FUSION_CFG.num_frames if FUSION_CFG.use_temporal else 1
    )
    
    print(f"✓ Train: {len(train_loader)} batches ({len(train_loader.dataset)} samples)")
    print(f"✓ Val:   {len(val_loader)} batches ({len(val_loader.dataset)} samples)")
    print(f"✓ Test:  {len(test_loader)} batches ({len(test_loader.dataset)} samples)")
    
    # === CREATE MODEL ===
    print("\n" + "-" * 80)
    print("[2/4] CREATING FUSION MODEL")
    print("-" * 80)
    
    # Get baseline model path
    try:
        baseline_path = PATHS.get_baseline_model_path()
        print(f"✓ Baseline model: {baseline_path.name}")
    except FileNotFoundError as e:
        print(f"⚠ {e}")
        print("  Continuing with random RGB initialization (may be unstable)")
        baseline_path = None
    
    model_config = {
        'rgb_weights_path': str(baseline_path) if baseline_path else None,
        'num_classes': 1,
        'freeze_rgb': FUSION_CFG.freeze_rgb,
        'use_temporal': FUSION_CFG.use_temporal,
        'num_frames': FUSION_CFG.num_frames,
        'temporal_method': FUSION_CFG.temporal_method,
        'use_spatial_attention': FUSION_CFG.use_spatial_attention
    }
    
    model = create_fusion_model(model_config)
    model = model.to(device)
    
    print(f"✓ Total parameters:     {model.get_total_params():,}")
    print(f"✓ Trainable parameters: {model.get_trainable_params():,}")
    print(f"✓ RGB branch: {'FROZEN' if FUSION_CFG.freeze_rgb else 'TRAINABLE'}")
    print(f"✓ IR branch:  TRAINABLE")
    
    # === TRAINING SETUP ===
    print("\n" + "-" * 80)
    print("[3/4] TRAINING SETUP")
    print("-" * 80)
    
    criterion = nn.BCEWithLogitsLoss()
    
    optimizer = AdamW(
        model.parameters(),
        lr=FUSION_CFG.learning_rate,
        weight_decay=FUSION_CFG.weight_decay
    )
    
    # OneCycleLR scheduler
    warmup_steps = FUSION_CFG.warmup_epochs * len(train_loader)
    total_steps = FUSION_CFG.num_epochs * len(train_loader)
    pct_start = warmup_steps / total_steps
    
    scheduler = OneCycleLR(
        optimizer,
        max_lr=FUSION_CFG.max_lr,
        total_steps=total_steps,
        pct_start=pct_start,
        div_factor=FUSION_CFG.div_factor,
        final_div_factor=FUSION_CFG.final_div_factor
    )
    
    scaler = amp.GradScaler() if FUSION_CFG.use_amp else None
    
    print(f"✓ Loss: BCEWithLogitsLoss")
    print(f"✓ Optimizer: AdamW (lr={FUSION_CFG.learning_rate}, wd={FUSION_CFG.weight_decay})")
    print(f"✓ Scheduler: OneCycleLR (max_lr={FUSION_CFG.max_lr}, warmup={FUSION_CFG.warmup_epochs} epochs)")
    print(f"✓ Mixed Precision: {'ENABLED' if FUSION_CFG.use_amp else 'DISABLED'}")
    print(f"✓ Gradient Clipping: {FUSION_CFG.grad_clip}")
    print(f"✓ Early Stopping: patience={FUSION_CFG.patience}")
    
    # === DRY RUN EXIT ===
    if args.dry_run:
        print("\n" + "=" * 80)
        print("DRY RUN COMPLETE ✓")
        print("=" * 80)
        return
    
    # === TRAINING LOOP ===
    print("\n" + "-" * 80)
    print("[4/4] TRAINING")
    print("-" * 80)
    
    best_val_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    
    history = {
        'train_loss': [],
        'train_f1': [],
        'val_loss': [],
        'val_f1': []
    }
    
    # Enable anomaly detection if needed
    if FUSION_CFG.detect_anomaly:
        torch.autograd.set_detect_anomaly(True)
        print("⚠ Anomaly detection ENABLED (slower training)")
    
    print(f"\nTraining for {FUSION_CFG.num_epochs} epochs...")
    print("=" * 80)
    
    for epoch in range(FUSION_CFG.num_epochs):
        # Train
        train_loss, train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            scaler, device, FUSION_CFG, epoch
        )
        
        # Validate
        val_loss, val_metrics = validate(
            model, val_loader, criterion, device, FUSION_CFG, split='VAL'
        )
        
        # Record history
        history['train_loss'].append(train_loss)
        history['train_f1'].append(train_metrics['f1'])
        history['val_loss'].append(val_loss)
        history['val_f1'].append(val_metrics['f1'])
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1:02d}/{FUSION_CFG.num_epochs:02d}")
        print(f"  Train → Loss: {train_loss:.4f} | F1: {train_metrics['f1']:.4f} | "
              f"Acc: {train_metrics['accuracy']:.4f}")
        print(f"  Val   → Loss: {val_loss:.4f} | F1: {val_metrics['f1']:.4f} | "
              f"Acc: {val_metrics['accuracy']:.4f}")
        
        # Save best model
        if val_metrics['f1'] > best_val_f1 + FUSION_CFG.min_delta:
            best_val_f1 = val_metrics['f1']
            best_epoch = epoch
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_f1': val_metrics['f1'],
                'val_loss': val_loss,
                'config': model_config,
                'fusion_config': vars(FUSION_CFG)
            }, ckpt_dir / 'best_fusion_model.pt')
            
            print(f"  ★ NEW BEST F1: {best_val_f1:.4f} (saved)")
        else:
            patience_counter += 1
            print(f"  Patience: {patience_counter}/{FUSION_CFG.patience}")
        
        # Early stopping
        if patience_counter >= FUSION_CFG.patience:
            print(f"\n⏹ EARLY STOPPING triggered at epoch {epoch+1}")
            print(f"   Best validation F1: {best_val_f1:.4f} (epoch {best_epoch+1})")
            break
    
    # === FINAL EVALUATION ===
    print("\n" + "=" * 80)
    print("FINAL EVALUATION")
    print("=" * 80)
    
    # Load best model
    checkpoint = torch.load(ckpt_dir / 'best_fusion_model.pt')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_loss, test_metrics = validate(
        model, test_loader, criterion, device, FUSION_CFG, split='TEST'
    )
    
    print(f"\n📊 Best Model (Epoch {best_epoch+1}):")
    print(f"   Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"   Precision: {test_metrics['precision']:.4f}")
    print(f"   Recall:    {test_metrics['recall']:.4f}")
    print(f"   F1-Score:  {test_metrics['f1']:.4f}")
    print(f"\n   Confusion Matrix:")
    print(f"   TP={test_metrics['tp']:<6} FP={test_metrics['fp']:<6}")
    print(f"   FN={test_metrics['fn']:<6} TN={test_metrics['tn']:<6}")
    
    # === SAVE RESULTS ===
    results = {
        'experiment_name': exp_dir.name,
        'best_epoch': best_epoch + 1,
        'best_val_f1': best_val_f1,
        'test_metrics': test_metrics,
        'test_loss': test_loss,
        'model_config': model_config,
        'fusion_config': vars(FUSION_CFG),
        'training_history': history,
        'total_epochs_trained': epoch + 1
    }
    
    results_file = exp_dir / 'results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved: {results_file}")
    print(f"✓ Best model: {ckpt_dir / 'best_fusion_model.pt'}")
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE ✓")
    print("=" * 80)


if __name__ == "__main__":
    main()
