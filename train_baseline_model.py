"""
Baseline Drowsiness Detection Model Training Script (PyTorch)

This script implements:
1. Proper preprocessing with ImageNet normalization
2. Data augmentation (brightness, horizontal flip, rotation ±5°)
3. Lightweight CNN baseline using MobileNetV3-Small
4. Comprehensive metrics: Accuracy, F1-Score, Precision, Recall, AUROC
5. Model checkpointing and visualization
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score, precision_score, recall_score

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.backends.cudnn.deterministic = True

# Define paths
BASE_DIR = Path(r"c:\Users\SHOAIB-CHANDA\OneDrive\Desktop\DR1")
TRAIN_DIR = BASE_DIR / "data" / "train"
VAL_DIR = BASE_DIR / "data" / "val"
TEST_DIR = BASE_DIR / "data" / "test"
OUTPUT_DIR = BASE_DIR / "models"
LOG_DIR = BASE_DIR / "logs"

# Create output directories
OUTPUT_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# Hyperparameters
IMG_SIZE = 224  # Standard size for MobileNetV3
BATCH_SIZE = 64  # Increased for better gradient estimates (use 32 if OOM)
EPOCHS = 50
MAX_LR = 2e-3  # Max learning rate for OneCycle
WEIGHT_DECAY = 5e-4  # AdamW weight decay for regularization
LABEL_SMOOTHING = 0.05  # Label smoothing to prevent overconfidence
WARMUP_EPOCHS = 5  # Warmup epochs before reaching max LR
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Enable mixed precision for RTX 3050
USE_AMP = torch.cuda.is_available()  # Automatic Mixed Precision for speed

# ImageNet normalization parameters (per-channel means and stds)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

print("\n" + "="*70)
print("DROWSINESS DETECTION - BASELINE MODEL TRAINING (PyTorch)")
print("="*70)
print(f"\nConfiguration:")
print(f"  Image Size: {IMG_SIZE}x{IMG_SIZE}")
print(f"  Batch Size: {BATCH_SIZE}")
print(f"  Epochs: {EPOCHS}")
print(f"  Max Learning Rate: {MAX_LR} (OneCycle)")
print(f"  Weight Decay: {WEIGHT_DECAY}")
print(f"  Label Smoothing: {LABEL_SMOOTHING}")
print(f"  Warmup Epochs: {WARMUP_EPOCHS}")
print(f"  Device: {DEVICE}")
print(f"  Mixed Precision (AMP): {USE_AMP}")
print(f"  Normalization: ImageNet (mean={IMAGENET_MEAN}, std={IMAGENET_STD})")
print("="*70 + "\n")


def create_data_loaders():
    """
    Create data loaders with proper preprocessing and augmentation
    
    Training augmentations:
    - Random resize and crop
    - Horizontal flip: 50% probability
    - Small rotation: ±5 degrees
    - Brightness and contrast jitter: ±20%
    - Strong regularization to prevent overfitting
    """
    
    # Training transforms with strong augmentation
    train_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),  # Random crop with scale
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=5),  # ±5 degrees
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # Small translations
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    
    # Validation and test transforms (no augmentation, only normalization)
    val_test_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    
    # Create datasets
    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transforms)
    val_dataset = datasets.ImageFolder(VAL_DIR, transform=val_test_transforms)
    test_dataset = datasets.ImageFolder(TEST_DIR, transform=val_test_transforms)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    print("✓ Data loaders created successfully")
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")
    print(f"  Class to index: {train_dataset.class_to_idx}")
    print(f"  Classes: {train_dataset.classes}\n")
    
    return train_loader, val_loader, test_loader, train_dataset.classes


def build_baseline_model():
    """
    Build baseline model using MobileNetV3-Small
    - Lightweight and efficient
    - Pre-trained on ImageNet
    - Fast convergence
    - Strong regularization (dropout 0.3)
    """
    
    # Load MobileNetV3-Small with ImageNet weights
    model = models.mobilenet_v3_small(pretrained=True)
    
    # Freeze base model initially (will unfreeze later for fine-tuning if needed)
    for param in model.features.parameters():
        param.requires_grad = False
    
    # Replace classifier for binary classification with stronger regularization
    # Note: No Sigmoid here - using BCEWithLogitsLoss for AMP compatibility
    num_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(num_features, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),  # Strong dropout for regularization
        nn.Linear(128, 64),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),  # Increased from 0.2 to 0.3
        nn.Linear(64, 1)  # No Sigmoid - BCEWithLogitsLoss handles it
    )
    
    model = model.to(DEVICE)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print("✓ Model architecture created")
    print(f"  Backbone: MobileNetV3-Small (frozen)")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}\n")
    
    return model


def train_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, epoch):
    """Train for one epoch with mixed precision and OneCycle LR"""
    
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{EPOCHS} [Train]')
    
    for inputs, labels in pbar:
        inputs = inputs.to(DEVICE)
        labels = labels.float().unsqueeze(1).to(DEVICE)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Mixed precision training
        if USE_AMP:
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        # Update learning rate (OneCycle)
        scheduler.step()
        
        # Statistics
        running_loss += loss.item() * inputs.size(0)
        # Apply sigmoid to logits for predictions and probabilities
        probs = torch.sigmoid(outputs)
        preds = (probs > 0.5).float()
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.detach().cpu().numpy())
        
        # Update progress bar with current LR
        current_lr = optimizer.param_groups[0]['lr']
        pbar.set_postfix({'loss': loss.item(), 'lr': f'{current_lr:.2e}'})
    
    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = np.mean(np.array(all_preds) == np.array(all_labels))
    
    # Calculate F1 score for training
    all_preds = np.array(all_preds).flatten()
    all_labels = np.array(all_labels).flatten()
    train_f1 = f1_score(all_labels, all_preds)
    
    return epoch_loss, epoch_acc, train_f1


def validate_epoch(model, val_loader, criterion, epoch, split_name='Val'):
    """Validate for one epoch"""
    
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    pbar = tqdm(val_loader, desc=f'Epoch {epoch}/{EPOCHS} [{split_name}]')
    
    with torch.no_grad():
        for inputs, labels in pbar:
            inputs = inputs.to(DEVICE)
            labels = labels.float().unsqueeze(1).to(DEVICE)
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item() * inputs.size(0)
            # Apply sigmoid to logits for predictions and probabilities
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({'loss': loss.item()})
    
    epoch_loss = running_loss / len(val_loader.dataset)
    
    # Calculate metrics
    all_preds = np.array(all_preds).flatten()
    all_labels = np.array(all_labels).flatten()
    all_probs = np.array(all_probs).flatten()
    
    epoch_acc = np.mean(all_preds == all_labels)
    val_f1 = f1_score(all_labels, all_preds)
    val_auroc = roc_auc_score(all_labels, all_probs)
    
    return epoch_loss, epoch_acc, val_f1, val_auroc, all_labels, all_preds, all_probs


def plot_training_history(history):
    """Plot training and validation metrics including F1 and AUROC"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss
    axes[0, 0].plot(epochs, history['train_loss'], label='Train', linewidth=2, marker='o')
    axes[0, 0].plot(epochs, history['val_loss'], label='Validation', linewidth=2, marker='s')
    axes[0, 0].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Accuracy
    axes[0, 1].plot(epochs, history['train_acc'], label='Train', linewidth=2, marker='o')
    axes[0, 1].plot(epochs, history['val_acc'], label='Validation', linewidth=2, marker='s')
    axes[0, 1].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # F1 Score
    axes[1, 0].plot(epochs, history['train_f1'], label='Train', linewidth=2, marker='o')
    axes[1, 0].plot(epochs, history['val_f1'], label='Validation', linewidth=2, marker='s')
    axes[1, 0].set_title('F1 Score', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1 Score')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    
    # AUROC
    axes[1, 1].plot(epochs, history['val_auroc'], label='Validation AUROC', linewidth=2, marker='s', color='green')
    axes[1, 1].set_title('AUROC (Validation)', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('AUROC')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'training_history.png', dpi=300, bbox_inches='tight')
    print("✓ Training history plot saved")
    plt.close()


def evaluate_model(model, data_loader, split_name, classes):
    """Evaluate model and generate comprehensive metrics"""
    
    print(f"\n{'='*70}")
    print(f"EVALUATING ON {split_name.upper()} SET")
    print(f"{'='*70}\n")
    
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(data_loader, desc=f'Evaluating {split_name}'):
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            
            # Apply sigmoid to logits for predictions and probabilities
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float().cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds).flatten()
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs).flatten()
    
    # Calculate metrics
    accuracy = np.mean(all_preds == all_labels)
    f1 = f1_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs)
    
    print(f"\nOverall Metrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  AUC-ROC:   {auc:.4f}\n")
    
    # Classification report
    print("Classification Report:")
    print(classification_report(all_labels, all_preds, 
                                target_names=classes,
                                digits=4))
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes,
                yticklabels=classes)
    plt.title(f'Confusion Matrix - {split_name.capitalize()} Set', 
              fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f'confusion_matrix_{split_name}.png', dpi=300, bbox_inches='tight')
    print(f"✓ Confusion matrix saved")
    plt.close()
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc_roc': auc,
        'y_true': all_labels,
        'y_pred': all_preds,
        'y_pred_proba': all_probs
    }


def save_results_summary(train_results, val_results, test_results, history):
    """Save comprehensive results summary"""
    
    summary_path = OUTPUT_DIR / 'training_summary.txt'
    
    with open(summary_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("DROWSINESS DETECTION - BASELINE MODEL RESULTS (PyTorch)\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Model: MobileNetV3-Small\n")
        f.write(f"Framework: PyTorch\n")
        f.write(f"Image Size: {IMG_SIZE}x{IMG_SIZE}\n")
        f.write(f"Batch Size: {BATCH_SIZE}\n")
        f.write(f"Epochs Trained: {len(history['train_loss'])}\n")
        f.write(f"Device: {DEVICE}\n")
        f.write(f"Normalization: ImageNet (RGB mean/std)\n\n")
        
        f.write("="*70 + "\n")
        f.write("FINAL RESULTS\n")
        f.write("="*70 + "\n\n")
        
        for split_name, results in [('Training', train_results), 
                                     ('Validation', val_results), 
                                     ('Test', test_results)]:
            f.write(f"{split_name} Set:\n")
            f.write(f"  Accuracy:  {results['accuracy']:.4f}\n")
            f.write(f"  Precision: {results['precision']:.4f}\n")
            f.write(f"  Recall:    {results['recall']:.4f}\n")
            f.write(f"  F1-Score:  {results['f1_score']:.4f}\n")
            f.write(f"  AUC-ROC:   {results['auc_roc']:.4f}\n\n")
        
        f.write("="*70 + "\n")
        f.write("TRAINING HISTORY\n")
        f.write("="*70 + "\n\n")
        f.write(f"Best Validation Accuracy: {max(history['val_acc']):.4f}\n")
        f.write(f"Best Validation Loss: {min(history['val_loss']):.4f}\n\n")
        
        f.write("="*70 + "\n")
        f.write("NEXT STEPS: MULTIMODAL FUSION\n")
        f.write("="*70 + "\n\n")
        f.write("Once baseline is stable, integrate:\n")
        f.write("1. IR (Infrared) modality for thermal patterns\n")
        f.write("2. Depth data for 3D facial features\n")
        f.write("3. Multimodal fusion architecture\n")
        f.write("4. Temporal modeling for video sequences\n")
    
    print(f"\n✓ Results summary saved to: {summary_path}")


def main():
    """Main training pipeline with best practices"""
    
    print("Step 1: Creating data loaders...")
    train_loader, val_loader, test_loader, classes = create_data_loaders()
    
    print("\nStep 2: Building baseline model...")
    model = build_baseline_model()
    
    print("\nStep 3: Setting up training with AdamW + OneCycle...")
    
    # BCEWithLogitsLoss combines Sigmoid + BCELoss (AMP-safe)
    criterion = nn.BCEWithLogitsLoss()  # AMP-compatible loss function
    
    # AdamW optimizer with weight decay
    optimizer = optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=WEIGHT_DECAY)
    
    # OneCycle Learning Rate Scheduler
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * EPOCHS
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=MAX_LR,
        total_steps=total_steps,
        epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch,
        pct_start=WARMUP_EPOCHS/EPOCHS,  # Warmup percentage
        anneal_strategy='cos',
        div_factor=25.0,  # initial_lr = max_lr/25
        final_div_factor=1e4  # min_lr = initial_lr/1e4
    )
    
    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler() if USE_AMP else None
    
    print("✓ Training setup complete")
    print(f"  Criterion: BCEWithLogitsLoss (combines Sigmoid + BCE, AMP-safe)")
    print(f"  Optimizer: AdamW (max_lr={MAX_LR}, weight_decay={WEIGHT_DECAY})")
    print(f"  Scheduler: OneCycleLR with {WARMUP_EPOCHS} warmup epochs")
    print(f"  Mixed Precision: {'Enabled' if USE_AMP else 'Disabled'}")
    print(f"  Total training steps: {total_steps}\n")
    
    print("\n" + "="*70)
    print("STARTING TRAINING")
    print("="*70 + "\n")
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'train_f1': [],
        'val_loss': [],
        'val_acc': [],
        'val_f1': [],
        'val_auroc': []
    }
    
    best_val_f1 = 0.0  # Track best F1 (better metric for balanced data)
    best_val_auroc = 0.0
    best_model_path = OUTPUT_DIR / f'best_model_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pth'
    patience_counter = 0
    patience = 8  # Early stopping patience (6-8 epochs recommended)
    
    # Keep top 3 models
    saved_models = []
    
    # Training loop
    for epoch in range(1, EPOCHS + 1):
        # Train
        train_loss, train_acc, train_f1 = train_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, epoch
        )
        
        # Validate
        val_loss, val_acc, val_f1, val_auroc, _, _, _ = validate_epoch(
            model, val_loader, criterion, epoch
        )
        
        # Update history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['train_f1'].append(train_f1)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['val_auroc'].append(val_auroc)
        
        # Print epoch summary
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch {epoch}/{EPOCHS} Summary:")
        print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f}")
        print(f"  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}, AUROC: {val_auroc:.4f}")
        print(f"  Learning Rate: {current_lr:.2e}")
        
        # Save best model based on val_F1 (recommended metric)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_auroc = val_auroc
            patience_counter = 0
            
            # Save checkpoint
            checkpoint_path = OUTPUT_DIR / f'checkpoint_epoch{epoch}_f1{val_f1:.4f}.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'val_f1': val_f1,
                'val_auroc': val_auroc,
                'history': history
            }, checkpoint_path)
            
            # Keep only top 3 models
            saved_models.append((val_f1, checkpoint_path))
            saved_models.sort(key=lambda x: x[0], reverse=True)
            if len(saved_models) > 3:
                _, old_path = saved_models.pop()
                if old_path.exists():
                    old_path.unlink()
            
            # Save as best model
            torch.save(model.state_dict(), best_model_path)
            print(f"  ✓ Best model saved (val_F1: {val_f1:.4f}, val_AUROC: {val_auroc:.4f})")
        else:
            patience_counter += 1
            print(f"  No improvement for {patience_counter} epoch(s)")
            
        # Early stopping
        if patience_counter >= patience:
            print(f"\n⚠ Early stopping triggered (no improvement in val_F1 for {patience} epochs)")
            print(f"  Best val_F1: {best_val_f1:.4f} achieved")
            break
        
        print()
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70 + "\n")
    
    # Load best model
    print("Loading best model for final evaluation...")
    model.load_state_dict(torch.load(best_model_path))
    print(f"✓ Loaded best model (val_F1: {best_val_f1:.4f}, val_AUROC: {best_val_auroc:.4f})\n")
    
    # Plot training history
    print("Generating training visualizations...")
    plot_training_history(history)
    
    # Evaluate on all splits
    print("\nEvaluating model performance...")
    train_results = evaluate_model(model, train_loader, 'train', classes)
    val_results = evaluate_model(model, val_loader, 'validation', classes)
    test_results = evaluate_model(model, test_loader, 'test', classes)
    
    # Save results summary
    save_results_summary(train_results, val_results, test_results, history)
    
    # Save final model
    final_model_path = OUTPUT_DIR / 'final_model.pth'
    torch.save(model.state_dict(), final_model_path)
    print(f"\n✓ Final model saved to: {final_model_path}")
    
    print("\n" + "="*70)
    print("BASELINE TRAINING COMPLETE!")
    print("="*70)
    print(f"\nTest Set Performance:")
    print(f"  Accuracy:  {test_results['accuracy']:.4f}")
    print(f"  Precision: {test_results['precision']:.4f}")
    print(f"  Recall:    {test_results['recall']:.4f}")
    print(f"  F1-Score:  {test_results['f1_score']:.4f}")
    print(f"  AUC-ROC:   {test_results['auc_roc']:.4f}")
    print("\n✓ Ready for multimodal fusion stage!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
