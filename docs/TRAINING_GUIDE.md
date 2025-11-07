# PyTorch Baseline Training - Quick Reference Guide

## ✅ Implemented Best Practices

### 1️⃣ **Training Configuration**
- **Epochs**: 50 (with early stopping patience=8)
- **Batch Size**: 64 (adjust to 32 if GPU memory issues)
- **Optimizer**: AdamW with weight decay 5e-4
- **Scheduler**: OneCycleLR with cosine annealing
  - Max LR: 2e-3 (optimized for MobileNetV3-Small)
  - Warmup: 5 epochs
  - Final LR: ~2e-7 (1e4 decay)
- **Mixed Precision**: Enabled (FP16/AMP) for RTX 3050

### 2️⃣ **Regularization**
- **Dropout**: 0.3 in classifier head
- **Weight Decay**: 5e-4 (L2 regularization)
- **Label Smoothing**: 0.05 (prevents overconfidence)
- **Data Augmentation**: 
  - Random resize + crop (scale 0.8-1.0)
  - Horizontal flip (50%)
  - Rotation (±5°)
  - Color jitter (brightness, contrast, saturation, hue)
  - Random affine (±10% translation)

### 3️⃣ **Monitoring & Checkpointing**
- **Primary Metric**: val_F1 (better for balanced data)
- **Secondary Metric**: val_AUROC
- **Early Stopping**: Monitors val_F1, patience=8 epochs
- **Checkpoints**: Keeps top-3 best models based on F1
- **Restore Best Weights**: Yes (automatically loads best model)

### 4️⃣ **Performance Targets** (27,096 balanced images)
Expected results:
- ✅ val_F1 ≥ 0.92-0.95
- ✅ val_AUROC ≥ 0.95-0.98
- ✅ Stable convergence by epoch 30-40
- ✅ Small train-val gap (< 3% indicates good generalization)

## 🚀 How to Run

### Basic Run:
```powershell
python train_baseline_model.py
```

### Monitor Training:
Training outputs will include:
- Real-time progress bars with loss and LR
- Epoch summaries (Train/Val metrics)
- Early stopping notifications
- Model checkpoint saves

### Outputs Saved to `models/`:
- `best_model_TIMESTAMP.pth` - Best model (highest val_F1)
- `checkpoint_epochN_f1X.XXXX.pth` - Top 3 checkpoints
- `final_model.pth` - Final model state
- `training_history.png` - Loss, Acc, F1, AUROC plots
- `confusion_matrix_*.png` - Confusion matrices (train/val/test)
- `training_summary.txt` - Complete results report

## 📊 Interpreting Results

### ✅ **Good Signs** (training is optimal):
1. val_F1 plateaus at 0.92+ by epoch 30-40
2. Train and val curves stay close (< 3% gap)
3. val_AUROC ≥ 0.95
4. Early stopping triggers around epoch 35-45
5. Learning rate decreases smoothly

### ⚠️ **Underfitting** (not learning enough):
Symptoms:
- Both train and val_F1 still rising at epoch 50
- val_F1 < 0.85
- Large train-val gap decreasing

Solutions:
- Extend to 70 epochs (modify `EPOCHS = 70`)
- Increase max_lr to 3e-3
- Reduce dropout to 0.2
- Reduce augmentation strength

### ⚠️ **Overfitting** (memorizing training data):
Symptoms:
- train_F1 keeps rising, val_F1 drops/plateaus
- Large train-val gap (> 5%) and increasing
- val_F1 peaks early then degrades

Solutions:
- Keep 50 epochs, let early stopping work
- Increase dropout to 0.4
- Add stronger augmentation
- Increase weight decay to 1e-3
- Use smaller model

### ⚠️ **Unstable Training** (erratic curves):
Symptoms:
- val_F1 jumps up and down
- Loss spikes randomly
- Early stopping before epoch 25

Solutions:
- Reduce max_lr to 1e-3
- Increase warmup to 8 epochs
- Reduce batch size to 32
- Check data augmentation isn't too aggressive

## 🔧 Common Adjustments

### If GPU Memory Issues (OOM):
```python
# In train_baseline_model.py, line 60:
BATCH_SIZE = 32  # Reduce from 64
```

### If Training Too Slow:
```python
# In train_baseline_model.py, line 62:
EPOCHS = 40  # Reduce from 50
```

### If Want More Aggressive Training:
```python
# In train_baseline_model.py, line 63:
MAX_LR = 3e-3  # Increase from 2e-3
WARMUP_EPOCHS = 3  # Reduce from 5
```

### If Overfitting:
```python
# In train_baseline_model.py, line 64-65:
WEIGHT_DECAY = 1e-3  # Increase from 5e-4
LABEL_SMOOTHING = 0.1  # Increase from 0.05
```

## 📈 Expected Timeline

| Epoch Range | What to Expect |
|-------------|---------------|
| 1-5 | Warmup: LR increases, val_F1 rises quickly (0.75→0.85) |
| 6-20 | Max LR: Fast learning, val_F1 climbs (0.85→0.92) |
| 21-40 | Decay: LR decreases, val_F1 fine-tunes (0.92→0.94+) |
| 41-50 | Plateau: Minimal improvement, early stopping likely triggers |

**Total Time Estimate** (RTX 3050):
- ~2-3 minutes per epoch
- Total: 100-150 minutes for full 50 epochs
- Early stopping often finishes at 35-40 epochs: ~70-120 minutes

## 🎯 Decision Rules

### Continue Training?
```
IF val_F1 still improving at epoch 50:
    → Extend to +20 epochs (EPOCHS = 70)

IF early_stop triggers before epoch 25:
    → LR too high, reduce MAX_LR to 1e-3

IF val_F1 > 0.93 and stable:
    → Training successful! Proceed to multimodal fusion
```

### Model is Ready When:
✅ val_F1 ≥ 0.92
✅ val_AUROC ≥ 0.95  
✅ train-val gap < 3%
✅ Plateau stable for 8+ epochs

## 📝 Next Steps After Baseline

Once you achieve stable val_F1 ≥ 0.92:

1. **Analyze Results**:
   - Check confusion matrices
   - Review misclassified samples
   - Validate on test set

2. **Optional Improvements** (low effort):
   - Unfreeze backbone (fine-tune last few layers)
   - Try EMA (Exponential Moving Average)
   - Apply Test-Time Augmentation (TTA)

3. **Multimodal Fusion** (main goal):
   - Integrate IR (infrared) modality
   - Add depth data if available
   - Build fusion architecture
   - Temporal modeling for video sequences

## 🐛 Troubleshooting

### Script won't run:
```powershell
# Check PyTorch installation:
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# Install missing packages:
pip install torch torchvision tqdm scikit-learn matplotlib seaborn
```

### CUDA out of memory:
- Reduce `BATCH_SIZE = 32` or `BATCH_SIZE = 16`
- Close other GPU applications
- Disable AMP: Set `USE_AMP = False` (line 68)

### Poor performance (val_F1 < 0.85):
- Check data paths are correct
- Verify dataset is balanced (should be 50-50)
- Try increasing epochs
- Reduce regularization (dropout, weight decay)

### Training too slow:
- Verify GPU is being used (should show `Device: cuda`)
- Enable AMP if disabled
- Increase batch size if GPU memory allows
- Reduce `num_workers` in dataloaders if CPU bottleneck

## 📚 Files Structure

```
DR1/
├── data/                          # Your balanced dataset
│   ├── train/                     # Training data (18,966 images)
│   │   ├── alert/                 # 9,483 images
│   │   └── drowsy/                # 9,483 images
│   ├── val/                       # Validation data (4,064 images)
│   └── test/                      # Test data (4,066 images)
├── models/                        # Output directory
│   ├── best_model_*.pth          # Best checkpoint
│   ├── checkpoint_*.pth          # Top 3 checkpoints
│   ├── final_model.pth           # Final model
│   ├── training_history.png      # Training curves
│   ├── confusion_matrix_*.png    # Confusion matrices
│   └── training_summary.txt      # Results report
├── logs/                          # TensorBoard logs (future)
└── train_baseline_model.py       # Main training script
```

## 🎓 Understanding the Metrics

- **Accuracy**: Overall correctness (good for balanced data)
- **Precision**: Of predicted drowsy, how many were actually drowsy
- **Recall**: Of actual drowsy cases, how many did we catch
- **F1-Score**: Harmonic mean of precision and recall (primary metric)
- **AUROC**: Area under ROC curve (0.5=random, 1.0=perfect)

**For drowsiness detection, prioritize:**
1. **F1-Score** (balanced performance)
2. **Recall** (catch all drowsy cases - safety critical!)
3. **AUROC** (overall discriminative ability)

---

**Ready to train?** Just run:
```powershell
python train_baseline_model.py
```

Good luck! 🚀
