# 🚀 Stage 2 Fusion Experiment - Quick Start Guide

## ✅ Setup Complete!

All Stage 2 fusion components have been validated and are ready for training.

## 📊 Component Validation Results

### ✓ Fusion Modules
- **CrossAttentionFusion**: 4-head attention, 576D features ✅
- **TemporalAggregation (Conv)**: 1D temporal convolution ✅
- **TemporalAggregation (LSTM)**: Bidirectional LSTM ✅

### ✓ Dual-Stream Model
- **Single-frame mode**: RGB + IR → Drowsy/Alert
  - Total params: 5.36M
  - Trainable params: 4.43M (RGB frozen)
- **Temporal mode**: 3 frames stacked
  - Total params: 7.35M
  - Trainable params: 6.43M

### ✓ Paired Dataset
Successfully separated RGB and IR modalities:
- **Train**: 5,634 pairs (704 batches)
- **Val**: 1,226 pairs (154 batches)
- **Test**: 1,166 pairs (146 batches)

### ✓ Gradient Flow
- RGB backbone: **0 trainable** (frozen) ✅
- IR backbone: **927K trainable** ✅
- Fusion block: **3.33M trainable** ✅
- Classifier: **182K trainable** ✅

---

## 🎯 Training Commands

### 1. Quick Test (Recommended First)
```bash
cd Fusion_Experiment_01
python test_components.py
```

### 2. Start Training
```bash
python train_fusion.py
```

**Expected Training Time**: 2-3 hours on RTX 3050

---

## 📈 Performance Targets

| Metric | Stage 1 Baseline | Stage 2 Target | Improvement |
|--------|-----------------|----------------|-------------|
| **F1-Score** | 96.5% | **97.5-98.0%** | +1.0-1.5% |
| **AUROC** | 99.6% | **99.7-99.8%** | +0.1-0.2% |
| **Recall** | 97.3% | **98.0%+** | +0.7% |
| **Accuracy** | 96.5% | **97.5%+** | +1.0% |

### Why These Improvements?
- **Explicit fusion**: Cross-attention learns optimal RGB-IR combination
- **Modality-specific features**: IR captures complementary information
- **Attention mechanism**: Focuses on most informative modality per sample

---

## 📁 Experiment Structure

```
Fusion_Experiment_01/
├── models/
│   ├── __init__.py              # Package initialization
│   ├── fusion_modules.py        # ✅ CAFB, temporal modules
│   ├── dual_stream_model.py     # ✅ Dual-stream architecture
│   └── paired_dataset.py        # ✅ RGB-IR data loader
│
├── configs/                     # Configuration files
├── results/                     # Training outputs (auto-created)
├── logs/                        # TensorBoard logs (auto-created)
├── checkpoints/                 # Model checkpoints (auto-created)
│
├── train_fusion.py              # ✅ Main training script
├── test_components.py           # ✅ Validation suite
└── README.md                    # ✅ Detailed documentation
```

---

## 🔧 Training Configuration

### Model Architecture
- **RGB Stream**: Frozen MobileNetV3-Small (Stage 1 weights)
- **IR Stream**: Trainable MobileNetV3-Small (ImageNet init)
- **Fusion**: Cross-Attention (4 heads, 576D)
- **Classifier**: 3-layer MLP with dropout

### Training Hyperparameters
```python
batch_size = 32
num_epochs = 40
max_lr = 2e-3
weight_decay = 1e-4
scheduler = OneCycleLR (15% warmup)
mixed_precision = True (FP16/AMP)
early_stopping = patience=10
```

### Data Augmentation
- RandomResizedCrop (224x224, scale=0.8-1.0)
- RandomHorizontalFlip (p=0.5)
- RandomRotation (±5°)
- ColorJitter (brightness, contrast, saturation)
- RandomAffine (translate ±5%)

---

## 📊 Monitoring Training

### Outputs Created During Training

1. **Checkpoints** → `checkpoints/`
   - `best_fusion_model.pt` (best validation F1)

2. **Results** → `results/fusion_exp_TIMESTAMP/`
   - `results.json` (metrics, config, history)

3. **Console Output**
   - Real-time loss, F1, learning rate
   - Best epoch tracking
   - Early stopping notifications

### What to Watch
- **Validation F1**: Should steadily improve to 97.5%+
- **Train-Val gap**: Should remain < 1% (good generalization)
- **Convergence**: Expect ~25-35 epochs before early stopping

---

## 🎓 Expected Training Progress

### Epoch 1-5: Warmup
- LR ramping up to max_lr (2e-3)
- Val F1: 94-95%
- Model learning basic RGB-IR fusion

### Epoch 6-20: Rapid Improvement
- Peak learning rate
- Val F1: 95-97%
- Attention weights stabilizing

### Epoch 21-35: Fine-tuning
- LR decay to minimum
- Val F1: 97-98%
- Convergence and early stopping

---

## 🔍 After Training

### 1. Check Results
```bash
# View best model performance
cat results/fusion_exp_TIMESTAMP/results.json
```

### 2. Compare with Stage 1
| Component | Stage 1 | Stage 2 |
|-----------|---------|---------|
| Architecture | Single stream | Dual stream |
| F1-Score | 96.5% | **Expected: 97.5-98%** |
| Parameters | 1.01M (82K trainable) | 5.36M (4.43M trainable) |
| Inference | 120 FPS | Expected: 60-80 FPS |

### 3. Next Steps (Stage 3)
If Stage 2 achieves 97.5%+ F1:
- Add **temporal aggregation** (3-5 frames)
- Target: **98-98.5% F1**
- Timeline: 1-2 days

---

## 🐛 Troubleshooting

### Dataset Test Failed
```bash
# Re-run dataset preparation
cd ..
python reorganize_dataset.py
python balance_dataset.py
```

### CUDA Out of Memory
Edit `train_fusion.py`:
```python
config.batch_size = 16  # Reduce from 32
```

### Slow Training
- Ensure GPU is used (check `Device: cuda`)
- Increase `num_workers` if CPU idle
- Verify mixed precision enabled

### Poor Performance
- Check RGB baseline loaded correctly
- Verify modality separation (RGB vs IR counts)
- Ensure data balanced (50-50 alert/drowsy)

---

## 📚 References

- **Stage 1 Baseline**: `baseline_models/best_model.pt`
- **Research Log**: `RESEARCH_LOG.md`
- **Full Architecture Plan**: `STAGE2_FUSION_PLAN.md`
- **Project Status**: `PROJECT_STATUS.md`

---

## ✨ Key Innovation

**Cross-Attention Fusion Block (CAFB)**:
- RGB queries IR: "What complementary info does IR provide?"
- IR queries RGB: "What visual context does RGB provide?"
- Learnable fusion weights: Adaptive per-sample modality balancing
- Residual connections: Preserve original features

This is **not just concatenation** - it's learned optimal fusion! 🎯

---

**Ready to train? Run:** `python train_fusion.py` 🚀
