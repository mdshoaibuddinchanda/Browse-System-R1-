# Knowledge Distillation - Research Log

## Experiment Tracking

---

### 📋 **Experiment #1** - Initial Distillation
**Date**: 2025-11-07  
**Status**: ⚠️ Underfit (Early Stopping)

#### Configuration
```
Student Model:  MobileNetV3-Small (1.52M params)
Teacher Model:  Dual-Stream Fusion (5.36M params, F1=99.88%)
Temperature:    3.0
Alpha:          0.7 (hard=70%, soft=30%)
Learning Rate:  1e-3
Scheduler:      OneCycleLR
Epochs:         30 (stopped at 12)
Patience:       6
Batch Size:     32
```

#### Results
| Metric | Best (Epoch 4) | Final (Epoch 12) |
|--------|----------------|------------------|
| **Val F1** | **0.8978** | 0.8524 |
| **Val Acc** | 0.8789 | 0.8351 |
| **AUROC** | ~0.983 | ~0.975 |

#### Analysis
**Problems Identified:**
1. ❌ **Too few epochs** (12/30) - Early stopping triggered prematurely
2. ❌ **Temperature too high** (T=3) - Over-smoothed teacher logits
3. ❌ **Alpha imbalance** (0.7) - Too much focus on hard labels vs teacher guidance
4. ❌ **LR too high** (1e-3) - Training loss plateaued at ~0.29

**Root Cause**: Student didn't finish learning soft targets → underfitting

#### Lessons Learned
- Small student needs **longer training** (40+ epochs)
- **Sharper temperature** (T=2) for clearer decision boundaries
- **Balanced distillation** (α=0.5) to equally weight teacher + labels
- **Gentler LR** (7e-4) with cosine decay for smoother convergence

---

### 📋 **Experiment #2** - Optimized Distillation (PLANNED)
**Date**: 2025-11-07  
**Status**: 🔄 Running

#### Configuration (Improved)
```
Student Model:  MobileNetV3-Small (1.52M params)
Teacher Model:  Dual-Stream Fusion (5.36M params, F1=99.88%)
Temperature:    2.0 ← Sharper (was 3.0)
Alpha:          0.5 ← Balanced (was 0.7)
Learning Rate:  7e-4 ← Lower (was 1e-3)
Scheduler:      CosineAnnealingLR ← Smooth decay
Epochs:         40 ← More time (was 30)
Patience:       8 ← Longer patience (was 6)
Grad Clip:      1.0 ← Added stability
Batch Size:     32
Weight Decay:   5e-4
```

#### Expected Outcome
| Metric | Target | Reason |
|--------|--------|--------|
| **Val F1** | **0.96 - 0.975** | ~2-3% below teacher (ideal gap) |
| **Accuracy** | 0.95 - 0.97 | Consistent performance |
| **AUROC** | 0.994 - 0.996 | High confidence |
| **Model Size** | 5.8 MB | Deployment-ready |

#### Hypothesis
- **T=2** will provide sharper teacher signals for better boundary learning
- **α=0.5** will balance hard label supervision with soft teacher guidance
- **LR=7e-4** with cosine decay will enable finer alignment
- **40 epochs** with patience=8 will allow full convergence

---

## 📊 Comparison Matrix

| Experiment | Temperature | Alpha | LR | Scheduler | Epochs | Best Val F1 | Status |
|------------|-------------|-------|-----|-----------|--------|-------------|--------|
| **#1** | 3.0 | 0.7 | 1e-3 | OneCycle | 12/30 | 0.8978 | ⚠️ Underfit |
| **#2** | 2.0 | 0.5 | 7e-4 | Cosine | TBD/40 | TBD | 🔄 Running |
| **Target** | - | - | - | - | - | **≥0.96** | 🎯 Goal |

---

## 🔬 Insights

### Temperature (T) Effects
- **T=1**: Sharp predictions (like hard labels) → minimal distillation benefit
- **T=2**: Balanced soft targets → good for small students
- **T=3**: Very smooth → may lose decision boundaries
- **T=4+**: Over-smoothed → poor alignment

**Optimal**: T=2 for MobileNetV3-Small student

### Alpha (α) Balance
- **α=1.0**: Pure hard loss → no distillation
- **α=0.7**: Hard-biased → student follows labels > teacher
- **α=0.5**: Balanced → equal teacher + label guidance ✓
- **α=0.3**: Soft-biased → may ignore hard labels
- **α=0.0**: Pure soft loss → may drift from ground truth

**Optimal**: α=0.5 for balanced learning

### Learning Rate Schedule
- **OneCycleLR**: Fast convergence but may overshoot for tiny students
- **CosineAnnealingLR**: Smooth decay → better for fine-tuning
- **StepLR**: Abrupt drops → can destabilize distillation

**Optimal**: Cosine with gentle initial LR (7e-4)

---

## 📝 Next Steps

### If Exp #2 achieves F1 ≥ 0.96:
1. ✅ Export to ONNX (`student_model.onnx`)
2. ✅ Benchmark inference speed (target: <40ms)
3. ✅ Proceed to Stage 4 (Real-Time Deployment)

### If Exp #2 still < 0.96:
1. Try EfficientNet-Lite0 (slightly larger: 4M params)
2. Add feature-matching loss (β=0.2)
3. Increase training to 50 epochs
4. Try ensemble of students

---

## 🎯 Success Criteria

| Criterion | Target | Current Best |
|-----------|--------|--------------|
| **F1-Score** | ≥ 0.96 | 0.8978 (Exp #1) |
| **Parameters** | ≤ 3M | 1.52M ✓ |
| **Inference** | <40ms | TBD |
| **AUROC** | ≥ 0.995 | ~0.983 |

**Status**: 🔄 In Progress (Exp #2 running)

---

## 📌 References

- **Teacher Model**: `outputs/checkpoints/fusion_exp_20251107_212923/best_fusion_model.pt`
- **Exp #1 Checkpoint**: `outputs/distillation/mobilenet_v3_small_20251107_220548/`
- **Exp #2 Running**: `outputs/distillation/mobilenet_v3_small_[timestamp]/`

---

**Last Updated**: 2025-11-07 22:15  
**Next Update**: After Exp #2 completes (~30-40 mins)
