# Stage 2: Dual-Stream Fusion Experiment

## Overview
Explicit multimodal fusion architecture for drowsiness detection using Cross-Attention Fusion Block (CAFB).

## Architecture

### Dual-Stream Design
```
RGB Stream (Frozen)          IR Stream (Trainable)
       ↓                              ↓
  MobileNetV3                    MobileNetV3
  [576 features]                 [576 features]
       ↓                              ↓
       └──────────→ CAFB ←────────────┘
                     ↓
              Fused Features [576]
                     ↓
            Classification Head
                     ↓
               Drowsy/Alert
```

### Cross-Attention Fusion Block (CAFB)
- **RGB queries IR**: What complementary information does IR provide?
- **IR queries RGB**: What visual context does RGB provide?
- **Learnable fusion weights**: Adaptive modality balancing
- **Residual connections**: Preserve original features

## Experiment Structure
```
Fusion_Experiment_01/
├── models/
│   ├── fusion_modules.py       # CAFB, temporal modules
│   ├── dual_stream_model.py    # Dual-stream architecture
│   └── paired_dataset.py       # RGB-IR data loader
├── configs/
│   └── fusion_config.yaml      # Experiment configuration
├── train_fusion.py             # Training script
├── results/                    # Training results
├── logs/                       # TensorBoard logs
└── checkpoints/                # Model checkpoints
```

## Training Strategy

### Phase 1: Single-Frame Fusion (Current)
- **RGB Branch**: Frozen (Stage 1 weights)
- **IR Branch**: Trainable MobileNetV3
- **Fusion**: Cross-Attention (4 heads)
- **Optimizer**: AdamW (max_lr=2e-3)
- **Scheduler**: OneCycleLR (40 epochs)
- **Target**: 97.5-98% F1

### Phase 2: Temporal Enhancement (Future)
- Stack 3-5 consecutive frames
- 1D temporal convolution or LSTM
- Capture motion cues (blinks, yawns)
- **Target**: 98-98.5% F1

## Usage

### 1. Test Modules
```bash
cd Fusion_Experiment_01/models
python fusion_modules.py        # Test CAFB
python dual_stream_model.py     # Test dual-stream
python paired_dataset.py        # Test data loader
```

### 2. Train Fusion Model
```bash
cd Fusion_Experiment_01
python train_fusion.py
```

### 3. Monitor Training
```bash
# View results in results/ folder
# Best model saved to checkpoints/best_fusion_model.pt
```

## Expected Improvements

### From Stage 1 Baseline (96.5% F1)
- **Explicit Fusion**: +1.0-1.5% F1
  - Learned attention between modalities
  - Better handling of challenging cases
  
- **Temporal Context** (Phase 2): +0.5-1.0% F1
  - Motion pattern recognition
  - Temporal consistency
  
- **Total Target**: 98-98.5% F1, 99.7-99.8% AUROC

## Key Differences from Stage 1

| Feature | Stage 1 Baseline | Stage 2 Fusion |
|---------|-----------------|----------------|
| Architecture | Single stream | Dual stream |
| Modality fusion | Implicit (mixed) | Explicit (CAFB) |
| RGB branch | Trainable | Frozen |
| IR branch | N/A | Trainable |
| Temporal | No | Optional |
| Parameters | 1.01M (82K trainable) | ~2.5M (~1.5M trainable) |
| Target F1 | 96.5% | 98.0% |

## Ablation Studies (Planned)

1. **Fusion Methods**
   - Concatenation (baseline)
   - Cross-attention (CAFB)
   - Channel attention
   - Spatial attention

2. **Temporal Aggregation**
   - No temporal
   - 1D Conv (3 frames)
   - LSTM (5 frames)

3. **Training Strategy**
   - Frozen RGB vs fine-tuned
   - Different fusion depths
   - IR pretraining methods

## References
- Stage 1 baseline: `baseline_models/best_model.pt`
- Training data: `data/` (27,096 images)
- Research log: `RESEARCH_LOG.md`
- Full plan: `STAGE2_FUSION_PLAN.md`
