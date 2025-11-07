# Drowsiness Detection - Multimodal Fusion System

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![CUDA](https://img.shields.io/badge/CUDA-12.4-green)

**State-of-the-art driver drowsiness detection using RGB + IR multimodal fusion with Cross-Attention.**

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Setup & Installation](#-setup--installation)
- [Usage Guide](#-usage-guide)
- [Results](#-results)
- [Configuration](#-configuration)
- [Troubleshooting](#-troubleshooting)

---

## 🎯 Project Overview

This project implements a **two-stage multimodal deep learning system** for real-time driver drowsiness detection:

- **Stage 1**: Baseline multimodal model (RGB + IR + low-light) → **96.5% F1-Score**
- **Stage 2**: Explicit fusion with Cross-Attention Fusion Block (CAFB) → **Target: 98% F1-Score**

### Why Multimodal?

| Modality | Strength | Weakness |
|----------|----------|----------|
| **RGB** | Rich visual features, color information | Poor in low-light conditions |
| **IR (Infrared)** | Works in darkness, temperature-invariant | Limited visual detail |
| **Fusion** | Combines best of both worlds | Slightly more complex |

---

## ✨ Features

### Technical Highlights

✅ **Dynamic Path Resolution** - Works on any machine (no hardcoded paths)  
✅ **Mixed Precision Training** (FP16/AMP) - 2x faster, 50% less memory  
✅ **Gradient Clipping + NaN Protection** - Stable training  
✅ **OneCycleLR Scheduler** - Fast convergence with optimal learning rates  
✅ **Early Stopping** - Prevents overfitting automatically  
✅ **Cross-Attention Fusion** - Learns optimal RGB-IR combination  
✅ **Comprehensive Metrics** - Accuracy, Precision, Recall, F1, AUROC  

### Architecture

```
Stage 1: Baseline                Stage 2: Fusion
┌─────────────┐                 ┌─────────────┐
│ RGB+IR+Low  │                 │ RGB Branch  │ (Frozen)
│   Images    │                 │ MobileNetV3 │
└──────┬──────┘                 └──────┬──────┘
       │                               │
       ▼                               ▼
┌─────────────┐                 ┌─────────────┐
│ MobileNetV3 │                 │ Cross-Attn  │ ◄─┐
│  (Trainable)│                 │   Fusion    │   │
└──────┬──────┘                 └──────┬──────┘   │
       │                               ▼          │
       ▼                        ┌─────────────┐   │
┌─────────────┐                 │ IR Branch   │   │
│  Classifier │                 │ MobileNetV3 │───┘
└─────────────┘                 │ (Trainable) │
                                └──────┬──────┘
                                       ▼
                                ┌─────────────┐
                                │  Classifier │
                                └─────────────┘
```

---

## 📁 Project Structure

```
DR1/
├── config.py                    # ⚙️ Centralized configuration (paths, hyperparameters)
├── setup_project.py             # 🚀 One-click project initialization
│
├── data/                        # 📊 Organized dataset
│   ├── train/
│   │   ├── alert/
│   │   └── drowsy/
│   ├── val/
│   └── test/
│
├── dataset/                     # 📦 Raw source datasets
│   ├── CEW/
│   ├── D3SSubjectData/
│   ├── dataset_B_Eye_Images/
│   └── train_data/
│
├── data_setup/                  # 🔧 Data preparation scripts
│   ├── reorganize_dataset.py   # Combine & split datasets
│   ├── balance_dataset.py      # Balance classes with augmentation
│   └── analyze_dataset.py      # Generate statistics
│
├── baseline_models/             # 💾 Stage 1 trained models
│   └── best_model.pt
│
├── Fusion_Experiment_01/        # 🔬 Stage 2 fusion training
│   ├── models/
│   │   ├── fusion_modules.py   # Cross-Attention, Temporal modules
│   │   ├── dual_stream_model.py
│   │   └── paired_dataset.py
│   ├── train_fusion.py         # Main training script
│   └── test_components.py      # Validation tests
│
├── outputs/                     # 📈 All outputs (auto-created)
│   ├── checkpoints/            # Model checkpoints
│   ├── results/                # Metrics, JSON files
│   ├── logs/                   # TensorBoard logs
│   └── analysis/               # Plots, confusion matrices
│
└── docs/                        # 📚 Documentation
    ├── TRAINING_GUIDE.md
    ├── RESEARCH_LOG.md
    └── PROJECT_STATUS.md
```

---

## 🚀 Setup & Installation

### Prerequisites

```bash
# Python 3.8+
python --version

# NVIDIA GPU with CUDA 12.4 (recommended)
nvidia-smi
```

### Step 1: Clone or Download Project

```bash
# If using git
git clone <repository-url>
cd DR1

# Or simply download and extract the folder
```

### Step 2: Install Dependencies

```bash
# Install PyTorch with CUDA 12.4
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install other dependencies
pip install tqdm pillow numpy pandas matplotlib seaborn scikit-learn
```

### Step 3: Initialize Project

```bash
# Run setup script (creates output directories)
python setup_project.py
```

### Step 4: Prepare Dataset

```bash
# Step 1: Organize raw datasets
python data_setup/reorganize_dataset.py

# Step 2: Balance classes
python data_setup/balance_dataset.py

# Step 3: Analyze (optional)
python data_setup/analyze_dataset.py
```

---

## 📖 Usage Guide

### Stage 1: Train Baseline Model

```bash
python train_baseline_model.py
```

**Expected Output**:
- Training progress with live metrics
- Best model saved to `baseline_models/best_model.pt`
- Performance: ~96.5% F1, ~99.6% AUROC

### Stage 2: Train Fusion Model

```bash
# Full training
python Fusion_Experiment_01/train_fusion.py

# With custom experiment name
python Fusion_Experiment_01/train_fusion.py --experiment my_fusion_v2

# Dry-run (test setup without training)
python Fusion_Experiment_01/train_fusion.py --dry-run
```

**Expected Output**:
- Checkpoints → `outputs/checkpoints/fusion_exp_<timestamp>/`
- Results → `outputs/results/fusion_exp_<timestamp>/results.json`
- Target Performance: ~98% F1, ~99.7% AUROC

### Test Components

```bash
# Validate fusion architecture before training
python Fusion_Experiment_01/test_components.py
```

---

## 📊 Results

### Stage 1: Baseline (Completed ✅)

| Metric | Train | Validation | Test |
|--------|-------|------------|------|
| **Accuracy** | 96.26% | 96.56% | **96.51%** |
| **Precision** | 96.47% | 96.82% | **96.68%** |
| **Recall** | 96.08% | 96.34% | **97.34%** |
| **F1-Score** | 96.27% | 96.58% | **96.54%** |
| **AUROC** | 99.45% | 99.51% | **99.58%** |

**Hardware**: RTX 3050 (4GB VRAM)  
**Training Time**: ~70 minutes (29 epochs)  
**Inference Speed**: 120 FPS

### Stage 2: Fusion (In Progress 🔬)

| Configuration | Target F1 | Target AUROC | Status |
|--------------|-----------|--------------|--------|
| **Cross-Attention Fusion** | 97.5-98% | 99.7% | Ready to train |
| + Temporal (3 frames) | 98-98.5% | 99.8% | Planned |

---

## ⚙️ Configuration

### Edit `config.py` to customize:

```python
# Training hyperparameters
FUSION_CFG.batch_size = 32
FUSION_CFG.max_lr = 1e-3
FUSION_CFG.num_epochs = 40
FUSION_CFG.patience = 6

# Model architecture
FUSION_CFG.freeze_rgb = True
FUSION_CFG.use_temporal = False
FUSION_CFG.num_attention_heads = 4

# Hardware
FUSION_CFG.num_workers = 4
FUSION_CFG.use_amp = True
```

### All paths are automatic!

```python
from config import PATHS

# These work on any machine
PATHS.DATA_ROOT          # → <project>/data/
PATHS.BASELINE_MODELS    # → <project>/baseline_models/
PATHS.OUTPUTS            # → <project>/outputs/
PATHS.CHECKPOINTS        # → <project>/outputs/checkpoints/
```

---

## 🐛 Troubleshooting

### Issue: "No baseline model found"

**Solution**:
```bash
# Train Stage 1 first
python train_baseline_model.py
```

### Issue: "Data directory not found"

**Solution**:
```bash
# Run data preparation scripts
python data_setup/reorganize_dataset.py
python data_setup/balance_dataset.py
```

### Issue: "CUDA out of memory"

**Solution**:
```python
# Edit config.py
FUSION_CFG.batch_size = 16  # Reduce from 32
```

### Issue: "NaN loss during training"

**Solution** (already implemented):
- ✅ Gradient clipping enabled (1.0)
- ✅ Lower learning rate (1e-3 instead of 2e-3)
- ✅ NaN detection and skipping
- ✅ Proper AMP usage with `torch.amp`

---

## 📚 Additional Resources

- **Training Guide**: `docs/TRAINING_GUIDE.md`
- **Research Log**: `docs/RESEARCH_LOG.md`
- **Project Status**: `docs/PROJECT_STATUS.md`
- **Fusion Plan**: `docs/STAGE2_FUSION_PLAN.md`

---

## 🏆 Performance Targets

| Stage | Description | F1-Score | AUROC | Status |
|-------|-------------|----------|-------|--------|
| **Stage 1** | Baseline (implicit fusion) | 96.5% | 99.6% | ✅ Complete |
| **Stage 2** | Explicit fusion (CAFB) | 97.5-98% | 99.7% | 🔬 Ready |
| **Stage 3** | + Temporal awareness | 98-98.5% | 99.8% | 📋 Planned |
| **Stage 4** | Knowledge distillation | 95%+ | 99.5%+ | 📋 Planned |
| **Stage 5** | Deployment (ONNX/TRT) | - | - | 📋 Planned |

---

## 📝 License

This project is for research and educational purposes.

---

## 🤝 Contributing

Contributions welcome! Please ensure:
1. All paths use `config.PATHS` (no hardcoded paths)
2. Code follows existing structure
3. Add tests for new components

---

**Ready to train? Start with:**

```bash
# Initialize project
python setup_project.py

# Verify setup
python Fusion_Experiment_01/test_components.py

# Start training!
python Fusion_Experiment_01/train_fusion.py
```

**Questions?** Check `docs/` folder for detailed guides!
