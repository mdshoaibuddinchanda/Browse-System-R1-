# Stage 2: Multimodal Fusion Architecture

## 🎯 Objective
Integrate IR (infrared) modality with RGB baseline to improve drowsiness detection performance.

**Target Metrics:**
- F1-Score: ≥ 97.5% (from 96.5% RGB-only)
- AUROC: ≥ 99.7% (from 99.6% RGB-only)
- Expected gain: +1-2% from thermal patterns

---

## 📋 Architecture Options

### Option 1: Early Fusion (Simple, Fast)
```
RGB Input (224x224x3)  ──┐
                         ├─→ Concat ─→ Shared CNN ─→ Classifier
IR Input (224x224x1)   ──┘
```

**Pros:**
- Simple to implement
- Fast inference
- Single backbone

**Cons:**
- Limited modality-specific learning
- Harder to interpret which modality contributes

**Implementation:**
```python
# Concatenate RGB + IR as 4-channel input
input = torch.cat([rgb, ir], dim=1)  # [B, 4, 224, 224]
# Modify first conv layer to accept 4 channels
```

---

### Option 2: Late Fusion (Ensemble)
```
RGB Input ─→ RGB Branch (MobileNetV3) ─→ RGB Logits ──┐
                                                        ├─→ Weighted Sum ─→ Final Prediction
IR Input ─→ IR Branch (MobileNetV3) ─→ IR Logits ────┘
```

**Pros:**
- Each modality has dedicated features
- Easy to interpret contributions
- Can freeze RGB branch (use baseline)

**Cons:**
- No cross-modality interaction
- 2x parameters (two backbones)

**Implementation:**
```python
rgb_logits = rgb_branch(rgb_input)
ir_logits = ir_branch(ir_input)
# Weighted fusion
final_logits = alpha * rgb_logits + (1-alpha) * ir_logits
```

---

### Option 3: Cross-Attention Fusion (Recommended) ⭐
```
RGB Input ─→ RGB Branch ─→ RGB Features ──┐
                                           ├─→ Cross-Attention ─→ Fused Features ─→ Classifier
IR Input ─→ IR Branch ─→ IR Features ────┘
```

**Pros:**
- Best performance (state-of-the-art)
- Learns cross-modality relationships
- Flexible fusion through attention

**Cons:**
- More complex
- Slightly slower than early fusion
- More parameters than single branch

**Implementation:**
```python
class CrossModalAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        
    def forward(self, rgb_feat, ir_feat):
        # RGB queries IR
        Q = self.query(rgb_feat)
        K = self.key(ir_feat)
        V = self.value(ir_feat)
        
        attention = torch.softmax(Q @ K.T / sqrt(dim), dim=-1)
        rgb_attended = attention @ V
        
        # Symmetric: IR queries RGB
        Q_ir = self.query(ir_feat)
        K_rgb = self.key(rgb_feat)
        V_rgb = self.value(rgb_feat)
        
        attention_ir = torch.softmax(Q_ir @ K_rgb.T / sqrt(dim), dim=-1)
        ir_attended = attention_ir @ V_rgb
        
        # Combine
        fused = torch.cat([rgb_attended, ir_attended], dim=-1)
        return fused
```

---

### Option 4: SE-Block Fusion (Lightweight)
```
RGB Features ──┐
               ├─→ Concat ─→ SE Block ─→ Weighted Features ─→ Classifier
IR Features ──┘
```

**Pros:**
- Lightweight (few parameters)
- Channel-wise attention
- Good performance/cost ratio

**Cons:**
- Less expressive than cross-attention
- No spatial attention

**Implementation:**
```python
class SEFusion(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)
        
    def forward(self, rgb_feat, ir_feat):
        # Concatenate features
        fused = torch.cat([rgb_feat, ir_feat], dim=1)
        
        # Global average pooling
        pooled = fused.mean(dim=(2, 3))
        
        # SE block
        weights = torch.sigmoid(self.fc2(F.relu(self.fc1(pooled))))
        
        # Apply weights
        weighted = fused * weights.unsqueeze(-1).unsqueeze(-1)
        return weighted
```

---

## 🛠️ Recommended Implementation Plan

### Phase 1: Data Preparation
1. **Align IR with RGB**
   - Ensure frame-by-frame correspondence
   - Resize IR to 224x224 (grayscale)
   - Normalize IR: mean=0.5, std=0.5

2. **Dataset Structure**
   ```
   data_multimodal/
   ├── train/
   │   ├── alert/
   │   │   ├── rgb/
   │   │   │   ├── img_001.jpg
   │   │   │   └── ...
   │   │   └── ir/
   │   │       ├── img_001.jpg
   │   │       └── ...
   │   └── drowsy/
   │       ├── rgb/
   │       └── ir/
   ├── val/
   └── test/
   ```

3. **Paired DataLoader**
   ```python
   class MultiModalDataset(Dataset):
       def __init__(self, rgb_dir, ir_dir, transform_rgb, transform_ir):
           self.rgb_files = sorted(list(rgb_dir.glob('*.jpg')))
           self.ir_files = sorted(list(ir_dir.glob('*.jpg')))
           
       def __getitem__(self, idx):
           rgb = Image.open(self.rgb_files[idx])
           ir = Image.open(self.ir_files[idx])
           return transform_rgb(rgb), transform_ir(ir), label
   ```

---

### Phase 2: Model Architecture (Cross-Attention)

```python
class MultiModalFusionModel(nn.Module):
    def __init__(self):
        super().__init__()
        
        # RGB branch: Frozen baseline
        self.rgb_branch = models.mobilenet_v3_small(pretrained=False)
        self.rgb_branch.load_state_dict(torch.load('model_rgb_baseline.pth'))
        for param in self.rgb_branch.parameters():
            param.requires_grad = False  # Freeze
        
        # IR branch: Trainable
        self.ir_branch = models.mobilenet_v3_small(pretrained=True)
        # Modify first layer for grayscale input
        self.ir_branch.features[0][0] = nn.Conv2d(1, 16, 3, 2, 1, bias=False)
        
        # Cross-attention fusion
        self.cross_attention = CrossModalAttention(dim=576)  # MobileNetV3 feature dim
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(576*2, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )
        
    def forward(self, rgb, ir):
        # Extract features
        rgb_feat = self.rgb_branch.features(rgb)
        ir_feat = self.ir_branch.features(ir)
        
        # Global pooling
        rgb_feat = F.adaptive_avg_pool2d(rgb_feat, 1).squeeze()
        ir_feat = F.adaptive_avg_pool2d(ir_feat, 1).squeeze()
        
        # Cross-attention fusion
        fused = self.cross_attention(rgb_feat, ir_feat)
        
        # Classification
        logits = self.classifier(fused)
        return logits
```

---

### Phase 3: Training Strategy

**Optimizer:**
```python
optimizer = optim.AdamW([
    {'params': rgb_branch.parameters(), 'lr': 0},  # Frozen
    {'params': ir_branch.parameters(), 'lr': 2e-3},
    {'params': cross_attention.parameters(), 'lr': 2e-3},
    {'params': classifier.parameters(), 'lr': 2e-3}
], weight_decay=5e-4)
```

**Loss Function:**
```python
# Multi-task loss
loss = BCEWithLogitsLoss()(fused_logits, labels) + \
       0.3 * BCEWithLogitsLoss()(rgb_logits, labels) + \
       0.3 * BCEWithLogitsLoss()(ir_logits, labels)
```

**Training Config:**
- Epochs: 40 (likely converges faster with frozen RGB)
- Batch size: 64
- Early stopping: patience=8
- Learning rate: OneCycleLR (max_lr=2e-3)

---

## 📊 Expected Results

| Model | F1-Score | AUROC | Params | FPS (RTX 3050) |
|-------|----------|-------|--------|----------------|
| RGB Baseline | 96.5% | 99.6% | 1.0M | 120 |
| RGB + IR (Early Fusion) | 97.0% | 99.7% | 1.0M | 115 |
| RGB + IR (Late Fusion) | 97.2% | 99.7% | 2.0M | 80 |
| RGB + IR (Cross-Attn) ⭐ | **97.5%** | **99.8%** | 1.5M | 90 |
| RGB + IR (SE Fusion) | 97.3% | 99.7% | 1.1M | 105 |

---

## 🚀 Quick Start

### Step 1: Prepare IR Dataset
```bash
# Organize your IR images to match RGB structure
python organize_ir_dataset.py
```

### Step 2: Train Fusion Model
```bash
# Train cross-attention fusion (recommended)
python train_fusion_model.py --fusion cross_attention

# Or try other fusion methods
python train_fusion_model.py --fusion early
python train_fusion_model.py --fusion late
python train_fusion_model.py --fusion se_block
```

### Step 3: Evaluate
```bash
python evaluate_fusion_model.py --model best_fusion_model.pth
```

---

## 📝 Implementation Checklist

- [ ] Create `data_multimodal/` folder structure
- [ ] Align and organize IR dataset
- [ ] Implement `MultiModalDataset` class
- [ ] Build cross-attention fusion model
- [ ] Create `train_fusion_model.py` script
- [ ] Setup ablation studies (compare fusion methods)
- [ ] Benchmark inference speed
- [ ] Document results in research log

---

## 🔍 Ablation Studies

Test these configurations:
1. **RGB-only** (baseline) → 96.5% F1
2. **IR-only** → Expected ~92-94% F1
3. **Early Fusion** → Expected ~97.0% F1
4. **Late Fusion** → Expected ~97.2% F1
5. **Cross-Attention** → Expected ~97.5% F1 ⭐
6. **SE-Block** → Expected ~97.3% F1

---

**Status:** 📋 Planning complete  
**Next Action:** Prepare IR dataset and implement fusion architecture  
**Estimated Time:** 1-2 days setup, 2-3 hours training
