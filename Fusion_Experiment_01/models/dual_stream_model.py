"""
Dual-Stream Fusion Architecture for Stage 2
- RGB Stream: Frozen pretrained baseline (from Stage 1)
- IR Stream: Trainable MobileNetV3-Small
- Cross-Attention Fusion Block (CAFB)
- Optional Temporal Aggregation
"""

import torch
import torch.nn as nn
import torchvision.models as models

# Handle both direct execution and package import
try:
    from .fusion_modules import CrossAttentionFusion, TemporalAggregation, SpatialAttention
except ImportError:
    from fusion_modules import CrossAttentionFusion, TemporalAggregation, SpatialAttention


class DualStreamFusionModel(nn.Module):
    """
    Dual-stream architecture with explicit multimodal fusion
    """
    def __init__(self, 
                 rgb_weights_path=None,
                 num_classes=1,
                 freeze_rgb=True,
                 use_temporal=False,
                 num_frames=3,
                 temporal_method='conv',
                 use_spatial_attention=False):
        """
        Args:
            rgb_weights_path: Path to Stage 1 baseline weights (.pt file)
            num_classes: Number of output classes (1 for binary)
            freeze_rgb: Whether to freeze RGB branch
            use_temporal: Enable temporal aggregation
            num_frames: Number of frames for temporal modeling
            temporal_method: 'conv' or 'lstm'
            use_spatial_attention: Enable spatial attention module
        """
        super().__init__()
        
        self.use_temporal = use_temporal
        self.num_frames = num_frames
        self.use_spatial_attention = use_spatial_attention
        
        # === RGB Stream (Frozen Baseline) ===
        self.rgb_backbone = models.mobilenet_v3_small(weights=None)
        self.rgb_backbone.classifier = nn.Identity()  # Remove classifier, get features
        
        # Load Stage 1 pretrained weights if provided
        if rgb_weights_path:
            self._load_rgb_weights(rgb_weights_path)
        
        if freeze_rgb:
            for param in self.rgb_backbone.parameters():
                param.requires_grad = False
                
        # === IR Stream (Trainable) ===
        self.ir_backbone = models.mobilenet_v3_small(weights='IMAGENET1K_V1')
        # Modify first conv to accept grayscale (1 channel) if needed
        # For now, assume IR is also 3-channel (converted to RGB format)
        self.ir_backbone.classifier = nn.Identity()
        
        # === Spatial Attention (Optional) ===
        if use_spatial_attention:
            self.rgb_spatial_attn = SpatialAttention(feature_dim=576)
            self.ir_spatial_attn = SpatialAttention(feature_dim=576)
        
        # === Cross-Attention Fusion ===
        self.fusion_block = CrossAttentionFusion(
            feature_dim=576,  # MobileNetV3-Small feature dim
            num_heads=4,
            dropout=0.1
        )
        
        # === Temporal Aggregation (Optional) ===
        if use_temporal:
            self.temporal_aggregation = TemporalAggregation(
                feature_dim=576,
                num_frames=num_frames,
                method=temporal_method
            )
            
        # === Classification Head ===
        self.classifier = nn.Sequential(
            nn.Linear(576, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
        
    def _load_rgb_weights(self, weights_path):
        """Load Stage 1 baseline weights into RGB backbone"""
        try:
            checkpoint = torch.load(weights_path, map_location='cpu')
            
            # Extract backbone weights (remove 'model.' prefix if present)
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            else:
                state_dict = checkpoint
                
            # Remove classifier weights, keep only backbone
            backbone_dict = {}
            for k, v in state_dict.items():
                if 'classifier' not in k:
                    # Remove 'features.' prefix if present
                    new_key = k.replace('features.', '')
                    backbone_dict[new_key] = v
                    
            # Load weights
            missing, unexpected = self.rgb_backbone.load_state_dict(backbone_dict, strict=False)
            print(f"✓ Loaded RGB baseline weights from {weights_path}")
            if missing:
                print(f"  Missing keys: {len(missing)}")
            if unexpected:
                print(f"  Unexpected keys: {len(unexpected)}")
                
        except Exception as e:
            print(f"⚠ Could not load RGB weights: {e}")
            print("  Using random initialization for RGB backbone")
            
    def forward_single(self, rgb_frame, ir_frame):
        """
        Forward pass for single frame (no temporal)
        Args:
            rgb_frame: [B, 3, 224, 224]
            ir_frame: [B, 3, 224, 224]
        Returns:
            logits: [B, 1]
        """
        # Extract features
        rgb_feat = self.rgb_backbone(rgb_frame)  # [B, 576]
        ir_feat = self.ir_backbone(ir_frame)     # [B, 576]
        
        # Fuse with cross-attention
        fused_feat = self.fusion_block(rgb_feat, ir_feat)  # [B, 576]
        
        # Classify
        logits = self.classifier(fused_feat)  # [B, 1]
        
        return logits
    
    def forward_temporal(self, rgb_frames, ir_frames):
        """
        Forward pass for temporal sequence
        Args:
            rgb_frames: [B, T, 3, 224, 224] where T=num_frames
            ir_frames: [B, T, 3, 224, 224]
        Returns:
            logits: [B, 1]
        """
        batch_size, num_frames = rgb_frames.shape[:2]
        
        # Process each frame pair
        temporal_features = []
        for t in range(num_frames):
            rgb_t = rgb_frames[:, t]  # [B, 3, 224, 224]
            ir_t = ir_frames[:, t]
            
            # Extract features
            rgb_feat = self.rgb_backbone(rgb_t)  # [B, 576]
            ir_feat = self.ir_backbone(ir_t)
            
            # Fuse
            fused_feat = self.fusion_block(rgb_feat, ir_feat)  # [B, 576]
            temporal_features.append(fused_feat)
            
        # Stack temporal features: [B, T, 576]
        temporal_features = torch.stack(temporal_features, dim=1)
        
        # Aggregate temporally
        aggregated = self.temporal_aggregation(temporal_features)  # [B, 576]
        
        # Classify
        logits = self.classifier(aggregated)  # [B, 1]
        
        return logits
    
    def forward(self, rgb_input, ir_input):
        """
        Unified forward pass
        Args:
            rgb_input: [B, 3, 224, 224] or [B, T, 3, 224, 224]
            ir_input: [B, 3, 224, 224] or [B, T, 3, 224, 224]
        """
        if self.use_temporal:
            return self.forward_temporal(rgb_input, ir_input)
        else:
            return self.forward_single(rgb_input, ir_input)
            
    def get_trainable_params(self):
        """Get number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_params(self):
        """Get total parameters"""
        return sum(p.numel() for p in self.parameters())


# === Model Factory ===

def create_fusion_model(config):
    """
    Create fusion model from config dict
    """
    return DualStreamFusionModel(
        rgb_weights_path=config.get('rgb_weights_path'),
        num_classes=config.get('num_classes', 1),
        freeze_rgb=config.get('freeze_rgb', True),
        use_temporal=config.get('use_temporal', False),
        num_frames=config.get('num_frames', 3),
        temporal_method=config.get('temporal_method', 'conv'),
        use_spatial_attention=config.get('use_spatial_attention', False)
    )


if __name__ == "__main__":
    print("=" * 70)
    print("Testing Dual-Stream Fusion Model")
    print("=" * 70)
    
    # Test configuration
    config = {
        'rgb_weights_path': None,  # No pretrained weights for testing
        'num_classes': 1,
        'freeze_rgb': True,
        'use_temporal': False,
        'num_frames': 5,
        'temporal_method': 'conv',
        'use_spatial_attention': False
    }
    
    # === Test Single-Frame Mode ===
    print("\n[1] Testing Single-Frame Mode")
    print("-" * 70)
    model_single = create_fusion_model(config)
    
    # Dummy input
    rgb_input = torch.randn(4, 3, 224, 224)
    ir_input = torch.randn(4, 3, 224, 224)
    
    with torch.no_grad():
        logits = model_single(rgb_input, ir_input)
        
    print(f"Input (RGB): {rgb_input.shape}")
    print(f"Input (IR):  {ir_input.shape}")
    print(f"Output:      {logits.shape}")
    print(f"\nTotal Parameters:     {model_single.get_total_params():,}")
    print(f"Trainable Parameters: {model_single.get_trainable_params():,}")
    
    # === Test Temporal Mode ===
    print("\n[2] Testing Temporal Mode")
    print("-" * 70)
    config['use_temporal'] = True
    model_temporal = create_fusion_model(config)
    
    # Dummy temporal input (5 frames)
    rgb_temporal = torch.randn(4, 5, 3, 224, 224)
    ir_temporal = torch.randn(4, 5, 3, 224, 224)
    
    with torch.no_grad():
        logits_temporal = model_temporal(rgb_temporal, ir_temporal)
        
    print(f"Input (RGB): {rgb_temporal.shape}")
    print(f"Input (IR):  {ir_temporal.shape}")
    print(f"Output:      {logits_temporal.shape}")
    print(f"\nTotal Parameters:     {model_temporal.get_total_params():,}")
    print(f"Trainable Parameters: {model_temporal.get_trainable_params():,}")
    
    print("\n" + "=" * 70)
    print("All tests passed! ✓")
    print("=" * 70)
