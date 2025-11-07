"""
Cross-Attention Fusion Block (CAFB) and Temporal Modules for Stage 2
Explicit multimodal fusion with learned attention mechanisms
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttentionFusion(nn.Module):
    """
    Cross-Attention Fusion Block (CAFB)
    - RGB queries IR features (what complementary info does IR provide?)
    - IR queries RGB features (what visual context does RGB provide?)
    - Learned fusion weights balance modalities
    """
    def __init__(self, feature_dim=576, num_heads=4, dropout=0.1):
        """
        Args:
            feature_dim: Feature dimension from MobileNetV3-Small (576)
            num_heads: Number of attention heads
            dropout: Dropout rate for regularization
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        
        assert feature_dim % num_heads == 0, "feature_dim must be divisible by num_heads"
        
        # Cross-attention: RGB queries IR
        self.rgb_query = nn.Linear(feature_dim, feature_dim)
        self.ir_key_rgb = nn.Linear(feature_dim, feature_dim)
        self.ir_value_rgb = nn.Linear(feature_dim, feature_dim)
        
        # Cross-attention: IR queries RGB
        self.ir_query = nn.Linear(feature_dim, feature_dim)
        self.rgb_key_ir = nn.Linear(feature_dim, feature_dim)
        self.rgb_value_ir = nn.Linear(feature_dim, feature_dim)
        
        # Output projections
        self.rgb_out = nn.Linear(feature_dim, feature_dim)
        self.ir_out = nn.Linear(feature_dim, feature_dim)
        
        # Learnable fusion weights
        self.fusion_gate = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 2),  # [rgb_weight, ir_weight]
            nn.Softmax(dim=1)
        )
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(feature_dim)
        
    def forward(self, rgb_features, ir_features):
        """
        Args:
            rgb_features: [B, 576] from RGB branch
            ir_features: [B, 576] from IR branch
        Returns:
            fused_features: [B, 576] attended and fused features
        """
        batch_size = rgb_features.size(0)
        
        # Add spatial dimension for attention (treat as sequence of length 1)
        rgb_feat = rgb_features.unsqueeze(1)  # [B, 1, 576]
        ir_feat = ir_features.unsqueeze(1)    # [B, 1, 576]
        
        # === Cross-Attention: RGB queries IR ===
        Q_rgb = self.rgb_query(rgb_feat).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        K_ir = self.ir_key_rgb(ir_feat).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        V_ir = self.ir_value_rgb(ir_feat).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        attn_rgb = torch.matmul(Q_rgb, K_ir.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_rgb = F.softmax(attn_rgb, dim=-1)
        attn_rgb = self.dropout(attn_rgb)
        
        rgb_attended = torch.matmul(attn_rgb, V_ir)  # [B, num_heads, 1, head_dim]
        rgb_attended = rgb_attended.transpose(1, 2).contiguous().view(batch_size, 1, self.feature_dim)
        rgb_attended = self.rgb_out(rgb_attended).squeeze(1)  # [B, 576]
        
        # === Cross-Attention: IR queries RGB ===
        Q_ir = self.ir_query(ir_feat).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        K_rgb = self.rgb_key_ir(rgb_feat).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        V_rgb = self.rgb_value_ir(rgb_feat).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_ir = torch.matmul(Q_ir, K_rgb.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_ir = F.softmax(attn_ir, dim=-1)
        attn_ir = self.dropout(attn_ir)
        
        ir_attended = torch.matmul(attn_ir, V_rgb)
        ir_attended = ir_attended.transpose(1, 2).contiguous().view(batch_size, 1, self.feature_dim)
        ir_attended = self.ir_out(ir_attended).squeeze(1)  # [B, 576]
        
        # === Learnable Fusion ===
        # Concatenate attended features
        concat_features = torch.cat([rgb_attended, ir_attended], dim=1)  # [B, 1152]
        
        # Compute adaptive fusion weights
        fusion_weights = self.fusion_gate(concat_features)  # [B, 2]
        
        # Weighted sum
        fused = fusion_weights[:, 0:1] * rgb_attended + fusion_weights[:, 1:2] * ir_attended
        
        # Residual connection + layer norm
        fused = self.layer_norm(fused + rgb_features + ir_features)
        
        return fused


class TemporalAggregation(nn.Module):
    """
    Temporal module to capture motion cues across consecutive frames
    Options: 1D Conv or LSTM
    """
    def __init__(self, feature_dim=576, num_frames=3, method='conv'):
        """
        Args:
            feature_dim: Feature dimension (576)
            num_frames: Number of consecutive frames to stack
            method: 'conv' for 1D temporal convolution, 'lstm' for LSTM
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.num_frames = num_frames
        self.method = method
        
        if method == 'conv':
            # 1D temporal convolution
            self.temporal_conv = nn.Sequential(
                nn.Conv1d(feature_dim, feature_dim, kernel_size=3, padding=1),
                nn.BatchNorm1d(feature_dim),
                nn.ReLU(inplace=True),
                nn.Conv1d(feature_dim, feature_dim, kernel_size=3, padding=1),
                nn.BatchNorm1d(feature_dim),
                nn.ReLU(inplace=True)
            )
        elif method == 'lstm':
            # LSTM for temporal modeling
            self.lstm = nn.LSTM(feature_dim, feature_dim // 2, num_layers=2, 
                               batch_first=True, bidirectional=True, dropout=0.2)
        else:
            raise ValueError(f"Unknown temporal method: {method}")
            
    def forward(self, temporal_features):
        """
        Args:
            temporal_features: [B, num_frames, feature_dim]
        Returns:
            aggregated: [B, feature_dim] temporally aggregated features
        """
        if self.method == 'conv':
            # Transpose for Conv1d: [B, feature_dim, num_frames]
            x = temporal_features.transpose(1, 2)
            x = self.temporal_conv(x)
            # Global average pooling over time
            x = torch.mean(x, dim=2)  # [B, feature_dim]
            return x
        
        elif self.method == 'lstm':
            # LSTM expects [B, seq_len, feature_dim]
            x, (h_n, c_n) = self.lstm(temporal_features)
            # Use last hidden state
            x = x[:, -1, :]  # [B, feature_dim]
            return x


class SpatialAttention(nn.Module):
    """
    Spatial Attention Module for fine-grained feature refinement
    Highlights important spatial regions (eyes, mouth)
    """
    def __init__(self, feature_dim=576):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim // 4, kernel_size=1),
            nn.BatchNorm2d(feature_dim // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_dim // 4, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        """
        Args:
            x: [B, C, H, W] spatial feature maps
        Returns:
            attended: [B, C, H, W] spatially attended features
        """
        attention_map = self.conv(x)  # [B, 1, H, W]
        return x * attention_map


# === Utility Functions ===

def freeze_backbone(model):
    """Freeze all parameters in a model backbone"""
    for param in model.parameters():
        param.requires_grad = False
        
def unfreeze_layers(model, layer_names):
    """Unfreeze specific layers by name"""
    for name, param in model.named_parameters():
        if any(layer_name in name for layer_name in layer_names):
            param.requires_grad = True


if __name__ == "__main__":
    # Test modules
    print("=" * 60)
    print("Testing Fusion Modules")
    print("=" * 60)
    
    # Test CrossAttentionFusion
    cafb = CrossAttentionFusion(feature_dim=576, num_heads=4)
    rgb_feat = torch.randn(8, 576)
    ir_feat = torch.randn(8, 576)
    fused = cafb(rgb_feat, ir_feat)
    print(f"\n✓ CrossAttentionFusion: {rgb_feat.shape} + {ir_feat.shape} → {fused.shape}")
    print(f"  Parameters: {sum(p.numel() for p in cafb.parameters()):,}")
    
    # Test TemporalAggregation (Conv)
    temp_conv = TemporalAggregation(feature_dim=576, num_frames=5, method='conv')
    temp_feat = torch.randn(8, 5, 576)  # 5 frames
    agg_conv = temp_conv(temp_feat)
    print(f"\n✓ TemporalAggregation (Conv): {temp_feat.shape} → {agg_conv.shape}")
    print(f"  Parameters: {sum(p.numel() for p in temp_conv.parameters()):,}")
    
    # Test TemporalAggregation (LSTM)
    temp_lstm = TemporalAggregation(feature_dim=576, num_frames=5, method='lstm')
    agg_lstm = temp_lstm(temp_feat)
    print(f"\n✓ TemporalAggregation (LSTM): {temp_feat.shape} → {agg_lstm.shape}")
    print(f"  Parameters: {sum(p.numel() for p in temp_lstm.parameters()):,}")
    
    # Test SpatialAttention
    spatial_attn = SpatialAttention(feature_dim=576)
    spatial_feat = torch.randn(8, 576, 7, 7)  # Typical MobileNetV3 feature maps
    attended = spatial_attn(spatial_feat)
    print(f"\n✓ SpatialAttention: {spatial_feat.shape} → {attended.shape}")
    print(f"  Parameters: {sum(p.numel() for p in spatial_attn.parameters()):,}")
    
    print("\n" + "=" * 60)
    print("All modules working correctly! ✓")
    print("=" * 60)
