"""
Student Models for Knowledge Distillation
=========================================
Lightweight models to be distilled from the fusion teacher model.

Models:
    - MobileNetV3-Small: ~2.5M params
    - EfficientNet-Lite0: ~2.9M params

Target: ≥96% F1-Score with ≤3M parameters
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional


class MobileNetV3Small(nn.Module):
    """
    MobileNetV3-Small student model.
    
    Args:
        num_classes: Number of output classes (default: 1 for binary)
        pretrained: Load ImageNet pretrained weights
        dropout: Dropout rate
    
    Expected params: ~2.5M
    """
    
    def __init__(
        self,
        num_classes: int = 1,
        pretrained: bool = True,
        dropout: float = 0.2
    ):
        super().__init__()
        
        # Load MobileNetV3-Small backbone
        self.backbone = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        )
        
        # Get feature dimension
        in_features = self.backbone.classifier[0].in_features
        
        # Replace classifier
        self.backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(1024, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor [B, C, H, W]
        
        Returns:
            Logits [B, num_classes]
        """
        return self.backbone(x)
    
    def get_num_params(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())


class EfficientNetLite0(nn.Module):
    """
    EfficientNet-Lite0 student model.
    
    Args:
        num_classes: Number of output classes (default: 1 for binary)
        pretrained: Load ImageNet pretrained weights
        dropout: Dropout rate
    
    Expected params: ~2.9M
    """
    
    def __init__(
        self,
        num_classes: int = 1,
        pretrained: bool = True,
        dropout: float = 0.2
    ):
        super().__init__()
        
        # Use EfficientNet-B0 as close alternative (Lite not in torchvision)
        self.backbone = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        )
        
        # Get feature dimension
        in_features = self.backbone.classifier[1].in_features
        
        # Replace classifier
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor [B, C, H, W]
        
        Returns:
            Logits [B, num_classes]
        """
        return self.backbone(x)
    
    def get_num_params(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())


class TinyMobileNet(nn.Module):
    """
    Ultra-lightweight custom model.
    
    Args:
        num_classes: Number of output classes (default: 1 for binary)
        width_mult: Width multiplier (default: 0.5)
        dropout: Dropout rate
    
    Expected params: ~1.5M (with width_mult=0.5)
    """
    
    def __init__(
        self,
        num_classes: int = 1,
        width_mult: float = 0.5,
        dropout: float = 0.2
    ):
        super().__init__()
        
        # Use width multiplier
        def make_divisible(v, divisor=8):
            new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
            if new_v < 0.9 * v:
                new_v += divisor
            return new_v
        
        # Feature extractor
        input_channel = make_divisible(16 * width_mult)
        
        self.features = nn.Sequential(
            # First conv
            nn.Conv2d(3, input_channel, 3, 2, 1, bias=False),
            nn.BatchNorm2d(input_channel),
            nn.ReLU6(inplace=True),
            
            # Depthwise separable blocks
            self._make_divisible_block(input_channel, 32, 3, 2, width_mult),
            self._make_divisible_block(32, 64, 3, 2, width_mult),
            self._make_divisible_block(64, 128, 3, 2, width_mult),
            self._make_divisible_block(128, 256, 3, 2, width_mult),
            
            # Final conv
            nn.Conv2d(
                make_divisible(256 * width_mult),
                make_divisible(512 * width_mult),
                1, 1, 0, bias=False
            ),
            nn.BatchNorm2d(make_divisible(512 * width_mult)),
            nn.ReLU6(inplace=True),
        )
        
        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(make_divisible(512 * width_mult), num_classes)
        )
    
    def _make_divisible_block(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        width_mult: float
    ) -> nn.Sequential:
        """Create depthwise separable convolution block."""
        
        def make_divisible(v, divisor=8):
            new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
            if new_v < 0.9 * v:
                new_v += divisor
            return new_v
        
        in_ch = make_divisible(in_channels * width_mult)
        out_ch = make_divisible(out_channels * width_mult)
        
        return nn.Sequential(
            # Depthwise
            nn.Conv2d(in_ch, in_ch, kernel_size, stride, kernel_size//2, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU6(inplace=True),
            # Pointwise
            nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
    
    def get_num_params(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())


def get_student_model(
    model_name: str = 'mobilenet_v3_small',
    num_classes: int = 1,
    pretrained: bool = True,
    dropout: float = 0.2
) -> nn.Module:
    """
    Factory function to create student models.
    
    Args:
        model_name: Model architecture name
        num_classes: Number of output classes
        pretrained: Load ImageNet pretrained weights
        dropout: Dropout rate
    
    Returns:
        Student model
    
    Supported models:
        - 'mobilenet_v3_small': ~2.5M params
        - 'efficientnet_lite0': ~2.9M params (uses B0)
        - 'tiny_mobile': ~1.5M params (custom)
    """
    
    model_name = model_name.lower()
    
    if model_name == 'mobilenet_v3_small':
        model = MobileNetV3Small(num_classes, pretrained, dropout)
    elif model_name == 'efficientnet_lite0':
        model = EfficientNetLite0(num_classes, pretrained, dropout)
    elif model_name == 'tiny_mobile':
        model = TinyMobileNet(num_classes, width_mult=0.5, dropout=dropout)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model


if __name__ == "__main__":
    """Test student models."""
    
    print("=" * 70)
    print("Testing Student Models")
    print("=" * 70)
    
    # Test input
    batch_size = 4
    x = torch.randn(batch_size, 3, 224, 224)
    
    models_to_test = [
        'mobilenet_v3_small',
        'efficientnet_lite0',
        'tiny_mobile'
    ]
    
    for model_name in models_to_test:
        print(f"\n{model_name.upper()}")
        print("-" * 70)
        
        # Create model
        model = get_student_model(model_name, num_classes=1, pretrained=False)
        model.eval()
        
        # Forward pass
        with torch.no_grad():
            output = model(x)
        
        # Count parameters
        total_params = model.get_num_params()
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"Input shape:       {tuple(x.shape)}")
        print(f"Output shape:      {tuple(output.shape)}")
        print(f"Total params:      {total_params:,}")
        print(f"Trainable params:  {trainable_params:,}")
        print(f"Model size:        {total_params * 4 / (1024**2):.2f} MB (FP32)")
        
        # Check if meets target
        if total_params <= 3_000_000:
            print(f"✓ Meets ≤3M param target!")
        else:
            print(f"✗ Exceeds 3M param target ({total_params - 3_000_000:,} over)")
    
    print("\n" + "=" * 70)
    print("All tests completed!")
    print("=" * 70)
