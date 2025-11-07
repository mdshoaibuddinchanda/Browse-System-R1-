"""
Grad-CAM Visualization for Drowsiness Detection
==============================================
Generate Grad-CAM heatmaps to visualize what the model focuses on.

Usage:
    python explainability/grad_cam.py --model path/to/model.pt --student mobilenet_v3_small
    python explainability/grad_cam.py --fusion  # Use fusion model
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import argparse
from typing import List, Tuple

from config import PATHS


class GradCAM:
    """Grad-CAM visualization."""
    
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        """
        Initialize Grad-CAM.
        
        Args:
            model: PyTorch model
            target_layer: Target layer for Grad-CAM (usually last conv layer)
        """
        self.model = model
        self.target_layer = target_layer
        
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self._forward_hook)
        self.target_layer.register_full_backward_hook(self._backward_hook)
    
    def _forward_hook(self, module, input, output):
        """Save activations during forward pass."""
        self.activations = output.detach()
    
    def _backward_hook(self, module, grad_input, grad_output):
        """Save gradients during backward pass."""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor: torch.Tensor, target_class: int = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.
        
        Args:
            input_tensor: Input image tensor (1, 3, H, W)
            target_class: Target class (None for regression)
        
        Returns:
            Heatmap (H, W) normalized to [0, 1]
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        # Backward pass
        self.model.zero_grad()
        
        if target_class is not None:
            output[0, target_class].backward()
        else:
            # For binary classification with single output
            output.backward()
        
        # Get gradients and activations
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2))  # (C,)
        
        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)
        
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # ReLU (remove negative values)
        cam = F.relu(cam)
        
        # Normalize to [0, 1]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        
        return cam.cpu().numpy()
    
    def overlay_heatmap(self, img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
        """
        Overlay heatmap on original image.
        
        Args:
            img: Original image (H, W, 3) RGB in [0, 255]
            heatmap: Grad-CAM heatmap (H', W') in [0, 1]
            alpha: Transparency of heatmap
        
        Returns:
            Overlayed image (H, W, 3) RGB
        """
        # Resize heatmap to match image
        heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
        
        # Convert heatmap to RGB (using JET colormap)
        heatmap_colored = cv2.applyColorMap(
            (heatmap_resized * 255).astype(np.uint8),
            cv2.COLORMAP_JET
        )
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Overlay
        overlayed = (1 - alpha) * img + alpha * heatmap_colored
        overlayed = overlayed.astype(np.uint8)
        
        return overlayed


def get_target_layer(model, model_type: str = 'mobilenet_v3_small'):
    """
    Get target layer for Grad-CAM.
    
    Args:
        model: Model
        model_type: Model architecture name
    
    Returns:
        Target layer (last conv layer)
    """
    if model_type == 'mobilenet_v3_small':
        # MobileNetV3: features[-1] is the last conv layer
        return model.backbone.features[-1]
    elif model_type == 'efficientnet_lite0':
        # EfficientNet: features[-1]
        return model.backbone.features[-1]
    elif model_type == 'tiny_mobile':
        # TinyMobile: features[-1]
        return model.features[-1]
    elif model_type == 'fusion':
        # For fusion model, use RGB branch's last conv
        return model.rgb_backbone.features[-1]
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def preprocess_image(img_path: Path) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Load and preprocess image.
    
    Args:
        img_path: Path to image
    
    Returns:
        (preprocessed_tensor, original_image_rgb)
    """
    # Load image
    img = Image.open(img_path).convert('RGB')
    img_array = np.array(img)
    
    # Resize
    img_resized = img.resize((224, 224))
    
    # To tensor
    img_tensor = torch.from_numpy(np.array(img_resized)).float()
    img_tensor = img_tensor.permute(2, 0, 1)  # (H, W, C) -> (C, H, W)
    
    # Normalize
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img_tensor = (img_tensor / 255.0 - mean) / std
    
    # Add batch dimension
    img_tensor = img_tensor.unsqueeze(0)
    
    return img_tensor, img_array


def main():
    parser = argparse.ArgumentParser(description='Grad-CAM Visualization')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to student model (.pt)')
    parser.add_argument('--student', type=str, default='mobilenet_v3_small',
                       choices=['mobilenet_v3_small', 'efficientnet_lite0', 'tiny_mobile'],
                       help='Student model architecture')
    parser.add_argument('--fusion', action='store_true',
                       help='Use fusion model instead of student')
    parser.add_argument('--images', type=str, nargs='+', default=None,
                       help='Paths to images to visualize')
    parser.add_argument('--num-samples', type=int, default=10,
                       help='Number of samples to visualize from test set')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Output directory for visualizations')
    args = parser.parse_args()
    
    # Setup
    print("\n" + "="*80)
    print("GRAD-CAM VISUALIZATION")
    print("="*80)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🖥️  Device: {device}")
    
    # Load model
    if args.fusion:
        print("\n📂 Loading fusion model...")
        from Fusion_Experiment_01.models.dual_stream_model import DualStreamFusionModel
        
        # Find best fusion model
        fusion_dirs = sorted((PATHS.OUTPUTS / 'checkpoints').glob('fusion_exp_*'), reverse=True)
        if not fusion_dirs:
            print("❌ No fusion model found")
            return
        
        model_path = fusion_dirs[0] / 'best_fusion_model.pt'
        model = DualStreamFusionModel(num_classes=1, freeze_rgb=True)
        checkpoint = torch.load(model_path, map_location=device)
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model_type = 'fusion'
        print(f"✓ Loaded: {model_path.name}")
    
    else:
        print("\n📂 Loading student model...")
        from knowledge_distillation.student_models import get_student_model
        
        if args.model:
            model_path = Path(args.model)
        else:
            # Find best distilled model
            distill_dirs = sorted((PATHS.OUTPUTS / 'distillation').glob(f'{args.student}_*'), reverse=True)
            if not distill_dirs:
                print(f"❌ No {args.student} model found")
                return
            model_path = distill_dirs[0] / 'best_student_model.pt'
        
        model = get_student_model(args.student, num_classes=1, pretrained=False)
        checkpoint = torch.load(model_path, map_location=device)
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model_type = args.student
        print(f"✓ Loaded: {model_path.name}")
    
    model.eval()
    model = model.to(device)
    
    # Get target layer
    target_layer = get_target_layer(model, model_type)
    print(f"✓ Target layer: {target_layer.__class__.__name__}")
    
    # Initialize Grad-CAM
    gradcam = GradCAM(model, target_layer)
    
    # Output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = PATHS.OUTPUTS / 'visualizations' / 'gradcam'
    
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"✓ Output: {output_dir}")
    
    # Get images to visualize
    if args.images:
        image_paths = [Path(p) for p in args.images]
    else:
        # Sample from test set
        print(f"\n📊 Sampling {args.num_samples} images from test set...")
        
        test_dir = PATHS.DATA_ROOT / 'test'
        drowsy_imgs = list((test_dir / 'drowsy').glob('*.jpg'))
        alert_imgs = list((test_dir / 'alert').glob('*.jpg'))
        
        # Sample equally
        n_per_class = args.num_samples // 2
        image_paths = (
            np.random.choice(drowsy_imgs, min(n_per_class, len(drowsy_imgs)), replace=False).tolist() +
            np.random.choice(alert_imgs, min(n_per_class, len(alert_imgs)), replace=False).tolist()
        )
    
    print(f"✓ Found {len(image_paths)} images")
    
    # Generate visualizations
    print("\n" + "-"*80)
    print("GENERATING GRAD-CAM HEATMAPS")
    print("-"*80 + "\n")
    
    for i, img_path in enumerate(image_paths):
        print(f"[{i+1}/{len(image_paths)}] {img_path.name}")
        
        # Load and preprocess
        img_tensor, img_original = preprocess_image(img_path)
        img_tensor = img_tensor.to(device)
        
        # Predict
        with torch.no_grad():
            if args.fusion:
                output = model(img_tensor, img_tensor)  # RGB and IR (same image)
            else:
                output = model(img_tensor)
            
            prob = torch.sigmoid(output).item()
            prediction = "DROWSY" if prob > 0.5 else "ALERT"
        
        # Generate Grad-CAM
        heatmap = gradcam.generate_cam(img_tensor)
        
        # Overlay
        img_resized = cv2.resize(img_original, (224, 224))
        overlayed = gradcam.overlay_heatmap(img_resized, heatmap, alpha=0.4)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original
        axes[0].imshow(img_resized)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Heatmap
        axes[1].imshow(heatmap, cmap='jet')
        axes[1].set_title('Grad-CAM Heatmap')
        axes[1].axis('off')
        
        # Overlayed
        axes[2].imshow(overlayed)
        axes[2].set_title(f'Overlay - {prediction} ({prob*100:.1f}%)')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        # Save
        output_path = output_dir / f'{img_path.stem}_gradcam.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Saved: {output_path.name}")
    
    print("\n" + "="*80)
    print(f"✅ Generated {len(image_paths)} Grad-CAM visualizations")
    print(f"📂 Output: {output_dir}")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
