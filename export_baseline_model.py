"""
Export Baseline RGB Model to Multiple Formats

This script exports the trained baseline model to:
1. .pth (PyTorch native)
2. .pt (TorchScript)
3. .onnx (ONNX format for cross-platform deployment)

Usage:
    python export_baseline_model.py
"""

import torch
import torch.nn as nn
from torchvision import models
from pathlib import Path

# Paths
BASE_DIR = Path(r"c:\Users\SHOAIB-CHANDA\OneDrive\Desktop\DR1")
MODEL_PATH = BASE_DIR / "baseline_models" / "model_rgb_baseline.pth"
EXPORT_DIR = BASE_DIR / "baseline_models" / "exports"
EXPORT_DIR.mkdir(exist_ok=True)

# Model configuration
IMG_SIZE = 224
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("="*70)
print("EXPORTING BASELINE RGB MODEL")
print("="*70)
print(f"\nDevice: {DEVICE}")
print(f"Input model: {MODEL_PATH}")
print(f"Export directory: {EXPORT_DIR}\n")


def build_model():
    """Rebuild the exact model architecture"""
    model = models.mobilenet_v3_small(pretrained=False)
    
    # Replace classifier (same as training)
    num_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(num_features, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(128, 64),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(64, 1)  # No Sigmoid - applied during inference
    )
    
    return model


def export_torchscript(model, output_path):
    """Export to TorchScript (.pt) format"""
    print("1️⃣ Exporting to TorchScript (.pt)...")
    
    model.eval()
    
    # Create example input
    example_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
    
    # Trace the model
    traced_model = torch.jit.trace(model, example_input)
    
    # Save
    torch.jit.save(traced_model, output_path)
    
    # Verify
    loaded_model = torch.jit.load(output_path)
    with torch.no_grad():
        original_out = model(example_input)
        traced_out = loaded_model(example_input)
        diff = torch.abs(original_out - traced_out).max().item()
    
    print(f"   ✓ Saved to: {output_path}")
    print(f"   ✓ Verification: max difference = {diff:.2e}")
    print()


def export_onnx(model, output_path):
    """Export to ONNX format"""
    print("2️⃣ Exporting to ONNX...")
    
    model.eval()
    
    # Create example input
    example_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
    
    # Export
    torch.onnx.export(
        model,
        example_input,
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"   ✓ Saved to: {output_path}")
    
    # Verify with ONNX Runtime if available
    try:
        import onnxruntime as ort
        import numpy as np
        
        ort_session = ort.InferenceSession(str(output_path))
        
        # Test inference
        ort_inputs = {ort_session.get_inputs()[0].name: example_input.cpu().numpy()}
        ort_outputs = ort_session.run(None, ort_inputs)
        
        # Compare with PyTorch
        with torch.no_grad():
            torch_output = model(example_input).cpu().numpy()
        
        diff = np.abs(torch_output - ort_outputs[0]).max()
        print(f"   ✓ ONNX Runtime verification: max difference = {diff:.2e}")
    except ImportError:
        print("   ⚠ ONNX Runtime not installed - skipping verification")
        print("   Install: pip install onnxruntime")
    
    print()


def get_model_info(model):
    """Get model size and parameter information"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Get file size
    temp_path = EXPORT_DIR / "temp.pth"
    torch.save(model.state_dict(), temp_path)
    file_size_mb = temp_path.stat().st_size / (1024 * 1024)
    temp_path.unlink()
    
    return total_params, trainable_params, file_size_mb


def main():
    """Main export pipeline"""
    
    # Build model
    print("Building model architecture...")
    model = build_model()
    
    # Load weights
    print(f"Loading weights from {MODEL_PATH.name}...")
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()
    print("✓ Model loaded successfully\n")
    
    # Get model info
    total_params, trainable_params, file_size_mb = get_model_info(model)
    print("Model Information:")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(f"   Model size: {file_size_mb:.2f} MB")
    print()
    
    # Export to different formats
    print("="*70)
    print("EXPORTING TO MULTIPLE FORMATS")
    print("="*70)
    print()
    
    # 1. TorchScript
    pt_path = EXPORT_DIR / "model_rgb_baseline.pt"
    export_torchscript(model, pt_path)
    
    # 2. ONNX
    onnx_path = EXPORT_DIR / "model_rgb_baseline.onnx"
    export_onnx(model, onnx_path)
    
    # Summary
    print("="*70)
    print("EXPORT COMPLETE!")
    print("="*70)
    print("\nGenerated Files:")
    print(f"   1. {pt_path.name} - TorchScript (optimized for PyTorch deployment)")
    print(f"   2. {onnx_path.name} - ONNX (cross-platform, TensorRT compatible)")
    print(f"\nOriginal PyTorch model: {MODEL_PATH.name}")
    print("\n📋 Next Steps:")
    print("   - Use .pt for PyTorch mobile or LibTorch (C++)")
    print("   - Use .onnx for ONNX Runtime, TensorRT, or other frameworks")
    print("   - For Jetson deployment: Convert .onnx → .trt using TensorRT")
    print("\n✓ All exports saved to:", EXPORT_DIR)
    print("="*70)


if __name__ == "__main__":
    main()
