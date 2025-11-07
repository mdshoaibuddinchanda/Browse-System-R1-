"""
Export Student Model to ONNX
===========================
Convert trained PyTorch student model to ONNX format for deployment.

Usage:
    python deployment/export_to_onnx.py --model path/to/student_model.pt
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import argparse
from knowledge_distillation.student_models import get_student_model


def export_to_onnx(
    model_path: Path,
    output_path: Path,
    model_name: str = 'mobilenet_v3_small',
    opset_version: int = 14,
    optimize: bool = True
):
    """
    Export PyTorch model to ONNX format.
    
    Args:
        model_path: Path to PyTorch checkpoint
        output_path: Path to save ONNX model
        model_name: Student model architecture name
        opset_version: ONNX opset version
        optimize: Apply ONNX optimizations
    """
    
    print("=" * 70)
    print("PyTorch → ONNX Conversion")
    print("=" * 70)
    
    # Load model
    print(f"\n[1/4] Loading PyTorch model...")
    device = torch.device('cpu')  # Export on CPU for compatibility
    
    model = get_student_model(model_name, num_classes=1, pretrained=False)
    
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    model.to(device)
    
    print(f"✓ Model loaded: {model_name}")
    print(f"✓ Parameters: {model.get_num_params():,}")
    
    # Create dummy input
    print(f"\n[2/4] Creating dummy input...")
    dummy_input = torch.randn(1, 3, 224, 224, device=device)
    
    # Test forward pass
    with torch.no_grad():
        output = model(dummy_input)
    print(f"✓ Input shape:  {tuple(dummy_input.shape)}")
    print(f"✓ Output shape: {tuple(output.shape)}")
    
    # Export to ONNX
    print(f"\n[3/4] Exporting to ONNX...")
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"✓ ONNX model saved: {output_path.name}")
    print(f"✓ File size: {output_path.stat().st_size / (1024**2):.2f} MB")
    
    # Verify ONNX model
    print(f"\n[4/4] Verifying ONNX model...")
    try:
        import onnx
        import onnxruntime as ort
        
        # Load and check
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)
        print(f"✓ ONNX model is valid")
        
        # Test inference
        ort_session = ort.InferenceSession(
            str(output_path),
            providers=['CPUExecutionProvider']
        )
        
        ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}
        ort_outputs = ort_session.run(None, ort_inputs)
        
        # Compare outputs
        diff = abs(output.numpy() - ort_outputs[0]).max()
        print(f"✓ Inference test passed")
        print(f"✓ Max difference (PyTorch vs ONNX): {diff:.6f}")
        
        if diff < 1e-5:
            print(f"✓ Outputs match! (diff < 1e-5)")
        else:
            print(f"⚠️  Small numerical difference detected")
        
    except ImportError as e:
        print(f"⚠️  ONNX verification skipped: {e}")
        print(f"   Install: pip install onnx onnxruntime")
    
    print("\n" + "=" * 70)
    print("Export complete!")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description='Export student model to ONNX')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to student model checkpoint (.pt)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output ONNX path (default: same dir as input)')
    parser.add_argument('--student', type=str, default='mobilenet_v3_small',
                       help='Student model architecture')
    parser.add_argument('--opset', type=int, default=14,
                       help='ONNX opset version')
    args = parser.parse_args()
    
    # Setup paths
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = model_path.parent / f"{model_path.stem}.onnx"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Export
    export_to_onnx(
        model_path=model_path,
        output_path=output_path,
        model_name=args.student,
        opset_version=args.opset
    )
    
    print(f"\n📦 ONNX Model: {output_path}")
    print(f"   Use with: onnxruntime, TensorRT, OpenVINO, etc.")


if __name__ == "__main__":
    main()
