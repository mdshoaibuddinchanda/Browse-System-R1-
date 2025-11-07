"""
Inference Latency Benchmark
===========================
Benchmark different model formats and backends for real-time deployment.

Compares:
- PyTorch (eager mode)
- TorchScript (JIT compiled)
- ONNX Runtime (CPU & GPU)

Usage:
    python deployment/benchmark_inference.py --model path/to/model.pt --student mobilenet_v3_small
    python deployment/benchmark_inference.py --onnx path/to/model.onnx
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import numpy as np
import time
import argparse
from typing import Dict, List
import json

from config import PATHS


def benchmark_pytorch_eager(model: nn.Module, input_tensor: torch.Tensor, device: str, num_runs: int = 1000) -> Dict:
    """Benchmark PyTorch eager mode."""
    print("\n" + "="*80)
    print("PYTORCH EAGER MODE")
    print("="*80)
    
    model.eval()
    model = model.to(device)
    input_tensor = input_tensor.to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(50):
            _ = model(input_tensor)
    
    # Benchmark
    torch.cuda.synchronize() if device == 'cuda' else None
    start_time = time.perf_counter()
    
    with torch.no_grad():
        for _ in range(num_runs):
            output = model(input_tensor)
            if device == 'cuda':
                torch.cuda.synchronize()
    
    end_time = time.perf_counter()
    
    # Calculate metrics
    total_time = (end_time - start_time) * 1000  # Convert to ms
    avg_latency = total_time / num_runs
    fps = 1000 / avg_latency
    
    results = {
        'backend': 'pytorch_eager',
        'device': device,
        'avg_latency_ms': avg_latency,
        'std_latency_ms': 0.0,  # Not calculated for simplicity
        'fps': fps,
        'num_runs': num_runs
    }
    
    print(f"✓ Average Latency: {avg_latency:.2f} ms")
    print(f"✓ Throughput: {fps:.1f} FPS")
    
    return results


def benchmark_torchscript(scripted_model: torch.jit.ScriptModule, input_tensor: torch.Tensor, 
                          device: str, num_runs: int = 1000) -> Dict:
    """Benchmark TorchScript (JIT) model."""
    print("\n" + "="*80)
    print("TORCHSCRIPT (JIT)")
    print("="*80)
    
    scripted_model = scripted_model.to(device)
    input_tensor = input_tensor.to(device)
    
    # Optimize for inference
    scripted_model = torch.jit.optimize_for_inference(scripted_model)
    
    # Warmup
    with torch.no_grad():
        for _ in range(50):
            _ = scripted_model(input_tensor)
    
    # Benchmark
    torch.cuda.synchronize() if device == 'cuda' else None
    start_time = time.perf_counter()
    
    with torch.no_grad():
        for _ in range(num_runs):
            output = scripted_model(input_tensor)
            if device == 'cuda':
                torch.cuda.synchronize()
    
    end_time = time.perf_counter()
    
    # Calculate metrics
    total_time = (end_time - start_time) * 1000
    avg_latency = total_time / num_runs
    fps = 1000 / avg_latency
    
    results = {
        'backend': 'torchscript',
        'device': device,
        'avg_latency_ms': avg_latency,
        'std_latency_ms': 0.0,
        'fps': fps,
        'num_runs': num_runs
    }
    
    print(f"✓ Average Latency: {avg_latency:.2f} ms")
    print(f"✓ Throughput: {fps:.1f} FPS")
    
    return results


def benchmark_onnx(onnx_path: Path, device: str, num_runs: int = 1000) -> Dict:
    """Benchmark ONNX Runtime."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("⚠️  ONNX Runtime not installed. Run: pip install onnxruntime-gpu")
        return None
    
    print("\n" + "="*80)
    print("ONNX RUNTIME")
    print("="*80)
    
    # Create session
    if device == 'cuda':
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    else:
        providers = ['CPUExecutionProvider']
    
    session = ort.InferenceSession(str(onnx_path), providers=providers)
    
    # Get input name and shape
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    
    # Create dummy input
    dummy_input = np.random.randn(1, 3, 224, 224).astype(np.float32)
    
    # Warmup
    for _ in range(50):
        _ = session.run(None, {input_name: dummy_input})
    
    # Benchmark
    start_time = time.perf_counter()
    
    for _ in range(num_runs):
        output = session.run(None, {input_name: dummy_input})
    
    end_time = time.perf_counter()
    
    # Calculate metrics
    total_time = (end_time - start_time) * 1000
    avg_latency = total_time / num_runs
    fps = 1000 / avg_latency
    
    results = {
        'backend': 'onnx_runtime',
        'device': device,
        'providers': session.get_providers(),
        'avg_latency_ms': avg_latency,
        'std_latency_ms': 0.0,
        'fps': fps,
        'num_runs': num_runs
    }
    
    print(f"✓ Providers: {session.get_providers()}")
    print(f"✓ Average Latency: {avg_latency:.2f} ms")
    print(f"✓ Throughput: {fps:.1f} FPS")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Benchmark Model Inference')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to PyTorch model (.pt)')
    parser.add_argument('--student', type=str, default='mobilenet_v3_small',
                       choices=['mobilenet_v3_small', 'efficientnet_lite0', 'tiny_mobile'],
                       help='Student model architecture (if using PyTorch)')
    parser.add_argument('--onnx', type=str, default=None,
                       help='Path to ONNX model (.onnx)')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device to run on')
    parser.add_argument('--num-runs', type=int, default=1000,
                       help='Number of inference runs')
    parser.add_argument('--batch-size', type=int, default=1,
                       help='Batch size for inference')
    args = parser.parse_args()
    
    # Device setup
    device = args.device if torch.cuda.is_available() else 'cpu'
    print("\n" + "="*80)
    print("INFERENCE BENCHMARK")
    print("="*80)
    print(f"🖥️  Device: {device}")
    if device == 'cuda':
        print(f"    GPU: {torch.cuda.get_device_name(0)}")
    print(f"📊 Runs: {args.num_runs}")
    print(f"📦 Batch Size: {args.batch_size}")
    
    # Dummy input
    dummy_input = torch.randn(args.batch_size, 3, 224, 224)
    
    all_results = []
    
    # Benchmark PyTorch models
    if args.model:
        model_path = Path(args.model)
        
        if not model_path.exists():
            print(f"❌ Model not found: {model_path}")
            return
        
        print(f"\n📂 Loading PyTorch model: {model_path.name}")
        
        # Load model
        from knowledge_distillation.student_models import get_student_model
        
        model = get_student_model(args.student, num_classes=1, pretrained=False)
        
        # Load weights
        checkpoint = torch.load(model_path, map_location='cpu')
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        print(f"✓ Parameters: {total_params:,}")
        
        # Benchmark PyTorch eager
        pytorch_results = benchmark_pytorch_eager(model, dummy_input, device, args.num_runs)
        all_results.append(pytorch_results)
        
        # Convert to TorchScript and benchmark
        print("\n" + "-"*80)
        print("Converting to TorchScript...")
        print("-"*80)
        
        model.eval()
        with torch.no_grad():
            scripted_model = torch.jit.trace(model.cpu(), dummy_input)
        
        print("✓ TorchScript conversion successful")
        
        # Save TorchScript
        scripted_path = model_path.parent / f"{model_path.stem}_scripted.pt"
        torch.jit.save(scripted_model, str(scripted_path))
        print(f"✓ Saved: {scripted_path}")
        
        # Benchmark TorchScript
        torchscript_results = benchmark_torchscript(scripted_model, dummy_input, device, args.num_runs)
        all_results.append(torchscript_results)
    
    # Benchmark ONNX
    if args.onnx:
        onnx_path = Path(args.onnx)
        
        if not onnx_path.exists():
            print(f"❌ ONNX model not found: {onnx_path}")
            return
        
        print(f"\n📂 Loading ONNX model: {onnx_path.name}")
        
        onnx_results = benchmark_onnx(onnx_path, device, args.num_runs)
        if onnx_results:
            all_results.append(onnx_results)
    
    # Summary
    print("\n" + "="*80)
    print("BENCHMARK SUMMARY")
    print("="*80)
    
    print(f"\n{'Backend':<20} {'Device':<10} {'Latency (ms)':<15} {'FPS':<10}")
    print("-"*80)
    
    for result in all_results:
        backend = result['backend']
        device = result['device']
        latency = result['avg_latency_ms']
        fps = result['fps']
        
        print(f"{backend:<20} {device:<10} {latency:<15.2f} {fps:<10.1f}")
    
    # Check if meets real-time target (25 FPS = 40ms latency)
    print("\n" + "="*80)
    print("REAL-TIME TARGET CHECK (≥25 FPS, <40ms latency)")
    print("="*80)
    
    for result in all_results:
        backend = result['backend']
        latency = result['avg_latency_ms']
        fps = result['fps']
        
        meets_target = fps >= 25 and latency < 40
        status = "✅ PASS" if meets_target else "❌ FAIL"
        
        print(f"{backend:<20} {status} (FPS: {fps:.1f}, Latency: {latency:.2f}ms)")
    
    # Save results
    output_dir = PATHS.OUTPUTS / 'benchmarks'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_file = output_dir / 'inference_benchmark.json'
    with open(results_file, 'w') as f:
        json.dump({
            'config': {
                'device': device,
                'batch_size': args.batch_size,
                'num_runs': args.num_runs,
                'model': str(args.model) if args.model else None,
                'onnx': str(args.onnx) if args.onnx else None
            },
            'results': all_results
        }, f, indent=2)
    
    print(f"\n✓ Results saved: {results_file}")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
