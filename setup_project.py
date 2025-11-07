"""
Project Setup Script
===================
Initializes the DR1 Drowsiness Detection project.
Creates necessary directories and validates environment.

Usage:
    python setup_project.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from config import PATHS, setup_project, FUSION_CFG, DATA_CFG


def print_header(text: str):
    """Print section header"""
    print(f"\n{'=' * 70}")
    print(f"  {text}")
    print(f"{'=' * 70}\n")


def print_status(item: str, status: str, details: str = ""):
    """Print status line"""
    emoji = "✅" if status == "OK" else "⚠️" if status == "WARN" else "❌"
    print(f"{emoji} {item:<35} [{status:^6}]  {details}")


def check_python_version():
    """Check Python version"""
    print_header("Checking Python Environment")
    
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    
    if version.major >= 3 and version.minor >= 8:
        print_status("Python Version", "OK", version_str)
        return True
    else:
        print_status("Python Version", "FAIL", f"{version_str} (need 3.8+)")
        return False


def check_dependencies():
    """Check required packages"""
    print_header("Checking Dependencies")
    
    required = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'PIL': 'Pillow',
        'numpy': 'NumPy',
        'tqdm': 'TQDM',
    }
    
    all_ok = True
    for module, name in required.items():
        try:
            __import__(module)
            print_status(name, "OK", f"import {module}")
        except ImportError:
            print_status(name, "FAIL", f"pip install {module}")
            all_ok = False
    
    # Check CUDA
    try:
        import torch
        if torch.cuda.is_available():
            cuda_version = torch.version.cuda
            device_name = torch.cuda.get_device_name(0)
            print_status("CUDA Support", "OK", f"v{cuda_version} - {device_name}")
        else:
            print_status("CUDA Support", "WARN", "CPU only (slower training)")
    except Exception as e:
        print_status("CUDA Support", "WARN", str(e))
    
    return all_ok


def create_directories():
    """Create project directories"""
    print_header("Creating Directories")
    
    # Use config's setup_project which creates all needed dirs
    setup_project()
    
    # List of directories to verify
    dirs_to_check = [
        PATHS.OUTPUTS,
        PATHS.CHECKPOINTS,
        PATHS.RESULTS,
        PATHS.LOGS,
        PATHS.ANALYSIS,
    ]
    
    for dir_path in dirs_to_check:
        if dir_path.exists():
            rel_path = dir_path.relative_to(PATHS.ROOT)
            print_status(str(rel_path), "OK", "ready")
    
    return True


def check_dataset():
    """Check if dataset exists"""
    print_header("Checking Dataset")
    
    # Check data directory
    if PATHS.DATA_ROOT.exists():
        splits = ['train', 'val', 'test']
        all_exist = all((PATHS.DATA_ROOT / split).exists() for split in splits)
        
        if all_exist:
            # Count images
            total = 0
            for split in splits:
                for class_name in ['alert', 'drowsy']:
                    class_dir = PATHS.DATA_ROOT / split / class_name
                    if class_dir.exists():
                        count = len(list(class_dir.glob('*.jpg'))) + len(list(class_dir.glob('*.png')))
                        total += count
            
            print_status("Dataset Directory", "OK", f"{PATHS.DATA_ROOT.name}")
            print_status("Dataset Splits", "OK", f"train/val/test ({total:,} images)")
            return True
        else:
            print_status("Dataset Directory", "WARN", "missing splits")
    else:
        print_status("Dataset Directory", "WARN", "not found")
    
    print("\n  → Run: python data_setup/reorganize_dataset.py")
    print("  → Then: python data_setup/balance_dataset.py")
    return False


def check_baseline_model():
    """Check if baseline model exists"""
    print_header("Checking Baseline Model")
    
    try:
        model_path = PATHS.get_baseline_model_path()
        print_status("Baseline Model", "OK", model_path.name)
        print_status("Model Size", "OK", f"{model_path.stat().st_size / (1024**2):.1f} MB")
        return True
    except FileNotFoundError:
        print_status("Baseline Model", "WARN", "not found")
        print("\n  → Run: python train_baseline_model.py")
        return False


def print_config_summary():
    """Print configuration summary"""
    print_header("Configuration Summary")
    
    print(f"📁 Project Root:      {PATHS.ROOT}")
    print(f"📊 Data Directory:    {PATHS.DATA_ROOT.name}")
    print(f"💾 Model Directory:   {PATHS.BASELINE_MODELS.name}")
    print(f"📈 Output Directory:  {PATHS.OUTPUTS.name}")
    print()
    print(f"🔧 Training Config:")
    print(f"   • Batch Size:      {FUSION_CFG.batch_size}")
    print(f"   • Max LR:          {FUSION_CFG.max_lr}")
    print(f"   • Epochs:          {FUSION_CFG.num_epochs}")
    print(f"   • Mixed Precision: {FUSION_CFG.use_amp}")
    print(f"   • Gradient Clip:   {FUSION_CFG.grad_clip}")
    print(f"   • Early Stop:      {FUSION_CFG.patience} epochs")
    print()
    print(f"🧠 Model Config:")
    print(f"   • Freeze RGB:      {FUSION_CFG.freeze_rgb}")
    print(f"   • Attention Heads: {FUSION_CFG.num_attention_heads}")
    print(f"   • Fusion Type:     {FUSION_CFG.fusion_type}")
    print(f"   • Use Temporal:    {FUSION_CFG.use_temporal}")


def print_next_steps():
    """Print next steps"""
    print_header("Next Steps")
    
    print("🚀 Quick Start Guide:")
    print()
    print("1. Prepare Dataset (if not done):")
    print("   python data_setup/reorganize_dataset.py")
    print("   python data_setup/balance_dataset.py")
    print()
    print("2. Train Baseline Model (if not done):")
    print("   python train_baseline_model.py")
    print()
    print("3. Test Fusion Components:")
    print("   python Fusion_Experiment_01/test_components.py")
    print()
    print("4. Train Fusion Model:")
    print("   python Fusion_Experiment_01/train_fusion.py")
    print()
    print("5. Monitor Training:")
    print("   Check outputs/logs/ for TensorBoard logs")
    print("   Check outputs/checkpoints/ for saved models")
    print()
    print("📚 Documentation:")
    print("   • README.md - Full project guide")
    print("   • config.py - Edit hyperparameters")
    print("   • docs/     - Detailed documentation")


def main():
    """Main setup function"""
    print("\n" + "=" * 70)
    print("  🚀 DR1 Drowsiness Detection - Project Setup")
    print("=" * 70)
    
    # Run checks
    python_ok = check_python_version()
    if not python_ok:
        print("\n❌ Python version check failed. Please upgrade to Python 3.8+")
        return False
    
    deps_ok = check_dependencies()
    if not deps_ok:
        print("\n⚠️  Some dependencies missing. Install with:")
        print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124")
        print("   pip install tqdm pillow numpy pandas matplotlib seaborn scikit-learn")
        return False
    
    # Create directories
    create_directories()
    
    # Check dataset and baseline
    dataset_ok = check_dataset()
    baseline_ok = check_baseline_model()
    
    # Print summary
    print_config_summary()
    
    # Print next steps
    print_next_steps()
    
    # Final status
    print_header("Setup Complete")
    
    if dataset_ok and baseline_ok:
        print("✅ Everything ready! You can start training:")
        print("   python Fusion_Experiment_01/train_fusion.py")
    elif dataset_ok:
        print("⚠️  Dataset ready. Train baseline model first:")
        print("   python train_baseline_model.py")
    else:
        print("⚠️  Dataset not ready. Run data preparation:")
        print("   python data_setup/reorganize_dataset.py")
        print("   python data_setup/balance_dataset.py")
    
    print("\n" + "=" * 70 + "\n")
    return True


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ Setup failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
