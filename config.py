"""
Centralized Configuration for Drowsiness Detection Project
Dynamic path resolution - works on any machine
"""

import os
from pathlib import Path


class ProjectPaths:
    """
    Automatically resolves all project paths relative to project root.
    No hardcoded paths - works on any machine!
    """
    
    def __init__(self):
        # Project root: parent directory of this config file
        self.ROOT = Path(__file__).parent.resolve()
        
        # === Data Directories ===
        self.DATA_ROOT = self.ROOT / "data"
        self.DATASET_ROOT = self.ROOT / "dataset"
        
        # Train/Val/Test splits
        self.TRAIN_DIR = self.DATA_ROOT / "train"
        self.VAL_DIR = self.DATA_ROOT / "val"
        self.TEST_DIR = self.DATA_ROOT / "test"
        
        # === Model Directories ===
        self.BASELINE_MODELS = self.ROOT / "baseline_models"
        self.FUSION_MODELS = self.ROOT / "Fusion_Experiment_01"
        
        # === Output Directories ===
        self.OUTPUTS = self.ROOT / "outputs"
        self.CHECKPOINTS = self.OUTPUTS / "checkpoints"
        self.RESULTS = self.OUTPUTS / "results"
        self.LOGS = self.OUTPUTS / "logs"
        self.ANALYSIS = self.OUTPUTS / "analysis"
        
        # === Documentation ===
        self.DOCS = self.ROOT / "docs"
        
    def create_directories(self):
        """Create all necessary output directories"""
        dirs_to_create = [
            self.OUTPUTS,
            self.CHECKPOINTS,
            self.RESULTS,
            self.LOGS,
            self.ANALYSIS,
            self.DOCS
        ]
        
        for directory in dirs_to_create:
            directory.mkdir(parents=True, exist_ok=True)
            
        print(f"✓ Created output directories in: {self.OUTPUTS}")
        
    def get_baseline_model_path(self, model_name="best_model.pt"):
        """Get path to baseline model, with fallback"""
        primary = self.BASELINE_MODELS / model_name
        if primary.exists():
            return primary
            
        # Try alternative names
        alternatives = [
            "model_rgb_ir_baseline.pt",
            "best_model_20251107_180839.pth",
            "final_model.pth"
        ]
        
        for alt in alternatives:
            alt_path = self.BASELINE_MODELS / alt
            if alt_path.exists():
                print(f"✓ Using baseline model: {alt_path.name}")
                return alt_path
                
        raise FileNotFoundError(
            f"No baseline model found in {self.BASELINE_MODELS}. "
            f"Please train baseline model first using train_baseline_model.py"
        )
    
    def __repr__(self):
        return f"ProjectPaths(root='{self.ROOT}')"


class TrainingConfig:
    """Training hyperparameters - Stage 1 Baseline"""
    
    # Model
    model_name = "mobilenet_v3_small"
    num_classes = 1  # Binary classification
    freeze_backbone = True
    pretrained = True
    
    # Training
    batch_size = 32
    num_epochs = 50
    learning_rate = 1e-3
    weight_decay = 5e-4
    
    # OneCycleLR
    max_lr = 2e-3
    warmup_epochs = 5
    div_factor = 25.0
    final_div_factor = 1e4
    
    # Data splits
    train_ratio = 0.70
    val_ratio = 0.15
    test_ratio = 0.15
    
    # Augmentation
    image_size = 224
    random_flip = True
    random_rotation = 5
    color_jitter = True
    
    # Regularization
    dropout = 0.3
    label_smoothing = 0.0
    
    # Mixed Precision
    use_amp = True
    
    # Gradient Clipping
    grad_clip = 1.0
    
    # Early Stopping
    patience = 8
    min_delta = 0.001
    
    # Hardware
    num_workers = 4
    pin_memory = True
    
    # Logging
    print_freq = 50
    save_freq = 5


class FusionConfig:
    """Training hyperparameters - Stage 2 Fusion"""
    
    # Model Architecture
    freeze_rgb = True
    use_temporal = False
    num_frames = 3
    temporal_method = 'conv'  # 'conv' or 'lstm'
    use_spatial_attention = False
    
    # Fusion
    fusion_type = 'cross_attention'  # 'cross_attention', 'concat', 'add'
    num_attention_heads = 4
    fusion_dropout = 0.1
    
    # Training (reduced LR for stability)
    batch_size = 32
    num_epochs = 40
    learning_rate = 1e-3
    weight_decay = 5e-4
    
    # OneCycleLR
    max_lr = 1e-3  # Lower than baseline to prevent NaN
    warmup_epochs = 5
    div_factor = 25.0
    final_div_factor = 1e4
    
    # Regularization
    dropout = 0.3
    grad_clip = 1.0
    
    # Mixed Precision
    use_amp = True
    skip_nan_updates = True
    
    # Early Stopping
    patience = 6  # More aggressive
    min_delta = 0.001
    
    # Hardware
    num_workers = 4
    
    # Logging
    print_freq = 50
    
    # Debugging
    detect_anomaly = False


class DatasetConfig:
    """Dataset organization parameters"""
    
    # Source datasets
    sources = ['CEW', 'D3SSubjectData', 'dataset_B_Eye_Images', 'train_data']
    
    # Class names
    alert_class = 'alert'
    drowsy_class = 'drowsy'
    
    # Balance
    target_balance = 0.5  # 50-50 split
    
    # Augmentation techniques for balancing
    augmentation_methods = [
        'horizontal_flip',
        'brightness',
        'rotation',
        'zoom',
        'contrast',
        'gaussian_blur',
        'noise',
        'gamma'
    ]
    
    # Image formats
    valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    
    # Duplicate detection
    hash_algorithm = 'md5'
    remove_duplicates = True


# === Global Instances ===
PATHS = ProjectPaths()
TRAIN_CFG = TrainingConfig()
FUSION_CFG = FusionConfig()
DATA_CFG = DatasetConfig()


def setup_project():
    """
    Initialize project structure.
    Call this at the start of any script.
    """
    print("=" * 70)
    print("Drowsiness Detection Project - Setup")
    print("=" * 70)
    print(f"\n📁 Project Root: {PATHS.ROOT}")
    print(f"📊 Data Directory: {PATHS.DATA_ROOT}")
    print(f"🤖 Models Directory: {PATHS.BASELINE_MODELS}")
    print(f"📈 Outputs Directory: {PATHS.OUTPUTS}")
    
    # Create output directories
    PATHS.create_directories()
    
    # Verify data exists
    if not PATHS.DATA_ROOT.exists():
        print(f"\n⚠ Warning: Data directory not found at {PATHS.DATA_ROOT}")
        print("   Please run data preparation scripts first:")
        print("   1. python data_setup/reorganize_dataset.py")
        print("   2. python data_setup/balance_dataset.py")
    else:
        print(f"✓ Data directory found: {PATHS.DATA_ROOT}")
    
    print("\n" + "=" * 70)
    
    return PATHS


if __name__ == "__main__":
    # Test configuration
    paths = setup_project()
    
    print("\n[Configuration Summary]")
    print("-" * 70)
    print(f"Training Config: batch_size={TRAIN_CFG.batch_size}, epochs={TRAIN_CFG.num_epochs}")
    print(f"Fusion Config: batch_size={FUSION_CFG.batch_size}, epochs={FUSION_CFG.num_epochs}")
    print(f"Dataset Config: balance={DATA_CFG.target_balance}, sources={len(DATA_CFG.sources)}")
    print("-" * 70)
    
    try:
        baseline_path = paths.get_baseline_model_path()
        print(f"\n✓ Baseline model found: {baseline_path}")
    except FileNotFoundError as e:
        print(f"\n⚠ {e}")
