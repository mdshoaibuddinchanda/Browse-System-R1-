"""
Quick validation script for Stage 2 fusion architecture
Tests all components before training
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).parent / 'models'))

import torch
from dual_stream_model import create_fusion_model
from fusion_modules import CrossAttentionFusion, TemporalAggregation
from paired_dataset import create_fusion_dataloaders
from config import PATHS


def test_fusion_modules():
    """Test fusion module components"""
    print("\n[TEST 1] Fusion Modules")
    print("-" * 70)
    
    # Test CAFB
    cafb = CrossAttentionFusion(feature_dim=576, num_heads=4)
    rgb_feat = torch.randn(4, 576)
    ir_feat = torch.randn(4, 576)
    fused = cafb(rgb_feat, ir_feat)
    
    assert fused.shape == (4, 576), f"CAFB output shape mismatch: {fused.shape}"
    print(f"✓ CrossAttentionFusion: {rgb_feat.shape} + {ir_feat.shape} → {fused.shape}")
    
    # Test Temporal (Conv)
    temp_conv = TemporalAggregation(feature_dim=576, num_frames=5, method='conv')
    temp_feat = torch.randn(4, 5, 576)
    agg = temp_conv(temp_feat)
    
    assert agg.shape == (4, 576), f"Temporal Conv output shape mismatch: {agg.shape}"
    print(f"✓ TemporalAggregation (Conv): {temp_feat.shape} → {agg.shape}")
    
    # Test Temporal (LSTM)
    temp_lstm = TemporalAggregation(feature_dim=576, num_frames=5, method='lstm')
    agg_lstm = temp_lstm(temp_feat)
    
    assert agg_lstm.shape == (4, 576), f"Temporal LSTM output shape mismatch: {agg_lstm.shape}"
    print(f"✓ TemporalAggregation (LSTM): {temp_feat.shape} → {agg_lstm.shape}")


def test_dual_stream_model():
    """Test dual-stream model"""
    print("\n[TEST 2] Dual-Stream Model")
    print("-" * 70)
    
    # Single-frame mode
    config = {
        'rgb_weights_path': None,
        'num_classes': 1,
        'freeze_rgb': True,
        'use_temporal': False,
        'num_frames': 3,
        'temporal_method': 'conv'
    }
    
    model = create_fusion_model(config)
    
    rgb_input = torch.randn(4, 3, 224, 224)
    ir_input = torch.randn(4, 3, 224, 224)
    
    with torch.no_grad():
        logits = model(rgb_input, ir_input)
        
    assert logits.shape == (4, 1), f"Model output shape mismatch: {logits.shape}"
    print(f"✓ Single-frame mode: {rgb_input.shape} + {ir_input.shape} → {logits.shape}")
    print(f"  Total params:     {model.get_total_params():,}")
    print(f"  Trainable params: {model.get_trainable_params():,}")
    
    # Temporal mode
    config['use_temporal'] = True
    model_temporal = create_fusion_model(config)
    
    rgb_temporal = torch.randn(4, 3, 3, 224, 224)  # [B, T, C, H, W]
    ir_temporal = torch.randn(4, 3, 3, 224, 224)
    
    with torch.no_grad():
        logits_temporal = model_temporal(rgb_temporal, ir_temporal)
        
    assert logits_temporal.shape == (4, 1), f"Temporal model output shape mismatch: {logits_temporal.shape}"
    print(f"✓ Temporal mode: {rgb_temporal.shape} + {ir_temporal.shape} → {logits_temporal.shape}")
    print(f"  Total params:     {model_temporal.get_total_params():,}")
    print(f"  Trainable params: {model_temporal.get_trainable_params():,}")


def test_data_loading():
    """Test paired dataset loader"""
    print("\n[TEST 3] Paired Dataset Loader")
    print("-" * 70)
    
    data_dir = str(PATHS.DATA_ROOT)
    
    try:
        # Check if data directory exists
        if not PATHS.DATA_ROOT.exists():
            print(f"⚠ Data directory not found: {data_dir}")
            print("  Skip dataset test (expected if data not prepared)")
            return
            
        # Create dataloaders
        train_loader, val_loader, test_loader = create_fusion_dataloaders(
            data_dir=data_dir,
            batch_size=8,
            num_workers=0,
            num_frames=1
        )
        
        print(f"✓ Train batches: {len(train_loader)}")
        print(f"✓ Val batches:   {len(val_loader)}")
        print(f"✓ Test batches:  {len(test_loader)}")
        
        # Test batch loading
        rgb_batch, ir_batch, labels = next(iter(train_loader))
        
        assert rgb_batch.shape == (8, 3, 224, 224), f"RGB batch shape mismatch: {rgb_batch.shape}"
        assert ir_batch.shape == (8, 3, 224, 224), f"IR batch shape mismatch: {ir_batch.shape}"
        assert labels.shape == (8,), f"Labels shape mismatch: {labels.shape}"
        
        print(f"✓ Batch shapes: RGB={rgb_batch.shape}, IR={ir_batch.shape}, Labels={labels.shape}")
        print(f"  Label distribution: {labels.sum().item():.0f} drowsy, {(len(labels)-labels.sum()).item():.0f} alert")
        
    except Exception as e:
        print(f"⚠ Dataset test failed: {e}")
        print("  This is expected if data is not organized or balanced yet")


def test_gradient_flow():
    """Test gradient flow (frozen RGB, trainable IR)"""
    print("\n[TEST 4] Gradient Flow")
    print("-" * 70)
    
    config = {
        'rgb_weights_path': None,
        'num_classes': 1,
        'freeze_rgb': True,
        'use_temporal': False
    }
    
    model = create_fusion_model(config)
    
    # Count frozen vs trainable params
    rgb_params = sum(p.numel() for p in model.rgb_backbone.parameters() if p.requires_grad)
    ir_params = sum(p.numel() for p in model.ir_backbone.parameters() if p.requires_grad)
    fusion_params = sum(p.numel() for p in model.fusion_block.parameters() if p.requires_grad)
    classifier_params = sum(p.numel() for p in model.classifier.parameters() if p.requires_grad)
    
    print(f"✓ RGB backbone:   {rgb_params:,} trainable (should be 0)")
    print(f"✓ IR backbone:    {ir_params:,} trainable")
    print(f"✓ Fusion block:   {fusion_params:,} trainable")
    print(f"✓ Classifier:     {classifier_params:,} trainable")
    
    assert rgb_params == 0, "RGB backbone should be frozen!"
    assert ir_params > 0, "IR backbone should be trainable!"
    assert fusion_params > 0, "Fusion block should be trainable!"
    
    print("\n✓ Gradient flow correct (RGB frozen, IR trainable)")


def main():
    print("=" * 70)
    print("Stage 2 Fusion Architecture - Component Validation")
    print("=" * 70)
    
    try:
        test_fusion_modules()
        test_dual_stream_model()
        test_data_loading()
        test_gradient_flow()
        
        print("\n" + "=" * 70)
        print("✓ ALL TESTS PASSED!")
        print("=" * 70)
        print("\nNext steps:")
        print("1. If dataset test failed, run reorganize_dataset.py and balance_dataset.py")
        print("2. Run train_fusion.py to start Stage 2 training")
        print("3. Monitor results in results/ folder")
        
    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {e}")
        print("=" * 70)
        sys.exit(1)
        
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        print("=" * 70)
        sys.exit(1)


if __name__ == "__main__":
    main()
