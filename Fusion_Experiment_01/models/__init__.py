"""
Stage 2 Fusion Model Components
Cross-Attention Fusion Block for explicit multimodal learning
"""

from .fusion_modules import CrossAttentionFusion, TemporalAggregation, SpatialAttention
from .dual_stream_model import DualStreamFusionModel, create_fusion_model
from .paired_dataset import PairedModalityDataset, create_fusion_dataloaders

__all__ = [
    'CrossAttentionFusion',
    'TemporalAggregation',
    'SpatialAttention',
    'DualStreamFusionModel',
    'create_fusion_model',
    'PairedModalityDataset',
    'create_fusion_dataloaders'
]
