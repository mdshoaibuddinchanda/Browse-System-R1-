"""
Knowledge Distillation Loss Functions
====================================
Combined loss for training student models with teacher guidance.

Loss = α × Hard Loss (CE) + (1-α) × Soft Loss (KL-Div with temperature)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class DistillationLoss(nn.Module):
    """
    Knowledge distillation loss combining hard and soft targets.
    
    Args:
        alpha: Weight for hard loss (1-alpha for soft loss)
        temperature: Temperature for softening predictions
        hard_loss_fn: Loss function for hard targets (default: BCEWithLogitsLoss)
    
    Formula:
        L = α × BCE(student_logits, true_labels) + 
            (1-α) × KLDiv(softmax(student/T), softmax(teacher/T)) × T²
    """
    
    def __init__(
        self,
        alpha: float = 0.7,
        temperature: float = 3.0,
        hard_loss_fn: nn.Module = None
    ):
        super().__init__()
        
        self.alpha = alpha
        self.temperature = temperature
        
        # Hard loss (student vs true labels)
        if hard_loss_fn is None:
            self.hard_loss_fn = nn.BCEWithLogitsLoss()
        else:
            self.hard_loss_fn = hard_loss_fn
        
        # Soft loss (student vs teacher)
        self.soft_loss_fn = nn.KLDivLoss(reduction='batchmean')
    
    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute distillation loss.
        
        Args:
            student_logits: Student model predictions [B, 1]
            teacher_logits: Teacher model predictions [B, 1]
            labels: True labels [B, 1]
        
        Returns:
            total_loss: Combined distillation loss
            loss_dict: Dictionary with loss components
        """
        
        # Hard loss (student predictions vs true labels)
        hard_loss = self.hard_loss_fn(student_logits, labels)
        
        # Soft loss (student vs teacher with temperature scaling)
        # Apply temperature scaling
        student_soft = F.log_softmax(
            torch.cat([student_logits, 1 - student_logits], dim=1) / self.temperature,
            dim=1
        )
        teacher_soft = F.softmax(
            torch.cat([teacher_logits, 1 - teacher_logits], dim=1) / self.temperature,
            dim=1
        )
        
        # KL divergence (scale by T² to maintain gradient magnitude)
        soft_loss = self.soft_loss_fn(student_soft, teacher_soft) * (self.temperature ** 2)
        
        # Combined loss
        total_loss = self.alpha * hard_loss + (1 - self.alpha) * soft_loss
        
        # Loss components for logging
        loss_dict = {
            'total': total_loss.item(),
            'hard': hard_loss.item(),
            'soft': soft_loss.item()
        }
        
        return total_loss, loss_dict


class DistillationLossWithFeatures(nn.Module):
    """
    Enhanced distillation loss with feature matching.
    
    Args:
        alpha: Weight for hard loss
        beta: Weight for feature loss
        temperature: Temperature for soft targets
        feature_loss_fn: Loss for feature matching (default: MSE)
    
    Formula:
        L = α × BCE(student, labels) + 
            β × MSE(student_features, teacher_features) +
            (1-α-β) × KLDiv(student/T, teacher/T) × T²
    """
    
    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.2,
        temperature: float = 3.0,
        feature_loss_fn: nn.Module = None
    ):
        super().__init__()
        
        self.alpha = alpha
        self.beta = beta
        self.gamma = 1 - alpha - beta  # Weight for soft loss
        self.temperature = temperature
        
        # Loss functions
        self.hard_loss_fn = nn.BCEWithLogitsLoss()
        self.soft_loss_fn = nn.KLDivLoss(reduction='batchmean')
        
        if feature_loss_fn is None:
            self.feature_loss_fn = nn.MSELoss()
        else:
            self.feature_loss_fn = feature_loss_fn
    
    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
        student_features: torch.Tensor = None,
        teacher_features: torch.Tensor = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute enhanced distillation loss.
        
        Args:
            student_logits: Student predictions [B, 1]
            teacher_logits: Teacher predictions [B, 1]
            labels: True labels [B, 1]
            student_features: Student intermediate features [B, D] (optional)
            teacher_features: Teacher intermediate features [B, D] (optional)
        
        Returns:
            total_loss: Combined loss
            loss_dict: Loss components
        """
        
        # Hard loss
        hard_loss = self.hard_loss_fn(student_logits, labels)
        
        # Soft loss (KL divergence with temperature)
        student_soft = F.log_softmax(
            torch.cat([student_logits, 1 - student_logits], dim=1) / self.temperature,
            dim=1
        )
        teacher_soft = F.softmax(
            torch.cat([teacher_logits, 1 - teacher_logits], dim=1) / self.temperature,
            dim=1
        )
        soft_loss = self.soft_loss_fn(student_soft, teacher_soft) * (self.temperature ** 2)
        
        # Feature loss (if features provided)
        if student_features is not None and teacher_features is not None:
            feature_loss = self.feature_loss_fn(student_features, teacher_features)
            total_loss = (
                self.alpha * hard_loss + 
                self.beta * feature_loss + 
                self.gamma * soft_loss
            )
            loss_dict = {
                'total': total_loss.item(),
                'hard': hard_loss.item(),
                'soft': soft_loss.item(),
                'feature': feature_loss.item()
            }
        else:
            # No feature matching
            total_loss = self.alpha * hard_loss + (1 - self.alpha) * soft_loss
            loss_dict = {
                'total': total_loss.item(),
                'hard': hard_loss.item(),
                'soft': soft_loss.item()
            }
        
        return total_loss, loss_dict


def get_distillation_loss(
    loss_type: str = 'standard',
    alpha: float = 0.7,
    temperature: float = 3.0,
    **kwargs
) -> nn.Module:
    """
    Factory function for distillation losses.
    
    Args:
        loss_type: Type of loss ('standard' or 'with_features')
        alpha: Weight for hard loss
        temperature: Temperature scaling
        **kwargs: Additional arguments
    
    Returns:
        Distillation loss module
    """
    
    if loss_type == 'standard':
        return DistillationLoss(alpha=alpha, temperature=temperature)
    elif loss_type == 'with_features':
        beta = kwargs.get('beta', 0.2)
        return DistillationLossWithFeatures(
            alpha=alpha,
            beta=beta,
            temperature=temperature
        )
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


if __name__ == "__main__":
    """Test distillation losses."""
    
    print("=" * 70)
    print("Testing Distillation Losses")
    print("=" * 70)
    
    # Create dummy data
    batch_size = 8
    student_logits = torch.randn(batch_size, 1)
    teacher_logits = torch.randn(batch_size, 1)
    labels = torch.randint(0, 2, (batch_size, 1)).float()
    
    # Test standard distillation loss
    print("\n[1] Standard Distillation Loss")
    print("-" * 70)
    
    for temp in [2.0, 3.0, 4.0, 5.0]:
        for alpha in [0.5, 0.6, 0.7]:
            loss_fn = DistillationLoss(alpha=alpha, temperature=temp)
            total_loss, loss_dict = loss_fn(student_logits, teacher_logits, labels)
            
            print(f"T={temp}, α={alpha}: Total={loss_dict['total']:.4f}, "
                  f"Hard={loss_dict['hard']:.4f}, Soft={loss_dict['soft']:.4f}")
    
    # Test with features
    print("\n[2] Distillation Loss with Features")
    print("-" * 70)
    
    student_features = torch.randn(batch_size, 256)
    teacher_features = torch.randn(batch_size, 256)
    
    loss_fn = DistillationLossWithFeatures(alpha=0.5, beta=0.2, temperature=3.0)
    total_loss, loss_dict = loss_fn(
        student_logits, teacher_logits, labels,
        student_features, teacher_features
    )
    
    print(f"Total:   {loss_dict['total']:.4f}")
    print(f"Hard:    {loss_dict['hard']:.4f}")
    print(f"Soft:    {loss_dict['soft']:.4f}")
    print(f"Feature: {loss_dict['feature']:.4f}")
    
    # Test factory function
    print("\n[3] Factory Function")
    print("-" * 70)
    
    loss_standard = get_distillation_loss('standard', alpha=0.7, temperature=3.0)
    loss_features = get_distillation_loss('with_features', alpha=0.5, temperature=3.0, beta=0.2)
    
    print(f"✓ Created standard loss: {type(loss_standard).__name__}")
    print(f"✓ Created feature loss:  {type(loss_features).__name__}")
    
    print("\n" + "=" * 70)
    print("All tests completed!")
    print("=" * 70)
