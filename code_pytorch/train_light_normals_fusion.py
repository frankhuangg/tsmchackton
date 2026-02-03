"""
Training script for Light Direction Estimation (PyTorch)
Equivalent to train_light_normals_fusion.py but using PyTorch and ResNet
"""
import os
# 關閉 TensorFlow oneDNN 警告
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LinearLR, SequentialLR
from torch.utils.tensorboard import SummaryWriter
import argparse
import time
from pathlib import Path
import numpy as np

from models.fusion_network_resnet import FusionNetworkResNet, get_fusion_network_resnet
from models.light_network_resnet import LightNetworkResNet, get_light_network_resnet
from models.fusion_network_inception import FusionNetworkInception, get_fusion_network_inception
from models.fusion_network_dsine import FusionNetworkDSINE, get_fusion_network_dsine
from models.light_network_simple import LightNetworkSimple, get_light_network_simple
from DataLoader import create_data_loaders

# Fusion model types
FUSION_MODELS = (FusionNetworkResNet, FusionNetworkInception, FusionNetworkDSINE)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Training script for 3D outdoor light direction estimation"
    )
    
    parser.add_argument("-d", "--dataset_folder", type=str, required=True,
                       help="Base dataset folder (must contain train, test, val folders or will auto-split)")
    parser.add_argument("-m", "--model_dir", type=str, required=True,
                       help="Path where models will be saved")
    parser.add_argument("-b", "--batch_size", type=int, default=32,
                       help="Batch size for training (5090建议32-64)")
    parser.add_argument("-e", "--epochs", type=int, default=10,
                       help="Number of training epochs")
    parser.add_argument("-lr", "--learning_rate", type=float, default=1e-3,
                       help="Learning rate (Keras Adam default: 0.001)")
    parser.add_argument("-p", "--pretrained_weights", type=str, default=None,
                       help="Path to pretrained weights file (.pth)")
    parser.add_argument("-w", "--workers", type=int, default=4,
                       help="Number of data loading workers (5090建议4-8)")
    parser.add_argument("-s", "--dataset_source", type=str, default="SynthStreet",
                       choices=["SynthOutdoor", "VIDIT", "SynthStreet"],
                       help="Dataset source")
    parser.add_argument("--fusion", action="store_true",
                       help="Use fusion network (normals + light), otherwise light only")
    parser.add_argument("--architecture", type=str, default="inception",
                       choices=["inception", "resnet", "dsine"],
                       help="Network architecture: inception (original TF), resnet (pretrained ImageNet), or dsine (DSINE normals + custom light)")
    parser.add_argument("--dsine_checkpoint", type=str, default="pretrained/dsine/dsine.pt",
                       help="Path to DSINE checkpoint (for --architecture dsine)")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use (cuda or cpu)")
    
    return parser.parse_args()


def rgb_to_hsv_v_channel(rgb):
    """
    Convert RGB to HSV and extract V (Value/Brightness) channel
    This matches the original TensorFlow implementation
    
    Args:
        rgb: RGB image (batch, 3, H, W) in range [0, 1]
        
    Returns:
        v: Value/Brightness channel (batch, 1, H, W)
    """
    r = rgb[:, 0, :, :]
    g = rgb[:, 1, :, :]
    b = rgb[:, 2, :, :]
    
    # V channel is the maximum of R, G, B
    v = torch.max(torch.stack([r, g, b], dim=0), dim=0)[0]
    v = v.unsqueeze(1)  # (batch, 1, H, W)
    
    return v


class FusionLoss(nn.Module):
    """
    Loss function matching original TensorFlow implementation
    
    Original TF code:
        losses = {'L': 'mean_absolute_error', 'L_img': 'mean_squared_error'}
        lossWeights = {'L': 1.0, 'L_img': 1.0}
    
    Where:
        - L: Light direction vector (batch, 3)
        - L_img: Luminance/Brightness image (batch, 1, H, W)
    """
    
    def __init__(self, weight_light=1.0, weight_luminance=1.0):
        super(FusionLoss, self).__init__()
        self.weight_light = weight_light
        self.weight_luminance = weight_luminance
        
    def forward(self, outputs, targets, gt_luminance):
        """
        Args:
            outputs: Dictionary with 'light' and 'luminance' keys
            targets: Ground truth light direction (batch, 3)
            gt_luminance: Ground truth luminance from HSV V channel (batch, 1, H, W)
            
        Returns:
            total_loss, light_loss (MAE), luminance_loss (MSE)
        """
        pred_light = outputs['light']
        pred_luminance = outputs['luminance']
        gt_light = targets
        
        # Light direction loss: MAE (Mean Absolute Error)
        light_loss = torch.mean(torch.abs(pred_light - gt_light))
        
        # Luminance loss: MSE (Mean Squared Error)
        # Use ground truth luminance from DataLoader (already extracted from HSV V channel)
        luminance_loss = torch.mean((pred_luminance - gt_luminance) ** 2)
        
        # Combined loss with weights
        total_loss = self.weight_light * light_loss + self.weight_luminance * luminance_loss
        
        return total_loss, light_loss, luminance_loss


class LightDirectionLoss(nn.Module):
    """
    Simplified loss for light-only training (no fusion)
    Combines angular error and MSE
    """
    
    def __init__(self, angular_weight=1.0, mse_weight=1.0):
        super(LightDirectionLoss, self).__init__()
        self.angular_weight = angular_weight
        self.mse_weight = mse_weight
        self.mse = nn.MSELoss()
        
    def forward(self, pred, target):
        """
        Args:
            pred: Predicted light direction (batch, 3)
            target: Ground truth light direction (batch, 3)
            
        Returns:
            Combined loss
        """
        # Angular error (cosine similarity)
        # cos(θ) = pred·target / (||pred|| ||target||)
        cos_sim = torch.sum(pred * target, dim=1)
        # Angular loss: 1 - cos(θ) (0 when parallel, 2 when opposite)
        angular_loss = 1.0 - cos_sim
        angular_loss = angular_loss.mean()
        
        # MSE loss
        mse_loss = self.mse(pred, target)
        
        # Combined loss
        total_loss = self.angular_weight * angular_loss + self.mse_weight * mse_loss
        
        return total_loss, angular_loss, mse_loss


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, use_fusion=False):
    """Train for one epoch"""
    model.train()
    
    total_loss = 0.0
    total_l1 = 0.0
    total_l2 = 0.0
    
    for batch_idx, batch in enumerate(train_loader):
        images = batch['image'].to(device)
        targets = batch['light'].to(device)
        gt_luminance = batch['luminance'].to(device)  # Ground truth luminance from HSV V channel
        
        # Forward pass
        optimizer.zero_grad()
        
        if isinstance(model, FUSION_MODELS):
            # Fusion model returns dict with 'light', 'normals', 'luminance'
            outputs = model(images)
            
            # Use Fusion loss
            if isinstance(criterion, FusionLoss):
                loss, l1_loss, l2_loss = criterion(outputs, targets, gt_luminance)
            else:
                # Fallback to simple loss (shouldn't happen)
                predictions = outputs['light']
                loss, l1_loss, l2_loss = criterion(predictions, targets)
        else:
            # Light-only model
            predictions = model(images)
            loss, l1_loss, l2_loss = criterion(predictions, targets)
            
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Accumulate metrics
        total_loss += loss.item()
        total_l1 += l1_loss.item()
        total_l2 += l2_loss.item()
        
        # 优化: 减少print频率，避免频繁CPU-GPU同步
        if batch_idx % 50 == 0:
            print(f"Epoch {epoch} [{batch_idx}/{len(train_loader)}] "
                  f"Loss: {loss.item():.4f} "
                  f"L1: {l1_loss.item():.4f} "
                  f"L2: {l2_loss.item():.4f}")
    
    n_batches = len(train_loader)
    return total_loss / n_batches, total_l1 / n_batches, total_l2 / n_batches

def validate(model, val_loader, criterion, device, use_fusion=False):
    """Validation - computes loss, angular error, and prepares for AUC"""
    model.eval()
    
    total_loss = 0.0
    total_l1 = 0.0
    total_l2 = 0.0
    all_angular_errors = []
    
    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            targets = batch['light'].to(device)
            gt_luminance = batch['luminance'].to(device)
            
            # Forward pass
            if isinstance(model, FUSION_MODELS):
                outputs = model(images)
                predictions = outputs['light']
                
                # Use Fusion loss for fusion model
                if isinstance(criterion, FusionLoss):
                    loss, l1_loss, l2_loss = criterion(outputs, targets, gt_luminance)
                else:
                    loss, l1_loss, l2_loss = criterion(predictions, targets)
            else:
                predictions = model(images)
                loss, l1_loss, l2_loss = criterion(predictions, targets)
            
            # Calculate angular error in degrees
            # cos(θ) = dot(pred, gt) where both are unit vectors
            cos_similarity = torch.sum(predictions * targets, dim=1).clamp(-1.0, 1.0)
            angular_errors = torch.acos(cos_similarity) * 180.0 / np.pi
            all_angular_errors.extend(angular_errors.cpu().numpy())
            
            total_loss += loss.item()
            total_l1 += l1_loss.item()
            total_l2 += l2_loss.item()
    
    n_batches = len(val_loader)
    avg_loss = total_loss / n_batches
    avg_l1 = total_l1 / n_batches
    avg_l2 = total_l2 / n_batches
    
    # Calculate mean and median angular error
    angular_errors_array = np.array(all_angular_errors)
    mean_angular_error = np.mean(angular_errors_array)
    median_angular_error = np.median(angular_errors_array)
    
    # Calculate AUC according to paper formula:
    # AUC = (1 / (|T| * 180)) * sum_{x=0}^{180} F(x)
    # where F(x) = |{i ∈ T | α_i ≤ x}|
    total_samples = len(angular_errors_array)
    cumulative_sum = 0
    for x in range(181):  # x ∈ {0, 1, ..., 180}
        F_x = np.sum(angular_errors_array <= x)  # Count of samples with error ≤ x
        cumulative_sum += F_x
    
    auc = cumulative_sum / (total_samples * 180.0)  # Normalize to [0, 1]
    
    # Also compute percentages at specific thresholds for reference
    thresholds = [5, 10, 15, 20, 25, 30]
    threshold_percentages = {}
    for thresh in thresholds:
        threshold_percentages[f'within_{thresh}deg'] = np.mean(angular_errors_array <= thresh) * 100
    
    return {
        'loss': avg_loss,
        'l1': avg_l1,
        'l2': avg_l2,
        'mean_angular_error': mean_angular_error,
        'median_angular_error': median_angular_error,
        'auc': auc,  # Paper's official AUC metric (40% weight)
        'threshold_percentages': threshold_percentages
    }


def main():
    args = parse_args()
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create model directory
    os.makedirs(args.model_dir, exist_ok=True)
    
    # Create data loaders
    print("Creating data loaders...")
    data_loaders = create_data_loaders(
        args.dataset_folder,
        batch_size=args.batch_size,
        num_workers=args.workers,
        img_size=(256, 144),
        dataset_source=args.dataset_source
    )
    
    # Create model
    print("Creating model...")
    if args.fusion:
        if args.architecture == "inception":
            print("Using Fusion Network - Inception (Original TF Architecture)")
            model = get_fusion_network_inception()
        elif args.architecture == "dsine":
            print("Using Fusion Network - DSINE Normals + Custom Light Network")
            print(f"DSINE checkpoint: {args.dsine_checkpoint}")
            model = get_fusion_network_dsine(args.dsine_checkpoint, device=device)
        else:
            print("Using Fusion Network - ResNet18 (ImageNet Pretrained)")
            model = get_fusion_network_resnet(pretrained=True)
    else:
        if args.architecture == "inception":
            print("Using Light Network - Simple CNN (Original TF)")
            model = get_light_network_simple()
        else:
            print("Using Light Network - ResNet18 (ImageNet Pretrained)")
            model = get_light_network_resnet(input_channels=3, pretrained=True)
    
    model = model.to(device)
    
    # Load pretrained weights if provided
    if args.pretrained_weights and os.path.exists(args.pretrained_weights):
        print(f"Loading pretrained weights from {args.pretrained_weights}")
        checkpoint = torch.load(args.pretrained_weights, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    
    # Loss function
    if args.fusion:
        # 使用 L1 + L2 loss，但初期降低 L2 权重
        # 策略：先让 L1 Loss 带模型学会正确方向，再让物理 Loss 微调
        # 原因：物理层有 ReLU，训练初期如果方向错误，梯度会被清零
        criterion = FusionLoss(weight_light=1.0, weight_luminance=1.0)
    else:
        # Use simple light direction loss
        criterion = LightDirectionLoss(angular_weight=1.0, mse_weight=1.0)
    
    # Optimizer
    # 對於 DSINE 模型，只優化 Light Network 和 Phong Layer
    if args.architecture == "dsine" and args.fusion:
        optimizer_params = model.get_trainable_parameters()
        print(f"DSINE mode: Only training Light Network + Phong Layer")
        trainable_params = sum(p.numel() for p in optimizer_params)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Trainable: {trainable_params:,} / Total: {total_params:,} ({trainable_params/total_params*100:.1f}%)")
    else:
        optimizer_params = model.parameters()
    
    optimizer = optim.Adam(optimizer_params, lr=args.learning_rate)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # TensorBoard writer
    writer = SummaryWriter(log_dir=os.path.join(args.model_dir, 'runs'))
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        print(f"{'='*50}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'='*50}")
        
        # Train
        train_loss, train_l1, train_l2 = train_one_epoch(
            model, data_loaders['train'], criterion, optimizer, device, epoch, use_fusion=args.fusion
        )
        
        # Validate
        val_metrics = validate(
            model, data_loaders['val'], criterion, device, use_fusion=args.fusion
        )
        
        # TensorBoard logging
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_metrics['loss'], epoch)
        writer.add_scalar('L1/train', train_l1, epoch)
        writer.add_scalar('L1/val', val_metrics['l1'], epoch)
        writer.add_scalar('L2/train', train_l2, epoch)
        writer.add_scalar('L2/val', val_metrics['l2'], epoch)
        writer.add_scalar('Angular_Error/mean', val_metrics['mean_angular_error'], epoch)
        writer.add_scalar('Angular_Error/median', val_metrics['median_angular_error'], epoch)
        writer.add_scalar('AUC/official', val_metrics['auc'], epoch)
        for name, pct in val_metrics['threshold_percentages'].items():
            writer.add_scalar(f'Threshold/{name}', pct, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        
        # Learning rate scheduling (use mean angular error as metric)
        scheduler.step(val_metrics['mean_angular_error'])
        
        # Print epoch summary
        print(f"\nEpoch {epoch} Summary:")
        print(f"Train - Loss: {train_loss:.4f}, L1: {train_l1:.4f}, L2: {train_l2:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f}, L1: {val_metrics['l1']:.4f}, L2: {val_metrics['l2']:.4f}")
        print(f"Val   - Mean Angular Error: {val_metrics['mean_angular_error']:.2f}°, Median: {val_metrics['median_angular_error']:.2f}°")
        print(f"Val   - AUC (official): {val_metrics['auc']:.4f}")
        print(f"Val   - Within 5°: {val_metrics['threshold_percentages']['within_5deg']:.1f}%, "
              f"10°: {val_metrics['threshold_percentages']['within_10deg']:.1f}%, "
              f"25°: {val_metrics['threshold_percentages']['within_25deg']:.1f}%")
        
        # Save best model (based on mean angular error)
        if val_metrics['mean_angular_error'] < best_val_loss:
            best_val_loss = val_metrics['mean_angular_error']
            checkpoint_path = os.path.join(args.model_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'mean_angular_error': val_metrics['mean_angular_error'],
                'val_metrics': val_metrics,
            }, checkpoint_path)
            print(f"Saved best model with Mean Angular Error: {val_metrics['mean_angular_error']:.2f}°")
        
    
    # Save final model
    final_path = os.path.join(args.model_dir, 'final_model.pth')
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_metrics': val_metrics,
    }, final_path)
    print(f"\nTraining completed! Final model saved to {final_path}")
    
    writer.close()


if __name__ == "__main__":
    main()
