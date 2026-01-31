"""
Optimized Training script for Light Direction Estimation (PyTorch)
Based on train_light_normals_fusion.py with performance optimizations

Optimizations:
1. Warmup + Cosine Annealing LR scheduler
2. AdamW optimizer with weight decay
3. Gradient clipping
4. Curriculum learning for loss weights
5. Data augmentation enabled
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.tensorboard import SummaryWriter
import argparse
import os
import time
from pathlib import Path
import numpy as np

from models.fusion_network_resnet import FusionNetworkResNet, get_fusion_network_resnet
from models.light_network_resnet import LightNetworkResNet, get_light_network_resnet
from models.fusion_network_inception import FusionNetworkInception, get_fusion_network_inception
from models.light_network_simple import LightNetworkSimple, get_light_network_simple
from DataLoader import create_data_loaders


def parse_args():
    parser = argparse.ArgumentParser(
        description="Optimized training script for 3D outdoor light direction estimation"
    )
    
    parser.add_argument("-d", "--dataset_folder", type=str, required=True,
                       help="Base dataset folder (must contain train, test, val folders or will auto-split)")
    parser.add_argument("-m", "--model_dir", type=str, required=True,
                       help="Path where models will be saved")
    parser.add_argument("-b", "--batch_size", type=int, default=32,
                       help="Batch size for training")
    parser.add_argument("-e", "--epochs", type=int, default=100,
                       help="Number of training epochs (default: 100)")
    parser.add_argument("-lr", "--learning_rate", type=float, default=5e-4,
                       help="Learning rate (default: 5e-4)")
    parser.add_argument("-p", "--pretrained_weights", type=str, default=None,
                       help="Path to pretrained weights file (.pth)")
    parser.add_argument("-w", "--workers", type=int, default=8,
                       help="Number of data loading workers")
    parser.add_argument("-s", "--dataset_source", type=str, default="SynthStreet",
                       choices=["SynthOutdoor", "VIDIT", "SynthStreet"],
                       help="Dataset source")
    parser.add_argument("--fusion", action="store_true",
                       help="Use fusion network (normals + light), otherwise light only")
    parser.add_argument("--architecture", type=str, default="inception",
                       choices=["inception", "resnet"],
                       help="Network architecture: inception (original TF) or resnet (pretrained ImageNet)")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use (cuda or cpu)")
    
    # Optimization parameters
    parser.add_argument("--weight_decay", type=float, default=1e-4,
                       help="Weight decay for AdamW optimizer")
    parser.add_argument("--grad_clip", type=float, default=1.0,
                       help="Gradient clipping max norm (0 to disable)")
    parser.add_argument("--warmup_epochs", type=int, default=5,
                       help="Number of warmup epochs")
    parser.add_argument("--curriculum", action="store_true",
                       help="Use curriculum learning for loss weights")
    parser.add_argument("--augmentation", action="store_true", default=True,
                       help="Enable data augmentation (default: True)")
    
    return parser.parse_args()


def get_curriculum_weights(epoch, total_epochs):
    """
    Curriculum learning: gradually increase physics loss weight
    
    Early training: focus on light direction (L1 loss)
    Later training: add physics constraint (luminance loss)
    """
    progress = epoch / total_epochs
    weight_light = 1.0
    # Start with 0.1, increase to 1.0 at 50% of training
    weight_luminance = min(1.0, 0.1 + 1.8 * progress)
    return weight_light, weight_luminance


class FusionLoss(nn.Module):
    """
    Loss function matching original TensorFlow implementation
    With support for curriculum learning
    """
    
    def __init__(self, weight_light=1.0, weight_luminance=1.0):
        super(FusionLoss, self).__init__()
        self.weight_light = weight_light
        self.weight_luminance = weight_luminance
        
    def set_weights(self, weight_light, weight_luminance):
        """Update loss weights (for curriculum learning)"""
        self.weight_light = weight_light
        self.weight_luminance = weight_luminance
        
    def forward(self, outputs, targets, gt_luminance):
        pred_light = outputs['light']
        pred_luminance = outputs['luminance']
        gt_light = targets
        
        # Light direction loss: MAE (Mean Absolute Error)
        light_loss = torch.mean(torch.abs(pred_light - gt_light))
        
        # Luminance loss: MSE (Mean Squared Error)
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
        # Angular error (cosine similarity)
        cos_sim = torch.sum(pred * target, dim=1)
        angular_loss = 1.0 - cos_sim
        angular_loss = angular_loss.mean()
        
        # MSE loss
        mse_loss = self.mse(pred, target)
        
        # Combined loss
        total_loss = self.angular_weight * angular_loss + self.mse_weight * mse_loss
        
        return total_loss, angular_loss, mse_loss


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, 
                   use_fusion=False, grad_clip=1.0):
    """Train for one epoch with gradient clipping"""
    model.train()
    
    total_loss = 0.0
    total_l1 = 0.0
    total_l2 = 0.0
    
    for batch_idx, batch in enumerate(train_loader):
        images = batch['image'].to(device)
        targets = batch['light'].to(device)
        gt_luminance = batch['luminance'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        
        if isinstance(model, (FusionNetworkResNet, FusionNetworkInception)):
            outputs = model(images)
            
            if isinstance(criterion, FusionLoss):
                loss, l1_loss, l2_loss = criterion(outputs, targets, gt_luminance)
            else:
                predictions = outputs['light']
                loss, l1_loss, l2_loss = criterion(predictions, targets)
        else:
            predictions = model(images)
            loss, l1_loss, l2_loss = criterion(predictions, targets)
            
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        
        optimizer.step()
        
        # Accumulate metrics
        total_loss += loss.item()
        total_l1 += l1_loss.item()
        total_l2 += l2_loss.item()
        
        if batch_idx % 50 == 0:
            print(f"Epoch {epoch} [{batch_idx}/{len(train_loader)}] "
                  f"Loss: {loss.item():.4f} "
                  f"L1: {l1_loss.item():.4f} "
                  f"L2: {l2_loss.item():.4f}")
    
    n_batches = len(train_loader)
    return total_loss / n_batches, total_l1 / n_batches, total_l2 / n_batches


def validate(model, val_loader, criterion, device, use_fusion=False):
    """Validation - computes loss, angular error, and AUC"""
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
            if isinstance(model, (FusionNetworkResNet, FusionNetworkInception)):
                outputs = model(images)
                predictions = outputs['light']
                
                if isinstance(criterion, FusionLoss):
                    loss, l1_loss, l2_loss = criterion(outputs, targets, gt_luminance)
                else:
                    loss, l1_loss, l2_loss = criterion(predictions, targets)
            else:
                predictions = model(images)
                loss, l1_loss, l2_loss = criterion(predictions, targets)
            
            # Calculate angular error in degrees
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
    
    # Calculate AUC
    total_samples = len(angular_errors_array)
    cumulative_sum = 0
    for x in range(181):
        F_x = np.sum(angular_errors_array <= x)
        cumulative_sum += F_x
    
    auc = cumulative_sum / (total_samples * 180.0)
    
    # Threshold percentages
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
        'auc': auc,
        'threshold_percentages': threshold_percentages
    }


def main():
    args = parse_args()
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"\n=== Optimization Settings ===")
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Weight Decay: {args.weight_decay}")
    print(f"Gradient Clipping: {args.grad_clip}")
    print(f"Warmup Epochs: {args.warmup_epochs}")
    print(f"Curriculum Learning: {args.curriculum}")
    print(f"Data Augmentation: {args.augmentation}")
    print(f"Epochs: {args.epochs}")
    print(f"=============================\n")
    
    # Create model directory
    os.makedirs(args.model_dir, exist_ok=True)
    
    # Create data loaders WITH augmentation
    print("Creating data loaders...")
    data_loaders = create_data_loaders(
        args.dataset_folder,
        batch_size=args.batch_size,
        num_workers=args.workers,
        img_size=(256, 144),
        dataset_source=args.dataset_source,
        apply_augmentation=args.augmentation  # Pass augmentation flag
    )
    
    # Create model
    print("Creating model...")
    if args.fusion:
        if args.architecture == "inception":
            print("Using Fusion Network - Inception (Original TF Architecture)")
            model = get_fusion_network_inception()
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
    
    # Loss function with curriculum learning support
    if args.fusion:
        criterion = FusionLoss(weight_light=1.0, weight_luminance=0.1 if args.curriculum else 1.0)
    else:
        criterion = LightDirectionLoss(angular_weight=1.0, mse_weight=1.0)
    
    # Optimizer: AdamW with weight decay
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999)
    )
    
    # Learning rate scheduler: Warmup + Cosine Annealing (平滑下降，不重啟)
    warmup_scheduler = LinearLR(
        optimizer, 
        start_factor=0.1, 
        end_factor=1.0,
        total_iters=args.warmup_epochs
    )
    # 使用 CosineAnnealingLR（不重啟），避免學習率跳回導致震盪
    cosine_scheduler = CosineAnnealingLR(
        optimizer, 
        T_max=args.epochs - args.warmup_epochs,  # warmup 後的剩餘 epochs
        eta_min=1e-6
    )
    scheduler = SequentialLR(
        optimizer, 
        schedulers=[warmup_scheduler, cosine_scheduler], 
        milestones=[args.warmup_epochs]
    )
    
    # TensorBoard writer
    writer = SummaryWriter(log_dir=os.path.join(args.model_dir, 'runs'))
    
    # Training loop
    best_angular_error = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        print(f"{'='*50}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'='*50}")
        
        # Update loss weights for curriculum learning
        if args.curriculum and args.fusion:
            w_light, w_lum = get_curriculum_weights(epoch, args.epochs)
            criterion.set_weights(w_light, w_lum)
            print(f"Curriculum weights: light={w_light:.2f}, luminance={w_lum:.2f}")
        
        # Train
        train_loss, train_l1, train_l2 = train_one_epoch(
            model, data_loaders['train'], criterion, optimizer, device, epoch, 
            use_fusion=args.fusion, grad_clip=args.grad_clip
        )
        
        # Update learning rate
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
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
        writer.add_scalar('LR', current_lr, epoch)
        
        # Print epoch summary
        print(f"\nEpoch {epoch} Summary:")
        print(f"Train - Loss: {train_loss:.4f}, L1: {train_l1:.4f}, L2: {train_l2:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f}, L1: {val_metrics['l1']:.4f}, L2: {val_metrics['l2']:.4f}")
        print(f"Val   - Mean Angular Error: {val_metrics['mean_angular_error']:.2f}°, Median: {val_metrics['median_angular_error']:.2f}°")
        print(f"Val   - AUC (official): {val_metrics['auc']:.4f}")
        print(f"Val   - Within 5°: {val_metrics['threshold_percentages']['within_5deg']:.1f}%, "
              f"10°: {val_metrics['threshold_percentages']['within_10deg']:.1f}%, "
              f"25°: {val_metrics['threshold_percentages']['within_25deg']:.1f}%")
        print(f"LR: {current_lr:.6f}")
        
        # Save best model (based on mean angular error)
        if val_metrics['mean_angular_error'] < best_angular_error:
            best_angular_error = val_metrics['mean_angular_error']
            checkpoint_path = os.path.join(args.model_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'mean_angular_error': val_metrics['mean_angular_error'],
                'val_metrics': val_metrics,
            }, checkpoint_path)
            print(f"✓ Saved best model with Mean Angular Error: {val_metrics['mean_angular_error']:.2f}°")
        
        # Save checkpoint every 10 epochs
        if epoch % 10 == 0:
            checkpoint_path = os.path.join(args.model_dir, f'checkpoint_epoch_{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_metrics': val_metrics,
            }, checkpoint_path)
    
    # Save final model
    final_path = os.path.join(args.model_dir, 'final_model.pth')
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_metrics': val_metrics,
    }, final_path)
    print(f"\n{'='*50}")
    print(f"Training completed!")
    print(f"Best Angular Error: {best_angular_error:.2f}°")
    print(f"Final model saved to {final_path}")
    print(f"{'='*50}")
    
    writer.close()


if __name__ == "__main__":
    main()
