"""
Testing script for Light Direction Estimation (PyTorch)
Calculate AUC and generate predictions
"""
import torch
import torch.nn as nn
import argparse
import os
import csv
import numpy as np
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import auc

from models.fusion_network_resnet import FusionNetworkResNet, get_fusion_network_resnet
from models.fusion_network_inception import FusionNetworkInception, get_fusion_network_inception
from models.fusion_network_dsine import FusionNetworkDSINE
from models.fusion_network_swin import FusionNetworkSwin, get_fusion_network_swin
from models.light_network_resnet import LightNetworkResNet, get_light_network_resnet
from DataLoader import LightEstimationDataset
from torch.utils.data import DataLoader


def parse_args():
    parser = argparse.ArgumentParser(description="Testing script for light direction estimation")
    
    parser.add_argument("-d", "--dataset_folder", type=str, required=True,
                       help="Path to test dataset folder")
    parser.add_argument("-m", "--model_path", type=str, required=True,
                       help="Path to trained model (.pth)")
    parser.add_argument("-o", "--output_dir", type=str, required=True,
                       help="Directory to save results")
    parser.add_argument("-b", "--batch_size", type=int, default=8,
                       help="Batch size for testing")
    parser.add_argument("-w", "--workers", type=int, default=4,
                       help="Number of data loading workers")
    parser.add_argument("--fusion", action="store_true",
                       help="Use fusion network, otherwise light only")
    parser.add_argument("--architecture", type=str, default="inception",
                       choices=["inception", "resnet", "dsine", "swin"],
                       help="Network architecture (must match training)")
    parser.add_argument("--dsine_checkpoint", type=str, default=None,
                       help="Path to DSINE pretrained checkpoint (required for dsine architecture)")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use (cuda or cpu)")
    
    return parser.parse_args()


def compute_angular_error(pred, target):
    """
    Compute angular error in degrees
    
    Args:
        pred: Predicted light direction (N, 3)
        target: Ground truth light direction (N, 3)
        
    Returns:
        Angular error in degrees (N,)
    """
    # Ensure normalized
    pred_norm = pred / (np.linalg.norm(pred, axis=1, keepdims=True) + 1e-8)
    target_norm = target / (np.linalg.norm(target, axis=1, keepdims=True) + 1e-8)
    
    # Compute cosine similarity
    cos_sim = np.sum(pred_norm * target_norm, axis=1)
    
    # Clamp to [-1, 1] to avoid numerical errors
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    
    # Convert to degrees
    angular_error = np.arccos(cos_sim) * 180.0 / np.pi
    
    return angular_error


def compute_auc_curve(angular_errors, max_angle=180, num_points=100):
    """
    Compute AUC from angular errors
    
    Args:
        angular_errors: Array of angular errors in degrees
        max_angle: Maximum angle to consider
        num_points: Number of points for AUC calculation
        
    Returns:
        auc_score: AUC value
        thresholds: Angle thresholds used
        accuracies: Accuracy at each threshold
    """
    thresholds = np.linspace(0, max_angle, num_points)
    accuracies = []
    
    for threshold in thresholds:
        accuracy = np.mean(angular_errors <= threshold)
        accuracies.append(accuracy)
    
    # Compute AUC (normalized by max_angle to get value in [0, 1])
    auc_score = auc(thresholds, accuracies) / max_angle
    
    return auc_score, thresholds, np.array(accuracies)


def test_model(model, test_loader, device, output_dir):
    """
    Test the model and compute metrics
    
    Returns:
        results: Dictionary with predictions, targets, errors, etc.
    """
    model.eval()
    
    all_predictions = []
    all_targets = []
    all_filenames = []
    
    print("Running inference...")
    with torch.no_grad():
        for batch in tqdm(test_loader):
            images = batch['image'].to(device)
            targets = batch['light'].cpu().numpy()
            filenames = batch['filename']
            
            # Forward pass
            outputs = model(images)
            # Handle both fusion (dict output) and light-only (tensor output) models
            if isinstance(outputs, dict):
                predictions = outputs['light'].cpu().numpy()
            else:
                predictions = outputs.cpu().numpy()
            
            all_predictions.append(predictions)
            all_targets.append(targets)
            all_filenames.extend(filenames)
    
    # Concatenate all batches
    all_predictions = np.vstack(all_predictions)
    all_targets = np.vstack(all_targets)
    
    # Compute angular errors
    angular_errors = compute_angular_error(all_predictions, all_targets)
    
    # Compute AUC
    auc_score, thresholds, accuracies = compute_auc_curve(angular_errors)
    
    # Print statistics
    print(f"\n{'='*50}")
    print(f"Test Results:")
    print(f"{'='*50}")
    print(f"Number of samples: {len(angular_errors)}")
    print(f"Mean angular error: {np.mean(angular_errors):.2f}°")
    print(f"Median angular error: {np.median(angular_errors):.2f}°")
    print(f"Std angular error: {np.std(angular_errors):.2f}°")
    print(f"Min angular error: {np.min(angular_errors):.2f}°")
    print(f"Max angular error: {np.max(angular_errors):.2f}°")
    print(f"\nAUC Score: {auc_score:.4f}")
    print(f"{'='*50}")
    
    # Save results
    results = {
        'predictions': all_predictions,
        'targets': all_targets,
        'filenames': all_filenames,
        'angular_errors': angular_errors,
        'auc_score': auc_score,
        'thresholds': thresholds,
        'accuracies': accuracies
    }
    
    return results


def save_results(results, output_dir):
    """Save test results to files"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save predictions to CSV
    csv_path = os.path.join(output_dir, 'predictions.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'pred_Lx', 'pred_Ly', 'pred_Lz', 
                        'gt_Lx', 'gt_Ly', 'gt_Lz', 'angular_error'])
        
        for i, filename in enumerate(results['filenames']):
            pred = results['predictions'][i]
            target = results['targets'][i]
            error = results['angular_errors'][i]
            
            writer.writerow([
                filename,
                pred[0], pred[1], pred[2],
                target[0], target[1], target[2],
                error
            ])
    
    print(f"Predictions saved to {csv_path}")
    
    # Plot AUC curve
    plt.figure(figsize=(10, 6))
    plt.plot(results['thresholds'], results['accuracies'], linewidth=2)
    plt.xlabel('Angular Error Threshold (degrees)', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title(f'AUC Curve (AUC={results["auc_score"]:.4f})', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 180])
    plt.ylim([0, 1.05])
    
    auc_plot_path = os.path.join(output_dir, 'auc_curve.png')
    plt.savefig(auc_plot_path, dpi=150, bbox_inches='tight')
    print(f"AUC curve saved to {auc_plot_path}")
    
    # Plot error histogram
    plt.figure(figsize=(10, 6))
    plt.hist(results['angular_errors'], bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('Angular Error (degrees)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Angular Errors', fontsize=14)
    plt.grid(True, alpha=0.3, axis='y')
    
    hist_plot_path = os.path.join(output_dir, 'error_histogram.png')
    plt.savefig(hist_plot_path, dpi=150, bbox_inches='tight')
    print(f"Error histogram saved to {hist_plot_path}")
    
    # Save summary statistics
    stats_path = os.path.join(output_dir, 'summary_stats.txt')
    with open(stats_path, 'w') as f:
        f.write(f"Test Results Summary\n")
        f.write(f"{'='*50}\n")
        f.write(f"Number of samples: {len(results['angular_errors'])}\n")
        f.write(f"Mean angular error: {np.mean(results['angular_errors']):.2f}°\n")
        f.write(f"Median angular error: {np.median(results['angular_errors']):.2f}°\n")
        f.write(f"Std angular error: {np.std(results['angular_errors']):.2f}°\n")
        f.write(f"Min angular error: {np.min(results['angular_errors']):.2f}°\n")
        f.write(f"Max angular error: {np.max(results['angular_errors']):.2f}°\n")
        f.write(f"\nAUC Score: {results['auc_score']:.4f}\n")
    
    print(f"Summary statistics saved to {stats_path}")


def main():
    args = parse_args()
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load dataset (use same split logic as training)
    print("Loading test dataset...")
    gt_path = os.path.join(args.dataset_folder, "light.csv")
    
    # Check if split directories exist
    test_path = os.path.join(args.dataset_folder, "test")
    has_test_split = os.path.exists(test_path)
    
    if has_test_split:
        print("Found test split directory")
        test_dataset = LightEstimationDataset(
            test_path,
            gt_path=gt_path,
            img_size=(256, 144),
            apply_augmentation=False,
            is_test=True
        )
    else:
        # Use same random_split as training (seed=42)
        print("No split directories found, using same split as training (seed=42)")
        # CRITICAL: Must use is_test=False to match training shuffle behavior!
        full_dataset = LightEstimationDataset(
            args.dataset_folder,
            gt_path=gt_path,
            img_size=(256, 144),
            apply_augmentation=False,
            is_test=False  # Must shuffle with seed=100 like training!
        )
        
        # Split: 70% train, 10% val, 20% test (same as training)
        total_size = len(full_dataset)
        train_size = int(0.7 * total_size)
        val_size = int(0.1 * total_size)
        test_size = total_size - train_size - val_size
        
        _, _, test_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42)  # Same seed as training!
        )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True
    )
    
    # Load model
    print("Loading model...")
    if args.fusion:
        if args.architecture == "inception":
            model = get_fusion_network_inception()
        elif args.architecture == "resnet":
            model = get_fusion_network_resnet(pretrained=False)
        elif args.architecture == "dsine":
            if not args.dsine_checkpoint:
                raise ValueError("DSINE architecture requires --dsine_checkpoint")
            model = FusionNetworkDSINE(dsine_checkpoint_path=args.dsine_checkpoint)
        elif args.architecture == "swin":
            model = get_fusion_network_swin(pretrained_normals=False, img_size=(256, 144))
        else:
            raise ValueError(f"Unknown architecture: {args.architecture}")
    else:
        model = get_light_network_resnet(input_channels=3, pretrained=False)
    
    # Load trained weights
    # PyTorch 2.6+ requires weights_only=False for models saved with numpy data
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    print(f"Loaded model from {args.model_path}")
    if 'epoch' in checkpoint:
        print(f"Model trained for {checkpoint['epoch']} epochs")
    
    # Test
    results = test_model(model, test_loader, device, args.output_dir)
    
    # Save results
    save_results(results, args.output_dir)
    
    print(f"\nTesting complete! Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
