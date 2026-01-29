"""
延長測試 - 驗證是否能完全收斂
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from models.fusion_network_inception import FusionNetworkInception
from DataLoader import LightEstimationDataset
from torch.utils.data import DataLoader

class FusionLoss(nn.Module):
    def __init__(self, weight_light=1.0, weight_luminance=1.0):
        super(FusionLoss, self).__init__()
        self.weight_light = weight_light
        self.weight_luminance = weight_luminance
        self.mae = nn.L1Loss()
        self.mse = nn.MSELoss()
    
    def forward(self, outputs, targets, gt_luminance):
        pred_light = outputs['light']
        pred_luminance = outputs['luminance']
        
        l1_loss = self.mae(pred_light, targets)
        l2_loss = self.mse(pred_luminance, gt_luminance)
        
        total_loss = self.weight_light * l1_loss + self.weight_luminance * l2_loss
        
        return total_loss, l1_loss, l2_loss

def angular_error_numpy(pred, gt):
    pred_norm = pred / (np.linalg.norm(pred, axis=1, keepdims=True) + 1e-8)
    gt_norm = gt / (np.linalg.norm(gt, axis=1, keepdims=True) + 1e-8)
    
    dot_product = np.sum(pred_norm * gt_norm, axis=1)
    dot_product = np.clip(dot_product, -1.0, 1.0)
    
    angles = np.arccos(dot_product) * 180.0 / np.pi
    return angles

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用設備: {device}\n")
    
    dataset_path = "../dataset/SynthStreetPublic"
    gt_path = os.path.join(dataset_path, "light.csv")
    
    dataset = LightEstimationDataset(
        imgs_path=dataset_path,
        gt_path=gt_path,
        img_size=(256, 144),
        apply_augmentation=True,
        is_test=False
    )
    
    batch_size = 8
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    fixed_batch = next(iter(loader))
    
    images = fixed_batch['image'].to(device)
    gt_light = fixed_batch['light'].to(device)
    gt_luminance = fixed_batch['luminance'].to(device)
    
    print(f"GT Luminance 範圍: [{gt_luminance.min():.3f}, {gt_luminance.max():.3f}]")
    print()
    
    print("=" * 70)
    print("測試 L1+L2 (both) - 延長到 500 iterations")
    print("=" * 70)
    
    model = FusionNetworkInception().to(device)
    criterion = FusionLoss(weight_light=1.0, weight_luminance=1.0)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    best_angle = float('inf')
    
    for iteration in range(501):
        model.train()
        optimizer.zero_grad()
        
        outputs = model(images)
        total_loss, l1_loss, l2_loss = criterion(outputs, gt_light, gt_luminance)
        
        total_loss.backward()
        optimizer.step()
        
        if iteration % 50 == 0:
            with torch.no_grad():
                pred_light = outputs['light'].cpu().numpy()
                gt_light_np = gt_light.cpu().numpy()
                
                angles = angular_error_numpy(pred_light, gt_light_np)
                mean_angle = angles.mean()
                max_angle = angles.max()
                
                pred_lum = outputs['luminance']
                
                # 檢查物理層參數
                b_values = model.phong_layer.b.data.cpu().numpy()
                
                if mean_angle < best_angle:
                    best_angle = mean_angle
                    marker = " ← 🎯 New Best"
                else:
                    marker = ""
                
                print(f"Iter {iteration:3d} | Loss: {total_loss.item():.4f} | "
                      f"L1: {l1_loss.item():.4f} | L2: {l2_loss.item():.4f} | "
                      f"Angle: {mean_angle:.2f}° (max={max_angle:.2f}°) | "
                      f"b=[{b_values[0]:.3f},{b_values[1]:.3f}] | "
                      f"Lum:[{pred_lum.min():.2f},{pred_lum.max():.2f}]{marker}")
    
    print()
    print(f"最佳角度誤差: {best_angle:.2f}°")
    print()
    if best_angle < 5.0:
        print("✅ 成功！模型可以 overfit one batch")
    elif best_angle < 15.0:
        print("⚠️  接近成功，但還需要更多 iterations 或調整 LR")
    else:
        print("❌ 仍有問題，需要進一步調查")

if __name__ == '__main__':
    main()
