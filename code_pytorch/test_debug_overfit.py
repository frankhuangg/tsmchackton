"""
Debug One Batch Overfitting - 找出為什麼無法收斂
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
    """計算角度誤差（度）"""
    pred_norm = pred / (np.linalg.norm(pred, axis=1, keepdims=True) + 1e-8)
    gt_norm = gt / (np.linalg.norm(gt, axis=1, keepdims=True) + 1e-8)
    
    dot_product = np.sum(pred_norm * gt_norm, axis=1)
    dot_product = np.clip(dot_product, -1.0, 1.0)
    
    angles = np.arccos(dot_product) * 180.0 / np.pi
    return angles

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用設備: {device}\n")
    
    # 創建數據集 - 使用訓練模式
    dataset_path = "../dataset/SynthStreetPublic"
    gt_path = os.path.join(dataset_path, "light.csv")
    
    dataset = LightEstimationDataset(
        imgs_path=dataset_path,
        gt_path=gt_path,
        img_size=(256, 144),
        apply_augmentation=True,  # 訓練模式
        is_test=False
    )
    
    # 只取第一個 batch
    batch_size = 8
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    fixed_batch = next(iter(loader))
    
    images = fixed_batch['image'].to(device)
    gt_light = fixed_batch['light'].to(device)
    gt_luminance = fixed_batch['luminance'].to(device)
    
    print(f"Batch 大小: {images.shape}")
    print(f"圖像範圍: [{images.min():.3f}, {images.max():.3f}]")
    print(f"圖像 mean: {images.mean():.3f}, std: {images.std():.3f}")
    print(f"Luminance 範圍: [{gt_luminance.min():.3f}, {gt_luminance.max():.3f}]")
    print(f"Luminance mean: {gt_luminance.mean():.3f}, std: {gt_luminance.std():.3f}")
    print(f"GT Light 範例: {gt_light[0].cpu().numpy()}\n")
    
    # 測試 3 種配置
    configs = [
        {"name": "L1 only (light)", "w_light": 1.0, "w_lum": 0.0, "lr": 0.001},
        {"name": "L2 only (luminance)", "w_light": 0.0, "w_lum": 1.0, "lr": 0.001},
        {"name": "L1+L2 (both)", "w_light": 1.0, "w_lum": 1.0, "lr": 0.001},
    ]
    
    for config in configs:
        print("=" * 70)
        print(f"配置: {config['name']}")
        print(f"  weight_light={config['w_light']}, weight_lum={config['w_lum']}, lr={config['lr']}")
        print("=" * 70)
        
        # 創建新模型
        model = FusionNetworkInception().to(device)
        criterion = FusionLoss(weight_light=config['w_light'], weight_luminance=config['w_lum'])
        optimizer = optim.Adam(model.parameters(), lr=config['lr'])
        
        # 訓練 100 iterations
        for iteration in range(101):
            model.train()
            optimizer.zero_grad()
            
            outputs = model(images)
            total_loss, l1_loss, l2_loss = criterion(outputs, gt_light, gt_luminance)
            
            total_loss.backward()
            optimizer.step()
            
            # 每 20 iterations 輸出一次
            if iteration % 20 == 0:
                with torch.no_grad():
                    pred_light = outputs['light'].cpu().numpy()
                    gt_light_np = gt_light.cpu().numpy()
                    
                    angles = angular_error_numpy(pred_light, gt_light_np)
                    mean_angle = angles.mean()
                    max_angle = angles.max()
                    
                    pred_lum = outputs['luminance']
                    print(f"Iter {iteration:3d} | Loss: {total_loss.item():.6f} | "
                          f"L1: {l1_loss.item():.6f} | L2: {l2_loss.item():.6f} | "
                          f"Angle: Mean={mean_angle:.2f}° Max={max_angle:.2f}° | "
                          f"Lum range: [{pred_lum.min():.3f}, {pred_lum.max():.3f}]")
        
        print()

if __name__ == '__main__':
    main()
