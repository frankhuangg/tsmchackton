"""
檢查 Normals 預測是否合理
如果 normals 預測不準，物理層就無法正確計算 luminance
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from models.fusion_network_inception import FusionNetworkInception
from DataLoader import LightEstimationDataset
from torch.utils.data import DataLoader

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
    print(f"GT Luminance mean: {gt_luminance.mean():.3f}\n")
    
    # 創建模型
    model = FusionNetworkInception().to(device)
    
    print("=" * 70)
    print("檢查初始狀態的 Normals 預測")
    print("=" * 70)
    
    with torch.no_grad():
        model.eval()
        outputs = model(images)
        
        pred_normals = outputs['normals']  # (batch, 3, H, W)
        pred_light = outputs['light']      # (batch, 3)
        pred_lum = outputs['luminance']    # (batch, 1, H, W)
        
        # 檢查 normals 是否已經歸一化
        normals_norm = torch.norm(pred_normals, dim=1, keepdim=True)  # (batch, 1, H, W)
        
        print(f"Normals shape: {pred_normals.shape}")
        print(f"Normals 範圍: [{pred_normals.min():.3f}, {pred_normals.max():.3f}]")
        print(f"Normals norm 範圍: [{normals_norm.min():.3f}, {normals_norm.max():.3f}]")
        print(f"Normals norm mean: {normals_norm.mean():.3f}")
        print()
        
        print(f"Light shape: {pred_light.shape}")
        print(f"Light 範圍: [{pred_light.min():.3f}, {pred_light.max():.3f}]")
        light_norm = torch.norm(pred_light, dim=1)
        print(f"Light norm: {light_norm.mean():.3f}")
        print()
        
        # 計算 N·L
        light_expanded = pred_light.unsqueeze(-1).unsqueeze(-1)
        dot_product = torch.sum(pred_normals * light_expanded, dim=1, keepdim=True)
        
        print(f"N·L 範圍: [{dot_product.min():.3f}, {dot_product.max():.3f}]")
        print(f"N·L mean: {dot_product.mean():.3f}")
        print()
        
        # 檢查物理層參數
        b_values = model.physics.b.data.cpu().numpy()
        print(f"Physics layer b 初始值: [{b_values[0]:.3f}, {b_values[1]:.3f}]")
        print()
        
        print(f"預測 Luminance 範圍: [{pred_lum.min():.3f}, {pred_lum.max():.3f}]")
        print(f"GT Luminance 範圍: [{gt_luminance.min():.3f}, {gt_luminance.max():.3f}]")
        print()
        
        # 計算初始 MSE
        mse = nn.MSELoss()
        initial_mse = mse(pred_lum, gt_luminance)
        print(f"初始 Luminance MSE: {initial_mse.item():.6f}")

if __name__ == '__main__':
    main()
