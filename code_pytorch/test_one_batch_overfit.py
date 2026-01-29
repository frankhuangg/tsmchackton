"""
One Batch Overfitting Test - 驗證模型和訓練邏輯是否正確
應該在 50-100 iterations 內將 loss 降到接近 0
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from models.fusion_network_inception import FusionNetworkInception
from DataLoader import LightEstimationDataset
from torch.utils.data import DataLoader

# Loss Function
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
        
        # L1 loss for light direction
        l1_loss = self.mae(pred_light, targets)
        
        # L2 loss for luminance
        l2_loss = self.mse(pred_luminance, gt_luminance)
        
        # Total loss
        total_loss = self.weight_light * l1_loss + self.weight_luminance * l2_loss
        
        return total_loss, l1_loss, l2_loss

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用設備: {device}")
    
    # 創建數據集 - 關閉所有增強
    print("\n準備測試數據...")
    dataset_path = "../dataset/SynthStreetPublic"
    gt_path = os.path.join(dataset_path, "light.csv")
    
    dataset = LightEstimationDataset(
        imgs_path=dataset_path,
        gt_path=gt_path,
        img_size=(256, 144),
        apply_augmentation=True,  # 開啟 augmentation (包含 samplewise normalization)
        is_test=False
    )
    
    # 只取第一個 batch
    batch_size = 8
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # 獲取一個固定的 batch
    fixed_batch = next(iter(loader))
    images = fixed_batch['image'].to(device)
    targets = fixed_batch['light'].to(device)
    gt_luminance = fixed_batch['luminance'].to(device)
    
    print(f"固定 Batch 大小: {images.shape}")
    print(f"Target Light 範例: {targets[0].cpu().numpy()}")
    print(f"Target Luminance 範圍: [{gt_luminance.min():.3f}, {gt_luminance.max():.3f}]")
    
    # 創建模型
    print("\n創建 Inception 模型...")
    model = FusionNetworkInception().to(device)
    
    # 損失函數和優化器
    criterion = FusionLoss(weight_light=1.0, weight_luminance=1.0)
    optimizer = optim.Adam(model.parameters(), lr=0.001)  # 較大的 LR
    
    print("\n開始 One Batch Overfitting 測試...")
    print("預期: Loss 應在 50-100 iterations 內降到接近 0")
    print("=" * 70)
    
    model.train()
    for iteration in range(200):
        optimizer.zero_grad()
        
        # Forward pass - 每次都用同樣的 batch
        outputs = model(images)
        loss, l1_loss, l2_loss = criterion(outputs, targets, gt_luminance)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # 計算角度誤差
        with torch.no_grad():
            pred_light = outputs['light']
            cos_sim = torch.sum(pred_light * targets, dim=1).clamp(-1.0, 1.0)
            angular_errors = torch.acos(cos_sim) * 180.0 / np.pi
            mean_angular_error = angular_errors.mean().item()
            max_angular_error = angular_errors.max().item()
        
        # 每 10 次顯示一次
        if iteration % 10 == 0:
            print(f"Iter {iteration:3d} | Loss: {loss.item():.6f} | "
                  f"L1: {l1_loss.item():.6f} | L2: {l2_loss.item():.6f} | "
                  f"Angular Error: Mean={mean_angular_error:.2f}° Max={max_angular_error:.2f}°")
        
        # 提前停止條件
        if loss.item() < 0.001 and mean_angular_error < 0.1:
            print(f"\n✅ 成功！在 {iteration} iterations 達到目標:")
            print(f"   Loss: {loss.item():.6f}")
            print(f"   Mean Angular Error: {mean_angular_error:.4f}°")
            print(f"   模型架構和訓練邏輯正確！")
            break
    else:
        print(f"\n⚠️  警告：200 iterations 後仍未收斂")
        print(f"   最終 Loss: {loss.item():.6f}")
        print(f"   最終 Mean Angular Error: {mean_angular_error:.2f}°")
        print(f"\n可能問題:")
        print(f"   1. 模型結構太弱")
        print(f"   2. 數據輸入有誤 (檢查 normalization)")
        print(f"   3. Loss function 有問題")
        print(f"   4. Learning rate 需要調整")
    
    print("\n" + "=" * 70)
    print("測試完成")

if __name__ == "__main__":
    main()
