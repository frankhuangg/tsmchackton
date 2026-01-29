"""
One Batch Overfitting 測試 - 版本 2 (更激進的設置)
測試模型是否能快速 overfit 單一 batch
"""
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from DataLoader import LightEstimationDataset
from models.fusion_network_inception import FusionNetworkInception

class FusionLoss(nn.Module):
    def __init__(self, weight_light=1.0, weight_luminance=1.0):
        super(FusionLoss, self).__init__()
        self.weight_light = weight_light
        self.weight_luminance = weight_luminance
        self.l1_loss = nn.L1Loss()
        self.l2_loss = nn.MSELoss()
    
    def forward(self, outputs, targets, gt_luminance):
        pred_light = outputs['light']
        pred_luminance = outputs['luminance']
        
        l1 = self.l1_loss(pred_light, targets)
        l2 = self.l2_loss(pred_luminance, gt_luminance)
        
        total_loss = self.weight_light * l1 + self.weight_luminance * l2
        return total_loss, l1, l2

def test_one_batch_overfit():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用設備: {device}")
    
    # 創建數據集 - 關閉所有增強
    print("\n準備測試數據...")
    dataset_path = "../dataset/SynthStreetPublic"
    gt_path = os.path.join(dataset_path, "light.csv")
    
    dataset = LightEstimationDataset(
        imgs_path=dataset_path,
        gt_path=gt_path,
        img_size=(256, 144),
        apply_augmentation=False,  # 關閉增強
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
    
    # 檢查是否有權重初始化問題
    def init_weights(m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    
    model.apply(init_weights)
    print("應用 Kaiming 初始化")
    
    # 測試 3 種不同的 LR
    lr_configs = [
        (0.01, "高 LR"),
        (0.005, "中 LR"),
        (0.001, "低 LR (原始)"),
    ]
    
    for lr, lr_name in lr_configs:
        print(f"\n{'='*70}")
        print(f"測試配置: {lr_name} (LR={lr})")
        print(f"{'='*70}")
        
        # 重新初始化模型
        model = FusionNetworkInception().to(device)
        model.apply(init_weights)
        
        # 損失函數和優化器
        criterion = FusionLoss(weight_light=1.0, weight_luminance=1.0)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        
        model.train()
        converged = False
        
        for iteration in range(300):
            optimizer.zero_grad()
            
            # Forward pass - 每次都用同樣的 batch
            outputs = model(images)
            loss, l1_loss, l2_loss = criterion(outputs, targets, gt_luminance)
            
            # Backward pass
            loss.backward()
            
            # 檢查梯度
            if iteration == 0:
                total_norm = 0
                for p in model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** 0.5
                print(f"初始梯度 L2 norm: {total_norm:.4f}")
            
            optimizer.step()
            
            # 計算角度誤差
            with torch.no_grad():
                pred_light = outputs['light']
                cos_similarity = torch.sum(pred_light * targets, dim=1).clamp(-1, 1)
                angular_errors = torch.acos(cos_similarity) * 180.0 / np.pi
                mean_error = angular_errors.mean().item()
                max_error = angular_errors.max().item()
            
            # 每 10 iterations 打印
            if iteration % 10 == 0:
                print(f"Iter {iteration:3d} | Loss: {loss.item():.6f} | "
                      f"L1: {l1_loss.item():.6f} | L2: {l2_loss.item():.6f} | "
                      f"Angular Error: Mean={mean_error:.2f}° Max={max_error:.2f}°")
            
            # 檢查是否收斂
            if loss.item() < 0.001 and mean_error < 0.1:
                print(f"\n✅ 成功! 在 {iteration} iterations 收斂")
                print(f"   最終 Loss: {loss.item():.6f}")
                print(f"   最終 Mean Angular Error: {mean_error:.4f}°")
                converged = True
                break
        
        if not converged:
            print(f"\n⚠️  警告：300 iterations 後仍未收斂 (LR={lr})")
            print(f"   最終 Loss: {loss.item():.6f}")
            print(f"   最終 Mean Angular Error: {mean_error:.2f}°")
    
    print("\n" + "="*70)
    print("測試完成")
    print("\n結論:")
    print("如果所有 LR 都無法快速收斂到接近 0，可能問題:")
    print("   1. 模型結構太複雜或初始化不佳")
    print("   2. 數據輸入有誤 (檢查 normalization)")
    print("   3. Loss function 權重需要調整")
    print("   4. 物理層 (DepthDotProduct) 可能有梯度問題")
    print("="*70)

if __name__ == "__main__":
    test_one_batch_overfit()
