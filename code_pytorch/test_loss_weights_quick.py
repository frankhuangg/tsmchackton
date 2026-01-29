"""
快速測試不同 Loss 權重配置
不需要等 TensorFlow 安裝，直接用 PyTorch 測試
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
    
    def forward(self, outputs, targets, gt_luminance):
        pred_light = outputs['light']
        pred_luminance = outputs['luminance']
        
        l1 = torch.mean(torch.abs(pred_light - targets))
        l2 = torch.mean((pred_luminance - gt_luminance) ** 2)
        
        total_loss = self.weight_light * l1 + self.weight_luminance * l2
        return total_loss, l1, l2

def quick_test(weight_light, weight_luminance, lr, max_iters, desc):
    """快速測試一個配置"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 準備數據
    dataset_path = "../dataset/SynthStreetPublic"
    gt_path = os.path.join(dataset_path, "light.csv")
    
    dataset = LightEstimationDataset(
        imgs_path=dataset_path,
        gt_path=gt_path,
        img_size=(256, 144),
        apply_augmentation=False,
        is_test=False
    )
    
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
    fixed_batch = next(iter(loader))
    
    images = fixed_batch['image'].to(device)
    targets = fixed_batch['light'].to(device)
    gt_luminance = fixed_batch['luminance'].to(device)
    
    # 創建模型
    model = FusionNetworkInception().to(device)
    
    # Kaiming 初始化
    def init_weights(m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    
    model.apply(init_weights)
    
    criterion = FusionLoss(weight_light=weight_light, weight_luminance=weight_luminance)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    print(f"\n{'='*70}")
    print(f"{desc}")
    print(f"Loss 權重: L1={weight_light}, L2={weight_luminance}, LR={lr}")
    print(f"{'='*70}")
    
    model.train()
    best_error = 999
    
    for iteration in range(max_iters):
        optimizer.zero_grad()
        
        outputs = model(images)
        loss, l1_loss, l2_loss = criterion(outputs, targets, gt_luminance)
        
        loss.backward()
        optimizer.step()
        
        with torch.no_grad():
            pred_light = outputs['light']
            cos_similarity = torch.sum(pred_light * targets, dim=1).clamp(-1, 1)
            angular_errors = torch.acos(cos_similarity) * 180.0 / np.pi
            mean_error = angular_errors.mean().item()
            max_error = angular_errors.max().item()
            
            if mean_error < best_error:
                best_error = mean_error
        
        if iteration % 50 == 0:
            print(f"Iter {iteration:3d} | Loss: {loss.item():.6f} | "
                  f"L1: {l1_loss.item():.6f} | L2: {l2_loss.item():.6f} | "
                  f"Angular: {mean_error:.2f}度 (最佳: {best_error:.2f}度)")
        
        if mean_error < 0.5:
            print(f"\n成功! Iter {iteration}, 誤差 {mean_error:.4f}度")
            return True, mean_error
    
    print(f"\n未完全收斂，最佳誤差: {best_error:.2f}度")
    return False, best_error

def main():
    print("PyTorch One Batch Overfitting 快速測試\n")
    
    tests = [
        (1.0, 1.0, 0.001, 300, "測試 1: 原始設定 (L1=1.0, L2=1.0)"),
        (1.0, 0.0, 0.001, 300, "測試 2: 只用監督 Loss (L1=1.0, L2=0.0)"),
        (1.0, 0.1, 0.001, 300, "測試 3: 降低物理權重 (L1=1.0, L2=0.1)"),
        (1.0, 0.0, 0.01, 300, "測試 4: 只用 L1 + 高 LR (L1=1.0, L2=0.0, LR=0.01)"),
    ]
    
    results = []
    for weight_light, weight_luminance, lr, max_iters, desc in tests:
        converged, error = quick_test(weight_light, weight_luminance, lr, max_iters, desc)
        results.append((desc, converged, error))
    
    print("\n" + "="*70)
    print("測試結果總結:")
    print("="*70)
    for desc, converged, error in results:
        status = "收斂" if converged else f"未收斂 ({error:.2f}度)"
        print(f"{desc}: {status}")
    
    print("\n診斷結論:")
    if results[1][1] and not results[0][1]:  # 測試2收斂但測試1不收斂
        print("物理 Loss 與監督 Loss 存在矛盾!")
        print("建議: 降低物理 Loss 權重 (使用 L2=0.1 或更小)")
    elif not results[1][1]:
        print("即使只用監督 Loss 也無法快速收斂")
        print("可能問題: 座標系、數據 normalization、或需要更多訓練")
    else:
        print("兩種設定都能收斂，模型正常")

if __name__ == "__main__":
    main()
