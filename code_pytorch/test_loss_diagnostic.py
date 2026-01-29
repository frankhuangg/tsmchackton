"""
One Batch Overfitting 診斷測試 - 檢查 Loss 矛盾與座標系問題
測試三個嫌疑人:
1. 物理 Loss 與監督 Loss 打架
2. 座標系定義衝突
3. 訓練次數不夠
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

class FusionLossDiagnostic(nn.Module):
    """支持控制權重的 Loss"""
    def __init__(self, weight_light=1.0, weight_luminance=1.0):
        super(FusionLossDiagnostic, self).__init__()
        self.weight_light = weight_light
        self.weight_luminance = weight_luminance
    
    def forward(self, outputs, targets, gt_luminance):
        pred_light = outputs['light']
        pred_luminance = outputs['luminance']
        
        l1 = torch.mean(torch.abs(pred_light - targets))
        l2 = torch.mean((pred_luminance - gt_luminance) ** 2)
        
        total_loss = self.weight_light * l1 + self.weight_luminance * l2
        return total_loss, l1, l2

def test_one_config(model, images, targets, gt_luminance, weight_light, weight_luminance, 
                    lr=0.001, max_iters=500, desc=""):
    """測試一個配置"""
    print(f"\n{'='*70}")
    print(f"{desc}")
    print(f"Loss 權重: L1(light)={weight_light}, L2(luminance)={weight_luminance}")
    print(f"Learning Rate: {lr}")
    print(f"{'='*70}")
    
    # 重新初始化模型
    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)
        elif isinstance(layer, nn.BatchNorm2d):
            nn.init.constant_(layer.weight, 1)
            nn.init.constant_(layer.bias, 0)
    
    criterion = FusionLossDiagnostic(weight_light=weight_light, weight_luminance=weight_luminance)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    model.train()
    converged = False
    
    for iteration in range(max_iters):
        optimizer.zero_grad()
        
        outputs = model(images)
        loss, l1_loss, l2_loss = criterion(outputs, targets, gt_luminance)
        
        loss.backward()
        optimizer.step()
        
        # 計算角度誤差
        with torch.no_grad():
            pred_light = outputs['light']
            cos_similarity = torch.sum(pred_light * targets, dim=1).clamp(-1, 1)
            angular_errors = torch.acos(cos_similarity) * 180.0 / np.pi
            mean_error = angular_errors.mean().item()
            max_error = angular_errors.max().item()
        
        # 每 50 iterations 打印
        if iteration % 50 == 0 or iteration < 10:
            print(f"Iter {iteration:3d} | Loss: {loss.item():.6f} | "
                  f"L1: {l1_loss.item():.6f} | L2: {l2_loss.item():.6f} | "
                  f"Angular: Mean={mean_error:.2f}度 Max={max_error:.2f}度")
        
        # 檢查收斂
        if mean_error < 0.5:  # 收斂標準: 平均角度誤差 < 0.5度
            print(f"\n成功收斂! (Iter {iteration})")
            print(f"   最終 Loss: {loss.item():.6f}")
            print(f"   最終 L1: {l1_loss.item():.6f}, L2: {l2_loss.item():.6f}")
            print(f"   最終 Angular Error: Mean={mean_error:.4f}度 Max={max_error:.4f}度")
            converged = True
            break
    
    if not converged:
        print(f"\n未完全收斂 (達到 {max_iters} iterations)")
        print(f"   最終 Loss: {loss.item():.6f}")
        print(f"   最終 L1: {l1_loss.item():.6f}, L2: {l2_loss.item():.6f}")
        print(f"   最終 Angular Error: Mean={mean_error:.4f}度 Max={max_error:.4f}度")
    
    return mean_error, converged

def test_coordinate_flip(model, images, targets, gt_luminance, flip_axis='none'):
    """測試座標翻轉"""
    if flip_axis == 'none':
        return targets
    
    targets_flipped = targets.clone()
    if flip_axis == 'x':
        targets_flipped[:, 0] *= -1
        print("測試: 翻轉 X 軸 (Lx -> -Lx)")
    elif flip_axis == 'y':
        targets_flipped[:, 1] *= -1
        print("測試: 翻轉 Y 軸 (Ly -> -Ly)")
    elif flip_axis == 'z':
        targets_flipped[:, 2] *= -1
        print("測試: 翻轉 Z 軸 (Lz -> -Lz)")
    
    return targets_flipped

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用設備: {device}\n")
    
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
    
    batch_size = 8
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # 固定一個 batch
    fixed_batch = next(iter(loader))
    images = fixed_batch['image'].to(device)
    targets = fixed_batch['light'].to(device)
    gt_luminance = fixed_batch['luminance'].to(device)
    
    print(f"固定 Batch: {batch_size} 張圖")
    print(f"影像範圍: [{images.min():.3f}, {images.max():.3f}]")
    print(f"光照範例: {targets[0].cpu().numpy()}")
    print(f"光照 norm: {torch.norm(targets[0]).item():.4f} (應該約等於 1.0)")
    print(f"亮度範圍: [{gt_luminance.min():.3f}, {gt_luminance.max():.3f}]\n")
    
    # 創建模型
    model = FusionNetworkInception().to(device)
    
    # ============================================================
    # 嫌疑人 1: 物理 Loss 與監督 Loss 打架
    # ============================================================
    print("\n" + "="*70)
    print("嫌疑人 1: 物理 Loss (L2) 與監督 Loss (L1) 矛盾測試")
    print("="*70)
    
    # Test 1.1: 只用監督 Loss (L1)
    error_1, converged_1 = test_one_config(
        model, images, targets, gt_luminance,
        weight_light=1.0, weight_luminance=0.0,  # 關閉物理 Loss
        lr=0.001, max_iters=500,
        desc="測試 1.1: 只用監督 Loss (L1, weight_luminance=0)"
    )
    
    # Test 1.2: 只用物理 Loss (L2)
    error_2, converged_2 = test_one_config(
        model, images, targets, gt_luminance,
        weight_light=0.0, weight_luminance=1.0,  # 關閉監督 Loss
        lr=0.001, max_iters=500,
        desc="測試 1.2: 只用物理 Loss (L2, weight_light=0)"
    )
    
    # Test 1.3: 兩個 Loss 都用 (原始設定)
    error_3, converged_3 = test_one_config(
        model, images, targets, gt_luminance,
        weight_light=1.0, weight_luminance=1.0,  # 原始權重
        lr=0.001, max_iters=500,
        desc="測試 1.3: 原始設定 (L1=1.0, L2=1.0)"
    )
    
    # Test 1.4: 降低物理 Loss 權重
    error_4, converged_4 = test_one_config(
        model, images, targets, gt_luminance,
        weight_light=1.0, weight_luminance=0.1,  # 降低物理 Loss
        lr=0.001, max_iters=500,
        desc="測試 1.4: 降低物理 Loss (L1=1.0, L2=0.1)"
    )
    
    print("\n" + "="*70)
    print("嫌疑人 1 測試結果總結:")
    print(f"   1.1 只用 L1 (監督):      {'收斂' if converged_1 else f'未收斂 {error_1:.2f}度'}")
    print(f"   1.2 只用 L2 (物理):      {'收斂' if converged_2 else f'未收斂 {error_2:.2f}度'}")
    print(f"   1.3 L1=1.0, L2=1.0:     {'收斂' if converged_3 else f'未收斂 {error_3:.2f}度'}")
    print(f"   1.4 L1=1.0, L2=0.1:     {'收斂' if converged_4 else f'未收斂 {error_4:.2f}度'}")
    
    if converged_1 and not converged_3:
        print("\n結論: 物理 Loss 確實與監督 Loss 矛盾!")
        print("   建議: 降低物理 Loss 權重或使用更精確的物理模型")
    elif not converged_1:
        print("\n結論: 即使只用監督 Loss 也無法收斂，問題不在 Loss 矛盾")
        print("   繼續測試嫌疑人 2 (座標系問題)...")
    
    # ============================================================
    # 嫌疑人 2: 座標系定義衝突
    # ============================================================
    if not converged_1:
        print("\n" + "="*70)
        print("嫌疑人 2: 座標系定義衝突測試")
        print("="*70)
        
        # Test 2.1: 翻轉 X 軸
        targets_flip_x = test_coordinate_flip(model, images, targets, gt_luminance, flip_axis='x')
        error_flip_x, converged_flip_x = test_one_config(
            model, images, targets_flip_x, gt_luminance,
            weight_light=1.0, weight_luminance=0.0,
            lr=0.001, max_iters=500,
            desc="測試 2.1: 翻轉 X 軸"
        )
        
        # Test 2.2: 翻轉 Y 軸
        targets_flip_y = test_coordinate_flip(model, images, targets, gt_luminance, flip_axis='y')
        error_flip_y, converged_flip_y = test_one_config(
            model, images, targets_flip_y, gt_luminance,
            weight_light=1.0, weight_luminance=0.0,
            lr=0.001, max_iters=500,
            desc="測試 2.2: 翻轉 Y 軸"
        )
        
        # Test 2.3: 翻轉 Z 軸
        targets_flip_z = test_coordinate_flip(model, images, targets, gt_luminance, flip_axis='z')
        error_flip_z, converged_flip_z = test_one_config(
            model, images, targets_flip_z, gt_luminance,
            weight_light=1.0, weight_luminance=0.0,
            lr=0.001, max_iters=500,
            desc="測試 2.3: 翻轉 Z 軸"
        )
        
        print("\n" + "="*70)
        print("嫌疑人 2 測試結果總結:")
        print(f"   原始座標:       {error_1:.2f}度")
        print(f"   翻轉 X 軸:      {error_flip_x:.2f}度 {'改善!' if error_flip_x < error_1 else ''}")
        print(f"   翻轉 Y 軸:      {error_flip_y:.2f}度 {'改善!' if error_flip_y < error_1 else ''}")
        print(f"   翻轉 Z 軸:      {error_flip_z:.2f}度 {'改善!' if error_flip_z < error_1 else ''}")
        
        if converged_flip_x or converged_flip_y or converged_flip_z:
            print("\n結論: 發現座標系不一致!")
            if converged_flip_x:
                print("   需要翻轉 X 軸 (Lx -> -Lx)")
            if converged_flip_y:
                print("   需要翻轉 Y 軸 (Ly -> -Ly)")
            if converged_flip_z:
                print("   需要翻轉 Z 軸 (Lz -> -Lz)")
        else:
            print("\n結論: 座標翻轉沒有改善，問題可能在其他地方")
    
    # ============================================================
    # 最終總結
    # ============================================================
    print("\n" + "="*70)
    print("最終診斷報告")
    print("="*70)
    
    if converged_1:
        print("模型本身可以學習 (只用監督 Loss 能收斂)")
        if not converged_3:
            print("物理 Loss 與監督 Loss 存在矛盾")
            print("建議:")
            print("   1. 降低物理 Loss 權重 (例如 L2=0.1)")
            print("   2. 檢查物理公式是否適用於真實數據")
            print("   3. 考慮使用更複雜的渲染模型")
        else:
            print("兩個 Loss 可以和諧共存，模型正常")
    else:
        print("即使只用監督 Loss 也無法收斂")
        if converged_flip_x or converged_flip_y or converged_flip_z:
            print("發現座標系不一致問題")
            print("建議: 修正 DataLoader 或模型輸出的座標定義")
        else:
            print("可能需要更多訓練迭代，或檢查:")
            print("   1. 數據 normalization 是否正確")
            print("   2. 模型初始化是否合理")
            print("   3. Learning rate 是否太小")
    
    print("="*70)

if __name__ == "__main__":
    main()
