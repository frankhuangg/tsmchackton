"""
分析物理層的問題
"""
import torch
import numpy as np

# GT luminance 範圍
gt_lum_min, gt_lum_max = 0.0, 1.0
gt_lum_mean = 0.538

# 假設 N 和 L 都是單位向量
# N·L 的範圍是 [-1, 1]
# 理論上，當光線垂直照射時 N·L = 1（最亮）
# 當光線反向時 N·L = -1（應該是暗的，但物理上不合理，應該是 0）
# 實際上應該用 max(N·L, 0) 或者 ReLU(N·L)

print("=" * 70)
print("物理層分析: b[0] * (N·L) + b[1]")
print("=" * 70)
print(f"GT Luminance 範圍: [{gt_lum_min}, {gt_lum_max}]")
print(f"GT Luminance mean: {gt_lum_mean}")
print()

print("假設 N 和 L 都是單位向量:")
print("  N·L 範圍: [-1, 1]")
print()

print("要讓輸出符合 [0, 1] 範圍:")
print()

# 情況 1: 不使用 ReLU
print("情況 1: 沒有 activation")
print("-" * 70)
print("當 N·L = -1 時: b[0] * (-1) + b[1] 應該 ≈ 0")
print("當 N·L = 1 時:  b[0] * 1 + b[1] 應該 ≈ 1")
print()
print("解方程組:")
print("  -b[0] + b[1] = 0  →  b[1] = b[0]")
print("   b[0] + b[1] = 1  →  2*b[0] = 1  →  b[0] = 0.5, b[1] = 0.5")
print()
print("理論最佳參數: b[0] = 0.5, b[1] = 0.5")
print("  此時 N·L=-1 → luminance=0, N·L=1 → luminance=1")
print()

# 情況 2: 使用 ReLU(N·L)
print("情況 2: 使用 ReLU(N·L) - 物理更合理")
print("-" * 70)
print("當 N·L < 0 時: ReLU(N·L) = 0  →  luminance = b[1]")
print("當 N·L = 1 時: ReLU(N·L) = 1  →  luminance = b[0] + b[1]")
print()
print("如果背面應該是暗的 (luminance ≈ 0):")
print("  b[1] ≈ 0")
print("  b[0] + b[1] ≈ 1  →  b[0] ≈ 1, b[1] ≈ 0")
print()
print("理論最佳參數: b[0] = 1.0, b[1] = 0.0")
print("  此時 N·L<0 → luminance=0, N·L=1 → luminance=1")
print()

# 情況 3: 考慮環境光
print("情況 3: 使用 ReLU(N·L) + 環境光")
print("-" * 70)
print("實際場景中，即使背面也有環境光，不會完全暗")
print("如果環境光讓 luminance 最小值 ≈ 0.1:")
print("  b[1] ≈ 0.1")
print("  b[0] + b[1] ≈ 1  →  b[0] ≈ 0.9")
print()
print("理論最佳參數: b[0] ≈ 0.9, b[1] ≈ 0.1")
print()

print("=" * 70)
print("結論:")
print("=" * 70)
print("1. 沒有 ReLU: 模型必須學會 b[0]=0.5, b[1]=0.5 才能將 [-1,1] 映射到 [0,1]")
print("2. 有 ReLU(N·L): 更符合物理（背面不受光照），b[0]≈1, b[1]≈0（或小正值）")
print("3. TF 原始實現沒有 ReLU，但這可能導致物理層學習困難")
print()
print("建議: 檢查 TF 訓練後的 b 參數值，看它學到了什麼")
