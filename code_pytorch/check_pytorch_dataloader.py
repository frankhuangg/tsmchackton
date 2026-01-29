"""
檢查 PyTorch DataLoader 的數據處理
"""
import sys
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, 'D:/tsmc/LightNormalsEstimation/code_pytorch')
from DataLoader import LightEstimationDataset

print("="*70)
print("PyTorch DataLoader 檢查")
print("="*70)

dataset_path = "../dataset/SynthStreetPublic"
gt_path = dataset_path + "/light.csv"

# 測試 1: Training mode (with augmentation)
print("\n測試 1: Training mode (augmentation=True)")
print("-"*70)
train_dataset = LightEstimationDataset(
    imgs_path=dataset_path,
    gt_path=gt_path,
    img_size=(256, 144),
    apply_augmentation=True,
    is_test=False
)

sample = train_dataset[0]
image = sample['image']
light = sample['light']
luminance = sample['luminance']

print(f"Image shape: {image.shape}")
print(f"Image 範圍: [{image.min():.3f}, {image.max():.3f}]")
print(f"Image mean: {image.mean():.6f}")
print(f"Image std: {image.std():.6f}")
print(f"\nLight shape: {light.shape}")
print(f"Light: {light.numpy()}")
print(f"Light norm: {torch.norm(light).item():.6f}")
print(f"\nLuminance shape: {luminance.shape}")
print(f"Luminance 範圍: [{luminance.min():.3f}, {luminance.max():.3f}]")
print(f"Luminance mean: {luminance.mean():.6f}")
print(f"Luminance std: {luminance.std():.6f}")

# 測試 2: Validation mode (no augmentation)
print("\n\n測試 2: Validation mode (augmentation=False)")
print("-"*70)
val_dataset = LightEstimationDataset(
    imgs_path=dataset_path,
    gt_path=gt_path,
    img_size=(256, 144),
    apply_augmentation=False,
    is_test=False
)

sample_val = val_dataset[0]
image_val = sample_val['image']
light_val = sample_val['light']
luminance_val = sample_val['luminance']

print(f"Image shape: {image_val.shape}")
print(f"Image 範圍: [{image_val.min():.3f}, {image_val.max():.3f}]")
print(f"Image mean: {image_val.mean():.6f}")
print(f"Image std: {image_val.std():.6f}")
print(f"\nLight shape: {light_val.shape}")
print(f"Light: {light_val.numpy()}")
print(f"\nLuminance shape: {luminance_val.shape}")
print(f"Luminance 範圍: [{luminance_val.min():.3f}, {luminance_val.max():.3f}]")
print(f"Luminance mean: {luminance_val.mean():.6f}")
print(f"Luminance std: {luminance_val.std():.6f}")

# 測試 3: 多個樣本的統計
print("\n\n測試 3: 批次數據統計 (batch_size=8)")
print("-"*70)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=False)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

train_batch = next(iter(train_loader))
val_batch = next(iter(val_loader))

print("Training batch:")
print(f"  Images 範圍: [{train_batch['image'].min():.3f}, {train_batch['image'].max():.3f}]")
print(f"  Images mean: {train_batch['image'].mean():.6f}")
print(f"  Luminance 範圍: [{train_batch['luminance'].min():.3f}, {train_batch['luminance'].max():.3f}]")
print(f"  Luminance mean: {train_batch['luminance'].mean():.6f}")
print(f"  Luminance std: {train_batch['luminance'].std():.6f}")

print("\nValidation batch:")
print(f"  Images 範圍: [{val_batch['image'].min():.3f}, {val_batch['image'].max():.3f}]")
print(f"  Images mean: {val_batch['image'].mean():.6f}")
print(f"  Luminance 範圍: [{val_batch['luminance'].min():.3f}, {val_batch['luminance'].max():.3f}]")
print(f"  Luminance mean: {val_batch['luminance'].mean():.6f}")
print(f"  Luminance std: {val_batch['luminance'].std():.6f}")

print("\n" + "="*70)
print("PyTorch DataLoader 狀態:")
print("="*70)

if train_batch['luminance'].mean().abs() < 0.1 and train_batch['luminance'].std() > 0.9:
    print("❌ 問題: PyTorch 也有同樣的 bug!")
    print("   Training 時 luminance 被 samplewise normalized")
    print("   這會破壞物理意義並導致 Loss 矛盾")
else:
    print("✅ PyTorch luminance 沒有被 normalize")
    print("   Training 和 Validation 的 luminance 範圍一致")

print("\n比較:")
print(f"  TF Training luminance:     mean≈0, std≈1 (normalized)")
print(f"  PyTorch Training luminance: mean={train_batch['luminance'].mean():.3f}, std={train_batch['luminance'].std():.3f}")
print(f"  PyTorch Val luminance:      mean={val_batch['luminance'].mean():.3f}, std={val_batch['luminance'].std():.3f}")
