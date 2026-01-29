# TensorFlow vs PyTorch 實作比較分析

## ✅ 已確認一致的部分

### 1. 架構 (Architecture)
- ✅ Normals Network: MyInception (multi-scale 3×3, 5×5, 7×7, 11×11)
- ✅ Light Network: 4-layer CNN (6→32→32→64→128) + GlobalMaxPool + Dense
- ✅ Physics Layer: DepthDotProduct b[0]*(N·L)+b[1]
- ✅ 參數量: 5.48M (PyTorch) vs 5.48M (TF) ✅

### 2. Loss 函數
- ✅ L1 (Light Direction): MAE (Mean Absolute Error)
- ✅ L2 (Luminance): MSE (Mean Squared Error)
- ✅ 權重: weight_light=1.0, weight_luminance=1.0

### 3. 資料讀取基本流程
- ✅ HSV V channel 作為 luminance (不是 YCbCr)
- ✅ Horizontal flip 時 Lx → -Lx
- ✅ random.seed(100) for shuffle
- ✅ Image resize matching

## ⚠️ 發現的差異

### 1. **資料 Normalization (關鍵差異!)**

#### TensorFlow 行為:
```python
# Training (with augmentation):
img_augmenter = ImageDataGenerator(
    samplewise_center=True,              # ← 每張圖減去自己的 mean
    samplewise_std_normalization=True,   # ← 再除以自己的 std
    rescale=1./255,                      # 先縮放到 [0,1]
    horizontal_flip=True
)

# Validation/Test (no augmentation):
rescaler = ImageDataGenerator(
    rescale=1./255  # 只縮放，沒有 samplewise normalization!
)

# data_manipulator.standardize(x) 的行為:
# 1. 先 rescale: x = x * 1./255  → [0, 1]
# 2. 如果有 samplewise_center: x = x - x.mean()
# 3. 如果有 samplewise_std_normalization: x = (x - mean) / std
```

**TF Training 輸入範圍**: 約 [-3, +3] (standardized)
**TF Val/Test 輸入範圍**: [0, 1] (只 rescale)

#### PyTorch 行為 (目前實作):
```python
# Base transform (always applied):
ToTensor()  # 自動 rescale 到 [0, 1]

# 條件式 samplewise normalization:
if self.apply_augmentation:
    image = self._apply_samplewise_normalization(image)
    # (image - mean) / std
else:
    # image 保持在 [0, 1]，沒有 normalization
```

**PyTorch Training 輸入範圍** (apply_augmentation=True): 約 [-3, +3] ✅
**PyTorch Val 輸入範圍** (apply_augmentation=False): [0, 1] ✅

### 2. **Luminance 處理差異**

#### TensorFlow:
```python
# Luminance 也經過 standardize()
L_im = data_manipulator.apply_transform(
    data_manipulator.standardize(L_im),  # ← 會被 normalize
    params_img_transf
)
```
- Training luminance: standardized (mean=0, std=1)
- Val/Test luminance: rescaled [0, 1]

#### PyTorch (目前):
```python
if self.apply_augmentation:
    luminance = self._apply_samplewise_normalization(luminance)
else:
    # luminance 保持在 [0, 1]
```

✅ **這部分目前是一致的**

### 3. **模型訓練配置**

| 項目 | TensorFlow | PyTorch | 一致性 |
|------|-----------|---------|--------|
| Optimizer | Adam (default lr=0.001) | Adam lr=0.001 | ✅ |
| Batch Size | 8 (default) | 8 (default) | ✅ |
| Loss Weights | L1=1.0, L2=1.0 | L1=1.0, L2=1.0 | ✅ |
| Training Augmentation | samplewise norm + flip | samplewise norm + flip | ✅ |
| Val/Test Augmentation | 只 rescale | 只 rescale | ✅ |

## 🔍 診斷問題分析

### One Batch Overfitting 測試結果:
- **200 iterations**: 16° (未收斂)
- **Loss 下降**: 0.98 → 0.15
- **結論**: 模型有在學習，但速度太慢

### 可能原因 (按優先順序):

#### 嫌疑人 1: 物理 Loss 與監督 Loss 矛盾 ⭐⭐⭐⭐⭐
**症狀**: 
- Training loss 下降但 angular error 卡住
- 模型在「數學公式要求」和「真實標籤」之間拉扯

**驗證方法**:
```python
# 測試 1: 只用 L1 (weight_luminance=0)
# 如果能快速收斂到 0° → 證明物理 Loss 是罪魁禍首
```

**可能原因**:
- Phong 模型太理想化 (假設完全 Lambertian 表面)
- 真實圖片有陰影、反光、材質變化
- 物理公式算出的「應該的亮度」與實際亮度不完全一致
- 導致模型為了滿足 L2 loss，犧牲了 L1 loss 的準確度

#### 嫌疑人 2: 座標系定義不一致 ⭐⭐⭐
**症狀**:
- 即使只用 L1 loss 也無法收斂
- Angular error 卡在固定角度 (例如 16°)

**驗證方法**:
```python
# 測試翻轉各軸:
targets[:, 0] *= -1  # X 軸
targets[:, 1] *= -1  # Y 軸
targets[:, 2] *= -1  # Z 軸
# 如果某個翻轉突然能收斂 → 座標系錯了
```

**可能原因**:
- DataLoader 讀取的座標系 vs 模型輸出的座標系不一致
- CSV 中的座標定義 vs 模型預測的座標定義不同

#### 嫌疑人 3: 訓練次數不夠 ⭐⭐
**症狀**:
- Loss 持續緩慢下降
- 沒有明顯的震盪或發散

**驗證方法**:
- 跑 500-1000 iterations
- 如果最終能收斂 → 只是需要更多訓練

## 📝 建議的診斷順序

### Step 1: 測試 Loss 矛盾 (最關鍵!)
```bash
python test_loss_diagnostic.py
```

預期結果:
- **測試 1.1** (只用 L1): 如果收斂 → 證明模型本身 OK
- **測試 1.3** (L1+L2): 如果不收斂 → 證明物理 Loss 有問題
- **測試 1.4** (L1=1.0, L2=0.1): 如果收斂 → 降低物理權重即可解決

### Step 2: 如果 Step 1 失敗，測試座標系
- 翻轉 X/Y/Z 軸看看是否改善

### Step 3: 檢查數據 Normalization
```python
# 確認 Training 時的輸入範圍
print("Image range:", image.min(), image.max())
print("Image mean:", image.mean())
print("Image std:", image.std())

# 應該約為:
# Training: range ≈ [-3, 3], mean ≈ 0, std ≈ 1
# Val/Test: range = [0, 1], mean ≈ 0.3-0.7
```

## 🎯 推薦解決方案

### 方案 A: 降低物理 Loss 權重 (最可能有效)
```python
# 在 train_light_normals_fusion.py
criterion = FusionLoss(weight_light=1.0, weight_luminance=0.1)  # 原本 1.0
```

**理由**: 
- 物理模型太理想化
- 真實數據不完全符合 Lambertian 假設
- 降低權重讓模型以「光照方向準確」為主要目標

### 方案 B: 完全移除物理 Loss (用於診斷)
```python
criterion = FusionLoss(weight_light=1.0, weight_luminance=0.0)
```

### 方案 C: 更精確的物理模型 (長期方案)
- 考慮加入 Specular 項
- 考慮陰影遮擋
- 使用可學習的渲染參數

## 📊 驗證標準

One Batch Overfitting 應該滿足:
- **50-100 iterations**: Angular error < 1°
- **200-300 iterations**: Angular error < 0.1°
- **500 iterations**: Angular error < 0.01°

如果達不到 → 系統設計有矛盾
