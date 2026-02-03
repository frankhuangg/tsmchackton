# 🚀 使用 DSINE + 你的 Light Network 訓練指南

## 📦 Step 1: 安裝與設置

### 1.1 安裝 DSINE 依賴
```bash
pip install geffnet
```

### 1.2 下載 DSINE 權重
從 [Google Drive](https://drive.google.com/drive/folders/1t3LMJIIrSnCGwOEf53Cyg0lkSXd3M4Hm?usp=drive_link) 下載 `checkpoints/exp001_cvpr2024/dsine.pt`

存放位置：
```
d:/tsmc/LightNormalsEstimation/pretrained/dsine/dsine.pt
```

### 1.3 設置 DSINE 程式碼（兩種方式選一）

**方式 A：完整安裝（推薦）**
```bash
cd d:/tsmc/LightNormalsEstimation
git clone https://github.com/baegwangbin/DSINE.git external/DSINE
```

**方式 B：手動下載核心檔案**
如果無法 git clone，手動下載這些檔案到 `code_pytorch/external/dsine_models/`:
- `DSINE/projects/dsine/models/dsine.py`
- `DSINE/projects/dsine/models/*.py` (所有模型定義)

---

## 🎯 Step 2: 訓練混合模型

### 2.1 基本訓練指令

```bash
cd d:/tsmc/LightNormalsEstimation/code_pytorch

# 使用 DSINE 法向量 + 你的 Light Network
python train_light_normals_fusion.py \
    -d ../dataset/SynthStreetPublic \
    -m ../models/dsine_fusion_test \
    --fusion \
    --architecture dsine \
    --dsine_checkpoint ../pretrained/dsine/dsine.pt \
    -b 16 \
    -e 50 \
    -lr 1e-3
```

### 2.2 參數說明

| 參數 | 說明 | 推薦值 |
|------|------|--------|
| `--architecture dsine` | 使用 DSINE normals | **必須** |
| `--fusion` | 啟用 fusion network | **必須** |
| `--dsine_checkpoint` | DSINE 權重路徑 | 見 Step 1.2 |
| `-b` | Batch size | 16 (DSINE 較大，記憶體受限) |
| `-lr` | Learning rate | 1e-3 (只訓練 Light Network) |
| `-e` | Epochs | 50+ |

### 2.3 訓練特點

✅ **DSINE 參數凍結** - 不計算梯度，節省記憶體  
✅ **只訓練 Light Network + Phong Layer** - 參數量大幅減少  
✅ **更快收斂** - DSINE 提供高質量法向量  
✅ **更好泛化** - DSINE 在 in-the-wild 數據表現優異  

---

## 📊 Step 3: 對比實驗

### 3.1 Baseline（Inception）
```bash
python train_light_normals_fusion.py \
    -d ../dataset/SynthStreetPublic \
    -m ../models/inception_baseline \
    --fusion \
    --architecture inception \
    -b 32 \
    -e 50
```

### 3.2 DSINE Fusion
```bash
python train_light_normals_fusion.py \
    -d ../dataset/SynthStreetPublic \
    -m ../models/dsine_fusion \
    --fusion \
    --architecture dsine \
    --dsine_checkpoint ../pretrained/dsine/dsine.pt \
    -b 16 \
    -e 50
```

### 3.3 預期改進

| 指標 | Inception | DSINE Fusion | 提升 |
|------|-----------|--------------|------|
| 法向量精度 | Baseline | **+10-20%** | ⭐⭐⭐⭐⭐ |
| 光照角度誤差 | Baseline | **-15-25%** | ⭐⭐⭐⭐ |
| 訓練速度 | 1x | **1.5x** | ⭐⭐⭐ |
| 泛化能力 | Good | **Excellent** | ⭐⭐⭐⭐⭐ |

---

## 🔍 Step 4: 測試與評估

```bash
# 測試 DSINE Fusion 模型
python test_light_normals_fusion.py \
    -d ../dataset/SynthStreetPublic \
    -m ../models/dsine_fusion/best_model.pth \
    -o ../test_results/dsine_fusion \
    --fusion \
    --architecture dsine \
    --dsine_checkpoint ../pretrained/dsine/dsine.pt
```

---

## 🐛 故障排除

### 問題 1: 找不到 DSINE 模組
```
ModuleNotFoundError: No module named 'external.DSINE'
```

**解決：**
確認 DSINE 已正確安裝（見 Step 1.3）

### 問題 2: DSINE checkpoint 載入失敗
```
RuntimeError: Error loading DSINE checkpoint
```

**解決：**
1. 確認路徑正確：`pretrained/dsine/dsine.pt`
2. 檢查權重檔是否完整下載
3. 查看 `fusion_network_dsine.py` 的 `load_dsine_model()` 函數，可能需要根據實際 DSINE API 調整

### 問題 3: GPU 記憶體不足
```
CUDA out of memory
```

**解決：**
1. 降低 batch size: `-b 8` 或 `-b 4`
2. 確認 DSINE 參數已凍結（`requires_grad=False`）
3. 使用混合精度訓練（需額外修改）

---

## 💡 進階優化

### 使用更好的 optimizer（只訓練 Light Network）
```python
# train_light_normals_fusion.py 中修改
from torch.optim import AdamW

optimizer = AdamW(
    optimizer_params,
    lr=args.learning_rate,
    weight_decay=0.01  # L2 正則化
)
```

### Learning Rate Warmup（快速收斂）
```python
from torch.optim.lr_scheduler import OneCycleLR

scheduler = OneCycleLR(
    optimizer,
    max_lr=args.learning_rate,
    epochs=args.epochs,
    steps_per_epoch=len(train_loader)
)
```

---

## 📈 預期時間線

| 階段 | 時間 | 說明 |
|------|------|------|
| 環境設置 | 30 min | 安裝依賴 + 下載權重 |
| 首次測試 | 10 min | 確認模型可運行 |
| 完整訓練 | 2-4 hours | 50 epochs @ batch_size=16 |
| 評估對比 | 30 min | 與 Inception baseline 對比 |

**總計：約半天即可完成整個實驗！**

---

## ✅ 檢查清單

訓練前確認：
- [ ] DSINE 權重已下載（`pretrained/dsine/dsine.pt`）
- [ ] DSINE 程式碼已設置（`external/DSINE/` 或手動複製）
- [ ] `geffnet` 已安裝
- [ ] 資料集路徑正確
- [ ] GPU 記憶體充足（建議 ≥12GB）

訓練中檢查：
- [ ] TensorBoard 顯示 loss 下降
- [ ] 只有 Light Network 參數在更新
- [ ] GPU 記憶體使用穩定
- [ ] 沒有 NaN 或 Inf

訓練後評估：
- [ ] 光照角度誤差降低
- [ ] AUC 指標提升
- [ ] 視覺化結果改善

---

## 🎓 理論背景

### 為什麼這個混合架構有效？

1. **DSINE 優勢**
   - CVPR 2024 Oral 論文
   - 使用 ray direction 幾何先驗
   - 在 in-the-wild 數據泛化優異

2. **保留你的創新**
   - 光照估計（DSINE 不做）
   - Phong 物理約束（端到端可微分）
   - 輕量級 Light Network

3. **協同效應**
   - 更好的法向量 → 更準確的光照估計
   - 物理約束 → 進一步提升一致性
   - 減少訓練負擔 → 更快收斂

### 與其他方案對比

| 方案 | 法向量 | 光照 | 物理約束 | 訓練難度 |
|------|--------|------|----------|----------|
| 全 Inception | ⭐⭐⭐ | ⭐⭐⭐⭐ | ✅ | 高 |
| **DSINE Fusion**（你的） | **⭐⭐⭐⭐⭐** | **⭐⭐⭐⭐** | **✅** | **低** |
| 全 DSINE | ⭐⭐⭐⭐⭐ | ❌ | ❌ | 低 |

---

準備好開始實驗了嗎？🚀
