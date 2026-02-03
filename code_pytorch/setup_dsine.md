# 整合 DSINE 到專案

## 1. 安裝額外依賴

```bash
# DSINE 需要的額外套件
pip install geffnet
```

## 2. 下載 DSINE 權重

從 [Google Drive](https://drive.google.com/drive/folders/1t3LMJIIrSnCGwOEf53Cyg0lkSXd3M4Hm?usp=drive_link) 下載：

```
checkpoints/exp001_cvpr2024/dsine.pt
```

存放到：
```
d:/tsmc/LightNormalsEstimation/pretrained/dsine/dsine.pt
```

## 3. 下載 DSINE 程式碼

兩種方式：

**方式 A：作為 submodule（推薦）**
```bash
cd d:/tsmc/LightNormalsEstimation
git submodule add https://github.com/baegwangbin/DSINE.git external/DSINE
```

**方式 B：直接複製核心檔案**
只需要複製：
- `projects/dsine/models/` → 存到 `code_pytorch/external/dsine_models/`

## 4. 檔案結構

```
LightNormalsEstimation/
├── code_pytorch/
│   ├── models/
│   │   ├── fusion_network_dsine.py  ← 新建！DSINE + 你的 Light Network
│   │   ├── light_network_simple.py  ← 保留
│   │   └── ...
│   ├── external/
│   │   └── dsine_models/  ← DSINE 的模型定義
│   └── ...
├── pretrained/
│   └── dsine/
│       └── dsine.pt  ← DSINE 權重
└── ...
```
