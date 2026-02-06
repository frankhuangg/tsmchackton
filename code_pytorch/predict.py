import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import os

# --- 1. 引用你的模型架構 ---
try:
    from models.fusion_network_resnet import get_fusion_network_resnet
    from models.fusion_network_inception import get_fusion_network_inception
    from models.light_network_resnet import get_light_network_resnet
    from models.fusion_network_dsine_shadow import get_fusion_network_dsine_shadow
except ImportError as e:
    print("❌ 錯誤：找不到 models 資料夾。請確保 predict.py 與 models/ 在同一層目錄。" + str(e))

# ==========================================
# ⚙️ 設定區域 (請根據你的訓練參數修改這裡)
# ==========================================

# --- A. Our Model 設定 (黃色箭頭) ---
OUR_MODEL_PATH = "code_pytorch/models/our.pth" 
OUR_ARCHITECTURE = "shadow"  # "inception" 或 "resnet"
OUR_USE_FUSION = True

# --- B. Baseline Model 設定 (綠色箭頭) ---
# 請修改這裡為你 Baseline 模型的路徑
BASE_MODEL_PATH = "code_pytorch/models_fixed/baseline1.pth" 
BASE_ARCHITECTURE = "inception"    # 假設 Baseline 用的是 ResNet
BASE_USE_FUSION = True         # 假設 Baseline 沒有用 Fusion

# 通用設定
INPUT_SIZE = (144, 256)     
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ==========================================


# --- 2. 初始化模型 (全域變數) ---
print(f"🔄 正在初始化模型 (Device={DEVICE})...")

model_our = None
model_base = None

def _build_model(arch, use_fusion):
    """輔助函式：根據參數建立模型實例"""
    if use_fusion:
        if arch == "shadow":
            return get_fusion_network_dsine_shadow("code_pytorch/models/dsine.pt","code_pytorch/models/midas_v21_small_256.pt")
        elif arch == "inception":
            return get_fusion_network_inception()
        else:
            return get_fusion_network_resnet(pretrained=False)
    else:
        return get_light_network_resnet(input_channels=3, pretrained=False)

def _load_weights(model, path):
    """輔助函式：載入權重"""
    if os.path.exists(path):
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        model = model.to(DEVICE)
        model.eval()
        print(f"✅ 模型載入成功：{path}")
        return model
    else:
        print(f"⚠️ 警告：找不到模型檔案 {path}，將使用隨機權重。")
        model = model.to(DEVICE)
        model.eval()
        return model

def load_models():
    global model_our, model_base
    
    # 1. 載入 Our Model
    try:
        print(f"   -> Loading Our Model ({OUR_ARCHITECTURE})...")
        model_our = _build_model(OUR_ARCHITECTURE, OUR_USE_FUSION)
        model_our = _load_weights(model_our, OUR_MODEL_PATH)
    except Exception as e:
        print(f"❌ Our Model 載入失敗: {e}")
        model_our = None

    # 2. 載入 Baseline Model
    try:
        print(f"   -> Loading Baseline Model ({BASE_ARCHITECTURE})...")
        model_base = _build_model(BASE_ARCHITECTURE, BASE_USE_FUSION)
        model_base = _load_weights(model_base, BASE_MODEL_PATH)
    except Exception as e:
        print(f"❌ Baseline Model 載入失敗: {str(e)[0:1000]}")
        model_base = None

# 執行載入
load_models()


# --- 3. 定義圖片預處理 ---
transform_pipeline = transforms.Compose([
    transforms.Resize(INPUT_SIZE),
    transforms.ToTensor(),
    # transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) 
])

def _run_inference(model, input_tensor):
    """通用推論邏輯"""
    if model is None: return 0.0, 0.0, 1.0

    with torch.no_grad():
        output = model(input_tensor)
        
        if isinstance(output, dict):
            pred_vector = output['light']
        else:
            pred_vector = output
            
        pred_vector = pred_vector.cpu().numpy()[0]
    
    # 正規化
    norm = np.linalg.norm(pred_vector)
    if norm > 0:
        pred_vector = pred_vector / norm
        
    return float(pred_vector[0]), float(pred_vector[1]), float(pred_vector[2])


# --- 4. 預測介面 ---

def _setup_transforms(img_size):
    """
    Setup basic image transformations (resize only)
    Augmentation and normalization are applied in __getitem__
    to match TF ImageDataGenerator behavior
    """
    # 完全還原 TF 實作：只做 resize 和 rescale (ToTensor)
    # samplewise normalization 在 __getitem__ 中手動應用
    base_transform = transforms.Compose([
        transforms.Resize(img_size[::-1]),  # PIL uses (h, w)
        transforms.ToTensor(),  # Converts to [0, 1] and changes to (C, H, W)
    ])
    return base_transform

def _apply_samplewise_normalization(tensor):
    """
    Apply samplewise normalization matching TF ImageDataGenerator.standardize():
    1. Tensor is already in [0,1] from ToTensor() (matching rescale=1./255)
    2. samplewise_center: subtract mean of the tensor
    3. samplewise_std_normalization: divide by std of the tensor
    
    Args:
        tensor: (C, H, W) in range [0, 1]
    Returns:
        normalized tensor
    """
    # Calculate mean and std across all dimensions
    mean = tensor.mean()
    std = tensor.std()
    
    # Standardize: (x - mean) / std
    if std > 0:
        normalized = (tensor - mean) / std
    else:
        normalized = tensor - mean
        
    return normalized

def predict_vector(image_file):
    """
    主要接口：一次回傳兩個模型的預測結果
    回傳格式: (our_x, our_y, our_z, base_x, base_y, base_z)
    """
    try:
        # 讀取並預處理圖片
        
        # 1. 執行 Our Model 預測
        base_transform = _setup_transforms((256, 144))
        pil_image = Image.open(image_file).convert('RGB')
        image = base_transform(pil_image)
        image = _apply_samplewise_normalization(image)
        input_tensor = image.unsqueeze(0).to(DEVICE)
        ox, oy, oz = _run_inference(model_our, input_tensor)
        
        # image = Image.open(image_file).convert('RGB')
        # input_tensor = transform_pipeline(image).unsqueeze(0).to(DEVICE)
        # ox, oy, oz = _run_inference(model_our, input_tensor)
        
        # 2. 執行 Baseline Model 預測
        image = Image.open(image_file).convert('RGB')
        input_tensor = transform_pipeline(image).unsqueeze(0).to(DEVICE)
        bx, by, bz = _run_inference(model_base, input_tensor)
        
        return ox, oy, oz, bx, by, bz

    except Exception as e:
        print(f"預測過程發生錯誤: {e}")
        return 0.0, 0.0, 1.0, 0.0, 0.0, 1.0


# 如果你只想單獨跑 Baseline，也可以用這個
def predict_baseline_only(image_file):
    try:
        image = Image.open(image_file).convert('RGB')
        input_tensor = transform_pipeline(image).unsqueeze(0).to(DEVICE)
        return _run_inference(model_base, input_tensor)
    except Exception as e:
        print(f"Baseline 預測錯誤: {e}")
        return 0.0, 0.0, 1.0

if __name__ == "__main__":
    print("模型載入測試完成。請執行 app.py 啟動伺服器。")