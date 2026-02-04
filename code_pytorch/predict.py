import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import os

# --- 1. 引用你的模型架構 ---
# 這些 import 必須與你的資料夾結構 models/ 對應
try:
    from models.fusion_network_resnet import get_fusion_network_resnet
    from models.fusion_network_inception import get_fusion_network_inception
    from models.light_network_resnet import get_light_network_resnet
except ImportError:
    print("❌ 錯誤：找不到 models 資料夾。請確保 my_model.py 與 models/ 在同一層目錄。")

# ==========================================
# ⚙️ 設定區域 (請根據你的訓練參數修改這裡)
# ==========================================
# 請將此路徑改為你實際訓練好的 .pth 檔案路徑
MODEL_PATH = "models/best_model.pth" 

# 必須與訓練時的設定一致
ARCHITECTURE = "inception"  # 選項: "inception" 或 "resnet"
USE_FUSION = True           # 是否使用 Fusion Network (True/False)

# 圖片輸入尺寸 (Height, Width)
# 注意：你的測試腳本寫 img_size=(256, 144) 通常指 (W, H)
# 但 torchvision.transforms.Resize 吃的是 (H, W)
INPUT_SIZE = (144, 256)     

# 裝置設定
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ==========================================


# --- 2. 初始化模型 (全域變數，啟動伺服器時載入一次) ---
print(f"🔄 正在初始化模型: Arch={ARCHITECTURE}, Fusion={USE_FUSION}, Device={DEVICE}...")

model = None

def load_model():
    global model
    try:
        # 1. 實例化模型架構
        if USE_FUSION:
            if ARCHITECTURE == "inception":
                model = get_fusion_network_inception()
            else:
                model = get_fusion_network_resnet(pretrained=False)
        else:
            model = get_light_network_resnet(input_channels=3, pretrained=False)

        # 2. 載入權重
        if os.path.exists(MODEL_PATH):
            # 參考你的測試腳本，加入 weights_only=False 以相容舊版存檔
            checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
            
            # 處理 state_dict：有時候存檔是整個 dict，有時候直接是 state_dict
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
                
            model = model.to(DEVICE)
            model.eval() # 設定為推論模式
            print(f"✅ 模型載入成功：{MODEL_PATH}")
        else:
            print(f"⚠️ 警告：找不到模型檔案 {MODEL_PATH}")
            print("👉 系統將使用「隨機權重」的模型進行測試 (僅供除錯用)")
            model = model.to(DEVICE)
            model.eval()

    except Exception as e:
        print(f"❌ 模型載入嚴重失敗: {e}")
        model = None

# 執行載入
load_model()


# --- 3. 定義圖片預處理 (Transforms) ---
# 這裡模擬 DataLoader 的行為，但針對單張 PIL 圖片
transform_pipeline = transforms.Compose([
    transforms.Resize(INPUT_SIZE),  # Resize to (144, 256)
    transforms.ToTensor(),          # 轉為 Tensor 並歸一化到 [0, 1]
    # 如果你的訓練過程有加 Normalize，請解除下方註解並填入數值
    # transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) 
])


# --- 4. 核心預測函式 (供 app.py 呼叫) ---
def predict_vector(image_file):
    """
    接收圖片檔案 (FileStorage 或路徑)，回傳 (x, y, z)
    """
    global model
    
    if model is None:
        # 如果模型沒載入成功，回傳假資料避免當機
        return 0.0, 0.0, 1.0
    
    try:
        # 1. 讀取圖片並轉為 RGB (避免 PNG 透明通道問題)
        image = Image.open(image_file).convert('RGB')
        
        # 2. 預處理
        input_tensor = transform_pipeline(image)
        # 增加 Batch 維度: [C, H, W] -> [1, C, H, W]
        input_tensor = input_tensor.unsqueeze(0).to(DEVICE)
        
        # 3. 推論
        with torch.no_grad():
            output = model(input_tensor)
            
            # 4. 處理輸出格式
            # 你的測試腳本中，Fusion 模型輸出是 dict {'light': ...}
            if isinstance(output, dict):
                pred_vector = output['light']
            else:
                pred_vector = output
                
            # 轉回 numpy array
            pred_vector = pred_vector.cpu().numpy()[0] # 取 batch 第一筆 -> [x, y, z]
        
        # 5. 正規化向量 (L2 Norm)
        # 確保回傳的是單位向量
        norm = np.linalg.norm(pred_vector)
        if norm > 0:
            pred_vector = pred_vector / norm
            
        x, y, z = pred_vector
        
        # 回傳 Python float 格式 (JSON 序列化需要)
        return float(x), float(y), float(z)

    except Exception as e:
        print(f"預測過程發生錯誤: {e}")
        # 發生錯誤時回傳預設值
        return 0.0, 0.0, 1.0

# --- 本地測試區塊 ---
if __name__ == "__main__":
    print("請直接執行 app.py 來啟動伺服器。")
    print("若要測試此腳本，請修改 main 區塊載入一張圖片。")