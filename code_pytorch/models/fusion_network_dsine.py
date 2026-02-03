"""
Fusion Network using DSINE for normals + custom Light Network
Architecture:
    RGB → DSINE (pretrained, frozen) → Surface Normals
    RGB + Normals → Light Network → Light Direction
    (Normals, Light) → Phong Layer → Luminance
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import os
import sys

try:
    from .light_network_simple import get_light_network_simple
except ImportError:
    from light_network_simple import get_light_network_simple


def load_dsine_model(checkpoint_path, device='cuda'):
    """
    載入預訓練的 DSINE 模型
    
    Args:
        checkpoint_path: DSINE 權重檔路徑 (dsine.pt)
        device: 設備
        
    Returns:
        model: DSINE 模型（凍結參數）
    """
    try:
        # 使用 torch.hub 載入 DSINE
        print(f"Loading DSINE from torch.hub...")
        
        # 保存當前工作目錄，避免 torch.hub 找到專案的 models 資料夾
        original_cwd = os.getcwd()
        
        try:
            # 切換到 temp 目錄，確保沒有 models 資料夾干擾
            import tempfile
            temp_dir = tempfile.gettempdir()
            os.chdir(temp_dir)
            
            # 現在 torch.hub 的 `from models import dsine` 會找到正確的 DSINE models
            model = torch.hub.load("hugoycj/DSINE-hub", "DSINE", 
                                   local_file_path=checkpoint_path, 
                                   trust_repo=True)
        finally:
            # 恢復原工作目錄
            os.chdir(original_cwd)
        
        # DSINE hub 返回的是 Predictor 對象，不需要 eval()
        # model.eval()  # Predictor 沒有這個方法
        
        # 凍結 DSINE 參數（如果有的話）
        if hasattr(model, 'model'):
            for param in model.model.parameters():
                param.requires_grad = False
        
        print(f"✅ Loaded DSINE from {checkpoint_path} (frozen)")
        
        # 將模型移到設備（Predictor 可能已經處理了設備）
        if hasattr(model, 'to'):
            model = model.to(device)
        elif hasattr(model, 'model'):
            model.model = model.model.to(device)
        
        return model
        
    except Exception as e:
        print(f"❌ Error loading DSINE: {e}")
        print("ℹ️  Troubleshooting:")
        print("   1. Make sure checkpoint file exists at:", checkpoint_path)
        print("   2. Download from: https://drive.google.com/drive/folders/1t3LMJIIrSnCGwOEf53Cyg0lkSXd3M4Hm")
        print("   3. Install: pip install geffnet")
        raise


class DSINENormalsWrapper(nn.Module):
    """
    Wrapper for DSINE model to match our interface
    DSINE 輸入需要相機內參，這個 wrapper 處理轉換
    """
    
    def __init__(self, dsine_model):
        super(DSINENormalsWrapper, self).__init__()
        self.dsine = dsine_model
        
    def forward(self, rgb, intrinsics=None):
        """
        Args:
            rgb: (B, 3, H, W) in range [0, 1] (after ToTensor)
            intrinsics: (B, 4) - [fx, fy, cx, cy] or None
            
        Returns:
            normals: (B, 3, H, W) - normalized surface normals
        """
        B, _, H, W = rgb.shape
        
        # DSINE 需要 intrinsics
        # 如果沒有提供，假設 60° FOV
        if intrinsics is None:
            fx = fy = W / (2 * torch.tan(torch.tensor(60.0 * 3.14159 / 180 / 2)))
            cx = W / 2.0
            cy = H / 2.0
            intrinsics = torch.tensor([[fx, fy, cx, cy]] * B, 
                                     dtype=rgb.dtype, device=rgb.device)
        
        # DSINE 推理（已凍結，不計算梯度）
        with torch.no_grad():
            # DSINE hub Predictor 使用 infer_cv2 方法
            # 輸入需要轉換為 BGR numpy (HWC, uint8) 格式
            if hasattr(self.dsine, 'infer_cv2'):
                import cv2
                # 轉換 batch 到 list of images
                normals_list = []
                for i in range(B):
                    # Tensor (CHW, RGB) -> Numpy (HWC, BGR, uint8)
                    img_tensor = rgb[i].cpu()  # 移到 CPU
                    img_np = (img_tensor.permute(1, 2, 0).numpy() * 255).astype('uint8')
                    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                    
                    # DSINE 推理 - 返回 (1, 3, H, W) 格式
                    normal_tensor = self.dsine.infer_cv2(img_bgr)  # (1, 3, H, W)
                    
                    # Squeeze 掉 batch 維度
                    if isinstance(normal_tensor, torch.Tensor):
                        if normal_tensor.ndim == 4:
                            normal_tensor = normal_tensor.squeeze(0)  # (3, H, W)
                    else:
                        raise TypeError(f"Expected torch.Tensor from DSINE, got {type(normal_tensor)}")
                    
                    normals_list.append(normal_tensor)
                
                # Stack 並移回原設備
                normals = torch.stack(normals_list, dim=0).to(rgb.device)  # (B, 3, H, W)
            else:
                # Fallback: 使用 infer_tensor
                if hasattr(self.dsine, 'infer_tensor'):
                    normals = self.dsine.infer_tensor(rgb, intrinsics)
                    if isinstance(normals, list):
                        normals = normals[-1]
                else:
                    raise NotImplementedError("DSINE Predictor needs infer_cv2 or infer_tensor method")
        
        # 確保輸出在 [-1, 1] 範圍並正規化
        normals = F.normalize(normals, p=2, dim=1)
        
        return normals


class DepthDotProduct(nn.Module):
    """
    物理約束層：Phong reflection model
    與原 fusion_network_inception.py 相同
    """
    
    def __init__(self):
        super(DepthDotProduct, self).__init__()
        self.b = nn.Parameter(torch.tensor([0.5, 0.1], dtype=torch.float32))
    
    def forward(self, normals, light):
        """
        Args:
            normals: Surface normals (batch, 3, H, W)
            light: Light direction (batch, 3)
            
        Returns:
            luminance: Predicted luminance (batch, 1, H, W)
        """
        light_expanded = light.unsqueeze(-1).unsqueeze(-1)
        dot_product = torch.sum(normals * light_expanded, dim=1, keepdim=True)
        
        albedo = torch.abs(self.b[0])
        ambient = torch.abs(self.b[1])
        dot_product_relu = F.relu(dot_product)
        luminance = albedo * dot_product_relu + ambient
        luminance = F.relu(luminance)
        
        return luminance


class FusionNetworkDSINE(nn.Module):
    """
    Fusion Network: DSINE (normals) + Custom Light Network
    
    優勢：
    - DSINE 提供 SOTA 法向量估計
    - 保留原有的光照估計與物理約束
    - 減少需要訓練的參數（DSINE 凍結）
    """
    
    def __init__(self, dsine_checkpoint_path, device='cuda'):
        super(FusionNetworkDSINE, self).__init__()
        
        self.device = device
        
        # 載入預訓練 DSINE（凍結）
        dsine_model = load_dsine_model(dsine_checkpoint_path, device)
        self.normals_net = DSINENormalsWrapper(dsine_model)
        
        # 你的 Light Network（需要訓練）
        self.light_net = get_light_network_simple().to(device)
        
        # 物理約束層（需要訓練）
        self.phong_layer = DepthDotProduct().to(device)
        
        print("✅ FusionNetworkDSINE initialized")
        print(f"   - Normals: DSINE (frozen)")
        print(f"   - Light: Custom network (trainable)")
        print(f"   - Physics: Phong layer (trainable)")
    
    def forward(self, rgb, intrinsics=None):
        """
        Args:
            rgb: RGB image (batch, 3, H, W)
            intrinsics: Camera intrinsics (batch, 4) - [fx, fy, cx, cy]
            
        Returns:
            Dictionary containing:
                - 'light': predicted light direction (batch, 3)
                - 'normals': predicted surface normals (batch, 3, H, W)
                - 'luminance': predicted luminance map (batch, 1, H, W)
        """
        # Step 1: DSINE 預測法向量（不計算梯度）
        normals_raw = self.normals_net(rgb, intrinsics)
        
        # Debug: 確認形狀
        if normals_raw.shape[1] != 3:
            raise ValueError(f"Normals shape mismatch: expected (B, 3, H, W), got {normals_raw.shape}")
        
        # Step 2: Concatenate RGB and normals for light network  
        rgb_normals = torch.cat([rgb, normals_raw], dim=1)  # (batch, 6, H, W)
        
        # Step 3: 預測光照方向
        light = self.light_net(rgb_normals)
        
        # Step 4: 正規化法向量
        normals_normalized = F.normalize(normals_raw, p=2, dim=1)
        
        # Step 5: 計算 luminance
        luminance = self.phong_layer(normals_normalized, light)
        
        return {
            'light': light,
            'normals': normals_normalized,
            'luminance': luminance
        }
    
    def get_trainable_parameters(self):
        """只返回需要訓練的參數（Light Network + Phong Layer）"""
        trainable_params = []
        trainable_params.extend(self.light_net.parameters())
        trainable_params.extend(self.phong_layer.parameters())
        return trainable_params
    
    def unfreeze_dsine(self, unfreeze_ratio=1.0):
        """
        解凍 DSINE 模型以進行微調
        
        Args:
            unfreeze_ratio: 解凍比例 (0.0-1.0)
                           0.0 = 全部凍結
                           0.5 = 解凍後 50% 的層
                           1.0 = 全部解凍
        
        Returns:
            unfrozen_params: 解凍的參數列表
        """
        if not hasattr(self.normals_net.dsine, 'model'):
            print("⚠️  Warning: DSINE model structure not found, skipping unfreeze")
            return []
        
        dsine_model = self.normals_net.dsine.model
        all_params = list(dsine_model.parameters())
        total_layers = len(all_params)
        
        # 計算要解凍的層數（從後往前）
        num_unfreeze = int(total_layers * unfreeze_ratio)
        
        if num_unfreeze == 0:
            print("🔒 DSINE remains fully frozen")
            return []
        
        # 解凍後面的層
        unfrozen_params = []
        for i, param in enumerate(all_params):
            if i >= (total_layers - num_unfreeze):
                param.requires_grad = True
                unfrozen_params.append(param)
        
        print(f"🔓 DSINE unfrozen: {num_unfreeze}/{total_layers} layers ({unfreeze_ratio*100:.0f}%)")
        return unfrozen_params
    
    def freeze_dsine(self):
        """重新凍結 DSINE 模型"""
        if hasattr(self.normals_net.dsine, 'model'):
            for param in self.normals_net.dsine.model.parameters():
                param.requires_grad = False
            print("🔒 DSINE frozen")
    
    def get_all_trainable_parameters(self):
        """返回所有可訓練的參數（包括已解凍的 DSINE）"""
        return [p for p in self.parameters() if p.requires_grad]


def get_fusion_network_dsine(dsine_checkpoint_path, device='cuda'):
    """
    創建 DSINE Fusion Network
    
    Args:
        dsine_checkpoint_path: DSINE 權重路徑
        device: 設備
        
    Returns:
        model: FusionNetworkDSINE instance
    """
    return FusionNetworkDSINE(dsine_checkpoint_path, device)


if __name__ == "__main__":
    # 測試
    print("Testing FusionNetworkDSINE...")
    
    # 假設 DSINE checkpoint 在這裡
    checkpoint_path = "../../pretrained/dsine/dsine.pt"
    
    # 使用 CUDA（如果可用）
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    try:
        model = get_fusion_network_dsine(checkpoint_path, device=device)
        
        # 測試輸入 - 確保在正確設備上
        dummy_input = torch.randn(2, 3, 144, 256).to(device)
        dummy_intrinsics = torch.tensor([[256/2, 256/2, 256/2, 144/2]] * 2).to(device)
        
        outputs = model(dummy_input, dummy_intrinsics)
        
        print(f"\n✅ Test passed!")
        print(f"Input shape: {dummy_input.shape}")
        print(f"Light output shape: {outputs['light'].shape}")
        print(f"Normals output shape: {outputs['normals'].shape}")
        print(f"Luminance output shape: {outputs['luminance'].shape}")
        
        # 計算可訓練參數
        trainable_params = sum(p.numel() for p in model.get_trainable_parameters())
        total_params = sum(p.numel() for p in model.parameters() if hasattr(p, 'numel'))
        print(f"\nTrainable parameters: {trainable_params:,}")
        print(f"Total parameters (Light+Phong): {total_params:,}")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        print("ℹ️  Make sure DSINE is properly installed and checkpoint exists")
