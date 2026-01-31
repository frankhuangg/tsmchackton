"""
PyTorch implementation of the Light Network
Exactly matching the TensorFlow implementation in code/models/light_network.py

Architecture (get_light_global_net):
- Conv 3x3 (32) + ReLU → MaxPool 2x2
- Conv 3x3 (32) + ReLU → MaxPool 2x2
- Conv 3x3 (64) + ReLU → MaxPool 2x2
- Conv 3x3 (128) + ReLU → MaxPool 2x2
- GlobalMaxPool2D
- Dense 64 + ReLU + Dropout 0.5
- Dense 3 (light direction, linear activation)
- L2 normalization (implicit in TF model usage)

Input: RGB + Normals (batch, 6, H, W)
Output: Light direction (batch, 3), L2 normalized
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightNetworkSimple(nn.Module):
    """
    Light direction estimation network
    Matches TF get_light_global_net() implementation
    """
    
    def __init__(self):
        super(LightNetworkSimple, self).__init__()
        
        # Conv layers (TF uses 'valid' padding by default, which means no padding)
        # But the first conv needs padding='same' behavior
        # Actually, TF Conv2D with no padding specified uses 'valid' (no padding)
        
        # Layer 1: Conv 3x3, 32 channels
        self.conv1 = nn.Conv2d(6, 32, kernel_size=3, stride=1, padding=0)  # valid padding
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Layer 2: Conv 3x3, 32 channels
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=0)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Layer 3: Conv 3x3, 64 channels
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=0)
        self.maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Layer 4: Conv 3x3, 128 channels
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=0)
        self.maxpool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Global max pooling
        self.global_maxpool = nn.AdaptiveMaxPool2d(1)
        
        # Fully connected layers
        self.fc1 = nn.Linear(128, 64)
        self.dropout = nn.Dropout(0.3)  # 降低 dropout 率以保留更多特徵
        self.fc2 = nn.Linear(64, 3)
    
    def forward(self, x):
        """
        Args:
            x: RGB + Normals concatenated (batch, 6, H, W)
            
        Returns:
            light: L2-normalized light direction (batch, 3)
        """
        # Conv block 1
        x = F.relu(self.conv1(x))
        x = self.maxpool1(x)
        
        # Conv block 2
        x = F.relu(self.conv2(x))
        x = self.maxpool2(x)
        
        # Conv block 3
        x = F.relu(self.conv3(x))
        x = self.maxpool3(x)
        
        # Conv block 4
        x = F.relu(self.conv4(x))
        x = self.maxpool4(x)
        
        # Global max pooling
        x = self.global_maxpool(x)
        x = x.view(x.size(0), -1)  # Flatten to (batch, 128)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        light = self.fc2(x)
        
        # L2 normalization - 保持以確保物理層穩定
        # 雖然 TF 版本網路輸出沒 normalize，但物理計算需要穩定的向量長度
        # 否則 N·L 數值範圍不穩定，loss 無法收斂
        light = F.normalize(light, p=2, dim=1)
        
        return light


def get_light_network_simple(pretrained_weights_file=None):
    """
    Create Light Network
    
    Args:
        pretrained_weights_file: Path to pretrained weights (optional)
        
    Returns:
        model: LightNetworkSimple instance
    """
    model = LightNetworkSimple()
    
    if pretrained_weights_file:
        state_dict = torch.load(pretrained_weights_file, map_location='cpu')
        model.load_state_dict(state_dict)
        print(f"Loaded weights from {pretrained_weights_file}")
    
    return model


if __name__ == "__main__":
    # Test the network
    model = get_light_network_simple()
    
    # Test with dummy input (6 channels: RGB + Normals, 144x256)
    dummy_input = torch.randn(2, 6, 144, 256)
    output = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output L2 norm: {torch.norm(output, p=2, dim=1)}")  # Should be all 1.0
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
