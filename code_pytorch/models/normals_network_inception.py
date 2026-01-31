"""
PyTorch implementation of the original Inception-based Normals Network
Exactly matching the TensorFlow implementation in code/models/normals_network.py

Key design principles:
1. Multi-scale Inception modules (3x3, 5x5, 7x7, 11x11 parallel convolutions)
2. Hierarchical residual modules (Module1-4) with skip connections  
3. Lightweight design optimized for surface normal estimation

Channel flow calculation:
- MyInception(N1, [(k1,a1,b1), (k2,a2,b2), (k3,a3,b3)]) outputs: N1 + b1 + b2 + b3 channels
- Example: MyInception(32, [((3,3),32,32), ((5,5),32,32), ((7,7),32,32)]) → 32+32+32+32 = 128 channels
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MyInception(nn.Module):
    """
    Multi-scale Inception module
    
    Architecture:
    - Branch 1: 1x1 conv → N_channels1 outputs
    - Branch 2-N: 1x1 conv → kxk conv for each (filter_size, N_a, N_b) in conv_dims
    - Concatenate all branches
    
    Total output channels = N_channels1 + sum(N_b for each branch)
    """
    
    def __init__(self, in_channels, N_channels1, conv_dims):
        super(MyInception, self).__init__()
        
        # 1x1 conv branch
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, N_channels1, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(N_channels1, momentum=0.01),  # 修正：對應 TF momentum=0.99
            nn.ReLU(inplace=True)
        )
        
        # Parallel multi-scale branches
        self.hidden_layers = nn.ModuleList()
        for filter_size, N_channels_out_a, N_channels_out_b in conv_dims:
            pad_size = (filter_size[0] - 1) // 2
            
            branch = nn.Sequential(
                nn.Conv2d(in_channels, N_channels_out_a, kernel_size=1, stride=1, padding=0),
                nn.BatchNorm2d(N_channels_out_a, momentum=0.01),  # 修正：對應 TF momentum=0.99
                nn.ReLU(inplace=True),
                nn.Conv2d(N_channels_out_a, N_channels_out_b, 
                         kernel_size=filter_size, stride=1, padding=pad_size),
                nn.BatchNorm2d(N_channels_out_b, momentum=0.01),  # 修正：對應 TF momentum=0.99
                nn.ReLU(inplace=True)
            )
            self.hidden_layers.append(branch)
    
    def forward(self, x):
        outputs = [self.conv1(x)]
        for layer in self.hidden_layers:
            outputs.append(layer(x))
        return torch.cat(outputs, dim=1)


class Module4(nn.Module):
    """Innermost residual module (256 channels)"""
    
    def __init__(self):
        super(Module4, self).__init__()
        
        # Shallow path: 256 → 256 → 256
        self.layer1 = nn.Sequential(
            MyInception(256, 64, [((3,3), 32, 64), ((5,5), 32, 64), ((7,7), 32, 64)]),  # 64+64+64+64=256
            MyInception(256, 64, [((3,3), 32, 64), ((5,5), 32, 64), ((7,7), 32, 64)])   # 256
        )
        
        # Deep path: 256 → AvgPool → 256 → 256 → 256 → Upsample → 256
        self.layer2 = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2),
            MyInception(256, 64, [((3,3), 32, 64), ((5,5), 32, 64), ((7,7), 32, 64)]),  # 256
            MyInception(256, 64, [((3,3), 32, 64), ((5,5), 32, 64), ((7,7), 32, 64)]),  # 256
            MyInception(256, 64, [((3,3), 32, 64), ((5,5), 32, 64), ((7,7), 32, 64)]),  # 256
            nn.Upsample(scale_factor=2, mode='nearest')
        )
    
    def forward(self, x):
        return self.layer1(x) + self.layer2(x)


class Module3(nn.Module):
    """Residual module containing Module4 (256 channels)"""
    
    def __init__(self):
        super(Module3, self).__init__()
        
        self.module4 = Module4()
        
        # Shallow path: 256 → 256 → 256
        self.layer1 = nn.Sequential(
            MyInception(256, 64, [((3,3), 32, 64), ((5,5), 32, 64), ((7,7), 32, 64)]),  # 256
            MyInception(256, 64, [((3,3), 64, 64), ((7,7), 64, 64), ((11,11), 64, 64)])  # 256
        )
        
        # Deep path: 256 → AvgPool → 256 → 256 → Module4(256) → 256 → 256 → Upsample → 256
        self.layer2 = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2),
            MyInception(256, 64, [((3,3), 32, 64), ((5,5), 32, 64), ((7,7), 32, 64)]),  # 256
            MyInception(256, 64, [((3,3), 32, 64), ((5,5), 32, 64), ((7,7), 32, 64)]),  # 256
            self.module4,                                                                # 256
            MyInception(256, 64, [((3,3), 32, 64), ((5,5), 32, 64), ((7,7), 32, 64)]),  # 256
            MyInception(256, 64, [((3,3), 64, 64), ((7,7), 64, 64), ((11,11), 64, 64)]),  # 256
            nn.Upsample(scale_factor=2, mode='nearest')
        )
    
    def forward(self, x):
        return self.layer1(x) + self.layer2(x)


class Module2(nn.Module):
    """Residual module containing Module3 (128 → 128 channels)"""
    
    def __init__(self):
        super(Module2, self).__init__()
        
        self.module3 = Module3()
        
        # Deep path: 128 → MaxPool → 128 → 256 → Module3(256) → 256 → 128 → Upsample → 128
        self.layer1 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            MyInception(128, 32, [((3,3), 32, 32), ((5,5), 32, 32), ((7,7), 32, 32)]),  # 32+32+32+32=128
            MyInception(128, 64, [((3,3), 32, 64), ((5,5), 32, 64), ((7,7), 32, 64)]),  # 64+64+64+64=256
            self.module3,                                                                # 256
            MyInception(256, 64, [((3,3), 32, 64), ((5,5), 32, 64), ((7,7), 32, 64)]),  # 256
            MyInception(256, 32, [((3,3), 32, 32), ((5,5), 32, 32), ((7,7), 32, 32)]),  # 128
            nn.Upsample(scale_factor=2, mode='nearest')
        )
        
        # Shallow path: 128 → 128 → 128
        self.layer2 = nn.Sequential(
            MyInception(128, 32, [((3,3), 32, 32), ((5,5), 32, 32), ((7,7), 32, 32)]),  # 128
            MyInception(128, 32, [((3,3), 64, 32), ((7,7), 64, 32), ((11,11), 64, 32)])  # 32+32+32+32=128
        )
    
    def forward(self, x):
        return self.layer1(x) + self.layer2(x)


class Module1(nn.Module):
    """Outermost residual module (128 → 64 channels)"""
    
    def __init__(self):
        super(Module1, self).__init__()
        
        self.module2 = Module2()
        
        # Deep path: 128 → MaxPool → 128 → 128 → Module2(128) → 128 → 64 → Upsample → 64
        self.layer1 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            MyInception(128, 32, [((3,3), 32, 32), ((5,5), 32, 32), ((7,7), 32, 32)]),  # 128
            MyInception(128, 32, [((3,3), 32, 32), ((5,5), 32, 32), ((7,7), 32, 32)]),  # 128
            self.module2,                                                                # 128
            MyInception(128, 32, [((3,3), 64, 32), ((5,5), 64, 32), ((7,7), 64, 32)]),  # 128
            MyInception(128, 16, [((3,3), 32, 16), ((7,7), 32, 16), ((11,11), 32, 16)]),  # 16+16+16+16=64
            nn.Upsample(scale_factor=2, mode='nearest')
        )
        
        # Shallow path: 128 → 64
        self.layer2 = nn.Sequential(
            MyInception(128, 16, [((3,3), 64, 16), ((7,7), 64, 16), ((11,11), 64, 16)])  # 64
        )
    
    def forward(self, x):
        return self.layer1(x) + self.layer2(x)


class NormalsNetworkInception(nn.Module):
    """
    Complete Normals Network using Inception modules
    
    Pipeline:
    Input (3, H, W) → Conv 7x7 (128 channels) → Module1 (64 channels) → Conv 3x3 (3 channels) → Output
    """
    
    def __init__(self):
        super(NormalsNetworkInception, self).__init__()
        
        # Initial conv: 3 → 128 channels
        self.initial_conv = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm2d(128, momentum=0.01),  # 修正：對應 TF momentum=0.99
            nn.ReLU(inplace=True)
        )
        
        # Hierarchical modules: 128 → 64 channels
        self.module1 = Module1()
        
        # Final conv: 64 → 3 channels (Nx, Ny, Nz)
        self.final_conv = nn.Conv2d(64, 3, kernel_size=3, stride=1, padding=1)
    
    def forward(self, x):
        x = self.initial_conv(x)
        x = self.module1(x)
        normals = self.final_conv(x)
        return normals


def get_normals_network_inception(pretrained_weights_file=None):
    """Create Inception-based Normals Network"""
    model = NormalsNetworkInception()
    
    if pretrained_weights_file:
        state_dict = torch.load(pretrained_weights_file, map_location='cpu')
        model.load_state_dict(state_dict)
        print(f"Loaded weights from {pretrained_weights_file}")
    
    return model


if __name__ == "__main__":
    # Test the network
    model = get_normals_network_inception()
    
    # Test with TF input size (144x256)
    dummy_input = torch.randn(2, 3, 144, 256)
    output = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
