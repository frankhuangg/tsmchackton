"""
ConvNeXt-based Normals Network  
Uses pretrained ConvNeXt-Tiny encoder with hierarchical multi-scale decoder
Designed to replace Inception Normals Network with modern CNN architecture

Architecture:
- Encoder: ConvNeXt-Tiny (ImageNet-1K/22K pretrained)
- Decoder: Multi-scale feature fusion with progressive upsampling
- Output: Dense surface normal prediction (3, H, W)

Key advantages:
- Modern CNN with ViT-like performance but flexible input sizes
- Hierarchical feature extraction (similar to Inception multi-scale)
- Strong ImageNet pretraining for outdoor scene understanding
- No input size restrictions (unlike Swin Transformer)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError:
    raise ImportError("Please install timm: pip install timm")


class ConvBNReLU(nn.Module):
    """Convenience block for Conv + BN + ReLU"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


class UpsampleBlock(nn.Module):
    """Upsampling block with skip connection fusion"""
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # Fusion: concatenate upsampled + skip, then refine
        self.refine = nn.Sequential(
            ConvBNReLU(out_channels + skip_channels, out_channels, 3, 1, 1),
            ConvBNReLU(out_channels, out_channels, 3, 1, 1)
        )
    
    def forward(self, x, skip):
        x = self.upsample(x)
        # Match spatial dimensions if needed
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.refine(x)
        return x


class ConvNeXtNormalsNetwork(nn.Module):
    """
    ConvNeXt-based Surface Normals Estimation
    
    Encoder: ConvNeXt-Tiny with 4 hierarchical stages
    - Stage 0: 96 channels,  H/4  x W/4
    - Stage 1: 192 channels, H/8  x W/8
    - Stage 2: 384 channels, H/16 x W/16
    - Stage 3: 768 channels, H/32 x W/32
    
    Decoder: Progressive upsampling with skip connections
    - Up1: 768 + 384 → 384 (H/16)
    - Up2: 384 + 192 → 192 (H/8)
    - Up3: 192 + 96  → 96  (H/4)
    - Up4: 96  → 64  → 3   (H/1)
    """
    
    def __init__(self, pretrained=True, img_size=(256, 144)):
        super().__init__()
        
        self.img_size = img_size  # Store for reference
        
        # Use ConvNeXt instead of Swin for flexible input sizes
        # ConvNeXt is modern CNN with performance close to ViT but without size restrictions
        self.encoder = timm.create_model(
            'convnext_tiny',
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3)  # 4 stages
        )
        
        # ConvNeXt-Tiny feature dimensions: [96, 192, 384, 768]
        self.feature_dims = [96, 192, 384, 768]
        
        # Decoder: Progressive upsampling
        # Up1: 768 + 384 → 384 (H/16)
        self.up1 = UpsampleBlock(self.feature_dims[3], self.feature_dims[2], 384)
        
        # Up2: 384 + 192 → 192 (H/8)
        self.up2 = UpsampleBlock(384, self.feature_dims[1], 192)
        
        # Up3: 192 + 96 → 96 (H/4)
        self.up3 = UpsampleBlock(192, self.feature_dims[0], 96)
        
        # Final upsampling to original resolution (H/4 → H/1)
        # Use Conv + Upsample for better control of output size
        self.final_conv = nn.Sequential(
            ConvBNReLU(96, 64, 3, 1, 1),
            ConvBNReLU(64, 64, 3, 1, 1),
            nn.Conv2d(64, 3, kernel_size=1)  # Output 3 channels (x, y, z normals)
        )
    
    def forward(self, x):
        """
        Args:
            x: RGB image (batch, 3, H, W)
        
        Returns:
            normals: Surface normals (batch, 3, H, W) - NOT normalized
        """
        H, W = x.shape[2], x.shape[3]
        
        # Encoder: extract multi-scale features
        features = self.encoder(x)
        f0, f1, f2, f3 = features  # [H/4, H/8, H/16, H/32]
        
        # Decoder: progressive upsampling with skip connections
        x = self.up1(f3, f2)  # H/16
        x = self.up2(x, f1)   # H/8
        x = self.up3(x, f0)   # H/4
        
        # Final processing
        normals = self.final_conv(x)
        
        # Upsample to match input resolution (handle dynamic sizes)
        if normals.shape[2:] != (H, W):
            normals = F.interpolate(normals, size=(H, W), mode='bilinear', align_corners=False)
        
        return normals
        normals = F.interpolate(normals, size=(H, W), mode='bilinear', align_corners=False)
        
        return normals


def get_normals_network_swin(pretrained=True, pretrained_weights=None, img_size=(256, 144)):
    """
    Create ConvNeXt-based Normals Network
    
    Args:
        pretrained: Use ImageNet pretrained encoder (default: True)
        pretrained_weights: Path to custom pretrained weights (optional)
        img_size: Input image size (H, W) - informational only
    
    Returns:
        model: ConvNeXtNormalsNetwork instance
    """
    model = ConvNeXtNormalsNetwork(pretrained=pretrained, img_size=img_size)
    
    if pretrained_weights:
        print(f"Loading pretrained Normals Network from {pretrained_weights}")
        checkpoint = torch.load(pretrained_weights, map_location='cpu', weights_only=False)
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    
    return model


if __name__ == "__main__":
    # Test the network
    print("Testing ConvNeXt Normals Network...")
    
    model = get_normals_network_swin(pretrained=False, img_size=(256, 144))
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 256, 144)
    output = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected: (2, 3, 256, 144)")
    
    assert output.shape == (2, 3, 256, 144), "Output shape mismatch!"
    print("✓ Test passed!")
