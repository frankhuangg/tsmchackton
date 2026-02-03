"""
Fusion Network using Swin Transformer for normals + custom Light Network
Architecture:
    RGB → Swin Normals Network → Surface Normals
    RGB + Normals → Light Network → Light Direction
    (Normals, Light) → Phong Layer → Luminance

Design Goals:
- Replace Inception Normals with Swin-Tiny for better global context
- Keep proven Light Network + Phong Layer architecture
- Target: < 2° mean angular error
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .normals_network_swin import get_normals_network_swin
    from .light_network_simple import get_light_network_simple
except ImportError:
    from normals_network_swin import get_normals_network_swin
    from light_network_simple import get_light_network_simple


class DepthDotProduct(nn.Module):
    """
    Physical constraint layer: Phong reflection model
    Computes: albedo * max(N·L, 0) + ambient
    """
    
    def __init__(self):
        super(DepthDotProduct, self).__init__()
        # Learnable parameters: [albedo, ambient]
        self.b = nn.Parameter(torch.tensor([0.5, 0.1], dtype=torch.float32))
    
    def forward(self, normals, light):
        """
        Args:
            normals: Surface normals (batch, 3, H, W)
            light: Light direction (batch, 3)
            
        Returns:
            luminance: Predicted luminance (batch, 1, H, W)
        """
        # Expand light to (batch, 3, 1, 1) for broadcasting
        light_expanded = light.unsqueeze(-1).unsqueeze(-1)
        
        # Dot product: N · L
        dot_product = torch.sum(normals * light_expanded, dim=1, keepdim=True)
        
        # Ensure physical parameters are positive
        albedo = torch.abs(self.b[0])
        ambient = torch.abs(self.b[1])
        
        # Phong model with ReLU (surfaces facing away get no light)
        dot_product_relu = F.relu(dot_product)
        luminance = albedo * dot_product_relu + ambient
        
        # Ensure non-negative luminance
        luminance = F.relu(luminance)
        
        return luminance


class FusionNetworkSwin(nn.Module):
    """
    Complete Fusion Network with Swin Transformer
    
    Pipeline:
    1. RGB → Swin Normals Network → Surface Normals
    2. Concat(RGB, Normals) → Light Network → Light Direction
    3. Physics(Normals, Light) → Luminance
    
    Outputs:
    - light: Light direction (batch, 3)
    - normals: Surface normals (batch, 3, H, W)
    - luminance: Predicted luminance (batch, 1, H, W)
    """
    
    def __init__(self, pretrained_normals=True, pretrained_light=None, img_size=(256, 144)):
        super(FusionNetworkSwin, self).__init__()
        
        # Swin-based normals estimation network
        self.normals_net = get_normals_network_swin(
            pretrained=pretrained_normals,
            img_size=img_size
        )
        
        # Light direction network (same as Inception version)
        self.light_net = get_light_network_simple(pretrained_light)
        
        # Physical constraint layer
        self.phong_layer = DepthDotProduct()
    
    def forward(self, rgb):
        """
        Args:
            rgb: RGB image (batch, 3, H, W)
            
        Returns:
            Dictionary containing:
                - 'light': predicted light direction (batch, 3)
                - 'normals': predicted surface normals (batch, 3, H, W)
                - 'luminance': predicted luminance map (batch, 1, H, W)
        """
        # Step 1: Predict normals from RGB
        normals_raw = self.normals_net(rgb)
        
        # Step 2: Concatenate RGB and raw normals for light network
        rgb_normals = torch.cat([rgb, normals_raw], dim=1)  # (batch, 6, H, W)
        
        # Step 3: Predict light direction
        light = self.light_net(rgb_normals)
        
        # Step 4: Normalize normals for physics layer
        normals_normalized = F.normalize(normals_raw, p=2, dim=1)
        
        # Step 5: Compute luminance using physical model
        luminance = self.phong_layer(normals_normalized, light)
        
        return {
            'light': light,
            'normals': normals_normalized,
            'luminance': luminance
        }
    
    def get_trainable_parameters(self):
        """Return all trainable parameters (no freezing in this architecture)"""
        return [p for p in self.parameters() if p.requires_grad]


def get_fusion_network_swin(pretrained_normals=True, pretrained_light=None, 
                            pretrained_fusion=None, img_size=(256, 144)):
    """
    Create Fusion Network with Swin Transformer architecture
    
    Args:
        pretrained_normals: Use ImageNet pretrained Swin encoder (default: True)
        pretrained_light: Path to pretrained light network weights (optional)
        pretrained_fusion: Path to pretrained fusion model weights (optional)
        img_size: Input image size (H, W)
    
    Returns:
        model: FusionNetworkSwin instance
    """
    model = FusionNetworkSwin(
        pretrained_normals=pretrained_normals,
        pretrained_light=pretrained_light,
        img_size=img_size
    )
    
    if pretrained_fusion:
        print(f"Loading pretrained Fusion Network from {pretrained_fusion}")
        checkpoint = torch.load(pretrained_fusion, map_location='cpu', weights_only=False)
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    
    return model


if __name__ == "__main__":
    # Test the network
    print("Testing Swin Fusion Network...")
    
    model = get_fusion_network_swin(pretrained_normals=False, img_size=(256, 144))
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 256, 144)
    outputs = model(dummy_input)
    
    print(f"\nInput shape: {dummy_input.shape}")
    print(f"Light output: {outputs['light'].shape}")
    print(f"Normals output: {outputs['normals'].shape}")
    print(f"Luminance output: {outputs['luminance'].shape}")
    
    assert outputs['light'].shape == (2, 3), "Light shape mismatch!"
    assert outputs['normals'].shape == (2, 3, 256, 144), "Normals shape mismatch!"
    assert outputs['luminance'].shape == (2, 1, 256, 144), "Luminance shape mismatch!"
    
    print("✓ All tests passed!")
