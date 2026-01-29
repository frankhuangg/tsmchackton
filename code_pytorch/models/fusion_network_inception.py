"""
Fusion Network using original Inception architecture
Combines Normals Network (Inception) + Light Network (Simple CNN)
Matches TensorFlow FusionNetWrap implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .normals_network_inception import get_normals_network_inception
    from .light_network_simple import get_light_network_simple
except ImportError:
    from normals_network_inception import get_normals_network_inception
    from light_network_simple import get_light_network_simple


class DepthDotProduct(nn.Module):
    """
    Physical constraint layer: Phong reflection model approximation
    Computes: b[0] * (N · L) + b[1]
    
    Where:
    - N: surface normals (batch, 3, H, W)
    - L: light direction (batch, 3)
    - b: learnable parameters (2,)
    
    Matches TF DepthDotProduct layer
    """
    
    def __init__(self):
        super(DepthDotProduct, self).__init__()
        
        # Learnable parameters - CRITICAL: Initialize to physically meaningful values
        # b[0]: Albedo/Diffuse reflection coefficient (must be positive)
        # b[1]: Ambient light term (must be positive)
        # Initialize to reasonable values: albedo~0.5, ambient~0.1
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
        # Sum over channel dimension (dim=1)
        dot_product = torch.sum(normals * light_expanded, dim=1, keepdim=True)
        
        # CRITICAL FIX #1: Ensure physical parameters are POSITIVE
        # If b[0] is negative, physics is inverted (more light = darker)
        # If b[1] is negative, luminance can go negative (physically impossible)
        albedo = torch.abs(self.b[0])    # Albedo/Diffuse coefficient (must be > 0)
        ambient = torch.abs(self.b[1])   # Ambient light (must be >= 0)
        
        # CRITICAL FIX #2: Use ReLU on dot product (surfaces facing away get no direct light)
        # N·L < 0 means surface faces away from light source
        dot_product_relu = F.relu(dot_product)
        
        # Phong model: albedo * max(N·L, 0) + ambient
        luminance = albedo * dot_product_relu + ambient
        
        # CRITICAL FIX #3: Ensure luminance is non-negative (physical constraint)
        # Even with abs() above, numerical errors could cause issues
        luminance = F.relu(luminance)
        
        return luminance


class FusionNetworkInception(nn.Module):
    """
    Complete Fusion Network with Inception architecture
    Matches TF FusionNetWrap implementation
    
    Pipeline:
    1. RGB → Normals Network → Surface Normals
    2. Concat(RGB, Normals) → Light Network → Light Direction
    3. Physics(Normals, Light) → Luminance
    
    Outputs:
    - light: Light direction (batch, 3)
    - normals: Surface normals (batch, 3, H, W)
    - luminance: Predicted luminance (batch, 1, H, W)
    """
    
    def __init__(self, pretrained_normals=None, pretrained_light=None):
        super(FusionNetworkInception, self).__init__()
        
        # Normals estimation network (Inception-based)
        self.normals_net = get_normals_network_inception(pretrained_normals)
        
        # Light direction network (Simple CNN)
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
        
        # EXPERIMENTAL: Test if normals direction is also flipped
        # If dataset has inverted normals AND inverted light, we need to flip normals too
        # Uncomment to test:
        # normals_raw = -normals_raw
        
        # Step 2: Concatenate RGB and RAW normals for light network
        # Light network gets raw normals to preserve learned features
        rgb_normals = torch.cat([rgb, normals_raw], dim=1)  # (batch, 6, H, W)
        
        # Step 3: Predict light direction
        light = self.light_net(rgb_normals)
        
        # Step 4: Normalize normals for physics layer ONLY
        # N·L requires ||N|| = 1 for correct dot product
        normals_normalized = F.normalize(normals_raw, p=2, dim=1)
        
        # Step 5: Compute luminance using physical model with normalized normals
        luminance = self.phong_layer(normals_normalized, light)
        
        return {
            'light': light,
            'normals': normals_normalized,  # Return normalized normals
            'luminance': luminance
        }


def get_fusion_network_inception(pretrained_normals=None, pretrained_light=None, 
                                 pretrained_fusion=None):
    """
    Create Fusion Network with Inception architecture
    
    Args:
        pretrained_normals: Path to pretrained normals network weights
        pretrained_light: Path to pretrained light network weights
        pretrained_fusion: Path to pretrained fusion network weights (overrides above)
        
    Returns:
        model: FusionNetworkInception instance
    """
    model = FusionNetworkInception(pretrained_normals, pretrained_light)
    
    if pretrained_fusion:
        state_dict = torch.load(pretrained_fusion, map_location='cpu')
        model.load_state_dict(state_dict)
        print(f"Loaded fusion network weights from {pretrained_fusion}")
    
    return model


if __name__ == "__main__":
    # Test the fusion network
    model = get_fusion_network_inception()
    
    # Test with dummy input
    dummy_input = torch.randn(2, 3, 144, 256)
    outputs = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Light output shape: {outputs['light'].shape}")
    print(f"Normals output shape: {outputs['normals'].shape}")
    print(f"Luminance output shape: {outputs['luminance'].shape}")
    print(f"Light L2 norm: {torch.norm(outputs['light'], p=2, dim=1)}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
