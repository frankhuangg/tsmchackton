"""
Fusion Network with Physical Constraint (Phong Model)
Combines Normals Network and Light Network with N·L physical constraint
"""
import torch
import torch.nn as nn
import torchvision.models as models


class NormalsNetworkResNet(nn.Module):
    """
    Surface normals estimation using ResNet18
    
    Input: RGB image (3 channels)
    Output: Surface normals map (3 channels, same spatial size as input)
    """
    
    def __init__(self, pretrained=True):
        super(NormalsNetworkResNet, self).__init__()
        
        # Encoder: ResNet18
        resnet = models.resnet18(pretrained=pretrained)
        
        # Encoder layers
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1  # 64 channels
        self.layer2 = resnet.layer2  # 128 channels
        self.layer3 = resnet.layer3  # 256 channels
        self.layer4 = resnet.layer4  # 512 channels
        
        # Decoder with skip connections (U-Net style)
        self.upconv4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = self._make_decoder_block(256 + 256, 256)
        
        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = self._make_decoder_block(128 + 128, 128)
        
        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = self._make_decoder_block(64 + 64, 64)
        
        self.upconv1 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.dec1 = self._make_decoder_block(64, 64)
        
        # Final upsampling to original size and normal prediction
        self.final_upconv = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.final_conv = nn.Conv2d(32, 3, kernel_size=3, padding=1)
        
    def _make_decoder_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels, momentum=0.01),  # 修正：對應 TF momentum=0.99
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels, momentum=0.01),  # 修正：對應 TF momentum=0.99
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        # Encoder
        x1 = self.relu(self.bn1(self.conv1(x)))
        x2 = self.maxpool(x1)
        
        x2 = self.layer1(x2)  # 64 channels
        x3 = self.layer2(x2)  # 128 channels
        x4 = self.layer3(x3)  # 256 channels
        x5 = self.layer4(x4)  # 512 channels
        
        # Decoder with skip connections
        d4 = self.upconv4(x5)
        d4 = torch.cat([d4, x4], dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.upconv3(d4)
        d3 = torch.cat([d3, x3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.upconv2(d3)
        d2 = torch.cat([d2, x2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.upconv1(d2)
        d1 = self.dec1(d1)
        
        # Final prediction
        out = self.final_upconv(d1)
        normals = self.final_conv(out)
        
        # Normalize to unit vectors
        normals = nn.functional.normalize(normals, p=2, dim=1)
        
        return normals


class DepthDotProduct(nn.Module):
    """
    Physical constraint layer: Computes N·L (Phong illumination model)
    Equivalent to the TensorFlow DepthDotProduct layer
    """
    
    def __init__(self):
        super(DepthDotProduct, self).__init__()
        # Learnable parameters (same as TF version)
        self.b = nn.Parameter(torch.randn(2))  # [b0, b1]
        
    def forward(self, normals, light):
        """
        Args:
            normals: Surface normals (batch, 3, H, W)
            light: Light direction (batch, 3)
            
        Returns:
            Luminance map: b0 * (N·L) + b1
        """
        # Expand light direction to match spatial dimensions
        batch, _, h, w = normals.shape
        light = light.view(batch, 3, 1, 1).expand(-1, -1, h, w)
        
        # Compute dot product N·L
        dot_product = torch.sum(normals * light, dim=1, keepdim=True)  # (batch, 1, H, W)
        
        # Apply learned transformation: b0 * (N·L) + b1
        luminance = self.b[0] * dot_product + self.b[1]
        
        return luminance


class FusionNetworkResNet(nn.Module):
    """
    Full fusion network combining normals and light estimation
    Equivalent to original TF implementation
    """
    
    def __init__(self, pretrained=True):
        super(FusionNetworkResNet, self).__init__()
        
        # Normals estimation network
        self.normals_net = NormalsNetworkResNet(pretrained=pretrained)
        
        # Light estimation network (takes RGB + Normals as input)
        from .light_network_resnet import LightNetworkResNet
        self.light_net = LightNetworkResNet(input_channels=6, pretrained=pretrained, use_normals=True)
        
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
        # Predict normals
        normals = self.normals_net(rgb)
        
        # Concatenate RGB and normals for light network
        rgb_normals = torch.cat([rgb, normals], dim=1)  # (batch, 6, H, W)
        
        # Predict light direction
        light = self.light_net(rgb_normals)
        
        # Compute luminance using physical model
        luminance = self.phong_layer(normals, light)
        
        return {
            'light': light,
            'normals': normals,
            'luminance': luminance
        }
    
    def get_light_only(self, rgb):
        """Inference mode: only return light direction"""
        with torch.no_grad():
            outputs = self.forward(rgb)
            return outputs['light']


def get_fusion_network_resnet(pretrained=True):
    """Factory function to create FusionNetworkResNet"""
    return FusionNetworkResNet(pretrained=pretrained)


if __name__ == "__main__":
    print("Testing FusionNetworkResNet...")
    
    model = get_fusion_network_resnet(pretrained=False)
    dummy_input = torch.randn(2, 3, 144, 256)
    
    outputs = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Light direction shape: {outputs['light'].shape}")
    print(f"Normals shape: {outputs['normals'].shape}")
    print(f"Luminance shape: {outputs['luminance'].shape}")
    
    print("Fusion network test passed!")
