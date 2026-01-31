"""
Light Direction Estimation Network using ResNet18 backbone
Equivalent to the original TensorFlow implementation but with ResNet18
"""
import torch
import torch.nn as nn
import torchvision.models as models


class LightNetworkResNet(nn.Module):
    """
    Light direction estimation network using ResNet18 as backbone.
    
    Input: RGB image (3 channels) or RGB + Normals (6 channels)
    Output: 3D light direction vector (Lx, Ly, Lz)
    """
    
    def __init__(self, input_channels=3, pretrained=True, use_normals=False):
        """
        Args:
            input_channels: Number of input channels (3 for RGB, 6 for RGB+Normals)
            pretrained: Whether to use ImageNet pretrained weights
            use_normals: Whether the network expects normals as additional input
        """
        super(LightNetworkResNet, self).__init__()
        
        self.input_channels = input_channels
        self.use_normals = use_normals
        
        # Load ResNet18 backbone
        resnet = models.resnet18(pretrained=pretrained)
        
        # Modify first conv layer if input is not 3 channels
        if input_channels != 3:
            # Create new conv1 with different input channels
            self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, 
                                   padding=3, bias=False)
            # Initialize with pretrained weights for RGB channels if available
            if pretrained and input_channels >= 3:
                with torch.no_grad():
                    self.conv1.weight[:, :3, :, :] = resnet.conv1.weight
                    # Initialize additional channels with small random values
                    if input_channels > 3:
                        nn.init.kaiming_normal_(self.conv1.weight[:, 3:, :, :])
        else:
            self.conv1 = resnet.conv1
            
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        # ResNet layers
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
        # Global average pooling
        self.avgpool = resnet.avgpool
        
        # Custom fully connected layers for light direction prediction
        # ResNet18's final feature dimension is 512
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),  # 降低 dropout 率
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),  # 降低 dropout 率
            nn.Linear(64, 3)  # Output: 3D light direction vector
        )
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch, channels, height, width)
               channels = 3 for RGB only, 6 for RGB+Normals
               
        Returns:
            Light direction vector of shape (batch, 3)
        """
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # ResNet blocks
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Global pooling
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        
        # Light direction prediction
        light_direction = self.fc(x)
        
        # Normalize to unit vector (optional, helps with training stability)
        light_direction = nn.functional.normalize(light_direction, p=2, dim=1)
        
        return light_direction


def get_light_network_resnet(input_channels=3, pretrained=True, use_normals=False):
    """
    Factory function to create LightNetworkResNet
    
    Args:
        input_channels: 3 for RGB, 6 for RGB+Normals
        pretrained: Use ImageNet pretrained weights
        use_normals: Whether network uses normals
        
    Returns:
        LightNetworkResNet model
    """
    return LightNetworkResNet(
        input_channels=input_channels,
        pretrained=pretrained,
        use_normals=use_normals
    )


if __name__ == "__main__":
    # Test the network
    print("Testing LightNetworkResNet...")
    
    # Test with RGB only
    model_rgb = get_light_network_resnet(input_channels=3, pretrained=False)
    dummy_input_rgb = torch.randn(4, 3, 144, 256)  # batch=4, original size
    output_rgb = model_rgb(dummy_input_rgb)
    print(f"RGB only - Input shape: {dummy_input_rgb.shape}, Output shape: {output_rgb.shape}")
    
    # Test with RGB + Normals
    model_rgbn = get_light_network_resnet(input_channels=6, pretrained=False, use_normals=True)
    dummy_input_rgbn = torch.randn(4, 6, 144, 256)  # batch=4
    output_rgbn = model_rgbn(dummy_input_rgbn)
    print(f"RGB+Normals - Input shape: {dummy_input_rgbn.shape}, Output shape: {output_rgbn.shape}")
    
    print("Network test passed!")
