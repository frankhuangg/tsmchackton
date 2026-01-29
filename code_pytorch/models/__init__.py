"""
PyTorch models for Light and Normals Estimation
"""
# ResNet-based models
from .light_network_resnet import LightNetworkResNet, get_light_network_resnet
from .fusion_network_resnet import FusionNetworkResNet, get_fusion_network_resnet

# Inception-based models (original architecture)
from .normals_network_inception import NormalsNetworkInception, get_normals_network_inception
from .light_network_simple import LightNetworkSimple, get_light_network_simple
from .fusion_network_inception import FusionNetworkInception, get_fusion_network_inception

__all__ = [
    # ResNet-based
    'LightNetworkResNet', 
    'FusionNetworkResNet',
    'get_light_network_resnet',
    'get_fusion_network_resnet',
    # Inception-based (original)
    'NormalsNetworkInception',
    'LightNetworkSimple',
    'FusionNetworkInception',
    'get_normals_network_inception',
    'get_light_network_simple',
    'get_fusion_network_inception',
]
