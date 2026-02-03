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

# DSINE-based models
from .fusion_network_dsine import FusionNetworkDSINE, load_dsine_model

# Swin Transformer-based models (actually ConvNeXt)
from .normals_network_swin import ConvNeXtNormalsNetwork, get_normals_network_swin
from .fusion_network_swin import FusionNetworkSwin, get_fusion_network_swin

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
    # DSINE-based
    'FusionNetworkDSINE',
    'load_dsine_model',
    # Swin Transformer-based
    'ConvNeXtNormalsNetwork',
    'FusionNetworkSwin',
    'get_normals_network_swin',
    'get_fusion_network_swin',
]
