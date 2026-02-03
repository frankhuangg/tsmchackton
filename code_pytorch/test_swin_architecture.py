"""
Test Swin Transformer architecture implementation
Verify model creation, forward pass, and parameter counts
"""

import sys
sys.path.insert(0, 'd:/tsmc/LightNormalsEstimation/code_pytorch')

import torch

print("="*60)
print("Testing Swin Transformer Implementation")
print("="*60)

# Test 1: Import modules
print("\n[1/4] Testing imports...")
try:
    from models.normals_network_swin import get_normals_network_swin
    from models.fusion_network_swin import get_fusion_network_swin
    print("✓ Imports successful")
except Exception as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)

# Test 2: Create Normals Network
print("\n[2/4] Testing Normals Network...")
try:
    normals_model = get_normals_network_swin(pretrained=False, img_size=(256, 144))
    
    total_params = sum(p.numel() for p in normals_model.parameters())
    trainable_params = sum(p.numel() for p in normals_model.parameters() if p.requires_grad)
    
    print(f"✓ Normals Network created")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 256, 144)
    output = normals_model(dummy_input)
    
    assert output.shape == (2, 3, 256, 144), f"Expected (2, 3, 256, 144), got {output.shape}"
    print(f"✓ Forward pass successful: {dummy_input.shape} → {output.shape}")
    
except Exception as e:
    print(f"✗ Normals Network failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: Create Fusion Network
print("\n[3/4] Testing Fusion Network...")
try:
    fusion_model = get_fusion_network_swin(pretrained_normals=False, img_size=(256, 144))
    
    total_params = sum(p.numel() for p in fusion_model.parameters())
    trainable_params = sum(p.numel() for p in fusion_model.parameters() if p.requires_grad)
    
    print(f"✓ Fusion Network created")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 256, 144)
    outputs = fusion_model(dummy_input)
    
    assert 'light' in outputs, "Missing 'light' output"
    assert 'normals' in outputs, "Missing 'normals' output"
    assert 'luminance' in outputs, "Missing 'luminance' output"
    
    assert outputs['light'].shape == (2, 3), f"Light shape mismatch: {outputs['light'].shape}"
    assert outputs['normals'].shape == (2, 3, 256, 144), f"Normals shape mismatch: {outputs['normals'].shape}"
    assert outputs['luminance'].shape == (2, 1, 256, 144), f"Luminance shape mismatch: {outputs['luminance'].shape}"
    
    print(f"✓ Forward pass successful")
    print(f"  Light: {outputs['light'].shape}")
    print(f"  Normals: {outputs['normals'].shape}")
    print(f"  Luminance: {outputs['luminance'].shape}")
    
except Exception as e:
    print(f"✗ Fusion Network failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Parameter comparison
print("\n[4/4] Comparing with Inception baseline...")
try:
    from models.fusion_network_inception import get_fusion_network_inception
    
    inception_model = get_fusion_network_inception()
    inception_params = sum(p.numel() for p in inception_model.parameters())
    swin_params = sum(p.numel() for p in fusion_model.parameters())
    
    print(f"  Inception params: {inception_params:,}")
    print(f"  Swin params:      {swin_params:,}")
    print(f"  Ratio:            {swin_params / inception_params:.2f}x")
    
except Exception as e:
    print(f"⚠ Comparison skipped: {e}")

print("\n" + "="*60)
print("✓ All tests passed!")
print("="*60)
print("\nYou can now train with:")
print("  python train_optimized.py --architecture swin --fusion \\")
print("    -b 8 -e 100 -d ../dataset/SynthStreetPublic \\")
print("    -m ../models/swin_test")
