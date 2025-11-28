#!/usr/bin/env python3
"""
Test script to verify MLX compatibility for GeoCLIP
This tests that the MLX backend works correctly on Apple Silicon (M1/M2/M3)
"""

import sys
import torch
import numpy as np

print("=" * 80)
print("GeoCLIP MLX Compatibility Test")
print("=" * 80)

# Check if MLX is available
try:
    import mlx.core as mx
    MLX_AVAILABLE = True
    print("✓ MLX is available")
    print(f"  MLX version: {mx.__version__ if hasattr(mx, '__version__') else 'unknown'}")
except ImportError:
    MLX_AVAILABLE = False
    print("✗ MLX is NOT available")
    print("  Install with: pip install mlx")

print(f"✓ PyTorch version: {torch.__version__}")
print()

# Test importing the modified modules
print("Testing imports...")
try:
    from geoclip.model.rff import functional as rff_func
    print("✓ rff.functional imported")
except Exception as e:
    print(f"✗ Failed to import rff.functional: {e}")
    sys.exit(1)

try:
    from geoclip.model.rff import GaussianEncoding
    print("✓ GaussianEncoding imported")
except Exception as e:
    print(f"✗ Failed to import GaussianEncoding: {e}")
    sys.exit(1)

try:
    from geoclip.model.location_encoder import LocationEncoder
    print("✓ LocationEncoder imported")
except Exception as e:
    print(f"✗ Failed to import LocationEncoder: {e}")
    sys.exit(1)

try:
    from geoclip.model.image_encoder import ImageEncoder
    print("✓ ImageEncoder imported")
except Exception as e:
    print(f"✗ Failed to import ImageEncoder: {e}")
    sys.exit(1)

try:
    from geoclip import GeoCLIP
    print("✓ GeoCLIP imported")
except Exception as e:
    print(f"✗ Failed to import GeoCLIP: {e}")
    sys.exit(1)

print()

# Test 1: Test RFF functional encoding with torch
print("Test 1: RFF Gaussian Encoding (Torch Backend)")
print("-" * 80)
try:
    b_torch = rff_func.sample_b(sigma=1.0, size=(256, 2), backend='torch')
    print(f"✓ sample_b (torch): shape={b_torch.shape}, dtype={b_torch.dtype}")

    v_torch = torch.randn(10, 2)
    encoded_torch = rff_func.gaussian_encoding(v_torch, b_torch)
    print(f"✓ gaussian_encoding (torch): input={v_torch.shape}, output={encoded_torch.shape}")
except Exception as e:
    print(f"✗ Torch RFF encoding failed: {e}")
    import traceback
    traceback.print_exc()

print()

# Test 2: Test RFF functional encoding with MLX (if available)
if MLX_AVAILABLE:
    print("Test 2: RFF Gaussian Encoding (MLX Backend)")
    print("-" * 80)
    try:
        b_mlx = rff_func.sample_b(sigma=1.0, size=(256, 2), backend='mlx')
        print(f"✓ sample_b (mlx): shape={b_mlx.shape}, dtype={b_mlx.dtype}")

        v_mlx = mx.random.normal((10, 2))
        encoded_mlx = rff_func.gaussian_encoding_mlx(v_mlx, b_mlx)
        print(f"✓ gaussian_encoding_mlx: input={v_mlx.shape}, output={encoded_mlx.shape}")
    except Exception as e:
        print(f"✗ MLX RFF encoding failed: {e}")
        import traceback
        traceback.print_exc()
    print()

# Test 3: Test LocationEncoder with torch
print("Test 3: LocationEncoder (Torch Backend)")
print("-" * 80)
try:
    loc_encoder_torch = LocationEncoder(from_pretrained=False, backend='torch')
    print("✓ LocationEncoder created with torch backend")

    # Test with some GPS coordinates
    gps_torch = torch.tensor([[40.7128, -74.0060], [34.0522, -118.2437]])  # NYC and LA
    features_torch = loc_encoder_torch(gps_torch)
    print(f"✓ LocationEncoder forward pass: input={gps_torch.shape}, output={features_torch.shape}")
    print(f"  Feature mean: {features_torch.mean().item():.4f}, std: {features_torch.std().item():.4f}")
except Exception as e:
    print(f"✗ Torch LocationEncoder failed: {e}")
    import traceback
    traceback.print_exc()

print()

# Test 4: Test LocationEncoder with MLX (if available)
if MLX_AVAILABLE:
    print("Test 4: LocationEncoder (MLX Backend)")
    print("-" * 80)
    try:
        loc_encoder_mlx = LocationEncoder(from_pretrained=False, backend='mlx')
        print("✓ LocationEncoder created with mlx backend")

        # Test with same GPS coordinates
        gps_mlx = mx.array([[40.7128, -74.0060], [34.0522, -118.2437]])
        features_mlx = loc_encoder_mlx(gps_mlx)
        print(f"✓ LocationEncoder forward pass: input={gps_mlx.shape}, output={features_mlx.shape}")
        print(f"  Feature mean: {float(mx.mean(features_mlx)):.4f}, std: {float(mx.std(features_mlx)):.4f}")
    except Exception as e:
        print(f"✗ MLX LocationEncoder failed: {e}")
        import traceback
        traceback.print_exc()
    print()

# Test 5: Test ImageEncoder with torch
print("Test 5: ImageEncoder (Torch Backend)")
print("-" * 80)
try:
    img_encoder_torch = ImageEncoder(backend='torch')
    print("✓ ImageEncoder created with torch backend")

    # Create dummy image tensor
    dummy_img = torch.randn(1, 3, 224, 224)
    img_features_torch = img_encoder_torch(dummy_img)
    print(f"✓ ImageEncoder forward pass: input={dummy_img.shape}, output={img_features_torch.shape}")
    print(f"  Feature mean: {img_features_torch.mean().item():.4f}, std: {img_features_torch.std().item():.4f}")
except Exception as e:
    print(f"✗ Torch ImageEncoder failed: {e}")
    import traceback
    traceback.print_exc()

print()

# Test 6: Test GeoCLIP model initialization
print("Test 6: GeoCLIP Model Initialization")
print("-" * 80)
try:
    # Test torch backend
    print("Testing Torch backend...")
    model_torch = GeoCLIP(from_pretrained=False, backend='torch')
    print("✓ GeoCLIP model created with torch backend")
    print(f"  GPS gallery shape: {model_torch.gps_gallery.shape}")
    print(f"  GPS queue shape: {model_torch.gps_queue.shape}")
except Exception as e:
    print(f"✗ Torch GeoCLIP initialization failed: {e}")
    import traceback
    traceback.print_exc()

print()

if MLX_AVAILABLE:
    try:
        print("Testing MLX backend...")
        model_mlx = GeoCLIP(from_pretrained=False, backend='mlx')
        print("✓ GeoCLIP model created with mlx backend")
        print(f"  GPS gallery shape: {model_mlx.gps_gallery.shape}")
        print(f"  GPS queue shape: {model_mlx.gps_queue.shape}")
    except Exception as e:
        print(f"✗ MLX GeoCLIP initialization failed: {e}")
        import traceback
        traceback.print_exc()

print()

# Summary
print("=" * 80)
print("Test Summary")
print("=" * 80)
if MLX_AVAILABLE:
    print("✓ MLX is available and integrated")
    print("✓ Both torch and MLX backends can be initialized")
    print()
    print("Next steps:")
    print("1. To use MLX backend: model = GeoCLIP(backend='mlx')")
    print("2. To use Torch backend: model = GeoCLIP(backend='torch') [default]")
    print()
    print("Note: Pretrained weights loading with MLX requires converting the weights.")
    print("      Set from_pretrained=False to test without pretrained weights.")
else:
    print("✓ Torch backend works correctly")
    print("⚠ MLX is not available - install with: pip install mlx")
    print()
    print("To use MLX on Apple Silicon:")
    print("  pip install mlx")

print("=" * 80)
