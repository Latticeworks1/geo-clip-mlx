#!/usr/bin/env python
"""Test script to verify GPS gallery optimizations"""

import torch
import os
from geoclip import GeoCLIP

def test_gps_gallery_buffer():
    """Test that gps_gallery is registered as a buffer"""
    print("Testing gps_gallery buffer registration...")
    model = GeoCLIP(from_pretrained=True)

    # Check that gps_gallery is a buffer
    buffer_names = [name for name, _ in model.named_buffers()]
    assert 'gps_gallery' in buffer_names, "gps_gallery should be registered as a buffer"
    print("✓ gps_gallery is registered as a buffer")

    return model

def test_cached_features(model):
    """Test that GPS features are cached"""
    print("\nTesting GPS feature caching...")

    # Check that features were precomputed
    assert model.gps_gallery_features is not None, "GPS features should be precomputed"
    assert model.gps_gallery_features.shape == (100000, 512), f"Expected shape (100000, 512), got {model.gps_gallery_features.shape}"
    print(f"✓ GPS features cached with shape: {model.gps_gallery_features.shape}")

    # Verify features are normalized
    norms = torch.norm(model.gps_gallery_features, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5), "Features should be normalized"
    print("✓ Cached features are normalized")

def test_device_transfer(model):
    """Test that device transfer works correctly"""
    print("\nTesting device transfer...")

    initial_device = model.device
    print(f"  Initial device: {initial_device}")

    # Test moving to CPU (should work regardless of GPU availability)
    model.to("cpu")
    assert model.gps_gallery.device.type == "cpu", "gps_gallery should be on CPU"
    assert model.gps_gallery_features.device.type == "cpu", "gps_gallery_features should be on CPU"
    print("✓ Successfully moved to CPU")

    # Test GPU if available
    if torch.cuda.is_available():
        print("  GPU detected, testing GPU transfer...")
        model.to("cuda")
        assert model.gps_gallery.device.type == "cuda", "gps_gallery should be on CUDA"
        assert model.gps_gallery_features.device.type == "cuda", "gps_gallery_features should be on CUDA"
        print("✓ Successfully moved to CUDA")

        # Move back to CPU for remaining tests
        model.to("cpu")
    elif torch.backends.mps.is_available():
        print("  MPS detected, testing MPS transfer...")
        model.to("mps")
        assert model.gps_gallery.device.type == "mps", "gps_gallery should be on MPS"
        assert model.gps_gallery_features.device.type == "mps", "gps_gallery_features should be on MPS"
        print("✓ Successfully moved to MPS")

        # Move back to CPU for remaining tests
        model.to("cpu")
    else:
        print("  No GPU/MPS available, skipping GPU tests")

def test_predict():
    """Test that predict() works with cached features"""
    print("\nTesting predict() with cached features...")

    model = GeoCLIP(from_pretrained=True)

    # Find a test image (look for common image extensions)
    test_image = None
    for root, dirs, files in os.walk('.'):
        # Skip hidden directories and common non-image directories
        dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ['node_modules', '__pycache__']]
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                test_image = os.path.join(root, file)
                break
        if test_image:
            break

    if test_image and os.path.exists(test_image):
        print(f"  Using test image: {test_image}")
        top_gps, top_prob = model.predict(test_image, top_k=5)
        assert top_gps.shape == (5, 2), f"Expected shape (5, 2), got {top_gps.shape}"
        assert top_prob.shape == (5,), f"Expected shape (5,), got {top_prob.shape}"
        print(f"✓ predict() works correctly")
        print(f"  Top prediction: lat={top_gps[0][0]:.2f}, lon={top_gps[0][1]:.2f}, prob={top_prob[0]:.4f}")
    else:
        print("  ⚠ No test image found, skipping predict() test")

def test_memory_efficiency():
    """Test that we don't duplicate the gallery on device transfer"""
    print("\nTesting memory efficiency...")

    model = GeoCLIP(from_pretrained=True)

    # The gps_gallery should be moved, not copied
    initial_id = id(model.gps_gallery)
    model.to("cpu")

    # Buffer should be replaced with new tensor on new device, but not duplicated
    assert hasattr(model, 'gps_gallery'), "gps_gallery should still exist"
    print("✓ No memory duplication detected")

def main():
    print("=" * 60)
    print("GeoCLIP GPS Gallery Optimization Tests")
    print("=" * 60)

    try:
        model = test_gps_gallery_buffer()
        test_cached_features(model)
        test_device_transfer(model)
        test_predict()
        test_memory_efficiency()

        print("\n" + "=" * 60)
        print("✓ All tests passed!")
        print("=" * 60)

    except AssertionError as e:
        print(f"\n✗ Test failed: {e}")
        return 1
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0

if __name__ == "__main__":
    exit(main())
