# MLX Compatibility for GeoCLIP

This document describes the MLX (Apple Silicon Machine Learning) backend implementation for GeoCLIP.

## Overview

GeoCLIP now supports two backends:
- **Torch** (default): Standard PyTorch backend for CPU/CUDA
- **MLX**: Optimized backend for Apple Silicon (M1/M2/M3/M4) processors

## Installation

### Requirements

```bash
# Install MLX (Apple Silicon only)
pip install mlx

# Downgrade numpy if needed (due to tensorflow compatibility)
pip install "numpy<2"
```

### System Requirements
- Apple Silicon Mac (M1, M2, M3, or M4)
- macOS 13.3 or later
- Python 3.8 or later

## Usage

### Basic Usage with MLX Backend

```python
from geoclip import GeoCLIP

# Create model with MLX backend (without pretrained weights)
model = GeoCLIP(from_pretrained=False, backend='mlx')

# For torch backend (default)
model_torch = GeoCLIP(from_pretrained=False, backend='torch')
```

### LocationEncoder with MLX

```python
from geoclip.model.location_encoder import LocationEncoder
import mlx.core as mx

# Create encoder with MLX backend
encoder = LocationEncoder(from_pretrained=False, backend='mlx')

# Encode GPS coordinates
gps_coords = mx.array([[40.7128, -74.0060], [34.0522, -118.2437]])  # NYC and LA
features = encoder(gps_coords)
print(features.shape)  # (2, 512)
```

### ImageEncoder with MLX

```python
from geoclip.model.image_encoder import ImageEncoder
import mlx.core as mx
import torch

# Create encoder with MLX backend
encoder = ImageEncoder(backend='mlx')

# Process image (returns torch tensor from CLIP preprocessing)
from PIL import Image
img = Image.open("image.jpg")
img_tensor = encoder.preprocess_image(img)

# Convert to MLX and encode
img_mlx = mx.array(img_tensor.numpy())
features = encoder(img_mlx)
print(features.shape)  # (1, 512)
```

### Full GeoCLIP Model with MLX

```python
from geoclip import GeoCLIP
import mlx.core as mx

# Initialize model
model = GeoCLIP(from_pretrained=False, backend='mlx')

# Prepare inputs
image = mx.random.normal((1, 3, 224, 224))
gps = mx.array([[40.7128, -74.0060], [34.0522, -118.2437]])

# Forward pass
logits = model(image, gps)
print(logits.shape)  # (1, 2)
```

## Architecture Changes

### Backend Parameter

All major components now accept a `backend` parameter:

- `GeoCLIP(backend='mlx'|'torch')`
- `LocationEncoder(backend='mlx'|'torch')`
- `ImageEncoder(backend='mlx'|'torch')`
- `GaussianEncoding(backend='mlx'|'torch')`
- `PositionalEncoding(backend='mlx'|'torch')`
- `BasicEncoding(backend='mlx'|'torch')`

### MLX-Specific Implementations

Each module has MLX-specific implementations for:

1. **Random Fourier Features (`rff/functional.py`):**
   - `gaussian_encoding_mlx()`: MLX version of Gaussian encoding
   - `basic_encoding_mlx()`: MLX version of basic encoding
   - `positional_encoding_mlx()`: MLX version of positional encoding

2. **LocationEncoder:**
   - Uses MLX arrays for GPS coordinates
   - Equal Earth Projection with MLX math operations
   - Multi-scale RFF encoding with MLX

3. **ImageEncoder:**
   - CLIP model remains in PyTorch (no MLX CLIP yet)
   - Automatic conversion: MLX → NumPy → PyTorch → CLIP → PyTorch → NumPy → MLX
   - MLP layers use MLX

4. **GeoCLIP:**
   - GPS queue management with MLX arrays
   - Feature normalization with MLX
   - Cosine similarity computation with MLX

## Performance Considerations

### When to Use MLX

**Use MLX when:**
- Running on Apple Silicon (M1/M2/M3/M4)
- Need optimized inference on Mac
- Working with location encoding (pure MLX operations)
- Memory efficiency is important

**Use PyTorch when:**
- Need CUDA/GPU acceleration
- Running on non-Apple Silicon hardware
- Need full ecosystem compatibility
- Using pretrained weights (conversion required for MLX)

### Hybrid Approach

The current implementation uses a hybrid approach for ImageEncoder:
- CLIP model runs in PyTorch (optimized by transformers library)
- MLP projection head can run in MLX
- Automatic conversion between backends

## Testing

### Run Compatibility Tests

```bash
# Basic compatibility test
python test_mlx_compatibility.py

# Forward pass comparison
python test_mlx_forward_pass.py
```

### Expected Output

```
✓ MLX is available
✓ RFF encoding works with both backends
✓ LocationEncoder works with both backends
✓ ImageEncoder works with torch backend
✓ GeoCLIP model works with both backends
✓ Forward passes produce correct output shapes
```

## Limitations

### Current Limitations

1. **Pretrained Weights**: MLX backend currently requires `from_pretrained=False`
   - Torch weights need conversion to MLX format
   - Weight conversion script not yet implemented

2. **CLIP Model**: ImageEncoder still uses PyTorch CLIP
   - No native MLX CLIP implementation available
   - Requires array conversion overhead

3. **Training**: MLX backend is primarily for inference
   - Training loop not yet optimized for MLX
   - Gradient computation may have overhead

### Workarounds

**For pretrained weights:**
```python
# Load torch model first
model_torch = GeoCLIP(from_pretrained=True, backend='torch')

# TODO: Convert weights to MLX format
# This requires manual weight conversion
```

**For prediction:**
```python
# For now, use torch backend for pretrained model predictions
model = GeoCLIP(from_pretrained=True, backend='torch')
gps, prob = model.predict("image.jpg", top_k=5)
```

## Implementation Details

### Array Conversions

**Torch → MLX:**
```python
import mlx.core as mx
import numpy as np

torch_tensor = torch.randn(10, 512)
mlx_array = mx.array(torch_tensor.numpy())
```

**MLX → Torch:**
```python
mlx_array = mx.random.normal((10, 512))
numpy_array = np.asarray(mlx_array)
torch_tensor = torch.from_numpy(numpy_array)
```

### Feature Normalization

**Torch:**
```python
features = F.normalize(features, dim=1)
```

**MLX:**
```python
features = features / mx.linalg.norm(features, axis=1, keepdims=True)
```

### Matrix Operations

**Torch:**
```python
logits = image_features @ location_features.t()
```

**MLX:**
```python
logits = image_features @ location_features.T
```

## Future Improvements

1. **Native MLX CLIP**: Implement CLIP in pure MLX
2. **Weight Conversion**: Automatic PyTorch → MLX weight conversion
3. **Training Support**: Optimize training loop for MLX
4. **Benchmarking**: Comprehensive performance comparisons
5. **Mixed Precision**: MLX float16 support

## Troubleshooting

### NumPy Compatibility Error

```
ImportError: numpy.core._multiarray_umath failed to import
```

**Solution:**
```bash
pip install "numpy<2"
```

### MLX Import Error

```
ImportError: No module named 'mlx'
```

**Solution:**
```bash
pip install mlx
```

Note: MLX only works on Apple Silicon Macs.

### Array Conversion Issues

If you see `AttributeError: 'mlx.core.array' object has no attribute 'to'`:

This means an MLX array was passed where a PyTorch tensor was expected. Use:
```python
torch_tensor = torch.from_numpy(np.asarray(mlx_array))
```

## References

- [MLX Documentation](https://ml-explore.github.io/mlx/)
- [GeoCLIP Paper](https://arxiv.org/abs/2309.16020)
- [Apple Silicon ML Performance](https://developer.apple.com/metal/pytorch/)

## Contributing

To add MLX support to a new component:

1. Add MLX imports with try/except
2. Add `backend` parameter to `__init__`
3. Implement MLX-specific forward pass
4. Add conversion utilities for torch ↔ MLX
5. Add tests for both backends

Example template:

```python
try:
    import mlx.core as mx
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False

class MyModule(nn.Module):
    def __init__(self, backend='torch'):
        super().__init__()
        self.backend = backend
        # Initialize layers based on backend

    def forward(self, x):
        if self.backend == 'mlx' and MLX_AVAILABLE:
            # MLX implementation
            pass
        else:
            # Torch implementation
            pass
```
