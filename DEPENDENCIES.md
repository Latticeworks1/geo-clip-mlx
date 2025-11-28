# GeoCLIP Dependencies

## Core Requirements

```bash
pip install -r requirements.txt
```

- `torch>=2.0.0` - PyTorch for neural networks
- `torchvision>=0.15.0` - Vision utilities
- `Pillow>=9.0.0` - Image processing
- `transformers>=4.30.0` - HuggingFace CLIP model
- `pandas>=1.5.0` - Data handling
- `numpy>=1.21.0,<2.0.0` - Numerical operations (pinned to 1.x for transformers/tensorflow compatibility)
- `geopy>=2.3.0` - Geodesic distance calculations

## Optional: MLX Support (Apple Silicon)

```bash
pip install -r requirements-mlx.txt
```

- `mlx>=0.20.0` - Apple Silicon ML framework
- `mlx-nn>=0.1.0` - MLX neural network layers

## Installation

### Standard Installation

```bash
# Clone the repository
git clone https://github.com/VicenteVivan/geo-clip
cd geo-clip

# Install dependencies
pip install -r requirements.txt

# Install GeoCLIP
pip install -e .
```

### With MLX Support (Apple Silicon Only)

```bash
# Install core dependencies
pip install -r requirements.txt

# Install MLX
pip install -r requirements-mlx.txt

# Install GeoCLIP
pip install -e .
```

## Dependency Conflicts Explained

If you see pip warnings about dependency conflicts, here's what's happening:

### The Situation

GeoCLIP requires `numpy<2.0.0` because:
- `transformers` uses `tensorflow` for some image processing
- `tensorflow-macos 2.16.2` (latest for Apple Silicon) doesn't support numpy 2.x
- This is a temporary limitation until tensorflow-macos updates

### Impact

**For GeoCLIP**: ✅ No impact - works perfectly with numpy 1.26.4

**For other packages**: ⚠️ Some packages in your environment may want numpy 2.x:
- whisperx
- opencv-python
- parakeet-mlx
- thinc
- fastrtc

**These warnings are non-critical** - they just mean pip detected version mismatches. If those packages work for you, ignore the warnings.

### Solutions

**Option 1: Ignore the warnings** (simplest)
- GeoCLIP works fine
- Other packages likely work fine too
- Warnings are just pip being cautious

**Option 2: Create isolated environment** (cleanest)
```bash
conda create -n geoclip python=3.12
conda activate geoclip
pip install -r requirements.txt
pip install -r requirements-mlx.txt
pip install -e .
```

**Option 3: Wait for tensorflow update**
- tensorflow-macos 2.17+ will support numpy 2.x
- This will resolve conflicts automatically
- ETA: Unknown

## Environment Check

Verify your installation:

```bash
python -c "
import torch
import mlx.core as mx
import numpy as np
from geoclip import GeoCLIP

print(f'PyTorch: {torch.__version__}')
print(f'NumPy: {np.__version__}')
print(f'MLX: {mx.__version__ if hasattr(mx, \"__version__\") else \"installed\"}')

model = GeoCLIP(from_pretrained=False, backend='mlx')
print('✓ GeoCLIP working!')
"
```

Expected output:
```
PyTorch: 2.4.0
NumPy: 1.26.4
MLX: installed
✓ GeoCLIP working!
```

## Troubleshooting

### "numpy.core._multiarray_umath failed to import"

This means you have numpy 2.x installed. Fix:
```bash
pip install "numpy<2"
```

### "No module named 'mlx'"

MLX only works on Apple Silicon. Install:
```bash
pip install mlx
```

Or use torch backend:
```python
model = GeoCLIP(backend='torch')  # No MLX needed
```

### "Using a slow image processor"

This warning is now fixed in the latest code. If you see it:
```bash
git pull  # Get latest code
```

## Minimum Python Version

Python 3.8+ required
Python 3.12 recommended for best MLX performance

## Platform Support

| Platform | Torch Backend | MLX Backend |
|----------|--------------|-------------|
| Apple Silicon (M1/M2/M3/M4) | ✅ | ✅ |
| Intel Mac | ✅ | ❌ |
| Linux | ✅ | ❌ |
| Windows | ✅ | ❌ |

MLX is exclusive to Apple Silicon Macs.
