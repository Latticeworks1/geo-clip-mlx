import torch
import torch.nn as nn
import numpy as np
try:
    import mlx.core as mx
    import mlx.nn as mlx_nn
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False

from transformers import CLIPModel, AutoProcessor

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module='huggingface_hub.*')

class ImageEncoder(nn.Module):
    def __init__(self, backend='torch'):
        super(ImageEncoder, self).__init__()
        self.backend = backend
        self.CLIP = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
        self.image_processor = AutoProcessor.from_pretrained("openai/clip-vit-large-patch14", use_fast=True)

        if backend == 'torch':
            self.mlp = nn.Sequential(nn.Linear(768, 768),
                                     nn.ReLU(),
                                     nn.Linear(768, 512))
            # Freeze CLIP
            for param in self.CLIP.parameters():
                param.requires_grad = False
            self.CLIP.eval()
        else:
            if MLX_AVAILABLE:
                self.mlp_linear1 = mlx_nn.Linear(768, 768)
                self.mlp_linear2 = mlx_nn.Linear(768, 512)

    def preprocess_image(self, image):
        x = self.image_processor(images=image, return_tensors="pt")["pixel_values"]
        return x

    def forward(self, x):
        if self.backend == 'mlx' and MLX_AVAILABLE:
            # Convert MLX to torch for CLIP, then back to MLX for MLP
            # MLX arrays need explicit conversion to numpy first
            if isinstance(x, type(mx.array([]))):
                x_numpy = np.asarray(x)
                x_torch = torch.from_numpy(x_numpy)
            else:
                x_torch = x
            clip_features = self.CLIP.get_image_features(pixel_values=x_torch)
            x = mx.array(clip_features.detach().numpy())
            x = mlx_nn.relu(self.mlp_linear1(x))
            return self.mlp_linear2(x)
        else:
            x = self.CLIP.get_image_features(pixel_values=x)
            return self.mlp(x)