import os
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
try:
    import mlx.core as mx
    import mlx.nn as mlx_nn
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False

from .image_encoder import ImageEncoder
from .location_encoder import LocationEncoder
from .misc import load_gps_data, file_dir

from PIL import Image
from torchvision.transforms import ToPILImage

class GeoCLIP(nn.Module):
    def __init__(self, from_pretrained=True, queue_size=4096, backend='torch'):
        super().__init__()
        self.backend = backend

        if backend == 'torch':
            self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        else:
            self.logit_scale = mx.array([np.log(1 / 0.07)])

        self.image_encoder = ImageEncoder(backend=backend)
        self.location_encoder = LocationEncoder(from_pretrained=from_pretrained, backend=backend)

        gps_gallery = load_gps_data(os.path.join(file_dir, "gps_gallery", "coordinates_100K.csv"), backend=backend)
        if backend == 'torch':
            self.register_buffer("gps_gallery", gps_gallery)
        else:
            self.gps_gallery = gps_gallery
        self._initialize_gps_queue(queue_size)
        self.gps_gallery_features = None

        if from_pretrained:
            self.weights_folder = os.path.join(file_dir, "weights")
            self._load_weights()

        self.device = "cpu"

        # Precompute GPS features for faster inference
        if from_pretrained and backend == 'torch':
            self._precompute_gps_features()

    def _precompute_gps_features(self):
        """Precompute and cache normalized GPS gallery features"""
        with torch.no_grad():
            if self.backend == 'mlx' and MLX_AVAILABLE:
                location_features = self.location_encoder(self.gps_gallery)
                self.gps_gallery_features = location_features / mx.linalg.norm(location_features, axis=1, keepdims=True)
            else:
                location_features = self.location_encoder(self.gps_gallery)
                self.gps_gallery_features = F.normalize(location_features, dim=1)

    def to(self, device):
        self.device = device
        self.image_encoder.to(device)
        self.location_encoder.to(device)
        self.logit_scale.data = self.logit_scale.data.to(device)
        result = super().to(device)
        # Recompute cached features after device change
        if self.backend == 'torch':
            self._precompute_gps_features()
        return result

    def _load_weights(self):
        if self.backend == 'torch':
            self.image_encoder.mlp.load_state_dict(torch.load(f"{self.weights_folder}/image_encoder_mlp_weights.pth"))
            self.location_encoder.load_state_dict(torch.load(f"{self.weights_folder}/location_encoder_weights.pth"))
            self.logit_scale.data = torch.load(f"{self.weights_folder}/logit_scale_weights.pth")
        else:
            import pickle
            with open(f"{self.weights_folder}/geoclip_weights_mlx.pkl", 'rb') as f:
                weights = pickle.load(f)
            self.load_weights(weights)

    def _initialize_gps_queue(self, queue_size):
        self.queue_size = queue_size

        if self.backend == 'mlx' and MLX_AVAILABLE:
            gps_queue = mx.random.normal((2, queue_size))
            gps_queue = gps_queue / mx.linalg.norm(gps_queue, axis=0, keepdims=True)
            self.gps_queue = gps_queue
            self.gps_queue_ptr = mx.array([0], dtype=mx.int32)
        else:
            gps_queue = F.normalize(torch.randn(2, queue_size), dim=0)
            self.register_buffer("gps_queue", gps_queue)
            self.register_buffer("gps_queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def dequeue_and_enqueue(self, gps):
        """ Update GPS queue

        Args:
            gps: GPS tensor of shape (batch_size, 2)
        """
        if self.backend == 'mlx' and MLX_AVAILABLE:
            gps_batch_size = gps.shape[0]
            gps_ptr = int(self.gps_queue_ptr[0])
            assert self.queue_size % gps_batch_size == 0
            self.gps_queue[:, gps_ptr:gps_ptr + gps_batch_size] = gps.T
            gps_ptr = (gps_ptr + gps_batch_size) % self.queue_size
            self.gps_queue_ptr = mx.array([gps_ptr], dtype=mx.int32)
        else:
            gps_batch_size = gps.shape[0]
            gps_ptr = int(self.gps_queue_ptr)

            assert self.queue_size % gps_batch_size == 0, f"Queue size {self.queue_size} should be divisible by batch size {gps_batch_size}"

            # Replace the GPS from ptr to ptr+gps_batch_size (dequeue and enqueue)
            self.gps_queue[:, gps_ptr:gps_ptr + gps_batch_size] = gps.t()
            gps_ptr = (gps_ptr + gps_batch_size) % self.queue_size  # move pointer
            self.gps_queue_ptr[0] = gps_ptr

    def get_gps_queue(self):
        if self.backend == 'mlx' and MLX_AVAILABLE:
            return self.gps_queue.T
        return self.gps_queue.t()
                                             
    def forward(self, image, location):
        """ GeoCLIP's forward pass

        Args:
            image: Image tensor of shape (n, 3, 224, 224)
            location: GPS location tensor of shape (m, 2)

        Returns:
            logits_per_image: Logits per image of shape (n, m)
        """

        # Compute Features
        image_features = self.image_encoder(image)
        location_features = self.location_encoder(location)

        if self.backend == 'mlx' and MLX_AVAILABLE:
            # Normalize features
            image_features = image_features / mx.linalg.norm(image_features, axis=1, keepdims=True)
            location_features = location_features / mx.linalg.norm(location_features, axis=1, keepdims=True)
            # Cosine similarity (Image Features & Location Features)
            logits_per_image = mx.exp(self.logit_scale) * (image_features @ location_features.T)
        else:
            logit_scale = self.logit_scale.exp()
            # Normalize features
            image_features = F.normalize(image_features, dim=1)
            location_features = F.normalize(location_features, dim=1)
            # Cosine similarity (Image Features & Location Features)
            logits_per_image = logit_scale * (image_features @ location_features.t())

        return logits_per_image

    @torch.no_grad()
    def predict(self, image_path, top_k):
        """ Given an image, predict the top k GPS coordinates

        Args:
            image_path (str): Path to the image
            top_k (int): Number of top predictions to return

        Returns:
            top_pred_gps: Top k GPS coordinates of shape (k, 2)
            top_pred_prob: Top k GPS probabilities of shape (k,)
        """
        image = Image.open(image_path)
        image = self.image_encoder.preprocess_image(image)

        if self.backend == 'torch':
            image = image.to(self.device)

            # Use cached GPS features if available, otherwise compute on-the-fly
            if self.gps_gallery_features is not None:
                # Compute image features
                image_features = self.image_encoder(image)
                image_features = F.normalize(image_features, dim=1)

                # Compute similarity with cached GPS features
                logit_scale = self.logit_scale.exp()
                logits_per_image = logit_scale * (image_features @ self.gps_gallery_features.t())
            else:
                # Fallback to original method
                logits_per_image = self.forward(image, self.gps_gallery)

            probs_per_image = logits_per_image.softmax(dim=-1).cpu()

            # Get top k predictions
            top_pred = torch.topk(probs_per_image, top_k, dim=1)
            top_pred_gps = self.gps_gallery[top_pred.indices[0]]
            top_pred_prob = top_pred.values[0]
        else:
            image = mx.array(image.numpy())
            logits_per_image = self.forward(image, self.gps_gallery)
            probs_per_image = mx.softmax(logits_per_image, axis=-1)

            # Get top k predictions (MLX doesn't have topk, use argpartition)
            top_indices = mx.argpartition(-probs_per_image[0], top_k-1)[:top_k]
            top_pred_gps = self.gps_gallery[top_indices]
            top_pred_prob = probs_per_image[0, top_indices]

        return top_pred_gps, top_pred_prob