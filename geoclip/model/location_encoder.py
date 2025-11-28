import torch
import torch.nn as nn
try:
    import mlx.core as mx
    import mlx.nn as mlx_nn
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False

from .rff import GaussianEncoding
from .misc import file_dir

# Constants
A1 = 1.340264
A2 = -0.081106
A3 = 0.000893
A4 = 0.003796
SF = 66.50336

def equal_earth_projection(L, backend='torch'):
    if backend == 'mlx' and MLX_AVAILABLE:
        latitude = L[:, 0]
        longitude = L[:, 1]
        latitude_rad = mx.radians(latitude)
        longitude_rad = mx.radians(longitude)
        sin_theta = (mx.sqrt(mx.array(3.0)) / 2) * mx.sin(latitude_rad)
        theta = mx.arcsin(sin_theta)
        denominator = 3 * (9 * A4 * theta**8 + 7 * A3 * theta**6 + 3 * A2 * theta**2 + A1)
        x = (2 * mx.sqrt(mx.array(3.0)) * longitude_rad * mx.cos(theta)) / denominator
        y = A4 * theta**9 + A3 * theta**7 + A2 * theta**3 + A1 * theta
        return (mx.stack([x, y], axis=1) * SF) / 180
    else:
        latitude = L[:, 0]
        longitude = L[:, 1]
        latitude_rad = torch.deg2rad(latitude)
        longitude_rad = torch.deg2rad(longitude)
        sin_theta = (torch.sqrt(torch.tensor(3.0)) / 2) * torch.sin(latitude_rad)
        theta = torch.asin(sin_theta)
        denominator = 3 * (9 * A4 * theta**8 + 7 * A3 * theta**6 + 3 * A2 * theta**2 + A1)
        x = (2 * torch.sqrt(torch.tensor(3.0)) * longitude_rad * torch.cos(theta)) / denominator
        y = A4 * theta**9 + A3 * theta**7 + A2 * theta**3 + A1 * theta
        return (torch.stack((x, y), dim=1) * SF) / 180

class LocationEncoderCapsule(nn.Module):
    def __init__(self, sigma, backend='torch'):
        super(LocationEncoderCapsule, self).__init__()
        self.backend = backend
        rff_encoding = GaussianEncoding(sigma=sigma, input_size=2, encoded_size=256, backend=backend)
        self.km = sigma

        if backend == 'torch':
            self.capsule = nn.Sequential(rff_encoding,
                                         nn.Linear(512, 1024),
                                         nn.ReLU(),
                                         nn.Linear(1024, 1024),
                                         nn.ReLU(),
                                         nn.Linear(1024, 1024),
                                         nn.ReLU())
            self.head = nn.Sequential(nn.Linear(1024, 512))
        else:
            self.rff = rff_encoding
            if MLX_AVAILABLE:
                self.linear1 = mlx_nn.Linear(512, 1024)
                self.linear2 = mlx_nn.Linear(1024, 1024)
                self.linear3 = mlx_nn.Linear(1024, 1024)
                self.head_linear = mlx_nn.Linear(1024, 512)

    def forward(self, x):
        if self.backend == 'mlx' and MLX_AVAILABLE:
            x = self.rff(x)
            x = mlx_nn.relu(self.linear1(x))
            x = mlx_nn.relu(self.linear2(x))
            x = mlx_nn.relu(self.linear3(x))
            return self.head_linear(x)
        else:
            x = self.capsule(x)
            return self.head(x)

class LocationEncoder(nn.Module):
    def __init__(self, sigma=[2**0, 2**4, 2**8], from_pretrained=True, backend='torch'):
        super(LocationEncoder, self).__init__()
        self.sigma = sigma
        self.n = len(self.sigma)
        self.backend = backend

        for i, s in enumerate(self.sigma):
            self.add_module('LocEnc' + str(i), LocationEncoderCapsule(sigma=s, backend=backend))

        if from_pretrained:
            self._load_weights()

    def _load_weights(self):
        if self.backend == 'torch':
            self.load_state_dict(torch.load(f"{file_dir}/weights/location_encoder_weights.pth"))
        else:
            import pickle
            with open(f"{file_dir}/weights/location_encoder_weights_mlx.pkl", 'rb') as f:
                weights = pickle.load(f)
            self.load_weights(weights)

    def forward(self, location):
        location = equal_earth_projection(location, backend=self.backend)

        if self.backend == 'mlx' and MLX_AVAILABLE:
            location_features = mx.zeros((location.shape[0], 512))
        else:
            location_features = torch.zeros(location.shape[0], 512).to(location.device)

        for i in range(self.n):
            location_features += self._modules['LocEnc' + str(i)](location)

        return location_features