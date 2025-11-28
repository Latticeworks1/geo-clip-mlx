import os
import torch
try:
    import mlx.core as mx
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False

import numpy as np
import pandas as pd

file_dir = os.path.dirname(os.path.realpath(__file__))

def load_gps_data(csv_file, backend='torch'):
    data = pd.read_csv(csv_file)
    lat_lon = data[['LAT', 'LON']]
    if backend == 'mlx' and MLX_AVAILABLE:
        return mx.array(lat_lon.values, dtype=mx.float32)
    return torch.tensor(lat_lon.values, dtype=torch.float32)