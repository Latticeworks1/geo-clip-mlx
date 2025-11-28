import torch.nn as nn
try:
    import mlx.core as mx
    import mlx.nn as mlx_nn
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False

from typing import Optional
from torch import Tensor
from . import functional

class GaussianEncoding(nn.Module):
    """Layer for mapping coordinates using random Fourier features"""

    def __init__(self, sigma: Optional[float] = None,
                 input_size: Optional[float] = None,
                 encoded_size: Optional[float] = None,
                 b: Optional[Tensor] = None,
                 backend: str = 'torch'):
        r"""
        Args:
            sigma (Optional[float]): standard deviation
            input_size (Optional[float]): the number of input dimensions
            encoded_size (Optional[float]): the number of dimensions the `b` matrix maps to
            b (Optional[Tensor], optional): Optionally specify a :attr:`b` matrix already sampled
            backend (str): 'torch' or 'mlx'
        Raises:
            ValueError:
                If :attr:`b` is provided and one of :attr:`sigma`, :attr:`input_size`,
                or :attr:`encoded_size` is provided. If :attr:`b` is not provided and one of
                :attr:`sigma`, :attr:`input_size`, or :attr:`encoded_size` is not provided.
        """
        super().__init__()
        self.backend = backend
        if b is None:
            if sigma is None or input_size is None or encoded_size is None:
                raise ValueError(
                    'Arguments "sigma," "input_size," and "encoded_size" are required.')

            b = functional.sample_b(sigma, (encoded_size, input_size), backend=backend)
        elif sigma is not None or input_size is not None or encoded_size is not None:
            raise ValueError('Only specify the "b" argument when using it.')

        if backend == 'torch':
            self.b = nn.parameter.Parameter(b, requires_grad=False)
        else:
            self.b = b

    def forward(self, v):
        r"""Computes :math:`\gamma(\mathbf{v}) = (\cos{2 \pi \mathbf{B} \mathbf{v}} , \sin{2 \pi \mathbf{B} \mathbf{v}})`

        Args:
            v: input tensor of shape :math:`(N, *, \text{input_size})`

        Returns:
            Tensor: Tensor mapping using random fourier features of shape :math:`(N, *, 2 \cdot \text{encoded_size})`
        """
        if self.backend == 'mlx' and MLX_AVAILABLE:
            return functional.gaussian_encoding_mlx(v, self.b)
        return functional.gaussian_encoding(v, self.b)


class BasicEncoding(nn.Module):
    """Layer for mapping coordinates using the basic encoding"""

    def __init__(self, backend: str = 'torch'):
        super().__init__()
        self.backend = backend

    def forward(self, v):
        r"""Computes :math:`\gamma(\mathbf{v}) = (\cos{2 \pi \mathbf{v}} , \sin{2 \pi \mathbf{v}})`

        Args:
            v: input tensor of shape :math:`(N, *, \text{input_size})`

        Returns:
            Tensor: mapped tensor of shape :math:`(N, *, 2 \cdot \text{input_size})`
        """
        if self.backend == 'mlx' and MLX_AVAILABLE:
            return functional.basic_encoding_mlx(v)
        return functional.basic_encoding(v)


class PositionalEncoding(nn.Module):
    """Layer for mapping coordinates using the positional encoding"""

    def __init__(self, sigma: float, m: int, backend: str = 'torch'):
        r"""
        Args:
            sigma (float): frequency constant
            m (int): number of frequencies to map to
            backend (str): 'torch' or 'mlx'
        """
        super().__init__()
        self.sigma = sigma
        self.m = m
        self.backend = backend

    def forward(self, v):
        r"""Computes :math:`\gamma(\mathbf{v}) = (\dots, \cos{2 \pi \sigma^{(j/m)} \mathbf{v}} , \sin{2 \pi \sigma^{(j/m)} \mathbf{v}}, \dots)`

        Args:
            v: input tensor of shape :math:`(N, *, \text{input_size})`

        Returns:
            Tensor: mapped tensor of shape :math:`(N, *, 2 \cdot m \cdot \text{input_size})`
        """
        if self.backend == 'mlx' and MLX_AVAILABLE:
            return functional.positional_encoding_mlx(v, self.sigma, self.m)
        return functional.positional_encoding(v, self.sigma, self.m)
