"""PyTorch layers around the eulix functions."""

import torch

from ._core import euler_curve, euler_surface


def _thresholds(thresholds, value_range):
    if isinstance(thresholds, int):
        return torch.linspace(value_range[0], value_range[1], thresholds)
    return torch.as_tensor(thresholds, dtype=torch.get_default_dtype())


class EulerCurve(torch.nn.Module):
    """Euler characteristic curve of a batch of images, see [`euler_curve`][eulix.euler_curve].

    Args:
        thresholds: number of evenly spaced thresholds over `value_range`, or the thresholds themselves.
        value_range: range covered by the thresholds when `thresholds` is a number.
        ndim, construction, temperature: as in [`euler_curve`][eulix.euler_curve].
    """

    def __init__(self, thresholds=32, value_range=(0.0, 1.0), ndim=2, construction="V", temperature=None):
        super().__init__()
        self.register_buffer("thresholds", _thresholds(thresholds, value_range))
        self.ndim, self.construction, self.temperature = ndim, construction, temperature

    def forward(self, image):
        return euler_curve(
            image,
            self.thresholds.to(image.dtype),
            ndim=self.ndim,
            construction=self.construction,
            temperature=self.temperature,
        )


class EulerSurface(torch.nn.Module):
    """Euler characteristic surface of two batches of images, see [`euler_surface`][eulix.euler_surface]."""

    def __init__(self, thresholds=32, value_range=(0.0, 1.0), ndim=2, construction="V", temperature=None):
        super().__init__()
        self.register_buffer("thresholds", _thresholds(thresholds, value_range))
        self.ndim, self.construction, self.temperature = ndim, construction, temperature

    def forward(self, image1, image2):
        return euler_surface(
            image1,
            image2,
            self.thresholds.to(image1.dtype),
            ndim=self.ndim,
            construction=self.construction,
            temperature=self.temperature,
        )
