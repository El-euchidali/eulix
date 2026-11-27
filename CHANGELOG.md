# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [0.1.0] - unreleased

### Added

- `euler_curve`: Euler characteristic curve of an image, exact or differentiable (`temperature`).
- `euler_surface`: Euler characteristic surface of two images, exact or differentiable.
- `euler_steps`: the exact curve of one image as a step function.
- `cubical_cells`: the cells of the cubical complex of an image, for the `"V"` and `"T"` constructions.
- `eulix.torch.EulerCurve` and `eulix.torch.EulerSurface`: PyTorch layers.
- Support for NumPy, PyTorch and JAX arrays through `array-api-compat`, with batch axes and any number of
  spatial dimensions.
