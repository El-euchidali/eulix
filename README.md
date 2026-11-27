# eulix

[![tests](https://github.com/El-euchidali/eulix/actions/workflows/tests.yml/badge.svg)](https://github.com/El-euchidali/eulix/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/El-euchidali/eulix/blob/main/LICENSE)

Euler characteristic curves and surfaces of images, exact or differentiable, for any array library.

![An image, its Euler characteristic curve, and the Euler characteristic surface of two images](https://raw.githubusercontent.com/El-euchidali/eulix/main/docs/quickstart.png)

*Produced by [`examples/quickstart.py`](https://github.com/El-euchidali/eulix/blob/main/examples/quickstart.py).*

```python
import numpy as np
import eulix

image = np.array([[0.1, 0.9, 0.2],
                  [0.8, 0.7, 0.9],
                  [0.3, 0.9, 0.4]])

eulix.euler_curve(image, [0.0, 0.25, 0.5, 0.75, 1.0])
# array([0., 2., 4., 5., 1.])
```

At threshold 0.5 the four dark corners are four separate pieces, at 0.75 the centre adds a fifth, and at 1.0
everything has merged into one.

## What it computes

Threshold an image at `t`: keep the pixels with value `<= t`. The **Euler characteristic** of what is kept is the
number of connected pieces, minus the number of holes (plus the number of cavities in 3D, and so on). As a function
of `t` this is the **Euler characteristic curve**. With two images and two thresholds `(s, t)` it is the **Euler
characteristic surface**.

The curve is a summary of the same topology that persistent homology describes (it is the alternating sum of the
Betti numbers), but it only needs a signed count of cells: no persistence computation.

## Features

- **Exact** curves and surfaces, and the exact curve as a step function (`euler_steps`).
- **Differentiable** versions: pass `temperature=` and each cell's step becomes a sigmoid, so gradients flow back
  to the pixels.
- **Any array library** supported by [array-api-compat](https://github.com/data-apis/array-api-compat): the
  functions return arrays of the library, dtype and device they were given. Tested with NumPy, PyTorch and JAX
  (including `jax.jit`, `jax.grad` and `jax.vmap`).
- **Batches**: leading axes are batch axes, so a `(B, C, H, W)` tensor gives `(B, C, thresholds)`.
- **Any dimension**: 1D signals, 2D images, 3D volumes (`ndim=`).
- **Both conventions**: pixels as vertices (`construction="V"`) or as top-dimensional cells (`construction="T"`).

## Installation

```bash
pip install eulix
```

or, from a clone of this repository, `pip install -e .`

The only dependency is `array-api-compat`. Install NumPy, PyTorch or JAX yourself, whichever you use.

## Usage

### Differentiable curve in PyTorch

```python
import torch
import eulix

images = torch.rand(8, 1, 64, 64, requires_grad=True)
thresholds = torch.linspace(0, 1, 32)

curve = eulix.euler_curve(images, thresholds, temperature=0.05)   # shape (8, 1, 32)
curve.sum().backward()                                            # images.grad has shape (8, 1, 64, 64)
```

A small `temperature` is close to the exact curve, a larger one gives smoother gradients. `temperature=None` (the
default) is exact and carries no gradient.

### Surface of two images

```python
surface = eulix.euler_surface(image1, image2, thresholds)         # shape (..., 32, 32)
```

`surface[i, j]` is the Euler characteristic of the cells with value `<= thresholds[i]` in `image1` and
`<= thresholds[j]` in `image2`.

### PyTorch layers

```python
from eulix.torch import EulerCurve, EulerSurface

layer = EulerCurve(thresholds=32, temperature=0.05)
features = layer(images)                                          # shape (8, 1, 32)
```

### JAX

The functions are pure, so they work with `jax.jit`, `jax.grad` and `jax.vmap` directly, there is no layer to wrap
them in:

```python
import jax
import eulix

thresholds = jax.numpy.linspace(0, 1, 32)
loss = lambda image: eulix.euler_curve(image, thresholds, temperature=0.05).sum()
gradient = jax.jit(jax.grad(loss))(image)
```

### Exact step function

```python
values, chi = eulix.euler_steps(image)
# values: [0.1 0.2 0.3 0.4 0.7 0.8 0.9]
# chi:    [1   2   3   4   5   3   1  ]
```

The curve is `0` below `values[0]` and `chi[i]` from `values[i]` up to the next value. Any transform of the curve
is then a one-line sum over its jumps.

## The two constructions

| | `"V"` | `"T"` |
|---|---|---|
| Pixels are | vertices | top-dimensional cells (squares, cubes) |
| A larger cell appears | with its last vertex (maximum) | |
| A smaller cell appears | | with its first neighbouring pixel (minimum) |
| Neighbourhood of the kept pixels | 4-connected in 2D | 8-connected in 2D |
| Same as GUDHI's `CubicalComplex(...)` | `vertices=image` | `top_dimensional_cells=image` |

## How it is tested

- The exact curve equals the alternating sum of Betti numbers computed by
  [GUDHI](https://gudhi.inria.fr/)'s cubical persistence, in 1D, 2D and 3D, for both constructions.
- PyTorch and JAX give the same values as NumPy.
- Gradients are checked numerically with `torch.autograd.gradcheck`, and JAX's gradient is compared with PyTorch's.

```bash
pip install -e ".[test]"
pytest
```

See [CONTRIBUTING.md](https://github.com/El-euchidali/eulix/blob/main/CONTRIBUTING.md) to report a bug or propose a change.

## Cost

| | Time | Extra memory |
|---|---|---|
| Exact curve | `cells x log(thresholds)` | one integer per cell |
| Exact surface | `cells x log(thresholds) + thresholds1 x thresholds2` | one integer per cell |
| Differentiable curve | `thresholds x cells` | `thresholds x 65 536` numbers |
| Differentiable surface | `thresholds1 x thresholds2 x cells` | `(thresholds1 + thresholds2) x 65 536` numbers |

The exact versions put each cell in the bin of the first threshold it is present at and take cumulative sums, so
their cost barely depends on the number of thresholds. The differentiable versions evaluate one sigmoid per cell and
per threshold: that is the price of a gradient for every pixel, so keep the number of thresholds moderate there.

Array libraries without a `bincount` function use a slower comparison-based computation for the exact versions.

## Limits of this version

- `euler_steps` handles one image at a time.
- The differentiable surface is not meant for large 3D volumes with many thresholds (see the table above).

## Related work

eulix is small on purpose. For Euler characteristic transforms of meshes and general complexes in PyTorch see
[pyECT](https://github.com/compTAG/pyECT), for differentiable transforms of graphs and point clouds see
[DECT](https://github.com/aidos-lab/dect), for exact curves and surfaces in NumPy see
[euchar](https://github.com/gbeltramo/euchar), and for persistent homology see [GUDHI](https://gudhi.inria.fr/).

## License

MIT
