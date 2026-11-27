"""The same functions on PyTorch and JAX arrays: same values as NumPy, and correct gradients."""

import numpy as np
import pytest

import eulix

IMAGE1 = np.random.default_rng(0).random((2, 6, 7))
IMAGE2 = np.random.default_rng(1).random((2, 6, 7))
GRID = np.linspace(0, 1, 9)


@pytest.mark.parametrize("temperature", [None, 0.05])
@pytest.mark.parametrize("construction", ["V", "T"])
def test_torch_matches_numpy(temperature, construction):
    torch = pytest.importorskip("torch")
    options = {"construction": construction, "temperature": temperature}
    a, b, grid = torch.from_numpy(IMAGE1), torch.from_numpy(IMAGE2), torch.from_numpy(GRID)
    curve = eulix.euler_curve(a, grid, **options)
    surface = eulix.euler_surface(a, b, grid, **options)
    assert isinstance(curve, torch.Tensor) and isinstance(surface, torch.Tensor)
    np.testing.assert_allclose(curve.numpy(), eulix.euler_curve(IMAGE1, GRID, **options), atol=1e-12)
    np.testing.assert_allclose(surface.numpy(), eulix.euler_surface(IMAGE1, IMAGE2, GRID, **options), atol=1e-12)


def test_torch_steps():
    torch = pytest.importorskip("torch")
    values, chi = eulix.euler_steps(torch.from_numpy(IMAGE1[0]))
    expected_values, expected_chi = eulix.euler_steps(IMAGE1[0])
    assert np.array_equal(values.numpy(), expected_values) and np.array_equal(chi.numpy(), expected_chi)


@pytest.mark.parametrize("construction", ["V", "T"])
def test_torch_gradients(construction):
    torch = pytest.importorskip("torch")
    a = torch.rand(4, 5, dtype=torch.float64, requires_grad=True)
    b = torch.rand(4, 5, dtype=torch.float64, requires_grad=True)
    grid = torch.linspace(0, 1, 6, dtype=torch.float64)
    options = {"construction": construction, "temperature": 0.1}
    assert torch.autograd.gradcheck(lambda x: eulix.euler_curve(x, grid, **options), (a,))
    assert torch.autograd.gradcheck(lambda x, y: eulix.euler_surface(x, y, grid, **options), (a, b))


def test_exact_curve_has_no_gradient():
    torch = pytest.importorskip("torch")
    a = torch.rand(4, 5, requires_grad=True)
    assert not eulix.euler_curve(a, torch.linspace(0, 1, 6)).requires_grad


def test_torch_layers():
    torch = pytest.importorskip("torch")
    from eulix.torch import EulerCurve, EulerSurface

    images = torch.rand(2, 3, 8, 9)
    curve_layer, surface_layer = EulerCurve(thresholds=11, temperature=0.05), EulerSurface(thresholds=11)
    assert curve_layer(images).shape == (2, 3, 11)
    assert surface_layer(images, images.flip(0)).shape == (2, 3, 11, 11)
    assert torch.equal(curve_layer(images), eulix.euler_curve(images, torch.linspace(0, 1, 11), temperature=0.05))
    assert "thresholds" in curve_layer.state_dict()
    assert curve_layer.double()(images.double()).dtype == torch.float64


@pytest.mark.parametrize("temperature", [None, 0.05])
def test_jax_matches_numpy(temperature):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    a, b, grid = jax.numpy.asarray(IMAGE1), jax.numpy.asarray(IMAGE2), jax.numpy.asarray(GRID)
    curve = eulix.euler_curve(a, grid, temperature=temperature)
    surface = eulix.euler_surface(a, b, grid, temperature=temperature)
    assert isinstance(curve, jax.Array)
    np.testing.assert_allclose(np.asarray(curve), eulix.euler_curve(IMAGE1, GRID, temperature=temperature), atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(surface), eulix.euler_surface(IMAGE1, IMAGE2, GRID, temperature=temperature), atol=1e-12
    )


def test_jax_gradient_and_jit():
    jax = pytest.importorskip("jax")
    torch = pytest.importorskip("torch")
    jax.config.update("jax_enable_x64", True)
    grid = jax.numpy.asarray(GRID)

    def total(image):
        return eulix.euler_curve(image, grid, temperature=0.1).sum()

    gradient = jax.jit(jax.grad(total))(jax.numpy.asarray(IMAGE1))
    image = torch.from_numpy(IMAGE1).requires_grad_()
    eulix.euler_curve(image, torch.from_numpy(GRID), temperature=0.1).sum().backward()
    np.testing.assert_allclose(np.asarray(gradient), image.grad.numpy(), atol=1e-10)


def test_jax_jit_and_vmap_exact():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    a, b, grid = jax.numpy.asarray(IMAGE1), jax.numpy.asarray(IMAGE2), jax.numpy.asarray(GRID)
    curve = jax.jit(lambda image: eulix.euler_curve(image, grid))(a)
    surface = jax.jit(lambda x, y: eulix.euler_surface(x, y, grid))(a, b)
    one_by_one = jax.vmap(lambda image: eulix.euler_curve(image, grid))(a)
    assert np.array_equal(np.asarray(curve), eulix.euler_curve(IMAGE1, GRID))
    assert np.array_equal(np.asarray(surface), eulix.euler_surface(IMAGE1, IMAGE2, GRID))
    assert np.array_equal(np.asarray(one_by_one), eulix.euler_curve(IMAGE1, GRID))
