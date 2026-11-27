"""The exact curve against GUDHI's persistence, and the basic properties of curves and surfaces."""

import numpy as np
import pytest

import eulix

GUDHI_ARGUMENT = {"V": "vertices", "T": "top_dimensional_cells"}
SHAPES = [(9,), (12, 15), (5, 6, 7)]


def curve_from_persistence(image, construction, grid):
    """chi(t) as the alternating sum of the Betti numbers, read off GUDHI's persistence diagram."""
    gudhi = pytest.importorskip("gudhi")
    cubical_complex = gudhi.CubicalComplex(**{GUDHI_ARGUMENT[construction]: image})
    chi = np.zeros(len(grid))
    for dimension, (birth, death) in cubical_complex.persistence(min_persistence=-1):
        chi += (-1) ** dimension * ((birth <= grid) & (grid < death))
    return chi


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("construction", ["V", "T"])
def test_curve_matches_gudhi(shape, construction):
    image = np.random.default_rng(0).random(shape)
    grid = np.linspace(-0.1, 1.1, 40)
    curve = eulix.euler_curve(image, grid, ndim=len(shape), construction=construction)
    assert np.array_equal(curve, curve_from_persistence(image, construction, grid))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("construction", ["V", "T"])
def test_steps_match_curve(shape, construction):
    image = np.round(np.random.default_rng(1).random(shape), 1)  # rounded, so that values repeat
    grid = np.linspace(-0.1, 1.1, 40)
    values, chi = eulix.euler_steps(image, construction=construction)
    assert np.all(np.diff(values) > 0)
    index = np.searchsorted(values, grid, side="right")
    from_steps = np.where(index > 0, chi[np.maximum(index - 1, 0)], 0)
    assert np.array_equal(from_steps, eulix.euler_curve(image, grid, ndim=len(shape), construction=construction))


@pytest.mark.parametrize("construction", ["V", "T"])
def test_full_image_has_euler_characteristic_one(construction):
    image = np.random.default_rng(2).random((6, 7))
    assert eulix.euler_curve(image, [2.0], construction=construction)[0] == 1
    assert eulix.euler_curve(image, [-1.0], construction=construction)[0] == 0


def test_number_of_cells():
    image = np.zeros((4, 5))
    assert [group.shape[-1] for group in eulix.cubical_cells(image, construction="V")] == [20, 31, 12]
    assert [group.shape[-1] for group in eulix.cubical_cells(image, construction="T")] == [30, 49, 20]


def test_batch_axes():
    images = np.random.default_rng(3).random((2, 3, 8, 9))
    grid = np.linspace(0, 1, 11)
    curves = eulix.euler_curve(images, grid)
    assert curves.shape == (2, 3, 11)
    assert np.array_equal(curves[1, 2], eulix.euler_curve(images[1, 2], grid))
    surfaces = eulix.euler_surface(images, images[::-1], grid, grid[:7])
    assert surfaces.shape == (2, 3, 11, 7)
    assert np.array_equal(surfaces[0, 1], eulix.euler_surface(images[0, 1], images[1, 1], grid, grid[:7]))


@pytest.mark.parametrize("construction", ["V", "T"])
def test_surface_restricts_to_the_curves(construction):
    rng = np.random.default_rng(4)
    image1, image2 = rng.random((7, 8)), rng.random((7, 8))
    grid = np.append(np.linspace(0, 1, 9), 2.0)  # at the last threshold, every cell is present
    surface = eulix.euler_surface(image1, image2, grid, construction=construction)
    assert np.array_equal(surface[:, -1], eulix.euler_curve(image1, grid, construction=construction))
    assert np.array_equal(surface[-1, :], eulix.euler_curve(image2, grid, construction=construction))


def test_surface_of_the_same_image_twice():
    image = np.random.default_rng(5).random((7, 8))
    grid = np.linspace(0, 1, 9)
    surface = eulix.euler_surface(image, image, grid)
    curve = eulix.euler_curve(image, grid)
    # a cell is present at (s, t) when its value is <= min(s, t)
    assert np.array_equal(surface, curve[np.minimum.outer(np.arange(9), np.arange(9))])


def brute_force(image1, image2, grid1, grid2, construction):
    """The definition, written directly: count the cells present at each pair of thresholds."""
    surface = np.zeros((len(grid1), len(grid2)))
    cells1 = eulix.cubical_cells(image1, ndim=image1.ndim, construction=construction)
    cells2 = eulix.cubical_cells(image2, ndim=image2.ndim, construction=construction)
    for dimension, (values1, values2) in enumerate(zip(cells1, cells2)):
        present = (values1[None, None, :] <= grid1[:, None, None]) & (values2[None, None, :] <= grid2[None, :, None])
        surface += (-1) ** dimension * present.sum(axis=-1)
    return surface


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("construction", ["V", "T"])
def test_surface_matches_the_definition(shape, construction):
    rng = np.random.default_rng(8)
    image1, image2 = np.round(rng.random(shape), 1), np.round(rng.random(shape), 1)  # rounded: ties with thresholds
    grid1, grid2 = np.linspace(0, 1, 11), np.linspace(-0.2, 1.2, 6)
    surface = eulix.euler_surface(image1, image2, grid1, grid2, ndim=len(shape), construction=construction)
    assert np.array_equal(surface, brute_force(image1, image2, grid1, grid2, construction))


def test_thresholds_in_any_order():
    rng = np.random.default_rng(9)
    image1, image2 = rng.random((7, 8)), rng.random((7, 8))
    grid = np.linspace(0, 1, 9)
    shuffled1, shuffled2 = rng.permutation(9), rng.permutation(9)
    curve = eulix.euler_curve(image1, grid)
    surface = eulix.euler_surface(image1, image2, grid)
    assert np.array_equal(eulix.euler_curve(image1, grid[shuffled1]), curve[shuffled1])
    assert np.array_equal(
        eulix.euler_surface(image1, image2, grid[shuffled1], grid[shuffled2]), surface[np.ix_(shuffled1, shuffled2)]
    )


def test_exact_without_bincount(monkeypatch):
    """Array libraries without `bincount` use the comparison-based computation: same result."""
    images = np.random.default_rng(10).random((2, 7, 8))
    grid = np.linspace(0, 1, 9)
    curve, surface = eulix.euler_curve(images, grid), eulix.euler_surface(images, images[::-1], grid)
    monkeypatch.setattr("eulix._core._has_bincount", lambda xp: False)
    assert np.array_equal(curve, eulix.euler_curve(images, grid))
    assert np.array_equal(surface, eulix.euler_surface(images, images[::-1], grid))


def test_block_processing(monkeypatch):
    rng = np.random.default_rng(6)
    image1, image2 = rng.random((10, 11)), rng.random((10, 11))
    grid = np.linspace(0, 1, 9)
    curve = eulix.euler_curve(image1, grid, temperature=0.05)
    surface = eulix.euler_surface(image1, image2, grid, temperature=0.05)
    monkeypatch.setattr("eulix._core._BLOCK", 7)
    np.testing.assert_allclose(curve, eulix.euler_curve(image1, grid, temperature=0.05), rtol=1e-12)
    np.testing.assert_allclose(surface, eulix.euler_surface(image1, image2, grid, temperature=0.05), rtol=1e-12)


def test_empty_batch_and_single_pixel():
    grid = np.linspace(0, 1, 5)
    assert eulix.euler_curve(np.zeros((0, 4, 5)), grid).shape == (0, 5)
    assert np.array_equal(eulix.euler_curve(np.array([[0.5]]), grid), [0, 0, 1, 1, 1])


def test_soft_curve_converges_to_the_exact_one():
    image = np.random.default_rng(7).random((16, 16))
    grid = np.linspace(0.013, 0.987, 30)  # away from the pixel values
    exact = eulix.euler_curve(image, grid)
    errors = [np.abs(eulix.euler_curve(image, grid, temperature=t) - exact).max() for t in (1e-2, 1e-3, 1e-5)]
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 1e-3


def test_invalid_arguments():
    image = np.zeros((4, 5))
    with pytest.raises(ValueError):
        eulix.euler_curve(image, [0.5], construction="X")
    with pytest.raises(ValueError):
        eulix.euler_curve(image, [0.5], temperature=0)
    with pytest.raises(ValueError):
        eulix.euler_curve(image, [[0.5]])
    with pytest.raises(ValueError):
        eulix.euler_curve(image, [0.5], ndim=3)
    with pytest.raises(TypeError):
        eulix.euler_curve(np.zeros((4, 5), dtype=int), [0.5])
    with pytest.raises(ValueError):
        eulix.euler_surface(image, np.zeros((5, 4)), [0.5])
