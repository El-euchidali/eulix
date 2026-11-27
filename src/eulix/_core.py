"""Euler characteristic curves and surfaces of images."""

from array_api_compat import array_namespace, device, is_jax_namespace

from ._cells import cubical_cells

# Cells are processed in blocks of this size to bound memory use.
_BLOCK = 1 << 16


def _prepare(image, xp):
    if not xp.isdtype(image.dtype, "real floating"):
        raise TypeError(f"Expected a floating point image, got dtype {image.dtype}.")


def _as_thresholds(thresholds, image, xp):
    thresholds = xp.asarray(thresholds, dtype=image.dtype, device=device(image))
    if thresholds.ndim != 1:
        raise ValueError(f"thresholds must be one-dimensional, got shape {tuple(thresholds.shape)}.")
    return thresholds


def _check_temperature(temperature):
    if temperature is not None and not temperature > 0:
        raise ValueError(f"temperature must be positive or None, got {temperature}.")


def _sigmoid(x, xp):
    e = xp.exp(-xp.abs(x))
    return xp.where(x >= 0, 1 / (1 + e), e / (1 + e))


def _presence(values, thresholds, temperature, xp):
    """How much each cell is present at each threshold: shape ``(..., thresholds, cells)``."""
    gap = thresholds[:, None] - values[..., None, :]
    if temperature is None:
        return xp.astype(gap >= 0, values.dtype)
    return _sigmoid(gap / temperature, xp)


def _sorted(thresholds, xp):
    """The thresholds in increasing order, and the positions that put results back in the given order."""
    order = xp.argsort(thresholds)
    return xp.take(thresholds, order), xp.argsort(order)


def _first_threshold_reached(values, thresholds, xp):
    """Index of the first threshold ``>= value``, or ``len(thresholds)`` if the cell is above all of them."""
    return xp.searchsorted(thresholds, values, side="left")


def _has_bincount(xp):
    return hasattr(xp, "bincount")


def _bincount(indices, size, xp):
    if is_jax_namespace(xp):
        return xp.bincount(indices, length=size)
    return xp.bincount(indices, minlength=size)


def _signed_histogram(cell_bins, n_bins, batch_shape, xp, like):
    """Number of even-dimensional cells minus number of odd-dimensional cells falling in each bin.

    ``cell_bins`` holds, for each cell dimension, the bin of every cell: shape ``(..., cells)``, values in
    ``[0, n_bins)``. The result has shape ``(batch size, n_bins)``.
    """
    batch_size = 1
    for n in batch_shape:
        batch_size *= n
    offsets = xp.reshape(xp.arange(batch_size, device=device(like)) * n_bins, (batch_size, 1))
    histogram = xp.zeros((batch_size * n_bins,), dtype=xp.int64, device=device(like))
    for dimension, bins in enumerate(cell_bins):
        flat = xp.reshape(xp.reshape(bins, (batch_size, bins.shape[-1])) + offsets, (-1,))
        counts = _bincount(flat, batch_size * n_bins, xp)
        histogram = histogram - counts if dimension % 2 else histogram + counts
    return xp.reshape(histogram, (batch_size, n_bins))


def _blocks(n_cells):
    return [(start, min(start + _BLOCK, n_cells)) for start in range(0, n_cells, _BLOCK)]


def euler_curve(image, thresholds, *, ndim=2, construction="V", temperature=None):
    """Euler characteristic curve of the sublevel sets of an image.

    ``chi(t)`` is the number of cells of even dimension with value ``<= t`` minus the number of cells of odd dimension
    with value ``<= t``. It equals the alternating sum of the Betti numbers of the sublevel set, and needs no
    persistence computation.

    Args:
        image: floating point array of shape ``(..., n_1, ..., n_ndim)``, from any array library supported by
            ``array-api-compat`` (NumPy, PyTorch, JAX, ...). The leading axes are batch axes.
        thresholds: one-dimensional sequence of the values ``t`` at which the curve is evaluated.
        ndim: number of trailing axes that are spatial.
        construction: ``"V"`` if the pixels are vertices, ``"T"`` if they are top-dimensional cells.
        temperature: ``None`` for the exact curve. A positive number replaces the step of each cell by
            ``sigmoid((t - value) / temperature)``, which makes the curve differentiable in the image.

    Returns:
        Array of shape ``(..., len(thresholds))``, in the array library and dtype of ``image``.
    """
    xp = array_namespace(image)
    _prepare(image, xp)
    _check_temperature(temperature)
    thresholds = _as_thresholds(thresholds, image, xp)
    batch_shape = tuple(image.shape[: image.ndim - ndim])
    cells = cubical_cells(image, ndim=ndim, construction=construction)

    if temperature is None and _has_bincount(xp):
        # Exact curve in one pass: put every cell in the bin of the first threshold it is present at, then add up.
        n = thresholds.shape[0]
        thresholds, restore = _sorted(thresholds, xp)
        bins = [_first_threshold_reached(values, thresholds, xp) for values in cells]
        histogram = _signed_histogram(bins, n + 1, batch_shape, xp, image)[:, :n]
        curve = xp.take(xp.cumulative_sum(histogram, axis=-1), restore, axis=-1)
        return xp.astype(xp.reshape(curve, batch_shape + (n,)), image.dtype)

    curve = xp.zeros(batch_shape + (thresholds.shape[0],), dtype=image.dtype, device=device(image))
    for dimension, values in enumerate(cells):
        sign = -1 if dimension % 2 else 1
        for start, stop in _blocks(values.shape[-1]):
            present = _presence(values[..., start:stop], thresholds, temperature, xp)
            curve = curve + sign * xp.sum(present, axis=-1)
    return curve


def euler_surface(image1, image2, thresholds1, thresholds2=None, *, ndim=2, construction="V", temperature=None):
    """Euler characteristic surface of the bifiltration defined by two images.

    ``chi(s, t)`` is the Euler characteristic of the cells whose value is ``<= s`` in ``image1`` and ``<= t`` in
    ``image2``.

    Args:
        image1, image2: floating point arrays of the same shape ``(..., n_1, ..., n_ndim)``.
        thresholds1: one-dimensional sequence of the values ``s``.
        thresholds2: one-dimensional sequence of the values ``t``, defaults to ``thresholds1``.
        ndim, construction, temperature: as in [`euler_curve`][eulix.euler_curve].

    Returns:
        Array of shape ``(..., len(thresholds1), len(thresholds2))``.
    """
    xp = array_namespace(image1, image2)
    _prepare(image1, xp)
    _prepare(image2, xp)
    _check_temperature(temperature)
    if tuple(image1.shape) != tuple(image2.shape):
        raise ValueError(
            f"The two images must have the same shape, got {tuple(image1.shape)} and {tuple(image2.shape)}."
        )
    thresholds1 = _as_thresholds(thresholds1, image1, xp)
    thresholds2 = thresholds1 if thresholds2 is None else _as_thresholds(thresholds2, image1, xp)
    batch_shape = tuple(image1.shape[: image1.ndim - ndim])

    cells1 = cubical_cells(image1, ndim=ndim, construction=construction)
    cells2 = cubical_cells(image2, ndim=ndim, construction=construction)

    if temperature is None and _has_bincount(xp):
        # Exact surface in one pass: a two-dimensional histogram of the cells, then cumulative sums along both axes.
        n1, n2 = thresholds1.shape[0], thresholds2.shape[0]
        thresholds1, restore1 = _sorted(thresholds1, xp)
        thresholds2, restore2 = _sorted(thresholds2, xp)
        bins = [
            _first_threshold_reached(values1, thresholds1, xp) * (n2 + 1)
            + _first_threshold_reached(values2, thresholds2, xp)
            for values1, values2 in zip(cells1, cells2)
        ]
        histogram = _signed_histogram(bins, (n1 + 1) * (n2 + 1), batch_shape, xp, image1)
        histogram = xp.reshape(histogram, (-1, n1 + 1, n2 + 1))[:, :n1, :n2]
        surface = xp.cumulative_sum(xp.cumulative_sum(histogram, axis=-2), axis=-1)
        surface = xp.take(xp.take(surface, restore1, axis=-2), restore2, axis=-1)
        return xp.astype(xp.reshape(surface, batch_shape + (n1, n2)), image1.dtype)

    surface = xp.zeros(
        batch_shape + (thresholds1.shape[0], thresholds2.shape[0]), dtype=image1.dtype, device=device(image1)
    )
    for dimension, (values1, values2) in enumerate(zip(cells1, cells2)):
        sign = -1 if dimension % 2 else 1
        for start, stop in _blocks(values1.shape[-1]):
            present1 = _presence(values1[..., start:stop], thresholds1, temperature, xp)
            present2 = _presence(values2[..., start:stop], thresholds2, temperature, xp)
            surface = surface + sign * xp.matmul(present1, xp.matrix_transpose(present2))
    return surface


def euler_steps(image, *, construction="V"):
    """Exact Euler characteristic curve of one image, as a step function.

    Args:
        image: floating point array, all of whose axes are spatial (no batch axis).
        construction: ``"V"`` if the pixels are vertices, ``"T"`` if they are top-dimensional cells.

    Returns:
        ``(values, chi)``: the sorted distinct filtration values, and the Euler characteristic of the sublevel set
        at each of them. The curve is ``0`` below ``values[0]`` and ``chi[i]`` on ``[values[i], values[i + 1])``.
    """
    xp = array_namespace(image)
    _prepare(image, xp)
    cells = cubical_cells(image, ndim=image.ndim, construction=construction)
    values = xp.concat(cells, axis=-1)
    signs = xp.concat(
        [
            xp.full(group.shape, -1 if dimension % 2 else 1, dtype=xp.int64, device=device(image))
            for dimension, group in enumerate(cells)
        ],
        axis=-1,
    )
    order = xp.argsort(values)
    values, running = xp.take(values, order), xp.cumulative_sum(xp.take(signs, order))
    if values.shape[0] == 0:
        return values, running
    last_of_run = xp.concat([values[1:] != values[:-1], xp.ones((1,), dtype=xp.bool, device=device(image))], axis=0)
    return values[last_of_run], running[last_of_run]
