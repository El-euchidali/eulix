"""Cells of the cubical complex built on an image, with their filtration values."""

from itertools import combinations

from array_api_compat import array_namespace, device

CONSTRUCTIONS = ("V", "T")


def _axis_slice(ndim_total, axis, start, stop):
    index = [slice(None)] * ndim_total
    index[axis] = slice(start, stop)
    return tuple(index)


def _join_neighbours_max(xp, arr, axis):
    """Edges between consecutive entries along `axis`, valued by the larger of the two."""
    lower = arr[_axis_slice(arr.ndim, axis, None, -1)]
    upper = arr[_axis_slice(arr.ndim, axis, 1, None)]
    return xp.maximum(lower, upper)


def _split_neighbours_min(xp, arr, axis):
    """Faces between (and around) consecutive entries along `axis`, valued by the smaller neighbour."""
    slab_shape = list(arr.shape)
    slab_shape[axis] = 1
    slab = xp.full(tuple(slab_shape), float("inf"), dtype=arr.dtype, device=device(arr))
    return xp.minimum(xp.concat([arr, slab], axis=axis), xp.concat([slab, arr], axis=axis))


def cubical_cells(image, *, ndim=2, construction="V"):
    """Filtration values of all the cells of the cubical complex of an image, grouped by dimension.

    Args:
        image: array of shape ``(..., n_1, ..., n_ndim)``. The leading axes are batch axes.
        ndim: number of trailing axes that are spatial.
        construction: ``"V"`` if the pixels are the vertices (a cell appears with its last vertex), ``"T"`` if the
            pixels are the top-dimensional cells (a cell appears with its first top-dimensional coface).

    Returns:
        A list with one array per cell dimension ``0, ..., ndim``, each of shape ``(..., number of cells)``.
    """
    if construction not in CONSTRUCTIONS:
        raise ValueError(f"construction must be one of {CONSTRUCTIONS}, got {construction!r}.")
    xp = array_namespace(image)
    if ndim < 1 or image.ndim < ndim:
        raise ValueError(f"Expected an array with at least ndim={ndim} >= 1 axes, got shape {tuple(image.shape)}.")

    batch_shape = tuple(image.shape[: image.ndim - ndim])
    spatial_axes = range(image.ndim - ndim, image.ndim)
    by_dimension = [[] for _ in range(ndim + 1)]
    for size in range(ndim + 1):
        for axes in combinations(spatial_axes, size):
            values = image
            for axis in axes:
                if construction == "V":
                    values = _join_neighbours_max(xp, values, axis)
                else:
                    values = _split_neighbours_min(xp, values, axis)
            dimension = size if construction == "V" else ndim - size
            n_cells = 1
            for n in values.shape[len(batch_shape) :]:
                n_cells *= n
            by_dimension[dimension].append(xp.reshape(values, batch_shape + (n_cells,)))
    return [xp.concat(group, axis=-1) for group in by_dimension]
