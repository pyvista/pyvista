"""Reorder the cells of reflected meshes so they keep their orientation."""

from __future__ import annotations

import functools
import itertools
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

import pyvista as pv
from pyvista import _vtk
from pyvista._warn_external import warn_external
from pyvista.core._structured_data import _extent_from
from pyvista.core.celltype import CellType
from pyvista.core.filters import _update_alg

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from pyvista import DataSet
    from pyvista import ExplicitStructuredGrid
    from pyvista import ImageData
    from pyvista import RectilinearGrid
    from pyvista import StructuredGrid
    from pyvista import UnstructuredGrid

# Cells that the VTK reflection filters reorder into invalid cells
_UNORDERED_TYPES = (
    CellType.TRIANGLE_STRIP,
    CellType.BIQUADRATIC_TRIANGLE,
    CellType.QUADRATIC_POLYGON,
)


def _reversed_order(cell_type: int, size: int) -> NDArray[np.intp]:
    """Return the order of a cell's points that reverses a biquadratic triangle or polygon."""
    if cell_type == CellType.BIQUADRATIC_TRIANGLE:
        return np.array([0, 2, 1, 5, 4, 3, 6])
    # Reverse the corners from the first, then the edge midpoints between them
    n_corners = size // 2
    return np.concatenate((-np.arange(n_corners) % n_corners, size - 1 - np.arange(n_corners)))


def _restore_cells(reordered: UnstructuredGrid, mesh: UnstructuredGrid) -> None:
    """Give cells of the restored types the mesh's points, reversed for the quadratic types."""
    if mesh.distinct_cell_types.isdisjoint(_RESTORED_TYPES):
        return
    celltypes = mesh.celltypes
    restored = np.isin(celltypes, _RESTORED_TYPES)
    offsets = mesh.cell_offsets
    sizes = np.diff(offsets)
    connectivity = mesh.cell_connectivity.copy()
    # Cells of every other type keep their size, so they fill the same places
    others = ~np.repeat(restored, sizes)
    reordered_others = ~np.repeat(restored, np.diff(reordered.cell_offsets))
    connectivity[others] = reordered.cell_connectivity[reordered_others]
    # Triangle strips keep the order of their points: one with an even number of points
    # cannot be flipped without a repeated point, so none are, to keep them all alike
    for cell_type in (CellType.BIQUADRATIC_TRIANGLE, CellType.QUADRATIC_POLYGON):
        ids = np.flatnonzero(celltypes == cell_type)
        for size in np.unique(sizes[ids]):
            rows = offsets[ids[sizes[ids] == size], np.newaxis] + np.arange(size)
            connectivity[rows] = connectivity[rows[:, _reversed_order(cell_type, int(size))]]
    # The cell array is replaced in place, which keeps the faces of polyhedra
    reordered.GetCells().DeepCopy(pv.CellArray.from_arrays(offsets, connectivity))


# Cells that are only valid with their edges along the axes
_AXIS_ALIGNED_TYPES = (CellType.VOXEL, CellType.PIXEL)

# Cells that keep the mesh's order of points when the VTK filter reorders the others
_RESTORED_TYPES = (*_UNORDERED_TYPES, *_AXIS_ALIGNED_TYPES)

# Size of a matrix component, relative to the largest of its axis, below which it is rounding
_AXIS_RTOL = float(np.finfo(np.float32).eps)


def _axis_images(matrix: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Return which axes the transformation maps each axis onto, ignoring rounding error."""
    linear = np.abs(matrix[:3, :3])
    # An axis scaled to zero maps onto no axis
    return linear > _AXIS_RTOL * linear.max(axis=0)


def _keeps_axes(matrix: NDArray[np.float64]) -> bool:
    """Return whether a transformation maps each axis onto at most one axis."""
    return bool(np.all(np.count_nonzero(_axis_images(matrix), axis=0) <= 1))


def _warn_off_axis_cells(mesh: UnstructuredGrid, matrix: NDArray[np.float64]) -> None:
    """Warn if a transformation puts voxels or pixels off the axes."""
    if _keeps_axes(matrix) or mesh.distinct_cell_types.isdisjoint(_AXIS_ALIGNED_TYPES):
        return
    msg = (
        'VOXEL or PIXEL cells are turned off the coordinate axes, where they are invalid. '
        'Downstream computations assume axis-aligned cells and return incorrect results, '
        'e.g. a wrong volume or area.'
    )
    warn_external(msg, pv.InvalidMeshWarning)


def _unshare_cells(mesh: UnstructuredGrid) -> None:
    """Give the mesh its own copy of its cells, which it may share with another mesh."""
    structure = pv.UnstructuredGrid()
    structure.copy_structure(mesh)
    structure.SetPoints(_vtk.vtkPoints())
    copied = pv.UnstructuredGrid()
    copied.DeepCopy(structure)
    points = mesh.GetPoints()
    mesh.copy_structure(copied)
    mesh.SetPoints(points)


def _corner_order(
    targets: NDArray[np.intp], positive: NDArray[np.bool_], axes: list[int]
) -> NDArray[np.intp]:
    """Return the order that lists a cell's corners along x first once its axes are moved."""
    n_corners = 1 << len(axes)
    # A corner's index holds one bit for each axis, set at the upper end of that axis
    upper = (np.arange(n_corners)[:, np.newaxis] >> np.arange(len(axes))) & 1
    upper = np.where(positive[axes], upper, 1 - upper)
    moved = upper @ (1 << np.argsort(np.argsort(targets[axes])))
    order = np.empty(n_corners, dtype=int)
    order[moved] = np.arange(n_corners)
    return order


def _reorder_corners(
    connectivity: NDArray[np.integer], starts: NDArray[np.integer], order: NDArray[np.integer]
) -> None:
    """Reorder in place the corners of the cells that start at the given offsets."""
    n_corners = order.shape[-1]
    if order.ndim == 1 and len(starts) * n_corners == len(connectivity):
        # Every cell is one of these, so the connectivity is one row per cell
        connectivity[:] = connectivity.reshape(-1, n_corners)[:, order].ravel()
    elif len(starts):
        starts = starts[:, np.newaxis]
        connectivity[starts + np.arange(n_corners)] = connectivity[starts + order]


def _align_voxels_and_pixels(mesh: UnstructuredGrid, matrix: NDArray[np.float64]) -> None:
    """Reorder the corners of voxels and pixels whose axes a transformation swaps or reverses."""
    images = _axis_images(matrix)
    one_to_one = (images.sum(axis=0) == 1).all() and (images.sum(axis=1) == 1).all()
    targets = np.argmax(images, axis=0)
    positive = matrix[targets, range(3)] > 0
    if not one_to_one or (np.array_equal(targets, range(3)) and positive.all()):
        return
    if mesh.distinct_cell_types.isdisjoint(_AXIS_ALIGNED_TYPES):
        return
    celltypes = mesh.celltypes
    offsets = mesh.cell_offsets
    connectivity = mesh.cell_connectivity.copy()

    voxels = offsets[np.flatnonzero(celltypes == CellType.VOXEL)]
    _reorder_corners(connectivity, voxels, _corner_order(targets, positive, [0, 1, 2]))

    pixels = offsets[np.flatnonzero(celltypes == CellType.PIXEL)]
    if len(pixels):
        extent = np.ptp(np.reshape(mesh.bounds, (3, 2)), axis=1)
        flat_axis: np.intp | NDArray[np.intp]
        if np.any(extent == 0):
            # Every pixel of a flat mesh is flat along the same axis
            flat_axis = np.argmin(extent)
        else:
            # A pixel is flat along the axis that its diagonal does not span
            points = mesh.points
            diagonal = points[connectivity[pixels + 3]] - points[connectivity[pixels]]
            flat_axis = np.argmin(np.abs(diagonal), axis=1)
        orders = np.array(
            [_corner_order(targets, positive, axes) for axes in ([1, 2], [0, 2], [0, 1])]
        )
        _reorder_corners(connectivity, pixels, orders[np.argsort(targets)[flat_axis]])

    _unshare_cells(mesh)
    # The cell array is replaced in place, which keeps the faces of polyhedra
    mesh.GetCells().DeepCopy(pv.CellArray.from_arrays(offsets.copy(), connectivity))


def _mirror_cells(mesh: DataSet) -> DataSet:
    """Return a reflected mesh with its cells reordered so they keep their orientation."""
    if isinstance(mesh, pv.PolyData):
        return mesh._reverse_sense(
            reverse_cells=True, reverse_normals=False, inplace=False, progress_bar=False
        )
    if isinstance(mesh, pv.UnstructuredGrid):
        if mesh.distinct_cell_types.issubset(_AXIS_ALIGNED_TYPES):
            # Voxels and pixels are reordered by the matrix, not by the VTK filter
            return mesh
        # Only the cells the VTK filter reorders are used, not the points it moves
        structure = pv.UnstructuredGrid()
        structure.copy_structure(mesh)
        # vtkReflectionFilter is deprecated
        axis_aligned = pv.vtk_version_info >= (9, 5)
        alg: _vtk.vtkAxisAlignedReflectionFilter | _vtk.vtkReflectionFilter
        if axis_aligned:
            alg = aligned = _vtk.vtkAxisAlignedReflectionFilter()
            # Any plane gives the same cells, since the reflected points are not used
            aligned.SetPlaneModeToXMin()
        else:
            alg = _vtk.vtkReflectionFilter()
        alg.SetInputData(structure)
        alg.SetCopyInput(False)
        # It warns about the unordered cells
        with pv.vtk_verbosity('off'), pv.VtkErrorCatcher(send_to_logging=False):
            _update_alg(alg)
        output = alg.GetOutput()
        reordered = pv.UnstructuredGrid(
            output.GetPartitionAsDataObject(0, 0) if axis_aligned else output
        )
        _restore_cells(reordered, mesh)
        points = mesh.GetPoints()
        mesh.copy_structure(reordered)
        mesh.SetPoints(points)
    return mesh


@functools.cache
def _mirror_reorders() -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Return the source axes and signs of each reorder of three axes that mirrors them."""
    axes, signs = [], []
    for sources in itertools.permutations(range(3)):
        for sign in itertools.product((1.0, -1.0), repeat=3):
            reorder = np.zeros((3, 3))
            reorder[sources, range(3)] = sign
            # Only a reorder that undoes itself can be undone by a second reflection
            if np.array_equal(reorder, reorder.T) and np.linalg.det(reorder) < 0:
                axes.append(sources)
                signs.append(sign)
    return np.array(axes), np.array(signs)


def _mirror_reorder(
    frame: NDArray[np.float64], matrix: NDArray[np.float64], flat: NDArray[np.bool_]
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Return the source and sign of each index axis that mirror a reflected mesh's axes.

    The columns of ``frame`` are the directions of the reflected index axes, and ``flat``
    marks those with a single point. New axis ``i`` is axis ``axes[i]`` times ``signs[i]``,
    chosen to stay closest to the original axes.
    """
    original = np.linalg.inv(matrix[:3, :3]) @ frame
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        # An axis without length has no direction
        original_units, units = (
            np.nan_to_num(vectors / np.linalg.norm(vectors, axis=0))
            for vectors in (original, frame)
        )
    axes, signs = _mirror_reorders()
    # Entry (i, j) is how far reflected axis j points along original axis i
    alignment = original_units.T @ units
    scores = (signs * alignment[np.arange(3), axes]).sum(axis=1)
    # Reordering a flat axis changes no cell, so the other axes are the ones to mirror
    kept = np.flatnonzero(flat)
    scores[np.any((axes[:, kept] != kept) | (signs[:, kept] < 0), axis=1)] = -np.inf
    # Scores within rounding error of the best tie
    tied = scores >= scores.max() - 1e-8
    # A tie goes to the reorder whose axes point furthest along the coordinate axes
    scores = np.where(tied, (signs * units[np.arange(3), axes]).sum(axis=1), -np.inf)
    choice = np.argmax(scores >= scores.max() - 1e-8)
    return axes[choice], signs[choice]


def _reorder_offset(
    offset: tuple[int, int, int],
    dimensions: tuple[int, int, int],
    *,
    axes: NDArray[np.intp],
    signs: NDArray[np.float64],
) -> list[int]:
    """Return the offset of a structured mesh whose index axes are permuted and reversed.

    New axis ``i`` is old axis ``axes[i]``, reversed if ``signs[i]`` is negative.
    """
    # A reversed axis mirrors its extent about index zero
    return [
        offset[axis] if sign > 0 else -(offset[axis] + dimensions[axis] - 1)
        for axis, sign in zip(axes, signs, strict=True)
    ]


def _reorder_block(
    array: NDArray[Any],
    dimensions: NDArray[np.integer],
    *,
    axes: NDArray[np.intp],
    signs: NDArray[np.float64],
) -> NDArray[Any]:
    """Return the array of a block of points or cells, reordered like the block's axes."""
    # Arrays are ordered with the first axis varying fastest, so the array's axes are reversed
    order = (*(2 - axes[::-1]), 3)
    flip = tuple(int(axis) for axis in 2 - np.flatnonzero(signs < 0))
    block = array.reshape(*dimensions[::-1], -1).transpose(order)
    return np.flip(block, axis=flip).reshape(array.shape)


def _reorder_structured_arrays(
    output: ImageData | RectilinearGrid | StructuredGrid,
    dimensions: tuple[int, int, int],
    *,
    axes: NDArray[np.intp],
    signs: NDArray[np.float64],
) -> None:
    """Reorder a structured mesh's arrays to match the reorder of its index axes."""
    if np.array_equal(axes, [0, 1, 2]) and np.all(signs > 0):
        return

    point_dimensions = np.array(dimensions)
    cell_dimensions = np.maximum(point_dimensions - 1, 1)
    for attributes, dims in (
        (output.point_data, point_dimensions),
        (output.cell_data, cell_dimensions),
    ):
        for name, array in attributes.items():
            attributes[name] = _reorder_block(array, dims, axes=axes, signs=signs)


def _mirrored_axes(
    output: ImageData | StructuredGrid | ExplicitStructuredGrid,
    frame: NDArray[np.float64],
    matrix: NDArray[np.float64],
) -> tuple[NDArray[np.intp], NDArray[np.float64], list[int]] | None:
    """Return the reorder of a reflected mesh's index axes that keeps it valid, and its extent.

    The columns of ``frame`` are the directions of the reflected index axes. Nothing is
    returned for a mesh that needs no reorder.
    """
    dimensions = np.array(output.dimensions)
    flat = dimensions == 1
    with np.errstate(over='ignore', invalid='ignore'):
        right_handed = np.linalg.det(frame) > 1e-8 * np.linalg.norm(frame, axis=0).prod()
    # A line has no orientation, and a mesh that was left-handed is right-handed once reflected
    if np.count_nonzero(flat) > 1 or (right_handed and not flat.any()):
        return None
    axes, signs = _mirror_reorder(frame, matrix, flat)
    if flat.any() and np.linalg.det(frame[:, axes] * signs) < 0:
        # Reversing the flat axis of an image makes its direction matrix right-handed
        signs = np.where(flat, -1.0, signs)
    offset = _reorder_offset(output.offset, output.dimensions, axes=axes, signs=signs)
    return axes, signs, _extent_from(offset, dimensions[axes])


def _mirror_structured(
    output: ImageData | StructuredGrid | ExplicitStructuredGrid, matrix: NDArray[np.float64]
) -> None:
    """Reorder the index axes of a reflected structured mesh to keep its cells valid."""
    if output.n_points == 0:
        return
    if isinstance(output, pv.ExplicitStructuredGrid):
        _mirror_explicit_cells(output, matrix)
        return
    dimensions = output.dimensions
    if isinstance(output, pv.ImageData):
        frame = output.index_to_physical_matrix[:3, :3]
    else:
        # The mean direction from the first to the last points along each index axis
        block = np.asarray(output.points).reshape(*dimensions[::-1], 3)
        frame = np.zeros((3, 3))
        for axis in range(3):
            span = np.take(block, -1, axis=2 - axis) - np.take(block, 0, axis=2 - axis)
            frame[:, axis] = span.reshape(-1, 3).mean(axis=0)
    reorder = _mirrored_axes(output, frame, matrix)
    if reorder is None:
        return
    axes, signs, extent = reorder
    if isinstance(output, pv.ImageData):
        # Each index axis takes the spacing and direction of its source, which keeps the origin
        spacing = np.array(output.spacing)[axes]
        # Adding zero turns a negative zero into zero
        direction = output.direction_matrix[:, axes] * signs + 0.0
        output.extent = extent
        output.spacing = spacing
        output.direction_matrix = direction
    else:
        points = _reorder_block(block.reshape(-1, 3), np.array(dimensions), axes=axes, signs=signs)
        output.extent = extent
        output.points = points
    _reorder_structured_arrays(output, dimensions, axes=axes, signs=signs)


# The local index of each corner of a hexahedron along its three axes
_HEXAHEDRON_CORNERS = np.array(
    [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
)


def _mirror_explicit_cells(output: ExplicitStructuredGrid, matrix: NDArray[np.float64]) -> None:
    """Reorder the cells of a reflected explicit structured grid to keep them valid."""
    if output.n_cells == 0:
        return
    from pyvista.core.cell import _get_connectivity_array  # noqa: PLC0415

    hexahedra = _get_connectivity_array(output.GetCells()).reshape(-1, 8)
    # The mean edge of the cells along each of their axes
    corners = np.asarray(output.points)[hexahedra].mean(axis=0)
    frame = corners.T @ np.where(_HEXAHEDRON_CORNERS == 1, 1, -1)
    cell_dimensions = np.maximum(np.array(output.dimensions) - 1, 1)
    reorder = _mirrored_axes(output, frame, matrix)
    if reorder is None:
        return
    axes, signs, extent = reorder

    # Each new corner of a cell is the old corner at the same place along the old axes
    old_corners = np.empty_like(_HEXAHEDRON_CORNERS)
    old_corners[:, axes] = np.where(signs > 0, _HEXAHEDRON_CORNERS, 1 - _HEXAHEDRON_CORNERS)
    corner_order = [_HEXAHEDRON_CORNERS.tolist().index(corner) for corner in old_corners.tolist()]
    # The cells are reordered like a block, then the corners of each cell
    cell_ids = _reorder_block(np.arange(output.n_cells), cell_dimensions, axes=axes, signs=signs)
    # The extent property keeps the dimensions, which the new cells change
    output.SetExtent(*extent)
    output.SetCells(pv.CellArray.from_regular_cells(hexahedra[cell_ids][:, corner_order]))
    for name in output.cell_data.keys():
        output.cell_data[name] = output.cell_data[name][cell_ids]
    if 'ConnectivityFlags' in output.cell_data:
        output.compute_connectivity(inplace=True)
