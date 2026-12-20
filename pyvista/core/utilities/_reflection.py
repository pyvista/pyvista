"""Reorder the cells of reflected meshes so they keep their orientation."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import numpy as np

import pyvista as pv
from pyvista import _vtk
from pyvista._warn_external import warn_external
from pyvista.core.celltype import CellType
from pyvista.core.filters import _update_alg

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from pyvista import DataSet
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
