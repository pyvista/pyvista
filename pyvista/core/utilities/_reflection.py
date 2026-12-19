"""Reorder the cells of reflected meshes so they keep their orientation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import pyvista as pv
from pyvista import _vtk
from pyvista._warn_external import warn_external
from pyvista.core.celltype import CellType
from pyvista.core.filters import _update_alg

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from pyvista import DataSet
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


def _restore_cells(
    reordered: UnstructuredGrid, mesh: UnstructuredGrid, kept_types: tuple[CellType, ...]
) -> None:
    """Give the cells of the kept types the mesh's points, reversed for the quadratic types."""
    if mesh.distinct_cell_types.isdisjoint(kept_types):
        return
    celltypes = mesh.celltypes
    unordered = np.isin(celltypes, kept_types)
    offsets = mesh.cell_offsets
    sizes = np.diff(offsets)
    connectivity = mesh.cell_connectivity.copy()
    # Cells of every other type keep their size, so they fill the same places
    kept = ~np.repeat(unordered, sizes)
    reordered_kept = ~np.repeat(unordered, np.diff(reordered.cell_offsets))
    connectivity[kept] = reordered.cell_connectivity[reordered_kept]
    # Triangle strips keep the order of their points: one with an even number of points
    # cannot be flipped without a repeated point, so none are, to keep them all alike
    for cell_type in (CellType.BIQUADRATIC_TRIANGLE, CellType.QUADRATIC_POLYGON):
        ids = np.flatnonzero(celltypes == cell_type)
        for size in np.unique(sizes[ids]):
            rows = offsets[ids[sizes[ids] == size], np.newaxis] + np.arange(size)
            connectivity[rows] = connectivity[rows[:, _reversed_order(cell_type, int(size))]]
    # The cell array is replaced in place, which keeps the faces of polyhedra
    reordered.GetCells().DeepCopy(pv.CellArray.from_arrays(offsets, connectivity))


# Cells that are only valid with their edges along the axes, and their number of corners
_AXIS_ALIGNED_TYPES = {CellType.VOXEL: 8, CellType.PIXEL: 4}
_OFF_AXIS_TYPES = (*_UNORDERED_TYPES, *_AXIS_ALIGNED_TYPES)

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
        'VOXEL and PIXEL cells are invalid off the axes, since they must stay aligned with '
        'them. Downstream computations assume they are axis-aligned and return incorrect '
        'results, e.g. a wrong volume.'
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


def _align_voxels_and_pixels(mesh: UnstructuredGrid, matrix: NDArray[np.float64]) -> None:
    """Reorder the corners of voxels and pixels whose axes a transformation swapped."""
    swaps_axes = np.any(_axis_images(matrix) & ~np.eye(3, dtype=bool))
    if not (swaps_axes and _keeps_axes(matrix)):
        return
    if mesh.distinct_cell_types.isdisjoint(_AXIS_ALIGNED_TYPES):
        return
    celltypes = mesh.celltypes
    offsets = mesh.cell_offsets
    connectivity = mesh.cell_connectivity.copy()
    points = mesh.points
    rounding = 8 * np.finfo(points.dtype).eps * np.abs(points).max()
    for cell_type, n_corners in _AXIS_ALIGNED_TYPES.items():
        rows = offsets[np.flatnonzero(celltypes == cell_type), np.newaxis] + np.arange(n_corners)
        point_ids = connectivity[rows]
        corners = points[point_ids]
        lower_end = corners.min(axis=1, keepdims=True)
        upper_end = corners.max(axis=1, keepdims=True)
        extent = (upper_end - lower_end)[:, 0]
        above = corners - lower_end
        below = upper_end - corners
        # A corner is at the upper end of each axis along which it is nearer the cell's maximum
        upper = above > below
        # A cell off the axes has corners between its ends, and keeps its order
        tolerance = _AXIS_RTOL * extent.max(axis=1) + rounding
        aligned = np.minimum(above, below).max(axis=(1, 2)) <= tolerance
        if cell_type == CellType.PIXEL:
            # A pixel's corners vary along the two axes its plane spans, in order
            spanned = np.array([[1, 2], [0, 2], [0, 1]])[np.argmin(extent, axis=1)]
            upper = np.take_along_axis(upper, spanned[:, np.newaxis], axis=2)
        # Voxels and pixels list their corners along x first, then y, then z
        index = upper @ (1 << np.arange(upper.shape[2]))
        ordered = np.empty_like(point_ids)
        np.put_along_axis(ordered, index, point_ids, axis=1)
        # A collapsed cell has no corner order to restore
        distinct = (np.sort(index, axis=1) == np.arange(n_corners)).all(axis=1)
        sortable = aligned & distinct
        connectivity[rows[sortable]] = ordered[sortable]
    _unshare_cells(mesh)
    # The cell array is replaced in place, which keeps the faces of polyhedra
    mesh.GetCells().DeepCopy(pv.CellArray.from_arrays(offsets.copy(), connectivity))


def _mirror_cells(mesh: DataSet, matrix: NDArray[np.float64]) -> DataSet:
    """Return a reflected mesh with its cells reordered so they keep their orientation."""
    if isinstance(mesh, pv.PolyData):
        return mesh._reverse_sense(
            reverse_cells=True, reverse_normals=False, inplace=False, progress_bar=False
        )
    if isinstance(mesh, pv.UnstructuredGrid):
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
        # Voxels and pixels that the reflection puts off the axes keep their order
        kept_types = _UNORDERED_TYPES if _keeps_axes(matrix) else _OFF_AXIS_TYPES
        _restore_cells(reordered, mesh, kept_types)
        points = mesh.GetPoints()
        mesh.copy_structure(reordered)
        mesh.SetPoints(points)
    return mesh
