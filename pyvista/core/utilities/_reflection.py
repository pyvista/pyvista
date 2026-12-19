"""Reorder the cells of reflected meshes so they keep their orientation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import pyvista as pv
from pyvista import _vtk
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


def _restore_cells(reordered: UnstructuredGrid, mesh: UnstructuredGrid) -> None:
    """Give the cells of the unordered types the mesh's points, reversed unless strips."""
    celltypes = mesh.celltypes
    unordered = np.isin(celltypes, _UNORDERED_TYPES)
    if not unordered.any():
        return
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


def _mirror_cells(mesh: DataSet) -> DataSet:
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
        _restore_cells(reordered, mesh)
        points = mesh.GetPoints()
        mesh.copy_structure(reordered)
        mesh.SetPoints(points)
    return mesh
