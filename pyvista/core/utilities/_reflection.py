"""Reorder the cells of reflected meshes so they keep their orientation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import pyvista as pv
from pyvista import _vtk
from pyvista.core.celltype import CellType
from pyvista.core.filters import _get_output
from pyvista.core.filters import _update_alg

if TYPE_CHECKING:
    from pyvista import DataSet
    from pyvista import UnstructuredGrid

# Cells that vtkReflectionFilter reorders into invalid cells
_UNORDERED_TYPES = (
    CellType.TRIANGLE_STRIP,
    CellType.BIQUADRATIC_TRIANGLE,
    CellType.QUADRATIC_POLYGON,
)


def _restore_cells(reordered: UnstructuredGrid, mesh: UnstructuredGrid) -> None:
    """Give the reordered cells of the unordered types the points the mesh lists for them."""
    unordered = np.isin(mesh.celltypes, _UNORDERED_TYPES)
    if not unordered.any():
        return
    cells = mesh.GetCells()
    reordered_cells = reordered.GetCells()
    offsets = cells.GetOffsetsArray()
    connectivity = cells.GetConnectivityArray().NewInstance()
    connectivity.DeepCopy(cells.GetConnectivityArray())
    # Cells of every other type keep their size, so they fill the same places
    kept = ~np.repeat(unordered, np.diff(_vtk.vtk_to_numpy(offsets)))
    reordered_kept = ~np.repeat(
        unordered, np.diff(_vtk.vtk_to_numpy(reordered_cells.GetOffsetsArray()))
    )
    reordered_connectivity = _vtk.vtk_to_numpy(reordered_cells.GetConnectivityArray())
    _vtk.vtk_to_numpy(connectivity)[kept] = reordered_connectivity[reordered_kept]
    reordered_cells.SetData(offsets, connectivity)


def _mirror_cells(mesh: DataSet) -> DataSet:
    """Return a reflected mesh with its cells reordered so they keep their orientation."""
    if isinstance(mesh, pv.PolyData):
        return mesh._reverse_sense(
            reverse_cells=True, reverse_normals=False, inplace=False, progress_bar=False
        )
    if isinstance(mesh, pv.UnstructuredGrid):
        # Only the cells vtkReflectionFilter reorders are used, not the points it moves
        structure = pv.UnstructuredGrid()
        structure.copy_structure(mesh)
        alg = _vtk.vtkReflectionFilter()
        alg.SetInputData(structure)
        alg.SetCopyInput(False)
        # It warns about the unordered cells
        with pv.vtk_verbosity('off'), pv.VtkErrorCatcher(send_to_logging=False):
            _update_alg(alg)
        reordered = _get_output(alg, output_type=pv.UnstructuredGrid)
        _restore_cells(reordered, mesh)
        points = mesh.GetPoints()
        mesh.copy_structure(reordered)
        mesh.SetPoints(points)
    return mesh
