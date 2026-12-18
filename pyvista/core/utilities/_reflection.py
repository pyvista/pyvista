"""Reorder the cells of reflected meshes so they keep their orientation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyvista as pv
from pyvista import _vtk
from pyvista.core.filters import _get_output
from pyvista.core.filters import _update_alg

if TYPE_CHECKING:
    from pyvista import DataSet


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
        _update_alg(alg)
        points = mesh.GetPoints()
        mesh.copy_structure(_get_output(alg, output_type=pv.UnstructuredGrid))
        mesh.SetPoints(points)
    return mesh
