"""Typing cases for the ``writer`` property of the writer classes."""

from __future__ import annotations

from type_assert import assert_types

import pyvista as pv
from pyvista import _vtk
from pyvista.core.utilities.writer import BMPWriter
from pyvista.core.utilities.writer import EnSightWriter
from pyvista.core.utilities.writer import PLYWriter
from pyvista.core.utilities.writer import PolyDataWriter
from pyvista.core.utilities.writer import XMLPolyDataWriter
from tests.typing.meshes import poly

MESH = poly()

assert_types(PLYWriter('mesh.ply', MESH).writer, _vtk.vtkPLYWriter)
assert_types(PolyDataWriter('mesh.vtk', MESH).writer, _vtk.vtkPolyDataWriter)
assert_types(EnSightWriter('mesh.case', pv.UnstructuredGrid()).writer, _vtk.vtkEnSightWriter)
assert_types(XMLPolyDataWriter('mesh.vtp', MESH).writer, _vtk.vtkXMLPolyDataWriter)
assert_types(BMPWriter('image.bmp', pv.ImageData()).writer, _vtk.vtkBMPWriter)


class _AlgorithmWriter(pv.BaseWriter[pv.PolyData, _vtk.vtkCleanPolyData]):
    """Writer wrapping a VTK class outside the built-in writer families."""

    def __init__(self) -> None:
        """Create the VTK object only."""
        self._writer = _vtk.vtkCleanPolyData()


assert_types(_AlgorithmWriter().writer, _vtk.vtkCleanPolyData)
