"""Typing cases for the ``reader`` property of the reader classes."""

from __future__ import annotations

from type_assert import assert_types

from pyvista import _vtk
from pyvista.core.utilities.reader import OpenFOAMReader
from pyvista.core.utilities.reader import POpenFOAMReader
from pyvista.core.utilities.reader import STLReader
from pyvista.core.utilities.reader import XMLPolyDataReader

assert_types(STLReader('mesh.stl').reader, _vtk.vtkSTLReader)
assert_types(XMLPolyDataReader('mesh.vtp').reader, _vtk.vtkXMLPolyDataReader)
assert_types(OpenFOAMReader('mesh.foam').reader, _vtk.vtkOpenFOAMReader)
assert_types(POpenFOAMReader('mesh.foam').reader, _vtk.vtkPOpenFOAMReader)
