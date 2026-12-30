"""Typing cases for the ``reader`` property of the reader classes."""

from __future__ import annotations

from type_assert import assert_types
from type_assert import skip_runtime

import pyvista as pv
from pyvista import _vtk
from pyvista import examples
from tests.typing.cases.core.basereader_read import a_file
from tests.typing.meshes import poly

assert_types(pv.PLYReader(examples.spherefile).reader, _vtk.vtkPLYReader)
assert_types(pv.XMLPolyDataReader(a_file(poly(), '.vtp')).reader, _vtk.vtkXMLPolyDataReader)

with skip_runtime(reason='these readers need a file which is not built in'):
    # A parallel reader wraps another VTK class than the reader it subclasses
    assert_types(pv.OpenFOAMReader('mesh.foam').reader, _vtk.vtkOpenFOAMReader)
    assert_types(pv.POpenFOAMReader('mesh.foam').reader, _vtk.vtkPOpenFOAMReader)
    assert_types(pv.ExodusIIReader('mesh.e').reader, _vtk.vtkExodusIIReader)
    assert_types(pv.PExodusIIReader('mesh.e.4.0').reader, _vtk.vtkPExodusIIReader)
