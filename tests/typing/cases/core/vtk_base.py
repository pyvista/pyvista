"""Typing cases for passing abstract PyVista classes where their VTK base is expected."""

from __future__ import annotations

from type_assert import assert_types

import pyvista as pv
from pyvista import _vtk
from tests.typing.meshes import poly


def dataset() -> pv.DataSet:
    """Return a mesh typed as the abstract dataset."""
    return poly()


def data_object() -> pv.DataObject:
    """Return a mesh typed as the abstract data object."""
    return poly()


def as_vtk_dataset(mesh: _vtk.vtkDataSet) -> _vtk.vtkDataSet:
    """Return the input."""
    return mesh


def as_vtk_data_object(mesh: _vtk.vtkDataObject) -> _vtk.vtkDataObject:
    """Return the input."""
    return mesh


assert_types(as_vtk_dataset(dataset()), _vtk.vtkDataSet)
assert_types(as_vtk_data_object(data_object()), _vtk.vtkDataObject)
assert_types(as_vtk_data_object(dataset()), _vtk.vtkDataObject)
