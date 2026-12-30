"""Typing cases for :meth:`pyvista.MultiBlock.__init__`."""

from __future__ import annotations

from pathlib import Path
import tempfile

from type_assert import assert_types

import pyvista as pv
from pyvista import DataSet
from pyvista import ImageData
from pyvista import MultiBlock
from pyvista import PolyData
from pyvista import _vtk
from tests.typing.meshes import image
from tests.typing.meshes import multiblock
from tests.typing.meshes import multiblock_poly
from tests.typing.meshes import poly


def a_file() -> str:
    """Write a composite to a temporary file and return its path."""
    path = Path(tempfile.mkdtemp()) / 'mesh.vtm'
    multiblock().save(path)
    return str(path)


def mixed_datasets() -> list[DataSet]:
    """Return datasets of two classes, typed by their common base."""
    return [poly(), image()]


def a_vtk_composite() -> _vtk.vtkMultiBlockDataSet:
    """Return a composite typed only as the VTK class."""
    return _vtk.vtkMultiBlockDataSet()


# The blocks passed in name the block type
assert_types(pv.MultiBlock([poly()]), MultiBlock[PolyData])
assert_types(pv.MultiBlock((poly(), poly())), MultiBlock[PolyData])
assert_types(pv.MultiBlock({'mesh': poly()}), MultiBlock[PolyData])
assert_types(pv.MultiBlock([poly(), None]), MultiBlock[PolyData | None])
assert_types(pv.MultiBlock(mixed_datasets()), MultiBlock[DataSet])
assert_types(pv.MultiBlock([multiblock_poly()]), MultiBlock[MultiBlock[PolyData]])

# mypy joins blocks of two classes to their common base
assert_types(pv.MultiBlock([poly(), image()]), MultiBlock[DataSet])  # type: ignore[ty:type-assertion-failure]

# ty keeps blocks of two classes as a union
assert_types(pv.MultiBlock([poly(), image()]), MultiBlock[PolyData | ImageData])  # type: ignore[assert-type]

# Copying keeps the block type
assert_types(pv.MultiBlock(multiblock_poly()), MultiBlock[PolyData])
assert_types(pv.MultiBlock(multiblock_poly(), deep=True), MultiBlock[PolyData])

# With no blocks to read it from, the block type stays open
assert_types(pv.MultiBlock(), MultiBlock)
assert_types(pv.MultiBlock(a_vtk_composite()), MultiBlock)
assert_types(pv.MultiBlock(a_file()), MultiBlock)
assert_types(pv.MultiBlock(Path(a_file())), MultiBlock)

# mypy gives an empty list the open block type, and ty leaves it unknown
assert_types(pv.MultiBlock([]), MultiBlock)  # type: ignore[ty:type-assertion-failure]

# A raw VTK block is wrapped, so the block type stays open
assert_types(pv.MultiBlock([_vtk.vtkPolyData()]), MultiBlock)
assert_types(pv.MultiBlock({'mesh': _vtk.vtkPolyData()}), MultiBlock)

# Reader options reach `pyvista.read`
assert_types(pv.MultiBlock(a_file(), force_ext='.vtm'), MultiBlock)

# A declared block type is kept, so blocks of a subclass widen to it
declared: MultiBlock[DataSet] = pv.MultiBlock([poly()])
assert_types(declared, MultiBlock[DataSet])
