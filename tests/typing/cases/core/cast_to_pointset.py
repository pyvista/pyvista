"""Typing cases for :meth:`pyvista.DataSet.cast_to_pointset`."""

from __future__ import annotations

from typing import Never

from type_assert import assert_types

import pyvista as pv
from tests.typing.meshes import image
from tests.typing.meshes import pointset
from tests.typing.meshes import poly
from tests.typing.meshes import unstructured

assert_types(poly().cast_to_pointset(), pv.PointSet)
assert_types(image().cast_to_pointset(), pv.PointSet)
assert_types(unstructured().cast_to_pointset(pass_cell_data=True), pv.PointSet)
assert_types(pointset().cast_to_pointset(), pv.PointSet)

# A point cloud has no cell data to pass
assert_types(pointset().cast_to_pointset(pass_cell_data=True), Never)
