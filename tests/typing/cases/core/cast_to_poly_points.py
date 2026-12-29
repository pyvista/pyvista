"""Typing cases for :meth:`pyvista.DataSet.cast_to_poly_points`."""

from __future__ import annotations

from typing import Never

from type_assert import assert_types

import pyvista as pv
from tests.typing.meshes import image
from tests.typing.meshes import pointset
from tests.typing.meshes import poly
from tests.typing.meshes import unstructured

assert_types(poly().cast_to_poly_points(), pv.PolyData)
assert_types(image().cast_to_poly_points(), pv.PolyData)
assert_types(unstructured().cast_to_poly_points(pass_cell_data=True), pv.PolyData)
assert_types(pointset().cast_to_poly_points(), pv.PolyData)

# A point cloud has no cell data to pass
assert_types(pointset().cast_to_poly_points(pass_cell_data=True), Never)
