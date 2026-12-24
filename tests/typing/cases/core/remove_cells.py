"""Typing cases for :meth:`pyvista.DataSetFilters.remove_cells`."""

from __future__ import annotations

from typing import Never

from type_assert import assert_types

import pyvista as pv
from tests.typing.meshes import explicit_structured
from tests.typing.meshes import image
from tests.typing.meshes import pointset
from tests.typing.meshes import poly
from tests.typing.meshes import rectilinear
from tests.typing.meshes import structured
from tests.typing.meshes import unstructured

assert_types(poly().remove_cells([0]), pv.PolyData)
assert_types(image().remove_cells([0]), pv.UnstructuredGrid)
assert_types(rectilinear().remove_cells([0]), pv.UnstructuredGrid)
assert_types(structured().remove_cells([0]), pv.UnstructuredGrid)
assert_types(unstructured().remove_cells([0]), pv.UnstructuredGrid)
assert_types(explicit_structured().remove_cells([0]), pv.UnstructuredGrid)

assert_types(pointset().remove_cells([0]), Never)

# Only the classes the output can be copied back into work in place; the rest raise
assert_types(poly().remove_cells([0], inplace=True), pv.PolyData)
assert_types(unstructured().remove_cells([0], inplace=True), pv.UnstructuredGrid)
assert_types(image().remove_cells([0], inplace=True), Never)
assert_types(rectilinear().remove_cells([0], inplace=True), Never)
assert_types(structured().remove_cells([0], inplace=True), Never)
assert_types(explicit_structured().remove_cells([0], inplace=True), Never)
