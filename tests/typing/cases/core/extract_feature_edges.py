"""Typing cases for :meth:`pyvista.DataSetFilters.extract_feature_edges`."""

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

# Edges come back as a surface, whatever went in
assert_types(poly().extract_feature_edges(), pv.PolyData)
assert_types(image().extract_feature_edges(), pv.PolyData)
assert_types(rectilinear().extract_feature_edges(), pv.PolyData)
assert_types(structured().extract_feature_edges(), pv.PolyData)
assert_types(unstructured().extract_feature_edges(), pv.PolyData)
assert_types(explicit_structured().extract_feature_edges(), pv.PolyData)

assert_types(pointset().extract_feature_edges(), Never)
