"""Typing cases for :meth:`pyvista.DataObjectFilters.transform`."""

from __future__ import annotations

from type_assert import assert_types

import pyvista as pv
from tests.typing.meshes import explicit_structured
from tests.typing.meshes import image
from tests.typing.meshes import multiblock
from tests.typing.meshes import multiblock_poly
from tests.typing.meshes import pointset
from tests.typing.meshes import poly
from tests.typing.meshes import rectilinear
from tests.typing.meshes import structured
from tests.typing.meshes import unstructured


def a_transform() -> pv.Transform:
    """Return a transform with a translation composed into it."""
    return pv.Transform().translate((1.0, 2.0, 3.0))


# Every dataset gives back its own class
assert_types(poly().transform(a_transform(), inplace=False), pv.PolyData)  # type: ignore[ty:type-assertion-failure]
assert_types(image().transform(a_transform(), inplace=False), pv.ImageData)  # type: ignore[ty:type-assertion-failure]
assert_types(rectilinear().transform(a_transform(), inplace=False), pv.RectilinearGrid)  # type: ignore[ty:type-assertion-failure]
assert_types(structured().transform(a_transform(), inplace=False), pv.StructuredGrid)  # type: ignore[ty:type-assertion-failure]
assert_types(unstructured().transform(a_transform(), inplace=False), pv.UnstructuredGrid)  # type: ignore[ty:type-assertion-failure]
assert_types(explicit_structured().transform(a_transform(), inplace=False), pv.ExplicitStructuredGrid)  # type: ignore[ty:type-assertion-failure]
assert_types(pointset().transform(a_transform(), inplace=False), pv.PointSet)  # type: ignore[ty:type-assertion-failure]
assert_types(multiblock().transform(a_transform(), inplace=False), pv.MultiBlock)

# A declared block type survives the transform
assert_types(multiblock_poly().transform(a_transform(), inplace=False), pv.MultiBlock[pv.PolyData])  # type: ignore[ty:invalid-argument-type, ty:type-assertion-failure]
