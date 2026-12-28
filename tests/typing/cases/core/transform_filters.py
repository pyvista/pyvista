"""Typing cases for the filters built on :meth:`pyvista.DataObjectFilters.transform`."""

from __future__ import annotations

from type_assert import assert_types

import pyvista as pv
from tests.typing.meshes import image
from tests.typing.meshes import multiblock_poly
from tests.typing.meshes import poly

# A dataset gives back its own class
assert_types(poly().reflect((0.0, 0.0, 1.0)), pv.PolyData)
assert_types(poly().rotate_x(30.0), pv.PolyData)
assert_types(poly().rotate_y(30.0), pv.PolyData)
assert_types(poly().rotate_z(30.0), pv.PolyData)
assert_types(poly().rotate_vector((0.0, 0.0, 1.0), 30.0), pv.PolyData)
assert_types(poly().rotate([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), pv.PolyData)
assert_types(poly().translate((1.0, 2.0, 3.0)), pv.PolyData)
assert_types(poly().scale(2.0), pv.PolyData)
assert_types(poly().resize(bounds_size=2.0), pv.PolyData)
assert_types(poly().flip_x(), pv.PolyData)
assert_types(poly().flip_y(), pv.PolyData)
assert_types(poly().flip_z(), pv.PolyData)
assert_types(poly().flip_normal((0.0, 0.0, 1.0)), pv.PolyData)
assert_types(image().translate((1.0, 2.0, 3.0)), pv.ImageData)

# A declared block type survives
assert_types(multiblock_poly().translate((1.0, 2.0, 3.0)), pv.MultiBlock[pv.PolyData])
assert_types(multiblock_poly().rotate_x(30.0), pv.MultiBlock[pv.PolyData])
assert_types(multiblock_poly().scale(2.0), pv.MultiBlock[pv.PolyData])
assert_types(multiblock_poly().flip_x(), pv.MultiBlock[pv.PolyData])
