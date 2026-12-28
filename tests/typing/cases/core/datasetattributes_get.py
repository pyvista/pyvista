"""Typing cases for :meth:`pyvista.DataSetAttributes.get`."""

from __future__ import annotations

from typing import Literal

from type_assert import assert_types

import pyvista as pv
from tests.typing.meshes import poly


def an_int() -> int:
    """Return an integer typed as ``int``, not as a literal."""
    return 0


def a_str() -> str:
    """Return a string typed as ``str``, not as a literal."""
    return 'default'


assert_types(poly().point_data.get('Normals'), pv.pyvista_ndarray | None)
assert_types(poly().point_data.get('missing'), pv.pyvista_ndarray | None)

# The default's type joins the return type
assert_types(poly().point_data.get('missing', an_int()), pv.pyvista_ndarray | int)
assert_types(poly().point_data.get('Normals', a_str()), pv.pyvista_ndarray | str)

# mypy widens a literal default
assert_types(poly().point_data.get('missing', 0), pv.pyvista_ndarray | int)  # type: ignore[ty:type-assertion-failure]
assert_types(poly().point_data.get('Normals', 'default'), pv.pyvista_ndarray | str)  # type: ignore[ty:type-assertion-failure]

# ty keeps a literal default
assert_types(poly().point_data.get('missing', 0), pv.pyvista_ndarray | Literal[0])  # type: ignore[assert-type]
assert_types(poly().point_data.get('Normals', 'default'), pv.pyvista_ndarray | Literal['default'])  # type: ignore[assert-type]
