"""Typing cases for :meth:`pyvista.UnstructuredGridFilters.convert_axis_aligned_cells`."""

from __future__ import annotations

from typing import Never

from type_assert import assert_types

import pyvista as pv
from tests.typing.meshes import image
from tests.typing.meshes import rectilinear
from tests.typing.meshes import unstructured


class CustomGrid(pv.UnstructuredGrid):
    """A subclass of an unstructured grid."""


# An unstructured grid gives back its own class
assert_types(unstructured().convert_axis_aligned_cells(), pv.UnstructuredGrid)
assert_types(unstructured().convert_axis_aligned_cells(inplace=True), pv.UnstructuredGrid)
assert_types(CustomGrid(unstructured()).convert_axis_aligned_cells(), CustomGrid)
assert_types(CustomGrid(unstructured()).convert_axis_aligned_cells(inplace=True), CustomGrid)

# An image or rectilinear grid is cast
assert_types(image().convert_axis_aligned_cells(), pv.UnstructuredGrid)
assert_types(image().convert_axis_aligned_cells(inplace=False), pv.UnstructuredGrid)
assert_types(rectilinear().convert_axis_aligned_cells(), pv.UnstructuredGrid)
assert_types(rectilinear().convert_axis_aligned_cells(inplace=False), pv.UnstructuredGrid)

# Neither can be converted in place
assert_types(image().convert_axis_aligned_cells(inplace=True), Never)
assert_types(rectilinear().convert_axis_aligned_cells(inplace=True), Never)


# Never called; an ignore is reported as unused if its call ever type checks
def wrong_arguments() -> None:  # pragma: no cover
    """Call the filter with arguments a type checker rejects."""
    unstructured().convert_axis_aligned_cells(True)  # type: ignore[mypy:call-arg, ty:no-matching-overload]
    unstructured().convert_axis_aligned_cells(inplace='yes')  # type: ignore[mypy:arg-type, ty:no-matching-overload]
    image().convert_axis_aligned_cells(bogus=1)  # type: ignore[mypy:call-overload, ty:no-matching-overload]
