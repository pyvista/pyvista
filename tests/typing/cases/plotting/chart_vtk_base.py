"""Typing cases for passing chart and plot classes where their VTK base is expected."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Literal
from typing import overload

from type_assert import assert_types

import pyvista as pv
from pyvista import _vtk

if TYPE_CHECKING:
    from pyvista.plotting.charts import _Chart
    from pyvista.plotting.charts import _Plot
    from pyvista.plotting.charts import _VTKChart


def chart() -> _Chart:
    """Return a chart typed as the abstract chart."""
    return pv.ChartMPL()


def vtk_chart() -> _VTKChart:
    """Return a chart typed as the abstract VTK chart."""
    return pv.Chart2D()


def plot() -> _Plot:
    """Return a plot typed as the abstract plot."""
    return pv.Chart2D().line([0, 1], [0, 1])


@overload
def is_vtk_chart(item: _vtk.vtkChart) -> Literal[True]: ...
@overload
def is_vtk_chart(item: _vtk.vtkContextItem) -> bool: ...
def is_vtk_chart(item: _vtk.vtkContextItem) -> bool:
    """Return whether the item is a VTK chart."""
    return isinstance(item, _vtk.vtkChart)


def is_vtk_plot(item: _vtk.vtkPlot) -> bool:
    """Return whether the item is a VTK plot."""
    return bool(item.IsA('vtkPlot'))


assert_types(is_vtk_chart(pv.Chart2D()), Literal[True])
assert_types(is_vtk_chart(pv.ChartMPL()), bool)
assert_types(is_vtk_chart(chart()), bool)
assert_types(is_vtk_chart(vtk_chart()), Literal[True])
assert_types(is_vtk_plot(plot()), bool)
