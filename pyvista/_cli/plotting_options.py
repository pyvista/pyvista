"""Command line options whose types come from ``pyvista.plotting``."""

from __future__ import annotations

from typing import Annotated

from cyclopts import Parameter

from pyvista.plotting._typing import ThemeOptions
from pyvista.plotting._typing import _AntiAliasingOptions
from pyvista.plotting._typing import _CameraViewOptions

from .utils import Groups

anti_aliasing = Annotated[_AntiAliasingOptions | None, Parameter(group=Groups.RENDERING)]
cpos = Annotated[_CameraViewOptions | None, Parameter(group=Groups.RENDERING)]
theme = Annotated[ThemeOptions | str | None, Parameter(group=Groups.PLOTTER)]
