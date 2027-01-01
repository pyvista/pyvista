"""Options shared by the plotting commands."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from cyclopts import Parameter

from pyvista.plotting._typing import ThemeOptions
from pyvista.plotting._typing import _AntiAliasingOptions
from pyvista.plotting._typing import _CameraViewOptions


class Groups(StrEnum):
    """Groups for the arguments of the plotting CLI commands."""

    PLOTTER = 'Plotter init'
    RENDERING = 'Rendering'
    SUPP = 'Supplementary'
    IN = 'Inputs'
    RETURN = 'Return'


def _validator_window_size(type_: type, value: list[int] | None) -> None:  # noqa: ARG001
    """Check that a window size is a pair of integers."""
    if value is not None and len(value) != 2:
        msg = 'Window size must be a list of two integers.'
        raise ValueError(msg)


# Arguments of `pyvista plot` and `pyvista compare` which mean the same thing in both,
# declared once so the two commands cannot drift apart from each other. Named after the
# parameter each stands in for, as `skip_unreadable` above already is, since a command
# uses one as both the annotation and, shadowing it, the parameter's own name.
off_screen = Annotated[bool | None, Parameter(group=Groups.PLOTTER)]
full_screen = Annotated[bool | None, Parameter(group=Groups.RENDERING)]
screenshot = Annotated[str | None, Parameter(group=Groups.PLOTTER)]
interactive = Annotated[bool, Parameter(group=Groups.PLOTTER)]
window_size = Annotated[
    list[int] | None,
    Parameter(consume_multiple=True, validator=_validator_window_size, group=Groups.PLOTTER),
]
cpos = Annotated[_CameraViewOptions | None, Parameter(group=Groups.RENDERING)]
show_bounds = Annotated[bool, Parameter(group=Groups.RENDERING)]
show_axes = Annotated[bool | None, Parameter(group=Groups.RENDERING)]
zoom = Annotated[float | str | None, Parameter(group=Groups.RENDERING)]
volume = Annotated[bool, Parameter(group=Groups.RENDERING)]
border_color = Annotated[str | None, Parameter(group=Groups.PLOTTER)]
border_width = Annotated[float | None, Parameter(group=Groups.PLOTTER)]
theme = Annotated[ThemeOptions | str | None, Parameter(group=Groups.PLOTTER)]
background = Annotated[str | None, Parameter(group=Groups.RENDERING)]
eye_dome_lighting = Annotated[bool, Parameter(group=Groups.RENDERING)]
parallel_projection = Annotated[bool, Parameter(group=Groups.RENDERING)]
anti_aliasing = Annotated[_AntiAliasingOptions | None, Parameter(group=Groups.RENDERING)]
ssao = Annotated[bool, Parameter(group=Groups.RENDERING)]
return_cpos = Annotated[bool, Parameter(group=Groups.RETURN)]
