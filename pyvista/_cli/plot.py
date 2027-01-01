"""`pyvista plot file.vtp --color=red` CLI (see below for more flags)."""

from __future__ import annotations

from typing import Annotated
from typing import Any

from cyclopts import Parameter

import pyvista as pv

from .plotting_options import Groups
from .plotting_options import anti_aliasing
from .plotting_options import background
from .plotting_options import border_color
from .plotting_options import border_width
from .plotting_options import cpos
from .plotting_options import eye_dome_lighting
from .plotting_options import full_screen
from .plotting_options import interactive
from .plotting_options import off_screen
from .plotting_options import parallel_projection
from .plotting_options import return_cpos
from .plotting_options import screenshot
from .plotting_options import show_axes
from .plotting_options import show_bounds
from .plotting_options import ssao
from .plotting_options import theme
from .plotting_options import volume
from .plotting_options import window_size
from .plotting_options import zoom
from .utils import HELP_KWARGS
from .utils import _kwargs_converter
from .utils import call_or_exit
from .utils import read_meshes
from .utils import skip_unreadable


def _plot(
    paths: Annotated[
        list[str],
        Parameter(
            consume_multiple=True,
            help=(
                'Paths to plot. Glob patterns (``*``, ``?``, ``[...]``) are expanded. '
                'Each match must be readable with ``pyvista.read``.'
            ),
            group=Groups.IN,
        ),
    ],
    /,
    *,
    skip_unreadable: skip_unreadable = False,
    off_screen: off_screen = None,
    full_screen: full_screen = None,
    screenshot: screenshot = None,
    interactive: interactive = True,
    window_size: window_size = None,
    cpos: cpos = None,
    show_bounds: show_bounds = False,
    show_axes: show_axes = None,
    background: background = None,
    text: Annotated[str, Parameter(group=Groups.RENDERING)] = '',
    eye_dome_lighting: eye_dome_lighting = False,
    volume: volume = False,
    parallel_projection: parallel_projection = False,
    return_cpos: return_cpos = False,
    anti_aliasing: anti_aliasing = None,
    zoom: zoom = None,
    border: Annotated[bool | None, Parameter(group=Groups.PLOTTER)] = None,
    border_color: border_color = None,
    border_width: border_width = None,
    theme: theme = None,
    ssao: ssao = False,
    static: Annotated[bool, Parameter(group=Groups.SUPP)] = False,
    **kwargs: Annotated[
        Any,
        Parameter(help=HELP_KWARGS, converter=_kwargs_converter, group=Groups.SUPP),
    ],
) -> None:
    """Run ``pyvista plot``, whose help text is registered in ``pyvista._cli``."""
    meshes = read_meshes(paths, skip_unreadable=skip_unreadable)
    if static:
        kwargs['static'] = True
    return call_or_exit(
        pv.plot,
        command='plot',
        var_item=meshes,
        off_screen=off_screen,
        full_screen=full_screen,
        screenshot=screenshot,
        interactive=interactive,
        cpos=cpos,
        window_size=window_size,
        show_bounds=show_bounds,
        show_axes=show_axes,
        background=background,
        text=text,
        eye_dome_lighting=eye_dome_lighting,
        volume=volume,
        parallel_projection=parallel_projection,
        return_cpos=return_cpos,
        anti_aliasing=anti_aliasing,
        zoom=zoom,
        border=border,
        border_color=border_color,
        border_width=border_width,
        theme=theme,
        ssao=ssao,
        **kwargs,
    )
