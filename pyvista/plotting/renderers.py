"""Organize Renderers for ``pyvista.Plotter``."""

from __future__ import annotations

from collections.abc import Sequence
import itertools
import re
from typing import TYPE_CHECKING
import weakref

import numpy as np
import pyvista_validation as _validation

import pyvista as pv
from pyvista import _vtk
from pyvista.core.utilities.misc import _NoNewAttrMixin

from .background_renderer import BackgroundRenderer
from .colors import Color
from .renderer import Renderer

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from typing import Any

    import cycler
    from numpy.typing import NDArray

    from pyvista.core._typing_core import VectorLikeFloat
    from pyvista.core._typing_core import VectorLikeInt

    from ._typing import BorderOptions
    from ._typing import Chart
    from ._typing import ColorLike
    from .plotter import BasePlotter

_SeamSegment = tuple[tuple[float, float], tuple[float, float]]

# What each accepted `border` value draws, as (draw_interior, draw_exterior).
_BORDER_MODES: dict[bool | str, tuple[bool, bool]] = {
    True: (True, True),
    False: (False, False),
    'interior': (True, False),
    'exterior': (False, True),
}


def _merge_intervals(
    intervals: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Merge a list of ``(start, end)`` intervals that touch or overlap."""
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged: list[tuple[float, float]] = [intervals[0]]
    for start, end in intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def _collect_seam_segments(
    viewports: list[tuple[float, float, float, float]],
    *,
    interior: bool = True,
    exterior: bool = False,
) -> list[_SeamSegment]:
    """Return line segments describing the requested viewport edges.

    Every edge of every viewport is either *interior* (it lies
    strictly inside the render window ``(0, 1) x (0, 1)``, that is, it's
    shared with a neighboring viewport) or *exterior* (it lies on the
    outer perimeter of the render window, at ``0`` or ``1``). Edges
    are contributed to a vertical or horizontal group keyed by their
    axial coordinate, and each group's intervals are then merged, so
    adjacent cells sharing an edge produce a single continuous line
    rather than one segment per contributor—this applies just as
    much to the outer perimeter (each side is typically touched by
    several renderers) as it does to interior seams. The resulting
    segments are meant to be drawn once from a single overlay actor
    so that every line rasterizes to a single pixel row/column
    regardless of how any one neighbor's viewport happens to round.

    Parameters
    ----------
    viewports : list[tuple[float, float, float, float]]
        ``(xmin, ymin, xmax, ymax)`` viewport of every renderer, in
        normalized viewport coordinates.

    interior : bool, default: True
        Include seams shared between neighboring viewports.

    exterior : bool, default: False
        Include the outer perimeter of the occupied plotting area.

    Returns
    -------
    list[_SeamSegment]
        Line segments in normalized viewport coordinates.

    """
    vertical: dict[float, list[tuple[float, float]]] = {}
    horizontal: dict[float, list[tuple[float, float]]] = {}
    for xmin, ymin, xmax, ymax in viewports:
        if interior and xmax < 1.0:
            vertical.setdefault(xmax, []).append((ymin, ymax))
        if interior and xmin > 0.0:
            vertical.setdefault(xmin, []).append((ymin, ymax))
        if interior and ymax < 1.0:
            horizontal.setdefault(ymax, []).append((xmin, xmax))
        if interior and ymin > 0.0:
            horizontal.setdefault(ymin, []).append((xmin, xmax))
        if exterior and xmax == 1.0:
            vertical.setdefault(1.0, []).append((ymin, ymax))
        if exterior and xmin == 0.0:
            vertical.setdefault(0.0, []).append((ymin, ymax))
        if exterior and ymax == 1.0:
            horizontal.setdefault(1.0, []).append((xmin, xmax))
        if exterior and ymin == 0.0:
            horizontal.setdefault(0.0, []).append((xmin, xmax))

    segments: list[_SeamSegment] = []
    for x, intervals in vertical.items():
        for y0, y1 in _merge_intervals(intervals):
            segments.append(((x, y0), (x, y1)))
    for y, intervals in horizontal.items():
        for x0, x1 in _merge_intervals(intervals):
            segments.append(((x0, y), (x1, y)))
    return segments


def _make_seam_line_actor(
    segments: list[_SeamSegment],
    *,
    color: ColorLike,
    width: float,
) -> _vtk.vtkActor2D:
    """Build a 2D actor drawing ``segments`` as lines, in normalized viewport coordinates."""
    points = _vtk.vtkPoints()
    lines = _vtk.vtkCellArray()
    for (x0, y0), (x1, y1) in segments:
        p0 = points.InsertNextPoint(x0, y0, 0.0)
        p1 = points.InsertNextPoint(x1, y1, 0.0)
        lines.InsertNextCell(2)
        lines.InsertCellPoint(p0)
        lines.InsertCellPoint(p1)
    poly = _vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetLines(lines)

    coordinate = _vtk.vtkCoordinate()
    coordinate.SetCoordinateSystemToNormalizedViewport()

    mapper = _vtk.vtkPolyDataMapper2D()
    mapper.SetInputData(poly)
    mapper.SetTransformCoordinate(coordinate)

    actor = _vtk.vtkActor2D()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(Color(color).float_rgb)
    actor.GetProperty().SetLineWidth(width)
    return actor


class Renderers(_NoNewAttrMixin):
    """Organize Renderers for ``pyvista.Plotter``.

    Parameters
    ----------
    plotter : pyvista.Plotter
        The PyVista plotter.

    shape : str | sequence[int], optional
        The initial shape of the PyVista plotter, ``(rows, columns)``, or a
        string descriptor such as ``'3|1'``.

    splitting_position : float, optional
        The position to place the splitting line between plots.

    row_weights : sequence, optional
        The weights of the rows when the plot window is resized.

    col_weights : sequence, optional
        The weights of the columns when the plot window is resized.

    groups : sequence[sequence[int | slice]], optional
        A list of sequences that defines the grouping of the sub-datasets.

    border : bool | 'interior' | 'exterior', optional
        Draw a border around the plotting area. ``True`` draws both
        an outer frame and lines between subplots; ``False`` draws
        neither. ``'interior'`` draws only the lines between
        subplots, and ``'exterior'`` only the outer frame. For a
        single subplot, there are no neighbors to separate, so
        ``'interior'`` has no effect and ``'exterior'`` draws the
        same thing as ``True``. Defaults to ``False`` for a single
        subplot and ``'interior'`` for more than one.

        .. versionchanged:: 0.49

            Previously a plain ``bool`` that, when ``True``, drew a
            border around every individual subplot rather than the
            plotting area as a whole, and defaulted to ``True`` for
            more than one subplot.

    border_color : ColorLike, optional
        The color of the border and/or subplot seams. Defaults to
        :attr:`pyvista.global_theme.border_color
        <pyvista.plotting.themes.Theme.border_color>`.

    border_width : float, optional
        The width of the border and/or subplot seams. Defaults to
        :attr:`pyvista.global_theme.border_width
        <pyvista.plotting.themes.Theme.border_width>`.

    """

    def __init__(
        self,
        plotter: BasePlotter,
        *,
        shape: str | VectorLikeInt = (1, 1),
        splitting_position: float | None = None,
        row_weights: VectorLikeFloat | None = None,
        col_weights: VectorLikeFloat | None = None,
        groups: Sequence[Sequence[int | slice]] | None = None,
        border: BorderOptions | None = None,
        border_color: ColorLike | None = None,
        border_width: float | None = None,
    ) -> None:
        """Initialize renderers."""
        self._active_index = 0  # index of the active renderer
        self._plotter = weakref.proxy(plotter)
        self._renderers = []
        self._shadow_renderer = None

        # `np.array_equal` (rather than `shape == (1, 1)`) also accepts a list or
        # array `shape`, and never raises on a shape it can't compare (e.g. a
        # string descriptor -- always multiple subplots regardless).
        if border is None:
            is_single_subplot = not isinstance(shape, str) and np.array_equal(shape, (1, 1))
            border = False if is_single_subplot else 'interior'
        _validation.check_contains(list(_BORDER_MODES), must_contain=border, name='border')
        draw_interior, draw_exterior = _BORDER_MODES[border]
        if border_color is None:
            border_color = plotter.theme.border_color
        if border_width is None:
            border_width = plotter.theme.border_width

        self.groups = np.empty((0, 4), dtype=int)

        if isinstance(shape, str):
            descriptor = re.fullmatch(r'(\d+)([|/])(\d+)', shape)
            if descriptor is None:
                msg = (
                    '"shape" string descriptor must be two integers separated by '
                    f'"|" or "/", for example "3|1" or "4/2". Got {shape!r}.'
                )
                raise ValueError(msg)
            first, separator, second = int(descriptor[1]), descriptor[2], int(descriptor[3])
            if first <= 0 or second <= 0:
                msg = f'"shape" must contain only positive integers. Got {shape!r}.'
                raise ValueError(msg)
            if separator == '|':
                n, m = first, second
                rangen = reversed(range(n))
                rangem = reversed(range(m))
            else:
                m, n = first, second
                rangen = range(n)  # type: ignore[mypy:assignment]
                rangem = range(m)  # type: ignore[mypy:assignment]

            if splitting_position is None:
                splitting_position = pv.global_theme.multi_rendering_splitting_position

            if splitting_position is None:
                xsplit = m / (n + m) if n >= m else 1 - n / (n + m)
            else:
                xsplit = splitting_position

            for i in rangen:
                arenderer = Renderer(
                    self._plotter,
                    border=draw_exterior,
                    border_color=border_color,
                    border_width=border_width,
                )
                if '|' in shape:
                    arenderer.viewport = (0, i / n, xsplit, (i + 1) / n)
                else:
                    arenderer.viewport = (i / n, 0, (i + 1) / n, xsplit)
                self._renderers.append(arenderer)
            for i in rangem:
                arenderer = Renderer(
                    self._plotter,
                    border=draw_exterior,
                    border_color=border_color,
                    border_width=border_width,
                )
                if '|' in shape:
                    arenderer.viewport = (xsplit, i / m, 1, (i + 1) / m)
                else:
                    arenderer.viewport = (i / m, xsplit, (i + 1) / m, 1)
                self._renderers.append(arenderer)

            self._shape: tuple[int] | tuple[int, int] = (n + m,)
            self._render_idxs = np.arange(n + m)

        else:
            _validation.check_instance(shape, (np.ndarray, Sequence), name='"shape"')
            if len(shape) != 2:
                msg = '"shape" must have length 2.'
                raise ValueError(msg)
            shape = np.asarray(shape)
            if not np.issubdtype(shape.dtype, np.integer) or (shape <= 0).any():
                msg = '"shape" must contain only positive integers.'
                raise ValueError(msg)
            # always assign shape as a tuple of native ints
            self._shape = (int(shape[0]), int(shape[1]))
            self._render_idxs = np.empty(self._shape, dtype=int)
            # Check if row and col weights correspond to given shape,
            # or initialize them to defaults (equally weighted).

            # and convert to normalized offsets
            if row_weights is None:
                row_weights = np.ones(shape[0])
            if col_weights is None:
                col_weights = np.ones(shape[1])

            # also make flattening and abs explicit
            row_weights = np.abs(np.asanyarray(row_weights).ravel())
            col_weights = np.abs(np.asanyarray(col_weights).ravel())
            if row_weights.size != shape[0]:
                msg = (
                    f'"row_weights" must have {shape[0]} items '
                    f'for {shape[0]} rows of subplots, not '
                    f'{row_weights.size}.'
                )
                raise ValueError(msg)
            if col_weights.size != shape[1]:
                msg = (
                    f'"col_weights" must have {shape[1]} items '
                    f'for {shape[1]} columns of subplots, not '
                    f'{col_weights.size}.'
                )
                raise ValueError(msg)
            row_off = np.cumsum(row_weights) / np.sum(row_weights)
            row_off = 1 - np.concatenate(([0], row_off))
            col_off = np.cumsum(col_weights) / np.sum(col_weights)
            col_off = np.concatenate(([0], col_off))

            # Check and convert groups to internal format (Nx4 matrix
            # where every row contains the row and col index of the
            # top left cell)

            if groups is not None:
                _validation.check_instance(groups, Sequence, name='"groups"')
                for group in groups:
                    _validation.check_instance(group, Sequence, name='Each group entry')
                    if len(group) != 2:
                        msg = 'Each group entry must have length 2.'
                        raise ValueError(msg)

                    entry_rows, entry_cols = group[0], group[1]
                    rows = (
                        np.arange(shape[0], dtype=int)[entry_rows]
                        if isinstance(entry_rows, slice)
                        else np.asarray(entry_rows)
                    )
                    cols = (
                        np.arange(shape[1], dtype=int)[entry_cols]
                        if isinstance(entry_cols, slice)
                        else np.asarray(entry_cols)
                    )
                    # Get the normalized group, i.e. extract top left corner
                    # and bottom right corner from the given rows and cols
                    norm_group = [np.min(rows), np.min(cols), np.max(rows), np.max(cols)]
                    # Check for overlap with already defined groups:
                    for i, j in itertools.product(
                        range(norm_group[0], norm_group[2] + 1),
                        range(norm_group[1], norm_group[3] + 1),
                    ):
                        if self.loc_to_group((i, j)) is not None:
                            msg = f'Groups cannot overlap. Overlap found at position {(i, j)}.'
                            raise ValueError(msg)
                    self.groups = np.concatenate(
                        (self.groups, np.array([norm_group], dtype=int)),
                        axis=0,
                    )
            # Create subplot renderers
            for row, col in itertools.product(range(shape[0]), range(shape[1])):
                group_index = self.loc_to_group((row, col))
                nb_rows = None
                nb_cols = None
                if group_index is not None:
                    if row == self.groups[group_index, 0] and col == self.groups[group_index, 1]:
                        # Only add renderer for first location of the group
                        nb_rows = int(
                            1 + self.groups[group_index, 2] - self.groups[group_index, 0]
                        )
                        nb_cols = int(
                            1 + self.groups[group_index, 3] - self.groups[group_index, 1]
                        )
                else:
                    nb_rows = 1
                    nb_cols = 1
                if nb_rows is not None and nb_cols is not None:
                    renderer = Renderer(
                        self._plotter,
                        border=draw_exterior,
                        border_color=border_color,
                        border_width=border_width,
                    )
                    x0 = col_off[col]
                    y0 = row_off[row + nb_rows]
                    x1 = col_off[col + nb_cols]
                    y1 = row_off[row]
                    renderer.viewport = (x0, y0, x1, y1)
                    self._render_idxs[row, col] = len(self)
                    self._renderers.append(renderer)
                else:
                    self._render_idxs[row, col] = self._render_idxs[
                        self.groups[group_index, 0],
                        self.groups[group_index, 1],
                    ]

        # For multi-subplot layouts, replace each renderer's own
        # border with a single shared overlay that draws every
        # requested line -- interior seams and/or the outer frame --
        # exactly once. Having each neighbor rasterize its own copy of
        # a boundary line caused it to sometimes appear thicker in one
        # direction or disappear entirely, because the boundary falls
        # right at each viewport's clip edge and rounds inconsistently.
        self._border_overlay_renderer: Renderer | None = None
        if len(self._renderers) > 1 and (draw_interior or draw_exterior):
            for renderer in self._renderers:
                renderer._drop_border_actor()
            self._border_overlay_renderer = self._build_border_overlay_renderer(
                border_color=border_color,
                border_width=border_width,
                interior=draw_interior,
                exterior=draw_exterior,
            )

        # each render will also have an associated background renderer
        self._background_renderers: list[BackgroundRenderer | None] = [
            None for _ in range(len(self))
        ]

        # create a shadow renderer that lives on top of all others
        self._shadow_renderer = Renderer(
            self._plotter,
            border=draw_exterior,
            border_color=border_color,
            border_width=border_width,
        )
        self._shadow_renderer.viewport = (0, 0, 1, 1)
        self._shadow_renderer.SetDraw(False)

    def loc_to_group(self, loc: VectorLikeInt) -> int | None:
        """Return index of the render window given a location index.

        Parameters
        ----------
        loc : VectorLikeInt
            Location of the renderer on the plotting grid, for example
            ``loc=(1, 1)``.

        Returns
        -------
        int | None
            Index of the group, or ``None`` when the location is in no group.

        """
        group_idxs = np.arange(self.groups.shape[0])
        index = (
            (loc[0] >= self.groups[:, 0])
            & (loc[0] <= self.groups[:, 2])
            & (loc[1] >= self.groups[:, 1])
            & (loc[1] <= self.groups[:, 3])
        )
        group = group_idxs[index]
        return None if group.size == 0 else group[0]

    def loc_to_index(self, loc: int | np.integer | VectorLikeInt) -> int:
        """Return index of the render window given a location index.

        Parameters
        ----------
        loc : int | VectorLikeInt
            Index of the renderer to add the actor to. For example, ``loc=2``
            or ``loc=(1, 1)``.

        Returns
        -------
        int
            Index of the render window.

        """
        _validation.check_instance(loc, (int, np.integer, np.ndarray, Sequence), name='"loc"')
        if isinstance(loc, (int, np.integer)):
            return int(loc)
        _validation.check_length(loc, exact_length=2, name='"loc"')
        shape = self.shape
        index_row, index_column = loc[0], loc[1]
        if index_row < 0 or index_row >= shape[0]:
            msg = f'Row index is out of range ({shape[0]})'
            raise IndexError(msg)
        if len(shape) == 1 or index_column < 0 or index_column >= shape[1]:
            msg = f'Column index is out of range ({shape[-1]})'
            raise IndexError(msg)
        return int(self._render_idxs[index_row, index_column])

    def __getitem__(self, index: int) -> Renderer:
        """Return a renderer based on an index."""
        return self._renderers[index]

    def __len__(self) -> int:
        """Return number of renderers."""
        return len(self._renderers)

    def __iter__(self) -> Iterator[Renderer]:
        """Return a iterable of renderers."""
        yield from self._renderers

    @property
    def active_index(self) -> int:  # numpydoc ignore=RT01
        """Return the active index.

        Returns
        -------
        int
            Active index.

        """
        return self._active_index

    def index_to_loc(self, index: int | np.integer) -> NDArray[np.intp] | np.intp:
        """Convert a 1D index location to the 2D location on the plotting grid.

        Parameters
        ----------
        index : int
            A scalar integer that refers to the 1D location index.

        Returns
        -------
        output : numpy.ndarray | numpy.intp
            2D location on the plotting grid.

        """
        _validation.check_instance(index, (int, np.integer), name='"index"')
        if len(self.shape) == 1:
            return np.intp(index)
        args = np.argwhere(self._render_idxs == index)
        if len(args) < 1:
            msg = f'Index ({index}) is out of range.'
            raise IndexError(msg)
        return args[0]

    @property
    def active_renderer(self) -> Renderer:  # numpydoc ignore=RT01
        """Return the active renderer.

        Returns
        -------
        Renderer
            Active renderer.

        """
        return self._renderers[self._active_index]

    @property
    def shape(self) -> tuple[int] | tuple[int, int]:
        """Return the shape of the renderers.

        Returns
        -------
        output : tuple[int] | tuple[int, int]
            Shape of the renderers.

        """
        return self._shape

    def set_active_renderer(self, index_row: int, index_column: int | None = None) -> None:
        """Set the index of the active renderer.

        Parameters
        ----------
        index_row : int
            Index of the subplot to activate along the rows.

        index_column : int, optional
            Index of the subplot to activate along the columns.

        """
        shape = self.shape
        if len(shape) == 1:
            self._active_index = index_row
            return

        if index_column is None:
            msg = '"index_column" is required for a two-dimensional grid.'
            raise TypeError(msg)
        if index_row < 0 or index_row >= shape[0]:
            msg = f'Row index is out of range ({shape[0]})'
            raise IndexError(msg)
        if index_column < 0 or index_column >= shape[1]:
            msg = f'Column index is out of range ({shape[1]})'
            raise IndexError(msg)
        self._active_index = self.loc_to_index((index_row, index_column))

    def set_chart_interaction(
        self,
        interactive: bool | Chart | int | Sequence[Chart] | Sequence[int],  # noqa: FBT001
        *,
        toggle: bool = False,
    ) -> list[Chart]:
        """Set or toggle interaction with charts for the active renderer.

        Interaction with other charts in other renderers is disabled.
        Interaction with other charts in the active renderer is only disabled
        when ``toggle`` is ``False``.

        Parameters
        ----------
        interactive : bool | Chart | int | sequence[Chart] | sequence[int]
            Following parameter values are accepted:

            * A boolean to enable (``True``) or disable (``False``) interaction
              with all charts in the active renderer.
            * The chart or its index to enable interaction with. Interaction
              with multiple charts can be enabled by passing a list of charts
              or indices.

        toggle : bool, default: False
            Instead of enabling interaction with the provided charts, interaction
            with the provided charts is toggled. Only applicable when ``interactive``
            is not a boolean.

        Returns
        -------
        list[Chart]
            The list of all interactive charts for the active renderer.

        """
        interactive_scene, interactive_charts = None, []
        if self.active_renderer.has_charts and (charts := self.active_renderer._charts):
            interactive_scene = charts._scene
            interactive_charts = self.active_renderer.set_chart_interaction(
                interactive, toggle=toggle
            )
        # Disable chart interaction for other renderers
        for renderer in self:
            if renderer is not self.active_renderer:
                renderer.set_chart_interaction(False)
        # Setup the context interactor style based on the resulting amount of interactive charts.
        self._plotter.iren._set_context_style(interactive_scene if interactive_charts else None)
        return interactive_charts

    def on_plotter_render(self) -> None:
        """Notify all renderers of explicit plotter render call."""
        for renderer in self:
            renderer.on_plotter_render()

    def deep_clean(self) -> None:
        """Clean all renderers."""
        # Do not remove the renderers on the clean
        for renderer in self:
            renderer.deep_clean()
        if self._shadow_renderer is not None:
            self._shadow_renderer.deep_clean()
        if self._border_overlay_renderer is not None:
            self._border_overlay_renderer.deep_clean()
        if hasattr(self, '_background_renderers'):
            for background in self._background_renderers:
                if background is not None:
                    background.deep_clean()

    def add_background_renderer(
        self, image_path: str | Path, scale: float, *, as_global: bool
    ) -> BackgroundRenderer:
        """Add a background image to the renderers.

        Parameters
        ----------
        image_path : str
            Path to an image file.

        scale : float
            Scale the image larger or smaller relative to the size of
            the window. The image height is scaled to the height of the
            render window, or of the subplot when ``as_global=False``.
            Its aspect ratio is preserved, so the image is cropped
            horizontally where it is too wide to fit. Defaults to 1.

        as_global : bool
            When multiple render windows are present, setting
            ``as_global=False`` will cause the background to only
            appear in one window.

        Returns
        -------
        pyvista.BackgroundRenderer
            Newly created background renderer.

        """
        # verify no render exists
        if as_global:
            for renderer in self:
                renderer.layer = 2
            view_port = None
        else:
            self.active_renderer.layer = 2
            view_port = self.active_renderer.GetViewport()

        renderer = BackgroundRenderer(self._plotter, image_path, scale=scale, view_port=view_port)
        renderer.layer = 1
        self._background_renderers[self.active_index] = renderer
        return renderer

    @property
    def has_active_background_renderer(self) -> bool:  # numpydoc ignore=RT01
        """Return ``True`` when Renderer has an active background renderer.

        Returns
        -------
        bool
            Whether or not the active renderer has a background renderer.

        """
        return self._background_renderers[self.active_index] is not None

    def clear_background_renderers(self) -> None:
        """Clear all background renderers."""
        for renderer in self._background_renderers:
            if renderer is not None:
                renderer.clear()

    def clear_actors(self) -> None:
        """Clear actors from all renderers."""
        for renderer in self:
            renderer.clear_actors()

    def clear(self) -> None:
        """Clear all renders."""
        for renderer in self:
            renderer.clear()
        self.shadow_renderer.clear()
        self.clear_background_renderers()

    def close(self) -> None:
        """Close all renderers."""
        for renderer in self:
            renderer.close()

        if self._shadow_renderer is not None:
            self._shadow_renderer.close()

        if self._border_overlay_renderer is not None:
            self._border_overlay_renderer.close()

        for background in self._background_renderers:
            if background is not None:
                background.close()

    def remove_all_lights(self) -> None:
        """Remove all lights from all renderers."""
        for renderer in self:
            renderer.remove_all_lights()

    @property
    def shadow_renderer(self) -> Renderer:  # numpydoc ignore=RT01
        """Shadow renderer.

        Returns
        -------
        pyvista.plotting.renderer.Renderer
            Shadow renderer.

        """
        if self._shadow_renderer is None:
            msg = 'The renderers have been closed and no longer have a shadow renderer.'
            raise RuntimeError(msg)
        return self._shadow_renderer

    @property
    def border_overlay_renderer(self) -> Renderer | None:  # numpydoc ignore=RT01
        """Overlay renderer that draws the border and/or subplot seams, if any."""
        return self._border_overlay_renderer

    def _build_border_overlay_renderer(
        self, *, border_color: ColorLike, border_width: float, interior: bool, exterior: bool
    ) -> Renderer | None:
        """Create an overlay renderer that draws every requested line once.

        Interior seams are expressed directly in window-normalized
        coordinates, so both halves of every seam rasterize to the same
        pixel row/column regardless of how any particular neighbor's
        viewport happens to round.

        The exterior segments sit exactly on the overlay renderer's own
        0/1 viewport boundary -- the render window's edge -- where VTK's
        2D rasterizer clips away roughly half of a line's width. They're
        drawn from a separate actor at double the requested width to
        compensate, so the frame actually renders at ``border_width``,
        matching any interior seams drawn at the same nominal width.
        Two actors are only needed when both kinds of segment are
        present; either alone still uses one.
        """
        viewports = [renderer.GetViewport() for renderer in self._renderers]
        interior_segments = (
            _collect_seam_segments(viewports, interior=True, exterior=False) if interior else []
        )
        exterior_segments = (
            _collect_seam_segments(viewports, interior=False, exterior=True) if exterior else []
        )
        if not interior_segments and not exterior_segments:
            return None

        overlay = Renderer(self._plotter, border=False)
        overlay.viewport = (0, 0, 1, 1)
        overlay.SetInteractive(False)
        overlay.SetErase(False)
        overlay.SetBackgroundAlpha(0.0)

        primary_actor = None
        if interior_segments:
            primary_actor = _make_seam_line_actor(
                interior_segments, color=border_color, width=border_width
            )
            overlay.AddViewProp(primary_actor)
        if exterior_segments:
            exterior_actor = _make_seam_line_actor(
                exterior_segments, color=border_color, width=border_width * 2
            )
            overlay.AddViewProp(exterior_actor)
            if primary_actor is None:
                primary_actor = exterior_actor
            else:
                overlay._border_actor_secondary = exterior_actor

        overlay._border_actor = primary_actor
        overlay._border_requested_width = border_width
        return overlay

    def set_background(
        self,
        color: ColorLike | None,
        *,
        top: ColorLike | None = None,
        right: ColorLike | None = None,
        side: ColorLike | None = None,
        corner: ColorLike | None = None,
        all_renderers: bool = True,
    ) -> None:
        """Set the background color.

        Parameters
        ----------
        color : ColorLike, optional
            Either a string, rgb list, or hex color string. Defaults
            to current theme parameters. For example:

            * ``color='white'``
            * ``color='w'``
            * ``color=[1.0, 1.0, 1.0]``
            * ``color='#FFFFFF'``

        top : ColorLike, optional
            If given, this will enable a gradient background where the
            ``color`` argument is at the bottom and the color given in ``top``
            will be the color at the top of the renderer.

        right : ColorLike, optional
            If given, this will enable a gradient background where the
            ``color`` argument is at the left and the color given in ``right``
            will be the color at the right of the renderer.

        side : ColorLike, optional
            If given, this will enable a gradient background where the
            ``color`` argument is at the center and the color given in ``side``
            will be the color at the side of the renderer.

        corner : ColorLike, optional
            If given, this will enable a gradient background where the
            ``color`` argument is at the center and the color given in ``corner``
            will be the color at the corner of the renderer.

        all_renderers : bool, default: True
            If ``True``, applies to all renderers in subplots. If ``False``,
            then only applies to the active renderer.

        Examples
        --------
        Set the background color to black.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.set_background('black')
        >>> pl.background_color
        Color(name='black', hex='#000000ff', opacity=255)
        >>> pl.close()

        Set the background color at the bottom to black and white at
        the top. Display a cone as well.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(pv.Cone())
        >>> pl.set_background('black', top='white')
        >>> pl.show()

        """
        if all_renderers:
            for renderer in self:
                renderer.set_background(color, top=top, right=right, side=side, corner=corner)
            self.shadow_renderer.set_background(color)
        else:
            self.active_renderer.set_background(
                color,
                top=top,
                right=right,
                side=side,
                corner=corner,
            )

    def set_color_cycler(
        self,
        color_cycler: str | cycler.Cycler[str, Any] | Sequence[ColorLike] | None,
        *,
        all_renderers: bool = True,
    ) -> None:
        """Set or reset the color cycler.

        This color cycler is iterated over by each sequential :class:`~pyvista.Plotter.add_mesh`
        call to set the default color of the dataset being plotted.

        When setting, the value must be either a list of color-like objects,
        or a cycler of color-like objects. If the value passed is a single
        string, it must be one of:

            * ``'default'`` - Use the default color cycler (matches matplotlib's default)
            * ``'matplotlib`` - Dynamically get matplotlib's current theme's color cycler.
            * ``'all'`` - Cycle through all available colors in
              ``pyvista.plotting.colors.hexcolors``

        Setting to ``None`` will disable the use of the color cycler on this
        renderer.

        .. note::
            If a mesh has scalar data, set ``color=True`` in the call to :meth:`add_mesh`
            to color the mesh with the next color in the cycler. Otherwise the mesh's
            scalars are used to color the mesh by default.

        Parameters
        ----------
        color_cycler : str | cycler.Cycler | sequence[ColorLike] | None
            The colors to cycle through.

        all_renderers : bool, default: True
            If ``True``, applies to all renderers in subplots. If ``False``,
            then only applies to the active renderer.

        Examples
        --------
        Set the default color cycler to iterate through red, green, and blue.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.set_color_cycler(['red', 'green', 'blue'])
        >>> _ = pl.add_mesh(pv.Cone(center=(0, 0, 0)))  # red
        >>> _ = pl.add_mesh(pv.Cube(center=(1, 0, 0)))  # green
        >>> _ = pl.add_mesh(pv.Sphere(center=(1, 1, 0)))  # blue
        >>> _ = pl.add_mesh(pv.Cylinder(center=(0, 1, 0)))  # red again
        >>> pl.show()

        """
        if all_renderers:
            for renderer in self:
                renderer.set_color_cycler(color_cycler)
        else:
            self.active_renderer.set_color_cycler(color_cycler)

    def remove_background_image(self) -> None:
        """Remove the background image at the current renderer.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> pl = pv.Plotter(shape=(1, 2))
        >>> pl.subplot(0, 0)
        >>> actor = pl.add_mesh(pv.Sphere())
        >>> pl.add_background_image(examples.mapfile, as_global=False)
        >>> pl.subplot(0, 1)
        >>> actor = pl.add_mesh(pv.Cube())
        >>> pl.add_background_image(examples.mapfile, as_global=False)
        >>> pl.remove_background_image()
        >>> pl.show()

        """
        renderer = self._background_renderers[self.active_index]
        if renderer is None:
            msg = 'No background image to remove at this subplot'
            raise RuntimeError(msg)
        renderer.deep_clean()
        self._background_renderers[self.active_index] = None

    def __del__(self) -> None:
        """Destructor."""
        self._shadow_renderer = None
        self._border_overlay_renderer = None
