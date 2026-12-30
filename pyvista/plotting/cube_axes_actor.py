"""Module containing the wrapping of CubeAxesActor."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import Literal
from typing import cast
from typing import get_args

import numpy as np
import pyvista_validation as _validation

import pyvista as pv
from pyvista import _vtk
from pyvista.core._typing_core import BoundsTuple
from pyvista.core._vtk_utilities import DisableVtkSnakeCase
from pyvista.core.utilities.arrays import convert_string_array
from pyvista.core.utilities.misc import _BoundsSizeMixin
from pyvista.core.utilities.misc import _NameMixin
from pyvista.core.utilities.misc import _NoNewAttrMixin
from pyvista.plotting.colors import Color
from pyvista.plotting.tools import parse_font_family

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from pyvista.core._typing_core import VectorLikeFloat
    from pyvista.plotting._typing import ColorLike
    from pyvista.plotting.camera import Camera

_TickLocationOptions = Literal['inside', 'outside', 'both']
_GridOptions = Literal['front', 'frontface', 'both', 'all', 'back', 'backface']
_FlyModeOptions = Literal[
    'all', 'origin', 'outer', 'default', 'closest', 'front', 'furthest', 'back'
]


def _pad_bounds(bounds: VectorLikeFloat, *, padding: float) -> NDArray[np.float64]:
    """Cushion bounds by a percentage of their size along each axial direction."""
    _validation.check_number(padding, name='padding')
    _validation.check_range(padding, rng=(0.0, 1.0), strict_upper=True, name='padding')
    padded = np.asanyarray(bounds, dtype=float).copy()
    if not np.any(np.abs(padded) == np.inf):
        cushion = np.abs(padded[1::2] - padded[::2]) * padding
        padded[::2] -= cushion
        padded[1::2] += cushion
    return padded


# VTK compares its label count against C's ``FLT_EPSILON``
_FLT_EPSILON = float(np.finfo(np.float32).eps)


def _axis_label_values(vmin: float, vmax: float, n: int) -> NDArray[np.float64]:
    """Return up to ``n`` values to label, at coordinates VTK puts major ticks on.

    :vtk:`vtkCubeAxesActor` adopts a spacing of ``(vmax - vmin) / (n - 1)`` only while ``n``
    stays below the number of ticks it computes for itself. Above that it keeps its own
    spacing, which starts at ``vmin``, so labels are placed either evenly across the range
    or on the multiples of that spacing, whichever VTK is going to draw.
    """
    span = abs(vmax - vmin)
    if span == 0.0 or not math.isfinite(span):
        return np.linspace(vmin, vmax, n)
    # Mirrors the tick spacing of ``vtkCubeAxesActor::AdjustTicksComputeRange``
    power = math.log10(span)
    if power != 0.0:
        power = math.copysign(abs(power) + 10.0e-10, power)
    if power < 0.0:
        power -= 1.0
    decade = 10.0 ** float(int(power))
    if decade == 0.0:  # a subnormal span underflows the decade, as ``GetNumTicks`` allows for
        return np.linspace(vmin, vmax, n)
    # VTK's ``FRound`` of this count; the rare zero rounds to the same divisor either way
    ticks = int(span / decade) + 1
    divisor = 5.0 if ticks <= 2 else 2.0 if ticks < 5 else 1.0
    major = decade / divisor
    intervals = span / major
    # Mirrors the label count of ``vtkCubeAxesActor::BuildLabels``
    labelled = math.floor(intervals + 2 * _FLT_EPSILON) + 1
    # VTK only overrides ``major`` while there are fewer labels than its own ticks. Past that
    # it keeps its spacing, which suits evenly spaced labels only if its last tick is ``vmax``
    lands_on_vmax = abs(intervals - labelled + 1) <= 1e-9 * (intervals or 1.0)
    maximum = labelled if lands_on_vmax else int(intervals)
    if n < maximum:
        # A count between the two is spaced by neither: VTK builds ``labelled`` labels but is
        # handed ``n``, and the integer division it indexes them with then floors to zero
        return np.linspace(vmin, vmax, min(n, int(intervals)))
    if n >= labelled and abs(vmin / major - round(vmin / major)) <= 1e-9:
        # VTK's own ticks fall on multiples of the spacing here, which read better than an
        # even split of a range that does not divide by it
        return vmin + np.arange(labelled) * math.copysign(major, vmax - vmin)
    return np.linspace(vmin, vmax, maximum)


def make_axis_labels(*, vmin: float, vmax: float, n: int, fmt: str | None) -> _vtk.vtkStringArray:
    """Create axis labels as a :vtk:`vtkStringArray`.

    Parameters
    ----------
    vmin : float
        The minimum value for the axis labels.
    vmax : float
        The maximum value for the axis labels.
    n : int
        The number of labels to create. Fewer are created, and placed on
        :vtk:`vtkCubeAxesActor`'s own ticks, if it cannot space that many evenly
        between ``vmin`` and ``vmax``.
    fmt : str, optional
        A format string for the labels. If the string starts with '%', the label will be formatted
        using the old-style string formatting method.
        Otherwise, the label will be formatted using the new-style string formatting method.

    Returns
    -------
    :vtk:`vtkStringArray`
        The created labels as a :vtk:`vtkStringArray` object.

    """
    labels = _vtk.vtkStringArray()
    for v in _axis_label_values(vmin, vmax, n):
        label = (fmt % v if fmt.startswith('%') else fmt.format(v)) if fmt else f'{v}'
        labels.InsertNextValue(label)
    return labels


class CubeAxesActor(
    _NoNewAttrMixin, _NameMixin, _BoundsSizeMixin, DisableVtkSnakeCase, _vtk.vtkCubeAxesActor
):
    """Wrap :vtk:`vtkCubeAxesActor`.

    This class is created to wrap :vtk:`vtkCubeAxesActor`, which is used to draw axes
    and labels for the input data bounds. This wrapping aims to provide a
    user-friendly interface to use :vtk:`vtkCubeAxesActor`.

    .. versionchanged:: 0.49

        The bounds, colors, fonts, grid lines, and axis placement are now set by the
        constructor, using the same defaults as :meth:`~pyvista.Plotter.show_bounds`.
        Previously these were only applied to actors created by that method, and an
        actor created directly used VTK's defaults instead.

    Parameters
    ----------
    camera : pyvista.Camera
        Camera to link to the axes actor.

    minor_ticks : bool, default: False
        If ``True``, also plot minor ticks on all axes.

    tick_location : str, optional
        Set how the ticks are drawn on the axes grid. Options include:
        ``'inside', 'outside', 'both'``.

    x_title : str, default: "X Axis"
        Title of the x-axis.

    y_title : str, default: "Y Axis"
        Title of the y-axis.

    z_title : str, default: "Z Axis"
        Title of the z-axis.

    x_axis_visibility : bool, default: True
        Visibility of the x-axis.

    y_axis_visibility : bool, default: True
        Visibility of the y-axis.

    z_axis_visibility : bool, default: True
        Visibility of the z-axis.

    x_label_format : str, optional
        A format string defining how tick labels are generated from tick
        positions for the x-axis. Defaults to the theme format if set,
        otherwise ``'{0:.1f}'``.

    y_label_format : str, optional
        A format string defining how tick labels are generated from tick
        positions for the y-axis. Defaults to the theme format if set,
        otherwise ``'{0:.1f}'``.

    z_label_format : str, optional
        A format string defining how tick labels are generated from tick
        positions for the z-axis. Defaults to the theme format if set,
        otherwise ``'{0:.1f}'``.

    x_label_visibility : bool, default: True
        The visibility of the x-axis labels.

    y_label_visibility : bool, default: True
        The visibility of the y-axis labels.

    z_label_visibility : bool, default: True
        The visibility of the z-axis labels.

    n_xlabels : int, default: 5
        At most this many labels along the x-axis. Where VTK's own tick
        spacing fits the range, the labels sit on those ticks and the last may
        stop short of the upper bound; otherwise fewer are spaced evenly
        between the bounds.

    n_ylabels : int, default: 5
        At most this many labels along the y-axis. Where VTK's own tick
        spacing fits the range, the labels sit on those ticks and the last may
        stop short of the upper bound; otherwise fewer are spaced evenly
        between the bounds.

    n_zlabels : int, default: 5
        At most this many labels along the z-axis. Where VTK's own tick
        spacing fits the range, the labels sit on those ticks and the last may
        stop short of the upper bound; otherwise fewer are spaced evenly
        between the bounds.

    color : ColorLike, optional
        Color of all labels, axis titles, axis lines, and grid lines. Defaults to
        :attr:`pyvista.global_theme.font.color
        <pyvista.plotting.themes._Font.color>`.

        .. versionadded:: 0.49

    grid : bool | str, optional
        Add grid lines to the backface (``True``, ``'back'``, or ``'backface'``),
        the frontface (``'front'``, ``'frontface'``), or both (``'both'``, ``'all'``)
        of the axes actor.

        .. versionadded:: 0.49

    location : str, default: "closest"
        Set how the axes are drawn: either static (``'all'``), closest triad
        (``'front'``, ``'closest'``, ``'default'``), furthest triad (``'back'``,
        ``'furthest'``), static closest to the origin (``'origin'``), or outer edges
        (``'outer'``) in relation to the camera position.

        .. versionadded:: 0.49

    font_size : float, optional
        Size of the label font. Defaults to :attr:`pyvista.global_theme.font.size
        <pyvista.plotting.themes._Font.size>`.

        .. versionadded:: 0.49

    font_family : str, optional
        Font family. Must be either ``'courier'``, ``'times'``, or ``'arial'``.
        Defaults to :attr:`pyvista.global_theme.font.family
        <pyvista.plotting.themes._Font.family>`.

        .. versionadded:: 0.49

    bold : bool, default: True
        Bold the axis labels and titles.

        .. versionadded:: 0.49

    use_3d_text : bool, optional
        Use :vtk:`vtkTextActor3D` for titles and labels. Defaults to ``False`` for
        VTK 9.6 and later, and ``True`` for older versions of VTK.

        .. warning::
            Setting ``use_3d_text=True`` is not recommended with VTK 9.6.0 or later since
            the 3D labels may not render at all in some cases. This is a known VTK bug:
            https://gitlab.kitware.com/vtk/vtk/-/issues/19729.

        .. versionadded:: 0.49

    use_2d_mode : bool, default: False
        Use the 2D render mode. This can be enabled for smoother plotting. VTK also
        hides the z-axis in this mode, so it suits a scene viewed down a single axis.

        .. versionadded:: 0.49

    bounds : sequence[float], optional
        Bounds of the axes in the form ``(x_min, x_max, y_min, y_max, z_min, z_max)``.
        Defaults to the unit cube.

        .. versionadded:: 0.49

    axes_ranges : sequence[float], optional
        Values shown on the axes in the form
        ``(x_min, x_max, y_min, y_max, z_min, z_max)``. These override the values
        derived from ``bounds``.

        .. versionadded:: 0.49

    padding : float, default: 0.0
        Percent padding applied to ``bounds`` along each axial direction to cushion
        the datasets in the scene from the axes annotations.

        .. versionadded:: 0.49

    See Also
    --------
    :meth:`~pyvista.Plotter.show_bounds`
    :meth:`~pyvista.Plotter.show_grid`

    Examples
    --------
    Create a 3D plotter and add a CubeAxesActor to it.

    >>> import pyvista as pv
    >>> mesh = pv.Cube()
    >>> pl = pv.Plotter()
    >>> actor = pl.add_mesh(mesh)
    >>> cube_axes_actor = pv.CubeAxesActor(pl.camera)
    >>> cube_axes_actor.bounds = mesh.bounds
    >>> actor, property = pl.add_actor(cube_axes_actor)
    >>> pl.show()

    """

    def __init__(
        self,
        camera: Camera,
        *,
        minor_ticks: bool = False,
        tick_location: _TickLocationOptions | None = None,
        x_title: str = 'X Axis',
        y_title: str = 'Y Axis',
        z_title: str = 'Z Axis',
        x_axis_visibility: bool = True,
        y_axis_visibility: bool = True,
        z_axis_visibility: bool = True,
        x_label_format: str | None = None,
        y_label_format: str | None = None,
        z_label_format: str | None = None,
        x_label_visibility: bool = True,
        y_label_visibility: bool = True,
        z_label_visibility: bool = True,
        n_xlabels: int = 5,
        n_ylabels: int = 5,
        n_zlabels: int = 5,
        color: ColorLike | None = None,
        grid: bool | _GridOptions | None = None,
        location: _FlyModeOptions | None = 'closest',
        font_size: float | None = None,
        font_family: str | None = None,
        bold: bool = True,
        use_3d_text: bool | None = None,
        use_2d_mode: bool = False,
        bounds: VectorLikeFloat | None = None,
        axes_ranges: VectorLikeFloat | None = None,
        padding: float = 0.0,
    ) -> None:
        """Initialize CubeAxesActor."""
        super().__init__()
        self.camera = camera

        # empty string used for clearing axis labels
        self._empty_str = _vtk.vtkStringArray()
        self._empty_str.InsertNextValue('')

        # stop labels from being generated several times during init
        self.x_axis_visibility = False
        self.y_axis_visibility = False
        self.z_axis_visibility = False

        if not minor_ticks:
            self.x_axis_minor_tick_visibility = minor_ticks
            self.y_axis_minor_tick_visibility = minor_ticks
            self.z_axis_minor_tick_visibility = minor_ticks

        if tick_location:
            self.tick_location = tick_location
        self.x_title = x_title
        self.y_title = y_title
        self.z_title = z_title

        self._x_label_visibility = x_label_visibility
        self._y_label_visibility = y_label_visibility
        self._z_label_visibility = z_label_visibility

        default_fmt = '%.1f' if pv.vtk_version_info < (9, 6, 0) else '{0:.1f}'
        theme_fmt = pv.global_theme.font.fmt or default_fmt

        self.x_label_format = theme_fmt if x_label_format is None else x_label_format
        self.y_label_format = theme_fmt if y_label_format is None else y_label_format
        self.z_label_format = theme_fmt if z_label_format is None else z_label_format

        self.n_xlabels = n_xlabels
        self.n_ylabels = n_ylabels
        self.n_zlabels = n_zlabels

        self.x_axis_visibility = x_axis_visibility
        self.y_axis_visibility = y_axis_visibility
        self.z_axis_visibility = z_axis_visibility

        # 2D mode and the label arrays rebuild the text actors, so text properties come last
        self.use_2d_mode = use_2d_mode

        color_ = Color(color, default_color=pv.global_theme.font.color)
        self._configure_grid_lines(
            grid=grid,
            color=color_,
            visibility=(x_axis_visibility, y_axis_visibility, z_axis_visibility),
        )
        self._configure_fly_mode(location=location)

        self._padding = padding
        self._axes_ranges = (
            None
            if axes_ranges is None
            else _validation.validate_array(axes_ranges, must_have_shape=(6,), name='axes_ranges')
        )
        if bounds is not None:
            self.bounds = _pad_bounds(bounds, padding=padding)
        self._apply_axes_ranges()

        self.GetXAxesLinesProperty().SetColor(color_.float_rgb)
        self.GetYAxesLinesProperty().SetColor(color_.float_rgb)
        self.GetZAxesLinesProperty().SetColor(color_.float_rgb)

        self._text_config = dict(
            color=color_, font_size=font_size, font_family=font_family, bold=bold
        )
        self._configure_text(**self._text_config, use_3d_text=use_3d_text)  # type: ignore[arg-type, ty:invalid-argument-type]

    def _configure_grid_lines(
        self,
        *,
        grid: bool | _GridOptions | None,
        color: Color,
        visibility: tuple[bool, bool, bool],
    ) -> None:
        """Set the grid line location, visibility, and color."""
        if not grid:
            return
        grid = 'back' if grid is True else grid
        if not isinstance(grid, str):
            msg = f'`grid` must be a str, not {type(grid)}'  # type: ignore[unreachable]
            raise TypeError(msg)
        grid_ = _validation.check_contains(
            get_args(_GridOptions), must_contain=grid.lower(), name='grid'
        )
        if grid_ in ('front', 'frontface'):
            self.SetGridLineLocation(self.VTK_GRID_LINES_CLOSEST)
        elif grid_ in ('both', 'all'):
            self.SetGridLineLocation(self.VTK_GRID_LINES_ALL)
        else:
            self.SetGridLineLocation(self.VTK_GRID_LINES_FURTHEST)

        self.SetDrawXGridlines(visibility[0])
        self.SetDrawYGridlines(visibility[1])
        self.SetDrawZGridlines(visibility[2])
        self.GetXAxesGridlinesProperty().SetColor(color.float_rgb)
        self.GetYAxesGridlinesProperty().SetColor(color.float_rgb)
        self.GetZAxesGridlinesProperty().SetColor(color.float_rgb)

    def _disable_3d_text(self) -> None:
        """Redraw the titles and labels as 2D text actors."""
        if self.GetUseTextActor3D():
            self._configure_text(**self._text_config, use_3d_text=False)  # type: ignore[arg-type, ty:invalid-argument-type]

    def _configure_text(
        self,
        *,
        color: Color,
        font_size: float | None,
        font_family: str | None,
        bold: bool,
        use_3d_text: bool | None,
    ) -> None:
        """Set the color, font, and rendering mode of the titles and labels."""
        vtk_less_than_96 = pv.vtk_version_info < (9, 6, 0)
        if use_3d_text is None:
            # 3D text does not render at all with VTK 9.6
            # https://gitlab.kitware.com/vtk/vtk/-/issues/19729
            use_3d_text = vtk_less_than_96
        if font_size is None:
            font_size = pv.global_theme.font.size
        if font_family is None:
            font_family = pv.global_theme.font.family

        self.SetUseTextActor3D(use_3d_text)

        # For 3D text, use `SetFontSize` to a relatively high value and use `SetScreenSize` to
        # shrink it back down. This creates a higher-resolution font and makes it appear sharper.
        # In VTK 9.6+, the 3D font size is also tied to the value set by SetFontSize, so we need
        # an additional scaling factor.
        default_screen_size = 10.0
        default_font_size = 12
        scaled_font_size = 50

        for axis in range(3):
            for prop in (self.GetTitleTextProperty(axis), self.GetLabelTextProperty(axis)):
                prop.SetColor(color.float_rgb)
                prop.SetFontFamily(parse_font_family(font_family))
                prop.SetBold(bold)
                prop.SetFontSize(scaled_font_size if use_3d_text else font_size)

        if use_3d_text:
            font_size_factor = 1.0 if vtk_less_than_96 else scaled_font_size / default_font_size
            self.SetScreenSize(
                font_size / default_font_size / font_size_factor * default_screen_size
            )
        elif vtk_less_than_96:
            self.SetScreenSize(font_size / default_font_size * default_screen_size)

    def _configure_fly_mode(self, *, location: _FlyModeOptions | None) -> None:
        """Set how the axes are drawn in relation to the camera position."""
        if location is None:
            return
        if not isinstance(location, str):
            msg = 'location must be a string'  # type: ignore[unreachable]
            raise TypeError(msg)
        location_ = _validation.check_contains(
            get_args(_FlyModeOptions), must_contain=location.lower(), name='location'
        )
        if location_ == 'all':
            self.SetFlyModeToStaticEdges()
        elif location_ == 'origin':
            self.SetFlyModeToStaticTriad()
        elif location_ == 'outer':
            self.SetFlyModeToOuterEdges()
        elif location_ in ('default', 'closest', 'front'):
            self.SetFlyModeToClosestTriad()
        else:
            self.SetFlyModeToFurthestTriad()

    @property
    def tick_location(self) -> _TickLocationOptions:  # numpydoc ignore=RT01
        """Return or set how the ticks are drawn on the axes grid.

        Options include: ``'inside', 'outside', 'both'``.
        """
        tloc = self.GetTickLocation()
        if tloc == 0:
            return 'inside'
        if tloc == 1:
            return 'outside'
        return 'both'

    @tick_location.setter
    def tick_location(self, value: _TickLocationOptions) -> None:
        _validation.check_instance(value, str, name='`tick_location`')
        location = value.lower()
        _validation.check_contains(
            get_args(_TickLocationOptions), must_contain=location, name='tick_location'
        )
        if location == 'inside':
            self.SetTickLocationToInside()
        elif location == 'outside':
            self.SetTickLocationToOutside()
        else:
            self.SetTickLocationToBoth()

    @property
    def bounds(self) -> BoundsTuple:  # numpydoc ignore=RT01
        """Return or set the bounding box."""
        return BoundsTuple(*self.GetBounds())

    @bounds.setter
    def bounds(self, bounds: VectorLikeFloat) -> None:
        self.SetBounds(bounds)  # type: ignore[arg-type, ty:invalid-argument-type]
        self._update_labels()
        bnds = self.bounds
        self.x_axis_range = bnds.x_min, bnds.x_max
        self.y_axis_range = bnds.y_min, bnds.y_max
        self.z_axis_range = bnds.z_min, bnds.z_max

    @property
    def center(self) -> tuple[float, float, float]:  # type: ignore[ty:incompatible-property-override]
        """Return the center.

        Returns
        -------
        tuple[float, float, float]
            Center of axes actor.

        """
        return self.GetCenter()

    @property
    def x_axis_range(self) -> tuple[float, float]:  # numpydoc ignore=RT01
        """Return or set the x-axis range."""
        return self.GetXAxisRange()

    @x_axis_range.setter
    def x_axis_range(self, value: tuple[float, float]) -> None:
        self.SetXAxisRange(value)
        self._update_x_labels()

    @property
    def y_axis_range(self) -> tuple[float, float]:  # numpydoc ignore=RT01
        """Return or set the y-axis range."""
        return self.GetYAxisRange()

    @y_axis_range.setter
    def y_axis_range(self, value: tuple[float, float]) -> None:
        self.SetYAxisRange(value)
        self._update_y_labels()

    @property
    def z_axis_range(self) -> tuple[float, float]:  # numpydoc ignore=RT01
        """Return or set the z-axis range."""
        return self.GetZAxisRange()

    @z_axis_range.setter
    def z_axis_range(self, value: tuple[float, float]) -> None:
        self.SetZAxisRange(value)
        self._update_z_labels()

    @property
    def label_offset(self) -> float:  # numpydoc ignore=RT01
        """Return or set the distance between labels and the axis."""
        return self.GetLabelOffset()

    @label_offset.setter
    def label_offset(self, offset: float) -> None:
        self.SetLabelOffset(offset)

    @property
    def title_offset(self) -> float | tuple[float, float]:  # numpydoc ignore=RT01
        """Return or set the distance between title and labels."""
        if pv.vtk_version_info < (9, 5, 0):
            offx, offy = (_vtk.reference(0.0), _vtk.reference(0.0))
            self.GetTitleOffset(offx, offy)  # type: ignore[call-arg, ty:too-many-positional-arguments]
            return offx, offy  # type: ignore[return-value, ty:invalid-explicit-return]

        return self.GetTitleOffset()

    @title_offset.setter
    def title_offset(self, offset: Sequence[float]) -> None:
        self.SetTitleOffset(list(offset))

    @property
    def camera(self) -> Camera:  # numpydoc ignore=RT01
        """Return or set the camera that performs scaling and translation."""
        return self.GetCamera()

    @camera.setter
    def camera(self, camera: Camera) -> None:
        self.SetCamera(camera)

    @property
    def x_axis_minor_tick_visibility(self) -> bool:  # numpydoc ignore=RT01
        """Return or set visibility of the x-axis minor tick."""
        return bool(self.GetXAxisMinorTickVisibility())

    @x_axis_minor_tick_visibility.setter
    def x_axis_minor_tick_visibility(self, value: bool) -> None:
        self.SetXAxisMinorTickVisibility(value)

    @property
    def y_axis_minor_tick_visibility(self) -> bool:  # numpydoc ignore=RT01
        """Return or set visibility of the y-axis minor tick."""
        return bool(self.GetYAxisMinorTickVisibility())

    @y_axis_minor_tick_visibility.setter
    def y_axis_minor_tick_visibility(self, value: bool) -> None:
        self.SetYAxisMinorTickVisibility(value)

    @property
    def z_axis_minor_tick_visibility(self) -> bool:  # numpydoc ignore=RT01
        """Return or set visibility of the z-axis minor tick."""
        return bool(self.GetZAxisMinorTickVisibility())

    @z_axis_minor_tick_visibility.setter
    def z_axis_minor_tick_visibility(self, value: bool) -> None:
        self.SetZAxisMinorTickVisibility(value)

    @property
    def x_label_visibility(self) -> bool:  # numpydoc ignore=RT01
        """Return or set the visibility of the x-axis labels."""
        return self._x_label_visibility

    @x_label_visibility.setter
    def x_label_visibility(self, value: bool) -> None:
        self._x_label_visibility = bool(value)
        self._update_x_labels()

    @property
    def y_label_visibility(self) -> bool:  # numpydoc ignore=RT01
        """Return or set the visibility of the y-axis labels."""
        return self._y_label_visibility

    @y_label_visibility.setter
    def y_label_visibility(self, value: bool) -> None:
        self._y_label_visibility = bool(value)
        self._update_y_labels()

    @property
    def z_label_visibility(self) -> bool:  # numpydoc ignore=RT01
        """Return or set the visibility of the z-axis labels."""
        return self._z_label_visibility

    @z_label_visibility.setter
    def z_label_visibility(self, value: bool) -> None:
        self._z_label_visibility = bool(value)
        self._update_z_labels()

    @property
    def x_axis_visibility(self) -> bool:  # numpydoc ignore=RT01
        """Return or set the visibility of the x-axis."""
        return bool(self.GetXAxisVisibility())

    @x_axis_visibility.setter
    def x_axis_visibility(self, value: bool) -> None:
        self.SetXAxisVisibility(value)

    @property
    def y_axis_visibility(self) -> bool:  # numpydoc ignore=RT01
        """Return or set the visibility of the y-axis."""
        return bool(self.GetYAxisVisibility())

    @y_axis_visibility.setter
    def y_axis_visibility(self, value: bool) -> None:
        self.SetYAxisVisibility(value)

    @property
    def z_axis_visibility(self) -> bool:  # numpydoc ignore=RT01
        """Return or set the visibility of the y-axis."""
        return bool(self.GetZAxisVisibility())

    @z_axis_visibility.setter
    def z_axis_visibility(self, value: bool) -> None:
        self.SetZAxisVisibility(value)

    @property
    def x_label_format(self) -> str:  # numpydoc ignore=RT01
        """Return or set the label of the x-axis."""
        return self.GetXLabelFormat()

    @x_label_format.setter
    def x_label_format(self, value: str) -> None:
        self.SetXLabelFormat(value)
        self._update_x_labels()

    @property
    def y_label_format(self) -> str:  # numpydoc ignore=RT01
        """Return or set the label of the y-axis."""
        return self.GetYLabelFormat()

    @y_label_format.setter
    def y_label_format(self, value: str) -> None:
        self.SetYLabelFormat(value)
        self._update_y_labels()

    @property
    def z_label_format(self) -> str:  # numpydoc ignore=RT01
        """Return or set the label of the z-axis."""
        return self.GetZLabelFormat()

    @z_label_format.setter
    def z_label_format(self, value: str) -> None:
        self.SetZLabelFormat(value)
        self._update_z_labels()

    @property
    def x_title(self) -> str:  # numpydoc ignore=RT01
        """Return or set the title of the x-axis."""
        return self._x_title

    @x_title.setter
    def x_title(self, value: str) -> None:
        _validation.check_string(value, name='x_title')
        self._x_title = value
        self._update_x_labels()

    @property
    def y_title(self) -> str:  # numpydoc ignore=RT01
        """Return or set the title of the y-axis."""
        return self._y_title

    @y_title.setter
    def y_title(self, value: str) -> None:
        _validation.check_string(value, name='y_title')
        self._y_title = value
        self._update_y_labels()

    @property
    def z_title(self) -> str:  # numpydoc ignore=RT01
        """Return or set the title of the z-axis."""
        return self._z_title

    @z_title.setter
    def z_title(self, value: str) -> None:
        _validation.check_string(value, name='z_title')
        self._z_title = value
        self._update_z_labels()

    @property
    def use_2d_mode(self) -> bool:  # numpydoc ignore=RT01
        """Use the 2d render mode.

        This can be enabled for smoother plotting.
        """
        return bool(self.GetUse2DMode())

    @use_2d_mode.setter
    def use_2d_mode(self, value: bool) -> None:
        self.SetUse2DMode(value)

    @property
    def n_xlabels(self) -> int:  # numpydoc ignore=RT01
        """Number of labels on the x-axis."""
        return self._n_xlabels

    @n_xlabels.setter
    def n_xlabels(self, value: int) -> None:
        self._n_xlabels = value
        self._update_x_labels()

    @property
    def n_ylabels(self) -> int:  # numpydoc ignore=RT01
        """Number of labels on the y-axis."""
        return self._n_ylabels

    @n_ylabels.setter
    def n_ylabels(self, value: int) -> None:
        self._n_ylabels = value
        self._update_y_labels()

    @property
    def n_zlabels(self) -> int:  # numpydoc ignore=RT01
        """Number of labels on the z-axis."""
        return self._n_zlabels

    @n_zlabels.setter
    def n_zlabels(self, value: int) -> None:
        self._n_zlabels = value
        self._update_z_labels()

    def _update_labels(self) -> None:
        """Update all labels."""
        self._update_x_labels()
        self._update_y_labels()
        self._update_z_labels()

    def _update_x_labels(self) -> None:
        """Regenerate x-axis labels."""
        if self.x_axis_visibility:
            self.SetXTitle(self._x_title)
            if self._x_label_visibility:
                vmin, vmax = self.x_axis_range
                self.SetAxisLabels(
                    0,
                    make_axis_labels(
                        vmin=vmin, vmax=vmax, n=self.n_xlabels, fmt=self.x_label_format
                    ),
                )
            else:
                self.SetAxisLabels(0, self._empty_str)
        else:
            self.SetXTitle(' ')
            self.SetAxisLabels(0, self._empty_str)

    def _update_y_labels(self) -> None:
        """Regenerate y-axis labels."""
        if self.y_axis_visibility:
            self.SetYTitle(self._y_title)
            if self._y_label_visibility:
                vmin, vmax = self.y_axis_range
                self.SetAxisLabels(
                    1,
                    make_axis_labels(
                        vmin=vmin, vmax=vmax, n=self.n_ylabels, fmt=self.y_label_format
                    ),
                )
            else:
                self.SetAxisLabels(1, self._empty_str)
        else:
            self.SetYTitle(' ')
            self.SetAxisLabels(1, self._empty_str)

    def _update_z_labels(self) -> None:
        """Regenerate z-axis labels."""
        if self.z_axis_visibility:
            self.SetZTitle(self._z_title)
            if self._z_label_visibility:
                vmin, vmax = self.z_axis_range
                self.SetAxisLabels(
                    2,
                    make_axis_labels(
                        vmin=vmin, vmax=vmax, n=self.n_zlabels, fmt=self.z_label_format
                    ),
                )
            else:
                self.SetAxisLabels(2, self._empty_str)
        else:
            self.SetZTitle(' ')
            self.SetAxisLabels(2, self._empty_str)

    @property
    def x_labels(self) -> list[str]:  # numpydoc ignore=RT01
        """Return the x-axis labels."""
        labels_vtk = cast('_vtk.vtkStringArray', self.GetAxisLabels(0))
        return convert_string_array(labels_vtk).tolist()

    @property
    def y_labels(self) -> list[str]:  # numpydoc ignore=RT01
        """Return the y-axis labels."""
        labels_vtk = cast('_vtk.vtkStringArray', self.GetAxisLabels(1))
        return convert_string_array(labels_vtk).tolist()

    @property
    def z_labels(self) -> list[str]:  # numpydoc ignore=RT01
        """Return the z-axis labels."""
        labels_vtk = cast('_vtk.vtkStringArray', self.GetAxisLabels(2))
        return convert_string_array(labels_vtk).tolist()

    def _apply_axes_ranges(self) -> None:
        """Restore the axes ranges given to the constructor, if any."""
        if (ranges := self._axes_ranges) is not None:
            self.x_axis_range = ranges[0], ranges[1]
            self.y_axis_range = ranges[2], ranges[3]
            self.z_axis_range = ranges[4], ranges[5]

    def update_bounds(self, bounds: VectorLikeFloat) -> None:
        """Update the bounds of this actor.

        The ``padding`` and ``axes_ranges`` given to the constructor are applied
        to the new bounds.

        Parameters
        ----------
        bounds : VectorLikeFloat
            Bounds in the form of ``(x_min, x_max, y_min, y_max, z_min, z_max)``.

        """
        self.bounds = _pad_bounds(bounds, padding=self._padding)
        self._apply_axes_ranges()
