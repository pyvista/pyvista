"""Module containing pyvista implementation of :vtk:`vtkRenderer`."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Sequence
import contextlib
import functools
import html
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import TypeVar
from typing import cast
from typing import overload
import weakref

import numpy as np
import pyvista_validation as _validation

import pyvista as pv
from pyvista import MAX_N_COLOR_BARS
from pyvista import _vtk
from pyvista import vtk_version_info
from pyvista._warn_external import warn_external
from pyvista.core._typing_core import BoundsTuple
from pyvista.core._vtk_utilities import DisableVtkSnakeCase
from pyvista.core.errors import PyVistaDeprecationWarning
from pyvista.core.errors import VTKVersionError
from pyvista.core.formatting_html import _copy_btn
from pyvista.core.formatting_html import _load_css
from pyvista.core.formatting_html import _metadata_html
from pyvista.core.utilities.helpers import wrap
from pyvista.core.utilities.misc import _BoundsSizeMixin
from pyvista.core.utilities.misc import _NoNewAttrMixin
from pyvista.core.utilities.misc import assert_empty_kwargs
from pyvista.core.utilities.misc import try_callback

from .actor import Actor
from .camera import Camera
from .colors import Color
from .colors import get_cycler
from .errors import InvalidCameraError
from .helpers import view_vectors
from .mapper import DataSetMapper
from .prop_collection import _PropCollection
from .render_passes import RenderPasses
from .tools import _validate_vector
from .tools import _validate_viewup
from .tools import create_axes_marker
from .tools import create_axes_orientation_box
from .tools import create_north_arrow
from .tools import parse_font_family
from .utilities.gl_checks import check_depth_peeling
from .utilities.gl_checks import uses_egl

if TYPE_CHECKING:
    import cycler

    from pyvista.core._typing_core import RotationLike
    from pyvista.core._typing_core import VectorLikeFloat
    from pyvista.core.composite import MultiBlock
    from pyvista.core.dataset import DataSet
    from pyvista.core.pointset import PolyData

    from ._property import Property
    from ._typing import CameraPositionOptions
    from ._typing import Chart
    from ._typing import ColorLike
    from .charts import Charts
    from .cube_axes_actor import CubeAxesActor
    from .lights import Light
    from .plotter import BasePlotter
    from .texture import Texture

_PropT = TypeVar('_PropT', bound=_vtk.vtkProp)
_ActorT = TypeVar('_ActorT', bound=_vtk.vtkActor)
_VolumeT = TypeVar('_VolumeT', bound=_vtk.vtkVolume)
_Actor2DT = TypeVar('_Actor2DT', bound=_vtk.vtkActor2D)

ACTOR_LOC_MAP = [
    'upper right',
    'upper left',
    'lower left',
    'lower right',
    'center left',
    'center right',
    'lower center',
    'upper center',
    'center',
]

# Floor for the diffuse irradiance map: below 32 the diffuse term degrades
# visibly on rough surfaces for little further speed-up.
_MIN_IRRADIANCE_SIZE = 32

# Floor for the specular prefilter; fewer samples show up as noise, not lost detail.
_MIN_PREFILTER_SAMPLES = 32

# Floors for the BRDF lookup table, which is smooth in both of its inputs.
_MIN_LUT_SIZE = 128
_MIN_LUT_SAMPLES = 128


def _scale_ibl(default: int, minimum: int, rate: float) -> int:
    """Scale an image-based lighting parameter, clamped between ``minimum`` and ``default``."""
    return min(default, max(minimum, round(default * rate)))


def map_loc_to_pos(
    loc: str, size: Sequence[float], border: float = 0.05
) -> tuple[float, float, Sequence[float]]:
    """Map location and size to a VTK position and position2.

    Parameters
    ----------
    loc : str
        Location of the actor. Can be a string with values such as 'right',
        'left', 'upper', or 'lower'.
    size : Sequence of length 2
        Size of the actor. It must be a list of length 2.
    border : float, default: 0.05
        Size of the border around the actor.

    Returns
    -------
    tuple
        The VTK position and position2 coordinates. Tuple of the form (x, y, size).

    Raises
    ------
    ValueError
        If the ``size`` parameter is not a list of length 2.

    """
    _validation.check_instance(size, Sequence, name='`size`')
    _validation.check_length(size, exact_length=2, name='`size`')

    if 'right' in loc:
        x = 1 - size[1] - border
    elif 'left' in loc:
        x = border
    else:
        x = 0.5 - size[1] / 2

    if 'upper' in loc:
        y = 1 - size[1] - border
    elif 'lower' in loc:
        y = border
    else:
        y = 0.5 - size[1] / 2

    return x, y, size


def make_legend_face(face: str | PolyData | None) -> PolyData:
    """Create the legend face based on the given face.

    Parameters
    ----------
    face : str | pyvista.PolyData | NoneType
        The shape of the legend face. Valid strings are:
        '-', 'line', '^', 'triangle', 'o', 'circle', 'r', 'rectangle', 'none'.
        Also accepts ``None`` or instances of ``pyvista.PolyData``.

    Returns
    -------
    pyvista.PolyData
        The legend face as a PolyData object.

    Raises
    ------
    ValueError
        If the provided face value is invalid.

    """

    def normalize(poly: PolyData) -> PolyData:
        norm_poly = poly.copy()  # Avoid mutating input
        norm_poly.clear_data()

        # Center data
        norm_poly.points -= np.array(norm_poly.center)

        # Scale so max bounds are [-0.5, 0.5] along x and y axes
        size = np.array(norm_poly.bounds_size)
        size[size < 1e-8] = 1  # Avoid division by zero
        max_xy_size = max(size[0:2])
        norm_poly.scale(1 / max_xy_size, inplace=True)

        # Add final offset to align the symbol with the adjacent text
        y_offset = 0.6  # determined experimentally
        norm_poly.points += (0, y_offset, 0)
        return norm_poly

    if face is None or face == 'none':
        legendface = pv.PolyData([0.0, 0.0, 0.0], faces=np.empty(0, dtype=int))
    elif face in ['-', 'line']:
        legendface = pv.Rectangle().scale((1, 0.2, 1))
    elif face in ['^', 'triangle']:
        legendface = pv.Triangle()
    elif face in ['o', 'circle']:
        legendface = pv.Circle()
    elif face in ['r', 'rectangle']:
        legendface = pv.Rectangle()
    elif isinstance(face, pv.PolyData):
        legendface = face
    else:
        msg = (
            f'Invalid face "{face}".  Must be one of the following:\n'
            '\t"triangle"\n'
            '\t"circle"\n'
            '\t"rectangle"\n'
            '\t"none"\n'
            '\tpyvista.PolyData'
        )
        raise ValueError(msg)

    # Normalize the geometry
    legendface = normalize(legendface)

    # Add points to each corner of the normalized geom to define the full extent of the geometry.
    # This is needed for asymmetric shapes (like a line) because otherwise the legend actor
    # will do its own scaling and skew the shape
    rect = normalize(pv.Rectangle())
    legendface.points = np.append(legendface.points, rect.points, axis=0)
    return legendface


def scale_point(
    camera: Camera, point: VectorLikeFloat, *, invert: bool = False
) -> tuple[float, float, float]:
    """Scale a point using the camera's transform matrix.

    Parameters
    ----------
    camera : Camera
        The camera who's matrix to use.

    point : VectorLikeFloat
        Scale point coordinates.

    invert : bool, default: False
        If ``True``, invert the matrix to transform the point out of
        the camera's transformed space. Default is ``False`` to
        transform a point from world coordinates to the camera's
        transformed space.

    Returns
    -------
    tuple
        Scaling of the camera in ``(x, y, z)``.

    """
    if invert:
        mtx = _vtk.vtkMatrix4x4()
        mtx.DeepCopy(camera.GetModelTransformMatrix())
        mtx.Invert()
    else:
        mtx = camera.GetModelTransformMatrix()
    x, y, z = _validation.validate_array3(point, dtype_out=float, name='point')
    scaled = mtx.MultiplyDoublePoint((x, y, z, 0.0))
    return (scaled[0], scaled[1], scaled[2])


class CameraPosition(_NoNewAttrMixin):
    """Container to hold camera location attributes.

    Parameters
    ----------
    position : sequence[float]
        Position of the camera.

    focal_point : sequence[float]
        The focal point of the camera.

    viewup : sequence[float]
        View up of the camera.

    """

    def __init__(
        self,
        position: VectorLikeFloat,
        focal_point: VectorLikeFloat,
        viewup: VectorLikeFloat,
    ) -> None:
        """Initialize a new camera position descriptor."""
        self.position = position
        self.focal_point = focal_point
        self.viewup = viewup

    def to_list(self) -> list[tuple[float, float, float]]:
        """Convert to a list of the position, focal point, and ``viewup``.

        Returns
        -------
        list
            List of the position, focal point, and view up of the camera.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.camera_position.to_list()
        [(0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)]

        """
        return [self._position, self._focal_point, self._viewup]

    def __str__(self) -> str:
        """List representation method."""
        return '[{},\n {},\n {}]'.format(*self.to_list())

    def __repr__(self) -> str:
        """Explicit representation of CameraPosition."""
        return (
            f'{CameraPosition.__name__}(position={self._position},\n'
            f'               focal_point={self._focal_point},\n'
            f'               viewup={self._viewup})'
        )

    def _repr_html_(self) -> str:
        """Return an HTML representation for Jupyter notebooks."""

        def _fmt_vec(vec: tuple[float, float, float]) -> str:
            return '(' + ', '.join(f'{v:.4f}' for v in vec) + ')'

        pos = _fmt_vec(self._position)
        foc = _fmt_vec(self._focal_point)
        vup = _fmt_vec(self._viewup)

        css = _load_css()
        copy_all = _copy_btn(repr(self.to_list()))
        meta = _metadata_html(
            [
                ('position', [('', pos)], pos),
                ('focal_point', [('', foc)], foc),
                ('viewup', [('', vup)], vup),
            ]
        )
        text_fallback = html.escape(repr(self))

        return (
            f'<div><style>{css}</style>'
            f"<pre class='pv-text-repr-fallback'>{text_fallback}</pre>"
            "<div class='pv-wrap' style='display:none'>"
            "<div class='pv-header'>"
            "<div class='pv-header-text'>"
            f"<div class='pv-obj-type'>CameraPosition{copy_all}</div>"
            '</div></div>'
            f'{meta}'
            '</div></div>'
        )

    def __getitem__(self, index: int) -> tuple[float, float, float]:
        """Fetch a component by index location like a list."""
        return self.to_list()[index]

    def __eq__(self, other: object) -> bool:
        """Comparison operator to act on list version of CameraPosition object."""
        if isinstance(other, CameraPosition):
            return self.to_list() == other.to_list()
        if not isinstance(other, (list, tuple, np.ndarray)):
            return NotImplemented
        try:
            vectors = [_validate_vector(vector, name='camera position') for vector in other]
        except (TypeError, ValueError):
            # Anything that is not three vectors is not a camera position
            return NotImplemented
        return self.to_list() == vectors

    __hash__ = None  # type: ignore[assignment]  # https://github.com/pyvista/pyvista/pull/7671

    @property
    def position(self) -> tuple[float, float, float]:  # numpydoc ignore=RT01
        """Location of the camera in world coordinates."""
        return self._position

    @position.setter
    def position(self, value: VectorLikeFloat) -> None:
        self._position = _validate_vector(value, name='position')

    @property
    def focal_point(self) -> tuple[float, float, float]:  # numpydoc ignore=RT01
        """Location of the camera's focus in world coordinates."""
        return self._focal_point

    @focal_point.setter
    def focal_point(self, value: VectorLikeFloat) -> None:
        self._focal_point = _validate_vector(value, name='focal_point')

    @property
    def viewup(self) -> tuple[float, float, float]:  # numpydoc ignore=RT01
        """The view-up vector of the camera."""
        return self._viewup

    @viewup.setter
    def viewup(self, value: VectorLikeFloat) -> None:
        self._viewup = _validate_viewup(value)


class Renderer(_NoNewAttrMixin, _BoundsSizeMixin, DisableVtkSnakeCase, _vtk.vtkOpenGLRenderer):
    """Renderer class.

    Parameters
    ----------
    parent : pyvista.Plotter
        Plotter this renderer belongs to.

    border : bool, default: True
        Draw a border around the renderer.

    border_color : ColorLike, default: "w"
        Color of the border.

    border_width : float, default: 1.0
        Width of the border.

    """

    # map camera_position string to an attribute
    CAMERA_STR_ATTR_MAP: ClassVar[dict[str, str]] = {
        'xy': 'view_xy',
        'xz': 'view_xz',
        'yz': 'view_yz',
        'yx': 'view_yx',
        'zx': 'view_zx',
        'zy': 'view_zy',
        'iso': 'view_isometric',
    }

    def __init__(
        self,
        parent: BasePlotter,
        *,
        border: bool = True,
        border_color: ColorLike = 'w',
        border_width: float = 1.0,
    ) -> None:  # numpydoc ignore=PR01,RT01
        """Initialize the renderer."""
        super().__init__()
        self._actors: _PropCollection | None = _PropCollection(self.GetViewProps())
        self.parent: BasePlotter | None = parent  # weakref.proxy to the plotter
        self._theme = parent.theme
        self.bounding_box_actor: Actor | None = None
        self.axes_actor: _vtk.vtkAxesActor | _vtk.vtkPropAssembly | None = None
        self.axes_widget: _vtk.vtkOrientationMarkerWidget | None = None
        self.scale = [1.0, 1.0, 1.0]
        self.AutomaticLightCreationOff()
        # Some groups (e.g. point labels) have a name but no parent prop.
        self._actor_parents: dict[_vtk.vtkProp, _vtk.vtkProp | str] = {}
        self._labels: dict[
            str, tuple[_vtk.vtkPolyData | _vtk.vtkImageData, str, Color]
        ] = {}  # tracks labeled actors
        self._legend: _vtk.vtkLegendBoxActor | None = None
        self._floor: PolyData | None = None
        self._floors: list[Actor] = []
        self._floor_kwargs: list[dict[str, Any]] = []
        # this keeps track of lights added manually to prevent garbage collection
        self._lights: list[Light] = []
        self._camera: Camera | None = Camera(self)
        self.SetActiveCamera(self._camera)
        self._empty_str: _vtk.vtkStringArray | None = (
            None  # used to track reference to a vtkStringArray
        )
        self._shadow_pass = None
        self._render_passes = RenderPasses(self)
        self.cube_axes_actor: CubeAxesActor | None = None
        self._cube_axes_follow_scene = True

        # This is a private variable to keep track of how many colorbars exist
        # This allows us to keep adding colorbars without overlapping
        self._scalar_bar_slots = set(range(MAX_N_COLOR_BARS))
        self._scalar_bar_slot_lookup: dict[str, int] = {}
        self._charts: Charts | None = None

        self._border_actor: _vtk.vtkActor2D | None = None
        self._border_actor_secondary: _vtk.vtkActor2D | None = None
        self._border_requested_width: float | None = None
        if border:
            self.add_border(border_color, border_width)

        self.set_color_cycler(self._theme.color_cycler)
        self._closed = False
        self._bounding_box: _vtk.vtkOutlineCornerSource | _vtk.vtkCubeSource | None = None
        self._box_object: PolyData | None = None
        self._marker_actor: _vtk.vtkAxesActor | None = None

    @property
    def _plotter(self) -> BasePlotter:
        """Return the plotter this renderer belongs to."""
        if self.parent is None:
            msg = 'The renderer has been closed and no longer has a plotter.'
            raise RuntimeError(msg)
        return self.parent

    @property
    def camera_set(self) -> bool:  # numpydoc ignore=RT01
        """Get or set whether this camera has been configured."""
        if self._camera is None:
            # The renderer has been closed; it no longer holds a camera to configure.
            return False
        return self._camera.is_set

    @camera_set.setter
    def camera_set(self, is_set: bool) -> None:
        self.camera.is_set = is_set

    def set_color_cycler(
        self,
        color_cycler: str | cycler.Cycler[str, Any] | Sequence[ColorLike] | None,
    ) -> None:
        """Set or reset this renderer's color cycler.

        This color cycler is iterated over by each sequential :meth:`~pyvista.Plotter.add_mesh`
        call to set the default color of the dataset being plotted.

        When setting, the value must be either a list of color-like objects,
        or a cycler of color-like objects. If the value passed is a single
        string, it must be one of:

            * ``'default'`` - Use the default color cycler (matches matplotlib's default)
            * ``'matplotlib`` - Dynamically get matplotlib's current theme's color cycler.
            * ``'all'`` - Cycle through all of the available colors in
              ``pyvista.plotting.colors.hexcolors``

        Setting to ``None`` will disable the use of the color cycler on this
        renderer.

        .. note::
            If a mesh has scalar data, set ``color=True`` in the call to
            :meth:`~pyvista.Plotter.add_mesh` to color the mesh with the
            next color in the cycler. Otherwise, the mesh's scalars are used
            to color the mesh by default.

        Parameters
        ----------
        color_cycler : str | cycler.Cycler | sequence[ColorLike] | None
            The colors to cycle through.

        Examples
        --------
        Set the default color cycler to iterate through red, green, and blue.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.renderer.set_color_cycler(['red', 'green', 'blue'])
        >>> _ = pl.add_mesh(pv.Cone(center=(0, 0, 0)))  # red
        >>> _ = pl.add_mesh(pv.Cube(center=(1, 0, 0)))  # green
        >>> _ = pl.add_mesh(pv.Sphere(center=(1, 1, 0)))  # blue
        >>> _ = pl.add_mesh(pv.Cylinder(center=(0, 1, 0)))  # red again
        >>> pl.show()

        Load a mesh with active scalars and split it into two separate meshes.

        >>> mesh = pv.Wavelet()
        >>> mesh.active_scalars_name
        'RTData'

        >>> a = mesh.clip(invert=True)
        >>> b = mesh.clip(invert=False)

        Enable color cycling and set ``color=True`` to force the meshes to be colored with the
        cycler's colors.

        >>> pv.global_theme.color_cycler = 'default'
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(a, color=True)
        >>> _ = pl.add_mesh(b, color=True)
        >>> pl.show()

        """
        cycler = get_cycler(color_cycler)
        if cycler is not None:
            # Color cycler - call object to generate `cycle` instance
            self._color_cycle = cycler()
        else:
            self._color_cycle = None

    @property
    def next_color(self) -> ColorLike:  # numpydoc ignore=RT01
        """Return next color from this renderer's color cycler."""
        if self._color_cycle is None:
            return self._theme.color
        return next(self._color_cycle)['color']

    @property
    def camera_position(self) -> CameraPosition:  # numpydoc ignore=RT01
        """Return or set the camera position of active render window.

        Returns
        -------
        pyvista.CameraPosition
            Camera position.

        """
        return CameraPosition(
            scale_point(self.camera, self.camera.position, invert=True),
            scale_point(self.camera, self.camera.focal_point, invert=True),
            self.camera.up,
        )

    @camera_position.setter
    def camera_position(self, camera_location: CameraPositionOptions | None) -> None:
        if camera_location is None:
            return
        elif isinstance(camera_location, str):
            direction = camera_location.lower()
            if direction not in self.CAMERA_STR_ATTR_MAP:
                msg = (
                    'Invalid view direction.  '
                    'Use one of the following:\n   '
                    f'{", ".join(self.CAMERA_STR_ATTR_MAP)}'
                )
                raise InvalidCameraError(msg)

            getattr(self, self.CAMERA_STR_ATTR_MAP[direction])()

        else:
            location = (
                camera_location.to_list()
                if isinstance(camera_location, CameraPosition)
                else camera_location
            )
            try:
                # A single vector points the camera, and three of them place it
                position = _validation.validate_array(
                    np.asarray(location, dtype=float),
                    must_have_shape=[(3,), (3, 3)],
                    name='camera position',
                )
                cpos = None if position.ndim == 1 else CameraPosition(*position)
            except (TypeError, ValueError) as error:
                raise InvalidCameraError(str(error)) from error

            if cpos is None:
                self.view_vector(position)
            else:
                # everything is set explicitly
                self.camera.position = scale_point(self.camera, cpos.position, invert=False)
                self.camera.focal_point = scale_point(self.camera, cpos.focal_point, invert=False)
                self.camera.up = cpos.viewup

        # reset clipping range
        self.reset_camera_clipping_range()
        self.camera_set = True
        self.Modified()

    def reset_camera_clipping_range(self) -> None:
        """Reset the camera clipping range based on the bounds of the visible actors.

        This ensures that no props are cut off
        """
        self.ResetCameraClippingRange()

    @property
    def camera(self) -> Camera:  # numpydoc ignore=RT01
        """Return the active camera for the rendering scene."""
        if self._camera is None:
            msg = 'The renderer has been closed and no longer has a camera.'
            raise RuntimeError(msg)
        return self._camera

    @camera.setter
    def camera(self, source: Camera) -> None:
        self._camera = source
        self.SetActiveCamera(self._camera)
        if self.cube_axes_actor is not None:
            self.cube_axes_actor.camera = source
        self.camera_position = CameraPosition(
            scale_point(source, source.position, invert=True),
            scale_point(source, source.focal_point, invert=True),
            source.up,
        )
        if source._renderer is None:
            source._renderer = weakref.proxy(self)
        self.Modified()
        self.camera_set = True

    @property
    def bounds(self) -> BoundsTuple:  # numpydoc ignore=RT01
        """Return the bounds of all VISIBLE actors present in the rendering window.

        Actors with :attr:`~pyvista.Actor.visibility` or :attr:`~pyvista.Actor.use_bounds`
        disabled are `not` included in the bounds.

        .. versionchanged:: 0.45

            Only the bounds of visible actors are now returned. Previously, the bounds
            of all actors was returned, regardless of visibility.

        Returns
        -------
        BoundsTuple
            Bounds of all visible actors in the active renderer.

        See Also
        --------
        compute_bounds
            Compute the bounds with options to enable or disable actor visibility.

        """
        bounds = self.ComputeVisiblePropBounds()
        return _fixup_bounds(bounds)

    def compute_bounds(
        self,
        *,
        force_visibility: bool = False,
        force_use_bounds: bool = False,
        ignore_actors: Sequence[str | _vtk.vtkProp | type[_vtk.vtkProp]] | None = None,
    ) -> BoundsTuple:
        """Return the bounds of actors present in the renderer.

        By default, only visible actors are included in the bounds computation.
        Optionally, the bounds of all actors may be computed, regardless if they
        have their :attr:`~pyvista.Actor.visibility` or :attr:`~pyvista.Actor.use_bounds`
        disabled. Specific actors may also be removed from the computation.

        .. versionadded:: 0.45

        Parameters
        ----------
        force_visibility : bool, default: False
            Include actors with :attr:`~pyvista.Actor.visibility` disabled in the
            computation. By default, invisible actors are excluded.

        force_use_bounds : bool, default: False
            Include actors with :attr:`~pyvista.Actor.use_bounds` disabled in the
            computation. By default, actors with use bounds disabled are excluded.

        ignore_actors : sequence[str | :vtk:`vtkProp` | type[:vtk:`vtkProp`]]
            List of actors to ignore. The bounds of any actors included will be ignored.
            Specify actors by name, type, or by instance.

        Returns
        -------
        BoundsTuple
            Bounds of selected actors in the active renderer.

        See Also
        --------
        bounds
            Bounds of all specified actors.

        """
        the_bounds = np.array([np.inf, -np.inf, np.inf, -np.inf, np.inf, -np.inf])
        if ignore_actors is None:
            ignore_actors = []

        ignored_types = [
            actor_type for actor_type in ignore_actors if isinstance(actor_type, type)
        ]

        def _update_bounds(bounds: VectorLikeFloat) -> None:
            def update_axis(ax: int) -> None:
                the_bounds[ax * 2] = min(bounds[ax * 2], the_bounds[ax * 2])
                the_bounds[ax * 2 + 1] = max(bounds[ax * 2 + 1], the_bounds[ax * 2 + 1])

            for ax in range(3):
                update_axis(ax)

        for name, actor in self.actors.items():
            if not actor.GetUseBounds() and not force_use_bounds:
                continue
            if not actor.GetVisibility() and not force_visibility:
                continue
            if (  # Check if the actor should be ignored
                name in ignore_actors
                or actor in ignore_actors
                or any(isinstance(actor, actor_type) for actor_type in ignored_types)
            ):
                continue
            if hasattr(actor, 'GetBounds') and (actor_bounds := actor.GetBounds()) is not None:
                _update_bounds(actor_bounds)

        return _fixup_bounds(the_bounds)

    @property
    def length(self) -> float:  # numpydoc ignore=RT01
        """Return the length of the diagonal of the bounding box of the scene.

        Returns
        -------
        float
            Length of the diagonal of the bounding box.

        """
        return pv.Box(self.bounds).length

    @property
    def center(self) -> tuple[float, float, float]:
        """Return the center of the bounding box around all data present in the scene.

        Returns
        -------
        tuple[float, float, float]
            Cartesian coordinates of the center.

        """
        bnds = self.bounds
        x = (bnds.x_max + bnds.x_min) / 2
        y = (bnds.y_max + bnds.y_min) / 2
        z = (bnds.z_max + bnds.z_min) / 2
        return x, y, z

    def _unscaled_bounds(self) -> BoundsTuple:
        """Return the scene bounds as an actor sees them before the renderer scale."""
        scale = np.repeat(np.array(self.scale, dtype=float), 2)
        return BoundsTuple(*(np.array(self.bounds) / scale).tolist())

    def _place_ruler(self, ruler: _vtk.vtkAxisActor2D) -> None:
        """Put a ruler's end points where the renderer scale moves the scene."""
        scale = np.array(self.scale, dtype=float)
        point_a, point_b = ruler._unscaled_points  # type: ignore[attr-defined]
        ruler.GetPositionCoordinate().SetValue(*(point_a * scale))
        ruler.GetPosition2Coordinate().SetValue(*(point_b * scale))

    @property
    def background_color(self) -> Color:  # numpydoc ignore=RT01
        """Return the background color of this renderer."""
        return Color(self.GetBackground())

    @background_color.setter
    def background_color(self, color: ColorLike | None) -> None:
        self.set_background(color)
        self.Modified()

    def _before_render_event(self, *args: Any, **kwargs: Any) -> None:
        """Notify all charts about render event."""
        if self._charts is not None:
            for chart in self._charts:
                chart._render_event(*args, **kwargs)

    def enable_depth_peeling(
        self, number_of_peels: int | None = None, occlusion_ratio: float | None = None
    ) -> bool:
        """Enable depth peeling to improve rendering of translucent geometry.

        Parameters
        ----------
        number_of_peels : int, optional
            The maximum number of peeling layers. Initial value is 4
            and is set in the ``pyvista.global_theme``. A special value of
            0 means no maximum limit. It has to be a positive value.

        occlusion_ratio : float, optional
            The threshold under which the depth peeling algorithm
            stops to iterate over peel layers. This is the ratio of
            the number of pixels that have been touched by the last
            layer over the total number of pixels of the viewport
            area. Initial value is 0.0, meaning rendering has to be
            exact. Greater values may speed up the rendering with
            small impact on the quality.

        Returns
        -------
        bool
            If depth peeling is supported.

        """
        if number_of_peels is None:
            number_of_peels = self._theme.depth_peeling.number_of_peels
        if occlusion_ratio is None:
            occlusion_ratio = self._theme.depth_peeling.occlusion_ratio
        depth_peeling_supported = check_depth_peeling(number_of_peels, occlusion_ratio)
        if depth_peeling_supported:
            self.SetUseDepthPeeling(True)
            self.SetMaximumNumberOfPeels(number_of_peels)
            self.SetOcclusionRatio(occlusion_ratio)
        self.Modified()
        return depth_peeling_supported

    def disable_depth_peeling(self) -> None:
        """Disable depth peeling."""
        self.SetUseDepthPeeling(False)
        self.Modified()

    def enable_anti_aliasing(self, aa_type: str = 'ssaa') -> None:
        """Enable anti-aliasing.

        Parameters
        ----------
        aa_type : str, default: 'ssaa'
            Anti-aliasing type. Either ``"fxaa"`` or ``"ssaa"``.

        """
        _validation.check_instance(aa_type, str, name='`aa_type`')
        aa_type = aa_type.lower()

        if aa_type == 'fxaa':
            if uses_egl():  # pragma: no cover
                # only display the warning when not building documentation
                if not pv.BUILDING_GALLERY:
                    warn_external(
                        'VTK compiled with OSMesa/EGL does not properly support '
                        'FXAA anti-aliasing and SSAA will be used instead.',
                    )
                self._render_passes.enable_ssaa_pass()
                return
            self._enable_fxaa()

        elif aa_type == 'ssaa':
            self._render_passes.enable_ssaa_pass()

        else:
            msg = f'Invalid `aa_type` "{aa_type}". Should be either "fxaa" or "ssaa"'
            raise ValueError(msg)

    def disable_anti_aliasing(self) -> None:
        """Disable all anti-aliasing."""
        self._render_passes.disable_ssaa_pass()
        self.SetUseFXAA(False)
        self.Modified()

    def _enable_fxaa(self) -> None:
        """Enable FXAA anti-aliasing."""
        self.SetUseFXAA(True)
        self.Modified()

    def _disable_fxaa(self) -> None:
        """Disable FXAA anti-aliasing."""
        self.SetUseFXAA(False)
        self.Modified()

    def add_border(
        self,
        color: ColorLike = 'white',
        width: float = 1.0,
        edges: list[str] | tuple[str, ...] | None = None,
    ) -> _vtk.vtkActor2D:
        """Add borders around the frame.

        Parameters
        ----------
        color : ColorLike, default: "white"
            Color of the border.

        width : float, default: 1.0
            Width of the border.

        edges : list[str] | tuple[str, ...], optional
            Which edges of the frame to draw. Any subset of
            ``('top', 'left', 'bottom', 'right')``. When ``None``
            (the default) all four edges are drawn.

        Returns
        -------
        :vtk:`vtkActor2D`
            Border actor.

        """
        points = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

        edge_lines = {
            'top': [2, 0, 1],
            'left': [2, 1, 2],
            'bottom': [2, 2, 3],
            'right': [2, 3, 0],
        }
        if edges is None:
            edges = ('top', 'left', 'bottom', 'right')
        else:
            # A bare string would be read one character at a time
            _validation.check_instance(edges, (list, tuple), name='edges')
            for edge in edges:
                _validation.check_contains(list(edge_lines), must_contain=edge, name='edges')
        lines = np.array([edge_lines[e] for e in edges]).ravel()

        poly = pv.PolyData()
        poly.points = points
        poly.lines = lines

        coordinate = _vtk.vtkCoordinate()
        coordinate.SetCoordinateSystemToNormalizedViewport()

        mapper = _vtk.vtkPolyDataMapper2D()
        mapper.SetInputData(poly)
        mapper.SetTransformCoordinate(coordinate)

        actor = _vtk.vtkActor2D()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(Color(color).float_rgb)
        # Every edge drawn here sits exactly on this renderer's own 0/1
        # viewport boundary, by construction. VTK's 2D line rasterizer
        # clips away roughly half of a line's width right at that
        # boundary, so the drawn width is doubled to compensate -- the
        # border then actually renders at the requested `width`, e.g.
        # matching interior lines drawn at the same nominal width.
        actor.GetProperty().SetLineWidth(width * 2)

        self.AddViewProp(actor)
        self.Modified()

        self._border_actor = actor
        self._border_requested_width = width
        return actor

    @property
    def has_border(self) -> bool:  # numpydoc ignore=RT01
        """Return if the renderer has a border."""
        return self._border_actor is not None

    @property
    def border_width(self) -> float | None:  # numpydoc ignore=RT01
        """Return the border width.

        This is the width originally requested, not the (doubled) value
        actually given to VTK to compensate for edge clipping -- see
        :meth:`add_border`.
        """
        if self.has_border:
            return self._border_requested_width
        return 0

    @property
    def border_color(self) -> Color | None:  # numpydoc ignore=RT01
        """Return the border color."""
        if self.has_border:
            return Color(self._border_actor.GetProperty().GetColor())  # type: ignore[union-attr]
        return None

    def _drop_border_actor(self) -> None:
        """Remove this renderer's own border actors, if any.

        Used when subplot seams are being drawn by a shared overlay
        renderer so neighboring renderers don't each rasterize their
        own clipped copy of the boundary line.
        """
        border_actor = self._border_actor
        secondary_actor = self._border_actor_secondary
        if border_actor is None and secondary_actor is None:
            return
        if border_actor is not None:
            self.RemoveViewProp(border_actor)
        if secondary_actor is not None:
            self.RemoveViewProp(secondary_actor)
        self._border_actor = None
        self._border_actor_secondary = None
        self._border_requested_width = None
        self.Modified()

    def add_chart(self, chart: Chart, *charts: Chart) -> None:
        """Add a chart to this renderer.

        Parameters
        ----------
        chart : Chart
            Chart to add to renderer.

        *charts : Chart
            Charts to add to renderer.

        Examples
        --------
        .. pyvista-plot::
            :force_static:

            >>> import pyvista as pv
            >>> chart = pv.Chart2D()
            >>> _ = chart.plot(range(10), range(10))
            >>> pl = pv.Plotter()
            >>> pl.add_chart(chart)
            >>> pl.show()

        """
        # lazy instantiation here to avoid creating the charts object unless needed.
        if self._charts is None:
            from .charts import Charts  # noqa: PLC0415

            self._charts = Charts(self)
            self.AddObserver(
                _vtk.vtkCommand.StartEvent,
                functools.partial(try_callback, self._before_render_event),
            )
        self._charts.add_chart(chart, *charts)

    @property
    def has_charts(self) -> bool:  # numpydoc ignore=RT01
        """Return whether this renderer has charts."""
        return self._charts is not None and len(self._charts) > 0

    def get_charts(self) -> list[Chart]:  # numpydoc ignore=RT01
        """Return a list of all charts in this renderer.

        Examples
        --------
        .. pyvista-plot::
           :force_static:

           >>> import pyvista as pv
           >>> chart = pv.Chart2D()
           >>> _ = chart.line([1, 2, 3], [0, 1, 0])
           >>> pl = pv.Plotter()
           >>> pl.add_chart(chart)
           >>> chart is pl.renderer.get_charts()[0]
           True

        """
        return [*self._charts] if self._charts else []

    def set_chart_interaction(
        self,
        interactive: bool | Chart | int | Sequence[Chart] | Sequence[int],  # noqa: FBT001
        *,
        toggle: bool = False,
    ) -> list[Chart]:
        """Set or toggle interaction with charts for this renderer.

        Interaction with other charts in this renderer is disabled when ``toggle``
        is ``False``.

        Parameters
        ----------
        interactive : bool | Chart | int | sequence[Chart] | sequence[int]
            Following parameter values are accepted:

            * A boolean to enable (``True``) or disable (``False``) interaction
              with all charts.
            * The chart or its index to enable interaction with. Interaction
              with multiple charts can be enabled by passing a sequence of charts
              or indices.

        toggle : bool, default: False
            Instead of enabling interaction with the provided charts, interaction
            with the provided charts is toggled. Only applicable when ``interactive``
            is not a boolean.

        Returns
        -------
        list[Chart]
            The list of all interactive charts for this renderer.

        """
        return self._charts.set_interaction(interactive, toggle=toggle) if self._charts else []

    def _get_charts_by_pos(self, pos: tuple[float, float]) -> list[Chart]:
        """Return the visible charts at the mouse position ``pos``."""
        return self._charts.get_charts_by_pos(pos) if self._charts else []

    def remove_chart(self, chart_or_index: Chart | int) -> None:
        """Remove a chart from this renderer.

        Parameters
        ----------
        chart_or_index : Chart or int
            Either the chart to remove from this renderer or its index in the collection of charts.

        Examples
        --------
        .. pyvista-plot::
            :force_static:

            First define a function to add two charts to a renderer.

            >>> import pyvista as pv
            >>> def plotter_with_charts():
            ...     pl = pv.Plotter()
            ...     pl.background_color = 'w'
            ...     chart_left = pv.Chart2D(size=(0.5, 1))
            ...     _ = chart_left.line([0, 1, 2], [2, 1, 3])
            ...     pl.add_chart(chart_left)
            ...     chart_right = pv.Chart2D(size=(0.5, 1), loc=(0.5, 0))
            ...     _ = chart_right.line([0, 1, 2], [3, 1, 2])
            ...     pl.add_chart(chart_right)
            ...     return pl, chart_left, chart_right
            >>> pl, *_ = plotter_with_charts()
            >>> pl.show()

            Now reconstruct the same plotter but remove the right chart by index.

            >>> pl, *_ = plotter_with_charts()
            >>> pl.remove_chart(1)
            >>> pl.show()

            Finally, remove the left chart by reference.

            >>> pl, chart_left, chart_right = plotter_with_charts()
            >>> pl.remove_chart(chart_left)
            >>> pl.show()

        """
        if self.has_charts:
            cast('Charts', self._charts).remove_chart(chart_or_index)

    @property
    def actors(self) -> dict[str, _vtk.vtkProp]:  # numpydoc ignore=RT01
        """Return a dictionary of actors assigned to this renderer.

        .. note::

            This may include 2D actors such as :class:`~pyvista.Text`, 3D actors such
            as :class:`~pyvista.Actor`, and assemblies such as :class:`~pyvista.AxesAssembly`.
            The actors may also be unwrapped VTK objects.

        """
        if self._actors is None:
            # The renderer has been closed; it no longer holds any actors.
            return {}
        return dict(self._actors.items())

    # fmt: off
    # ruff: disable[E501]
    @overload
    def add_actor(self, actor: _vtk.vtkMapper, *, reset_camera: bool | None = ..., name: str | None = ..., culling: str | bool = ..., pickable: bool = ..., render: bool = ..., remove_existing_actor: bool = ...) -> tuple[Actor, Property]: ...
    @overload
    def add_actor(self, actor: _ActorT, *, reset_camera: bool | None = ..., name: str | None = ..., culling: str | bool = ..., pickable: bool = ..., render: bool = ..., remove_existing_actor: bool = ...) -> tuple[_ActorT, _vtk.vtkProperty]: ...
    @overload
    def add_actor(self, actor: _VolumeT, *, reset_camera: bool | None = ..., name: str | None = ..., culling: str | bool = ..., pickable: bool = ..., render: bool = ..., remove_existing_actor: bool = ...) -> tuple[_VolumeT, _vtk.vtkVolumeProperty]: ...
    @overload
    def add_actor(self, actor: _Actor2DT, *, reset_camera: bool | None = ..., name: str | None = ..., culling: str | bool = ..., pickable: bool = ..., render: bool = ..., remove_existing_actor: bool = ...) -> tuple[_Actor2DT, _vtk.vtkProperty2D]: ...
    @overload
    def add_actor(self, actor: _PropT, *, reset_camera: bool | None = ..., name: str | None = ..., culling: str | bool = ..., pickable: bool = ..., render: bool = ..., remove_existing_actor: bool = ...) -> tuple[_PropT, _vtk.vtkProperty | _vtk.vtkVolumeProperty | _vtk.vtkProperty2D | None]: ...
    # ruff: enable[E501]
    # fmt: on
    def add_actor(
        self,
        actor: _vtk.vtkProp | _vtk.vtkMapper,
        *,
        reset_camera: bool | None = False,
        name: str | None = None,
        culling: str | bool = False,
        pickable: bool = True,
        render: bool = True,
        remove_existing_actor: bool = True,
    ) -> tuple[
        _vtk.vtkProp, _vtk.vtkProperty | _vtk.vtkVolumeProperty | _vtk.vtkProperty2D | None
    ]:
        """Add an actor to render window.

        Creates an actor if input is a mapper.

        Parameters
        ----------
        actor : :vtk:`vtkProp` | :vtk:`vtkMapper` | Actor
            The actor to be added. Can be any prop, or a mapper to wrap into an actor.

        reset_camera : bool, optional
            Resets the camera when ``True``. When ``None``, the camera is reset only if
            it has not been set and no existing actor was replaced.

        name : str, optional
            Name to assign to the actor. Defaults to the memory address.

        culling : str | bool, default: False
            Does not render faces that are culled. This can be helpful for
            dense surface meshes, especially when edges are visible, but can
            cause flat meshes to be partially displayed. One of the following:

            * ``True``, ``'b'``, ``'back'``, ``'backface'`` - Enable backface culling
            * ``'f'``, ``'front'``, ``'frontface'`` - Enable frontface culling
            * ``False``, ``'none'`` - Leave culling as the actor already has it

        pickable : bool, default: True
            Whether to allow this actor to be pickable within the
            render window.

        render : bool, default: True
            If the render window is being shown, trigger a render
            after adding the actor.

        remove_existing_actor : bool, default: True
            Removes any existing actor if the named actor ``name`` is already
            present.

        Returns
        -------
        actor : :vtk:`vtkProp`
            The actor.

        actor_properties : :vtk:`vtkProperty` | :vtk:`vtkVolumeProperty`
            The property of the actor, or ``None`` if it has none.

        """
        # Remove actor by that name if present
        rv = None
        if name and remove_existing_actor:
            rv = self.remove_actor(name, reset_camera=False, render=False)

        if isinstance(actor, _vtk.vtkMapper):
            actor = Actor(mapper=actor, name=name)

        if name is None:
            name = (
                actor.name
                if (hasattr(actor, 'name') and actor.name)
                else f'{type(actor).__name__}({actor.GetAddressAsString("")})'
            )
        # Every kind of prop carries its name as a dynamic attribute
        actor.name = name  # type: ignore[attr-defined]
        actor.SetPickable(pickable)
        # Apply this renderer's scale to the actor (which can be further scaled)
        if isinstance(actor, _vtk.vtkProp3D):
            actor.SetScale(np.array(actor.GetScale()) * np.array(self.scale))
        self.AddActor(actor)  # must add actor before resetting camera

        if reset_camera or (not self.camera_set and reset_camera is None and not rv):
            self.reset_camera(render=render)
        elif render:
            self._plotter.render()

        self.update_bounds_axes()

        if isinstance(culling, str):
            culling = culling.lower()

        prop = actor.GetProperty() if hasattr(actor, 'GetProperty') else None

        if culling and culling != 'none':
            if culling in [True, 'back', 'backface', 'b']:
                enable_culling = getattr(prop, 'BackfaceCullingOn', None)
            elif culling in ['front', 'frontface', 'f']:
                enable_culling = getattr(prop, 'FrontfaceCullingOn', None)
            else:
                msg = f'Culling option ({culling}) not understood.'
                raise ValueError(msg)
            if enable_culling is not None:
                enable_culling()

        self.Modified()

        return actor, prop

    def add_axes_at_origin(
        self,
        *,
        x_color: ColorLike | None = None,
        y_color: ColorLike | None = None,
        z_color: ColorLike | None = None,
        xlabel: str = 'X',
        ylabel: str = 'Y',
        zlabel: str = 'Z',
        line_width: int = 2,
        labels_off: bool = False,
    ) -> _vtk.vtkAxesActor:
        """Add axes actor at origin.

        Parameters
        ----------
        x_color : ColorLike, optional
            The color of the x axes arrow.

        y_color : ColorLike, optional
            The color of the y axes arrow.

        z_color : ColorLike, optional
            The color of the z axes arrow.

        xlabel : str, default: "X"
            The label of the x axes arrow.

        ylabel : str, default: "Y"
            The label of the y axes arrow.

        zlabel : str, default: "Z"
            The label of the z axes arrow.

        line_width : int, default: 2
            Width of the arrows.

        labels_off : bool, default: False
            Disables the label text when ``True``.

        Returns
        -------
        :vtk:`vtkAxesActor`
            Actor of the axes.

        See Also
        --------
        add_axes

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Sphere(center=(2, 0, 0)), color='r')
        >>> _ = pl.add_mesh(pv.Sphere(center=(0, 2, 0)), color='g')
        >>> _ = pl.add_mesh(pv.Sphere(center=(0, 0, 2)), color='b')
        >>> _ = pl.add_axes_at_origin()
        >>> pl.show()

        """
        marker = create_axes_marker(
            line_width=line_width,
            x_color=x_color,
            y_color=y_color,
            z_color=z_color,
            xlabel=xlabel,
            ylabel=ylabel,
            zlabel=zlabel,
            labels_off=labels_off,
        )
        self.AddActor(marker)
        self.Modified()
        self._marker_actor = marker
        return marker

    def _remove_axes_widget(self) -> None:
        """Remove and delete the current axes widget."""
        if self.axes_widget is not None:
            self.axes_actor = None
            # HACK: set the viewport to a tiny value to hide the widget first
            # This is due to an issue with a blue box appearing after removal
            # Tracked in https://gitlab.kitware.com/vtk/vtk/-/issues/19592
            self.axes_widget.SetViewport(0.0, 0.0, 0.0001, 0.0001)
            if self.axes_widget.GetEnabled():
                self.axes_widget.EnabledOff()
            self.Modified()
            self.axes_widget = None

    def add_orientation_widget(
        self,
        actor: _vtk.vtkProp | DataSet,
        *,
        interactive: bool | None = None,
        color: ColorLike | None = None,
        opacity: float = 1.0,
        viewport: Sequence[float] | None = None,
    ) -> _vtk.vtkOrientationMarkerWidget:
        """Use the given actor in an orientation marker widget.

        Color and opacity are only valid arguments if a mesh is passed.

        Parameters
        ----------
        actor : :vtk:`vtkProp` | DataSet
            The mesh or actor to use as the marker.

        interactive : bool, optional
            Control if the orientation widget is interactive. By
            default uses the value from
            :attr:`pyvista.global_theme.interactive
            <pyvista.plotting.themes.Theme.interactive>`.

        color : ColorLike, optional
            The color of the actor. This only applies if ``actor`` is
            a :class:`pyvista.DataSet`.

        opacity : int | float, default: 1.0
            Opacity of the marker.

        viewport : sequence[float], optional
            Viewport ``(xstart, ystart, xend, yend)`` of the widget.

        Returns
        -------
        :vtk:`vtkOrientationMarkerWidget`
            Orientation marker widget.

        See Also
        --------
        add_axes
            Add arrow-style axes as an orientation widget.

        add_box_axes
            Add an axes box as an orientation widget.

        add_north_arrow_widget
            Add north arrow as an orientation widget.

        Examples
        --------
        Use an Arrow as the orientation widget.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(pv.Cube(), show_edges=True)
        >>> widget = pl.add_orientation_widget(pv.Arrow(), color='r')
        >>> pl.show()

        """
        if isinstance(actor, pv.DataSet):
            mapper = _vtk.vtkDataSetMapper()
            mesh = actor.copy()
            mesh.clear_data()
            mapper.SetInputData(mesh)
            actor = pv.Actor(mapper=mapper)
            if color is not None:
                actor.prop.color = color
            actor.prop.opacity = opacity
        self._remove_axes_widget()
        if interactive is None:
            interactive = self._theme.interactive
        axes_widget = _vtk.vtkOrientationMarkerWidget()
        self.axes_widget = axes_widget
        axes_widget.SetOrientationMarker(actor)
        if self._plotter.iren is not None:
            axes_widget.SetInteractor(self._plotter.iren.interactor)
            axes_widget.SetEnabled(1)
            axes_widget.SetInteractive(interactive)
        axes_widget.SetCurrentRenderer(self)
        if viewport is not None:
            axes_widget.SetViewport(viewport)
        self.Modified()
        return axes_widget

    def add_axes(
        self,
        /,
        *,
        interactive: bool | None = None,
        line_width: int = 2,
        color: ColorLike | None = None,
        x_color: ColorLike | None = None,
        y_color: ColorLike | None = None,
        z_color: ColorLike | None = None,
        xlabel: str = 'X',
        ylabel: str = 'Y',
        zlabel: str = 'Z',
        labels_off: bool = False,
        viewport: Sequence[float] = (0, 0, 0.2, 0.2),
        **kwargs: Any,
    ) -> _vtk.vtkAxesActor:
        """Add an interactive axes widget in the bottom left corner.

        Parameters
        ----------
        interactive : bool, optional
            Enable this orientation widget to be moved by the user.

        line_width : int, default: 2
            The width of the marker lines.

        color : ColorLike, optional
            Color of the labels.

        x_color : ColorLike, optional
            Color used for the x-axis arrow. Defaults to theme axes parameters.

        y_color : ColorLike, optional
            Color used for the y-axis arrow. Defaults to theme axes parameters.

        z_color : ColorLike, optional
            Color used for the z-axis arrow. Defaults to theme axes parameters.

        xlabel : str, default: "X"
            Text used for the x-axis.

        ylabel : str, default: "Y"
            Text used for the y-axis.

        zlabel : str, default: "Z"
            Text used for the z-axis.

        labels_off : bool, default: False
            Enable or disable the text labels for the axes.

        viewport : sequence[float], default: (0, 0, 0.2, 0.2)
            Viewport ``(xstart, ystart, xend, yend)`` of the widget.

        **kwargs : dict, optional
            Used for passing parameters for the orientation marker
            widget. See the parameters of :func:`pyvista.create_axes_marker`.

        Returns
        -------
        :vtk:`vtkAxesActor`
            Axes actor of the added widget.

        See Also
        --------
        show_axes
            Similar method which calls :func:`add_axes` without any parameters.

        add_axes_at_origin
            Add an :class:`pyvista.AxesActor` to the origin of a scene.

        add_box_axes
            Add an axes box as an orientation widget.

        add_north_arrow_widget
            Add north arrow as an orientation widget.

        add_orientation_widget
            Add any actor as an orientation widget.

        Examples
        --------
        Show axes without labels and with thick lines.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(pv.Box(), show_edges=True)
        >>> _ = pl.add_axes(line_width=5, labels_off=True)
        >>> pl.show()

        Specify more parameters for the axes marker.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(pv.Box(), show_edges=True)
        >>> _ = pl.add_axes(
        ...     line_width=5,
        ...     cone_radius=0.6,
        ...     shaft_length=0.7,
        ...     tip_length=0.3,
        ...     ambient=0.5,
        ...     label_size=(0.4, 0.16),
        ... )
        >>> pl.show()

        """
        if interactive is None:
            interactive = self._theme.interactive
        self._remove_axes_widget()

        axes_actor = create_axes_marker(
            label_color=color,
            line_width=line_width,
            x_color=x_color,
            y_color=y_color,
            z_color=z_color,
            xlabel=xlabel,
            ylabel=ylabel,
            zlabel=zlabel,
            labels_off=labels_off,
            **kwargs,
        )
        self.axes_actor = axes_actor
        axes_widget = self.add_orientation_widget(
            axes_actor,
            interactive=interactive,
            color=None,
        )
        axes_widget.SetViewport(viewport)
        return axes_actor

    def add_north_arrow_widget(
        self,
        *,
        interactive: bool | None = None,
        color: ColorLike = '#4169E1',
        opacity: float = 1.0,
        line_width: float = 2,
        edge_color: ColorLike | None = None,
        lighting: bool = False,
        viewport: Sequence[float] = (0, 0, 0.1, 0.1),
        top_color: ColorLike | None = None,
        bottom_color: ColorLike | None = None,
    ) -> _vtk.vtkOrientationMarkerWidget:
        """Add a geographic north arrow to the scene.

        .. versionadded:: 0.44.0

        Parameters
        ----------
        interactive : bool, optional
            Control if the orientation widget is interactive. By
            default uses the value from
            :attr:`pyvista.global_theme.interactive
            <pyvista.plotting.themes.Theme.interactive>`.

        color : ColorLike, optional
            Color of the north arrow. When ``top_color`` or ``bottom_color``
            is set, this color is applied to the side faces only.

        opacity : float, optional
            Opacity of the north arrow.

        line_width : float, optional
            Width of the north edge arrow lines.

        edge_color : ColorLike, optional
            Color of the edges.

        lighting : bool, optional
            Enable or disable lighting on north arrow.

        viewport : sequence[float], default: (0, 0, 0.1, 0.1)
            Viewport ``(xstart, ystart, xend, yend)`` of the widget.

        top_color : ColorLike, optional
            Color applied to the top face of the arrow. When set (together
            with or independently from ``bottom_color``), per-face RGB
            scalars are used so the top face can be distinguished from the
            bottom at a glance. Defaults to ``color`` when only
            ``bottom_color`` is set.

            .. versionadded:: 0.48.0

        bottom_color : ColorLike, optional
            Color applied to the bottom face of the arrow. See ``top_color``
            for details.

            .. versionadded:: 0.48.0

        Returns
        -------
        :vtk:`vtkOrientationMarkerWidget`
            Orientation marker widget.

        See Also
        --------
        add_axes
            Add arrow-style axes as an orientation widget.

        add_box_axes
            Add an axes box as an orientation widget.

        add_orientation_widget
            Add a custom mesh as an orientation widget.

        Examples
        --------
        Use a north arrow as the orientation widget.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> terrain = examples.download_st_helens().warp_by_scalar()
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(terrain)
        >>> widget = pl.add_north_arrow_widget()
        >>> pl.enable_terrain_style(mouse_wheel_zooms=True)
        >>> pl.show()

        Distinguish the top and bottom of the arrow by coloring the top
        face a lighter shade and the bottom face a darker shade of the
        side color.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Sphere())
        >>> widget = pl.add_north_arrow_widget(
        ...     color='royalblue',
        ...     top_color='lightsteelblue',
        ...     bottom_color='midnightblue',
        ... )
        >>> pl.show()

        """
        marker = create_north_arrow()
        mapper = pv.DataSetMapper(marker)
        actor = pv.Actor(mapper)
        actor.prop.show_edges = True
        if edge_color is not None:
            actor.prop.edge_color = edge_color
        actor.prop.line_width = line_width
        actor.prop.opacity = opacity
        actor.prop.lighting = lighting
        if top_color is None and bottom_color is None:
            actor.prop.color = color
        else:
            # Face order in create_north_arrow: 4 sides, bottom (z=0), top (z=1).
            top = top_color if top_color is not None else color
            bottom = bottom_color if bottom_color is not None else color
            face_colors = [color, color, color, color, bottom, top]
            marker.cell_data['_face_index'] = np.arange(marker.n_cells, dtype=np.uint8)
            marker.color_labels(
                face_colors,
                scalars='_face_index',
                coloring_mode='index',
                inplace=True,
            )
            mapper.color_mode = 'direct'
        return self.add_orientation_widget(
            actor,
            interactive=interactive,
            viewport=viewport,
        )

    def add_box_axes(
        self,
        *,
        interactive: bool | None = None,
        line_width: float = 2,
        text_scale: float = 0.366667,
        edge_color: ColorLike = 'black',
        x_color: ColorLike | None = None,
        y_color: ColorLike | None = None,
        z_color: ColorLike | None = None,
        xlabel: str = 'X',
        ylabel: str = 'Y',
        zlabel: str = 'Z',
        x_face_color: ColorLike = 'white',
        y_face_color: ColorLike = 'white',
        z_face_color: ColorLike = 'white',
        label_color: ColorLike | None = None,
        labels_off: bool = False,
        opacity: float = 0.5,
        show_text_edges: bool = False,
        viewport: Sequence[float] = (0, 0, 0.2, 0.2),
    ) -> _vtk.vtkPropAssembly:
        """Add an interactive color box axes widget in the bottom left corner.

        Parameters
        ----------
        interactive : bool, optional
            Enable this orientation widget to be moved by the user.

        line_width : float, optional
            The width of the marker lines.

        text_scale : float, optional
            Size of the text relative to the faces.

        edge_color : ColorLike, optional
            Color of the edges.

        x_color : ColorLike, optional
            Color of the x-axis text.

        y_color : ColorLike, optional
            Color of the y-axis text.

        z_color : ColorLike, optional
            Color of the z-axis text.

        xlabel : str, optional
            Text used for the x-axis.

        ylabel : str, optional
            Text used for the y-axis.

        zlabel : str, optional
            Text used for the z-axis.

        x_face_color : ColorLike, optional
            Color used for the x-axis arrow. Defaults to theme axes
            parameters.

        y_face_color : ColorLike, optional
            Color used for the y-axis arrow. Defaults to theme axes
            parameters.

        z_face_color : ColorLike, optional
            Color used for the z-axis arrow. Defaults to theme axes
            parameters.

        label_color : ColorLike, optional
            Color of the labels.

        labels_off : bool, optional
            Enable or disable the text labels for the axes.

        opacity : float, optional
            Opacity in the range of ``[0, 1]`` of the orientation box.

        show_text_edges : bool, optional
            Enable or disable drawing the vector text edges.

        viewport : sequence[float], default: (0, 0, 0.2, 0.2)
            Viewport ``(xstart, ystart, xend, yend)`` of the widget.

        Returns
        -------
        :vtk:`vtkPropAssembly`
            Axes actor.

        See Also
        --------
        add_axes
            Add arrow-style axes as an orientation widget.

        add_north_arrow_widget
            Add north arrow as an orientation widget.

        add_orientation_widget
            Add any actor as an orientation widget.

        Examples
        --------
        Use the axes orientation widget instead of the default arrows.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Sphere())
        >>> _ = pl.add_box_axes()
        >>> pl.show()

        """
        if interactive is None:
            interactive = self._theme.interactive
        self._remove_axes_widget()
        axes_actor = create_axes_orientation_box(
            line_width=line_width,
            text_scale=text_scale,
            edge_color=edge_color,
            x_color=x_color,
            y_color=y_color,
            z_color=z_color,
            xlabel=xlabel,
            ylabel=ylabel,
            zlabel=zlabel,
            x_face_color=x_face_color,
            y_face_color=y_face_color,
            z_face_color=z_face_color,
            color_box=True,
            label_color=label_color,
            labels_off=labels_off,
            opacity=opacity,
            show_text_edges=show_text_edges,
        )
        self.axes_actor = axes_actor
        axes_widget = self.add_orientation_widget(
            axes_actor,
            interactive=interactive,
            color=None,
        )
        axes_widget.SetViewport(viewport)
        return axes_actor

    def hide_axes(self) -> None:
        """Hide the axes orientation widget.

        See Also
        --------
        show_axes
            Show the axes orientation widget.

        :attr:`~pyvista.Renderer.axes_enabled`
            Check if the axes orientation widget is enabled.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.hide_axes()

        """
        if self.axes_widget is not None and self.axes_widget.GetEnabled():
            self.axes_widget.EnabledOff()
            self.Modified()

    def show_axes(self) -> None:
        """Show the axes orientation widget.

        See Also
        --------
        add_axes
            Similar method with additional options.

        hide_axes
            Hide the axes orientation widget.

        :attr:`~pyvista.Renderer.axes_enabled`
            Check if the axes orientation widget is enabled.

        add_axes_at_origin
            Add a :class:`pyvista.AxesActor` to the origin of a scene.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.show_axes()

        """
        if self.axes_widget is not None:
            self.axes_widget.EnabledOn()
            self.axes_widget.SetCurrentRenderer(self)
        else:
            self.add_axes()
        self.Modified()

    @property
    def axes_enabled(self) -> bool:
        """Return ``True`` when the axes widget is enabled.

        See Also
        --------
        show_axes
            Show the axes orientation widget.

        hide_axes
            Hide the axes orientation widget.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.hide_axes()
        >>> pl.renderer.axes_enabled
        False

        Returns
        -------
        bool
            Return ``True`` when the axes widget is enabled.

        """
        if self.axes_widget is not None:
            return bool(self.axes_widget.GetEnabled())
        return False

    def show_bounds(
        self,
        /,
        *,
        mesh: DataSet | MultiBlock[Any] | None = None,
        bounds: VectorLikeFloat | None = None,
        axes_ranges: VectorLikeFloat | None = None,
        show_xaxis: bool = True,
        show_yaxis: bool = True,
        show_zaxis: bool = True,
        show_xlabels: bool = True,
        show_ylabels: bool = True,
        show_zlabels: bool = True,
        bold: bool = True,
        font_size: float | None = None,
        font_family: str | None = None,
        color: ColorLike | None = None,
        xtitle: str = 'X Axis',
        ytitle: str = 'Y Axis',
        ztitle: str = 'Z Axis',
        n_xlabels: int = 5,
        n_ylabels: int = 5,
        n_zlabels: int = 5,
        use_2d: bool = False,
        grid: bool | str | None = None,
        location: str = 'closest',
        ticks: str | None = None,
        all_edges: bool = False,
        corner_factor: float = 0.5,
        fmt: str | None = None,
        minor_ticks: bool = False,
        padding: float = 0.0,
        use_3d_text: bool | None = None,
        render: bool = False,
        **kwargs: str,
    ) -> CubeAxesActor:
        """Add bounds axes.

        Shows the bounds of the most recent input mesh unless mesh is
        specified.

        Parameters
        ----------
        mesh : pyvista.DataSet | pyvista.MultiBlock, optional
            Input mesh to draw bounds axes around.

        bounds : VectorLikeFloat, optional
            Bounds to override mesh bounds in the form ``[xmin, xmax,
            ymin, ymax, zmin, zmax]``.

        axes_ranges : VectorLikeFloat, optional
            When set, these values override the values that are shown on the
            axes. This can be useful when plotting scaled datasets or if you wish
            to manually display different values. These values must be in the
            form:

            ``(x_min, x_max, y_min, y_max, z_min, z_max)``.

        show_xaxis : bool, default: True
            Makes x-axis visible.

        show_yaxis : bool, default: True
            Makes y-axis visible.

        show_zaxis : bool, default: True
            Makes z-axis visible.

        show_xlabels : bool, default: True
            Shows X labels.

        show_ylabels : bool, default: True
            Shows Y labels.

        show_zlabels : bool, default: True
            Shows Z labels.

        bold : bool, default: True
            Bolds axis labels and numbers.

        font_size : float, optional
            Sets the size of the label font. Defaults to
            :attr:`pyvista.global_theme.font.size
            <pyvista.plotting.themes._Font.size>`.

        font_family : str, optional
            Font family. Must be either ``'courier'``, ``'times'``,
            or ``'arial'``. Defaults to :attr:`pyvista.global_theme.font.family
            <pyvista.plotting.themes._Font.family>`.

        color : ColorLike, optional
            Color of all labels and axis titles. Defaults to
            :attr:`pyvista.global_theme.font.color
            <pyvista.plotting.themes._Font.color>`.

            Either a string, RGB list, or hex color string. For
            example:

            * ``color='white'``
            * ``color='w'``
            * ``color=[1.0, 1.0, 1.0]``
            * ``color='#FFFFFF'``

        xtitle : str, default: "X Axis"
            Title of the x-axis. Default ``"X Axis"``.

        ytitle : str, default: "Y Axis"
            Title of the y-axis. Default ``"Y Axis"``.

        ztitle : str, default: "Z Axis"
            Title of the z-axis. Default ``"Z Axis"``.

        n_xlabels : int, default: 5
            At most this many labels for the x-axis. Where VTK's own tick
            spacing fits the range, the labels sit on those ticks and the last may
            stop short of the upper bound; otherwise fewer are spaced evenly
            between the bounds.

        n_ylabels : int, default: 5
            At most this many labels for the y-axis. Where VTK's own tick
            spacing fits the range, the labels sit on those ticks and the last may
            stop short of the upper bound; otherwise fewer are spaced evenly
            between the bounds.

        n_zlabels : int, default: 5
            At most this many labels for the z-axis. Where VTK's own tick
            spacing fits the range, the labels sit on those ticks and the last may
            stop short of the upper bound; otherwise fewer are spaced evenly
            between the bounds.

        use_2d : bool, default: False
            This can be enabled for smoother plotting. VTK also hides the z-axis
            in this mode, so it suits a scene viewed down a single axis.

        grid : bool or str, optional
            Add grid lines to the backface (``True``, ``'back'``, or
            ``'backface'``) or to the frontface (``'front'``,
            ``'frontface'``) of the axes actor.

        location : str, default: "closest"
            Set how the axes are drawn: either static (``'all'``), closest
            triad (``'front'``, ``'closest'``, ``'default'``), furthest triad
            (``'back'``, ``'furthest'``), static closest to the origin
            (``'origin'``), or outer edges (``'outer'``) in relation to the
            camera position.

        ticks : str, optional
            Set how the ticks are drawn on the axes grid. Options include:
            ``'inside', 'outside', 'both'``.

        all_edges : bool, default: False
            Adds an unlabeled and unticked box at the boundaries of
            plot. Useful for when wanting to plot outer grids while
            still retaining all edges of the boundary.

        corner_factor : float, default: 0.5
            If ``all_edges``, this is the factor along each axis to
            draw the default box. Default shows the full box.

        fmt : str, optional
            A format string defining how tick labels are generated from
            tick positions. A default is looked up on the active theme.

        minor_ticks : bool, default: False
            If ``True``, also plot minor ticks on all axes.

        padding : float, default: 0.0
            An optional percent padding along each axial direction to
            cushion the datasets in the scene from the axes
            annotations. Defaults no padding.

        use_3d_text : bool
            Use :vtk:`vtkTextActor3D` for titles and labels. Defaults to ``False`` for
            VTK 9.6 and later, and ``True`` for older versions of VTK.

            .. versionchanged:: 0.47
                The default value of this flag is now dependent on the version of VTK used.
                Previously, the default was always ``True``.

            .. warning::
                Setting ``use_3d_text=True`` is not recommended with VTK 9.6.0 or later since
                the 3D labels may not render at all in some cases. This is a known VTK bug:
                https://gitlab.kitware.com/vtk/vtk/-/issues/19729.

        render : bool, default: False
            If the render window is being shown, trigger a render
            after showing bounds.

        **kwargs : dict, optional
            Deprecated keyword arguments.

        Returns
        -------
        pyvista.CubeAxesActor
            Bounds actor.

        See Also
        --------
        show_grid
        remove_bounds_axes
        update_bounds_axes

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples

        >>> mesh = pv.Sphere()
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(mesh)
        >>> actor = pl.show_bounds(
        ...     grid='front',
        ...     location='outer',
        ...     all_edges=True,
        ... )
        >>> pl.show()

        Control how many labels are displayed.

        >>> mesh = examples.load_random_hills()

        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(mesh, cmap='terrain', show_scalar_bar=False)
        >>> actor = pl.show_bounds(
        ...     grid='back',
        ...     location='outer',
        ...     ticks='both',
        ...     n_xlabels=2,
        ...     n_ylabels=2,
        ...     n_zlabels=2,
        ...     xtitle='Easting',
        ...     ytitle='Northing',
        ...     ztitle='Elevation',
        ... )
        >>> pl.show()

        Hide labels, but still show axis titles.

        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(mesh, cmap='terrain', show_scalar_bar=False)
        >>> actor = pl.show_bounds(
        ...     grid='back',
        ...     location='outer',
        ...     ticks='both',
        ...     show_xlabels=False,
        ...     show_ylabels=False,
        ...     show_zlabels=False,
        ...     xtitle='Easting',
        ...     ytitle='Northing',
        ...     ztitle='Elevation',
        ... )
        >>> pl.show()

        """
        self.remove_bounds_axes()

        vtk_less_than_96 = pv.vtk_version_info < (9, 6, 0)
        if not np.allclose(self.scale, [1.0, 1.0, 1.0]):
            # 3D text is not placed correctly when the renderer is scaled
            use_3d_text = False
        if font_family is None:
            font_family = self._theme.font.family
        if font_size is None:
            font_size = self._theme.font.size
        if fmt is None:
            fmt = self._theme.font.fmt
        if fmt is None:
            fmt = '%.1f' if vtk_less_than_96 else '{0:.1f}'  # fallback

        if 'xlabel' in kwargs:  # pragma: no cover
            xtitle = kwargs.pop('xlabel')
            warn_external(
                '`xlabel` is deprecated. Use `xtitle` instead.', PyVistaDeprecationWarning
            )
        if 'ylabel' in kwargs:  # pragma: no cover
            ytitle = kwargs.pop('ylabel')
            warn_external(
                '`ylabel` is deprecated. Use `ytitle` instead.', PyVistaDeprecationWarning
            )
        if 'zlabel' in kwargs:  # pragma: no cover
            ztitle = kwargs.pop('zlabel')
            warn_external(
                '`zlabel` is deprecated. Use `ztitle` instead.', PyVistaDeprecationWarning
            )
        assert_empty_kwargs(**kwargs)

        color = Color(color, default_color=self._theme.font.color)

        follow_scene = mesh is None and bounds is None
        if bounds is not None:
            bounds_array = np.asanyarray(bounds, dtype=float)
        elif mesh is not None:
            # use the bounds of the mesh (if available)
            bounds_array = np.array(mesh.bounds)
        else:
            # otherwise use the bounds of all data in the rendering window
            bounds_array = np.array(self.bounds)

        # create actor
        cube_axes_actor = pv.CubeAxesActor(
            self.camera,
            minor_ticks=minor_ticks,
            tick_location=ticks,
            x_title=xtitle,
            y_title=ytitle,
            z_title=ztitle,
            x_axis_visibility=show_xaxis,
            y_axis_visibility=show_yaxis,
            z_axis_visibility=show_zaxis,
            x_label_format=fmt,
            y_label_format=fmt,
            z_label_format=fmt,
            x_label_visibility=show_xlabels,
            y_label_visibility=show_ylabels,
            z_label_visibility=show_zlabels,
            n_xlabels=n_xlabels,
            n_ylabels=n_ylabels,
            n_zlabels=n_zlabels,
            color=color,
            grid=grid,
            location=location,
            font_size=font_size,
            font_family=font_family,
            bold=bold,
            use_3d_text=use_3d_text,
            use_2d_mode=use_2d,
            bounds=bounds_array,
            axes_ranges=axes_ranges,
            padding=padding,
        )

        if all_edges:
            self.add_bounding_box(color=color, corner_factor=corner_factor)

        self.add_actor(cube_axes_actor, reset_camera=False, pickable=False, render=render)
        self.cube_axes_actor = cube_axes_actor
        self._cube_axes_follow_scene = follow_scene

        self.Modified()
        return cube_axes_actor

    def show_grid(self, /, **kwargs: Any) -> CubeAxesActor:
        """Show grid lines and bounds axes labels.

        A wrapped implementation of :func:`show_bounds()
        <pyvista.Renderer.show_bounds>` to change default behavior to use
        grid lines and showing the axes labels on the outer edges.

        This is intended to be similar to :func:`matplotlib.pyplot.grid`.

        Parameters
        ----------
        **kwargs : dict, optional
            See :func:`Renderer.show_bounds` for additional keyword
            arguments.

        Returns
        -------
        pyvista.CubeAxesActor
            Bounds actor.

        See Also
        --------
        show_bounds
        remove_bounds_axes
        update_bounds_axes

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Cone()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh)
        >>> _ = pl.show_grid()
        >>> pl.show()

        """
        kwargs.setdefault('grid', 'back')
        kwargs.setdefault('location', 'outer')
        kwargs.setdefault('ticks', 'both')
        return self.show_bounds(**kwargs)

    def remove_bounding_box(self, *, render: bool = True) -> None:
        """Remove bounding box.

        Parameters
        ----------
        render : bool, default: True
            Trigger a render once the bounding box is removed.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_bounding_box()
        >>> pl.remove_bounding_box()

        """
        if self._box_object is not None:
            actor = self.bounding_box_actor
            self.bounding_box_actor = None
            self._box_object = None
            self.remove_actor(actor, reset_camera=False, render=render)
            self.Modified()

    def add_bounding_box(
        self,
        *,
        color: ColorLike = 'grey',
        corner_factor: float = 0.5,
        line_width: float | None = None,
        opacity: float = 1.0,
        render_lines_as_tubes: bool = False,
        lighting: bool | None = None,
        reset_camera: bool | None = None,
        outline: bool = True,
        culling: str | bool = 'front',
    ) -> Actor:
        """Add an unlabeled and unticked box at the boundaries of plot.

        Useful for when wanting to plot outer grids while still
        retaining all edges of the boundary.

        Parameters
        ----------
        color : ColorLike, default: "grey"
            Color of all labels and axis titles. Default white.
            Either a string, rgb sequence, or hex color string. For
            example:

            * ``color='white'``
            * ``color='w'``
            * ``color=[1.0, 1.0, 1.0]``
            * ``color='#FFFFFF'``

        corner_factor : float, default: 0.5
            This is the factor along each axis to draw the default
            box. Default is 0.5 to show the full box.

        line_width : float, optional
            Thickness of lines.

        opacity : float, default: 1.0
            Opacity of mesh. Should be between 0 and 1.

        render_lines_as_tubes : bool, default: False
            Show lines as thick tubes rather than flat lines. Control
            the width with ``line_width``.

        lighting : bool, optional
            Enable or disable directional lighting for this actor.

        reset_camera : bool, optional
            Reset camera position when ``True`` to include all actors.

        outline : bool, default: True
            Default is ``True``. when ``False``, a box with faces is
            shown with the specified culling.

        culling : str | bool, default: "front"
            Does not render faces on the bounding box that are culled. Takes
            the same values as :meth:`add_actor`, such as ``'front'``,
            ``'back'`` or ``'none'``.

        Returns
        -------
        Actor
            Actor of the bounding box.

        See Also
        --------
        pyvista.DataSetFilters.bounding_box
            Create a bounding box or oriented bounding box for a dataset.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Sphere())
        >>> _ = pl.add_bounding_box(line_width=5, color='black')
        >>> pl.show()

        """
        if lighting is None:
            lighting = self._theme.lighting

        self.remove_bounding_box()
        box: _vtk.vtkOutlineCornerSource | _vtk.vtkCubeSource
        if outline:
            source = _vtk.vtkOutlineCornerSource()
            source.SetCornerFactor(corner_factor)
            box = source
        else:
            box = _vtk.vtkCubeSource()
        box.SetBounds(self._unscaled_bounds())
        box.Update()
        box_object = wrap(box.GetOutput())
        self._bounding_box = box
        self._box_object = box_object
        name = f'BoundingBox({hex(id(box_object))})'

        mapper = _vtk.vtkDataSetMapper()
        mapper.SetInputData(box_object)
        actor = Actor(mapper=mapper, name=name)
        self.bounding_box_actor = actor
        self.add_actor(
            actor,
            reset_camera=reset_camera,
            name=name,
            culling=culling,
            pickable=False,
        )

        prop = actor.GetProperty()
        prop.SetColor(*Color(color, default_color=self._theme.outline_color).float_rgb)
        prop.SetOpacity(opacity)
        if render_lines_as_tubes:
            prop.SetRenderLinesAsTubes(render_lines_as_tubes)

        # lighting display style
        if lighting is False:
            prop.LightingOff()

        # set line thickness
        if line_width:
            prop.SetLineWidth(line_width)

        prop.SetRepresentationToSurface()
        self.Modified()
        return actor

    def add_floor(
        self,
        face: str = '-z',
        *,
        i_resolution: int = 10,
        j_resolution: int = 10,
        color: ColorLike | None = None,
        line_width: float | None = None,
        opacity: float = 1.0,
        show_edges: bool = False,
        lighting: bool | None = False,
        edge_color: ColorLike | None = None,
        reset_camera: bool | None = None,
        pad: float = 0.0,
        offset: float = 0.0,
        pickable: bool = False,
        store_floor_kwargs: bool = True,
    ) -> Actor:
        """Show a floor mesh.

        This generates planes at the boundaries of the scene to behave
        like floors or walls.

        Parameters
        ----------
        face : str, default: "-z"
            The face at which to place the plane. Options are
            (``'-z'``, ``'-y'``, ``'-x'``, ``'+z'``, ``'+y'``, and
            ``'+z'``). Where the ``-/+`` sign indicates on which side of
            the axis the plane will lie. For example, ``'-z'`` would
            generate a floor on the XY-plane and the bottom of the
            scene (minimum z).

        i_resolution : int, default: 10
            Number of points on the plane in the ``i`` direction.

        j_resolution : int, default: 10
            Number of points on the plane in the ``j`` direction.

        color : ColorLike, optional
            Color of all labels and axis titles. Default gray.
            Either a string, rgb list, or hex color string.

        line_width : int, optional
            Thickness of the edges. Only if ``show_edges`` is
            ``True``.

        opacity : float, default: 1.0
            The opacity of the generated surface.

        show_edges : bool, default: False
            Flag on whether to show the mesh edges for tiling.

        line_width : float, default: False
            Thickness of lines. Only valid for wireframe and surface
            representations.

        lighting : bool, optional
            Enable or disable view direction lighting. When ``None``, the theme's
            lighting setting is used.

        edge_color : ColorLike, optional
            Color of the edges of the mesh.

        reset_camera : bool, optional
            Resets the camera when ``True`` after adding the floor.

        pad : float, default: 0.0
            Percentage padding between 0 and 1.

        offset : float, default: 0.0
            Percentage offset along plane normal.

        pickable : bool, default: False
            Make this floor actor pickable in the renderer.

        store_floor_kwargs : bool, default: True
            Stores the keyword arguments used when adding this floor.
            Useful when updating the bounds and regenerating the
            floor.

        Returns
        -------
        Actor
            Actor of the floor.

        Examples
        --------
        Add a floor below a sphere and plot it.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(pv.Sphere())
        >>> actor = pl.add_floor()
        >>> pl.show()

        """
        if store_floor_kwargs:
            kwargs = locals()
            kwargs.pop('self')
            self._floor_kwargs.append(kwargs)
        bounds = self._unscaled_bounds()
        ranges = np.ptp(np.array(bounds).reshape(-1, 2), axis=1)
        ranges += ranges * pad
        center = np.array(bounds).reshape(-1, 2).mean(axis=1)
        if face.lower() in '-z':
            center[2] = bounds.z_min - (ranges[2] * offset)
            normal = (0, 0, 1)
            i_size = ranges[0]
            j_size = ranges[1]
        elif face.lower() in '-y':
            center[1] = bounds.y_min - (ranges[1] * offset)
            normal = (0, 1, 0)
            i_size = ranges[2]
            j_size = ranges[0]
        elif face.lower() in '-x':
            center[0] = bounds.x_min - (ranges[0] * offset)
            normal = (1, 0, 0)
            i_size = ranges[2]
            j_size = ranges[1]
        elif face.lower() in '+z':
            center[2] = bounds.z_max + (ranges[2] * offset)
            normal = (0, 0, -1)
            i_size = ranges[0]
            j_size = ranges[1]
        elif face.lower() in '+y':
            center[1] = bounds.y_max + (ranges[1] * offset)
            normal = (0, -1, 0)
            i_size = ranges[2]
            j_size = ranges[0]
        elif face.lower() in '+x':
            center[0] = bounds.x_max + (ranges[0] * offset)
            normal = (-1, 0, 0)
            i_size = ranges[2]
            j_size = ranges[1]
        else:
            msg = f'Face ({face}) not implemented'
            raise NotImplementedError(msg)
        floor = pv.Plane(
            center=center,
            direction=normal,
            i_size=i_size,
            j_size=j_size,
            i_resolution=i_resolution,
            j_resolution=j_resolution,
        )
        floor.clear_data()
        self._floor = floor

        if lighting is None:
            lighting = self._theme.lighting

        self.remove_bounding_box()
        mapper = DataSetMapper()
        mapper.SetInputData(self._floor)
        name = f'Floor({face})'
        actor = Actor(mapper=mapper, name=name)
        self.add_actor(
            actor,
            reset_camera=reset_camera,
            name=name,
            pickable=pickable,
        )

        prop = actor.GetProperty()
        prop.SetColor(*Color(color, default_color=self._theme.floor_color).float_rgb)
        prop.SetOpacity(opacity)

        # edge display style
        if show_edges:
            prop.EdgeVisibilityOn()
        prop.SetEdgeColor(*Color(edge_color, default_color=self._theme.edge_color).float_rgb)

        # lighting display style
        if lighting is False:
            prop.LightingOff()

        # set line thickness
        if line_width:
            prop.SetLineWidth(line_width)

        prop.SetRepresentationToSurface()
        self._floors.append(actor)
        return actor

    def remove_floors(self, *, clear_kwargs: bool = True, render: bool = True) -> None:
        """Remove all floor actors.

        Parameters
        ----------
        clear_kwargs : bool, default: True
            Clear default floor arguments.

        render : bool, default: True
            Render upon removing the floor.

        Examples
        --------
        Add a floor below a sphere, remove it, and then plot it.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(pv.Sphere())
        >>> actor = pl.add_floor()
        >>> pl.remove_floors()
        >>> pl.show()

        """
        if hasattr(self, '_floor') and self._floor is not None:
            self._floor.ReleaseData()
            self._floor = None
        for actor in self._floors:
            self.remove_actor(actor, reset_camera=False, render=render)
        self._floors.clear()
        if clear_kwargs:
            self._floor_kwargs.clear()

    def remove_bounds_axes(self) -> None:
        """Remove bounds axes.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter(shape=(1, 2))
        >>> pl.subplot(0, 0)
        >>> actor = pl.add_mesh(pv.Sphere())
        >>> actor = pl.show_bounds(grid='front', location='outer')
        >>> pl.subplot(0, 1)
        >>> actor = pl.add_mesh(pv.Sphere())
        >>> actor = pl.show_bounds(grid='front', location='outer')
        >>> actor = pl.remove_bounds_axes()
        >>> pl.show()

        """
        if self.cube_axes_actor is not None:
            self.remove_actor(self.cube_axes_actor)
            self.cube_axes_actor = None
            self._cube_axes_follow_scene = True
            self.Modified()

    def add_light(self, light: Light | _vtk.vtkLight) -> None:
        """Add a light to the renderer.

        Parameters
        ----------
        light : Light | :vtk:`vtkLight`
            Light to add.

        """
        _validation.check_instance(light, _vtk.vtkLight, name='light')
        # convert from a vtk type if applicable
        pv_light = light if isinstance(light, pv.Light) else pv.Light.from_vtk(light)

        self._lights.append(pv_light)
        self.AddLight(pv_light)
        self.Modified()

        # we add the renderer to add/remove the light actor if
        # positional or cone angle is modified
        pv_light.add_renderer(self)

    @property
    def lights(self) -> list[_vtk.vtkLight]:  # numpydoc ignore=RT01
        """Return a list of all lights in the renderer.

        Returns
        -------
        list
            Lights in the renderer.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.renderer.lights  # doctest:+SKIP
        [<Light (Headlight) at ...>,
         <Light (Camera Light) at 0x7f1dd8155760>,
         <Light (Camera Light) at 0x7f1dd8155340>,
         <Light (Camera Light) at 0x7f1dd8155460>,
         <Light (Camera Light) at 0x7f1dd8155f40>]

        """
        return list(self.GetLights())  # type: ignore[call-overload]

    def remove_all_lights(self) -> None:
        """Remove all lights from the renderer."""
        self.RemoveAllLights()
        self._lights.clear()

    def clear_actors(self) -> None:
        """Remove all actors (keep lights and properties)."""
        self._actor_parents.clear()
        if self._actors:
            for actor in list(self._actors):
                with contextlib.suppress(KeyError):
                    self.remove_actor(actor, reset_camera=False, render=False)
            self.Modified()

    def clear(self) -> None:
        """Remove all actors and properties.

        See Also
        --------
        :ref:`clear_example`

        """
        self.clear_actors()
        if self._charts is not None:
            self._charts.deep_clean()
        self.remove_all_lights()
        self.RemoveAllViewProps()
        self.Modified()

        self._scalar_bar_slots = set(range(MAX_N_COLOR_BARS))
        self._scalar_bar_slot_lookup = {}

    def set_focus(self, point: VectorLikeFloat, *, render: bool = True) -> None:
        """Set focus to a point.

        Parameters
        ----------
        point : VectorLikeFloat
            Cartesian point to focus on in the form of ``[x, y, z]``.

        render : bool, default: True
            If the render window is being shown, trigger a render
            after setting the focus.

            .. versionadded:: 0.50

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh, show_edges=True)
        >>> _ = pl.add_point_labels([mesh.points[1]], ['Focus'])
        >>> _ = pl.camera  # this initializes the camera
        >>> pl.set_focus(mesh.points[1])
        >>> pl.show()

        """
        if isinstance(point, np.ndarray) and point.ndim != 1:
            point = point.ravel()
        self.camera.focal_point = scale_point(self.camera, point, invert=False)
        self.camera_set = True
        self.Modified()
        if render:
            self._plotter.render()

    def set_position(
        self, point: VectorLikeFloat, *, reset: bool = False, render: bool = True
    ) -> None:
        """Set camera position to a point.

        Parameters
        ----------
        point : VectorLikeFloat
            Cartesian point to focus on in the form of ``[x, y, z]``.

        reset : bool, default: False
            Whether to reset the camera after setting the camera
            position.

        render : bool, default: True
            If the render window is being shown, trigger a render
            after setting the position.

        Examples
        --------
        Move the camera far away to ``[7, 7, 7]``.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh, show_edges=True)
        >>> pl.set_position([7, 7, 7])
        >>> pl.show()

        """
        if isinstance(point, np.ndarray) and point.ndim != 1:
            point = point.ravel()
        self.camera.position = scale_point(self.camera, point, invert=False)
        if reset:
            self.reset_camera(render=render)
        self.camera_set = True
        self.Modified()

    def set_viewup(
        self, vector: VectorLikeFloat, *, reset: bool = True, render: bool = True
    ) -> None:
        """Set camera ``viewup`` vector.

        Parameters
        ----------
        vector : VectorLikeFloat
            New camera ``viewup`` vector.

        reset : bool, default: True
            Whether to reset the camera after setting the camera
            position.

        render : bool, default: True
            If the render window is being shown, trigger a render
            after setting the ``viewup``.

        Examples
        --------
        Look from the top down by setting view up to ``[0, 1, 0]``.
        Notice how the y-axis appears vertical.

        >>> from pyvista import demos
        >>> pl = demos.orientation_plotter()
        >>> pl.set_viewup([0, 1, 0])
        >>> pl.show()

        """
        if isinstance(vector, np.ndarray) and vector.ndim != 1:
            vector = vector.ravel()

        self.camera.up = vector
        if reset:
            self.reset_camera(render=render)

        self.camera_set = True
        self.Modified()

    def enable_parallel_projection(self) -> None:
        """Enable parallel projection.

        The camera will have a parallel projection. Parallel projection is
        often useful when viewing images or 2D datasets.

        See Also
        --------
        pyvista.Plotter.enable_2d_style

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import demos
        >>> pl = pv.demos.orientation_plotter()
        >>> pl.enable_parallel_projection()
        >>> pl.show()

        """
        # Fix the 'reset camera' effect produced by the VTK when parallel
        # projection is enabled.
        angle = np.radians(self.camera.view_angle)
        self.camera.parallel_scale = self.camera.distance * np.sin(0.5 * angle)

        self.camera.enable_parallel_projection()
        self.Modified()

    def disable_parallel_projection(self) -> None:
        """Reset the camera to use perspective projection.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import demos
        >>> pl = pv.demos.orientation_plotter()
        >>> pl.disable_parallel_projection()
        >>> pl.show()

        """
        # Fix the 'reset camera' effect produced by the VTK when parallel
        # projection is disabled.
        focus = self.camera.focal_point
        angle = np.radians(self.camera.view_angle)
        distance = self.camera.parallel_scale / np.sin(0.5 * angle)
        direction = self.camera.direction
        x = focus[0] - distance * direction[0]
        y = focus[1] - distance * direction[1]
        z = focus[2] - distance * direction[2]
        self.camera.position = (x, y, z)
        self.ResetCameraClippingRange()

        self.camera.disable_parallel_projection()
        self.Modified()

    @property
    def parallel_projection(self) -> bool:  # numpydoc ignore=RT01
        """Return parallel projection state of active render window.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.parallel_projection = False
        >>> pl.parallel_projection
        False

        """
        return self.camera.parallel_projection

    @parallel_projection.setter
    def parallel_projection(self, state: bool) -> None:
        self.camera.parallel_projection = state
        self.Modified()

    @property
    def parallel_scale(self) -> float:  # numpydoc ignore=RT01
        """Return parallel scale of active render window.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.parallel_scale = 2

        """
        return self.camera.parallel_scale

    @parallel_scale.setter
    def parallel_scale(self, value: float) -> None:
        self.camera.parallel_scale = value
        self.Modified()

    def _link_actor(self, child: _vtk.vtkProp, parent: _vtk.vtkProp | str) -> None:
        """Register a generated actor with its parent or named group."""
        # Render callbacks can remove either actor before the plotting method returns.
        if not self.HasViewProp(child):
            return
        if not isinstance(parent, str) and not self.HasViewProp(parent):
            self.remove_actor(child, reset_camera=False, render=False)
            return
        self._actor_parents[child] = parent

    def remove_actor(
        self,
        actor: str | _vtk.vtkProp | Sequence[str | _vtk.vtkProp] | None,
        *,
        reset_camera: bool | None = False,
        render: bool = True,
    ) -> bool:
        """Remove an actor from the Renderer.

        Parameters
        ----------
        actor : str | :vtk:`vtkProp` | sequence
            If the type is ``str``, removes the previously added actor
            with the given name. If the type is :vtk:`vtkProp`,
            removes the actor if it's previously added to the
            Renderer. If a sequence, removes iteratively each actor.

        reset_camera : bool, optional
            Resets camera so all actors can be seen.

        render : bool, optional
            Render upon actor removal. Set this to ``False`` to stop
            the render window from rendering when an actor is removed.

        Returns
        -------
        bool
            ``True`` when actor removed. ``False`` when actor has not
            been removed.

        Examples
        --------
        Add two meshes to a plotter and then remove the sphere actor.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> pl = pv.Plotter()
        >>> cube_actor = pl.add_mesh(pv.Cube(), show_edges=True)
        >>> sphere_actor = pl.add_mesh(pv.Sphere(), show_edges=True)
        >>> _ = pl.remove_actor(cube_actor)
        >>> pl.show()

        """
        if isinstance(actor, str):
            name = actor
            prop = self.actors.get(name)
            group = [child for child, parent in self._actor_parents.items() if parent == name]
            if group:
                self.remove_actor(group, reset_camera=reset_camera, render=render)
            if prop is None:
                return bool(group)
        elif isinstance(actor, Iterable):
            success = False
            for entry in actor:
                rv = self.remove_actor(entry, reset_camera=reset_camera, render=render)
                if rv or success:
                    success = True
            return success
        elif actor is None:
            return False
        else:
            prop = actor

        if self._actor_parents:
            # User-provided props can be unhashable or define their own equality.
            if any(child is prop for child in self._actor_parents):
                del self._actor_parents[prop]
            children = [child for child, parent in self._actor_parents.items() if parent is prop]
            if children:
                self.remove_actor(children, reset_camera=reset_camera, render=render)

        # remove any labels associated with the actor
        self._labels.pop(prop.GetAddressAsString(''), None)

        # ensure any scalar bars associated with this actor are removed
        if self.parent is not None:
            with contextlib.suppress(AttributeError, ReferenceError):
                self.parent.scalar_bars._remove_mapper_from_plotter(prop)
        self.RemoveActor(prop)
        self.update_bounds_axes()
        if reset_camera or (not self.camera_set and reset_camera is None):
            self.reset_camera(render=render)
        elif render:
            self._plotter.render()

        self.Modified()
        return True

    def set_scale(
        self,
        xscale: float | None = None,
        yscale: float | None = None,
        zscale: float | None = None,
        *,
        reset_camera: bool = True,
        render: bool = True,
    ) -> None:
        """Scale all the actors in the scene.

        Scaling in performed independently on the X, Y, and z-axis.
        A scale of zero is illegal and will be replaced with one.

        .. warning::
            Setting the scale on the renderer is a convenience method to
            individually scale each of the actors in the scene. If a scale
            was set on an actor previously, it will be reset to the scale
            of this Renderer.

        Parameters
        ----------
        xscale : float, optional
            Scaling in the x direction. Default is ``None``, which
            does not change existing scaling.

        yscale : float, optional
            Scaling in the y direction. Default is ``None``, which
            does not change existing scaling.

        zscale : float, optional
            Scaling in the z direction. Default is ``None``, which
            does not change existing scaling.

        reset_camera : bool, default: True
            Resets camera so all actors can be seen.

        render : bool, default: True
            If the render window is being shown, trigger a render
            after setting the scale.

        Examples
        --------
        Set the scale in the z direction to be 2 times that of
        nominal. Leave the other axes unscaled.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.set_scale(zscale=2)
        >>> _ = pl.add_mesh(pv.Sphere())  # perfect sphere
        >>> pl.show()

        """
        if xscale is None:
            xscale = self.scale[0]
        if yscale is None:
            yscale = self.scale[1]
        if zscale is None:
            zscale = self.scale[2]
        self.scale = [xscale, yscale, zscale]

        # Reset all actors to match this scale
        for actor in self.actors.values():
            if isinstance(actor, _vtk.vtkAxisActor2D) and hasattr(actor, '_unscaled_points'):
                self._place_ruler(actor)
            elif hasattr(actor, 'SetScale'):
                actor.SetScale(self.scale)

        self._plotter.render()
        if reset_camera:
            self.update_bounds_axes()
            self.reset_camera(render=render)
        self.Modified()

    def get_default_cam_pos(self, *, negative: bool = False) -> list[tuple[float, float, float]]:
        """Return the default focal points and ``viewup``.

        Uses ResetCamera to make a useful view.

        .. versionchanged:: 0.50
            Every element is a tuple of floats.

        Parameters
        ----------
        negative : bool, default: False
            View from the opposite direction.

        Returns
        -------
        list[tuple[float, float, float]]
            List of camera position:

            * Position
            * Focal point
            * View up

        """
        focal_pt = self.center
        if any(np.isnan(focal_pt)):
            focal_pt = (0.0, 0.0, 0.0)
        position = np.array(self._theme.camera.position).astype(float)
        if negative:
            position *= -1
        position = position / np.array(self.scale).astype(float)
        return [
            _validation.validate_array3(vector, dtype_out=float, to_tuple=True)
            for vector in (position + np.array(focal_pt), focal_pt, self._theme.camera.viewup)
        ]

    def update_bounds_axes(self) -> None:
        """Update the bounds axes of the render window."""
        if self._box_object is not None and self.bounding_box_actor is not None:
            if not np.allclose(self._box_object.bounds, self._unscaled_bounds()):
                color = self.bounding_box_actor.GetProperty().GetColor()
                self.remove_bounding_box()
                self.add_bounding_box(color=color)
                self.remove_floors(clear_kwargs=False)
                for floor_kwargs in self._floor_kwargs:
                    floor_kwargs['store_floor_kwargs'] = False
                    self.add_floor(**floor_kwargs)
        if self.cube_axes_actor is not None:
            if self._cube_axes_follow_scene:
                # Ignore the axes actor itself, or its padding compounds on every update
                self.cube_axes_actor.update_bounds(
                    self.compute_bounds(ignore_actors=[self.cube_axes_actor])
                )
            if not np.allclose(self.scale, [1.0, 1.0, 1.0]):
                # 3D text is not placed correctly when the renderer is scaled
                self.cube_axes_actor._disable_3d_text()
            self.Modified()

    def reset_camera(self, *, render: bool = True, bounds: VectorLikeFloat | None = None) -> None:
        """Reset the camera of the active render window.

        The camera slides along the vector defined from camera
        position to focal point until all of the actors can be seen.

        Parameters
        ----------
        render : bool, default: True
            Trigger a render after resetting the camera.

        bounds : VectorLikeFloat, optional
            Automatically set up the camera based on a specified bounding box
            ``(x_min, x_max, y_min, y_max, z_min, z_max)``.

        Examples
        --------
        Add a mesh and place the camera position too close to the
        mesh. Then reset the camera and show the mesh.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(pv.Sphere(), show_edges=True)
        >>> pl.set_position((0, 0.1, 0.1))
        >>> pl.reset_camera()
        >>> pl.show()

        """
        if bounds is not None:
            self.ResetCamera(*bounds)
        else:
            self.ResetCamera()

        self.reset_camera_clipping_range()

        if render:
            self._plotter.render()
        self.Modified()

    def isometric_view(self) -> None:
        """Reset the camera to a default isometric view.

        DEPRECATED: Please use ``view_isometric``.

        """
        self.view_isometric()

    def view_isometric(
        self,
        *,
        negative: bool = False,
        render: bool = True,
        bounds: VectorLikeFloat | None = None,
    ) -> None:
        """Reset the camera to a default isometric view.

        The view will show all the actors in the scene.

        Parameters
        ----------
        negative : bool, default: False
            View from the other isometric direction.

        render : bool, default: True
            If the render window is being shown, trigger a render
            after setting the camera position.

        bounds : VectorLikeFloat, optional
            Automatically set up the camera based on a specified bounding box
            ``(x_min, x_max, y_min, y_max, z_min, z_max)``.

        Examples
        --------
        Isometric view.

        >>> from pyvista import demos
        >>> pl = demos.orientation_plotter()
        >>> pl.view_isometric()
        >>> pl.show()

        Negative isometric view.

        >>> from pyvista import demos
        >>> pl = demos.orientation_plotter()
        >>> pl.view_isometric(negative=True)
        >>> pl.show()

        """
        position = self.get_default_cam_pos(negative=negative)
        self.camera_position = CameraPosition(*position)
        self.camera_set = negative
        self.reset_camera(render=render, bounds=bounds)

    def view_vector(
        self,
        vector: VectorLikeFloat,
        viewup: VectorLikeFloat | None = None,
        *,
        render: bool = True,
        bounds: VectorLikeFloat | None = None,
    ) -> None:
        """View the scene from the direction of the given vector.

        The camera is placed along ``vector`` from the center of the scene
        and looks back toward it, so it looks in the direction opposite to
        ``vector``.

        Parameters
        ----------
        vector : VectorLikeFloat
            Vector pointing from the focal point to the camera position.

        viewup : VectorLikeFloat, optional
            Sequence describing the view up of the camera.

        render : bool, default: True
            If the render window is being shown, trigger a render
            after setting the camera position.

        bounds : VectorLikeFloat, optional
            Automatically set up the camera based on a specified bounding box
            ``(x_min, x_max, y_min, y_max, z_min, z_max)``.

        Examples
        --------
        View a sphere from the positive x-axis. The camera looks in the
        negative x direction.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Sphere())
        >>> pl.view_vector([1, 0, 0])
        >>> pl.camera.direction
        (-1.0, 0.0, 0.0)

        View a built-in mesh from the ``(1, 1, 1)`` direction. The camera is
        placed along this vector and looks back toward the center of the mesh,
        so the positive x, y, and z axes all point toward the viewer.

        >>> from pyvista import examples
        >>> airplane = examples.load_airplane()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(airplane)
        >>> pl.view_vector([1, 1, 1])
        >>> pl.show_axes()
        >>> pl.show()

        """
        focal_pt = self.center
        if viewup is None:
            viewup = self._theme.camera.viewup
        cpos = CameraPosition(vector + np.array(focal_pt), focal_pt, viewup)
        self.camera_position = cpos
        self.reset_camera(render=render, bounds=bounds)

    def view_xy(
        self,
        *,
        negative: bool = False,
        render: bool = True,
        bounds: VectorLikeFloat | None = None,
    ) -> None:
        """View the XY plane.

        Parameters
        ----------
        negative : bool, default: False
            View from the opposite direction.

        render : bool, default: True
            If the render window is being shown, trigger a render
            after setting the camera position.

        bounds : VectorLikeFloat, optional
            Automatically set up the camera based on a specified bounding box
            ``(x_min, x_max, y_min, y_max, z_min, z_max)``.

        Examples
        --------
        View the XY plane of a built-in mesh example.

        >>> from pyvista import examples
        >>> import pyvista as pv
        >>> airplane = examples.load_airplane()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(airplane)
        >>> pl.view_xy()
        >>> pl.show()

        """
        self.view_vector(*view_vectors('xy', negative=negative), render=render, bounds=bounds)

    def view_yx(
        self,
        *,
        negative: bool = False,
        render: bool = True,
        bounds: VectorLikeFloat | None = None,
    ) -> None:
        """View the YX plane.

        Parameters
        ----------
        negative : bool, default: False
            View from the opposite direction.

        render : bool, default: True
            If the render window is being shown, trigger a render
            after setting the camera position.

        bounds : VectorLikeFloat, optional
            Automatically set up the camera based on a specified bounding box
            ``(x_min, x_max, y_min, y_max, z_min, z_max)``.

        Examples
        --------
        View the YX plane of a built-in mesh example.

        >>> from pyvista import examples
        >>> import pyvista as pv
        >>> airplane = examples.load_airplane()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(airplane)
        >>> pl.view_yx()
        >>> pl.show()

        """
        self.view_vector(*view_vectors('yx', negative=negative), render=render, bounds=bounds)

    def view_xz(
        self,
        *,
        negative: bool = False,
        render: bool = True,
        bounds: VectorLikeFloat | None = None,
    ) -> None:
        """View the XZ plane.

        Parameters
        ----------
        negative : bool, default: False
            View from the opposite direction.

        render : bool, default: True
            If the render window is being shown, trigger a render
            after setting the camera position.

        bounds : VectorLikeFloat, optional
            Automatically set up the camera based on a specified bounding box
            ``(x_min, x_max, y_min, y_max, z_min, z_max)``.

        Examples
        --------
        View the XZ plane of a built-in mesh example.

        >>> from pyvista import examples
        >>> import pyvista as pv
        >>> airplane = examples.load_airplane()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(airplane)
        >>> pl.view_xz()
        >>> pl.show()

        """
        self.view_vector(*view_vectors('xz', negative=negative), render=render, bounds=bounds)

    def view_zx(
        self,
        *,
        negative: bool = False,
        render: bool = True,
        bounds: VectorLikeFloat | None = None,
    ) -> None:
        """View the ZX plane.

        Parameters
        ----------
        negative : bool, default: False
            View from the opposite direction.

        render : bool, default: True
            If the render window is being shown, trigger a render
            after setting the camera position.

        bounds : VectorLikeFloat, optional
            Automatically set up the camera based on a specified bounding box
            ``(x_min, x_max, y_min, y_max, z_min, z_max)``.

        Examples
        --------
        View the ZX plane of a built-in mesh example.

        >>> from pyvista import examples
        >>> import pyvista as pv
        >>> airplane = examples.load_airplane()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(airplane)
        >>> pl.view_zx()
        >>> pl.show()

        """
        self.view_vector(*view_vectors('zx', negative=negative), render=render, bounds=bounds)

    def view_yz(
        self,
        *,
        negative: bool = False,
        render: bool = True,
        bounds: VectorLikeFloat | None = None,
    ) -> None:
        """View the YZ plane.

        Parameters
        ----------
        negative : bool, default: False
            View from the opposite direction.

        render : bool, default: True
            If the render window is being shown, trigger a render
            after setting the camera position.

        bounds : VectorLikeFloat, optional
            Automatically set up the camera based on a specified bounding box
            ``(x_min, x_max, y_min, y_max, z_min, z_max)``.

        Examples
        --------
        View the YZ plane of a built-in mesh example.

        >>> from pyvista import examples
        >>> import pyvista as pv
        >>> airplane = examples.load_airplane()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(airplane)
        >>> pl.view_yz()
        >>> pl.show()

        """
        self.view_vector(*view_vectors('yz', negative=negative), render=render, bounds=bounds)

    def view_zy(
        self,
        *,
        negative: bool = False,
        render: bool = True,
        bounds: VectorLikeFloat | None = None,
    ) -> None:
        """View the ZY plane.

        Parameters
        ----------
        negative : bool, default: False
            View from the opposite direction.

        render : bool, default: True
            If the render window is being shown, trigger a render
            after setting the camera position.

        bounds : VectorLikeFloat, optional
            Automatically set up the camera based on a specified bounding box
            ``(x_min, x_max, y_min, y_max, z_min, z_max)``.

        Examples
        --------
        View the ZY plane of a built-in mesh example.

        >>> from pyvista import examples
        >>> import pyvista as pv
        >>> airplane = examples.load_airplane()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(airplane)
        >>> pl.view_zy()
        >>> pl.show()

        """
        self.view_vector(*view_vectors('zy', negative=negative), render=render, bounds=bounds)

    def disable(self) -> None:
        """Disable this renderer's camera from being interactive."""
        self.SetInteractive(0)

    def enable(self) -> None:
        """Enable this renderer's camera to be interactive."""
        self.SetInteractive(1)

    def add_blurring(self) -> None:
        """Add blurring.

        This can be added several times to increase the degree of blurring.

        Examples
        --------
        Add two blurring passes to the plotter and show it.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Sphere(), show_edges=True)
        >>> pl.add_blurring()
        >>> pl.add_blurring()
        >>> pl.show()

        """
        self._render_passes.add_blur_pass()

    def remove_blurring(self) -> None:
        """Remove a single blurring pass.

        You will need to run this multiple times to remove all blurring passes.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Sphere())
        >>> pl.add_blurring()
        >>> pl.remove_blurring()
        >>> pl.show()

        """
        self._render_passes.remove_blur_pass()

    def enable_depth_of_field(self, *, automatic_focal_distance: bool = True) -> None:
        """Enable depth of field plotting.

        Parameters
        ----------
        automatic_focal_distance : bool, default: True
            Use automatic focal distance calculation. When enabled, the center
            of the viewport will always be in focus regardless of where the
            focal point is.

        Examples
        --------
        Create five spheres and demonstrate the effect of depth of field.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> pl = pv.Plotter(lighting='three lights')
        >>> pl.background_color = 'w'
        >>> for i in range(5):
        ...     mesh = pv.Sphere(center=(-i * 4, 0, 0))
        ...     color = [0, 255 - i * 20, 30 + i * 50]
        ...     _ = pl.add_mesh(
        ...         mesh,
        ...         show_edges=False,
        ...         pbr=True,
        ...         metallic=1.0,
        ...         color=color,
        ...     )
        >>> pl.camera.zoom(1.8)
        >>> pl.camera_position = pv.CameraPosition(
        ...     position=(4.74, 0.959, 0.525),
        ...     focal_point=(0.363, 0.3116, 0.132),
        ...     viewup=(-0.088, -0.0075, 0.996),
        ... )
        >>> pl.enable_depth_of_field()
        >>> pl.show()

        """
        self._render_passes.enable_depth_of_field_pass(
            automatic_focal_distance=automatic_focal_distance
        )

    def disable_depth_of_field(self) -> None:
        """Disable depth of field plotting.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter(lighting='three lights')
        >>> pl.enable_depth_of_field()
        >>> pl.disable_depth_of_field()

        """
        self._render_passes.disable_depth_of_field_pass()

    def enable_eye_dome_lighting(self) -> None:
        """Enable eye dome lighting (EDL).

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.enable_eye_dome_lighting()

        """
        self._render_passes.enable_edl_pass()

    def disable_eye_dome_lighting(self) -> None:
        """Disable eye dome lighting (EDL).

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.disable_eye_dome_lighting()

        """
        self._render_passes.disable_edl_pass()

    def enable_shadows(self) -> None:
        """Enable shadows.

        Examples
        --------
        First, plot without shadows enabled (default)

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> pl = pv.Plotter(lighting='none', window_size=(1000, 1000))
        >>> light = pv.Light()
        >>> light.set_direction_angle(20, -20)
        >>> pl.add_light(light)
        >>> _ = pl.add_mesh(mesh, color='white', smooth_shading=True)
        >>> _ = pl.add_mesh(pv.Box((-1.2, -1, -1, 1, -1, 1)))
        >>> pl.show()

        Now, enable shadows.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> pl = pv.Plotter(lighting='none', window_size=(1000, 1000))
        >>> light = pv.Light()
        >>> light.set_direction_angle(20, -20)
        >>> pl.add_light(light)
        >>> _ = pl.add_mesh(mesh, color='white', smooth_shading=True)
        >>> _ = pl.add_mesh(pv.Box((-1.2, -1, -1, 1, -1, 1)))
        >>> pl.enable_shadows()
        >>> pl.show()

        """
        self._render_passes.enable_shadow_pass()

    def disable_shadows(self) -> None:
        """Disable shadows.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.disable_shadows()

        """
        self._render_passes.disable_shadow_pass()

    def enable_ssao(
        self,
        *,
        radius: float = 0.5,
        bias: float = 0.005,
        kernel_size: int = 256,
        blur: bool = True,
    ) -> None:
        """Enable surface space ambient occlusion (SSAO).

        SSAO can approximate shadows more efficiently than ray-tracing
        and produce similar results. Use this when you wish to plot the
        occlusion effect that nearby meshes have on each other by blocking
        nearby light sources.

        See `Kitware: Screen-Space Ambient Occlusion
        <https://www.kitware.com/ssao/>`_ for more details

        Parameters
        ----------
        radius : float, default: 0.5
            Neighbor pixels considered when computing the occlusion.

        bias : float, default: 0.005
            Tolerance factor used when comparing pixel depth.

        kernel_size : int, default: 256
            Number of samples used. This controls the quality where a higher
            number increases the quality at the expense of computation time.

        blur : bool, default: True
            Controls if occlusion buffer should be blurred before combining it
            with the color buffer.

        Examples
        --------
        Generate a :class:`pyvista.UnstructuredGrid` with many tetrahedrons
        nearby each other and plot it without SSAO.

        >>> import pyvista as pv
        >>> ugrid = pv.ImageData(dimensions=(3, 2, 2)).to_tetrahedra(12)
        >>> exploded = ugrid.explode()
        >>> exploded.plot()

        Enable SSAO with the default parameters.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(exploded)
        >>> pl.enable_ssao()
        >>> pl.show()

        """
        self._render_passes.enable_ssao_pass(
            radius=radius, bias=bias, kernel_size=kernel_size, blur=blur
        )

    def disable_ssao(self) -> None:
        """Disable surface space ambient occlusion (SSAO)."""
        self._render_passes.disable_ssao_pass()

    def get_pick_position(self) -> tuple[int, int, int, int]:
        """Get the pick position/area as ``x0, y0, x1, y1``.

        Returns
        -------
        tuple[int, int, int, int]
            Pick position as ``x0, y0, x1, y1``.

        """
        x0 = int(self.GetPickX1())
        x1 = int(self.GetPickX2())
        y0 = int(self.GetPickY1())
        y1 = int(self.GetPickY2())
        return x0, y0, x1, y1

    def set_background(
        self,
        color: ColorLike | None,
        *,
        top: ColorLike | None = None,
        right: ColorLike | None = None,
        side: ColorLike | None = None,
        corner: ColorLike | None = None,
    ) -> None:
        """Set the background color of this renderer.

        Parameters
        ----------
        color : ColorLike, optional
            Either a string, rgb list, or hex color string. Defaults
            to theme default. For example:

            * ``color='white'``
            * ``color='w'``
            * ``color=[1.0, 1.0, 1.0]``
            * ``color='#FFFFFF'``

        top : ColorLike, optional
            If given, this will enable a gradient background where the
            ``color`` argument is at the bottom and the color given in
            ``top`` will be the color at the top of the renderer.

        right : ColorLike, optional
            If given, this will enable a gradient background where the
            ``color`` argument is at the left and the color given in
            ``right`` will be the color at the right of the renderer.

        side : ColorLike, optional
            If given, this will enable a gradient background where the
            ``color`` argument is at the center and the color given in
            ``side`` will be the color at the side of the renderer.

        corner : ColorLike, optional
            If given, this will enable a gradient background where the
            ``color`` argument is at the center and the color given in
            ``corner`` will be the color at the corner of the renderer.

        Examples
        --------
        Set the background color to black with a gradient to white at
        the top of the plot.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(pv.Cone())
        >>> pl.set_background('black', top='white')
        >>> pl.show()

        """
        self.SetBackground(Color(color, default_color=self._theme.background).float_rgb)
        if not (
            (top is right is side is corner is None)
            or (top is not None and right is side is corner is None)
            or (right is not None and top is side is corner is None)
            or (side is not None and top is right is corner is None)
            or (corner is not None and top is right is side is None)
        ):  # pragma: no cover
            msg = 'You can only set one argument in top, right, side, corner.'
            raise ValueError(msg)
        if top is not None:
            self.SetGradientBackground(True)
            self.SetBackground2(Color(top).float_rgb)
        elif right is not None:  # pragma: no cover
            self.SetGradientBackground(True)
            self.SetGradientMode(_vtk.vtkViewport.GradientModes.VTK_GRADIENT_HORIZONTAL)
            self.SetBackground2(Color(right).float_rgb)
        elif side is not None:  # pragma: no cover
            self.SetGradientBackground(True)
            self.SetGradientMode(
                _vtk.vtkViewport.GradientModes.VTK_GRADIENT_RADIAL_VIEWPORT_FARTHEST_SIDE,
            )
            self.SetBackground2(Color(side).float_rgb)
        elif corner is not None:  # pragma: no cover
            self.SetGradientBackground(True)
            self.SetGradientMode(
                _vtk.vtkViewport.GradientModes.VTK_GRADIENT_RADIAL_VIEWPORT_FARTHEST_CORNER,
            )
            self.SetBackground2(Color(corner).float_rgb)
        else:
            self.SetGradientBackground(False)
        self.Modified()

    def set_environment_texture(
        self,
        texture: Texture,
        *,
        is_srgb: bool = False,
        resample: bool | float | None = None,
        rotation: RotationLike | None = None,
        show_background: bool = True,
    ) -> None:
        """Set the environment texture used for image based lighting.

        This texture is supposed to represent the scene background. If
        it is not a cubemap, the texture is supposed to represent an
        equirectangular projection. If used with raytracing backends,
        the texture must be an equirectangular projection and must be
        constructed with a valid :vtk:`vtkImageData`.

        Parameters
        ----------
        texture : pyvista.Texture
            Texture.

        is_srgb : bool, default: False
            If the texture is in sRGB color space, set the color flag on the
            texture or set this parameter to ``True``. Textures are assumed
            to be in linear color space by default.

        resample : bool | float, optional
            Resample the environment texture. Set this to a float to set the
            sampling rate explicitly or set to ``True`` to down-sample the
            texture to 1/16 of its original resolution. By default, the
            theme value for ``resample_environment_texture`` is used, which
            is ``False`` for the standard theme.

            Down-sampling the texture can substantially improve performance for
            some environments, for example, headless setups or if GPU support is limited.

            .. note::

                This will resample the texture used for image-based lighting only,
                for example, the texture used for rendering reflective surfaces. It
                does `not` resample the background texture.

            .. versionadded:: 0.45

            .. versionchanged:: 0.48

                Resampling now uses linear interpolation with anti-aliasing
                instead of nearest-neighbor, which gives smoother results for
                continuous environment textures.

            .. versionchanged:: 0.49

                The image-based lighting textures are down-sampled at the same
                rate: the specular prefilter integrates fewer samples per texel,
                and for cube map textures the diffuse irradiance map shrinks as
                well. Both are clamped between a floor and their default size, so
                a very low rate stops making them cheaper. Only a single rate is
                accepted; a sequence of per-axis rates raises ``ValueError``.

        rotation : RotationLike, optional
            Rotation to apply to the environment texture for image-based
            lighting and the background texture. Accepts any 3x3
            :class:`numpy.ndarray`, :vtk:`vtkMatrix3x3`, or SciPy ``Rotation``.
            Requires VTK >= 9.6.

            .. versionadded:: 0.48

        show_background : bool, default: True
            Whether to also show the environment texture as the renderer
            background. Set this to ``False`` to keep image-based lighting
            enabled while using a solid or gradient background instead.

            .. versionadded:: 0.48

        Examples
        --------
        Add a skybox cubemap as an environment texture and show that the
        lighting from the texture is mapped on to a sphere dataset. Note how
        even when disabling the default ``'light kit'``, the scene lighting will still
        be mapped onto the actor.

        >>> from pyvista import examples
        >>> import pyvista as pv
        >>> pl = pv.Plotter(lighting=None)
        >>> cubemap = examples.download_sky_box_cube_map()
        >>> _ = pl.add_mesh(pv.Sphere(), pbr=True, metallic=0.9, roughness=0.4)
        >>> pl.set_environment_texture(cubemap)
        >>> pl.camera_position = 'xy'
        >>> pl.show()

        """
        # cube_map textures cannot use spherical harmonics
        if texture.cube_map:
            self.AutomaticLightCreationOff()
            self.UseSphericalHarmonicsOff()

        self.UseImageBasedLightingOn()

        if resample is None:
            resample = self._theme.resample_environment_texture

        default_size = _vtk.vtkPBRIrradianceTexture().GetIrradianceSize()
        default_samples = _vtk.vtkPBRPrefilterTexture().GetPrefilterMaxSamples()
        default_lut = _vtk.vtkPBRLUTTexture()
        default_lut_size = default_lut.GetLUTSize()
        default_lut_samples = default_lut.GetLUTSamples()

        if resample:
            resample = 1 / 16 if resample is True else resample

            resample = _validation.validate_number(resample, must_be_finite=True, name='resample')

            # Convolving the diffuse irradiance map dominates image-based lighting
            # for cube maps, so scale it with the texture.
            irradiance_size = _scale_ibl(default_size, _MIN_IRRADIANCE_SIZE, resample)

            # The prefilter's resolution follows the texture, its sample count does not.
            prefilter_samples = _scale_ibl(default_samples, _MIN_PREFILTER_SAMPLES, resample)

            lut_size = _scale_ibl(default_lut_size, _MIN_LUT_SIZE, resample)
            lut_samples = _scale_ibl(default_lut_samples, _MIN_LUT_SAMPLES, resample)

            # Copy the texture
            # TODO: use Texture.copy() once support for cubemaps is added, see https://github.com/pyvista/pyvista/issues/7300
            texture_copy = pv.Texture()
            texture_copy.cube_map = texture.cube_map
            texture_copy.mipmap = texture.mipmap
            texture_copy.interpolate = texture.interpolate
            texture_copy.color_mode = texture.color_mode

            # Resample the texture's images
            for i in range(6 if texture_copy.cube_map else 1):
                old_image = pv.wrap(texture.GetInputDataObject(i, 0))
                new_image = old_image.resample(resample, 'linear', anti_aliasing=True)
                texture_copy.SetInputDataObject(i, new_image)
            self.SetEnvironmentTexture(texture_copy, is_srgb)
        else:
            irradiance_size = default_size
            prefilter_samples = default_samples
            lut_size = default_lut_size
            lut_samples = default_lut_samples
            self.SetEnvironmentTexture(texture, is_srgb)

        # VTK convolves the irradiance map only when spherical harmonics are off,
        # which is the cube map case handled above.
        if texture.cube_map:
            self.GetEnvMapIrradiance().SetIrradianceSize(irradiance_size)
        self.GetEnvMapPrefiltered().SetPrefilterMaxSamples(prefilter_samples)
        lookup_table = self.GetEnvMapLookupTable()
        lookup_table.SetLUTSize(lut_size)
        lookup_table.SetLUTSamples(lut_samples)

        if rotation is not None:
            if vtk_version_info < (9, 6):  # pragma: no cover
                msg = '`rotation` requires VTK >= 9.6. Try installing VTK v9.6.0 or newer.'
                raise VTKVersionError(msg)
            rotation_matrix = _validation.validate_rotation(
                rotation,
                must_have_handedness='right',
                name='rotation',
            )
            self.SetEnvironmentRotationMatrix(pv.vtkmatrix_from_array(rotation_matrix))

        self.SetBackgroundTexture(texture if show_background else None)  # type: ignore[arg-type]
        self.Modified()

    def remove_environment_texture(self) -> None:
        """Remove the environment texture.

        Examples
        --------
        >>> from pyvista import examples
        >>> import pyvista as pv
        >>> pl = pv.Plotter(lighting=None)
        >>> cubemap = examples.download_sky_box_cube_map()
        >>> _ = pl.add_mesh(pv.Sphere(), pbr=True, metallic=0.9, roughness=0.4)
        >>> pl.set_environment_texture(cubemap)
        >>> pl.remove_environment_texture()
        >>> pl.camera_position = 'xy'
        >>> pl.show()

        """
        self.UseImageBasedLightingOff()
        self.SetEnvironmentTexture(None)
        self.SetBackgroundTexture(None)  # type: ignore[arg-type]
        self.Modified()

    def close(self) -> None:
        """Close out widgets and sensitive elements."""
        self.RemoveAllObservers()
        self._remove_axes_widget()

        # Detach all props from the underlying vtkRenderer's actual scene graph.
        # Just dropping our own Python-side references (below) isn't enough: VTK's
        # own C++ reference counting keeps a prop (and everything it owns, e.g. the
        # cube axes actor's axis label arrays) alive as long as it's still attached
        # here, regardless of whether we still hold a Python attribute pointing to it.
        self.RemoveAllViewProps()
        self._actor_parents.clear()

        self._bounding_box = None
        self._box_object = None
        self._marker_actor = None
        self._border_actor = None
        self._border_actor_secondary = None
        self._border_requested_width = None
        self.cube_axes_actor = None
        self._cube_axes_follow_scene = True
        self._render_passes.close()

        if self._empty_str is not None:
            self._empty_str.SetReferenceCount(0)
            self._empty_str = None

        # Release the `_PropCollection` (and its ref to the `vtkPropCollection` held by
        # vtkRenderer) by setting it to None rather than deleting the attribute. Deleting it
        # conflicts with `_NoNewAttributesMixin`, which freezes attributes after `__init__` and
        # so prevents the attribute from ever being restored (see #8419).
        self._actors = None

        self._closed = True

    def on_plotter_render(self) -> None:
        """Notify renderer components of explicit plotter render call."""
        if self._charts is not None:
            for chart in self._charts:
                # Notify Charts that plotter.render() is called
                chart._render_event(plotter_render=True)

    def deep_clean(self, *, render: bool = False) -> None:
        """Clean the renderer of the memory.

        Parameters
        ----------
        render : bool, optional
            Render the render window after removing the bounding box
            (if applicable).

        """
        if self.cube_axes_actor is not None:
            self.cube_axes_actor = None
            self._cube_axes_follow_scene = True

        if hasattr(self, 'edl_pass'):
            del self.edl_pass
        if self._box_object is not None:
            self.remove_bounding_box(render=render)
        if self._shadow_pass is not None:
            self.disable_shadows()  # type: ignore[unreachable]
        try:
            if self._charts is not None:
                self._charts.deep_clean()
                self._charts = None
        except AttributeError:  # pragma: no cover
            pass

        self._render_passes.deep_clean()
        self.remove_floors(render=render)
        self.remove_legend(render=render)
        self.RemoveAllViewProps()
        self._actor_parents.clear()
        self._camera = None
        self._bounding_box = None
        self._marker_actor = None
        self._border_actor = None
        self._border_actor_secondary = None
        self._border_requested_width = None
        self._box_object = None
        # remove reference to parent last
        self.parent = None

    def __del__(self) -> None:
        """Delete the renderer."""
        self.deep_clean()

    def enable_hidden_line_removal(self) -> None:
        """Enable hidden line removal."""
        self.UseHiddenLineRemovalOn()

    def disable_hidden_line_removal(self) -> None:
        """Disable hidden line removal."""
        self.UseHiddenLineRemovalOff()

    @property
    def layer(self) -> int:  # numpydoc ignore=RT01
        """Return or set the current layer of this renderer."""
        return self.GetLayer()

    @layer.setter
    def layer(self, layer: int) -> None:
        self.SetLayer(layer)

    @property
    def viewport(self) -> tuple[float, float, float, float]:  # numpydoc ignore=RT01
        """The viewport of the renderer.

        The viewport describes the ``(xstart, ystart, xend, yend)`` square
        of the renderer relative to the main renderer window.

        For example, a renderer taking up the entire window will have
        a viewport of ``(0.0, 0.0, 1.0, 1.0)``, while the viewport of
        a renderer on the left-hand side of a horizontally split window
        would be ``(0.0, 0.0, 0.5, 1.0)``.

        Returns
        -------
        tuple
            ``viewport`` in the form ``(xstart, ystart, xend, yend)``.

        Examples
        --------
        Show the viewport of a renderer taking up half the render
        window.

        >>> import pyvista as pv
        >>> pl = pv.Plotter(shape=(1, 2))
        >>> _ = pl.add_mesh(pv.Sphere())
        >>> pl.renderers[0].viewport
        (0.0, 0.0, 0.5, 1.0)

        Change viewport to half size.

        >>> pl.renderers[0].viewport = (0.125, 0.25, 0.375, 0.75)
        >>> pl.show()

        """
        return self.GetViewport()

    @viewport.setter
    def viewport(self, viewport: Sequence[float]) -> None:
        self.SetViewport(viewport)

    @property
    def width(self) -> float:  # numpydoc ignore=RT01
        """Width of the renderer."""
        xmin, _, xmax, _ = self.viewport
        return self._plotter.window_size[0] * (xmax - xmin)

    @property
    def height(self) -> float:  # numpydoc ignore=RT01
        """Height of the renderer."""
        _, ymin, _, ymax = self.viewport
        return self._plotter.window_size[1] * (ymax - ymin)

    def add_legend(
        self,
        labels: Sequence[str | Sequence[Any] | dict[str, Any]]
        | dict[str, ColorLike]
        | None = None,
        *,
        bcolor: ColorLike | None = None,
        border: bool = False,
        size: Sequence[float] = (0.2, 0.2),
        name: str | None = None,
        loc: str = 'upper right',
        face: str | PolyData | None = None,
        font_family: str | None = None,
        background_opacity: float = 1.0,
    ) -> _vtk.vtkLegendBoxActor:
        """Add a legend to render window.

        Entries must be a list containing one string and color entry for each
        item.

        Parameters
        ----------
        labels : list | dict, optional
            When set to ``None``, uses existing labels as specified by

            - :func:`add_mesh <Plotter.add_mesh>`
            - :func:`add_lines <Plotter.add_lines>`
            - :func:`add_points <Plotter.add_points>`

            For dict inputs, the keys are used as labels and the values are used
            as the colors. Labels must be strings, and colors can be any
            :data:`~pyvista.typing.ColorLike`.

            For list inputs, the list must contain one entry for each item to
            be added to the legend. Each entry can contain one of the following:

            * Two strings ([label, color]), where ``label`` is the name of the
              item to add, and ``color`` is the color of the label to add.
            * Three strings ([label, color, face]) where ``label`` is the name
              of the item to add, ``color`` is the color of the label to add,
              and ``face`` is a string which defines the face (that is, ``circle``,
              ``triangle``, ``box``, etc.).
              ``face`` could be also ``"none"`` (no face shown for the entry),
              or a :class:`pyvista.PolyData`.
            * A dict with the key ``label``. Optionally you can add the
              keys ``color`` and ``face``. The values of these keys can be
              strings. For the ``face`` key, it can be also a
              :class:`pyvista.PolyData`.

        bcolor : ColorLike, default: (0.5, 0.5, 0.5)
            Background color, either a three item 0 to 1 RGB color
            list, or a matplotlib color string (for example, ``'w'`` or ``'white'``
            for a white color). If None, legend background is
            disabled.

        border : bool, default: False
            Controls if there will be a border around the legend.
            Default False.

        size : sequence[float], default: (0.2, 0.2)
            Two float sequence, each float between 0 and 1. For example
            ``(0.1, 0.1)`` would make the legend 10% the size of the
            entire figure window.

        name : str, optional
            The name for the added actor so that it can be easily
            updated. If an actor of this name already exists in the
            rendering window, it will be replaced by the new actor.

        loc : str, default: "upper right"
            Location string. One of the following:

            * ``'upper right'``
            * ``'upper left'``
            * ``'lower left'``
            * ``'lower right'``
            * ``'center left'``
            * ``'center right'``
            * ``'lower center'``
            * ``'upper center'``
            * ``'center'``

        face : str | pyvista.PolyData, optional
            Face shape of legend face. Defaults to a triangle for most meshes,
            with the exception of glyphs where the glyph is shown
            (for example, arrows).

            You may set it to one of the following:

            * None: ``"none"``
            * Line: ``"-"`` or ``"line"``
            * Triangle: ``"^"`` or ``'triangle'``
            * Circle: ``"o"`` or ``'circle'``
            * Rectangle: ``"r"`` or ``'rectangle'``
            * Custom: :class:`pyvista.PolyData`

            Passing ``"none"`` removes the legend face. A custom face can be
            created using :class:`pyvista.PolyData`. This will be rendered
            from the XY plane.

        font_family : str, optional
            Font family. Must be either ``'courier'``, ``'times'``,
            or ``'arial'``. Defaults to :attr:`pyvista.global_theme.font.family
            <pyvista.plotting.themes._Font.family>`.

        background_opacity : float, default: 1.0
            Set background opacity.

        Returns
        -------
        :vtk:`vtkLegendBoxActor`
            Actor for the legend.

        Examples
        --------
        Create a legend by labeling the meshes when using ``add_mesh``

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> sphere = pv.Sphere(center=(0, 0, 1))
        >>> cube = pv.Cube()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(sphere, color='grey', smooth_shading=True, label='Sphere')
        >>> _ = pl.add_mesh(cube, color='r', label='Cube')
        >>> _ = pl.add_legend(bcolor='w', face=None)
        >>> pl.show()

        Alternatively provide labels in the plotter as a list.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(sphere, color='grey', smooth_shading=True)
        >>> _ = pl.add_mesh(cube, color='r')
        >>> legend_entries = []
        >>> legend_entries.append(['My Mesh', 'w'])
        >>> legend_entries.append(['My Other Mesh', 'k'])
        >>> _ = pl.add_legend(legend_entries)
        >>> pl.show()

        Or use a dictionary to define them.

        >>> labels = {'Grey Stuff': 'grey', 'Red Stuff': 'red'}
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(sphere, color='grey', smooth_shading=True)
        >>> _ = pl.add_mesh(cube, color='red')
        >>> _ = pl.add_legend(labels, face='rectangle')
        >>> pl.show()

        """
        if self.legend is not None:
            self.remove_legend()
        self._legend = _vtk.vtkLegendBoxActor()

        if labels is None:
            # use existing labels
            if not self._labels:
                msg = (
                    'No labels input.\n\n'
                    'Add labels to individual items when adding them to'
                    'the plotting object with the "label=" parameter.  '
                    'or enter them as the "labels" parameter.'
                )
                raise ValueError(msg)

            self._legend.SetNumberOfEntries(len(self._labels))
            for i, (vtk_object, text, color) in enumerate(self._labels.values()):
                vtk_object_input = make_legend_face(face) if face is not None else vtk_object
                self._legend.SetEntry(i, vtk_object_input, text, list(color.float_rgb))

        else:
            self._legend.SetNumberOfEntries(len(labels))

            entries: Sequence[Any]
            if isinstance(labels, dict):
                face = 'triangle' if face is None else face
                entries = list(labels.items())
            else:
                entries = labels

            for i, args in enumerate(entries):
                face_ = None
                if isinstance(args, (list, tuple)):
                    if len(args) == 2:
                        # format labels =  [[ text1, color1], [ text2, color2], etc]
                        text, color = args
                    else:
                        # format labels =  [[ text1, color1, face1], [ text2, color2, face2], etc]
                        # Pikcing only the first 3 elements
                        text, color, face_ = args[:3]
                elif isinstance(args, dict):
                    # it is using a dict
                    text = args.pop('label')
                    color = args.pop('color', None)
                    face_ = args.pop('face', None)

                    if args:
                        warn_external(
                            f'Some of the arguments given to legend are not used.\n{args}'
                        )
                elif isinstance(args, str):
                    # Only passing label
                    text = args
                    # taking the currents (if any)
                    try:
                        face_, _, color = list(self._labels.values())[i]
                    except (AttributeError, IndexError):
                        # There are no values
                        face_ = None
                        color = None

                else:
                    msg = f'The object passed to the legend ({type(args)}) is not valid.'
                    raise TypeError(msg)

                legend_face = make_legend_face(face_ or face)
                self._legend.SetEntry(i, legend_face, str(text), list(Color(color).float_rgb))

        if loc is not None:
            if loc not in ACTOR_LOC_MAP:
                allowed = '\n'.join([f'\t * "{item}"' for item in ACTOR_LOC_MAP])
                msg = f'Invalid loc "{loc}".  Expected one of the following:\n{allowed}'
                raise ValueError(msg)
            x, y, legend_size = map_loc_to_pos(loc, size, border=0.05)
            self._legend.SetPosition(x, y)
            self._legend.SetPosition2(float(legend_size[0]), float(legend_size[1]))

        if bcolor is None:
            self._legend.SetUseBackground(False)
        else:
            self._legend.SetUseBackground(True)
            self._legend.SetBackgroundColor(Color(bcolor).float_rgb)

        self._legend.SetBorder(border)

        if font_family is None:
            font_family = self._theme.font.family

        self._legend.GetEntryTextProperty().SetFontFamily(parse_font_family(font_family))

        self._legend.SetBackgroundOpacity(background_opacity)

        self.add_actor(self._legend, reset_camera=False, name=name, pickable=False)
        return self._legend

    def remove_legend(self, *, render: bool = True) -> None:
        """Remove the legend actor.

        Parameters
        ----------
        render : bool, default: True
            Render upon actor removal. Set this to ``False`` to stop
            the render window from rendering when a the legend is removed.

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh, label='sphere')
        >>> _ = pl.add_legend()
        >>> pl.remove_legend()

        """
        if self.legend is not None:
            self.remove_actor(self.legend, reset_camera=False, render=render)
            self._legend = None

    @property
    def legend(self) -> _vtk.vtkLegendBoxActor | None:  # numpydoc ignore=RT01
        """Legend actor."""
        return self._legend

    def add_ruler(
        self,
        pointa: VectorLikeFloat,
        pointb: VectorLikeFloat,
        *,
        flip_range: bool = False,
        flip_side: bool = False,
        number_labels: int | None = None,
        snap_labels: bool = False,
        show_labels: bool = True,
        font_size_factor: float = 0.6,
        label_size_factor: float = 1.0,
        label_format: str | None = None,
        title: str = 'Distance',
        number_minor_ticks: int = 0,
        tick_length: int = 5,
        minor_tick_length: int = 3,
        show_ticks: bool = True,
        tick_label_offset: int = 2,
        label_color: ColorLike | None = None,
        tick_color: ColorLike | None = None,
        scale: float = 1.0,
    ) -> _vtk.vtkAxisActor2D:
        """Add ruler.

        The ruler is a 2D object that is not occluded by 3D objects.
        To avoid issues with perspective, it is recommended to use
        parallel projection, that is, :func:`Plotter.enable_parallel_projection`,
        and place the ruler orthogonal to the viewing direction.

        The labels are placed to the right of the ruler moving from ``pointa`` to
        ``pointb``, so two rulers pointing opposite ways carry their labels on
        opposite sides. Use ``flip_side`` to move them across, and ``flip_range``
        to flip the ``0`` location.

        Since the ruler is placed in an overlay on the viewing scene, the camera
        does not automatically reset to include the ruler in the view.

        Parameters
        ----------
        pointa : VectorLikeFloat
            Starting point for ruler.

        pointb : VectorLikeFloat
            Ending point for ruler.

        flip_range : bool, default: False
            If ``True``, the distance range goes from ``pointb`` to ``pointa``.

        flip_side : bool, default: False
            If ``True``, the labels and ticks are drawn on the other side of the
            ruler. The distances they report are unchanged.

            .. versionadded:: 0.50

        number_labels : int, optional
            Number of labels to place on the ruler, at least ``2``. If not
            supplied, the number is adjusted for "nice" values.

            .. note::
                Below VTK 9.6 the maximum is ``25``.

        snap_labels : bool, default: False
            If ``True``, the labels are placed on round values and ``number_labels``
            becomes a target rather than an exact count. The far end of the ruler
            carries a label only when a round value lands on it.

            .. note::
                Requires VTK 9.4 or newer.

            .. versionadded:: 0.50

        show_labels : bool, default: True
            Whether to show labels.

        font_size_factor : float, default: 0.6
            Factor to scale font size overall.

        label_size_factor : float, default: 1.0
            Factor to scale label size relative to title size.

        label_format : str, optional
            A ``printf`` style format for labels, for example, '%E'.

        title : str, default: "Distance"
            The title to display.

        number_minor_ticks : int, default: 0
            Number of minor ticks between major ticks.

        tick_length : int, default: 5
            Length of ticks in pixels.

        minor_tick_length : int, default: 3
            Length of minor ticks in pixels.

        show_ticks : bool, default: True
            Whether to show the ticks.

        tick_label_offset : int, default: 2
            Offset between tick and label in pixels.

        label_color : ColorLike, optional
            Either a string, rgb list, or hex color string for
            label and title colors.

        tick_color : ColorLike, optional
            Either a string, rgb list, or hex color string for
            tick line colors.

        scale : float, default: 1.0
            Scale factor for the ruler.

            .. versionadded:: 0.44.0

        Returns
        -------
        :vtk:`vtkAxisActor2D`
            Actor of the ruler.

        Examples
        --------
        >>> import pyvista as pv
        >>> cone = pv.Cone(height=2.0, radius=0.5)
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(cone)

        Measure x direction of cone and place ruler slightly below.

        >>> _ = pl.add_ruler(
        ...     pointa=[cone.bounds.x_min, cone.bounds.y_min - 0.1, 0.0],
        ...     pointb=[cone.bounds.x_max, cone.bounds.y_min - 0.1, 0.0],
        ...     title='X Distance',
        ... )

        Measure y direction of cone and place ruler slightly to left. The labels
        are placed to the right of the ruler when traveling from ``pointa`` to
        ``pointb``.

        >>> _ = pl.add_ruler(
        ...     pointa=[cone.bounds.x_min - 0.1, cone.bounds.y_max, 0.0],
        ...     pointb=[cone.bounds.x_min - 0.1, cone.bounds.y_min, 0.0],
        ...     flip_range=True,
        ...     title='Y Distance',
        ... )
        >>> pl.enable_parallel_projection()
        >>> pl.view_xy()
        >>> pl.show()

        """
        label_color = Color(label_color, default_color=self._theme.font.color)
        tick_color = Color(tick_color, default_color=self._theme.font.color)

        ruler = _vtk.vtkAxisActor2D()

        ruler.GetPositionCoordinate().SetCoordinateSystemToWorld()
        ruler.GetPosition2Coordinate().SetCoordinateSystemToWorld()
        ruler.GetPositionCoordinate().SetReferenceCoordinate(None)  # type: ignore[arg-type]
        point_a = _validation.validate_array3(pointa, dtype_out=float, name='pointa')
        point_b = _validation.validate_array3(pointb, dtype_out=float, name='pointb')
        if flip_side:
            # VTK draws to the right of the axis direction
            point_a, point_b = point_b, point_a
            flip_range = not flip_range
        ruler._unscaled_points = (point_a, point_b)  # type: ignore[attr-defined]
        self._place_ruler(ruler)

        distance = np.linalg.norm(point_a - point_b)
        if flip_range:
            ruler.SetRange(distance * scale, 0)
        else:
            ruler.SetRange(0, distance * scale)

        ruler.SetTitle(title)
        ruler.SetFontFactor(font_size_factor)
        ruler.SetLabelFactor(label_size_factor)
        if snap_labels:
            if vtk_version_info < (9, 4):  # pragma: no cover
                msg = '`snap_labels` requires VTK >= 9.4. Try installing VTK v9.4.0 or newer.'
                raise VTKVersionError(msg)
            ruler.SnapLabelsToGridOn()
        if number_labels is not None:
            # VTK clamps the label count to 25 below 9.6, silently dropping the rest
            maximum = np.inf if vtk_version_info >= (9, 6) else 25
            number_labels = _validation.validate_number(
                number_labels,
                must_be_integer=True,
                must_be_in_range=[2, maximum],
                dtype_out=int,
                name='number_labels',
            )
            ruler.SetNumberOfLabels(number_labels)
            if not snap_labels:
                ruler.AdjustLabelsOff()
        ruler.SetLabelVisibility(show_labels)
        if label_format:
            ruler.SetLabelFormat(label_format)
        ruler.GetProperty().SetColor(*tick_color.float_rgb)
        ruler.GetLabelTextProperty().SetColor(*label_color.float_rgb)
        ruler.GetTitleTextProperty().SetColor(*label_color.float_rgb)
        ruler.SetNumberOfMinorTicks(number_minor_ticks)
        ruler.SetTickVisibility(show_ticks)
        ruler.SetTickLength(tick_length)
        ruler.SetMinorTickLength(minor_tick_length)
        ruler.SetTickOffset(tick_label_offset)

        self.add_actor(ruler, reset_camera=True, pickable=False)
        return ruler

    def add_legend_scale(
        self,
        *,
        corner_offset_factor: float = 2.0,
        bottom_border_offset: int = 30,
        top_border_offset: int = 30,
        left_border_offset: int = 30,
        right_border_offset: int = 30,
        bottom_axis_visibility: bool = True,
        top_axis_visibility: bool = True,
        left_axis_visibility: bool = True,
        right_axis_visibility: bool = True,
        legend_visibility: bool = True,
        xy_label_mode: bool = False,
        render: bool = True,
        color: ColorLike | None = None,
        font_size_factor: float = 0.6,
        label_size_factor: float = 1.0,
        label_format: str | None = None,
        number_minor_ticks: int = 0,
        tick_length: int = 5,
        minor_tick_length: int = 3,
        show_ticks: bool = True,
        tick_label_offset: int = 2,
    ) -> tuple[_vtk.vtkLegendScaleActor, None]:
        """Annotate the render window with scale and distance information.

        Its basic goal is to provide an indication of the scale of the scene.
        Four axes surrounding the render window indicate (in a variety of ways)
        the scale of what the camera is viewing. An option also exists for
        displaying a scale legend.

        Parameters
        ----------
        corner_offset_factor : float, default: 2.0
            The corner offset value.

        bottom_border_offset : int, default: 30
            Bottom border offset. Recommended value ``50``.

        top_border_offset : int, default: 30
            Top border offset. Recommended value ``50``.

        left_border_offset : int, default: 30
            Left border offset. Recommended value ``100``.

        right_border_offset : int, default: 30
            Right border offset. Recommended value ``100``.

        bottom_axis_visibility : bool, default: True
            Whether the bottom axis is visible.

        top_axis_visibility : bool, default: True
            Whether the top axis is visible.

        left_axis_visibility : bool, default: True
            Whether the left axis is visible.

        right_axis_visibility : bool, default: True
            Whether the right axis is visible.

        legend_visibility : bool, default: True
            Whether the legend scale is visible.

        xy_label_mode : bool, default: False
            The axes can be programmed either to display distance scales
            or x-y coordinate values. By default,
            the scales display a distance. However, if you know that the
            view is down the z-axis, the scales can be programmed to display
            x-y coordinate values.

        render : bool, default: True
            Whether to render when the actor is added.

        color : ColorLike, optional
            Either a string, rgb list, or hex color string for tick text
            and tick line colors.

        font_size_factor : float, default: 0.6
            Factor to scale font size overall.

        label_size_factor : float, default: 1.0
            Factor to scale label size relative to title size.

        label_format : str, optional
            A ``printf`` style format for labels, for example, ``'%E'``.
            See :ref:`old-string-formatting`.

        number_minor_ticks : int, default: 0
            Number of minor ticks between major ticks.

        tick_length : int, default: 5
            Length of ticks in pixels.

        minor_tick_length : int, default: 3
            Length of minor ticks in pixels.

        show_ticks : bool, default: True
            Whether to show the ticks.

        tick_label_offset : int, default: 2
            Offset between tick and label in pixels.

        Returns
        -------
        tuple[:vtk:`vtkLegendScaleActor`, None]
            The added actor and ``None``, since it carries no property.

        Warnings
        --------
        Please be aware that the axes and scale values are subject to perspective
        effects. The distances are computed in the focal plane of the camera. When
        there are large view angles (that is, perspective projection), the computed
        distances may provide users the wrong sense of scale. These effects are not
        present when parallel projection is enabled.

        Examples
        --------
        >>> import pyvista as pv
        >>> cone = pv.Cone(height=2.0, radius=0.5)
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(cone)
        >>> _ = pl.add_legend_scale()
        >>> pl.show()

        """
        color = Color(color, default_color=self._theme.font.color)

        legend_scale = _vtk.vtkLegendScaleActor()
        legend_scale.SetCornerOffsetFactor(corner_offset_factor)
        legend_scale.SetLegendVisibility(legend_visibility)
        if xy_label_mode:
            if pv.vtk_version_info >= (9, 4):
                legend_scale.SetLabelModeToCoordinates()
            else:
                legend_scale.SetLabelModeToXYCoordinates()  # type: ignore[attr-defined]
        else:
            legend_scale.SetLabelModeToDistance()
        legend_scale.SetBottomAxisVisibility(bottom_axis_visibility)
        legend_scale.SetBottomBorderOffset(bottom_border_offset)
        legend_scale.SetLeftAxisVisibility(left_axis_visibility)
        legend_scale.SetLeftBorderOffset(left_border_offset)
        legend_scale.SetRightAxisVisibility(right_axis_visibility)
        legend_scale.SetRightBorderOffset(right_border_offset)
        legend_scale.SetTopAxisVisibility(top_axis_visibility)
        legend_scale.SetTopBorderOffset(top_border_offset)

        for text in ['Label', 'Title']:
            prop = getattr(legend_scale, f'GetLegend{text}Property')()
            prop.SetColor(*color.float_rgb)
            prop.SetFontSize(
                int(font_size_factor * 20),
            )  # hack to avoid multiple font size arguments

        for ax in ['Bottom', 'Left', 'Right', 'Top']:
            axis = getattr(legend_scale, f'Get{ax}Axis')()
            axis.GetProperty().SetColor(*color.float_rgb)
            axis.GetLabelTextProperty().SetColor(*color.float_rgb)
            axis.SetFontFactor(font_size_factor)
            axis.SetLabelFactor(label_size_factor)
            if label_format:
                axis.SetLabelFormat(label_format)
            axis.SetNumberOfMinorTicks(number_minor_ticks)
            axis.SetTickLength(tick_length)
            axis.SetMinorTickLength(minor_tick_length)
            axis.SetTickVisibility(show_ticks)
            axis.SetTickOffset(tick_label_offset)

        self.add_actor(
            legend_scale,
            reset_camera=False,
            name='_vtkLegendScaleActor',
            culling=False,
            pickable=False,
            render=render,
        )
        return legend_scale, None


def _fixup_bounds(bounds: VectorLikeFloat) -> BoundsTuple:
    the_bounds = np.asarray(bounds)
    if np.any(the_bounds[::2] > the_bounds[1::2]):
        the_bounds[:] = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
    return BoundsTuple(*the_bounds.tolist())
