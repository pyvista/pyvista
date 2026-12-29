"""PyVista plotting module."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import contextlib
import copy
import ctypes
import functools
from io import BytesIO
from io import StringIO
import itertools
import logging
import os
from pathlib import Path
import sys
import tempfile
import textwrap
import threading
import time
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import cast
from typing import overload
import uuid
import warnings
import weakref

import numpy as np
import pyvista_validation as _validation
import scooby

import pyvista as pv
from pyvista import _vtk
from pyvista._warn_external import warn_external
from pyvista.core.errors import MissingDataError
from pyvista.core.errors import PyVistaDeprecationWarning
from pyvista.core.filters import _update_alg
from pyvista.core.utilities.arrays import FieldAssociation
from pyvista.core.utilities.arrays import _coerce_pointslike_arg
from pyvista.core.utilities.arrays import get_array
from pyvista.core.utilities.arrays import get_array_association
from pyvista.core.utilities.arrays import raise_not_matching
from pyvista.core.utilities.fileio import _strip_appended_ext
from pyvista.core.utilities.fileio import get_ext
from pyvista.core.utilities.helpers import is_pyvista_dataset
from pyvista.core.utilities.helpers import wrap
from pyvista.core.utilities.misc import _BoundsSizeMixin
from pyvista.core.utilities.misc import _check_line_style
from pyvista.core.utilities.misc import _NoNewAttrMixin
from pyvista.core.utilities.misc import _wraps
from pyvista.core.utilities.misc import _wraps_overloaded
from pyvista.core.utilities.misc import abstract_class
from pyvista.core.utilities.misc import assert_empty_kwargs
from pyvista.core.utilities.misc import try_callback
from pyvista.jupyter.notebook import handle_plotter

from ._plotting import _common_arg_parser
from ._plotting import _reduce_multicomponent_scalars_on_mesh
from ._plotting import _remap_scalars_through_topology_change
from ._plotting import _stamp_raw_numpy_scalars
from ._plotting import process_opacity
from ._property import Property
from .actor import Actor
from .camera import Camera
from .colors import Color
from .colors import get_cmap_safe
from .component_registry import _pending_component_names
from .component_registry import _resolve_pending_component
from .component_registry import register_plotter_component as _register_plotter_component
from .composite_mapper import CompositePolyDataMapper
from .errors import RenderWindowUnavailable
from .mapper import DataSetMapper
from .mapper import FixedPointVolumeRayCastMapper
from .mapper import GPUVolumeRayCastMapper
from .mapper import OpenGLGPUVolumeRayCastMapper
from .mapper import PointGaussianMapper
from .mapper import SmartVolumeMapper
from .mapper import UnstructuredGridVolumeRayCastMapper
from .mapper import _apply_categories
from .mapper import _BaseMapper
from .mapper import _category_range
from .mapper import _default_scalar_range
from .mapper import _mapper_get_data_set_input
from .mapper import _mapper_has_data_set_input
from .mapper import _PolyDataMapper
from .opts import StereoType
from .picking import PickingComponent
from .prop_collection import _PropCollection
from .render_window_interactor import RenderWindowInteractor
from .renderer import CameraPosition
from .renderer import Renderer
from .renderer import _normalize_culling
from .renderer import make_legend_face
from .renderers import Renderers
from .scalar_bars import ScalarBars
from .text import _TEXT_POSITIONS
from .text import CornerAnnotation
from .text import Text
from .text import TextPositionOptions
from .text import TextProperty
from .texture import numpy_to_texture
from .theme_registry import _resolve_theme_like
from .themes import Theme
from .themes import _validate_transparent_background
from .tools import _prepare_offscreen_macos_render_window
from .utilities.algorithms import active_scalars_algorithm
from .utilities.algorithms import algorithm_to_mesh_handler
from .utilities.algorithms import callback_algorithm
from .utilities.algorithms import decimation_algorithm
from .utilities.algorithms import extract_surface_algorithm
from .utilities.algorithms import pointset_to_polydata_algorithm
from .utilities.algorithms import set_algorithm_input
from .utilities.algorithms import smooth_shading_algorithm
from .utilities.algorithms import triangulate_algorithm
from .utilities.gl_checks import uses_egl
from .utilities.regression import _read_window
from .utilities.regression import run_image_filter
from .utilities.sphinx_gallery import _gallery_force_static
from .volume import Volume
from .volume_property import VolumeProperty
from .widgets import WidgetComponent

if TYPE_CHECKING:
    from typing import TypeAlias

    import cycler
    import imageio  # type: ignore[ty:import-not-found]
    from IPython.lib.display import IFrame  # type: ignore[ty:import-not-found]
    from numpy.typing import NDArray
    from PIL.Image import Image
    from trame_pyvista.jupyter import EmbeddableWidget  # type: ignore[ty:import-not-found]
    from trame_pyvista.jupyter import Widget  # type: ignore[ty:import-not-found]

    from pyvista import DataSet
    from pyvista import ImageData
    from pyvista import Light
    from pyvista import LookupTable
    from pyvista import MultiBlock
    from pyvista import PolyData
    from pyvista import Texture
    from pyvista.core._typing_core import BoundsTuple
    from pyvista.core._typing_core import LineStyle
    from pyvista.core._typing_core import MatrixLikeFloat
    from pyvista.core._typing_core import TransformLike
    from pyvista.core._typing_core import VectorLikeFloat
    from pyvista.core._typing_core import _Real
    from pyvista.core._typing_core import _Scalar
    from pyvista.core.utilities.arrays import CellLiteral
    from pyvista.core.utilities.arrays import PointLiteral
    from pyvista.jupyter import JupyterBackendOptions
    from pyvista.plotting._typing import BackfaceArgs
    from pyvista.plotting._typing import BorderOptions
    from pyvista.plotting._typing import CameraPositionOptions
    from pyvista.plotting._typing import Chart
    from pyvista.plotting._typing import ColorLike
    from pyvista.plotting._typing import ColormapOptions
    from pyvista.plotting._typing import CullingOptions
    from pyvista.plotting._typing import FontFamilyOptions
    from pyvista.plotting._typing import LightingOptions
    from pyvista.plotting._typing import OpacityOptions
    from pyvista.plotting._typing import PlottableType
    from pyvista.plotting._typing import ScalarBarArgs
    from pyvista.plotting._typing import SilhouetteArgs
    from pyvista.plotting._typing import StyleOptions
    from pyvista.plotting._typing import ThemeOptions
    from pyvista.plotting._typing import _TransparentBackgroundOptions
    from pyvista.plotting.cube_axes_actor import CubeAxesActor
    from pyvista.plotting.text import HorizontalOptions
    from pyvista.plotting.text import VerticalOptions

    from .opts import PointSpriteShape

    _ShowReturnType: TypeAlias = (
        CameraPosition
        | NDArray[np.uint8]
        | EmbeddableWidget
        | Widget
        | IFrame
        | Image
        | tuple[
            CameraPosition | EmbeddableWidget | Widget | NDArray[np.uint8] | IFrame | Image,
            ...,
        ]
        | None
    )

    _DistortionState = tuple[tuple[float, ...], tuple[float, float], tuple[float, float]]


SUPPORTED_FORMATS = ['.png', '.jpeg', '.jpg', '.bmp', '.tif', '.tiff']
FPS_1_OVER_60 = 1 / 60
_N_DISTORTION_COEFFICIENTS = 4
_CAMERA_DISTORTION_FEATURE = 'camera_distortion'
_CAMERA_DISTORTION_COEFFICIENTS_UNIFORM = 'u_distortion_coefficients'
_CAMERA_DISTORTION_SCALE_UNIFORM = 'u_distortion_projection_scale'
_CAMERA_DISTORTION_CENTER_UNIFORM = 'u_distortion_projection_center'
_CAMERA_DISTORTION_VERTEX = """
// The default vtk assignment of gl_Position is inserted below this line:
//VTK::PositionVC::Impl

// gl_Position now holds the undistorted clip coordinates, and is the only
// position this shader may rely on: whether view coordinates are also in
// scope depends on the mapper, and on whether the actor is lit.
//
// u_distortion_projection_center holds the normalized device coordinates of
// the optical axis, and u_distortion_projection_scale the (0, 0) and (1, 1)
// entries of the camera's projection matrix. Measuring from the first and
// dividing by the second recovers the normalized camera coordinates -- x and
// y in units of the focal length, from the principal point -- that a
// calibration reports its coefficients in.

float clip_w = gl_Position.w;
float x = (gl_Position.x / clip_w - u_distortion_projection_center.x)
          / u_distortion_projection_scale.x;
float y = (gl_Position.y / clip_w - u_distortion_projection_center.y)
          / u_distortion_projection_scale.y;
float rSquared = x * x + y * y;
float k1 = u_distortion_coefficients[0];
float k2 = u_distortion_coefficients[1];
float p1 = u_distortion_coefficients[2];
float p2 = u_distortion_coefficients[3];
float radial = 1.0 + k1 * rSquared + k2 * rSquared * rSquared;
float new_x = x * radial + 2.0 * p1 * x * y + p2 * (rSquared + 2.0 * x * x);
float new_y = y * radial + 2.0 * p2 * x * y + p1 * (rSquared + 2.0 * y * y);

// Back to clip coordinates. z and w are left alone, so the distortion moves
// geometry across the view plane without changing its depth.
gl_Position.x = (new_x * u_distortion_projection_scale.x
                 + u_distortion_projection_center.x) * clip_w;
gl_Position.y = (new_y * u_distortion_projection_scale.y
                 + u_distortion_projection_center.y) * clip_w;
"""


def _distortion_state(prop: _vtk.vtkProp) -> _DistortionState | None:
    """Return the distortion state a prop carries, or ``None`` if it carries none."""
    return getattr(prop, '_camera_distortion_state', None)


def _set_distortion_state(prop: _vtk.vtkProp, state: _DistortionState | None) -> None:
    """Stash the distortion state on a prop, which only :class:`Actor` declares."""
    prop._camera_distortion_state = state  # type: ignore[attr-defined, ty:missing-attribute]


def close_all() -> bool:
    """Close all open/active plotters and clean up memory.

    Returns
    -------
    bool
        ``True`` when all plotters have been closed.

    """
    for pl in list(_ALL_PLOTTERS.values()):
        if not pl._closed:
            pl.close()
    _ALL_PLOTTERS.clear()
    return True


log = logging.getLogger(__name__)
log.setLevel('CRITICAL')
log.addHandler(logging.StreamHandler())


def _attach_raw_scalars_via_callback(  # noqa: PLR0917
    algo: _vtk.vtkAlgorithm | _vtk.vtkAlgorithmOutput,
    mesh: DataSet,
    scalars: NDArray[Any],
    scalars_name: str,
    preference: PointLiteral | CellLiteral,
) -> tuple[_vtk.vtkAlgorithm | _vtk.vtkAlgorithmOutput, DataSet]:
    """Splice a callback stage that attaches raw NumPy scalars to the pipeline.

    Used by :meth:`Plotter.add_mesh` when smooth shading is enabled on an
    upstream :vtk:`vtkAlgorithm` input and the user passed a raw NumPy
    array. The scalars cannot be resolved by name on the pipeline output,
    so we wrap ``algo`` in a :class:`CallbackFilterAlgorithm` that
    shallow-copies each output and stamps the array on it.

    Parameters
    ----------
    algo : :vtk:`vtkAlgorithm`
        Upstream algorithm whose output should gain the scalars array.

    mesh : pyvista.DataSet
        Current pipeline-output mesh (used to preserve the output type).

    scalars : numpy.ndarray
        Array to attach. Captured by the callback closure.

    scalars_name : str
        Name under which to attach the array.

    preference : str
        Either ``'point'`` or ``'cell'``.

    Returns
    -------
    algo : :vtk:`vtkAlgorithm`
        The new wrapping algorithm.

    mesh : pyvista.DataSet
        The resolved pipeline-output mesh after wrapping.

    """

    def _attach(dataset: DataSet) -> DataSet:
        output = dataset.copy(deep=False)
        if preference == 'point':
            output.point_data.set_array(scalars, scalars_name, deep_copy=False)
        else:
            output.cell_data.set_array(scalars, scalars_name, deep_copy=False)
        return output

    wrapped = callback_algorithm(algo, _attach, output_type=type(mesh))
    resolved_mesh, resolved_algo = algorithm_to_mesh_handler(wrapped)
    # ``algorithm_to_mesh_handler`` may return ``None`` for the algo slot
    # when its input is a plain dataset; here we just wrapped a live algo,
    # so this branch is unreachable.
    assert resolved_algo is not None  # noqa: S101
    return resolved_algo, resolved_mesh


def _warn_xserver() -> None:  # pragma: no cover
    """Check if plotting is supported and persist this state.

    Check once and cache this value between calls. Warn the user if
    plotting is not supported. Configured to check on Linux and Mac
    OS since the Windows check is not quick.

    """
    # disable windows check until we can get a fast way of verifying
    # if windows has a windows manager (which it generally does)
    if os.name == 'nt':
        return

    if not hasattr(_warn_xserver, 'has_support'):
        _warn_xserver.has_support = pv.system_supports_plotting()  # type: ignore[attr-defined, ty:missing-attribute]

    if not _warn_xserver.has_support:  # type: ignore[attr-defined, ty:missing-attribute]
        # check if a display has been set
        if 'DISPLAY' in os.environ:
            return

        # finally, check if using a backend that doesn't require an xserver
        if pv.global_theme.jupyter_backend in [
            'client',
            'html',
        ]:
            return

        # Check if VTK has EGL support
        if uses_egl():
            return

        warn_external(
            '\n'
            'This system does not appear to be running an xserver.\n'
            'PyVista will likely segfault when rendering.\n\n'
            'Alternatively, an offscreen version using OSMesa libraries '
            'and ``vtk`` is available as of VTK 9.5.\n',
        )


def _validate_distortion_coefficients(
    coefficients: VectorLikeFloat,
) -> tuple[float, float, float, float]:
    """Return the Brown-Conrady coefficients as a tuple of four floats.

    Returns
    -------
    tuple[float, float, float, float]
        ``(k1, k2, p1, p2)``.

    """
    values = np.asarray(coefficients, dtype=float).ravel()
    if values.size != _N_DISTORTION_COEFFICIENTS:
        msg = (
            '`coefficients` must have four values (k1, k2, p1, p2), '
            f"got {values.size}. Higher-order radial terms such as OpenCV's k3 are "
            'not supported.'
        )
        raise ValueError(msg)
    k1, k2, p1, p2 = (float(value) for value in values)
    return k1, k2, p1, p2


def _projection_terms(renderer: Renderer) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the scale and the optical axis of a renderer's projection matrix.

    Measuring normalized device coordinates from the axis and dividing them by
    the scale recovers coordinates in units of the focal length, from the
    principal point. A parallel projection has no focal length -- its scale
    factors carry the units of the scene -- so they are normalized to put the
    top of the viewport at one, which keeps a set of coefficients doing the
    same thing whatever the scene is measured in.

    Returns
    -------
    tuple[float, float]
        The x and y scale factors.

    tuple[float, float]
        The normalized device coordinates of the optical axis, which
        :attr:`~pyvista.Camera.window_center` moves away from the center of
        the viewport.

    """
    matrix = renderer.camera.GetProjectionTransformMatrix(
        renderer.GetTiledAspectRatio(), -1.0, 1.0
    )
    x_scale, y_scale = matrix.GetElement(0, 0), matrix.GetElement(1, 1)
    if renderer.camera.parallel_projection:
        return (x_scale / y_scale, 1.0), (matrix.GetElement(0, 3), matrix.GetElement(1, 3))
    return (x_scale, y_scale), (-matrix.GetElement(0, 2), -matrix.GetElement(1, 2))


def _unpremultiply_alpha(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Divide the colors of an RGBA image by alpha, undoing a multiplication by alpha."""
    alpha = image[..., 3:].astype(float)
    rgb = np.divide(
        image[..., :3] * 255.0, alpha, out=np.zeros(image[..., :3].shape), where=alpha > 0
    )
    straight = image.copy()
    straight[..., :3] = np.clip(np.rint(rgb), 0, 255)
    return straight


@abstract_class
class BasePlotter(_BoundsSizeMixin):
    """Base plotting class.

    To be used by the :class:`pyvista.Plotter` and
    :class:`pyvistaqt.QtInteractor` classes.

    Parameters
    ----------
    shape : sequence[int] | str, optional
        Two item sequence of sub-render windows inside of the main window.
        Specify two across with ``shape=(2, 1)`` and a two by two grid
        with ``shape=(2, 2)``. By default there is only one renderer.
        Can also accept a string descriptor as shape. For example:

        * ``shape="3|1"`` means 3 plots on the left and 1 on the right,
        * ``shape="4/2"`` means 4 plots on top and 2 at the bottom.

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
        Color of the border and/or subplot seams. Defaults to
        :attr:`pyvista.global_theme.border_color
        <pyvista.plotting.themes.Theme.border_color>`. Accepts a string,
        rgb list, or hex color string. For example:

        * ``color='white'``
        * ``color='w'``
        * ``color=[1.0, 1.0, 1.0]``
        * ``color='#FFFFFF'``

    border_width : float, optional
        Width of the border and/or subplot seams in pixels, when
        enabled. Defaults to :attr:`pyvista.global_theme.border_width
        <pyvista.plotting.themes.Theme.border_width>`.

    title : str, optional
        Window title.

    splitting_position : float, optional
        The splitting position of the renderers.

    groups : tuple, optional
        Grouping for renderers.

    row_weights : tuple
        Row weights for renderers.

    col_weights : tuple, optional
        Column weights for renderers.

    lighting : str, default: 'light kit'
        What lighting to set up for the plotter. Accepted options:

        * ``'light_kit'``: a vtk Light Kit composed of 5 lights.
        * ``'three lights'``: illumination using 3 lights.
        * ``'none'``: no light sources at instantiation.

    theme : pyvista.plotting.themes.Theme, optional
        Plot-specific theme.

    image_scale : int, optional
        Scale factor when saving screenshots. Image sizes will be
        the ``window_size`` multiplied by this scale factor.

    **kwargs : dict, optional
        Additional keyword arguments.

    Examples
    --------
    Simple plotter example showing a blurred cube with a gradient background.

    >>> import pyvista as pv
    >>> pl = pv.Plotter()
    >>> _ = pl.add_mesh(pv.Cube())
    >>> pl.set_background('black', top='white')
    >>> pl.add_blurring()
    >>> pl.show()

    """

    mouse_position: tuple[int, int] | None = None
    click_position: tuple[int, int] | None = None

    def __init__(
        self,
        shape: Sequence[int] | str = (1, 1),
        *,
        border: BorderOptions | None = None,
        border_color: ColorLike | None = None,
        border_width: float | None = None,
        title: str | None = None,
        splitting_position: float | None = None,
        groups: Sequence[Sequence[int | slice]] | None = None,
        row_weights: Sequence[int] | None = None,
        col_weights: Sequence[int] | None = None,
        lighting: LightingOptions | None = 'light kit',
        theme: Theme | ThemeOptions | str | None = None,
        image_scale: int | None = None,
        **kwargs,
    ) -> None:
        """Initialize base plotter."""
        super().__init__(**kwargs)  # cooperative multiple inheritance
        log.debug('BasePlotter init start')
        self._initialized = False
        self._show_called = False

        # Tracks plotter components (see
        # ``pyvista.plotting.component_registry``) that have been
        # constructed on this instance. ``close()`` walks this list in
        # reverse to invoke each component's optional lifecycle hooks.
        self._components: list[Any] = []

        self.mapper: _BaseMapper | None = None
        self.volume: Volume | None = None
        self.text: CornerAnnotation | Text | None = None
        self.iren: RenderWindowInteractor | None = None
        self.mwriter: imageio.plugins.ffmpeg.Writer | None = None
        self._gif_filename: Path | None = None
        self._render_window: _vtk.vtkRenderWindow | None = None
        # 3D location of the last click registered by ``left_button_down``
        self.pickpoint: NDArray[np.float64] | None = None

        # snapshot the theme so later edits to the source theme do not reach this plotter
        self._theme = Theme._from_theme(
            pv.global_theme if theme is None else _resolve_theme_like(theme)
        )

        self.image_transparent_background = self._theme.transparent_background

        # optional function to be called prior to closing
        self.__before_close_callback: weakref.ref[Callable[[Plotter], None]] | None = None
        # background thread (and its cancellation event) started by a threaded
        # `orbit_on_path()` call, if any; used by `close()` to stop it cleanly
        self._orbit_thread: threading.Thread | None = None
        self._orbit_stop_event: threading.Event | None = None
        self.mesh: MultiBlock[Any] | DataSet | None = None
        if title is None:
            title = self._theme.title
        self.title = str(title)

        if border_color is None:
            border_color = self._theme.border_color
        if border_width is None:
            border_width = self._theme.border_width

        # add renderers
        self.renderers = Renderers(
            self,
            shape=shape,
            splitting_position=splitting_position,
            row_weights=row_weights,
            col_weights=col_weights,
            groups=groups,
            border=border,
            border_color=border_color,
            border_width=border_width,
        )

        # track if the camera has been set up
        self._first_time = True
        # Keep track of the scale

        # track if render window has ever been rendered
        self._rendered = False

        self._on_render_callbacks: set[Callable[[BasePlotter], None]] = set()

        # this helps managing closed plotters
        self._closed = False

        # lighting style; be forgiving with input (accept underscores
        # and ignore case)
        lighting_normalized = str(lighting).replace('_', ' ').lower()
        if lighting_normalized == 'light kit':
            self.enable_lightkit()
        elif lighting_normalized == 'three lights':
            self.enable_3_lights()
        elif lighting_normalized != 'none':
            msg = f'Invalid lighting option "{lighting}".'
            raise ValueError(msg)

        # Track all active plotters. This has the side effect of ensuring that plotters are not
        # collected until `close()`. See https://github.com/pyvista/pyvista/pull/3245
        # This variable should be safe as a variable name
        self._id_name = f'P_{hex(id(self))}_{len(_ALL_PLOTTERS)}'
        _ALL_PLOTTERS[self._id_name] = self

        # Key bindings
        self.reset_key_events()
        log.debug('BasePlotter init stop')

        self._image_depth_null: NDArray[np.bool_] | None = None
        self._window_size_unset = False
        self.last_image_depth: NDArray[np.float32] | None = None
        self.last_image: NDArray[np.uint8] | None = None
        self.last_vtksz: bytes | None = None
        self._has_background_layer = False
        if image_scale is None:
            image_scale = self._theme.image_scale
        self._image_scale = image_scale

        # set hidden line removal based on theme
        if self.theme.hidden_line_removal:
            self.enable_hidden_line_removal()

        self._camera_distortion_coefficients: tuple[float, ...] | None = None
        self._camera_distortion_observers: list[tuple[Renderer, int]] = []
        self._camera_distortion_sweeps: dict[Renderer, tuple[int, _DistortionState]] = {}
        self._camera_distortion_warned: set[str] = set()

        self._initialized = True
        self._suppress_rendering = False

    def __getattr__(self, item: str) -> Any:
        """Resolve plotter component plugin lookups on attribute miss.

        Before falling through, check whether ``item`` matches a
        pending ``pyvista.plotter_components`` entry point. A match
        triggers a one-shot plugin import, after which normal attribute
        resolution finds the newly attached component descriptor.

        Mirrors :meth:`pyvista.DataObject.__getattr__` so the plotter
        and dataset extension points present the same lookup contract.
        """
        if _resolve_pending_component(item):
            return object.__getattribute__(self, item)
        return super().__getattribute__(item)

    def __dir__(self) -> list[str]:
        """Include pending plotter-component names so tab completion surfaces them.

        Plugin-contributed components registered via the
        ``pyvista.plotter_components`` entry-point group are imported
        lazily on first attribute access. Listing their names alongside
        the normal attribute set lets IPython / Jupyter / REPL tab
        completion surface them without paying the plugin import cost
        ahead of time.
        """
        return sorted({*super().__dir__(), *_pending_component_names()})

    def _get_iren_not_none(self, msg: str | None = None) -> RenderWindowInteractor:
        if (iren := self.iren) is None:
            msg = msg if msg is not None else 'This plotting window is not interactive.'
            raise RuntimeError(msg)
        else:
            return iren

    def _get_mwriter_not_none(self, msg: str | None = None) -> imageio.plugins.ffmpeg.Writer:
        if (mwriter := self.mwriter) is None:
            msg = msg if msg is not None else 'This plotter has not opened a movie or GIF file.'
            raise RuntimeError(msg)
        else:
            return mwriter

    @property
    def suppress_rendering(self) -> bool:  # numpydoc ignore=RT01
        """Get or set whether to suppress render calls.

        Returns
        -------
        bool
            ``True`` when rendering is suppressed.

        """
        return self._suppress_rendering

    @suppress_rendering.setter
    def suppress_rendering(self, value: bool) -> None:
        self._suppress_rendering = bool(value)

    @property
    def render_window(self) -> _vtk.vtkRenderWindow | None:  # numpydoc ignore=RT01
        """Access the :vtk:`vtkRenderWindow` attached to this plotter.

        If the plotter is closed, this will return ``None``.

        .. versionchanged:: 0.50
           Can be set.

        Returns
        -------
        output : :vtk:`vtkRenderWindow` | None
            Render window if the plotter is not closed.

        Notes
        -----
        Subclass must set ``render_window`` on initialization.

        """
        return self._render_window

    @render_window.setter
    def render_window(self, render_window: _vtk.vtkRenderWindow | None) -> None:
        self._render_window = render_window

    @property
    def ren_win(self) -> _vtk.vtkRenderWindow | None:  # numpydoc ignore=RT01
        """Access the :vtk:`vtkRenderWindow` attached to this plotter.

        .. deprecated:: 0.50
           Use :attr:`render_window` instead.

        """
        # deprecated 0.50.0, convert to error in 0.56.0, remove 0.57.0
        warn_external(
            '`ren_win` is deprecated. Use `render_window` instead.',
            PyVistaDeprecationWarning,
        )
        return self.render_window

    @ren_win.setter
    def ren_win(self, render_window: _vtk.vtkRenderWindow | None) -> None:
        warn_external(
            '`ren_win` is deprecated. Use `render_window` instead.',
            PyVistaDeprecationWarning,
        )
        self.render_window = render_window

    @property
    def theme(self) -> Theme:  # numpydoc ignore=RT01
        """Return the theme used for this plotter.

        Set the theme when initializing the plotter instance; see the
        ``theme`` parameter of :class:`~pyvista.Plotter`.

        Returns
        -------
        pyvista.plotting.themes.Theme
            Theme of this plotter.

        Examples
        --------
        Use the dark theme for a plotter.

        >>> import pyvista as pv
        >>> pl = pv.Plotter(theme='dark')
        >>> actor = pl.add_mesh(pv.Sphere())
        >>> pl.show()

        """
        return self._theme

    def import_gltf(self, filename: str | Path, *, set_camera: bool = True) -> None:
        """Import a glTF file into the plotter.

        See https://www.khronos.org/gltf/ for more information.

        Parameters
        ----------
        filename : str | Path
            Path to the glTF file.

        set_camera : bool, default: True
            Set the camera viewing angle to one compatible with the
            default three.js perspective (``'xy'``).

        See Also
        --------
        pyvista.GLTFReader
            Read GLTF file as a mesh.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> helmet_file = examples.download_damaged_helmet(load=False)  # doctest:+SKIP
        >>> texture = examples.download_dikhololo_night()  # doctest:+SKIP
        >>> pl = pv.Plotter()  # doctest:+SKIP
        >>> pl.import_gltf(helmet_file)  # doctest:+SKIP
        >>> pl.set_environment_texture(texture)  # doctest:+SKIP
        >>> pl.camera.zoom(1.8)  # doctest:+SKIP
        >>> pl.show()  # doctest:+SKIP

        """
        filename = Path(filename).expanduser().resolve()
        if not filename.is_file():
            msg = f'Unable to locate {filename}'
            raise FileNotFoundError(msg)

        importer = _vtk.vtkGLTFImporter()
        importer.SetFileName(filename)  # type: ignore[arg-type, ty:invalid-argument-type]
        importer.SetRenderWindow(self.render_window)
        importer.Update()

        # set camera position to a three.js viewing perspective
        if set_camera:
            self.camera_position = 'xy'

    def import_vrml(self, filename: str | Path) -> None:
        """Import a VRML file into the plotter.

        Parameters
        ----------
        filename : str | Path
            Path to the VRML file.

        See Also
        --------
        pyvista.VRMLReader
            Read VRML file as a mesh.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> sextant_file = examples.download_sextant(load=False)  # doctest:+SKIP
        >>> pl = pv.Plotter()  # doctest:+SKIP
        >>> pl.import_vrml(sextant_file)  # doctest:+SKIP
        >>> pl.show()  # doctest:+SKIP

        """
        filename = Path(filename).expanduser().resolve()
        if not filename.is_file():
            msg = f'Unable to locate {filename}'
            raise FileNotFoundError(msg)

        importer = _vtk.vtkVRMLImporter()
        importer.SetFileName(filename)  # type: ignore[arg-type, ty:invalid-argument-type]
        importer.SetRenderWindow(self.render_window)
        importer.Update()

    def import_3ds(self, filename: str | Path) -> None:
        """Import a 3DS file into the plotter.

        .. versionadded:: 0.44.0

        Parameters
        ----------
        filename : str | Path
            Path to the 3DS file.

        See Also
        --------
        pyvista.ThreeDSReader
            Read 3DS file as a mesh.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> file_3ds = examples.download_flamingo(load=False)
        >>> pl = pv.Plotter()
        >>> pl.import_3ds(file_3ds)
        >>> pl.show()

        """
        filename = Path(filename).expanduser().resolve()
        if not Path(filename).is_file():
            msg = f'Unable to locate {filename}'
            raise FileNotFoundError(msg)

        importer = _vtk.vtk3DSImporter()
        importer.SetFileName(filename)  # type: ignore[arg-type, ty:invalid-argument-type]
        importer.SetRenderWindow(self.render_window)
        importer.Update()

    def import_obj(self, filename: str | Path, filename_mtl: str | Path | None = None) -> None:
        """Import from .obj wavefront files.

        .. versionadded:: 0.44.0

        Parameters
        ----------
        filename : str | Path
            Path to the .obj file.

        filename_mtl : str | Path, optional
            Path to the .mtl file.

        See Also
        --------
        pyvista.OBJReader
            Read OBJ file as a mesh.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> download_obj_file = examples.download_room_surface_mesh(load=False)
        >>> pl = pv.Plotter()
        >>> pl.import_obj(download_obj_file)
        >>> pl.show()

        Import an .obj file with a texture.

        >>> from pathlib import Path
        >>> filename = examples.download_doorman(load=False)
        >>> pl = pv.Plotter()
        >>> pl.import_obj(filename)
        >>> pl.show(cpos='xy')

        """
        filename = Path(filename).expanduser().resolve()
        if not filename.is_file():
            msg = f'Unable to locate {filename}'
            raise FileNotFoundError(msg)

        importer = _vtk.vtkOBJImporter()
        importer.SetFileName(filename)  # type:ignore[arg-type, ty:invalid-argument-type]
        if filename_mtl is None:
            filename_mtl_path = filename.with_suffix('.mtl')
        else:
            filename_mtl_path = Path(filename_mtl).expanduser().resolve()
        if filename_mtl_path.is_file():
            importer.SetFileNameMTL(str(filename_mtl_path))
            importer.SetTexturePath(str(filename_mtl_path.parents[0]))
        importer.SetRenderWindow(self.render_window)
        importer.Update()

    def export_html(self, filename: str | Path | None) -> StringIO | None:
        """Export this plotter as an interactive scene to a HTML file.

        Parameters
        ----------
        filename : str | Path
            Path to export the html file to.

        Returns
        -------
        StringIO | None
            If filename is None, returns the HTML as a StringIO object.

        Notes
        -----
        You will need ``trame`` installed.

        Examples
        --------
        >>> import trame_pyvista
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> mesh = examples.load_uniform()
        >>> pl = pv.Plotter(shape=(1, 2))
        >>> _ = pl.add_mesh(mesh, scalars='Spatial Point Data', show_edges=True)
        >>> pl.subplot(0, 1)
        >>> _ = pl.add_mesh(mesh, scalars='Spatial Cell Data', show_edges=True)
        >>> pl.export_html('pv.html')  # doctest:+SKIP

        .. deprecated:: 0.49.0
            Use ``plotter.trame.export_html(...)`` instead. This method
            now proxies to that registered plotter component (provided by
            the ``trame-pyvista`` package).

        """
        warn_external(
            'Plotter.export_html is deprecated. Use plotter.trame.export_html(...) instead. '
            'Install via `pip install trame-pyvista`.',
            PyVistaDeprecationWarning,
        )
        return self._trame_component().export_html(filename)

    def export_vtksz(
        self,
        filename: str | Path | None = 'scene-export.vtksz',
        format: Literal['zip', 'json'] = 'zip',  # noqa: A002
    ) -> str | Path:
        """Export this plotter as a VTK.js OfflineLocalView file.

        The exported file can be viewed with the OfflineLocalView viewer
        available at https://kitware.github.io/vtk-js/examples/OfflineLocalView.html

        Parameters
        ----------
        filename : str | Path, optional
            Path to export the file to. Defaults to ``'scene-export.vtksz'``.

        format : str, optional
            The format of the exported file. Defaults to ``'zip'``. Can be
            either ``'zip'`` or ``'json'``.

        Returns
        -------
        output : str | Path
            The exported filename.

        .. deprecated:: 0.49.0
            Use ``plotter.trame.export_vtksz(...)`` instead. This method
            now proxies to that registered plotter component (provided by
            the ``trame-pyvista`` package).

        """
        warn_external(
            'Plotter.export_vtksz is deprecated. Use plotter.trame.export_vtksz(...) instead. '
            'Install via `pip install trame-pyvista`.',
            PyVistaDeprecationWarning,
        )
        return self._trame_component().export_vtksz(filename=filename, format=format)

    def _trame_component(self) -> Any:
        """Return the registered ``trame`` plotter component or raise."""
        component = getattr(self, 'trame', None)
        if component is None:
            msg = (
                'The "trame" plotter component is not registered. '
                'Install trame-pyvista: pip install trame-pyvista'
            )
            raise ImportError(msg)

        # A process must use ONE VTK build. trame resolves its via VTK_MODULE_NAME;
        # a mismatch with PyVista's backend fails deep inside trame on a wrapped-type
        # mismatch. Prefer the module trame already resolved, else the variable it will.
        resolved = sys.modules.get('vtk_module')
        trame_root = (
            resolved.__name__
            if resolved is not None
            else os.environ.get('VTK_MODULE_NAME', 'vtkmodules')
        )
        if trame_root != _vtk._VTK_ROOT:
            msg = (
                f'trame is using the {trame_root!r} VTK build but PyVista is using '
                f'{_vtk._VTK_ROOT!r}. Objects cannot be shared between two VTK builds.\n'
                f'Set VTK_MODULE_NAME={_vtk._VTK_ROOT} in the environment before importing '
                f'trame to point it at the same build.'
            )
            # RuntimeError, not ImportError: `show()` suppresses ImportError (missing
            # trame degrades quietly), which would swallow this misconfiguration.
            raise RuntimeError(msg)
        return component

    def export_gltf(
        self,
        filename: str,
        *,
        inline_data: bool = True,
        rotate_scene: bool = True,
        save_normals: bool = True,
    ) -> None:
        """Export the current rendering scene as a glTF file.

        Visit https://gltf-viewer.donmccurdy.com/ for an online viewer.

        See :vtk:`vtkGLTFExporter` for limitations regarding the exporter.

        Parameters
        ----------
        filename : str
            Path to export the gltf file to.

        inline_data : bool, default: True
            Sets if the binary data be included in the ``json`` file as a
            base64 string. When ``True``, only one file is exported.

        rotate_scene : bool, default: True
            Rotate scene to be compatible with the glTF specifications.

        save_normals : bool, default: True
            Saves the point array ``'Normals'`` as ``'NORMAL'`` in
            the outputted scene.

        Notes
        -----
        The VTK exporter only supports :class:`pyvista.PolyData` datasets. If
        the plotter contains any non-PolyData datasets, these will be converted
        in the plotter, leading to a copy of the data internally.

        Examples
        --------
        Output a simple point cloud represented as balls.

        >>> import numpy as np
        >>> import pyvista as pv
        >>> rng = np.random.default_rng(seed=0)
        >>> point_cloud = rng.random((100, 3))
        >>> pdata = pv.PolyData(point_cloud)
        >>> pdata['orig_sphere'] = np.arange(100)
        >>> sphere = pv.Sphere(radius=0.02)
        >>> pc = pdata.glyph(scale=False, geom=sphere, orient=False)
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(
        ...     pc,
        ...     cmap='reds',
        ...     smooth_shading=True,
        ...     show_scalar_bar=False,
        ... )
        >>> pl.export_gltf('balls.gltf')  # doctest:+SKIP
        >>> pl.show()

        Output the orientation plotter.

        >>> from pyvista import demos
        >>> pl = demos.orientation_plotter()
        >>> pl.export_gltf('orientation_plotter.gltf')  # doctest:+SKIP
        >>> pl.show()

        """
        if self.render_window is None:
            msg = 'This plotter has been closed and is unable to export the scene.'
            raise RuntimeError(msg)

        # rotate scene to gltf compatible view
        renamed_arrays = []  # any renamed normal arrays
        if rotate_scene:
            for renderer in self.renderers:
                for actor in renderer.actors.values():
                    if isinstance(actor, _vtk.vtkProp3D):
                        actor.RotateX(-90)
                        actor.RotateZ(-90)

                    if save_normals:
                        try:
                            mapper = actor.GetMapper() if hasattr(actor, 'GetMapper') else None  # type: ignore[ty:not-callable]
                            if mapper is None:
                                continue
                            dataset = mapper.dataset
                            if not isinstance(dataset, pv.PolyData):
                                warn_external(
                                    'Plotter contains non-PolyData datasets. These have been '
                                    'overwritten with PolyData surfaces and are internally '
                                    'copies of the original datasets.',
                                )

                                try:
                                    dataset = dataset.extract_surface(
                                        algorithm=None, pass_pointid=False, pass_cellid=False
                                    )
                                    mapper.SetInputData(dataset)
                                except (AttributeError, ValueError, TypeError):  # pragma: no cover
                                    warn_external(
                                        'During gLTF export, failed to convert some '
                                        'datasets to PolyData. Exported scene will not have '
                                        'all datasets.',
                                    )

                            if 'Normals' in dataset.point_data:
                                # By default VTK uses the 'Normals' point data for normals
                                # but gLTF uses NORMAL.
                                point_data = dataset.GetPointData()
                                array = point_data.GetArray('Normals')
                                array.SetName('NORMAL')
                                renamed_arrays.append(array)

                        except AttributeError as e:  # pragma: no cover
                            # The mapper has no PyVista dataset
                            log.debug('Failed to rename array during gLTF export: %s', e)

        exporter = _vtk.vtkGLTFExporter()
        exporter.SetRenderWindow(self.render_window)
        exporter.SetFileName(filename)
        exporter.SetInlineData(inline_data)
        exporter.SetSaveNormal(save_normals)
        exporter.Update()

        # rotate back if applicable
        if rotate_scene:
            for renderer in self.renderers:
                for actor in renderer.actors.values():
                    if isinstance(actor, _vtk.vtkProp3D):
                        actor.RotateZ(90)
                        actor.RotateX(90)

        # revert any renamed arrays
        for array in renamed_arrays:
            array.SetName('Normals')

    def export_vrml(self, filename: str | Path) -> None:
        """Export the current rendering scene as a VRML file.

        See :vtk:`vtkVRMLExporter` for limitations regarding the exporter.

        Parameters
        ----------
        filename : str | Path
            Filename to export the scene to.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(examples.load_hexbeam())
        >>> pl.export_vrml('sample')  # doctest:+SKIP

        """
        if self.render_window is None:
            msg = 'This plotter has been closed and cannot be shown.'
            raise RuntimeError(msg)

        exporter = _vtk.vtkVRMLExporter()
        exporter.SetFileName(filename)  # type: ignore[arg-type, ty:invalid-argument-type]
        exporter.SetRenderWindow(self.render_window)
        exporter.Write()

    def enable_hidden_line_removal(self, *, all_renderers: bool = True) -> None:
        """Enable hidden line removal.

        Wireframe geometry will be drawn using hidden line removal if
        the rendering engine supports it.

        Disable this with :func:`disable_hidden_line_removal
        <Plotter.disable_hidden_line_removal>`.

        Parameters
        ----------
        all_renderers : bool, default: True
            If ``True``, applies to all renderers in subplots. If
            ``False``, then only applies to the active renderer.

        Examples
        --------
        Create a side-by-side plotter and render a sphere in wireframe
        with hidden line removal enabled on the left and disabled on
        the right.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere(theta_resolution=20, phi_resolution=20)
        >>> pl = pv.Plotter(shape=(1, 2))
        >>> _ = pl.add_mesh(sphere, line_width=3, style='wireframe')
        >>> _ = pl.add_text('With hidden line removal')
        >>> pl.enable_hidden_line_removal(all_renderers=False)
        >>> pl.subplot(0, 1)
        >>> pl.disable_hidden_line_removal(all_renderers=False)
        >>> _ = pl.add_mesh(sphere, line_width=3, style='wireframe')
        >>> _ = pl.add_text('Without hidden line removal')
        >>> pl.show()

        """
        if all_renderers:
            for renderer in self.renderers:
                renderer.enable_hidden_line_removal()
        else:
            self.renderer.enable_hidden_line_removal()

    def disable_hidden_line_removal(self, *, all_renderers: bool = True) -> None:
        """Disable hidden line removal.

        Enable again with :func:`enable_hidden_line_removal
        <Plotter.enable_hidden_line_removal>`.

        Parameters
        ----------
        all_renderers : bool, default: True
            If ``True``, applies to all renderers in subplots. If
            ``False``, then only applies to the active renderer.

        Examples
        --------
        Enable and then disable hidden line removal.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.enable_hidden_line_removal()
        >>> pl.disable_hidden_line_removal()

        """
        if all_renderers:
            for renderer in self.renderers:
                renderer.disable_hidden_line_removal()
        else:
            self.renderer.disable_hidden_line_removal()

    @property
    def scalar_bar(self) -> _vtk.vtkScalarBarActor:  # numpydoc ignore=RT01
        """First scalar bar (kept for backwards compatibility).

        Returns
        -------
        :vtk:`vtkScalarBarActor`
            First scalar bar actor.

        """
        return next(iter(self.scalar_bars.values()))

    @property
    def _before_close_callback(self) -> Callable[[Plotter], None] | None:
        """Return the cached function (expecting a reference)."""
        if self.__before_close_callback is not None:
            return self.__before_close_callback()
        return None

    @_before_close_callback.setter
    def _before_close_callback(self, func: Callable[[Plotter], None] | None) -> None:
        """Store a weakref.ref of the function being called."""
        if func is not None:
            self.__before_close_callback = weakref.ref(func)
        else:
            self.__before_close_callback = None

    @property
    def shape(self) -> tuple[int] | tuple[int, int]:
        """Return the shape of the plotter.

        Returns
        -------
        output : tuple[int] | tuple[int, int]
            Shape of the plotter.

        Examples
        --------
        .. pyvista-plot::
            :force_static:

            Return the plotter shape.

            >>> import pyvista as pv
            >>> pl = pv.Plotter(shape=(2, 2))
            >>> pl.shape
            (2, 2)

            >>> pl.show()

        """
        return self.renderers.shape

    @property
    def renderer(self) -> Renderer:  # numpydoc ignore=RT01
        """Return the active renderer.

        Returns
        -------
        pyvista.Renderer
            Active render.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.renderer
        <Renderer(...) at ...>

        """
        return self.renderers.active_renderer

    def subplot(self, index_row: int, index_column: int | None = None) -> None:
        """Set the active subplot.

        Parameters
        ----------
        index_row : int
            Index of the subplot to activate along the rows.

        index_column : int, optional
            Index of the subplot to activate along the columns.

        See Also
        --------
        link_views

        pyvista.plot_compare
            Plot a grid comparison of any number of data objects.

        Examples
        --------
        Create a 2 wide plot and set the background of right-hand plot
        to orange. Add a cube to the left plot and a sphere to the
        right.

        >>> import pyvista as pv
        >>> pl = pv.Plotter(shape=(1, 2))
        >>> actor = pl.add_mesh(pv.Cube())
        >>> pl.subplot(0, 1)
        >>> actor = pl.add_mesh(pv.Sphere())
        >>> pl.set_background('orange', all_renderers=False)
        >>> pl.show()

        """
        self.renderers.set_active_renderer(index_row, index_column)

    @_wraps(Renderer.add_ruler)
    def add_ruler(self, *args, **kwargs) -> _vtk.vtkAxisActor2D:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.add_ruler``."""
        return self.renderer.add_ruler(*args, **kwargs)

    @_wraps(Renderer.add_legend_scale)
    def add_legend_scale(
        self, *args, **kwargs
    ) -> tuple[_vtk.vtkLegendScaleActor, None]:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.add_legend_scale``."""
        return self.renderer.add_legend_scale(*args, **kwargs)

    @_wraps(Renderer.add_legend)
    def add_legend(self, *args, **kwargs) -> _vtk.vtkLegendBoxActor:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.add_legend``."""
        return self.renderer.add_legend(*args, **kwargs)

    @_wraps(Renderer.remove_legend)
    def remove_legend(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.remove_legend``."""
        return self.renderer.remove_legend(*args, **kwargs)

    @property
    def legend(self) -> _vtk.vtkLegendBoxActor | None:  # numpydoc ignore=RT01
        """Legend actor.

        There can only be one legend actor per renderer. If
        ``legend`` is ``None``, there is no legend actor.

        Returns
        -------
        :vtk:`vtkLegendBoxActor` | None
            Legend actor.

        """
        return self.renderer.legend

    @_wraps(Renderer.add_floor)
    def add_floor(self, *args, **kwargs) -> Actor:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.add_floor``."""
        return self.renderer.add_floor(*args, **kwargs)

    @_wraps(Renderer.remove_floors)
    def remove_floors(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.remove_floors``."""
        return self.renderer.remove_floors(*args, **kwargs)

    def enable_3_lights(self, *, only_active: bool = False) -> None:
        """Enable 3-lights illumination.

        This will replace all pre-existing lights in the scene.

        Parameters
        ----------
        only_active : bool, default: False
            If ``True``, only change the active renderer. The default
            is that every renderer is affected.

        Examples
        --------
        >>> from pyvista import demos
        >>> pl = demos.orientation_plotter()
        >>> pl.enable_3_lights()
        >>> pl.show()

        Note how this varies from the default plotting.

        >>> pl = demos.orientation_plotter()
        >>> pl.show()

        """

        def _to_pos(elevation: float, azimuth: float) -> tuple[float, float, float]:
            theta = azimuth * np.pi / 180.0
            phi = (90.0 - elevation) * np.pi / 180.0
            x = np.sin(theta) * np.sin(phi)
            y = np.cos(phi)
            z = np.cos(theta) * np.sin(phi)
            return x, y, z

        renderers = [self.renderer] if only_active else self.renderers
        for renderer in renderers:
            renderer.remove_all_lights()

        # Inspired from Mayavi's version of Raymond Maple 3-lights illumination
        intensities = [1, 0.6, 0.5]
        all_angles = [(45.0, 45.0), (-30.0, -60.0), (-30.0, 60.0)]
        for intensity, angles in zip(intensities, all_angles, strict=True):
            light = pv.Light(light_type='camera light')
            light.intensity = intensity
            light.position = _to_pos(*angles)
            for renderer in renderers:
                renderer.add_light(light)

    def enable_lightkit(self, *, only_active: bool = False) -> None:
        """Enable the default light-kit lighting.

        See:
        https://www.researchgate.net/publication/2926068_LightKit_A_lighting_system_for_effective_visualization

        This will replace all pre-existing lights in the renderer.

        Parameters
        ----------
        only_active : bool, default: False
            If ``True``, only change the active renderer. The default is that
            every renderer is affected.

        Examples
        --------
        Create a plotter without any lights and then enable the
        default light kit.

        >>> import pyvista as pv
        >>> pl = pv.Plotter(lighting=None)
        >>> pl.enable_lightkit()
        >>> actor = pl.add_mesh(pv.Cube(), show_edges=True)
        >>> pl.show()

        """
        renderers = [self.renderer] if only_active else self.renderers

        light_kit = _vtk.vtkLightKit()
        for renderer in renderers:
            renderer.remove_all_lights()
            # Use the renderer as a vtkLightKit parser.
            # Feed it the LightKit, pop off the vtkLights, put back
            # pyvista Lights. This is the price we must pay for using
            # inheritance rather than composition.
            light_kit.AddLightsToRenderer(renderer)
            vtk_lights = renderer.lights
            renderer.remove_all_lights()
            for vtk_light in vtk_lights:
                light = pv.Light.from_vtk(vtk_light)
                renderer.add_light(light)
            renderer.LightFollowCameraOn()

    def enable_anti_aliasing(
        self,
        aa_type: Literal['ssaa', 'msaa', 'fxaa'] = 'ssaa',
        *,
        multi_samples: int | None = None,
        all_renderers: bool = True,
    ) -> None:
        """Enable anti-aliasing.

        This tends to make edges appear softer and less pixelated.

        Parameters
        ----------
        aa_type : str, default: "ssaa"
            Anti-aliasing type. See the notes below. One of the following:

            * ``"ssaa"`` - Super-Sample Anti-Aliasing
            * ``"msaa"`` - Multi-Sample Anti-Aliasing
            * ``"fxaa"`` - Fast Approximate Anti-Aliasing

        multi_samples : int, optional
            The number of multi-samples when ``aa_type`` is ``"msaa"``. Note
            that using this setting automatically enables this for all
            renderers. Defaults to the theme ``multi_samples``.

        all_renderers : bool, default: True
            If ``True``, applies to all renderers in subplots. If ``False``,
            then only applies to the active renderer.

        Notes
        -----
        SSAA, or Super-Sample Anti-Aliasing is a brute force method of
        anti-aliasing. It results in the best image quality but comes at a
        tremendous resource cost. SSAA works by rendering the scene at a higher
        resolution. The final image is produced by down-sampling the
        massive source image using an averaging filter. This acts as a low pass
        filter which removes the high frequency components that would cause
        jaggedness.

        MSAA, or Multi-Sample Anti-Aliasing is an optimization of SSAA that
        reduces the amount of pixel shader evaluations that need to be computed
        by focusing on overlapping regions of the scene. The result is
        anti-aliasing along edges that is on par with SSAA and less
        anti-aliasing along surfaces as these make up the bulk of SSAA
        computations. MSAA is substantially less computationally expensive than
        SSAA and results in comparable image quality.

        FXAA, or Fast Approximate Anti-Aliasing is an Anti-Aliasing technique
        that is performed entirely in post processing. FXAA operates on the
        rasterized image rather than the scene geometry. As a consequence,
        forcing FXAA or using FXAA incorrectly can result in the FXAA filter
        smoothing out parts of the visual overlay that are usually kept sharp
        for reasons of clarity as well as smoothing out textures. FXAA is
        inferior to MSAA but is almost free computationally and is thus
        desirable on low end platforms.

        Examples
        --------
        Enable super-sample anti-aliasing (SSAA).

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.enable_anti_aliasing('ssaa')
        >>> _ = pl.add_mesh(pv.Sphere(), show_edges=True)
        >>> pl.show()

        """
        # apply MSAA to entire render window
        if aa_type == 'msaa':
            if self.render_window is None:
                msg = 'The render window has been closed.'
                raise AttributeError(msg)
            if multi_samples is None:
                multi_samples = self._theme.multi_samples
            self.render_window.SetMultiSamples(multi_samples)
            return
        elif aa_type not in ['ssaa', 'fxaa']:
            msg = f'Invalid `aa_type` "{aa_type}". Should be either "fxaa", "ssaa", or "msaa"'  # type: ignore[unreachable]
            raise ValueError(msg)
        else:
            # disable MSAA as SSAA or FXAA is being enabled
            self.render_window.SetMultiSamples(0)  # type: ignore[union-attr, ty:missing-union-attribute]

        if all_renderers:
            for renderer in self.renderers:
                renderer.enable_anti_aliasing(aa_type)
        else:
            self.renderer.enable_anti_aliasing(aa_type)

    def disable_anti_aliasing(self, *, all_renderers: bool = True) -> None:
        """Disable anti-aliasing.

        Parameters
        ----------
        all_renderers : bool, default: True
            If ``True``, applies to all renderers in subplots. If ``False``,
            then only applies to the active renderer.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.disable_anti_aliasing()
        >>> _ = pl.add_mesh(pv.Sphere(), show_edges=True)
        >>> pl.show()

        """
        self.render_window.SetMultiSamples(0)  # type: ignore[union-attr, ty:missing-union-attribute]

        if all_renderers:
            for renderer in self.renderers:
                renderer.disable_anti_aliasing()
        else:
            self.renderer.disable_anti_aliasing()

    @_wraps(Renderer.set_focus)
    def set_focus(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.set_focus``."""
        log.debug('set_focus: %s, %s', str(args), str(kwargs))
        self.renderer.set_focus(*args, **kwargs)

    @_wraps(Renderer.set_position)
    def set_position(
        self, *args, render: bool = True, **kwargs
    ) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.set_position``."""
        self.renderer.set_position(*args, **kwargs)
        if render:
            self.render()

    @_wraps(Renderer.set_viewup)
    def set_viewup(
        self,
        *args,
        render: bool = True,
        **kwargs,
    ) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.set_viewup``."""
        self.renderer.set_viewup(*args, **kwargs)
        if render:
            self.render()

    @_wraps(Renderer.add_orientation_widget)
    def add_orientation_widget(
        self, *args, **kwargs
    ) -> _vtk.vtkOrientationMarkerWidget:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.add_orientation_widget``."""
        return self.renderer.add_orientation_widget(*args, **kwargs)

    @_wraps(Renderer.add_axes)
    def add_axes(self, *args, **kwargs) -> _vtk.vtkAxesActor:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.add_axes``."""
        return self.renderer.add_axes(*args, **kwargs)

    @_wraps(Renderer.add_box_axes)
    def add_box_axes(self, *args, **kwargs) -> _vtk.vtkPropAssembly:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.add_box_axes``."""
        return self.renderer.add_box_axes(*args, **kwargs)

    @_wraps(Renderer.add_north_arrow_widget)
    def add_north_arrow_widget(
        self, *args, **kwargs
    ) -> _vtk.vtkOrientationMarkerWidget:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.add_north_arrow_widget``."""
        return self.renderer.add_north_arrow_widget(*args, **kwargs)

    @_wraps(Renderer.hide_axes)
    def hide_axes(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.hide_axes``."""
        return self.renderer.hide_axes(*args, **kwargs)

    @_wraps(Renderer.show_axes)
    def show_axes(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.show_axes``."""
        return self.renderer.show_axes(*args, **kwargs)

    @_wraps(Renderer.update_bounds_axes)
    def update_bounds_axes(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.update_bounds_axes``."""
        return self.renderer.update_bounds_axes(*args, **kwargs)

    @_wraps(Renderer.add_chart)
    def add_chart(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.add_chart``."""
        return self.renderer.add_chart(*args, **kwargs)

    @_wraps(Renderer.remove_chart)
    def remove_chart(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.remove_chart``."""
        return self.renderer.remove_chart(*args, **kwargs)

    @_wraps(Renderers.set_chart_interaction)
    def set_chart_interaction(self, *args, **kwargs) -> list[Chart]:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderers.set_chart_interaction``."""
        return self.renderers.set_chart_interaction(*args, **kwargs)

    @_wraps_overloaded(Renderer.add_actor)
    def add_actor(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.add_actor``."""
        return self.renderer.add_actor(*args, **kwargs)

    @_wraps(Renderer.enable_parallel_projection)
    def enable_parallel_projection(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.enable_parallel_projection``."""
        return self.renderer.enable_parallel_projection(*args, **kwargs)

    @_wraps(Renderer.disable_parallel_projection)
    def disable_parallel_projection(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.disable_parallel_projection``."""
        return self.renderer.disable_parallel_projection(*args, **kwargs)

    @_wraps(Renderer.enable_ssao)
    def enable_ssao(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.enable_ssao``."""
        return self.renderer.enable_ssao(*args, **kwargs)

    @_wraps(Renderer.disable_ssao)
    def disable_ssao(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.disable_ssao``."""
        return self.renderer.disable_ssao(*args, **kwargs)

    @_wraps(Renderer.enable_shadows)
    def enable_shadows(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.enable_shadows``."""
        return self.renderer.enable_shadows(*args, **kwargs)

    @_wraps(Renderer.disable_shadows)
    def disable_shadows(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.disable_shadows``."""
        return self.renderer.disable_shadows(*args, **kwargs)

    @property
    def parallel_projection(self) -> bool:  # numpydoc ignore=RT01
        """Return or set parallel projection state of active render window."""
        return self.renderer.parallel_projection

    @parallel_projection.setter
    def parallel_projection(self, state: bool) -> None:
        self.renderer.parallel_projection = state

    @property
    def parallel_scale(self) -> float:  # numpydoc ignore=RT01
        """Return or set parallel scale of active render window."""
        return self.renderer.parallel_scale

    @parallel_scale.setter
    def parallel_scale(self, value: float) -> None:
        self.renderer.parallel_scale = value

    @_wraps(Renderer.add_axes_at_origin)
    def add_axes_at_origin(
        self, *args, **kwargs
    ) -> _vtk.vtkAxesActor:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.add_axes_at_origin``."""
        return self.renderer.add_axes_at_origin(*args, **kwargs)

    @_wraps(Renderer.show_bounds)
    def show_bounds(self, *args, **kwargs) -> CubeAxesActor:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.show_bounds``."""
        return self.renderer.show_bounds(*args, **kwargs)

    @_wraps(Renderer.add_bounding_box)
    def add_bounding_box(self, *args, **kwargs) -> Actor:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.add_bounding_box``."""
        return self.renderer.add_bounding_box(*args, **kwargs)

    @_wraps(Renderer.remove_bounding_box)
    def remove_bounding_box(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.remove_bounding_box``."""
        return self.renderer.remove_bounding_box(*args, **kwargs)

    @_wraps(Renderer.remove_bounds_axes)
    def remove_bounds_axes(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.remove_bounds_axes``."""
        return self.renderer.remove_bounds_axes(*args, **kwargs)

    @_wraps(Renderer.show_grid)
    def show_grid(self, *args, **kwargs) -> CubeAxesActor:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.show_grid``."""
        return self.renderer.show_grid(*args, **kwargs)

    @_wraps(Renderer.set_scale)
    def set_scale(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.set_scale``."""
        return self.renderer.set_scale(*args, **kwargs)

    @_wraps(Renderer.enable_depth_of_field)
    def enable_depth_of_field(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.enable_depth_of_field``."""
        return self.renderer.enable_depth_of_field(*args, **kwargs)

    @_wraps(Renderer.disable_depth_of_field)
    def disable_depth_of_field(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.disable_depth_of_field``."""
        return self.renderer.disable_depth_of_field(*args, **kwargs)

    @_wraps(Renderer.add_blurring)
    def add_blurring(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.add_blurring``."""
        return self.renderer.add_blurring(*args, **kwargs)

    @_wraps(Renderer.remove_blurring)
    def remove_blurring(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.remove_blurring``."""
        return self.renderer.remove_blurring(*args, **kwargs)

    def enable_camera_distortion(self, coefficients: VectorLikeFloat) -> None:
        """Render every actor through a distorted camera model.

        Brown-Conrady distortion is applied by a vertex shader replacement on
        each actor, so it displaces geometry rather than resampling the
        rendered image: geometry that is coarse relative to the distortion
        does not curve smoothly. Anything added to the scene afterwards is
        distorted too, including actors a :vtk:`vtkImporter` puts there
        without going through :func:`~pyvista.Plotter.add_actor`.

        Two kinds of prop are drawn by shaders with no vertices to displace,
        and are rendered undistorted alongside the rest of the scene, with a
        warning: volumes, which are ray cast, and Gaussian points, which are
        drawn as sprites.

        .. versionadded:: 0.49

        Parameters
        ----------
        coefficients : VectorLikeFloat
            Distortion coefficients ``(k1, k2, p1, p2)``. ``k1`` and ``k2``
            are the radial terms, negative for pincushion and positive for
            barrel; ``p1`` and ``p2`` are the tangential terms. Higher-order
            radial terms such as OpenCV's ``k3`` are not supported.

            They are applied in normalized camera coordinates measured from
            the principal point, the units a calibration such as
            ``cv2.calibrateCamera`` reports them in, so the same numbers give
            the same distortion at any field of view.
            A parallel projection has no focal length to normalize by; there
            the top of the viewport stands in for one.

        See Also
        --------
        disable_camera_distortion

        Examples
        --------
        Plot a grid through an undistorted camera. The coefficients act on
        the distance from the optical axis, so a wide-angle lens filling the
        frame is where the distortion is easiest to see -- and the kind of
        lens that distorts most in the first place.

        The shader is not carried into an interactive scene, so these plots
        are rendered statically.

        .. pyvista-plot::
            :force_static:

            >>> import pyvista as pv
            >>> grid = pv.Plane(i_size=3.0, j_size=3.0, i_resolution=16, j_resolution=16)
            >>> wide_angle = [(0.0, 0.0, 3.2), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
            >>> pl = pv.Plotter()
            >>> _ = pl.add_mesh(grid, show_edges=True, color='white')
            >>> pl.camera_position = wide_angle
            >>> pl.camera.view_angle = 70.0
            >>> pl.show()

        Now with barrel distortion, which bows the straight edges outward.

        .. pyvista-plot::
            :force_static:

            >>> import pyvista as pv
            >>> grid = pv.Plane(i_size=3.0, j_size=3.0, i_resolution=16, j_resolution=16)
            >>> pl = pv.Plotter()
            >>> _ = pl.add_mesh(grid, show_edges=True, color='white')
            >>> pl.camera_position = [(0.0, 0.0, 3.2), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
            >>> pl.camera.view_angle = 70.0
            >>> pl.enable_camera_distortion((0.3, 0.1, 0.0, 0.0))
            >>> pl.show()

        """
        self._camera_distortion_coefficients = _validate_distortion_coefficients(coefficients)
        if not self._camera_distortion_observers:
            self._camera_distortion_observers = [
                (
                    renderer,
                    renderer.AddObserver(
                        _vtk.vtkCommand.StartEvent,
                        functools.partial(try_callback, self._apply_camera_distortion),
                    ),
                )
                for renderer in self.renderers
            ]
        self._apply_camera_distortion()

    def disable_camera_distortion(self) -> None:
        """Return every actor to the undistorted camera model.

        .. versionadded:: 0.49

        See Also
        --------
        enable_camera_distortion

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.enable_camera_distortion((0.4, 0.15, 0.0, 0.0))
        >>> pl.disable_camera_distortion()

        """
        self._camera_distortion_coefficients = None
        for renderer, observer in self._camera_distortion_observers:
            renderer.RemoveObserver(observer)
        self._camera_distortion_observers = []
        self._camera_distortion_sweeps = {}
        for renderer in self.renderers:
            for prop in renderer.actors.values():
                if _distortion_state(prop) is None:
                    continue
                if isinstance(prop, Actor):
                    prop.clear_shader_replacements(_feature_name=_CAMERA_DISTORTION_FEATURE)
                else:
                    prop.GetShaderProperty().ClearVertexShaderReplacement(
                        '//VTK::PositionVC::Impl', True
                    )
                uniforms = prop.GetShaderProperty().GetVertexCustomUniforms()
                uniforms.RemoveUniform(_CAMERA_DISTORTION_COEFFICIENTS_UNIFORM)
                uniforms.RemoveUniform(_CAMERA_DISTORTION_SCALE_UNIFORM)
                uniforms.RemoveUniform(_CAMERA_DISTORTION_CENTER_UNIFORM)
                _set_distortion_state(prop, None)

    def _warn_undistorted(self, subject: str) -> None:
        """Warn once for each kind of prop the distortion shader cannot reach."""
        if subject in self._camera_distortion_warned:
            return
        self._camera_distortion_warned.add(subject)
        warn_external(
            f'Camera distortion does not apply to {subject}. They are rendered '
            'undistorted alongside any distorted actors.'
        )

    def _apply_camera_distortion(self, caller: Renderer | None = None, *_args) -> None:
        """Give the actors of ``caller``, or of every renderer, current uniforms."""
        coefficients = self._camera_distortion_coefficients
        if coefficients is None:  # pragma: no cover - disable removes the observer first
            return
        for renderer in self.renderers if caller is None else [caller]:
            props = renderer.GetViewProps()
            state = (coefficients, *_projection_terms(renderer))
            # An actor can only enter the scene undistorted by being added to the
            # collection, so a renderer holding the props the last sweep left in
            # this state has nothing for another walk to find.
            sweep = (props.GetMTime(), state)
            if self._camera_distortion_sweeps.get(renderer) == sweep:
                continue
            self._camera_distortion_sweeps[renderer] = sweep
            for index in range(props.GetNumberOfItems()):
                prop = props.GetItemAsObject(index)
                if not isinstance(prop, _vtk.vtkActor):
                    if isinstance(prop, Volume):
                        self._warn_undistorted(
                            'volumes, which are ray cast rather than rasterized from vertices'
                        )
                    continue
                if isinstance(prop.GetMapper(), _vtk.vtkPointGaussianMapper):
                    # These points are drawn as sprites by a shader of their own,
                    # which has no place to put the displacement.
                    self._warn_undistorted('Gaussian points, which are drawn as sprites')
                    continue
                # Writing a uniform marks the shader for a rebuild, so leave the
                # actors whose state is already current alone.
                if _distortion_state(prop) != state:
                    self._distort_actor(prop, state)

    def _distort_actor(self, prop: _vtk.vtkActor, state: _DistortionState) -> None:
        """Attach the distortion shader to one actor and set its uniforms."""
        coefficients, projection_scale, projection_center = state
        if _distortion_state(prop) is None:
            if isinstance(prop, Actor):
                prop.add_shader_replacement(
                    'vertex',
                    '//VTK::PositionVC::Impl',
                    _CAMERA_DISTORTION_VERTEX,
                    replace_first=True,
                    replace_all=False,
                    _feature_name=_CAMERA_DISTORTION_FEATURE,
                )
            else:
                # A `vtkImporter` populates the render window with plain VTK
                # actors, which carry none of PyVista's shader bookkeeping.
                prop.GetShaderProperty().AddVertexShaderReplacement(
                    '//VTK::PositionVC::Impl', True, _CAMERA_DISTORTION_VERTEX, False
                )
        uniforms = prop.GetShaderProperty().GetVertexCustomUniforms()
        uniforms.SetUniform4f(_CAMERA_DISTORTION_COEFFICIENTS_UNIFORM, coefficients)
        uniforms.SetUniform2f(_CAMERA_DISTORTION_SCALE_UNIFORM, projection_scale)
        uniforms.SetUniform2f(_CAMERA_DISTORTION_CENTER_UNIFORM, projection_center)
        _set_distortion_state(prop, state)

    @_wraps(Renderer.enable_eye_dome_lighting)
    def enable_eye_dome_lighting(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.enable_eye_dome_lighting``."""
        return self.renderer.enable_eye_dome_lighting(*args, **kwargs)

    @_wraps(Renderer.disable_eye_dome_lighting)
    def disable_eye_dome_lighting(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.disable_eye_dome_lighting``."""
        self.renderer.disable_eye_dome_lighting(*args, **kwargs)

    @_wraps(Renderer.reset_camera)
    def reset_camera(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.reset_camera``."""
        self.renderer.reset_camera(*args, **kwargs)
        self.render()

    @_wraps(Renderer.isometric_view)
    def isometric_view(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.isometric_view``."""
        self.renderer.isometric_view(*args, **kwargs)

    @_wraps(Renderer.view_isometric)
    def view_isometric(self, *args, **kwarg) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.view_isometric``."""
        self.renderer.view_isometric(*args, **kwarg)

    @_wraps(Renderer.view_vector)
    def view_vector(self, *args, **kwarg) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.view_vector``."""
        self.renderer.view_vector(*args, **kwarg)

    @_wraps(Renderer.view_xy)
    def view_xy(self, *args, **kwarg) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.view_xy``."""
        self.renderer.view_xy(*args, **kwarg)

    @_wraps(Renderer.view_yx)
    def view_yx(self, *args, **kwarg) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.view_yx``."""
        self.renderer.view_yx(*args, **kwarg)

    @_wraps(Renderer.view_xz)
    def view_xz(self, *args, **kwarg) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.view_xz``."""
        self.renderer.view_xz(*args, **kwarg)

    @_wraps(Renderer.view_zx)
    def view_zx(self, *args, **kwarg) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.view_zx``."""
        self.renderer.view_zx(*args, **kwarg)

    @_wraps(Renderer.view_yz)
    def view_yz(self, *args, **kwarg) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.view_yz``."""
        self.renderer.view_yz(*args, **kwarg)

    @_wraps(Renderer.view_zy)
    def view_zy(self, *args, **kwarg) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.view_zy``."""
        self.renderer.view_zy(*args, **kwarg)

    @_wraps(Renderer.disable)
    def disable(self, *args, **kwarg) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.disable``."""
        self.renderer.disable(*args, **kwarg)

    @_wraps(Renderer.enable)
    def enable(self, *args, **kwarg) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.enable``."""
        self.renderer.enable(*args, **kwarg)

    @_wraps(Renderer.enable_depth_peeling)
    def enable_depth_peeling(self, *args, **kwargs) -> bool | None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.enable_depth_peeling``."""
        if self.render_window is not None:
            result = self.renderer.enable_depth_peeling(*args, **kwargs)
            if result:
                self.render_window.AlphaBitPlanesOn()
            return result
        return None  # pragma: no cover

    @_wraps(Renderer.disable_depth_peeling)
    def disable_depth_peeling(self) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.disable_depth_peeling``."""
        if self.render_window is not None:
            self.render_window.AlphaBitPlanesOff()
            return self.renderer.disable_depth_peeling()
        return None  # pragma: no cover

    @_wraps(Renderer.get_default_cam_pos)
    def get_default_cam_pos(
        self, *args, **kwargs
    ) -> list[tuple[float, float, float]]:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.get_default_cam_pos``."""
        return self.renderer.get_default_cam_pos(*args, **kwargs)

    @_wraps(Renderer.remove_actor)
    def remove_actor(self, *args, **kwargs) -> bool:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.remove_actor``."""
        for renderer in self.renderers:
            renderer.remove_actor(*args, **kwargs)
        return True

    @_wraps(Renderer.set_environment_texture)
    def set_environment_texture(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.set_environment_texture``."""
        return self.renderer.set_environment_texture(*args, **kwargs)

    @_wraps(Renderer.remove_environment_texture)
    def remove_environment_texture(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderer.remove_environment_texture``."""
        return self.renderer.remove_environment_texture(*args, **kwargs)

    # Properties from Renderer ####

    @property
    def actors(self) -> dict[str, _vtk.vtkProp]:  # numpydoc ignore=RT01
        """Return the actors of the active renderer.

        .. note::

            This may include 2D actors such as :class:`~pyvista.Text`, 3D actors such
            as :class:`~pyvista.Actor`, and assemblies such as :class:`~pyvista.AxesAssembly`.
            The actors may also be unwrapped VTK objects.

        Returns
        -------
        dict
            Dictionary of active actors.

        """
        return self.renderer.actors

    @property
    def camera(self) -> Camera:  # numpydoc ignore=RT01
        """Return the active camera of the active renderer.

        Returns
        -------
        pyvista.Camera
            Camera from the active renderer.

        """
        if not self.renderer.camera.is_set:
            self.camera_position = CameraPosition(*self.get_default_cam_pos())
            self.reset_camera()
            self.renderer.camera.is_set = True
        return self.renderer.camera

    @camera.setter
    def camera(self, camera: Camera) -> None:
        self.renderer.camera = camera

    @property
    def camera_set(self) -> bool:  # numpydoc ignore=RT01
        """Return or set if the camera of the active renderer has been set."""
        return self.renderer.camera.is_set

    @camera_set.setter
    def camera_set(self, is_set: bool) -> None:
        self.renderer.camera.is_set = is_set

    @property
    def bounds(self) -> BoundsTuple:  # numpydoc ignore=RT01
        """Return the bounds of all VISIBLE actors present in the active rendering window.

        Actors with ``visibility`` disabled or with ``use_bounds`` disabled are `not`
        included in the bounds.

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

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Cube())
        >>> pl.bounds
        BoundsTuple(x_min = -0.5,
                    x_max =  0.5,
                    y_min = -0.5,
                    y_max =  0.5,
                    z_min = -0.5,
                    z_max =  0.5)

        """
        return self.renderer.bounds

    @_wraps(Renderer.compute_bounds)
    def compute_bounds(self, *args, **kwargs) -> BoundsTuple:  # numpydoc ignore=PR01,RT01
        """Return the bounds of actors present in the renderer."""
        return self.renderer.compute_bounds(*args, **kwargs)

    @property
    def length(self) -> float:  # numpydoc ignore=RT01
        """Return the length of the diagonal of the bounding box of the scene."""
        return self.renderer.length

    @property
    def center(self) -> tuple[float, float, float]:
        """Return the center of the active renderer.

        Returns
        -------
        tuple[float, float, float]
            Center of the active renderer.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Cube())
        >>> pl.center
        (0.0, 0.0, 0.0)

        """
        return self.renderer.center

    @property
    def _scalar_bar_slots(self) -> set[int]:
        """Return the scalar bar slots of the active renderer."""
        return self.renderer._scalar_bar_slots

    @_scalar_bar_slots.setter
    def _scalar_bar_slots(self, value: set[int]) -> None:
        """Set the scalar bar slots of the active renderer."""
        self.renderer._scalar_bar_slots = value

    @property
    def _scalar_bar_slot_lookup(self) -> dict[str, int]:
        """Return the scalar bar slot lookup of the active renderer."""
        return self.renderer._scalar_bar_slot_lookup

    @_scalar_bar_slot_lookup.setter
    def _scalar_bar_slot_lookup(self, value: dict[str, int]) -> None:
        self.renderer._scalar_bar_slot_lookup = value

    @property
    def scale(self) -> list[float]:  # numpydoc ignore=RT01
        """Return the scaling of the active renderer."""
        return self.renderer.scale

    @scale.setter
    def scale(self, scale: list[float]) -> None:
        self.renderer.set_scale(*scale)

    @property
    def camera_position(self) -> CameraPosition:  # numpydoc ignore=RT01
        """Set or return the camera position of the active render window.

        Examples
        --------
        Return the camera's position as a :class:`~pyvista.CameraPosition` object.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> mesh = examples.download_bunny_coarse()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh, show_edges=True, reset_camera=True)
        >>> cpos = pl.camera_position

        Show the camera position. This implicitly calls ``repr(cpos)``.

        >>> cpos
        CameraPosition(position=(0.0243, 0.0336, 0.9446),
                       focal_point=(0.0243, 0.0336, -0.02225),
                       viewup=(0.0, 1.0, 0.0))

        Create a new :class:`~pyvista.CameraPosition` object by copy/pasting the ``repr`` and
        prepending the pyvista module, that is, ``pv.``.

        >>> new_cpos = pv.CameraPosition(
        ...     position=(0.0243, 0.0336, 0.9446),
        ...     focal_point=(0.0243, 0.0336, -0.02225),
        ...     viewup=(0.0, 1.0, 0.0),
        ... )

        Set the :attr:`camera_position` with this new object.

        >>> pl.camera_position = new_cpos

        Use ``print`` or ``str`` to obtain a list representation instead.

        >>> print(cpos)
        [(0.02430, 0.0336, 0.9446),
         (0.02430, 0.0336, -0.02225),
         (0.0, 1.0, 0.0)]

        Reposition it via a list of tuples.

        >>> pl.camera_position = [
        ...     (0.3914, 0.4542, 0.767),
        ...     (0.0243, 0.0336, -0.0222),
        ...     (-0.2148, 0.8998, -0.3796),
        ... ]
        >>> pl.show()

        Set the camera position using a string and look at the ``'xy'`` plane.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh, show_edges=True)
        >>> pl.camera_position = 'xy'
        >>> pl.show()

        Set the camera position using a string and look at the ``'zy'`` plane.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh, show_edges=True)
        >>> pl.camera_position = 'zy'
        >>> pl.show()

        For more examples, see :ref:`cameras_api`.

        """
        return self.renderer.camera_position

    @camera_position.setter
    def camera_position(self, camera_location: CameraPositionOptions) -> None:
        self.renderer.camera_position = camera_location

    @property
    def background_color(self) -> Color:  # numpydoc ignore=RT01
        """Return the background color of the active render window.

        Examples
        --------
        Set the background color to ``"pink"`` and plot it.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Cube(), show_edges=True)
        >>> pl.background_color = 'pink'
        >>> pl.background_color
        Color(name='pink', hex='#ffc0cbff', opacity=255)
        >>> pl.show()

        """
        return self.renderers.active_renderer.background_color

    @background_color.setter
    def background_color(self, color: ColorLike | None) -> None:
        self.set_background(color)

    @property
    def window_size(self) -> list[int]:  # numpydoc ignore=RT01
        """Return the render window size in ``(width, height)``.

        Examples
        --------
        Change the window size from ``200 x 200`` to ``400 x 400``.

        >>> import pyvista as pv
        >>> pl = pv.Plotter(window_size=[200, 200])
        >>> pl.window_size
        [200, 200]
        >>> pl.window_size = [400, 400]
        >>> pl.window_size
        [400, 400]

        """
        return list(self.render_window.GetSize())  # type: ignore[union-attr, ty:missing-union-attribute]

    @window_size.setter
    def window_size(self, window_size: Sequence[int]) -> None:
        self.render_window.SetSize(window_size[0], window_size[1])  # type: ignore[union-attr, ty:missing-union-attribute]
        self._window_size_unset = False
        self.render()

    @contextlib.contextmanager
    def window_size_context(
        self, window_size: Sequence[int] | None = None
    ) -> Generator[BasePlotter]:
        """Set the render window size in an isolated context.

        Parameters
        ----------
        window_size : sequence[int], optional
            Window size in pixels. Defaults to :attr:`pyvista.Plotter.window_size`.

        Examples
        --------
        Take two different screenshots with two different window sizes.

        >>> import pyvista as pv
        >>> pl = pv.Plotter(off_screen=True)
        >>> _ = pl.add_mesh(pv.Cube())
        >>> with pl.window_size_context((400, 400)):
        ...     pl.screenshot('/tmp/small_screenshot.png')  # doctest:+SKIP
        >>> with pl.window_size_context((1000, 1000)):
        ...     pl.screenshot('/tmp/big_screenshot.png')  # doctest:+SKIP

        """
        # No op if not set
        if window_size is None:
            yield self
            return
        # If render window is not current
        if self.render_window is None:
            warn_external('Attempting to set window_size on an unavailable render widow.')
            yield self
            return
        size_before = self.window_size
        if window_size is not None:
            self.window_size = window_size
        try:
            yield self
        finally:
            # Sometimes the render window is destroyed within the context
            # and re-setting will fail
            if self.render_window is not None:
                self.window_size = size_before

    @property
    def image_depth(self) -> NDArray[np.float32]:  # numpydoc ignore=RT01
        """Return a depth image representing current render window.

        Helper attribute for ``get_image_depth``.

        """
        return self.get_image_depth()

    def _check_rendered(self) -> None:
        """Check if the render window has been shown and raise an exception if not."""
        if not self._rendered:
            msg = (
                '\nThis plotter has not yet been set up and rendered '
                'with ``show()``.\n'
                'Consider setting ``off_screen=True`` '
                'for off screen rendering.\n'
            )
            raise RuntimeError(msg)

    def _check_has_ren_win(self) -> None:
        """Check if render window attribute exists and raise an exception if not."""
        if self.render_window is None:
            msg = 'Render window is not available.'
            raise RenderWindowUnavailable(msg)
        if not self.render_window.IsCurrent():
            msg = 'Render window is not current.'
            raise RenderWindowUnavailable(msg)

    def _make_render_window_current(self) -> None:
        if self.render_window is None:
            msg = 'Render window is not available.'
            raise RenderWindowUnavailable(msg)
        self.render_window.MakeCurrent()  # pragma: no cover

    def _enable_stereo_rendering(self, stereo_type: StereoType = StereoType.ANAGLYPH) -> None:
        """Enable stereo rendering.

        This method must be called before the window is realized.
        """
        if self.render_window is None:
            msg = 'The render window has been closed.'
            raise AttributeError(msg)
        if not self.render_window.GetNeverRendered():
            msg = 'Stereo rendering must be enabled before the window is realized.'
            raise RuntimeError(msg)
        self.render_window.SetStereoCapableWindow(1)
        self.render_window.SetStereoType(stereo_type.value)
        self.render_window.SetStereoRender(1)
        self.render_window.StereoUpdate()

    @property
    def image(self) -> NDArray[np.uint8]:  # numpydoc ignore=RT01
        """Return an image array of current render window.

        The image has an alpha channel when the plotter has a transparent background,
        which is set by the theme and by :meth:`screenshot`. With the ``'straight'`` and
        ``'premultiplied'`` options, reading the image renders the scene again over a
        black background; see :meth:`screenshot`.

        .. versionadded:: 0.50
            Support for the ``'straight'`` and ``'premultiplied'`` transparent
            backgrounds.

        .. versionchanged:: 0.50
            A :class:`RuntimeError` is raised instead of an
            :class:`AttributeError` when the plotter has not been rendered.

        Returns
        -------
        numpy.ndarray
            Image array of current render window.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter(off_screen=True)
        >>> _ = pl.add_mesh(pv.Cube())
        >>> pl.show()
        >>> pl.image  # doctest:+SKIP

        """
        if self.render_window is None and self.last_image is not None:
            return self.last_image

        self._check_rendered()
        self._check_has_ren_win()
        return self._image_with_background(self.image_transparent_background)

    def _image_with_background(
        self, transparent_background: _TransparentBackgroundOptions
    ) -> NDArray[np.uint8]:
        """Read the render window with a ``transparent_background`` option."""
        if transparent_background in ('straight', 'premultiplied'):
            image = self._image_over_black()
            return _unpremultiply_alpha(image) if transparent_background == 'straight' else image
        return self._read_image(ignore_alpha=not transparent_background)

    def _read_image(self, *, ignore_alpha: bool, front_buffer: bool = True) -> NDArray[np.uint8]:
        """Read the render window at the image scale."""
        render_window = cast('_vtk.vtkRenderWindow', self.render_window)

        # A modified title property makes VTK rescale the title for the tile scale
        if self.image_scale != 1:
            for bar in self.scalar_bars.values():
                bar.GetTitleTextProperty().Modified()

        return _read_window(
            render_window,
            scale=self.image_scale,
            ignore_alpha=ignore_alpha,
            front_buffer=front_buffer,
        )

    def _image_over_black(self) -> NDArray[np.uint8]:
        """Read the scene rendered over black as RGBA, with colors multiplied by alpha."""
        render_window = cast('_vtk.vtkRenderWindow', self.render_window)
        interactor = render_window.GetInteractor()
        render_enabled = interactor.GetEnableRender()
        swap_buffers = render_window.GetSwapBuffers()
        interactor.EnableRenderOn()
        renderers = list(self.renderers)
        states = [
            (
                renderer.GetBackground(),
                renderer.GetGradientBackground(),
                renderer.GetTexturedBackground(),
                renderer.GetUseFXAA(),
            )
            for renderer in renderers
        ]
        try:
            for renderer in renderers:
                renderer.SetBackground(0.0, 0.0, 0.0)
                renderer.SetGradientBackground(False)
                renderer.SetTexturedBackground(False)
                # FXAA smooths colors but not alpha, so it would blend the edges with black
                renderer.SetUseFXAA(False)
            # Keep the black render off the screen
            render_window.SwapBuffersOff()
            render_window.Render()
            # The back buffer averages multisamples in the same color space that translucent
            # surfaces are blended in, so every partially transparent color is multiplied by alpha
            image = self._read_image(ignore_alpha=False, front_buffer=False)
        finally:
            for renderer, (color, gradient, textured, fxaa) in zip(renderers, states, strict=True):
                renderer.SetBackground(color)
                renderer.SetGradientBackground(gradient)
                renderer.SetTexturedBackground(textured)
                renderer.SetUseFXAA(fxaa)
            render_window.SetSwapBuffers(swap_buffers)
            render_window.Render()
            interactor.SetEnableRender(render_enabled)
        image[image[..., 3] == 0, :3] = 0
        return image

    @property
    def image_scale(self) -> int:  # numpydoc ignore=RT01
        """Get or set the scale factor when saving a screenshot.

        This will scale up the screenshots taken of the render window to save a
        higher resolution image than what is rendered on screen.

        Image sizes will be the :py:attr:`window_size
        <pyvista.Plotter.window_size>` multiplied by this scale factor.

        Returns
        -------
        int
            Image scale factor.

        Examples
        --------
        Double the resolution of a screenshot.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Sphere())
        >>> pl.image_scale = 2
        >>> pl.screenshot('screenshot.png')  # doctest:+SKIP

        Set the image scale from ``Plotter``.

        >>> import pyvista as pv
        >>> pl = pv.Plotter(image_scale=2)
        >>> _ = pl.add_mesh(pv.Sphere())
        >>> pl.screenshot('screenshot.png')  # doctest:+SKIP

        """
        return self._image_scale

    @image_scale.setter
    def image_scale(self, value: int) -> None:
        value = int(value)
        if value < 1:
            msg = 'Scale factor must be a positive integer.'
            raise ValueError(msg)
        self._image_scale = value

    @contextlib.contextmanager
    def image_scale_context(self, scale: int | None = None) -> Generator[BasePlotter]:
        """Set the image scale in an isolated context.

        Parameters
        ----------
        scale : int, optional
            Integer scale factor. Defaults to :attr:`pyvista.Plotter.image_scale`.

        """
        scale_before = self.image_scale
        if scale is not None:
            self.image_scale = scale
        try:
            yield self
        finally:
            self.image_scale = scale_before

    def render(self) -> None:
        """Render the main window.

        Will not render until ``show`` has been called, nor while the
        render window interactor has rendering disabled.

        Any render callbacks added with
        :func:`add_on_render_callback() <pyvista.Plotter.add_on_render_callback>`
        and the ``render_event=False`` option set will still execute on any call.

        Examples
        --------
        Render scene changes while keeping the plotter open.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> mesh = pv.Sphere()
        >>> _ = pl.add_mesh(mesh)
        >>> text_actor = pl.add_text("Pressing 'q' will shrink the sphere")
        >>> pl.show(auto_close=False)  # doctest:+SKIP
        >>> mesh.points *= 0.5  # doctest:+SKIP
        >>> pl.remove_actor(text_actor)  # doctest:+SKIP
        >>> pl.show(auto_close=True)  # doctest:+SKIP

        """
        if (
            self.render_window is not None
            and not self._first_time
            and not self._suppress_rendering
        ):
            self.renderers.on_plotter_render()
            if self._interactor_render_enabled():
                log.debug('Rendering')
                self.render_window.Render()
                self._rendered = True
        for callback in self._on_render_callbacks:
            callback(self)

    def _interactor_render_enabled(self) -> bool:
        """Return whether the render window interactor allows rendering."""
        # The stubs say non-None, but a window without an interactor returns None
        interactor: _vtk.vtkRenderWindowInteractor | None = cast(
            '_vtk.vtkRenderWindow', self.render_window
        ).GetInteractor()
        return interactor is None or bool(interactor.GetEnableRender())

    @contextlib.contextmanager
    def _interactor_render_on(self) -> Generator[None]:
        """Allow rendering even while the render window interactor has rendering disabled."""
        if self.render_window is None or self._interactor_render_enabled():
            yield
            return
        interactor = self.render_window.GetInteractor()
        interactor.EnableRenderOn()
        try:
            yield
        finally:
            interactor.EnableRenderOff()

    def _render_requested(self) -> None:
        """Render even while the render window interactor has rendering disabled."""
        with self._interactor_render_on():
            self.render()

    def add_on_render_callback(
        self,
        callback: Callable[[BasePlotter], None],
        *,
        render_event: bool = False,
    ) -> None:
        """Add a method to be called post-render.

        Parameters
        ----------
        callback : callable
            The callback method to run post-render. This takes a single
            argument which is the plotter object.

        render_event : bool, default: False
            If ``True``, associate with all VTK RenderEvents. Otherwise, the
            callback is only handled on a successful ``render()`` from the
            PyVista plotter directly.

        """
        if render_event:
            for renderer in self.renderers:
                renderer.AddObserver(_vtk.vtkCommand.RenderEvent, lambda *_: callback(self))
        else:
            self._on_render_callbacks.add(callback)

    def clear_on_render_callbacks(self) -> None:
        """Clear all callback methods previously registered with ``render()``."""
        for renderer in self.renderers:
            renderer.RemoveObservers(_vtk.vtkCommand.RenderEvent)
        self._on_render_callbacks = set()

    @_wraps(RenderWindowInteractor.add_key_event)
    def add_key_event(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap RenderWindowInteractor.add_key_event."""
        if self.iren is not None:
            self.iren.add_key_event(*args, **kwargs)

    @_wraps(RenderWindowInteractor.add_timer_event)
    def add_timer_event(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap RenderWindowInteractor.add_timer_event."""
        if self.iren is not None:
            self.iren.add_timer_event(*args, **kwargs)

    @_wraps(RenderWindowInteractor.clear_events_for_key)
    def clear_events_for_key(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap RenderWindowInteractor.clear_events_for_key."""
        if self.iren is not None:
            self.iren.clear_events_for_key(*args, **kwargs)

    def store_mouse_position(self, *args) -> None:  # noqa: ARG002  # numpydoc ignore=PR01
        """Store mouse position."""
        self.mouse_position = self._get_iren_not_none().get_event_position()

    def store_click_position(self, *args) -> None:  # noqa: ARG002  # numpydoc ignore=PR01
        """Store click position in viewport coordinates."""
        self.click_position = self._get_iren_not_none().get_event_position()
        self.mouse_position = self.click_position

    def track_mouse_position(self) -> None:
        """Keep track of the mouse position.

        This will potentially slow down the interactor. No callbacks
        supported here - use
        :func:`pyvista.Plotter.track_click_position` instead.

        """
        self._get_iren_not_none().track_mouse_position(self.store_mouse_position)

    def untrack_mouse_position(self) -> None:
        """Stop tracking the mouse position."""
        self._get_iren_not_none().untrack_mouse_position()

    @_wraps(RenderWindowInteractor.track_click_position)
    def track_click_position(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap RenderWindowInteractor.track_click_position."""
        self._get_iren_not_none().track_click_position(*args, **kwargs)

    @_wraps(RenderWindowInteractor.untrack_click_position)
    def untrack_click_position(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Stop tracking the click position."""
        self._get_iren_not_none().untrack_click_position(*args, **kwargs)

    @property
    def pickable_actors(self) -> list[_vtk.vtkProp]:  # numpydoc ignore=RT01
        """Return or set the pickable actors.

        When setting, this will be the list of actors to make
        pickable. All actors not in the list will be made unpickable.
        If ``actors`` is ``None``, all actors will be made unpickable.

        Returns
        -------
        list[:vtk:`vtkProp`]
            List of actors.

        Examples
        --------
        Add two actors to a :class:`pyvista.Plotter`, make one
        pickable, and then list the pickable actors.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> sphere_actor = pl.add_mesh(pv.Sphere())
        >>> cube_actor = pl.add_mesh(pv.Cube(), pickable=False, style='wireframe')
        >>> len(pl.pickable_actors)
        1

        Set the pickable actors to both actors.

        >>> pl.pickable_actors = [sphere_actor, cube_actor]
        >>> len(pl.pickable_actors)
        2

        Set the pickable actors to ``None``.

        >>> pl.pickable_actors = None
        >>> len(pl.pickable_actors)
        0

        """
        return [
            actor
            for renderer in self.renderers
            for actor in renderer.actors.values()
            if actor.GetPickable()
        ]

    @pickable_actors.setter
    def pickable_actors(self, actors: _vtk.vtkActor | list[_vtk.vtkActor] | None = None) -> None:
        actors = [] if actors is None else actors
        if isinstance(actors, _vtk.vtkActor):
            actors = [actors]

        if not all(isinstance(actor, _vtk.vtkActor) for actor in actors):
            msg = (
                f'Expected a vtkActor instance or a list of vtkActors, got '
                f'{[type(actor) for actor in actors]} instead.'
            )
            raise TypeError(msg)

        for renderer in self.renderers:
            for actor in renderer.actors.values():
                actor.SetPickable(actor in actors)

    def _prep_for_close(self) -> None:
        """Make sure a screenshot is acquired before closing.

        This doesn't actually close anything. It just preps the plotter for
        closing.
        """
        # Grab screenshot right before renderer closes
        self.last_image = self.screenshot(True, return_img=True, render=False)
        self.last_image_depth = self.get_image_depth()

    def increment_point_size_and_line_width(self, increment: float) -> None:
        """Increment point size and line width of all actors.

        For every actor in the scene, increment both its point size
        and line width by the given value.

        Parameters
        ----------
        increment : float
            Amount to increment point size and line width.

        Examples
        --------
        Increase the point size and line width for every actor.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> point_actor = pl.add_points(pv.PointSet([(0.0, 0.0, 0.0)]), point_size=10)
        >>> line_actor = pl.add_mesh(pv.Line(), line_width=2)
        >>> pl.increment_point_size_and_line_width(3)
        >>> point_actor.prop.point_size
        13.0
        >>> line_actor.prop.line_width
        5.0

        """
        for renderer in self.renderers:
            if renderer._actors is None:  # the renderer has been closed
                continue
            for actor in renderer._actors:
                if hasattr(actor, 'GetProperty'):
                    prop = actor.GetProperty()  # type: ignore[ty:not-callable]
                    if hasattr(prop, 'SetPointSize'):
                        prop.SetPointSize(prop.GetPointSize() + increment)
                    if hasattr(prop, 'SetLineWidth'):
                        prop.SetLineWidth(prop.GetLineWidth() + increment)
        self.render()

    def zoom_camera(self, value: float | Literal['tight']) -> None:
        """Zoom of the camera and render.

        Parameters
        ----------
        value : float or str
            Zoom of the camera. If a float, must be greater than 0. Otherwise,
            if a string, must be ``"tight"``. If tight, the plot will be zoomed
            such that the actors fill the entire viewport.

        """
        self.camera.zoom(value)
        self.render()

    def reset_key_events(self) -> None:
        """Reset all of the key press events to their defaults."""
        if self.iren is None:
            return

        self.iren.clear_key_event_callbacks()

        self.add_key_event('q', self._prep_for_close)  # Add no matter what
        b_left_down_callback = lambda: self.iren.add_observer(  # type: ignore[ty:missing-union-attribute]
            'LeftButtonPressEvent',
            self.left_button_down,
        )
        self.add_key_event('b', b_left_down_callback)
        self.add_key_event('v', lambda: self.isometric_view_interactive())  # noqa: PLW0108
        self.add_key_event('C', lambda: self.enable_cell_picking())  # noqa: PLW0108
        self.add_key_event('Up', lambda: self.zoom_camera(1.05))
        self.add_key_event('Down', lambda: self.zoom_camera(0.95))
        self.add_key_event('plus', lambda: self.increment_point_size_and_line_width(1))
        self.add_key_event('minus', lambda: self.increment_point_size_and_line_width(-1))

    @_wraps(RenderWindowInteractor.key_press_event)
    def key_press_event(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap RenderWindowInteractor.key_press_event."""
        self._get_iren_not_none().key_press_event(*args, **kwargs)

    def left_button_down(self, *args) -> None:  # noqa: ARG002  # numpydoc ignore=PR01
        """Register the event for a left button down click."""
        attr = 'GetRenderFramebuffer'
        if (
            hasattr(renwin := self.render_window, attr)
            and not getattr(renwin, attr)().GetFBOIndex()
        ):
            # must raise a runtime error as this causes a segfault on VTK9
            msg = 'Invoking helper with no framebuffer'
            raise ValueError(msg)

        # Get 2D click location on window
        click_pos = self._get_iren_not_none().get_event_position()

        # Get corresponding click location in the 3D plot
        picker = _vtk.vtkWorldPointPicker()
        picker.Pick(click_pos[0], click_pos[1], 0, self.renderer)
        self.pickpoint = np.asarray(picker.GetPickPosition()).reshape((-1, 3))
        if np.any(np.isnan(self.pickpoint)):
            self.pickpoint[:] = 0

    @_wraps(RenderWindowInteractor.enable_trackball_style)
    def enable_trackball_style(self) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap RenderWindowInteractor.enable_trackball_style."""
        self._get_iren_not_none().enable_trackball_style()

    @_wraps(RenderWindowInteractor.enable_interactor_style)
    def enable_interactor_style(
        self, style: str | None = None
    ) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap RenderWindowInteractor.enable_interactor_style."""
        self._get_iren_not_none().enable_interactor_style(style)

    @_wraps(RenderWindowInteractor.enable_custom_trackball_style)
    def enable_custom_trackball_style(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap RenderWindowInteractor.enable_custom_trackball_style."""
        self._get_iren_not_none().enable_custom_trackball_style(*args, **kwargs)

    @_wraps(RenderWindowInteractor.enable_trackball_actor_style)
    def enable_trackball_actor_style(self) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap RenderWindowInteractor.enable_trackball_actor_style."""
        self._get_iren_not_none().enable_trackball_actor_style()

    @_wraps(RenderWindowInteractor.enable_image_style)
    def enable_image_style(self) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap RenderWindowInteractor.enable_image_style."""
        self._get_iren_not_none().enable_image_style()

    @_wraps(RenderWindowInteractor.enable_joystick_style)
    def enable_joystick_style(self) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap RenderWindowInteractor.enable_joystick_style."""
        self._get_iren_not_none().enable_joystick_style()

    @_wraps(RenderWindowInteractor.enable_joystick_actor_style)
    def enable_joystick_actor_style(self) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap RenderWindowInteractor.enable_joystick_actor_style."""
        self._get_iren_not_none().enable_joystick_actor_style()

    @_wraps(RenderWindowInteractor.enable_zoom_style)
    def enable_zoom_style(self) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap RenderWindowInteractor.enable_zoom_style."""
        self._get_iren_not_none().enable_zoom_style()

    @_wraps(RenderWindowInteractor.enable_terrain_style)
    def enable_terrain_style(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap RenderWindowInteractor.enable_terrain_style."""
        self._get_iren_not_none().enable_terrain_style(*args, **kwargs)

    @_wraps(RenderWindowInteractor.enable_rubber_band_style)
    def enable_rubber_band_style(self) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap RenderWindowInteractor.enable_rubber_band_style."""
        self._get_iren_not_none().enable_rubber_band_style()

    @_wraps(RenderWindowInteractor.enable_rubber_band_2d_style)
    def enable_rubber_band_2d_style(self) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap RenderWindowInteractor.enable_rubber_band_2d_style."""
        self._get_iren_not_none().enable_rubber_band_2d_style()

    @_wraps(RenderWindowInteractor.enable_2d_style)
    def enable_2d_style(self) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap RenderWindowInteractor.enable_2d_style."""
        self._get_iren_not_none().enable_2d_style()

    def enable_stereo_render(self) -> None:
        """Enable anaglyph stereo rendering.

        Disable this with :func:`disable_stereo_render
        <Plotter.disable_stereo_render>`

        Examples
        --------
        Enable stereo rendering to show a cube as an anaglyph image.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Cube())
        >>> pl.enable_stereo_render()
        >>> pl.show()

        """
        if self.render_window is not None:
            self.render_window.SetStereoTypeToAnaglyph()
            self.render_window.StereoRenderOn()

    def disable_stereo_render(self) -> None:
        """Disable anaglyph stereo rendering.

        Enable again with :func:`enable_stereo_render
        <Plotter.enable_stereo_render>`

        Examples
        --------
        Enable and then disable stereo rendering. It should show a simple cube.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Cube())
        >>> pl.enable_stereo_render()
        >>> pl.disable_stereo_render()
        >>> pl.show()

        """
        if self.render_window is not None:
            self.render_window.StereoRenderOff()

    def hide_axes_all(self) -> None:
        """Hide the axes orientation widget in all renderers.

        Examples
        --------
        Hide the axes orientation widget in every renderer of a two-panel plot.

        >>> import pyvista as pv
        >>> pl = pv.Plotter(shape=(1, 2))
        >>> _ = pl.add_mesh(pv.Cube())
        >>> pl.subplot(0, 1)
        >>> _ = pl.add_mesh(pv.Sphere())
        >>> pl.show_axes_all()
        >>> pl.hide_axes_all()
        >>> pl.close()

        """
        for renderer in self.renderers:
            renderer.hide_axes()

    def show_axes_all(self) -> None:
        """Show the axes orientation widget in all renderers.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>>
        >>> mesh = examples.load_globe()
        >>> texture = examples.load_globe_texture()
        >>>
        >>> # create multi-window plot (1 row, 2 columns)
        >>> pl = pv.Plotter(shape=(1, 2))
        >>>
        >>> # activate subplot 1 and add a mesh
        >>> pl.subplot(0, 0)
        >>> _ = pl.add_mesh(mesh, texture=texture)
        >>>
        >>> # activate subplot 2 and add a mesh
        >>> pl.subplot(0, 1)
        >>> _ = pl.add_mesh(examples.load_airplane())
        >>>
        >>> # show the axes orientation widget in all subplots
        >>> pl.show_axes_all()
        >>>
        >>> # display the window
        >>> pl.show()

        """
        for renderer in self.renderers:
            renderer.show_axes()

    def isometric_view_interactive(self) -> None:
        """Set the current interactive render window to isometric view."""
        interactor = self._get_iren_not_none().get_interactor_style()
        # VTK types the getter as non-optional, but it returns None before the
        # first interaction, and otherwise the PyVista renderer it was given.
        renderer = cast('Renderer | None', interactor.GetCurrentRenderer())
        if renderer is None:
            renderer = self.renderer
        renderer.view_isometric()

    def update(self, stime: int = 1, *, force_redraw: bool = True) -> None:
        """Update window, redraw, process messages query.

        Parameters
        ----------
        stime : int, default: 1
            Duration of timer that interrupt :vtk:`vtkRenderWindowInteractor`
            in milliseconds.

        force_redraw : bool, default: True
            Call ``render`` immediately.

        """
        if stime <= 0:
            stime = 1

        curr_time = time.time()
        Plotter.last_update_time = min(Plotter.last_update_time, curr_time)

        if self.iren is not None:
            update_rate = self.iren.get_desired_update_rate()
            if (curr_time - Plotter.last_update_time) > (1.0 / update_rate):
                # Allow interaction for a brief moment during interactive updating
                # Use the non-blocking ProcessEvents method.
                self.iren.process_events()
                # Rerender
                self.render()
                Plotter.last_update_time = curr_time
                return

        if force_redraw:
            self.render()

    def add_composite(
        self,
        dataset: MultiBlock[Any],
        *,
        color: ColorLike | None = None,
        style: StyleOptions | None = None,
        scalars: str | None = None,
        clim: Sequence[float] | None = None,
        show_edges: bool | None = None,
        edge_color: ColorLike | None = None,
        point_size: float | None = None,
        line_width: float | None = None,
        opacity: float | None = 1.0,
        flip_scalars: bool = False,
        lighting: bool | None = None,
        n_colors: int = 256,
        interpolate_before_map: bool | None = True,
        cmap: ColormapOptions | LookupTable | None = None,
        label: str | None = None,
        reset_camera: bool | None = None,
        scalar_bar_args: ScalarBarArgs | None = None,
        show_scalar_bar: bool | None = None,
        multi_colors: bool | str | cycler.Cycler[str, ColorLike] | Sequence[ColorLike] = False,
        name: str | None = None,
        render_points_as_spheres: bool | None = None,
        render_lines_as_tubes: bool | None = None,
        smooth_shading: bool | None = None,
        split_sharp_edges: bool | None = None,
        ambient: float | None = None,
        diffuse: float | None = None,
        specular: float | None = None,
        specular_power: float | None = None,
        nan_color: ColorLike | None = None,
        nan_opacity: float = 1.0,
        culling: CullingOptions | bool | None = None,
        rgb: bool | None = None,
        below_color: ColorLike | None = None,
        above_color: ColorLike | None = None,
        annotations: dict[float, str] | None = None,
        pickable: bool = True,
        preference: PointLiteral | CellLiteral = 'point',
        log_scale: bool = False,
        pbr: bool | None = None,
        metallic: float | None = None,
        roughness: float | None = None,
        render: bool = True,
        static: bool = False,
        component: int | None = None,
        color_missing_with_nan: bool = False,
        copy_mesh: bool = False,
        show_vertices: bool | None = None,
        edge_opacity: float | None = None,
        force_opaque: bool = False,
        **kwargs,
    ) -> tuple[Actor, CompositePolyDataMapper]:
        """Add a composite dataset to the plotter.

        Parameters
        ----------
        dataset : pyvista.MultiBlock
            A :class:`pyvista.MultiBlock` dataset.

        color : ColorLike, default: :attr:`pyvista.plotting.themes.Theme.color`
            Use to make the entire mesh have a single solid color.
            Either a string, RGB list, or hex color string. For example:
            ``color='white'``, ``color='w'``, ``color=[1.0, 1.0, 1.0]``, or
            ``color='#FFFFFF'``. Color will be overridden if scalars are
            specified. To color each element of the composite dataset
            individually, you will need to iteratively call ``add_mesh`` for
            each sub-dataset.

        style : str, default: 'wireframe'
            Visualization style of the mesh. One of the following:
            ``style='surface'``, ``style='wireframe'``, ``style='points'``.
            Defaults to ``'surface'``. Note that ``'wireframe'`` only shows a
            wireframe of the outer geometry.

        scalars : str, optional
            Scalars used to "color" the points or cells of the dataset.
            Accepts only a string name of an array that is present on the
            composite dataset.

        clim : sequence[float], optional
            Two item color bar range for scalars. Defaults to minimum and
            maximum of scalars array, or ``(max, max)`` when they differ only
            by floating-point rounding and ``below_color`` is not set.
            Example: ``[-1, 2]``. ``rng`` is also an accepted alias for this.

        show_edges : bool, optional
            Shows the edges of a mesh. Does not apply to a wireframe
            representation.

            Defaults to :attr:`pyvista.global_theme.show_edges
            <pyvista.plotting.themes.Theme.show_edges>`.

        edge_color : ColorLike, optional
            The solid color to give the edges when ``show_edges=True``.
            Either a string, RGB list, or hex color string.

            Defaults to :attr:`pyvista.global_theme.edge_color
            <pyvista.plotting.themes.Theme.edge_color>`.

        point_size : float, default: 5.0
            Point size of any points in the dataset plotted. Also
            applicable when style='points', expressed in screen units.
            Must be in the range ``[0.0, inf)``.

        line_width : float, optional
            Thickness of lines. Only valid for wireframe and surface
            representations, expressed in screen units. Must be in the
            range ``[0.0, inf)``.

        opacity : float, default: 1.0
            Opacity of the mesh. A single float value that will be applied
            globally opacity of the mesh and uniformly applied everywhere.
            Must be in the range ``[0.0, 1.0]``. A value of ``1.0`` is totally
            opaque and ``0.0`` is completely transparent.

        flip_scalars : bool, default: False
            Flip direction of ``cmap``. Most colormaps allow ``*_r``
            suffix to do this as well.

        lighting : bool, default: True
            Enable or disable view direction lighting.

        n_colors : int, default: 256
            Number of colors to use when displaying scalars. The scalar bar
            will also have this many colors.

        interpolate_before_map : bool, default: True
            Enabling makes for a smoother scalars display. When ``False``,
            OpenGL will interpolate the mapped colors which can result in
            showing colors that are not present in the color map.

        cmap : str | list | LookupTable, default: :attr:`pyvista.plotting.themes.Theme.cmap`
            If a string, this is the name of the ``matplotlib`` colormap to use
            when mapping the ``scalars``. See :ref:`named_colormaps` for supported
            colormaps.
            Only applicable for when displaying ``scalars``.
            ``colormap`` is also an accepted alias
            for this. If ``colorcet`` or ``cmocean`` are installed, their
            colormaps can be specified by name.

            You can also specify a list of colors to override an existing
            colormap with a custom one. For example, to create a three color
            colormap you might specify ``['green', 'red', 'blue']``.

            This parameter also accepts a :class:`pyvista.LookupTable`. If this
            is set, all parameters controlling the color map like ``n_colors``
            will be ignored.

        label : str, optional
            String label to use when adding a legend to the scene with
            :func:`pyvista.Plotter.add_legend`.

        reset_camera : bool, optional
            Reset the camera after adding this mesh to the scene. The default
            setting is ``None``, where the camera is only reset if this plotter
            has already been shown. If ``False``, the camera is not reset
            regardless of the state of the ``Plotter``. When ``True``, the
            camera is always reset.

        scalar_bar_args : dict, optional
            Dictionary of keyword arguments to pass when adding the
            scalar bar to the scene. For options, see
            :func:`pyvista.Plotter.add_scalar_bar`.

        show_scalar_bar : bool
            If ``False``, a scalar bar will not be added to the
            scene. Defaults to ``True`` unless ``rgba=True``.

        multi_colors : bool | str | cycler.Cycler | sequence[ColorLike], default: False
            Color each block by a solid color using a custom cycler.

            If ``True``, the default 'matplotlib' color cycler is used.

            See :func:`set_color_cycler<Plotter.set_color_cycler>` for usage of
            custom color cyclers.

        name : str, optional
            The name for the added mesh/actor so that it can be easily
            updated. If an actor of this name already exists in the
            rendering window, it will be replaced by the new actor.

        render_points_as_spheres : bool, default: False
            Render points as spheres rather than dots.

        render_lines_as_tubes : bool, default: False
            Show lines as thick tubes rather than flat lines. Control
            the width with ``line_width``.

        smooth_shading : bool, default: :attr:`pyvista.plotting.themes.Theme.smooth_shading`
            Enable smooth shading when ``True`` using the Phong shading
            algorithm. When ``False``, uses flat shading. Automatically
            enabled when ``pbr=True``. See :ref:`shading_example`.

        split_sharp_edges : bool, default: False
            Split sharp edges exceeding 30 degrees when plotting with smooth
            shading. Control the angle with the optional keyword argument
            ``feature_angle``. By default this is ``False`` unless overridden
            by the global or plotter theme. Note that enabling this will
            create a copy of the input mesh within the plotter. See
            :ref:`shading_example`.

        ambient : float, default: 0.0
            When lighting is enabled, this is the amount of light that
            reaches the actor when not directed at the light source
            emitted from the viewer. Must be in the range ``[0.0, 1.0]``.
            A value of ``0.0`` adds no ambient light and ``1.0`` lights every
            surface fully, regardless of where the light is.

        diffuse : float, default: 1.0
            The diffuse lighting coefficient. Must be in the range
            ``[0.0, 1.0]``. A value of ``0.0`` reflects no light from the
            light source and ``1.0`` reflects the full amount.

        specular : float, default: 0.0
            The specular lighting coefficient. Must be in the range
            ``[0.0, 1.0]``. A value of ``0.0`` has no highlight and ``1.0``
            has a full-intensity one.

        specular_power : float, default: 1.0
            The specular power. Must be in the range ``[0.0, 128.0]``. A
            value of ``0.0`` spreads the highlight over the whole surface and
            ``128.0`` concentrates it into a small, sharp spot.

        nan_color : ColorLike, default: :attr:`pyvista.plotting.themes.Theme.nan_color`
            The color to use for all ``NaN`` values in the plotted
            scalar array.

        nan_opacity : float, default: 1.0
            Opacity of ``NaN`` values. Should be between 0 and 1.

        culling : str, bool, default: False
            Does not render faces that are culled. This can be helpful for
            dense surface meshes, especially when edges are visible, but can
            cause flat meshes to be partially displayed. One of the following:

            * ``True`` - Enable backface culling
            * ``"b"`` - Enable backface culling
            * ``"back"`` - Enable backface culling
            * ``"backface"`` - Enable backface culling
            * ``"f"`` - Enable frontface culling
            * ``"front"`` - Enable frontface culling
            * ``"frontface"`` - Enable frontface culling
            * ``False`` - Disable both backface and frontface culling

        rgb : bool, default: False
            If an 2 dimensional array is passed as the scalars, plot
            those values as RGB(A) colors. ``rgba`` is also an
            accepted alias for this. Opacity (the A) is optional. If
            a scalars array ending with ``"_rgb"`` or ``"_rgba"`` is passed,
            the default becomes ``True``. This can be overridden by setting
            this parameter to ``False``.

        below_color : ColorLike, optional
            Solid color for values below the scalars range
            (``clim``). This will automatically set the scalar bar
            ``below_label`` to ``'below'``.

        above_color : ColorLike, optional
            Solid color for values below the scalars range
            (``clim``). This will automatically set the scalar bar
            ``above_label`` to ``'above'``.

        annotations : dict, optional
            Pass a dictionary of annotations. Keys are the float
            values in the scalars range to annotate on the scalar bar
            and the values are the string annotations.

        pickable : bool, default: True
            Set whether this actor is pickable.

        preference : str, default: 'point'
            For each block, when ``block.n_points == block.n_cells`` and
            setting scalars, this parameter sets how the scalars will be mapped
            to the mesh. For example, when ``'point'`` the scalars will be
            associated with the mesh points if available. Can be either
            ``'point'`` or ``'cell'``.

        log_scale : bool, default: False
            Use log scale when mapping data to colors. Scalars less
            than zero are mapped to the smallest representable
            positive float.

        pbr : bool, default: False
            Enable physics based rendering (PBR) if the mesh is
            ``PolyData``. Use the ``color`` argument to set the base
            color.

        metallic : float, default: 0.0
            This parameter is only used by PBR interpolation. Must be in
            the range ``[0.0, 1.0]``. A value of ``0.0`` is a non-metal such
            as plastic and ``1.0`` is a bare metal; values in between are
            valid but uncommon for a real material.

        roughness : float, default: 0.5
            A glossy material has reflections and a high specular part.
            This parameter is only used by PBR interpolation. Must be in
            the range ``[0.0, 1.0]``. A value of ``0.0`` is glossy and
            ``1.0`` is rough.

        render : bool, default: True
            Force a render when ``True``.

        static : bool, default: False
            If ``True``, the mapper assumes the input data is static and skips
            checking its input pipeline for updates when rendering. The mapper's
            input may still be replaced explicitly. Keeping the topology unchanged
            between replacements may allow the rendering backend to reuse index
            buffers while updating vertex attributes.

            .. versionadded:: 0.49

        component : int, optional
            Set component of vector valued scalars to plot. Must be
            nonnegative, if supplied. If ``None``, the magnitude of
            the vector is plotted.

        color_missing_with_nan : bool, default: False
            Color any missing values with the ``nan_color``. This is useful
            when not all blocks of the composite dataset have the specified
            ``scalars``.

        copy_mesh : bool, default: False
            If ``True``, a copy of the mesh will be made before adding it to
            the plotter. This is useful if for example, you would like to add the same
            mesh to a plotter multiple times and display different
            scalars. Setting ``copy_mesh`` to ``False`` is necessary if you
            would like to update the mesh after adding it to the plotter and
            have these updates rendered, for example, by changing the active scalars or
            through an interactive widget.

        show_vertices : bool, optional
            When ``style`` is not ``'points'``, render the external surface
            vertices. The following optional keyword arguments may be used to
            control the style of the vertices:

            * ``vertex_color`` - The color of the vertices
            * ``vertex_style`` - Change style to ``'points_gaussian'``
            * ``vertex_opacity`` - Control the opacity of the vertices

        edge_opacity : float, optional
            Edge opacity of the mesh. A single float value that will be applied globally
            edge opacity of the mesh and uniformly applied everywhere. Must be in the
            range ``[0.0, 1.0]``. A value of ``1.0`` is totally opaque and ``0.0`` is
            completely transparent.

            .. note::
                ``edge_opacity`` uses ``SetEdgeOpacity`` as the underlying method which
                requires VTK version 9.3 or higher. If ``SetEdgeOpacity`` is not
                available, ``edge_opacity`` is set to 1.

        force_opaque : bool, default: False
            Whether to force the returned actor to be opaque. Can be useful for web visualization
            with ``culling = "front"`` and ``opacity`` smaller than 1.
            See https://github.com/Kitware/trame-vtk/issues/105 for more details.

            .. versionadded:: 0.48

        **kwargs : dict, optional
            Optional keyword arguments.

        Returns
        -------
        pyvista.Actor
            Actor of the composite dataset.

        pyvista.CompositePolyDataMapper
            Composite PolyData mapper.

        Examples
        --------
        Add a sphere and a cube as a multiblock dataset to a plotter and then
        change the visibility and color of the blocks.

        Note index ``1`` and ``2`` are used to access the individual blocks of
        the composite dataset. This is because the :class:`pyvista.MultiBlock`
        is the root node of the "tree" and is index ``0``. This allows you to
        access individual blocks or the entire composite dataset itself in the
        case of multiple nested composite datasets.

        >>> import pyvista as pv
        >>> dataset = pv.MultiBlock([pv.Cube(), pv.Sphere(center=(0, 0, 1))])
        >>> pl = pv.Plotter()
        >>> actor, mapper = pl.add_composite(dataset)
        >>> mapper.block_attr[1].color = 'b'
        >>> mapper.block_attr[1].opacity = 0.5
        >>> mapper.block_attr[2].color = 'r'
        >>> pl.show()

        """
        if not isinstance(dataset, _vtk.vtkCompositeDataSet):
            msg = f'Invalid type ({type(dataset)}). Must be a composite dataset.'  # type: ignore[unreachable]
            raise TypeError(msg)
        # always convert
        dataset = dataset.as_polydata_blocks(copy=copy_mesh)
        self.mesh = dataset  # for legacy behavior

        # Parse arguments
        (
            scalar_bar_args,
            split_sharp_edges,
            show_scalar_bar,
            feature_angle,
            render_points_as_spheres,
            _point_shape,
            smooth_shading,
            clim,
            cmap,
            culling,
            name,
            nan_color,
            _texture,
            rgb,
            interpolation,
            remove_existing_actor,
            vertex_color,
            vertex_style,
            vertex_opacity,
        ) = _common_arg_parser(
            dataset=dataset,
            theme=self._theme,
            n_colors=n_colors,
            scalar_bar_args=scalar_bar_args,
            split_sharp_edges=split_sharp_edges,
            show_scalar_bar=show_scalar_bar,
            render_points_as_spheres=render_points_as_spheres,
            point_shape=None,
            smooth_shading=smooth_shading,
            pbr=pbr,
            clim=clim,
            cmap=cmap,
            culling=culling,
            name=name,
            nan_color=nan_color,
            nan_opacity=nan_opacity,
            texture=None,
            rgb=rgb,
            style=style,
            **kwargs,
        )
        if show_vertices is None:
            show_vertices = self._theme.show_vertices

        # Compute surface normals if using smooth shading
        if smooth_shading:
            dataset = dataset._compute_normals(
                cell_normals=False,
                split_vertices=True,
                feature_angle=feature_angle,
            )

        mapper = CompositePolyDataMapper(
            dataset,
            theme=self._theme,
            color_missing_with_nan=color_missing_with_nan,
            interpolate_before_map=interpolate_before_map,
        )
        self.mapper = mapper

        actor, _ = self.add_actor(mapper, render=False)
        actor.force_opaque = force_opaque

        prop = Property(
            self._theme,
            interpolation=interpolation,
            metallic=metallic,
            roughness=roughness,
            point_size=point_size,
            ambient=ambient,
            diffuse=diffuse,
            specular=specular,
            specular_power=specular_power,
            show_edges=show_edges,
            color=self.renderer.next_color if color is None or color is True else color,  # type: ignore[comparison-overlap]
            style=style,
            edge_color=edge_color,
            render_points_as_spheres=render_points_as_spheres,
            render_lines_as_tubes=render_lines_as_tubes,
            lighting=lighting,
            line_width=line_width,
            opacity=opacity,
            culling=culling,
            edge_opacity=edge_opacity,
        )
        actor.SetProperty(prop)

        if label is not None:
            self._add_legend_label(actor=actor, label=label, scalars=None, color=prop.color)

        # check if there are any consistent active scalars
        if color is not None:
            self.mapper.scalar_visibility = False
        elif multi_colors:
            self.mapper.set_unique_colors(multi_colors)
        else:
            if scalars is None:
                point_name, cell_name = dataset._get_consistent_active_scalars()
                if point_name and cell_name:
                    scalars = point_name if preference == 'point' else cell_name
                else:
                    scalars = point_name if point_name is not None else cell_name

            elif not isinstance(scalars, str):
                msg = f'`scalars` must be a string for `add_composite`, not ({type(scalars)})'  # type: ignore[unreachable]
                raise TypeError(msg)

            if scalars is not None:
                # enable rgb if the scalars name ends with rgb or rgba
                if rgb is None and scalars.endswith(('_rgb', '_rgba')):
                    rgb = True
                    show_scalar_bar = False

                scalar_bar_args = self.mapper.set_scalars(
                    scalars_name=scalars,
                    preference=preference,
                    component=component,
                    annotations=annotations,
                    rgb=rgb,
                    scalar_bar_args=scalar_bar_args,
                    n_colors=n_colors,
                    nan_color=nan_color,
                    above_color=above_color,
                    below_color=below_color,
                    clim=clim,
                    cmap=cmap,
                    flip_scalars=flip_scalars,
                    log_scale=log_scale,
                )
            else:
                self.mapper.scalar_visibility = False

        # Only show scalar bar if there are scalars
        if show_scalar_bar and scalars is not None and isinstance(scalar_bar_args, Mapping):
            self.add_scalar_bar(**scalar_bar_args)

        if static:
            mapper.update()
        mapper.static = static

        # by default reset the camera if the plotting window has been rendered
        if reset_camera is None:
            reset_camera = not self._first_time and not self.camera_set

        # add this immediately prior to adding the actor to ensure vertices
        # are rendered
        vertex_actor = None
        if show_vertices and style not in ['points', 'points_gaussian']:
            vertex_actor, _ = self.add_composite(
                dataset,
                style=vertex_style,
                point_size=point_size,
                color=vertex_color,
                render_points_as_spheres=render_points_as_spheres,
                name=f'{name}-vertices',
                opacity=vertex_opacity,
                lighting=lighting,
                render=False,
                static=static,
                show_vertices=False,
            )

        renderer = self.renderer
        self.add_actor(
            actor,
            reset_camera=reset_camera,
            name=name,
            pickable=pickable,
            render=render,
            remove_existing_actor=remove_existing_actor,
        )
        if vertex_actor is not None:
            renderer._link_actor(vertex_actor, actor)

        return actor, mapper

    def add_mesh(
        self,
        mesh: PlottableType | _vtk.vtkAlgorithm | _vtk.vtkAlgorithmOutput,
        *,
        color: ColorLike | None = None,
        style: StyleOptions | None = None,
        scalars: str | NDArray[Any] | None = None,
        clim: Sequence[float] | None = None,
        show_edges: bool | None = None,
        edge_color: ColorLike | None = None,
        point_size: float | None = None,
        line_width: float | None = None,
        line_style: LineStyle | None = None,
        opacity: float | OpacityOptions | str | VectorLikeFloat | None = None,
        flip_scalars: bool = False,
        lighting: bool | None = None,
        n_colors: int = 256,
        interpolate_before_map: bool | None = None,
        cmap: ColormapOptions | LookupTable | None = None,
        label: str | None = None,
        reset_camera: bool | None = None,
        scalar_bar_args: ScalarBarArgs | None = None,
        show_scalar_bar: bool | None = None,
        multi_colors: bool = False,
        name: str | None = None,
        texture: Texture | NDArray[_Scalar] | None = None,
        render_points_as_spheres: bool | None = None,
        point_shape: PointSpriteShape | str | None = None,
        render_lines_as_tubes: bool | None = None,
        smooth_shading: bool | None = None,
        split_sharp_edges: bool | None = None,
        ambient: float | None = None,
        diffuse: float | None = None,
        specular: float | None = None,
        specular_power: float | None = None,
        nan_color: ColorLike | None = None,
        nan_opacity: float = 1.0,
        culling: CullingOptions | bool | None = None,
        rgb: bool | None = None,
        categories: bool | int = False,
        silhouette: SilhouetteArgs | bool | None = None,
        use_transparency: bool = False,
        below_color: ColorLike | None = None,
        above_color: ColorLike | None = None,
        annotations: dict[float, str] | None = None,
        pickable: bool = True,
        preference: PointLiteral | CellLiteral = 'point',
        log_scale: bool = False,
        pbr: bool | None = None,
        metallic: float | None = None,
        roughness: float | None = None,
        render: bool = True,
        static: bool = False,
        user_matrix: TransformLike | None = None,
        component: int | None = None,
        emissive: bool | None = None,
        copy_mesh: bool = False,
        backface_params: BackfaceArgs | Property | None = None,
        show_vertices: bool | None = None,
        edge_opacity: float | None = None,
        remove_existing_actor: bool | None = None,
        force_opaque: bool = False,
        **kwargs,
    ) -> Actor:
        """Add any PyVista/VTK mesh or dataset that PyVista can wrap to the scene.

        This method is using a mesh representation to view the surfaces
        and/or geometry of datasets. For volume rendering, see
        :func:`pyvista.Plotter.add_volume`.

        To see the what most of the following parameters look like in action,
        please refer to :class:`pyvista.Property`.

        Parameters
        ----------
        mesh : DataSet | MultiBlock | :vtk:`vtkAlgorithm` | str | Path
            Any PyVista or VTK mesh is supported. Also, any dataset
            that :func:`pyvista.wrap` can handle including NumPy
            arrays of XYZ points. Plotting also supports VTK algorithm
            objects (:vtk:`vtkAlgorithm` and :vtk:`vtkAlgorithmOutput`).
            When passing an algorithm, the rendering pipeline will be
            connected to the passed algorithm to dynamically update
            the scene (see :ref:`plotting_algorithms_example` for examples).

            .. versionadded:: 0.47

                Support adding a mesh directly from file.

        color : ColorLike, optional
            Use to make the entire mesh have a single solid color.
            Either a string, RGB list, or hex color string. For example:
            ``color='white'``, ``color='w'``, ``color=[1.0, 1.0, 1.0]``, or
            ``color='#FFFFFF'``. Color will be overridden if scalars are
            specified.

            Defaults to :attr:`pyvista.global_theme.color
            <pyvista.plotting.themes.Theme.color>`.

        style : str, optional
            Visualization style of the mesh. One of the following:
            ``style='surface'``, ``style='wireframe'``, ``style='points'``,
            ``style='points_gaussian'``. Defaults to ``'surface'``. Note that
            ``'wireframe'`` only shows a wireframe of the outer geometry.
            ``'points_gaussian'`` can be modified with the ``emissive``,
            ``render_points_as_spheres`` options.

        scalars : str | numpy.ndarray, optional
            Scalars used to "color" the mesh. Accepts a string name
            of an array that is present on the mesh or an array equal
            to the number of cells or the number of points in the
            mesh. Array should be sized as a single vector. If both
            ``color`` and ``scalars`` are ``None``, then the active
            scalars are used.

            When a raw NumPy array is passed, it is attached to
            ``mesh`` under a generated name (typically
            ``pyvista.DEFAULT_SCALARS_NAME`` or
            ``Data-<n>`` if that name is taken). This makes the
            array visible to downstream pipeline stages (for example
            smooth-shading surface extraction) and lets callers
            later mutate it via ``mesh[name] = ...`` to update the
            render. Mutation is scoped to raw-NumPy inputs only.
            Passing ``scalars=<str>`` never modifies the mesh.

        clim : sequence[float], optional
            Two item color bar range for scalars. Defaults to minimum and
            maximum of scalars array, or ``(max, max)`` when they differ only
            by floating-point rounding and ``below_color`` is not set.
            Example: ``[-1, 2]``. ``rng`` is also an accepted alias for this.

        show_edges : bool, optional
            Shows the edges of a mesh. Does not apply to a wireframe
            representation.

        edge_color : ColorLike, optional
            The solid color to give the edges when ``show_edges=True``.
            Either a string, RGB list, or hex color string.

            Defaults to :attr:`pyvista.global_theme.edge_color
            <pyvista.plotting.themes.Theme.edge_color>`.

        point_size : float, optional
            Point size of any nodes in the dataset plotted. Also
            applicable when style='points', expressed in screen units.
            Default ``5.0``. Must be in the range ``[0.0, inf)``.

        line_width : float, optional
            Thickness of lines. Only valid for wireframe and surface
            representations, expressed in screen units. Default ``None``.
            Must be in the range ``[0.0, inf)``.

        line_style : str, optional
            Dash pattern drawn along the mesh's line cells, one of ``''``
            (hidden), ``'-'`` (solid), ``'--'``, ``':'``, ``'-.'`` or ``'-..'``.
            The dashes are produced by the shader and keep a constant size on
            screen. See :attr:`pyvista.Actor.line_style`.

            Any style but ``'-'`` draws the mesh with a mapper that renders
            :class:`pyvista.PolyData` directly rather than the usual
            :class:`pyvista.DataSetMapper`, extracting the surface of other
            dataset types first. Picking such a mesh with the ``'hardware'``
            picker crashes on macOS when the scene is rendered in software.

            .. versionadded:: 0.50

        opacity : float | str | VectorLikeFloat
            Opacity of the mesh. If a single float value is given, it
            will be the global opacity of the mesh and uniformly applied
            everywhere, and must be in the range ``[0.0, 1.0]``, where
            ``1.0`` is totally opaque and ``0.0`` is completely
            transparent. A string
            can also be specified to map the scalars range to a
            predefined opacity transfer function (options include:
            ``'linear'``, ``'linear_r'``, ``'geom'``, ``'geom_r'``).
            A string could also be used to map a scalars array from
            the mesh to the opacity (must have the same number of
            elements as the ``scalars`` argument, when scalars are
            given). Or you can pass a custom
            made transfer function that is an array either
            ``n_colors`` in length or shorter.

        flip_scalars : bool, default: False
            Flip direction of ``cmap``. Most colormaps allow ``*_r``
            suffix to do this as well.

        lighting : bool, optional
            Enable or disable view direction lighting. Default ``False``.

        n_colors : int, optional
            Number of colors to use when displaying scalars. Defaults to 256.
            The scalar bar will also have this many colors.

        interpolate_before_map : bool, optional
            Enabling makes for a smoother scalars display. Default is
            ``True``. When ``False``, OpenGL will interpolate the
            mapped colors which can result is showing colors that are
            not present in the color map.

        cmap : str | list | LookupTable, default: :attr:`pyvista.plotting.themes.Theme.cmap`
            If a string, this is the name of the ``matplotlib`` colormap to use
            when mapping the ``scalars``. See :ref:`named_colormaps` for supported
            colormaps.

            Only applicable for when displaying ``scalars``.
            ``colormap`` is also an accepted alias
            for this. If ``colorcet`` or ``cmocean`` are installed, their
            colormaps can be specified by name.

            You can also specify a list of colors to override an existing
            colormap with a custom one. For example, to create a three color
            colormap you might specify ``['green', 'red', 'blue']``.

            This parameter also accepts a :class:`pyvista.LookupTable`. If this
            is set, all parameters controlling the color map like ``n_colors``
            will be ignored.

        label : str, optional
            String label to use when adding a legend to the scene with
            :func:`pyvista.Plotter.add_legend`.

        reset_camera : bool, optional
            Reset the camera after adding this mesh to the scene. The default
            setting is ``None``, where the camera is only reset if this plotter
            has already been shown. If ``False``, the camera is not reset
            regardless of the state of the ``Plotter``. When ``True``, the
            camera is always reset.

        scalar_bar_args : dict, optional
            Dictionary of keyword arguments to pass when adding the
            scalar bar to the scene. For options, see
            :func:`pyvista.Plotter.add_scalar_bar`.

        show_scalar_bar : bool, optional
            If ``False``, a scalar bar will not be added to the
            scene.

        multi_colors : bool | str | cycler.Cycler | sequence[ColorLike], default: False
            If a :class:`pyvista.MultiBlock` dataset is given this will color
            each block by a solid color using a custom cycler.

            If ``True``, the default 'matplotlib' color cycler is used.

            See :func:`set_color_cycler<Plotter.set_color_cycler>` for usage of
            custom color cycles.

        name : str, optional
            The name for the added mesh/actor so that it can be easily
            updated. If an actor of this name already exists in the
            rendering window, it will be replaced by the new actor.

        texture : pyvista.Texture or np.ndarray, optional
            A texture to apply if the input mesh has texture
            coordinates. This will not work with MultiBlock
            datasets.

        render_points_as_spheres : bool, optional
            Render points as spheres rather than dots.

        point_shape : PointSpriteShape | str, optional
            Render points as a custom sprite shape instead of squares.
            Accepts a :class:`pyvista.plotting.opts.PointSpriteShape`
            enum value or a string. Must be one of ``'circle'``,
            ``'triangle'``, ``'hexagon'``, ``'diamond'``, ``'asterisk'``,
            or ``'star'``. Backends with native point shapes apply the shape
            to vertex cells in all representation styles. Spheres and
            Gaussian splats retain their own silhouettes.

            On older backends, requires ``style='points'`` and automatically
            disables ``render_points_as_spheres`` with a warning.

            .. versionadded:: 0.48

            .. versionchanged:: 0.49
                Native point shapes apply to vertices in all representations
                and preserve explicit sphere rendering.

        render_lines_as_tubes : bool, optional
            Show lines as thick tubes rather than flat lines. Control
            the width with ``line_width``.

        smooth_shading : bool, optional
            Enable smooth shading when ``True`` using the Phong
            shading algorithm. When ``False``, use flat shading.
            Automatically enabled when ``pbr=True``. See
            :ref:`shading_example`.

        split_sharp_edges : bool, optional
            Split sharp edges exceeding 30 degrees when plotting with smooth
            shading. Control the angle with the optional keyword argument
            ``feature_angle``. By default this is ``False`` unless overridden
            by the global or plotter theme. Note that enabling this will
            create a copy of the input mesh within the plotter. See
            :ref:`shading_example`.

        ambient : float, optional
            When lighting is enabled, this is the amount of light that
            reaches the actor when not directed at the light source
            emitted from the viewer. Default 0.0. Must be in the range
            ``[0.0, 1.0]``. A value of ``0.0`` adds no ambient light and
            ``1.0`` lights every surface fully, regardless of where the light
            is.

        diffuse : float, optional
            The diffuse lighting coefficient. Default 1.0. Must be in the
            range ``[0.0, 1.0]``. A value of ``0.0`` reflects no light from
            the light source and ``1.0`` reflects the full amount.

        specular : float, optional
            The specular lighting coefficient. Default 0.0. Must be in the
            range ``[0.0, 1.0]``. A value of ``0.0`` has no highlight and
            ``1.0`` has a full-intensity one.

        specular_power : float, optional
            The specular power. Must be in the range ``[0.0, 128.0]``. A
            value of ``0.0`` spreads the highlight over the whole surface and
            ``128.0`` concentrates it into a small, sharp spot.

        nan_color : ColorLike, optional
            The color to use for all ``NaN`` values in the plotted
            scalar array.

        nan_opacity : float, optional
            Opacity of ``NaN`` values. Should be between 0 and 1.
            Default 1.0.

        culling : str, optional
            Does not render faces that are culled. Options are
            ``'front'`` or ``'back'``. This can be helpful for dense
            surface meshes, especially when edges are visible, but can
            cause flat meshes to be partially displayed. Defaults to
            ``False``.

        rgb : bool, optional
            If an 2 dimensional array is passed as the scalars, plot
            those values as RGB(A) colors. ``rgba`` is also an
            accepted alias for this. Opacity (the A) is optional. If
            a scalars array ending with ``"_rgba"`` is passed, the default
            becomes ``True``. This can be overridden by setting this
            parameter to ``False``.

        categories : bool | int, optional
            If ``True``, each unique value in the scalar array gets its
            own color and is labelled on the scalar bar, and values between
            them take the NaN color. An integer is used as the ``n_colors``
            argument instead.

            .. versionchanged:: 0.50
                ``True`` gives every unique value its own color instead of
                spreading the colormap evenly over the scalar range.

        silhouette : dict, bool, optional
            If set to ``True``, plot a silhouette highlight for the
            mesh. This feature is only available for a triangulated
            ``PolyData``. As a ``dict``, it contains the properties
            of the silhouette to display:

                * ``color``: ``ColorLike``, color of the silhouette
                * ``line_width``: ``float``, edge width
                * ``opacity``: ``float`` between 0 and 1, edge transparency
                * ``feature_angle``: If a ``float``, display sharp edges
                  exceeding that angle in degrees.
                * ``decimate``: ``float`` between 0 and 1, level of decimation

        use_transparency : bool, optional
            Invert the opacity mappings and make the values correspond
            to transparency.

        below_color : ColorLike, optional
            Solid color for values below the scalars range
            (``clim``). This will automatically set the scalar bar
            ``below_label`` to ``'below'``.

        above_color : ColorLike, optional
            Solid color for values below the scalars range
            (``clim``). This will automatically set the scalar bar
            ``above_label`` to ``'above'``.

        annotations : dict, optional
            Pass a dictionary of annotations. Keys are the float
            values in the scalars range to annotate on the scalar bar
            and the values are the string annotations.

        pickable : bool, optional
            Set whether this actor is pickable.

        preference : str, default: "point"
            When ``mesh.n_points == mesh.n_cells`` and setting
            scalars, this parameter sets how the scalars will be
            mapped to the mesh. Default ``'point'``, causes the
            scalars will be associated with the mesh points. Can be
            either ``'point'`` or ``'cell'``.

        log_scale : bool, default: False
            Use log scale when mapping data to colors. Scalars less
            than zero are mapped to the smallest representable
            positive float.

        pbr : bool, optional
            Enable physics based rendering (PBR) if the mesh is
            ``PolyData``. Use the ``color`` argument to set the base
            color.

        metallic : float, optional
            This parameter is only used by PBR interpolation. Must be in
            the range ``[0.0, 1.0]``. A value of ``0.0`` is a non-metal such
            as plastic and ``1.0`` is a bare metal; values in between are
            valid but uncommon for a real material.

        roughness : float, optional
            A glossy material has reflections and a high specular part.
            This parameter is only used by PBR interpolation. Must be in
            the range ``[0.0, 1.0]``. A value of ``0.0`` is glossy and
            ``1.0`` is rough.

        render : bool, default: True
            Force a render when ``True``.

        static : bool, default: False
            If ``True``, the mapper assumes the input data is static and skips
            checking its input pipeline for updates when rendering. The mapper's
            input may still be replaced explicitly. Keeping the topology unchanged
            between replacements may allow the rendering backend to reuse index
            buffers while updating vertex attributes.

            .. versionadded:: 0.49

        user_matrix : TransformLike, default: np.eye(4)
            Matrix passed to the Actor class before rendering. This affects the
            actor/rendering only, not the input volume itself. The user matrix is the
            last transformation applied to the actor before rendering. Defaults to the
            identity matrix.

        component : int, optional
            Set component of vector valued scalars to plot. Must be
            nonnegative, if supplied. If ``None``, the magnitude of
            the vector is plotted. See :ref:`vector_component_example`
            for examples.

        emissive : bool, optional
            Treat the points/splats as emissive light sources. Only valid for
            ``style='points_gaussian'`` representation.

        copy_mesh : bool, default: False
            If ``True``, a copy of the mesh will be made before adding it to
            the plotter. This is useful if you would like to add the same
            mesh to a plotter multiple times and display different
            scalars. Setting ``copy_mesh`` to ``False`` is necessary if you
            would like to update the mesh after adding it to the plotter and
            have these updates rendered, for example, by changing the active scalars or
            through an interactive widget. This should only be set to ``True``
            with caution. Defaults to ``False``. This is ignored if the input
            is a :vtk:`vtkAlgorithm` subclass.

        backface_params : dict | Property, optional
            A :class:`pyvista.Property` or a dict of parameters to use for
            backface rendering. This is useful for instance when the inside of
            oriented surfaces has a different color than the outside. When a
            :class:`pyvista.Property`, this is directly used for backface
            rendering. When a dict, valid keys are :class:`pyvista.Property`
            attributes, and values are corresponding values to use for the
            given property. Omitted keys (or the default of
            ``backface_params=None``) default to the corresponding frontface
            properties.

        show_vertices : bool, optional
            When ``style`` is not ``'points'``, render the external surface
            vertices. The following optional keyword arguments may be used to
            control the style of the vertices:

            * ``vertex_color`` - The color of the vertices
            * ``vertex_style`` - Change style to ``'points_gaussian'``
            * ``vertex_opacity`` - Control the opacity of the vertices

            See :ref:`vertices_example` for examples.

        edge_opacity : float, optional
            Edge opacity of the mesh. A single float value that will be applied globally
            edge opacity of the mesh and uniformly applied everywhere. Must be in the
            range ``[0.0, 1.0]``. A value of ``1.0`` is totally opaque and ``0.0`` is
            completely transparent.

            .. note::
                ``edge_opacity`` uses ``SetEdgeOpacity`` as the underlying method which
                requires VTK version 9.3 or higher. If ``SetEdgeOpacity`` is not
                available, ``edge_opacity`` is set to 1.

        remove_existing_actor : bool, optional
            Remove any existing actor in the renderer with the same name before adding
            this actor. By default, this is ``True`` when ``name`` is provided, and
            ``False`` when ``name`` is ``None``. Set to ``False`` to improve performance
            when adding multiple named actors, particularly during initial scene setup
            where no actors exist yet.

        force_opaque : bool, default: False
            Whether to force the returned actor to be opaque. Can be useful for web visualization
            with ``culling = "front"`` and ``opacity`` smaller than 1.
            See https://github.com/Kitware/trame-vtk/issues/105 for more details.

            .. versionadded:: 0.48

        **kwargs : dict, optional
            Optional keyword arguments.

        Returns
        -------
        pyvista.Actor
            Actor of the mesh.

        Examples
        --------
        Add a sphere to the plotter and show it with a custom scalar
        bar title.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> sphere['Data'] = sphere.points[:, 2]
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(sphere, scalar_bar_args={'title': 'Z Position'})
        >>> pl.show()

        Plot using RGB on a single cell. Note that since the number of
        points and the number of cells are identical, we have to pass
        ``preference='cell'``.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> vertices = np.array(
        ...     [
        ...         [0, 0, 0],
        ...         [1, 0, 0],
        ...         [0.5, 0.667, 0],
        ...         [0.5, 0.33, 0.667],
        ...     ]
        ... )
        >>> faces = np.hstack([[3, 0, 1, 2], [3, 0, 3, 2], [3, 0, 1, 3], [3, 1, 2, 3]])
        >>> mesh = pv.PolyData(vertices, faces)
        >>> mesh.cell_data['colors'] = [
        ...     [255, 255, 255],
        ...     [0, 255, 0],
        ...     [0, 0, 255],
        ...     [255, 0, 0],
        ... ]
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(
        ...     mesh,
        ...     scalars='colors',
        ...     lighting=False,
        ...     rgb=True,
        ...     preference='cell',
        ... )
        >>> pl.camera_position = 'xy'
        >>> pl.show()

        Note how this varies from ``preference=='point'``. This is
        because each point is now being individually colored, versus
        in ``preference=='point'``, each cell face is individually
        colored.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(
        ...     mesh,
        ...     scalars='colors',
        ...     lighting=False,
        ...     rgb=True,
        ...     preference='point',
        ... )
        >>> pl.camera_position = 'xy'
        >>> pl.show()

        Plot a plane with a constant color and vary its opacity by point.

        >>> plane = pv.Plane()
        >>> plane.plot(
        ...     color='b',
        ...     opacity=np.linspace(0, 1, plane.n_points),
        ...     show_edges=True,
        ... )

        Plot the points of a sphere with Gaussian smoothing while coloring by z
        position.

        >>> mesh = pv.Sphere()
        >>> mesh.plot(
        ...     scalars=mesh.points[:, 2],
        ...     style='points_gaussian',
        ...     opacity=0.5,
        ...     point_size=10,
        ...     render_points_as_spheres=False,
        ...     show_scalar_bar=False,
        ... )

        Plot spheres using ``'points_gaussian'`` style and scale them by radius
        with the mapper's :attr:`~pyvista.plotting.mapper.PointGaussianMapper.scale_array`.

        >>> N_SPHERES = 10_000
        >>> rng = np.random.default_rng(seed=0)
        >>> pos = rng.random((N_SPHERES, 3))
        >>> rad = rng.random(N_SPHERES) * 0.02
        >>> pdata = pv.PolyData(pos)
        >>> pdata['radius'] = rad
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(
        ...     pdata,
        ...     style='points_gaussian',
        ...     emissive=False,
        ...     render_points_as_spheres=True,
        ... )
        >>> actor.mapper.scale_array = 'radius'
        >>> pl.show()

        """
        if (
            pv.vtk_version_info == (9, 6, 0)
            and isinstance(mesh, pv.UnstructuredGrid)
            and (ghost_name := _vtk.vtkDataSetAttributes.GhostArrayName()) in mesh.cell_data.keys()
        ):
            # Ghost cells are not rendered properly in VTK 9.6.0 https://gitlab.kitware.com/vtk/vtk/-/issues/19922
            # As a workaround, extract non-hidden cells
            hidden_cells = mesh.cell_data[ghost_name] == _vtk.vtkDataSetAttributes.HIDDENCELL
            if np.any(hidden_cells):
                not_hidden = mesh.extract_cells(
                    ~hidden_cells, pass_cell_ids=False, pass_point_ids=False
                )
                with contextlib.suppress(KeyError):
                    del not_hidden.cell_data[ghost_name]

                # Simulate the non-visible bounds by adding points at the corners
                xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
                points = np.array(
                    [
                        [xmin, ymin, zmin],
                        [xmax, ymin, zmin],
                        [xmin, ymax, zmin],
                        [xmax, ymax, zmin],
                        [xmin, ymin, zmax],
                        [xmax, ymin, zmax],
                        [xmin, ymax, zmax],
                        [xmax, ymax, zmax],
                    ],
                    dtype=float,
                )

                # Create degenerate triangles at each point
                n_points = points.shape[0]
                cells = np.empty(n_points * 4, dtype=pv.ID_TYPE)
                celltypes = np.full(n_points, pv.CellType.TRIANGLE, dtype=np.uint8)
                for i in range(n_points):
                    off = 4 * i
                    cells[off] = 3
                    cells[off + 1] = i
                    cells[off + 2] = i
                    cells[off + 3] = i

                corners_grid = pv.UnstructuredGrid(cells, celltypes, points)

                # Ensure we have data for the new points so we can merge the meshes
                # and keep the original mesh arrays
                for array in mesh.point_data.keys():
                    corners_grid.point_data[array] = mesh.point_data[array][0]
                for array in mesh.cell_data.keys():
                    corners_grid.cell_data[array] = mesh.cell_data[array][0]

                # Combine meshes
                not_hidden = not_hidden.merge(corners_grid)
                association, name = mesh.active_scalars_info
                try:
                    not_hidden.set_active_scalars(name, preference=association)
                except KeyError:
                    not_hidden.set_active_scalars(None, preference=association)
                mesh = not_hidden
                copy_mesh = False

        if user_matrix is None:
            user_matrix = np.eye(4)

        if render_lines_as_tubes and show_edges:
            warn_external(
                '`show_edges=True` not supported when `render_lines_as_tubes=True`. '
                'Ignoring `show_edges`.',
                UserWarning,
            )
            show_edges = False

        if isinstance(mesh, (str, Path)):
            mesh = pv.read(mesh)

        if line_style is not None:
            _check_line_style(line_style, name='line_style')
            if style == 'points_gaussian':
                msg = "`line_style` is not supported with `style='points_gaussian'`."
                raise TypeError(msg)

        mesh, algo = algorithm_to_mesh_handler(mesh)

        # Convert the VTK data object to a pyvista wrapped object if necessary
        if not is_pyvista_dataset(mesh):
            mesh = wrap(mesh)  # type: ignore[unreachable]
            if not is_pyvista_dataset(mesh):
                msg = f'Object type ({type(mesh)}) not supported for plotting in PyVista.'
                raise TypeError(msg)
        if isinstance(mesh, pv.PointSet):
            # cast to PointSet to PolyData
            if algo is not None:
                algo = pointset_to_polydata_algorithm(algo)
                mesh, algo = algorithm_to_mesh_handler(algo)
            else:
                mesh = mesh.cast_to_polydata(deep=False)
        elif isinstance(mesh, (pv.MultiBlock, pv.PartitionedDataSet)):  # type: ignore[unreachable]
            if not isinstance(mesh, pv.MultiBlock):  # type: ignore[unreachable]
                mesh = mesh.cast_to_multiblock()
            if algo is not None:
                msg = (
                    'Algorithms with `MultiBlock` output type are not supported by '
                    '`add_mesh` at this time.'
                )
                raise TypeError(msg)
            _validation.check_instance(opacity, (float, int, type(None)), name='opacity')
            _validation.check_instance(scalars, (str, type(None)), name='scalars')
            if line_style is not None:
                msg = '`line_style` is not supported for `MultiBlock` input.'
                raise TypeError(msg)
            actor, _ = self.add_composite(
                mesh,
                color=color,
                style=style,
                scalars=scalars,  # type: ignore[ty:invalid-argument-type]
                clim=clim,
                show_edges=show_edges,
                edge_color=edge_color,
                point_size=point_size,
                line_width=line_width,
                opacity=opacity,  # type: ignore[ty:invalid-argument-type]
                flip_scalars=flip_scalars,
                lighting=lighting,
                n_colors=n_colors,
                interpolate_before_map=interpolate_before_map,
                cmap=cmap,
                label=label,
                reset_camera=reset_camera,
                scalar_bar_args=scalar_bar_args,
                show_scalar_bar=show_scalar_bar,
                multi_colors=multi_colors,
                name=name,
                render_points_as_spheres=render_points_as_spheres,
                render_lines_as_tubes=render_lines_as_tubes,
                smooth_shading=smooth_shading,
                split_sharp_edges=split_sharp_edges,
                ambient=ambient,
                diffuse=diffuse,
                specular=specular,
                specular_power=specular_power,
                nan_color=nan_color,
                nan_opacity=nan_opacity,
                culling=culling,
                rgb=rgb,
                below_color=below_color,
                above_color=above_color,
                pickable=pickable,
                preference=preference,
                log_scale=log_scale,
                pbr=pbr,
                metallic=metallic,
                roughness=roughness,
                render=render,
                static=static,
                show_vertices=show_vertices,
                edge_opacity=edge_opacity,
                remove_existing_actor=remove_existing_actor,
                force_opaque=force_opaque,
                **kwargs,
            )
            return actor
        elif copy_mesh and algo is None:
            # A shallow copy of `mesh` is made here so when we set (or add) scalars
            # active, it doesn't modify the original input mesh.
            # We ignore `copy_mesh` if the input is an algorithm
            mesh = mesh.copy(deep=False)

        if style == 'points_gaussian':
            mapper: _BaseMapper = PointGaussianMapper(theme=self.theme, emissive=emissive)
        elif line_style is not None and line_style != '-':
            mapper = _PolyDataMapper(theme=self.theme)
        else:
            mapper = DataSetMapper(theme=self.theme)
        self.mapper = mapper

        # Parse arguments
        (
            scalar_bar_args,
            split_sharp_edges,
            show_scalar_bar,
            feature_angle,
            render_points_as_spheres,
            point_shape,
            smooth_shading,
            clim,
            cmap,
            culling,
            name,
            nan_color,
            texture,
            rgb,
            interpolation,
            remove_existing_actor,
            vertex_color,
            vertex_style,
            vertex_opacity,
        ) = _common_arg_parser(
            dataset=mesh,
            theme=self._theme,
            n_colors=n_colors,
            scalar_bar_args=scalar_bar_args,
            split_sharp_edges=split_sharp_edges,
            show_scalar_bar=show_scalar_bar,
            render_points_as_spheres=render_points_as_spheres,
            point_shape=point_shape,
            smooth_shading=smooth_shading,
            pbr=pbr,
            clim=clim,
            cmap=cmap,
            culling=culling,
            name=name,
            nan_color=nan_color,
            nan_opacity=nan_opacity,
            texture=texture,
            rgb=rgb,
            style=style,
            remove_existing_actor=remove_existing_actor,
            **kwargs,
        )

        if show_vertices is None:
            show_vertices = self._theme.show_vertices

        if edge_opacity is None:
            edge_opacity = self._theme.edge_opacity

        if silhouette is None:
            silhouette = self._theme.silhouette.enabled
        if silhouette:
            # Defer render callbacks until the mesh and its silhouette share a renderer.
            options = silhouette if isinstance(silhouette, dict) else {}
            silhouette_actor = self._add_silhouette(algo or mesh, render=False, **options)
            silhouette_actor.user_matrix = user_matrix

        # Try to plot something if no preference given
        if scalars is None and (rgb or (color is None and texture is None)):
            # Make sure scalars components are not vectors/tuples
            scalars = mesh.active_scalars_name
            # Don't allow plotting of string arrays by default
            if scalars is not None:  # and np.issubdtype(mesh.active_scalars.dtype, np.number):
                scalar_bar_args.setdefault('title', scalars)
            else:
                scalars = None

        # Make sure scalars is a numpy array after this point
        original_scalar_name = None
        scalars_name = pv.DEFAULT_SCALARS_NAME
        if isinstance(scalars, str):
            mapper.array_name = scalars

            # enable rgb if the scalars name ends with rgb or rgba
            if rgb is None and scalars.endswith(('_rgb', '_rgba')):
                rgb = True

            original_scalar_name = scalars
            scalars = get_array(mesh, scalars, preference=preference, err=True)
            scalar_bar_args.setdefault('title', original_scalar_name)
            scalars_name = original_scalar_name

            # Set the active scalars name here. If the name already exists in
            # the input mesh, it may not be set as the active scalars within
            # the mapper. This should be refactored by 0.36.0
            field = get_array_association(mesh, original_scalar_name, preference=preference)
            mapper.scalar_map_mode = field.name

            # set preference for downstream use with actual
            if field == FieldAssociation.POINT:
                preference = 'point'
            elif field == FieldAssociation.CELL:
                preference = 'cell'

            if algo is not None:
                # Ensures that the right scalars are set as active on
                # each pipeline request
                algo = active_scalars_algorithm(algo, original_scalar_name, preference=preference)
                mesh, algo = algorithm_to_mesh_handler(algo)

        # Raw numpy scalars against a concrete mesh: stamp on the mesh so
        # pipeline stages (e.g. smooth shading) carry the array forward.
        # See ``_stamp_raw_numpy_scalars``. Skipped for 2D non-rgb arrays,
        # which are reduced to 1D by the smooth-shading block or by
        # ``mapper.set_scalars`` before being attached, to avoid leaving a
        # stale raw multi-component array on the mesh alongside the reduced
        # derivative.
        if (
            algo is None
            and isinstance(scalars, np.ndarray)
            and original_scalar_name is None
            and scalars.shape[0] in (mesh.n_points, mesh.n_cells)
            and (scalars.ndim == 1 or rgb)
        ):
            scalars_name, preference = _stamp_raw_numpy_scalars(
                mesh, scalars, scalars_name, preference
            )
            original_scalar_name = scalars_name

        if smooth_shading:
            # Reduce 2D scalars ahead of the pipeline. The derived array
            # must exist on the mesh before smooth shading so subsequent
            # pipeline stages carry it forward. See docstring.
            if (
                isinstance(scalars, np.ndarray)
                and scalars.ndim == 2
                and not rgb
                and scalars.shape[0] in (mesh.n_points, mesh.n_cells)
            ):
                scalars, scalars_name, preference = _reduce_multicomponent_scalars_on_mesh(
                    mesh, scalars, scalars_name, component, preference
                )
                original_scalar_name = scalars_name
                component = None
                mapper.array_name = scalars_name

            input_n_points = mesh.n_points
            input_n_cells = mesh.n_cells
            algo = smooth_shading_algorithm(
                algo or mesh,
                split_sharp_edges=split_sharp_edges,
                feature_angle=feature_angle,
            )
            mesh, algo = algorithm_to_mesh_handler(algo)

            if scalars is not None and (
                mesh.n_points != input_n_points or mesh.n_cells != input_n_cells
            ):
                scalars = _remap_scalars_through_topology_change(
                    mesh, scalars, original_scalar_name, preference, input_n_points
                )

            # Raw numpy scalars with an upstream algorithm do not exist on the
            # pipeline output by name. Splice a callback stage that attaches
            # them to a shallow copy so the downstream ActiveScalarsAlgorithm
            # can activate the mapper's live input, not just the cached
            # snapshot.
            if (
                original_scalar_name is None
                and isinstance(scalars, np.ndarray)
                and scalars.shape[0] in (mesh.n_points, mesh.n_cells)
            ):
                algo, mesh = _attach_raw_scalars_via_callback(
                    algo, mesh, scalars, scalars_name, preference
                )
                original_scalar_name = scalars_name

        if rgb:
            if scalars is None:
                msg = (
                    'The rgb keyword requires RGB(A) scalars, but none were given and the '
                    'mesh has no active scalars.'
                )
                raise ValueError(msg)
            show_scalar_bar = False
            scalars = np.asanyarray(scalars)
            if scalars.ndim != 2 or scalars.shape[1] < 3 or scalars.shape[1] > 4:
                msg = 'RGB array must be n_points/n_cells by 3/4 in shape.'
                raise ValueError(msg)

        if algo is None and not self.theme.allow_empty_mesh and not mesh.n_points:
            # Algorithms may initialize with an empty mesh
            msg = (
                'Empty meshes cannot be plotted. Input mesh has zero points. '
                'To allow plotting empty meshes, set `pv.global_theme.allow_empty_mesh = True`'
            )
            raise ValueError(msg)

        # set main values
        self.mesh = mesh
        mapper.dataset = self.mesh
        if interpolate_before_map is not None:
            mapper.interpolate_before_map = interpolate_before_map
        set_algorithm_input(mapper, algo or mesh)

        actor = Actor(mapper=mapper)
        actor.user_matrix = user_matrix
        actor.force_opaque = force_opaque

        if texture is not None:
            if isinstance(texture, np.ndarray):
                texture = numpy_to_texture(texture)
            if not isinstance(texture, (_vtk.vtkTexture, _vtk.vtkOpenGLTexture)):
                msg = f'Invalid texture type ({type(texture)})'  # type: ignore[unreachable]
                raise TypeError(msg)
            if mesh.GetPointData().GetTCoords() is None:
                msg = 'Input mesh does not have texture coordinates to support the texture.'
                raise ValueError(msg)
            actor.texture = texture
            # Set color to white by default when using a texture
            if color is None:
                color = 'white'
            if scalars is None:
                show_scalar_bar = False
            mapper.scalar_visibility = False

            # see https://github.com/pyvista/pyvista/issues/950
            mesh.set_active_scalars(None)

        # Handle making opacity array
        custom_opac, opacity = process_opacity(
            mesh=mesh,
            opacity=opacity,
            preference=preference,
            n_colors=n_colors,
            scalars=scalars,
            use_transparency=use_transparency,
        )

        # Scalars formatting ==================================================
        if scalars is not None:
            mapper.set_scalars(
                scalars=scalars,
                scalars_name=scalars_name,
                n_colors=n_colors,
                scalar_bar_args=scalar_bar_args,
                rgb=rgb,
                component=component,
                preference=preference,
                custom_opac=custom_opac,
                annotations=annotations,
                log_scale=log_scale,
                nan_color=nan_color,
                above_color=above_color,
                below_color=below_color,
                cmap=cmap,
                flip_scalars=flip_scalars,
                opacity=opacity,  # type: ignore[ty:invalid-argument-type]
                categories=categories,
                clim=clim,
            )
            mapper.scalar_visibility = True
        elif custom_opac:  # no scalars but custom opacity
            mapper.set_custom_opacity(
                opacity,  # type: ignore[ty:invalid-argument-type]
                color=color,  # type: ignore[ty:invalid-argument-type]
                n_colors=n_colors,
                preference=preference,
            )
            mapper.scalar_visibility = True
        else:
            mapper.scalar_visibility = False

        if static:
            mapper.update()
        mapper.static = static

        # Set actor properties ================================================
        prop_kwargs: dict[str, Any] = dict(
            theme=self._theme,
            interpolation=interpolation,
            metallic=metallic,
            roughness=roughness,
            point_size=point_size,
            ambient=ambient,
            diffuse=diffuse,
            specular=specular,
            specular_power=specular_power,
            show_edges=show_edges,
            color=self.renderer.next_color if color is None or color is True else color,  # type: ignore[comparison-overlap]
            style=style if style != 'points_gaussian' else 'points',
            edge_color=edge_color,
            render_lines_as_tubes=render_lines_as_tubes,
            lighting=lighting,
            line_width=line_width,
            culling=culling,
            edge_opacity=edge_opacity,
        )

        if isinstance(opacity, (float, int)):
            prop_kwargs['opacity'] = opacity
        prop = Property(**prop_kwargs)
        actor.SetProperty(prop)

        if style == 'points_gaussian' and mapper.dataset is not None:
            mapper.scale_factor = prop.point_size * mapper.dataset.length / 1300
            if not render_points_as_spheres and not mapper.emissive and prop.opacity >= 1.0:
                prop.opacity = 0.9999  # otherwise, weird triangles

        if render_points_as_spheres is not None:
            if render_points_as_spheres and style == 'points_gaussian':
                mapper.use_circular_splat(prop.opacity)
                prop.opacity = 1.0
            else:
                prop.render_points_as_spheres = render_points_as_spheres

        if point_shape is not None:
            actor.set_point_sprite_shape(point_shape)

        if backface_params is not None:
            if isinstance(backface_params, Property):
                backface_prop = backface_params
            elif isinstance(backface_params, dict):
                # preserve omitted kwargs from frontface
                backface_kwargs = copy.deepcopy(prop_kwargs)
                backface_kwargs.update(backface_params)
                backface_prop = Property(**backface_kwargs)
            else:
                msg = (  # type: ignore[unreachable]
                    'Backface params must be a pyvista.Property or a dict, '
                    f'not {type(backface_params).__name__}.'
                )
                raise TypeError(msg)
            actor.backface_prop = backface_prop

        # legend label
        if label is not None:
            self._add_legend_label(
                actor=actor, label=label, scalars=scalars, color=actor.prop.color
            )

        # by default reset the camera if the plotting window has been rendered
        if reset_camera is None:
            reset_camera = not self._first_time and not self.camera_set

        # add this immediately prior to adding the actor to ensure vertices
        # are rendered
        vertex_actor = None
        if show_vertices and style not in ['points', 'points_gaussian']:
            vertex_actor = self.add_mesh(
                extract_surface_algorithm(algo or mesh),
                style=vertex_style,
                point_size=point_size,
                color=vertex_color,
                render_points_as_spheres=render_points_as_spheres,
                name=f'{name}-vertices',
                opacity=vertex_opacity,
                lighting=lighting,
                render=False,
                static=static,
                show_vertices=False,
            )

        if line_style is not None:
            actor.line_style = line_style

        renderer = self.renderer
        self.add_actor(
            actor,
            reset_camera=reset_camera,
            name=name,
            pickable=pickable,
            render=render,
            remove_existing_actor=remove_existing_actor,
        )
        if vertex_actor is not None:
            renderer._link_actor(vertex_actor, actor)

        if silhouette:
            silhouette_name = f'{name}-silhouette'
            if silhouette_name not in renderer.actors:
                silhouette_actor.name = silhouette_name
            renderer._link_actor(silhouette_actor, actor)

        # hide scalar bar if using special scalars
        if scalar_bar_args.get('title') == '__custom_rgba':
            show_scalar_bar = False

        # Only show scalar bar if there are scalars
        if show_scalar_bar and scalars is not None:
            self.add_scalar_bar(**scalar_bar_args)

        self.renderer.Modified()

        return actor

    def _add_legend_label(
        self,
        *,
        actor: Actor,
        label: str,
        scalars: str | NDArray[Any] | None,
        color: Color,
    ) -> None:
        """Add a legend label based on an actor and its scalars."""
        if not isinstance(label, str):
            msg = 'Label must be a string'  # type: ignore[unreachable]
            raise TypeError(msg)

        if isinstance(self.mesh, pv.DataSet) and self.mesh._glyph_geom is not None:
            # Using only the first geometry
            geom: str | PolyData = pv.wrap(self.mesh._glyph_geom[0]).extract_surface(
                algorithm=None, pass_pointid=False, pass_cellid=False
            )
        else:
            geom = 'triangle' if scalars is None else 'rectangle'

        poly = make_legend_face(geom)

        addr = actor.GetAddressAsString('')
        self.renderer._labels[addr] = (poly, label, color)

    # fmt: off
    # ruff: disable[E501]
    @overload
    def add_volume(self, volume: MultiBlock[Any], *, scalars: str | NDArray[np.floating] | None = ..., clim: float | tuple[float, float] | None = ..., resolution: VectorLikeFloat | None = ..., opacity: float | OpacityOptions | VectorLikeFloat = ..., n_colors: int = ..., cmap: ColormapOptions | LookupTable | None = ..., flip_scalars: bool = ..., reset_camera: bool | None = ..., name: str | None = ..., ambient: float | None = ..., categories: bool | int = ..., culling: CullingOptions | bool = ..., multi_colors: bool = ..., blending: Literal['additive', 'maximum', 'minimum', 'composite', 'average'] = ..., mapper: Literal['fixed_point', 'gpu', 'open_gl', 'smart', 'ugrid'] | None = ..., scalar_bar_args: ScalarBarArgs | None = ..., show_scalar_bar: bool | None = ..., annotations: dict[float, str] | None = ..., pickable: bool = ..., preference: PointLiteral | CellLiteral = ..., opacity_unit_distance: float | None = ..., shade: bool = ..., diffuse: float = ..., specular: float = ..., specular_power: float = ..., render: bool | None = ..., user_matrix: TransformLike | None = ..., log_scale: bool = ..., **kwargs) -> list[Volume]: ...
    @overload
    def add_volume(self, volume: DataSet | NDArray[_Real], *, scalars: str | NDArray[np.floating] | None = ..., clim: float | tuple[float, float] | None = ..., resolution: VectorLikeFloat | None = ..., opacity: float | OpacityOptions | VectorLikeFloat = ..., n_colors: int = ..., cmap: ColormapOptions | LookupTable | None = ..., flip_scalars: bool = ..., reset_camera: bool | None = ..., name: str | None = ..., ambient: float | None = ..., categories: bool | int = ..., culling: CullingOptions | bool = ..., multi_colors: bool = ..., blending: Literal['additive', 'maximum', 'minimum', 'composite', 'average'] = ..., mapper: Literal['fixed_point', 'gpu', 'open_gl', 'smart', 'ugrid'] | None = ..., scalar_bar_args: ScalarBarArgs | None = ..., show_scalar_bar: bool | None = ..., annotations: dict[float, str] | None = ..., pickable: bool = ..., preference: PointLiteral | CellLiteral = ..., opacity_unit_distance: float | None = ..., shade: bool = ..., diffuse: float = ..., specular: float = ..., specular_power: float = ..., render: bool | None = ..., user_matrix: TransformLike | None = ..., log_scale: bool = ..., **kwargs) -> Volume: ...
    @overload
    def add_volume(self, volume: DataSet | MultiBlock[Any] | NDArray[_Real], *, scalars: str | NDArray[np.floating] | None = ..., clim: float | tuple[float, float] | None = ..., resolution: VectorLikeFloat | None = ..., opacity: float | OpacityOptions | VectorLikeFloat = ..., n_colors: int = ..., cmap: ColormapOptions | LookupTable | None = ..., flip_scalars: bool = ..., reset_camera: bool | None = ..., name: str | None = ..., ambient: float | None = ..., categories: bool | int = ..., culling: CullingOptions | bool = ..., multi_colors: bool = ..., blending: Literal['additive', 'maximum', 'minimum', 'composite', 'average'] = ..., mapper: Literal['fixed_point', 'gpu', 'open_gl', 'smart', 'ugrid'] | None = ..., scalar_bar_args: ScalarBarArgs | None = ..., show_scalar_bar: bool | None = ..., annotations: dict[float, str] | None = ..., pickable: bool = ..., preference: PointLiteral | CellLiteral = ..., opacity_unit_distance: float | None = ..., shade: bool = ..., diffuse: float = ..., specular: float = ..., specular_power: float = ..., render: bool | None = ..., user_matrix: TransformLike | None = ..., log_scale: bool = ..., **kwargs) -> Volume | list[Volume]: ...
    # ruff: enable[E501]
    # fmt: on
    def add_volume(
        self,
        volume: DataSet | MultiBlock[Any] | NDArray[_Real],
        *,
        scalars: str | NDArray[np.floating] | None = None,
        clim: float | tuple[float, float] | None = None,
        resolution: VectorLikeFloat | None = None,
        opacity: float | OpacityOptions | VectorLikeFloat = 'linear',
        n_colors: int = 256,
        cmap: ColormapOptions | LookupTable | None = None,
        flip_scalars: bool = False,
        reset_camera: bool | None = None,
        name: str | None = None,
        ambient: float | None = None,
        categories: bool | int = False,
        culling: CullingOptions | bool = False,
        multi_colors: bool = False,
        blending: Literal['additive', 'maximum', 'minimum', 'composite', 'average'] = 'composite',
        mapper: Literal['fixed_point', 'gpu', 'open_gl', 'smart', 'ugrid'] | None = None,
        scalar_bar_args: ScalarBarArgs | None = None,
        show_scalar_bar: bool | None = None,
        annotations: dict[float, str] | None = None,
        pickable: bool = True,
        preference: PointLiteral | CellLiteral = 'point',
        opacity_unit_distance: float | None = None,
        shade: bool = False,
        diffuse: float = 0.7,  # TODO: different default for volumes
        specular: float = 0.2,  # TODO: different default for volumes
        specular_power: float = 10.0,  # TODO: different default for volumes
        render: bool | None = True,
        user_matrix: TransformLike | None = None,
        log_scale: bool = False,
        **kwargs,
    ) -> Volume | list[Volume]:
        """Add a volume, rendered using a smart mapper by default.

        Requires a 3D data type like :class:`numpy.ndarray`,
        :class:`pyvista.ImageData`, :class:`pyvista.RectilinearGrid`,
        or :class:`pyvista.UnstructuredGrid`.

        Parameters
        ----------
        volume : 3D numpy.ndarray | DataSet | MultiBlock
            The input volume to visualize. 3D NumPy arrays are accepted.

            .. warning::
                If the input is not :class:`numpy.ndarray`,
                :class:`pyvista.ImageData`, or :class:`pyvista.RectilinearGrid`,
                volume rendering will often have poor performance.

        scalars : str | numpy.ndarray, optional
            Scalars used to "color" the mesh. Accepts a string name of an
            array that is present on the mesh or an array with length equal
            to the number of cells or the number of points in the
            mesh. If ``scalars`` is ``None``, then the active scalars are used.

            Scalars may be 1 dimensional or 2 dimensional. If 1 dimensional,
            the scalars will be mapped to the lookup table. If 2 dimensional
            the scalars will be directly mapped to RGBA values, array should be
            shaped ``(N, 4)`` where ``N`` is the number of points, and of
            datatype ``np.uint8``.

        clim : sequence[float] | float, optional
            Color bar range for scalars. For example: ``[-1, 2]``. Defaults to
            minimum and maximum of scalars array if the scalars dtype is not
            ``np.uint8``. A range that spans only floating-point rounding
            becomes ``(max, max)``. ``rng`` is also an accepted alias for this
            parameter.

            If the scalars datatype is ``np.uint8``, this parameter defaults to
            ``[0, 256]``.

            If a single value is given, the range ``[-clim, clim]`` is used.

        resolution : VectorLikeFloat, optional
            Block resolution. For example ``[1, 1, 1]``. Resolution must be
            non-negative. While VTK accepts negative spacing, this results in
            unexpected behavior. See:
            `pyvista #1967 <https://github.com/pyvista/pyvista/issues/1967>`_.

        opacity : float | str | VectorLikeFloat, optional
            Opacity mapping for the scalars array.

            A string can also be specified to map the scalars range to a
            predefined opacity transfer function. Or you can pass a custom made
            transfer function that is an array either ``n_colors`` in length or
            array, or you can pass a string to select a built in transfer
            function. If a string, should be one of the following:

            * ``'linear'`` - Linear
            * ``'linear_r'`` - Linear except reversed
            * ``'geom'`` - Evenly spaced on the log scale
            * ``'geom_r'`` - Evenly spaced on the log scale except reversed
            * ``'sigmoid'`` - Linear map between -10.0 and 10.0
            * ``'sigmoid_1'`` - Linear map between -1.0 and 1.0
            * ``'sigmoid_2'`` - Linear map between -2.0 and 2.0
            * ``'sigmoid_3'`` - Linear map between -3.0 and 3.0
            * ``'sigmoid_4'`` - Linear map between -4.0 and 4.0
            * ``'sigmoid_5'`` - Linear map between -5.0 and 5.0
            * ``'sigmoid_6'`` - Linear map between -6.0 and 6.0
            * ``'sigmoid_7'`` - Linear map between -7.0 and 7.0
            * ``'sigmoid_8'`` - Linear map between -8.0 and 8.0
            * ``'sigmoid_9'`` - Linear map between -9.0 and 9.0
            * ``'sigmoid_10'`` - Linear map between -10.0 and 10.0
            * ``'sigmoid_15'`` - Linear map between -15.0 and 15.0
            * ``'sigmoid_20'`` - Linear map between -20.0 and 20.0
            * ``'foreground'`` - Transparent background and opaque foreground.
                Intended for use with segmentation labels. Assumes the smallest
                scalar value of the array is the background value (for example, 0).

            If RGBA scalars are provided, this parameter is set to ``'linear'``
            to ensure the opacity transfer function has no effect on the input
            opacity values.

        n_colors : int, optional
            Number of colors to use when displaying scalars. Defaults to 256.
            The scalar bar will also have this many colors.

        cmap : str | list | LookupTable, default: :attr:`pyvista.plotting.themes.Theme.cmap`
            If a string, this is the name of the ``matplotlib`` colormap to use
            when mapping the ``scalars``. See :ref:`named_colormaps` for supported
            colormaps.

            Only applicable for when displaying ``scalars``.
            ``colormap`` is also an accepted alias
            for this. If ``colorcet`` or ``cmocean`` are installed, their
            colormaps can be specified by name.

            You can also specify a list of colors to override an existing
            colormap with a custom one. For example, to create a three color
            colormap you might specify ``['green', 'red', 'blue']``.

            This parameter also accepts a :class:`pyvista.LookupTable`. If this
            is set, all parameters controlling the color map like ``n_colors``
            will be ignored.

        flip_scalars : bool, optional
            Flip direction of ``cmap``. Most colormaps allow ``*_r`` suffix to do
            this as well.

        reset_camera : bool, optional
            Reset the camera after adding this mesh to the scene.

        name : str, optional
            The name for the added actor so that it can be easily
            updated. If an actor of this name already exists in the
            rendering window, it will be replaced by the new actor.

        ambient : float, optional
            When lighting is enabled, this is the amount of light from
            0 to 1 that reaches the actor when not directed at the
            light source emitted from the viewer. Default 0.0.

        categories : bool | int, optional
            If ``True``, each unique value in the scalar array gets its own
            color and is labelled on the scalar bar, and values between them
            take the NaN color. An integer is used as the ``n_colors``
            argument instead.

            .. versionchanged:: 0.50
                ``True`` gives every unique value its own color instead of
                spreading the colormap evenly over the scalar range.

        culling : str, optional
            Does not render faces that are culled. Options are ``'front'`` or
            ``'back'``. This can be helpful for dense surface meshes,
            especially when edges are visible, but can cause flat
            meshes to be partially displayed. Defaults ``False``.

        multi_colors : bool, optional
            Whether or not to use multiple colors when plotting MultiBlock
            object. Blocks will be colored sequentially as 'Reds', 'Greens',
            'Blues', and 'Grays'.

        blending : str, optional
            Blending mode for visualisation of the input objects. Can be
            one of 'additive', 'maximum', 'minimum', 'composite', or
            'average'. Defaults to 'composite'.

        mapper : str, optional
            Volume mapper to use given by name. Options include:
            ``'fixed_point'``, ``'gpu'``, ``'open_gl'``, ``'smart'``,
            and ``'ugrid'``. If ``None`` the ``"volume_mapper"`` in the
            ``self._theme`` is used. If using ``'fixed_point'``,
            only ``ImageData`` types can be used.

            .. note::
                If a :class:`pyvista.UnstructuredGrid` is input, the ``'ugrid'``
                mapper (:vtk:`vtkUnstructuredGridVolumeRayCastMapper`) will be
                used regardless.

            .. note::
                The ``'smart'`` mapper chooses one of the other listed
                mappers based on rendering parameters and available
                hardware. Most of the time the ``'smart'`` simply checks
                if a GPU is available and if so, uses the ``'gpu'``
                mapper, otherwise using the ``'fixed_point'`` mapper.

            .. warning::
                The ``'fixed_point'`` mapper is CPU-based and will have
                lower performance than the ``'gpu'`` or ``'open_gl'``
                mappers.

        scalar_bar_args : dict, optional
            Dictionary of keyword arguments to pass when adding the
            scalar bar to the scene. For options, see
            :func:`pyvista.Plotter.add_scalar_bar`.

        show_scalar_bar : bool
            If ``False``, a scalar bar will not be added to the
            scene. Defaults to ``True``.

        annotations : dict, optional
            Pass a dictionary of annotations. Keys are the float
            values in the scalars range to annotate on the scalar bar
            and the values are the string annotations.

        pickable : bool, optional
            Set whether this mesh is pickable.

        preference : str, optional
            When ``mesh.n_points == mesh.n_cells`` and setting
            scalars, this parameter sets how the scalars will be
            mapped to the mesh. Default ``'point'``, causes the
            scalars will be associated with the mesh points. Can be
            either ``'point'`` or ``'cell'``.

        opacity_unit_distance : float, optional
            Set/Get the unit distance on which the scalar opacity
            transfer function is defined. Meaning that over that
            distance, a given opacity (from the transfer function) is
            accumulated. This is adjusted for the actual sampling
            distance during rendering. By default, this is the length
            of the diagonal of the bounding box of the volume divided
            by the dimensions.

        shade : bool, default: False
            Default off. If shading is turned on, the mapper may
            perform shading calculations - in some cases shading does
            not apply (for example, in a maximum intensity projection)
            and therefore shading will not be performed even if this
            flag is on.

        diffuse : float, default: 0.7
            The diffuse lighting coefficient.

        specular : float, default: 0.2
            The specular lighting coefficient.

        specular_power : float, default: 10.0
            The specular power. Between ``0.0`` and ``128.0``.

        render : bool, default: True
            Force a render when True.

        user_matrix : TransformLike, default: np.eye(4)
            Matrix passed to the Volume class before rendering. This affects the
            actor/rendering only, not the input volume itself. The user matrix is the
            last transformation applied to the actor before rendering. Defaults to the
            identity matrix.

        log_scale : bool, default: False
            Use log scale when mapping data to colors. Scalars less
            than zero are mapped to the smallest representable
            positive float.

        **kwargs : dict, optional
            Optional keyword arguments.

        Returns
        -------
        pyvista.plotting.volume.Volume | list[pyvista.plotting.volume.Volume]
            Volume actor, or one per leaf dataset of a :class:`~pyvista.MultiBlock`.

        Examples
        --------
        .. pyvista-plot::
            :force_static:

            Show a built-in volume example with the ``coolwarm`` colormap.

            >>> from pyvista import examples
            >>> import pyvista as pv
            >>> bolt_nut = examples.download_bolt_nut()
            >>> pl = pv.Plotter()
            >>> _ = pl.add_volume(bolt_nut, cmap='coolwarm')
            >>> pl.show()

            Create a volume from scratch and plot it using single vector of
            scalars.

            >>> import pyvista as pv
            >>> grid = pv.ImageData(dimensions=(9, 9, 9))
            >>> grid['scalars'] = -grid.x
            >>> pl = pv.Plotter()
            >>> _ = pl.add_volume(grid, opacity='linear')
            >>> pl.show()

            Plot a volume from scratch using RGBA scalars

            >>> import pyvista as pv
            >>> import numpy as np
            >>> grid = pv.ImageData(dimensions=(5, 20, 20))
            >>> scalars = grid.points - (grid.origin)
            >>> scalars /= scalars.max()
            >>> opacity = np.linalg.norm(grid.points - grid.center, axis=1).reshape(-1, 1)
            >>> opacity /= opacity.max()
            >>> scalars = np.hstack((scalars, opacity**3))
            >>> scalars *= 255
            >>> pl = pv.Plotter()
            >>> vol = pl.add_volume(grid, scalars=scalars.astype(np.uint8))
            >>> vol.prop.interpolation_type = 'linear'
            >>> pl.show()

            Plot an UnstructuredGrid.

            >>> from pyvista import examples
            >>> import pyvista as pv
            >>> mesh = examples.download_letter_a()
            >>> mesh['scalars'] = mesh.points[:, 1]
            >>> pl = pv.Plotter()
            >>> _ = pl.add_volume(mesh, opacity_unit_distance=0.1)
            >>> pl.show()

        """
        # Supported aliases
        clim = kwargs.pop('rng', clim)
        cmap = kwargs.pop('colormap', cmap)
        culling = kwargs.pop('backface_culling', culling)

        if 'scalar' in kwargs:
            msg = (
                '`scalar` is an invalid keyword argument for `add_mesh`. '
                'Perhaps you mean `scalars` with an s?'
            )
            raise TypeError(msg)
        assert_empty_kwargs(**kwargs)

        if show_scalar_bar is None:
            show_scalar_bar = bool(self._theme.show_scalar_bar or scalar_bar_args)

        if culling is True:
            culling = 'backface'

        if mapper is None:
            # Default mapper choice. Overridden later if UnstructuredGrid
            mapper = self._theme.volume_mapper  # type: ignore[assignment, ty:invalid-assignment]

        # only render when the plotter has already been shown
        if render is None:
            render = not self._first_time

        # Convert the VTK data object to a pyvista wrapped object if necessary
        if not is_pyvista_dataset(volume):
            if isinstance(volume, np.ndarray):
                volume = cast('ImageData', wrap(volume))
                if resolution is None:
                    resolution = [1, 1, 1]
                elif len(resolution) != 3:
                    msg = 'Invalid resolution dimensions.'
                    raise ValueError(msg)
                volume.spacing = resolution
            _validation.check_instance(volume, (pv.DataSet, pv.MultiBlock), name='volume')
        else:
            # HACK: Make a copy so the original object is not altered.
            #       Also, place all data on the nodes as issues arise when
            #       volume rendering on the cells.
            volume = volume.cell_data_to_point_data()
        assert isinstance(volume, (pv.DataSet, pv.MultiBlock))  # noqa: S101

        if name is None:
            name = f'{type(volume).__name__}({volume.memory_address})'

        if isinstance(volume, pv.MultiBlock):
            cmaps: list[ColormapOptions] = [
                'Reds',
                'Greens',
                'Blues',
                'Greys',
                'Oranges',
                'Purples',
            ]
            cycler = itertools.cycle(cmaps)
            # Prepare all blocks before replacing anything in the renderer. A later
            # block can fail validation even when the first one is valid.
            prepared = []
            for block in volume.recursive_iterator(skip_none=True):
                color = next(cycler) if multi_colors else cmap

                prepared.append(
                    self._prepare_volume(
                        block.cell_data_to_point_data(),
                        opacity=opacity,
                        n_colors=n_colors,
                        cmap=color,
                        flip_scalars=flip_scalars,
                        ambient=ambient,
                        categories=categories,
                        clim=clim,
                        mapper=mapper,
                        opacity_unit_distance=opacity_unit_distance,
                        shade=shade,
                        diffuse=diffuse,
                        specular=specular,
                        specular_power=specular_power,
                        show_scalar_bar=show_scalar_bar,
                    )
                )
            if not prepared:
                return []

            renderer = self.renderer
            # Check renderer constraints before removing the old group.
            _normalize_culling(culling=culling)
            titles = {bar.get('title', '') for _, _, bar in prepared if bar is not None}
            needed = titles - self.scalar_bars.keys()
            if len(needed) > len(self._scalar_bar_slots):
                # Only bars used exclusively by the old group will free a slot.
                old = [
                    child for child, parent in renderer._actor_parents.items() if parent == name
                ]
                if (existing := renderer.actors.get(name)) is not None:
                    old.append(existing)
                mappers = {
                    get_mapper()
                    for actor in old
                    if callable(get_mapper := getattr(actor, 'GetMapper', None))
                }
                freed = sum(
                    title not in titles and bool(owners) and all(m in mappers for m in owners)
                    for title, owners in self.scalar_bars._scalar_bar_mappers.items()
                    if title in self._scalar_bar_slot_lookup
                )
                if len(needed) > len(self._scalar_bar_slots) + freed:
                    msg = f'Maximum number of color bars ({pv.MAX_N_COLOR_BARS}) reached.'
                    raise RuntimeError(msg)

            if (
                renderer.remove_actor(name, reset_camera=False, render=False)
                and reset_camera is None
            ):
                reset_camera = False

            # A generated name must not replace an independent actor or another named group.
            reserved = set(renderer.actors)
            reserved.update(
                parent for parent in renderer._actor_parents.values() if isinstance(parent, str)
            )
            actors: list[Volume] = []
            for idx, (a, block_mapper, bar_args) in enumerate(prepared):
                next_name = f'{name}-{idx}'
                if next_name in reserved:
                    suffix = 1
                    while f'{name}-{idx}-{suffix}' in reserved:
                        suffix += 1
                    next_name = f'{name}-{idx}-{suffix}'
                self.volume = a
                self.mapper = block_mapper
                self.add_actor(
                    a,
                    reset_camera=reset_camera,
                    name=next_name,
                    culling=culling,
                    pickable=pickable,
                    render=False,
                )
                renderer._link_actor(a, name)
                actors.append(a)
                if bar_args is not None:
                    bar_args['render'] = False
                    self.add_scalar_bar(**bar_args)
            if render:
                self.render()
            return actors

        self.volume, self.mapper, bar_args = self._prepare_volume(
            volume,
            scalars=scalars,
            clim=clim,
            opacity=opacity,
            n_colors=n_colors,
            cmap=cmap,
            flip_scalars=flip_scalars,
            ambient=ambient,
            categories=categories,
            blending=blending,
            mapper=mapper,
            scalar_bar_args=scalar_bar_args,
            show_scalar_bar=show_scalar_bar,
            annotations=annotations,
            preference=preference,
            opacity_unit_distance=opacity_unit_distance,
            shade=shade,
            diffuse=diffuse,
            specular=specular,
            specular_power=specular_power,
            user_matrix=user_matrix,
            log_scale=log_scale,
        )
        actor, _ = self.add_actor(
            self.volume,
            reset_camera=reset_camera,
            name=name,
            culling=culling,
            pickable=pickable,
            render=render,
        )

        # Add scalar bar if scalars are available
        if bar_args is not None:
            self.add_scalar_bar(**bar_args)

        self.renderer.Modified()
        return actor

    def _prepare_volume(
        self,
        volume: DataSet,
        *,
        scalars: str | NDArray[np.floating] | None = None,
        clim: float | tuple[float, float] | None = None,
        opacity: float | OpacityOptions | VectorLikeFloat = 'linear',
        n_colors: int = 256,
        cmap: ColormapOptions | LookupTable | None = None,
        flip_scalars: bool = False,
        ambient: float | None = None,
        categories: bool | int = False,
        blending: Literal['additive', 'maximum', 'minimum', 'composite', 'average'] = 'composite',
        mapper: Literal['fixed_point', 'gpu', 'open_gl', 'smart', 'ugrid'] | None = None,
        scalar_bar_args: ScalarBarArgs | None = None,
        show_scalar_bar: bool | None = None,
        annotations: dict[float, str] | None = None,
        preference: PointLiteral | CellLiteral = 'point',
        opacity_unit_distance: float | None = None,
        shade: bool = False,
        diffuse: float = 0.7,
        specular: float = 0.2,
        specular_power: float = 10.0,
        user_matrix: TransformLike | None = None,
        log_scale: bool = False,
    ) -> tuple[Volume, _BaseMapper, ScalarBarArgs | None]:
        """Build one volume without changing the current scene."""
        scalar_bar_args = {} if scalar_bar_args is None else scalar_bar_args.copy()
        if user_matrix is None:
            user_matrix = np.eye(4)
        # Make sure structured grids are not less than 3D
        # ImageData and RectilinearGrid should be olay as <3D
        if isinstance(volume, pv.StructuredGrid) and any(d < 2 for d in volume.dimensions):
            msg = 'StructuredGrids must be 3D dimensional.'
            raise ValueError(msg)

        if isinstance(volume, pv.PolyData):
            msg = f'Type {type(volume)} not supported for volume rendering as it is not 3D.'
            raise TypeError(msg)
        elif not isinstance(
            volume,
            (pv.ImageData, pv.RectilinearGrid, pv.UnstructuredGrid),
        ):
            volume = volume.cast_to_unstructured_grid()

        # Override mapper choice for UnstructuredGrid
        if isinstance(volume, pv.UnstructuredGrid):
            # Unstructured grid must be all tetrahedrals
            if not (volume.celltypes == pv.CellType.TETRA).all():
                volume = volume.triangulate()
            mapper = 'ugrid'

        if mapper == 'fixed_point' and not isinstance(volume, pv.ImageData):
            msg = (
                f'Type {type(volume)} not supported for volume rendering with the '
                f'`"fixed_point"` mapper. Use `pyvista.ImageData`.'
            )
            raise TypeError(msg)
        elif isinstance(volume, pv.UnstructuredGrid) and mapper != 'ugrid':
            msg = (
                f'Type {type(volume)} not supported for volume rendering with the '
                f'`{mapper}` mapper. Use the "ugrid" mapper or simply leave as None.'
            )
            raise TypeError(msg)

        volume = cast('DataSet', volume)
        if opacity_unit_distance is None and not isinstance(volume, pv.UnstructuredGrid):
            opacity_unit_distance = volume.length / (np.mean(volume.dimensions) - 1)

        if scalars is None:
            # Make sure scalars components are not vectors/tuples
            scalars = volume.active_scalars
            # Don't allow plotting of string arrays by default
            if scalars is not None and np.issubdtype(scalars.dtype, np.number):
                scalar_bar_args.setdefault('title', volume.active_scalars_info[1])  # type: ignore[typeddict-item, ty:no-matching-overload]
            else:
                msg = 'No scalars to use for volume rendering.'
                raise MissingDataError(msg)

        title = 'Data'
        if isinstance(scalars, str):
            title = scalars
            scalars = get_array(volume, scalars, preference=preference, err=True)
            scalar_bar_args.setdefault('title', title)
        elif not isinstance(scalars, np.ndarray):
            scalars = np.asarray(scalars)  # type: ignore[unreachable]
        scalars = cast('NDArray[np.floating]', scalars)

        if not np.issubdtype(scalars.dtype, np.number):
            msg = 'Non-numeric scalars are currently not supported for volume rendering.'
            raise TypeError(msg)

        if scalars.ndim != 1:
            if scalars.ndim != 2:
                msg = '`add_volume` only supports scalars with 1 or 2 dimensions'
                raise ValueError(msg)
            if scalars.shape[1] != 4 or scalars.dtype != np.uint8:
                msg = (
                    f'`add_volume` only supports scalars with 2 dimension that have '
                    f'4 components of datatype np.uint8, scalars have shape {scalars.shape} '
                    f'and datatype {scalars.dtype}'
                )
                raise ValueError(msg)
            if opacity != 'linear':
                opacity = 'linear'
                warn_external('Ignoring custom opacity due to RGBA scalars.')

        # Define mapper, volume, and add the correct properties
        mappers_lookup = {
            'fixed_point': FixedPointVolumeRayCastMapper,
            'gpu': GPUVolumeRayCastMapper,
            'open_gl': OpenGLGPUVolumeRayCastMapper,
            'smart': SmartVolumeMapper,
            'ugrid': UnstructuredGridVolumeRayCastMapper,
        }
        if not isinstance(mapper, str) or mapper not in mappers_lookup.keys():
            msg = (
                f'Mapper ({mapper}) unknown. Available volume mappers include: '
                f'{", ".join(mappers_lookup.keys())}'
            )
            raise TypeError(msg)
        volume_mapper = mappers_lookup[mapper](theme=self._theme)

        category_values = None
        if categories is True and scalars.ndim == 1 and not isinstance(cmap, pv.LookupTable):
            category_values = np.unique(scalars[~np.isnan(scalars)]).astype(float)
            if category_values.size:
                n_colors = len(category_values)
                if clim is None:
                    clim = _category_range(category_values)
            else:
                category_values = None

        # Set scalars range
        if clim is None:
            clim = _default_scalar_range(np.nanmin(scalars), np.nanmax(scalars), scalars.dtype)
        elif isinstance(clim, (float, int)):
            clim = (-clim, clim)

        if log_scale and clim[0] <= 0:
            clim = (sys.float_info.min, clim[1])

        volume[title] = scalars
        volume.active_scalars_name = title

        # Scalars interpolation approach
        if scalars.shape[0] == volume.n_points:
            volume_mapper.scalar_map_mode = 'point'
        elif scalars.shape[0] == volume.n_cells:
            volume_mapper.scalar_map_mode = 'cell'
        else:
            raise_not_matching(scalars, volume)

        volume_mapper.scalar_range = clim

        if isinstance(cmap, pv.LookupTable):
            volume_mapper.lookup_table = cmap
        else:
            if cmap is None:
                cmap = self._theme.cmap

            cmap_obj = get_cmap_safe(cmap)
            if categories and categories is not True and isinstance(categories, int):
                n_colors = categories

            if flip_scalars:
                cmap_obj = cmap_obj.reversed()

            # Set colormap and build lookup table
            volume_mapper.lookup_table.apply_cmap(cmap_obj, n_colors)
            volume_mapper.lookup_table.apply_opacity(opacity)
            volume_mapper.lookup_table.scalar_range = clim
            volume_mapper.lookup_table.log_scale = log_scale
            if category_values is not None:
                labels = _apply_categories(
                    volume_mapper.lookup_table, category_values, annotations
                )
                scalar_bar_args.setdefault('tick_locations', labels)
                integral = np.array_equal(category_values, np.round(category_values))
                scalar_bar_args.setdefault('fmt', '%.0f' if integral else '%g')
            elif isinstance(annotations, dict):
                volume_mapper.lookup_table.annotations = annotations

        volume_mapper.dataset = volume
        volume_mapper.blend_mode = blending
        volume_mapper.update()

        actor = Volume()
        actor.mapper = volume_mapper
        actor.user_matrix = user_matrix

        actor.prop = VolumeProperty(
            lookup_table=volume_mapper.lookup_table,
            ambient=ambient,
            shade=shade,
            specular=specular,
            specular_power=specular_power,
            diffuse=diffuse,
            opacity_unit_distance=opacity_unit_distance,
        )

        if scalars.ndim == 2:
            actor.prop.independent_components = False
            show_scalar_bar = False

        return actor, volume_mapper, scalar_bar_args if show_scalar_bar else None

    def add_silhouette(
        self,
        mesh: DataSet | MultiBlock[Any] | _vtk.vtkAlgorithm | _vtk.vtkAlgorithmOutput,
        *,
        color: ColorLike | None = None,
        line_width: float | None = None,
        opacity: float | None = None,
        feature_angle: float | None = None,
        decimate: float | None = None,
    ) -> Actor:
        """Add a silhouette of a PyVista or VTK dataset to the scene.

        A silhouette can also be generated directly in
        :func:`add_mesh <pyvista.Plotter.add_mesh>`. See also
        :ref:`silhouette_example`.

        Parameters
        ----------
        mesh : DataSet | :vtk:`vtkAlgorithm`
            Mesh or mesh-producing algorithm for generating silhouette
            to plot.

        color : ColorLike, optional
            Color of the silhouette lines.

        line_width : float, optional
            Silhouette line width.

        opacity : float, optional
            Line transparency between ``0`` and ``1``.

        feature_angle : float, optional
            If set, display sharp edges exceeding that angle in degrees.

        decimate : float, optional
            Level of decimation between ``0`` and ``1``. Decimating will
            improve rendering performance. A good rule of thumb is to
            try ``0.9``  first and decrease until the desired rendering
            performance is achieved.

        Returns
        -------
        pyvista.Actor
            Actor of the silhouette.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> bunny = examples.download_bunny()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(bunny, color='lightblue')
        >>> _ = pl.add_silhouette(bunny, color='red', line_width=8.0)
        >>> pl.view_xy()
        >>> pl.show()

        """
        return self._add_silhouette(
            mesh,
            color=color,
            line_width=line_width,
            opacity=opacity,
            feature_angle=feature_angle,
            decimate=decimate,
            render=True,
        )

    def _add_silhouette(
        self,
        mesh: DataSet | MultiBlock[Any] | _vtk.vtkAlgorithm | _vtk.vtkAlgorithmOutput,
        *,
        render: bool,
        color: ColorLike | None = None,
        line_width: float | None = None,
        opacity: float | None = None,
        feature_angle: float | None = None,
        decimate: float | None = None,
    ) -> Actor:
        """Add a silhouette alone or as part of a mesh render."""
        mesh, algo = algorithm_to_mesh_handler(mesh)
        if not isinstance(mesh, pv.PolyData):
            algo = extract_surface_algorithm(algo or mesh)
            mesh, algo = algorithm_to_mesh_handler(algo)

        silhouette_params = self._theme.silhouette.to_dict()

        if color is None:
            color = silhouette_params['color']
        if line_width is None:
            line_width = silhouette_params['line_width']
        if opacity is None:
            opacity = silhouette_params['opacity']
        if feature_angle is None:
            feature_angle = silhouette_params['feature_angle']
        if decimate is None:
            decimate = silhouette_params['decimate']

        # At this point we are dealing with a pipeline, so no `algo or mesh`
        if decimate:
            # Always triangulate as decimation filters needs it
            # and source mesh could have been any type
            algo = triangulate_algorithm(algo or mesh)
            algo = decimation_algorithm(algo, decimate)
            mesh, algo = algorithm_to_mesh_handler(algo)

        alg = _vtk.vtkPolyDataSilhouette()
        set_algorithm_input(alg, algo or mesh)
        alg.SetCamera(self.renderer.camera)
        if feature_angle is not None:
            alg.SetEnableFeatureAngle(True)
            alg.SetFeatureAngle(feature_angle)
        else:
            alg.SetEnableFeatureAngle(False)
        mapper = DataSetMapper(theme=self._theme)
        mapper.SetInputConnection(alg.GetOutputPort())
        actor, prop = self.add_actor(mapper, render=render)
        prop.SetColor(Color(color).float_rgb)  # type: ignore[call-overload, ty:invalid-argument-type]
        prop.SetOpacity(opacity)
        prop.SetLineWidth(line_width)

        return actor

    def update_scalar_bar_range(
        self, clim: float | Sequence[float], name: str | None = None
    ) -> None:
        """Update the value range of the active or named scalar bar.

        Every mapper sharing the scalar bar follows the new range.

        Parameters
        ----------
        clim : sequence[float]
            The new range of scalar bar. For example ``[-1, 2]``.

        name : str, optional
            The title of the scalar bar to update.

        Examples
        --------
        Update the range of a named scalar bar.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> mesh['height'] = mesh.points[:, 2]
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(
        ...     mesh,
        ...     scalars='height',
        ...     clim=(-0.5, 0.5),
        ...     scalar_bar_args={'title': 'Height'},
        ... )
        >>> pl.update_scalar_bar_range((-1, 1), name='Height')
        >>> pl.show()

        """
        if isinstance(clim, (float, int)):
            clim = (-clim, clim)
        if len(clim) != 2:
            msg = 'clim argument must be a length 2 iterable of values: (min, max).'
            raise TypeError(msg)
        if name is None:
            if self.mapper is None:
                msg = 'This plotter does not have an active mapper.'
                raise AttributeError(msg)
            titles = [
                title
                for title, mappers in self.scalar_bars._scalar_bar_mappers.items()
                if self.mapper in mappers
            ]
            if not titles:
                self.mapper.scalar_range = clim
                return
        elif name in self.scalar_bars._scalar_bar_mappers:
            titles = [name]
        else:
            msg = f'Name ({name!r}) not valid/not found in this plotter.'
            raise ValueError(msg)

        # every mapper sharing a scalar bar follows its range
        for title in titles:
            for mh in self.scalar_bars._scalar_bar_mappers[title]:
                mh.scalar_range = clim
            self.scalar_bars._resync_titles.add(title)

    def clear_actors(self) -> None:
        """Clear actors from all renderers.

        Examples
        --------
        Add a mesh to each subplot, then remove both actors.

        >>> import pyvista as pv
        >>> pl = pv.Plotter(shape=(1, 2))
        >>> pl.subplot(0, 0)
        >>> _ = pl.add_mesh(pv.Sphere())
        >>> pl.subplot(0, 1)
        >>> _ = pl.add_mesh(pv.Cube())
        >>> [bool(renderer.actors) for renderer in pl.renderers]
        [True, True]
        >>> pl.clear_actors()
        >>> [bool(renderer.actors) for renderer in pl.renderers]
        [False, False]

        """
        self.renderers.clear_actors()

    def clear(self) -> None:
        """Clear plot by removing all actors and properties.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(pv.Sphere())
        >>> pl.clear()
        >>> pl.renderer.actors
        {}

        """
        self.renderers.clear()
        self.scalar_bars.clear()
        self.mesh = None
        self.mapper = None

    def link_views(self, views: int | Iterable[int] | None = 0) -> None:
        """Link the views' cameras.

        Parameters
        ----------
        views : int | tuple | list, default: 0
            If ``views`` is int, link the views to the given view
            index or if ``views`` is a tuple or a list, link the given
            views cameras.

        See Also
        --------
        subplot

        Examples
        --------
        Not linked view case.

        >>> import pyvista as pv
        >>> from pyvista import demos
        >>> ocube = demos.orientation_cube()
        >>> pl = pv.Plotter(shape=(1, 2))
        >>> pl.subplot(0, 0)
        >>> _ = pl.add_mesh(ocube['cube'], show_edges=True)
        >>> _ = pl.add_mesh(ocube['x_p'], color='blue')
        >>> _ = pl.add_mesh(ocube['x_n'], color='blue')
        >>> _ = pl.add_mesh(ocube['y_p'], color='green')
        >>> _ = pl.add_mesh(ocube['y_n'], color='green')
        >>> _ = pl.add_mesh(ocube['z_p'], color='red')
        >>> _ = pl.add_mesh(ocube['z_n'], color='red')
        >>> pl.camera_position = 'yz'
        >>> pl.subplot(0, 1)
        >>> _ = pl.add_mesh(ocube['cube'], show_edges=True)
        >>> _ = pl.add_mesh(ocube['x_p'], color='blue')
        >>> _ = pl.add_mesh(ocube['x_n'], color='blue')
        >>> _ = pl.add_mesh(ocube['y_p'], color='green')
        >>> _ = pl.add_mesh(ocube['y_n'], color='green')
        >>> _ = pl.add_mesh(ocube['z_p'], color='red')
        >>> _ = pl.add_mesh(ocube['z_n'], color='red')
        >>> pl.show_axes()
        >>> pl.show()

        Linked view case.

        >>> pl = pv.Plotter(shape=(1, 2))
        >>> pl.subplot(0, 0)
        >>> _ = pl.add_mesh(ocube['cube'], show_edges=True)
        >>> _ = pl.add_mesh(ocube['x_p'], color='blue')
        >>> _ = pl.add_mesh(ocube['x_n'], color='blue')
        >>> _ = pl.add_mesh(ocube['y_p'], color='green')
        >>> _ = pl.add_mesh(ocube['y_n'], color='green')
        >>> _ = pl.add_mesh(ocube['z_p'], color='red')
        >>> _ = pl.add_mesh(ocube['z_n'], color='red')
        >>> pl.camera_position = 'yz'
        >>> pl.subplot(0, 1)
        >>> _ = pl.add_mesh(ocube['cube'], show_edges=True)
        >>> _ = pl.add_mesh(ocube['x_p'], color='blue')
        >>> _ = pl.add_mesh(ocube['x_n'], color='blue')
        >>> _ = pl.add_mesh(ocube['y_p'], color='green')
        >>> _ = pl.add_mesh(ocube['y_n'], color='green')
        >>> _ = pl.add_mesh(ocube['z_p'], color='red')
        >>> _ = pl.add_mesh(ocube['z_n'], color='red')
        >>> pl.show_axes()
        >>> pl.link_views()
        >>> pl.show()

        """
        if isinstance(views, (int, np.integer)):
            camera = self.renderers[views].camera  # type: ignore[ty:invalid-argument-type]
            camera_status = self.renderers[views].camera.is_set  # type: ignore[ty:invalid-argument-type]
            for renderer in self.renderers:
                renderer.camera = camera
                renderer.camera.is_set = camera_status
            return
        views = np.asarray(views)
        if np.issubdtype(views.dtype, np.integer):
            camera = self.renderers[views[0]].camera
            camera_status = self.renderers[views[0]].camera.is_set
            for view_index in views:
                self.renderers[view_index].camera = camera
                self.renderers[view_index].camera.is_set = camera_status
        else:
            msg = f'Expected type is int, list or tuple: {type(views)} is given'
            raise TypeError(msg)

    def unlink_views(self, views: int | Iterable[int] | None = None) -> None:
        """Unlink the views' cameras.

        Parameters
        ----------
        views : int | tuple | list, optional
            If ``views`` is None unlink all the views, if ``views``
            is int unlink the selected view's camera or if ``views``
            is a tuple or a list, unlink the given views cameras.

        See Also
        --------
        link_views

        Examples
        --------
        Link two subplots so they share a camera.

        >>> import pyvista as pv
        >>> pl = pv.Plotter(shape=(1, 2))
        >>> _ = pl.add_mesh(pv.Cone())
        >>> left_camera = pl.camera
        >>> pl.subplot(0, 1)
        >>> _ = pl.add_mesh(pv.Cone())
        >>> pl.link_views()
        >>> pl.camera is left_camera
        True

        Unlink the right subplot to adjust its camera independently.

        >>> pl.unlink_views(1)
        >>> pl.camera is left_camera
        False
        >>> left_camera.view_angle = 30.0
        >>> pl.camera.view_angle = 15.0
        >>> left_camera.view_angle
        30.0
        >>> pl.camera.view_angle
        15.0

        """
        if views is None:
            for renderer in self.renderers:
                renderer.camera = Camera()
                renderer.reset_camera()
                renderer.camera.is_set = False
        elif isinstance(views, int):
            self.renderers[views].camera = Camera()
            self.renderers[views].reset_camera()
            self.renderers[views].camera.is_set = False
        elif isinstance(views, Iterable):
            for view_index in views:
                self.renderers[view_index].camera = Camera()
                self.renderers[view_index].reset_camera()
                self.renderers[view_index].camera_set = False
        else:
            msg = f'Expected type is None, int, list or tuple: {type(views)} is given'  # type: ignore[unreachable]
            raise TypeError(msg)

    @_wraps(ScalarBars.add_scalar_bar)
    def add_scalar_bar(
        self, title: str = '', **kwargs
    ) -> _vtk.vtkScalarBarActor | None:  # numpydoc ignore=PR01,RT01
        """Wrap for ``ScalarBars.add_scalar_bar``."""
        # only render when the plotter has already been shown
        render = kwargs.get('render')
        if render is None:
            kwargs['render'] = not self._first_time

        # check if mapper, lookup_table, or cmap exists; the three ways of
        # specifying the mapping. Only use saved mapper if none are specified.
        # No input validation here; ScalarBars.add_scalar_bar will raise
        # ValueError if more than one of mapper/lookup_table/cmap is provided.
        mapper = kwargs.get('mapper')
        lookup_table = kwargs.get('lookup_table')
        cmap = kwargs.get('cmap')
        if mapper is None and lookup_table is None and cmap is None:
            if self.mapper is None:
                msg = (
                    'Neither `cmap`/`clim`, `lookup_table`, or `mapper` provided.'
                    ' To use an existing Mapper, add a mesh with scalars first.'
                )
                raise AttributeError(msg)
            kwargs['mapper'] = self.mapper

        interactive = kwargs.get('interactive')
        if interactive is None:
            interactive = self._theme.interactive
            if self.shape != (1, 1):
                interactive = False
            kwargs['interactive'] = interactive
        elif interactive and self.shape != (1, 1):
            msg = 'Interactive scalar bars disabled for multi-renderer plots'
            raise ValueError(msg)
        # by default, use the plotter local theme
        kwargs.setdefault('theme', self._theme)
        return self.scalar_bars.add_scalar_bar(title, **kwargs)

    def _clear_render_window(self) -> None:
        """Clear the render window."""
        if self._render_window is not None:
            self._render_window.Finalize()
            self._render_window.RemoveAllObservers()
            if (
                sys.platform == 'darwin'
                and self.iren is not None
                and self.iren.interactor is not None
            ):
                # Flush pending Cocoa events so the macOS window server
                # actually dismisses the window. Without this, the NSWindow
                # is removed from NSApp.windows() but the window server
                # still draws it as a frozen "zombie" window.
                self.iren.interactor.ProcessEvents()
            self._render_window = None

    def close(self) -> None:
        """Close the render window."""
        # Stop any background `orbit_on_path(threaded=True)` thread before
        # tearing anything else down, so it stops touching this plotter's
        # VTK objects once they're cleared.
        if self._orbit_thread is not None:
            # no branch: whether the thread already finished is timing-dependent
            if self._orbit_thread.is_alive():  # pragma: no branch
                # `_orbit_stop_event` is always set alongside `_orbit_thread` in
                # `orbit_on_path`, so it can't be `None` here.
                assert self._orbit_stop_event is not None  # noqa: S101
                self._orbit_stop_event.set()
                self._orbit_thread.join(timeout=5)

        # optionally run just prior to exiting the plotter
        if self._before_close_callback is not None:
            self._before_close_callback(self)  # type: ignore[arg-type, ty:invalid-argument-type]
            self._before_close_callback = None

        # Suppress interactor-initiated renders for the rest of teardown.
        if self.iren is not None and self.iren.interactor is not None:
            self.iren.interactor.EnableRenderOff()

        # Tear down plotter components first (in reverse construction
        # order) so that widgets / pickers release their VTK observers
        # before the renderers and render window go away.
        for component in reversed(getattr(self, '_components', ())):
            hook = getattr(component, '__plotter_close__', None)
            if hook is not None:
                hook()

        # Renderer has an axes widget, so close it.
        self.renderers.close()
        self.renderers.remove_all_lights()

        # Grab screenshots of last render
        # self.last_image = self.screenshot(None, return_img=True)
        # self.last_image_depth = self.get_image_depth()

        self.mesh = None
        self.mapper = None
        self.text = None

        self._clear_render_window()
        if self.iren is not None:
            self.iren.close()
            self.iren = None

        # end movie
        if self.mwriter is not None:
            try:
                self.mwriter.close()
            except Exception as e:  # noqa: BLE001 - finish closing the plotter
                warn_external(f'Failed to finalize the movie file, it may be incomplete:\n{e}')
            finally:
                self.mwriter = None

        # Remove the global reference to this plotter unless building the
        # gallery to allow it to collect.
        if not pv.BUILDING_GALLERY and _ALL_PLOTTERS is not None:
            _ALL_PLOTTERS.pop(self._id_name, None)

        # this helps managing closed plotters
        self._closed = True

    def deep_clean(self) -> None:
        """Clean the plotter of the memory."""
        if hasattr(self, 'renderers'):
            self.renderers.deep_clean()
        # Run deep-clean hooks on constructed components in reverse order.
        for component in reversed(getattr(self, '_components', ())):
            hook = getattr(component, '__plotter_deep_clean__', None)
            if hook is not None:
                hook()
        self.mesh = None
        self.mapper = None
        self.volume = None
        self.text = None

    # fmt: off
    # ruff: disable[E501]
    @overload
    def add_text(self, text: str, *, position: TextPositionOptions = ..., font_size: int | None = ..., color: ColorLike | None = ..., font: FontFamilyOptions | None = ..., shadow: bool = ..., name: str | None = ..., viewport: bool = ..., orientation: float = ..., font_file: str | None = ..., render: bool = ...) -> CornerAnnotation: ...
    @overload
    def add_text(self, text: str, *, position: Sequence[float] | None, font_size: int | None = ..., color: ColorLike | None = ..., font: FontFamilyOptions | None = ..., shadow: bool = ..., name: str | None = ..., viewport: bool = ..., orientation: float = ..., font_file: str | None = ..., render: bool = ...) -> Text: ...
    @overload
    def add_text(self, text: str, *, position: TextPositionOptions | Sequence[float] | None = ..., font_size: int | None = ..., color: ColorLike | None = ..., font: FontFamilyOptions | None = ..., shadow: bool = ..., name: str | None = ..., viewport: bool = ..., orientation: float = ..., font_file: str | None = ..., render: bool = ...) -> CornerAnnotation | Text: ...
    # ruff: enable[E501]
    # fmt: on
    def add_text(
        self,
        text: str,
        *,
        position: TextPositionOptions | Sequence[float] | None = 'upper_left',
        font_size: int | None = 18,
        color: ColorLike | None = None,
        font: FontFamilyOptions | None = None,
        shadow: bool = False,
        name: str | None = None,
        viewport: bool = False,
        orientation: float = 0.0,
        font_file: str | None = None,
        render: bool = True,
    ) -> CornerAnnotation | Text:
        """Add text to plot object in the top left corner by default.

        Parameters
        ----------
        text : str
            The text to add the rendering.

        position : str | sequence[float], default: "upper_left"
            Position to place the bottom left corner of the text box.
            If tuple is used, the position of the text uses the pixel
            coordinate system (default). In this case,
            it returns a more general :vtk:`vtkOpenGLTextActor`.
            If string name is used, it returns a :vtk:`vtkCornerAnnotation`
            object normally used for fixed labels (like title or ``xlabel``).
            Default is to find the top left corner of the rendering window
            and place text box up there. Available position: ``'lower_left'``,
            ``'lower_right'``, ``'upper_left'``, ``'upper_right'``,
            ``'lower_edge'``, ``'upper_edge'``, ``'right_edge'``, and
            ``'left_edge'``.

        font_size : float, default: 18
            Sets the size of the title font.

        color : ColorLike, optional
            Either a string, RGB list, or hex color string. For example:

            * ``color='white'``
            * ``color='w'``
            * ``color=[1.0, 1.0, 1.0]``
            * ``color='#FFFFFF'``

            Defaults to
            :attr:`pyvista.global_theme.font.color <pyvista.plotting.themes._Font.color>`.

        font : str, default: 'arial'
            Font name may be ``'courier'``, ``'times'``, or ``'arial'``.
            This is ignored if the ``font_file`` is set.

        shadow : bool, default: False
            Adds a black shadow to the text.

        name : str, optional
            The name for the added actor so that it can be easily updated.
            If an actor of this name already exists in the rendering window, it
            will be replaced by the new actor.

        viewport : bool, default: False
            If ``True`` and position is a tuple of float, uses the
            normalized viewport coordinate system (values between 0.0
            and 1.0 and support for HiDPI).

        orientation : float, default: 0.0
            Angle orientation of text counterclockwise in degrees. The text
            is rotated around an anchor point that may be on the edge or
            corner of the text. The default is horizontal (0.0 degrees).

        font_file : str, default: None
            The absolute file path to a local file containing a freetype
            readable font.

        render : bool, default: True
            Force a render when ``True``.

        Returns
        -------
        output : CornerAnnotation | Text
            Text actor added to plot.

        Examples
        --------
        .. pyvista-plot::
            :force_static:

            Add blue text to the upper right of the plotter.

            >>> import pyvista as pv
            >>> pl = pv.Plotter()
            >>> actor = pl.add_text(
            ...     'Sample Text',
            ...     position='upper_right',
            ...     color='blue',
            ...     shadow=True,
            ...     font_size=26,
            ... )
            >>> pl.show()

            Add text and use a custom freetype readable font file.

            >>> pl = pv.Plotter()
            >>> actor = pl.add_text(
            ...     'Text',
            ...     font_file='/home/user/Mplus2-Regular.ttf',
            ... )  # doctest:+SKIP

        """
        if font_size is None:
            font_size = self._theme.font.size
        if position is None:
            # Set the position of the text to the top left corner
            window_size = self.window_size
            x = (window_size[0] * 0.02) / self.shape[0]
            y = (window_size[1] * 0.85) / self.shape[0]
            position = [x, y]
        text_prop = TextProperty(
            theme=self._theme,
            color=color,
            font_family=font,
            orientation=orientation,
            font_file=font_file,
            shadow=shadow,
        )
        if isinstance(position, (int, str, bool)):
            actor: CornerAnnotation | Text = CornerAnnotation(
                position,  # type: ignore[ty:invalid-argument-type]
                text,
                linear_font_scale_factor=font_size // 2,
            )
        else:
            actor = Text(text=text, position=position)
            if viewport:
                actor.GetActualPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
                actor.GetActualPosition2Coordinate().SetCoordinateSystemToNormalizedViewport()
            text_prop.font_size = int(font_size * 2)
        actor.prop = text_prop
        self.text = actor
        self.add_actor(actor, reset_camera=False, name=name, pickable=False, render=render)
        return actor

    def _add_text_actor(
        self,
        text: str,
        *,
        position: TextPositionOptions | Sequence[float] = 'upper_left',
        font_size: float | None = None,
        color: ColorLike | None = None,
        font: FontFamilyOptions | None = None,
        shadow: bool = False,
        name: str | None = None,
        viewport: bool = False,
        orientation: float = 0.0,
        font_file: str | None = None,
        render: bool = True,
    ) -> Text:
        """Add text drawn by a text actor, wherever it is placed.

        Takes the same arguments as :meth:`add_text` and does the same thing, except
        that a named ``position`` is drawn by a :class:`~pyvista.Text` as well, rather
        than by a :class:`~pyvista.CornerAnnotation`.

        An annotation works out a font size of its own from the size of the viewport,
        which is what makes it convenient, but also means that it does not draw text
        at the size it is given, that the size it draws at changes as the window is
        resized, and that it draws nothing at all when it is made to use a size larger
        than the one it works out. A text actor draws text at the size it is given,
        which is what a caller which works out a size of its own needs of it.

        Parameters
        ----------
        text : str
            The text to draw.

        position : str | sequence[float], default: 'upper_left'
            Where to draw the text. Either one of the names :meth:`add_text` accepts,
            which places the text in that part of the viewport, or a coordinate,
            which is used as it is.

        font_size : float, optional
            Size of the font, defaulting to the size the theme asks for.

        color : ColorLike, optional
            Color of the text, defaulting to the color the theme asks for.

        font : str, optional
            Font family, one of ``'courier'``, ``'times'`` or ``'arial'``. Ignored
            when ``font_file`` is given.

        shadow : bool, default: False
            Draw a black shadow behind the text.

        name : str, optional
            Name to track the actor by, replacing any actor of the same name.

        viewport : bool, default: False
            Read a ``position`` given as a coordinate as a fraction of the size of the
            viewport rather than as pixels. A named ``position`` is always placed as a
            fraction of it.

        orientation : float, default: 0.0
            Angle to draw the text at, counterclockwise in degrees.

        font_file : str, optional
            Path to a font file to draw the text with.

        render : bool, default: True
            Render right away.

        Returns
        -------
        pyvista.Text
            The text actor which was added.

        """
        if font_size is None:
            font_size = self.theme.font.size
        prop = TextProperty(
            theme=self._theme,
            color=color,
            font_family=font,
            orientation=orientation,
            font_file=font_file,
            shadow=shadow,
        )
        # `add_text` draws a text actor at twice the font size it is given, which this
        # keeps to, so that the same font size means the same thing to both of them
        prop.font_size = int(font_size * 2)

        if isinstance(position, str):
            named = True
            if position not in _TEXT_POSITIONS:
                positions = ', '.join(repr(name) for name in _TEXT_POSITIONS)
                msg = f'Position {position!r} is not a coordinate or one of {positions}.'
                raise ValueError(msg)
            x, y, horizontal, vertical = _TEXT_POSITIONS[position]  # type: ignore[ty:invalid-argument-type]
            coordinate: Sequence[float] = (x, y)
            # Anchor the text to the part of the viewport it is placed in, so that it
            # stays there whatever size it is drawn at
            prop.justification_horizontal = horizontal
            prop.justification_vertical = vertical
        else:
            named = False
            coordinate = position

        actor = Text(text=text, position=coordinate)
        if named or viewport:
            actor.GetActualPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
            actor.GetActualPosition2Coordinate().SetCoordinateSystemToNormalizedViewport()
        actor.prop = prop
        self.add_actor(actor, reset_camera=False, name=name, pickable=False, render=render)
        return actor

    def open_movie(
        self, filename: str | Path, framerate: int = 24, quality: int = 5, **kwargs
    ) -> None:
        """Establish a connection to the ffmpeg writer.

        Requires ``imageio`` to be installed.

        Parameters
        ----------
        filename : str | Path
            Filename of the movie to open. Filename should end in mp4,
            but other file types may be supported. See :func:`imageio.get_writer()
            <imageio.v2.get_writer>`.

        framerate : int, default: 24
            Frames per second.

        quality : int, default: 5
            Quality 10 is the top possible quality for any codec. The
            range is ``0 - 10``. Higher quality leads to a larger file.

        **kwargs : dict, optional
            See the documentation for :func:`imageio.get_writer()
            <imageio.v2.get_writer>` for additional ``kwargs``.

        Notes
        -----
        See the documentation for :func:`imageio.get_writer() <imageio.v2.get_writer>`.

        Examples
        --------
        Open a MP4 movie and set the quality to maximum.

        >>> import imageio
        >>> import imageio_ffmpeg
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.open_movie('movie.mp4', quality=10)  # doctest:+SKIP

        """
        try:
            from imageio import get_writer  # type: ignore[ty:import-not-found]  # noqa: PLC0415
        except ModuleNotFoundError:  # pragma: no cover
            msg = 'Install imageio to use `open_movie` with:\n\n   pip install imageio'
            raise ModuleNotFoundError(msg) from None

        if (
            isinstance(pv.FIGURE_PATH, str) and not Path(filename).is_absolute()
        ):  # pragma: no cover
            filename = Path(pv.FIGURE_PATH) / filename
        self.mwriter = get_writer(filename, fps=framerate, quality=quality, **kwargs)

    def open_gif(
        self,
        filename: str | Path,
        *,
        loop: int = 0,
        fps: float = 10,
        palettesize: int = 256,
        subrectangles: bool = False,
        **kwargs,
    ) -> None:
        """Open a gif file.

        Requires ``imageio`` to be installed.

        Parameters
        ----------
        filename : str | Path
            Filename of the gif to open. Filename must end in ``"gif"``.

        loop : int, default: 0
            The number of iterations. Default value of 0 loops indefinitely.

        fps : float, default: 10
            The number of frames per second. If duration is not given, the
            duration for each frame is set to 1/fps.

        palettesize : int, default: 256
            The number of colors to quantize the image to. Is rounded to the
            nearest power of two. Must be between 2 and 256.

        subrectangles : bool, default: False
            If ``True``, will try and optimize the GIF by storing only the rectangular
            parts of each frame that change with respect to the previous.

            .. note::
               Setting this to ``True`` may help reduce jitter in colorbars.

        **kwargs : dict, optional
            See the documentation for :func:`imageio.get_writer() <imageio.v2.get_writer>`
            for additional ``kwargs``.

        Notes
        -----
        Consider using `pygifsicle
        <https://github.com/LucaCappelletti94/pygifsicle>`_ to reduce the final
        size of the gif. See `Optimizing a GIF using pygifsicle
        <https://imageio.readthedocs.io/en/stable/examples.html#optimizing-a-gif-using-pygifsicle>`_.

        Examples
        --------
        Open a GIF file, setting the frame rate to 8 frames per second and
        reducing the color space to 64.

        >>> import imageio
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.open_gif('movie.gif', fps=8, palettesize=64)  # doctest:+SKIP

        """
        try:
            from imageio import __version__  # type: ignore[ty:import-not-found]  # noqa: PLC0415
            from imageio import get_writer  # type: ignore[ty:import-not-found]  # noqa: PLC0415
        except ModuleNotFoundError:  # pragma: no cover
            msg = 'Install imageio to use `open_gif` with:\n\n   pip install imageio'
            raise ModuleNotFoundError(msg) from None

        filename = Path(filename)
        if get_ext(filename) != '.gif':
            msg = 'Unsupported filetype.  Must end in .gif'
            raise ValueError(msg)
        if isinstance(pv.FIGURE_PATH, str) and not filename.is_absolute():  # pragma: no cover
            filename = Path(pv.FIGURE_PATH) / filename
        self._gif_filename = filename.resolve()

        kwargs['mode'] = 'I'
        kwargs['loop'] = loop
        kwargs['palettesize'] = palettesize
        kwargs['subrectangles'] = subrectangles
        if scooby.knowledge.meets_version(__version__, '2.28.1'):
            kwargs['duration'] = 1000 * 1 / fps
        else:  # pragma: no cover
            kwargs['fps'] = fps

        self.mwriter = get_writer(filename, **kwargs)

    def write_frame(
        self, *, transparent_background: _TransparentBackgroundOptions | None = None
    ) -> None:
        """Write a single frame to the movie file.

        Parameters
        ----------
        transparent_background : bool | 'straight' | 'premultiplied', optional
            Whether the frame has a transparent background, with the same options as
            :meth:`screenshot`. ``'straight'`` and ``'premultiplied'`` render the scene
            again over a black background. Defaults to the plotter's transparent
            background, which is set by the theme and by :meth:`screenshot`.

            .. versionadded:: 0.50

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.open_movie(filename)  # doctest:+SKIP
        >>> pl.add_mesh(pv.Sphere())  # doctest:+SKIP
        >>> pl.write_frame()  # doctest:+SKIP

        """
        # if off screen, show has not been called and we must render
        # before extracting an image
        if self._first_time:
            self._on_first_render_request()
            self._render_requested()

        if transparent_background is None:
            transparent_background = self.image_transparent_background
        _validate_transparent_background(transparent_background)
        mwriter = self._get_mwriter_not_none()
        with self._interactor_render_on():
            self.update()
        mwriter.append_data(self._image_with_background(transparent_background))

    def get_image_depth(
        self,
        *,
        fill_value: float | None = np.nan,
        reset_camera_clipping_range: bool = True,
    ) -> NDArray[np.float32]:
        """Return a depth image representing current render window.

        .. versionchanged:: 0.50
            A :class:`RuntimeError` is raised instead of an
            :class:`AttributeError` when the plotter has not been rendered.

        .. versionchanged:: 0.47
            The last image depth is no longer automatically stored. You must
            enable ``store_image_depth=True`` within :meth:`Plotter.show` to
            obtain the image depth after the :class:`pyvista.Plotter` has been
            closed.

        Parameters
        ----------
        fill_value : float, default: numpy.nan
            Fill value for points in image that do not include objects in
            scene. To not use a fill value, pass ``None``.

        reset_camera_clipping_range : bool, default: True
            Reset the camera clipping range to include data in view.

        Returns
        -------
        numpy.ndarray
            Image of depth values from camera orthogonal to image
            plane.

        Notes
        -----
        Values in ``image_depth`` are negative to adhere to a right-handed
        coordinate system.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(pv.Sphere())
        >>> pl.show(store_image_depth=True)
        >>> zval = pl.get_image_depth()

        """
        # allow no render window
        if self.render_window is None and self.last_image_depth is not None:
            zval = self.last_image_depth.copy()
            if fill_value is not None and self._image_depth_null is not None:
                zval[self._image_depth_null] = fill_value
            return zval

        self._check_rendered()
        if self.render_window is None and self.last_image_depth is None:
            msg = (
                'The `Plotter` was closed without storing image depth. Call `show` with '
                '`store_image_depth=True` when using `get_image_depth`.'
            )
            raise RuntimeError(msg)
        self._check_has_ren_win()
        render_window = cast('_vtk.vtkRenderWindow', self.render_window)

        # Ensure points in view are within clipping range of renderer?
        if reset_camera_clipping_range:
            self.renderer.ResetCameraClippingRange()

        # Get the z-buffer image
        ifilter = _vtk.vtkWindowToImageFilter()
        ifilter.SetInput(render_window)
        ifilter.SetScale(self.image_scale)
        ifilter.ReadFrontBufferOff()
        ifilter.SetInputBufferTypeToZBuffer()
        zbuff = cast('NDArray[np.float32]', run_image_filter(ifilter))[:, :, 0]

        # Convert z-buffer values to depth from camera
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore')
            near, far = self.camera.clipping_range
            if self.camera.parallel_projection:
                zval = -(zbuff * (far - near) + near)
            else:
                zval = 2 * near * far / ((zbuff - 0.5) * 2 * (far - near) - near - far)  # type: ignore[assignment]

            # Consider image values outside clipping range as nans
            self._image_depth_null = np.logical_or(zval < -far, np.isclose(zval, -far))

        if fill_value is not None:
            zval[self._image_depth_null] = fill_value

        return zval

    def add_lines(
        self,
        lines: NDArray[_Real],
        *,
        color: ColorLike = 'w',
        width: float = 5,
        label: str | None = None,
        name: str | None = None,
        connected: bool = False,
    ) -> Actor:
        """Add lines to the plotting object.

        Parameters
        ----------
        lines : np.ndarray
            Points representing line segments. For example, two line
            segments would be represented as ``np.array([[0, 1, 0],
            [1, 0, 0], [1, 1, 0], [2, 0, 0]])``.

        color : ColorLike, default: 'w'
            Either a string, rgb list, or hex color string. For example:

            * ``color='white'``
            * ``color='w'``
            * ``color=[1.0, 1.0, 1.0]``
            * ``color='#FFFFFF'``

        width : float, default: 5
            Thickness of lines.

        label : str, default: None
            String label to use when adding a legend to the scene with
            :func:`pyvista.Plotter.add_legend`.

        name : str, default: None
            The name for the added actor so that it can be easily updated.
            If an actor of this name already exists in the rendering window, it
            will be replaced by the new actor.

        connected : bool, default: False
            Treat ``lines`` as points representing a series of *connected* lines.
            For example, two connected line segments would be represented as
            ``np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]])``. If ``False``, an *even*
            number of points must be passed to ``lines``, and the lines need not be
            connected.


        Returns
        -------
        pyvista.Actor
            Lines actor.

        Examples
        --------
        Plot two lines.

        >>> import numpy as np
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> points = np.array([[0, 1, 0], [1, 0, 0], [1, 1, 0], [2, 0, 0]])
        >>> actor = pl.add_lines(points, color='purple', width=3)
        >>> pl.camera_position = 'xy'
        >>> pl.show()

        Adding lines with ``connected=True`` will add a series of connected
        line segments.

        >>> pl = pv.Plotter()
        >>> points = np.array([[0, 1, 0], [1, 0, 0], [1, 1, 0], [2, 0, 0]])
        >>> actor = pl.add_lines(points, color='purple', width=3, connected=True)
        >>> pl.camera_position = 'xy'
        >>> pl.show()

        """
        if not isinstance(lines, np.ndarray):
            msg = 'Input should be an array of point segments'  # type: ignore[unreachable]
            raise TypeError(msg)

        lines_polydata: PolyData = (
            pv.lines_from_points(lines) if connected else pv.line_segments_from_points(lines)
        )

        mapper = DataSetMapper(lines_polydata)
        mapper.scalar_visibility = False
        actor = Actor(mapper=mapper)
        actor.prop.line_width = width
        actor.prop.show_edges = True
        actor.prop.edge_color = color
        actor.prop.color = color
        actor.prop.lighting = False

        # legend label
        if label:
            if not isinstance(label, str):
                msg = 'Label must be a string'  # type: ignore[unreachable]
                raise TypeError(msg)
            addr = actor.GetAddressAsString('')
            self.renderer._labels[addr] = (lines_polydata, label, Color(color))

        # Add to renderer
        self.add_actor(actor, reset_camera=False, name=name, pickable=False)
        return actor

    @_wraps(ScalarBars.remove_scalar_bar)
    def remove_scalar_bar(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Remove the active scalar bar."""
        self.scalar_bars.remove_scalar_bar(*args, **kwargs)

    def add_point_labels(
        self,
        points: MatrixLikeFloat | VectorLikeFloat | DataSet | _vtk.vtkAlgorithm,
        labels: Sequence[str | int] | str,
        *,
        italic: bool = False,
        bold: bool = True,
        font_size: int | None = None,
        text_color: ColorLike | None = None,
        font_family: FontFamilyOptions | None = None,
        font_file: str | None = None,
        shadow: bool = False,
        show_points: bool = True,
        point_color: ColorLike | None = None,
        point_size: float | None = None,
        name: str | None = None,
        shape_color: ColorLike = 'grey',
        shape: Literal['rect', 'rounded_rect'] | None = 'rounded_rect',
        fill_shape: bool = True,
        margin: int = 3,
        shape_opacity: float = 1.0,
        pickable: bool = False,
        render_points_as_spheres: bool = False,
        tolerance: float = 0.001,
        reset_camera: bool | None = None,
        always_visible: bool = False,
        render: bool = True,
        justification_horizontal: HorizontalOptions | None = None,
        justification_vertical: VerticalOptions | None = None,
        background_color: ColorLike | None = None,
        background_opacity: float | None = None,
    ) -> _vtk.vtkActor2D:
        """Create a point actor with one label from list labels assigned to each point.

        Parameters
        ----------
        points : MatrixLikeFloat | VectorLikeFloat | DataSet | :vtk:`vtkAlgorithm`
            An ``n x 3`` sequence points or :class:`pyvista.DataSet` with
            points or mesh-producing algorithm.

        labels : list | str
            List of labels. Must be the same length as points. If a
            string name is given with a :class:`pyvista.DataSet` input for
            points, then these are fetched.

        italic : bool, default: False
            Italicises title and bar labels.

        bold : bool, default: True
            Bolds title and bar labels.

        font_size : float, optional
            Sets the size of the title font.

        text_color : ColorLike, optional
            Color of text. Either a string, RGB sequence, or hex color string.

            * ``text_color='white'``
            * ``text_color='w'``
            * ``text_color=[1.0, 1.0, 1.0]``
            * ``text_color='#FFFFFF'``

        font_family : str, optional
            Font family. Must be either ``'courier'``, ``'times'``,
            or ``'arial'``. This is ignored if the ``font_file`` is set.

        font_file : str, default: None
            The absolute file path to a local file containing a freetype
            readable font.

        shadow : bool, default: False
            Adds a black shadow to the text.

        show_points : bool, default: True
            Controls if points are visible.

        point_color : ColorLike, optional
            Either a string, rgb list, or hex color string. One of
            the following.

            * ``point_color='white'``
            * ``point_color='w'``
            * ``point_color=[1.0, 1.0, 1.0]``
            * ``point_color='#FFFFFF'``

        point_size : float, optional
            Size of points if visible.

        name : str, optional
            The name for the added actor so that it can be easily
            updated. If an actor of this name already exists in the
            rendering window, it will be replaced by the new actor.

        shape_color : ColorLike, default: "grey"
            Color of shape (if visible). Either a string, rgb
            sequence, or hex color string.

        shape : str, default: "rounded_rect"
            The string name of the shape to use. Options are ``'rect'`` or
            ``'rounded_rect'``. If you want no shape, pass ``None``.

        fill_shape : bool, default: True
            Fill the shape with the ``shape_color``. Outlines if ``False``.

        margin : int, default: 3
            The size of the margin on the label background shape.

        shape_opacity : float, default: 1.0
            The opacity of the shape in the range of ``[0, 1]``.

        pickable : bool, default: False
            Set whether this actor is pickable.

        render_points_as_spheres : bool, default: False
            Render points as spheres rather than dots.

        tolerance : float, default: 0.001
            A tolerance to use to determine whether a point label is
            visible. A tolerance is usually required because the
            conversion from world space to display space during
            rendering introduces numerical round-off.

        reset_camera : bool, optional
            Reset the camera after adding the points to the scene.

        always_visible : bool, default: False
            Skip adding the visibility filter.

        render : bool, default: True
            Force a render when ``True``.

        justification_horizontal : str, optional
            Text's horizontal justification.
            Should be either "left", "center" or "right".

            .. warning::
                If the justification is not default,
                the shape will be out of alignment with the label.
                If you use other than default,
                Please use the background color.
                See: https://github.com/pyvista/pyvista/pull/5407

        justification_vertical : str, optional
            Text's vertical justification.
            Should be either "bottom", "center" or "top".

            .. warning::
                If the justification is not default,
                the shape will be out of alignment with the label.
                If you use other than default,
                Please use the background color.
                See: https://github.com/pyvista/pyvista/pull/5407

        background_color : Color, optional
            Background color of text's property.

        background_opacity : float, optional
            Background opacity of text's property.

        Returns
        -------
        :vtk:`vtkActor2D`
            VTK label actor. Can be used to change properties of the labels.

        Examples
        --------
        >>> import numpy as np
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> points = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 0.0]])
        >>> labels = ['Point A', 'Point B', 'Point C']
        >>> actor = pl.add_point_labels(
        ...     points,
        ...     labels,
        ...     italic=True,
        ...     font_size=20,
        ...     point_color='red',
        ...     point_size=20,
        ...     render_points_as_spheres=True,
        ...     always_visible=True,
        ...     shadow=True,
        ... )
        >>> pl.camera_position = 'xy'
        >>> pl.show()

        """
        if font_family is None:
            font_family = self._theme.font.family  # type: ignore[assignment, ty:invalid-assignment]
        if font_size is None:
            font_size = self._theme.font.size
        point_color = Color(point_color, default_color=self._theme.color)

        if isinstance(points, (list, tuple)):
            points = np.array(points)

        if isinstance(points, np.ndarray):
            points = pv.PolyData(points)  # Cast to poly data
        elif not is_pyvista_dataset(points) and not isinstance(points, _vtk.vtkAlgorithm):
            msg = f'Points type not usable: {type(points)}'
            raise TypeError(msg)
        points, algo = algorithm_to_mesh_handler(points)
        if algo is not None:
            # Extract points filter
            pc_algo = _vtk.vtkConvertToPointCloud()
            set_algorithm_input(pc_algo, algo)
            algo = pc_algo

        if name is None:
            name = f'{type(points).__name__}({points.memory_address})'

        hier = _vtk.vtkPointSetToLabelHierarchy()
        if not isinstance(labels, str):
            if algo is not None:
                msg = (
                    'If using a vtkAlgorithm input, the labels must be a named array '
                    'on the dataset.'
                )
                raise TypeError(msg)
            points = pv.PolyData(points.points)
            if len(points.points) != len(labels):
                msg = 'There must be one label for each point'
                raise ValueError(msg)
            vtklabels = _vtk.vtkStringArray()
            vtklabels.SetName('labels')
            for item in labels:
                vtklabels.InsertNextValue(str(item))
            points.GetPointData().AddArray(vtklabels)
            hier.SetLabelArrayName('labels')
        else:
            # Make sure PointData
            if labels not in points.point_data:
                msg = f'Array {labels!r} not found in point data.'
                raise ValueError(msg)
            hier.SetLabelArrayName(labels)

        if always_visible:
            set_algorithm_input(hier, algo or points)
        else:
            # Only show visible points
            vis_points = _vtk.vtkSelectVisiblePoints()
            set_algorithm_input(vis_points, algo or points)
            vis_points.SetRenderer(self.renderer)
            vis_points.SetTolerance(tolerance)

            hier.SetInputConnection(vis_points.GetOutputPort())

        # create label mapper
        label_mapper = _vtk.vtkLabelPlacementMapper()
        label_mapper.SetInputConnection(hier.GetOutputPort())
        if not isinstance(shape, str):
            label_mapper.SetShapeToNone()
        elif shape.lower() in 'rect':
            label_mapper.SetShapeToRect()
        elif shape.lower() in 'rounded_rect':
            label_mapper.SetShapeToRoundedRect()
        else:
            msg = f'Shape ({shape}) not understood'
            raise ValueError(msg)
        if fill_shape:
            label_mapper.SetStyleToFilled()
        else:
            label_mapper.SetStyleToOutline()
        label_mapper.SetBackgroundColor(Color(shape_color).float_rgb)
        label_mapper.SetBackgroundOpacity(shape_opacity)
        label_mapper.SetMargin(margin)

        text_property = pv.TextProperty(
            theme=self._theme,
            italic=italic,
            bold=bold,
            font_size=font_size,
            font_family=font_family,
            font_file=font_file,
            color=text_color,
            shadow=shadow,
            justification_horizontal=justification_horizontal,
            justification_vertical=justification_vertical,
            background_color=background_color,
            background_opacity=background_opacity,
        )
        hier.SetTextProperty(text_property)

        # Explicitly set render=False to avoid unnecessary renders
        self.remove_actor(f'{name}-points', reset_camera=False, render=False)
        self.remove_actor(f'{name}-labels', reset_camera=False, render=False)

        # add points
        if show_points:
            # Explicitly set render=False to defer rendering to the final add_actor call
            point_actor = self.add_mesh(
                algo or points,
                color=point_color,
                point_size=point_size,
                name=f'{name}-points',
                pickable=pickable,
                render_points_as_spheres=render_points_as_spheres,
                reset_camera=reset_camera,
                render=False,
            )
            self.renderer._link_actor(point_actor, name)

        label_actor = _vtk.vtkActor2D()
        label_actor.SetMapper(label_mapper)
        self.add_actor(
            label_actor,
            reset_camera=False,
            name=f'{name}-labels',
            pickable=False,
            render=False,
        )
        self.renderer._link_actor(label_actor, name)
        if render:
            self.render()
        return label_actor

    def add_point_scalar_labels(
        self,
        points: MatrixLikeFloat | VectorLikeFloat | DataSet,
        labels: list[str | int] | str,
        *,
        fmt: str | None = None,
        preamble: str = '',
        **kwargs,
    ) -> _vtk.vtkActor2D:
        """Label the points from a dataset with the values of their scalars.

        Wrapper for :func:`pyvista.Plotter.add_point_labels`.

        Parameters
        ----------
        points : MatrixLikeFloat | VectorLikeFloat | DataSet
            An ``n x 3`` ``numpy.ndarray`` or PyVista dataset with points.

        labels : list | str
            List of scalars of labels. Must be the same length as points. If a
            string name is given with a :class:`pyvista.DataSet` input for
            points, then these are fetched.

        fmt : str, optional
            String formatter used to format numerical data.

        preamble : str, default: ""
            Text before the start of each label.

        **kwargs : dict, optional
            Keyword arguments passed to
            :func:`pyvista.Plotter.add_point_labels`.

        Returns
        -------
        :vtk:`vtkActor2D`
            VTK label actor. Can be used to change properties of the labels.

        Examples
        --------
        Label points with their elevation.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere(theta_resolution=8, phi_resolution=8)
        >>> mesh['Elevation'] = mesh.points[:, 2]
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh, scalars='Elevation')
        >>> _ = pl.add_point_scalar_labels(
        ...     mesh,
        ...     'Elevation',
        ...     point_size=20,
        ...     font_size=20,
        ... )
        >>> pl.show()

        """
        if not is_pyvista_dataset(points):
            points, _ = _coerce_pointslike_arg(points, copy=False)
        if not isinstance(labels, (str, list)):
            msg = 'labels must be a string name of the scalars array to use or list of scalars'  # type: ignore[unreachable]
            raise TypeError(msg)
        if fmt is None:
            fmt = self._theme.font.fmt
        if fmt is None:
            fmt = '%.6e' if pv.vtk_version_info < (9, 6, 0) else '{:.6e}'
        if isinstance(points, np.ndarray):
            scalars = labels
        elif is_pyvista_dataset(points):
            scalars = points.point_data[labels]  # type: ignore[assignment, index, ty:invalid-argument-type]
        phrase = f'{preamble} {fmt}'

        if pv.vtk_version_info < (9, 6, 0):  # pragma: no branch
            labels = [phrase % val for val in scalars]
        else:
            labels = [phrase.format(val) for val in scalars]
        return self.add_point_labels(points, labels, **kwargs)

    def add_points(
        self,
        points: MatrixLikeFloat | VectorLikeFloat | DataSet,
        style: Literal['points', 'points_gaussian'] = 'points',
        **kwargs,
    ) -> Actor:
        """Add points to a mesh.

        Parameters
        ----------
        points : MatrixLikeFloat | VectorLikeFloat | pyvista.DataSet
            Array of points or the points from a pyvista object.

        style : str, default: 'points'
            Visualization style of the mesh. One of the following:
            ``style='points'``, ``style='points_gaussian'``.
            ``'points_gaussian'`` can be controlled with the ``emissive`` and
            ``render_points_as_spheres`` options.

        **kwargs : dict, optional
            See :func:`pyvista.Plotter.add_mesh` for optional
            keyword arguments.

        See Also
        --------
        :ref:`points_gaussian_scale_example`

        Returns
        -------
        pyvista.Actor
            Actor of the mesh.

        Examples
        --------
        Add a NumPy array of points to a mesh.

        >>> import numpy as np
        >>> import pyvista as pv
        >>> rng = np.random.default_rng(seed=0)
        >>> points = rng.random((10, 3))
        >>> pl = pv.Plotter()
        >>> actor = pl.add_points(
        ...     points, render_points_as_spheres=True, point_size=100.0
        ... )
        >>> pl.show()

        Plot using the ``'points_gaussian'`` style

        >>> points = rng.random((10, 3))
        >>> pl = pv.Plotter()
        >>> actor = pl.add_points(points, style='points_gaussian')
        >>> pl.show()

        """
        if style not in ['points', 'points_gaussian']:
            msg = (  # type: ignore[unreachable]
                f'Invalid style {style} for add_points. Should be either "points" or '
                '"points_gaussian".'
            )
            raise ValueError(msg)
        return self.add_mesh(points, style=style, **kwargs)

    def add_arrows(
        self,
        cent: NDArray[_Real],
        direction: NDArray[_Real],
        mag: float = 1.0,
        **kwargs,
    ) -> Actor:
        """Add arrows to the plotter.

        Parameters
        ----------
        cent : np.ndarray
            Array of centers.

        direction : np.ndarray
            Array of direction vectors.

        mag : float, optional
            Amount to scale the direction vectors.

        **kwargs : dict, optional
            See :func:`pyvista.Plotter.add_mesh` for optional
            keyword arguments.

        Returns
        -------
        pyvista.Actor
            Actor of the arrows.

        Examples
        --------
        Plot a random field of vectors and save a screenshot of it.

        >>> import numpy as np
        >>> import pyvista as pv
        >>> rng = np.random.default_rng(seed=0)
        >>> cent = rng.random((10, 3))
        >>> direction = rng.random((10, 3))
        >>> pl = pv.Plotter()
        >>> _ = pl.add_arrows(cent, direction, mag=2)
        >>> pl.show()

        """
        if cent.shape != direction.shape:  # pragma: no cover
            msg = 'center and direction arrays must have the same shape'
            raise ValueError(msg)

        direction = direction.copy()
        if cent.ndim != 2:
            cent = cent.reshape((-1, 3))

        if direction.ndim != 2:
            direction = direction.reshape((-1, 3))

        if mag != 1:
            direction = direction * mag

        pdata = pv.vector_poly_data(cent, direction)
        # Create arrow object
        arrow = _vtk.vtkArrowSource()
        _update_alg(arrow)
        glyph3D = _vtk.vtkGlyph3D()
        glyph3D.SetSourceData(arrow.GetOutput())
        glyph3D.SetInputData(pdata)
        glyph3D.SetVectorModeToUseVector()
        _update_alg(glyph3D)

        arrows = wrap(glyph3D.GetOutput())
        return self.add_mesh(arrows, **kwargs)

    @staticmethod
    def _save_image(
        image: NDArray[np.uint8],
        filename: str | Path | BytesIO | bool | None,  # noqa: FBT001
        return_img: bool,  # noqa: FBT001
    ) -> NDArray[np.uint8] | None:
        """Save to file and/or return a NumPy image array.

        This is an internal helper.

        """
        if not image.size:
            msg = 'Empty image. Have you run plot() first?'
            raise ValueError(msg)
        # write screenshot to file if requested
        if isinstance(filename, (str, Path, BytesIO)):
            from PIL import Image  # noqa: PLC0415

            if isinstance(filename, (str, Path)):
                filename = Path(filename)
                if isinstance(pv.FIGURE_PATH, str) and not filename.is_absolute():
                    filename = Path(pv.FIGURE_PATH) / filename
                if not filename.suffix:
                    filename = filename.with_suffix('.png')
                elif get_ext(filename) not in SUPPORTED_FORMATS:
                    msg = (
                        f'Unsupported extension {filename.suffix}\n'
                        f'Must be one of the following: {SUPPORTED_FORMATS}'
                    )
                    raise ValueError(msg)
                filename = filename.expanduser().resolve()
                Image.fromarray(image).save(filename)
            else:
                Image.fromarray(image).save(filename, format='PNG')
        # return image array if requested
        return image if return_img else None

    def save_graphic(
        self,
        filename: str | Path,
        *,
        title: str = 'PyVista Export',
        raster: bool = True,
        painter: bool = True,
    ) -> None:
        """Save a screenshot of the rendering window as a graphic file.

        This can be helpful for publication documents.

        The supported formats are:

        * ``'.svg'``
        * ``'.eps'``
        * ``'.ps'``
        * ``'.pdf'``
        * ``'.tex'``

        Parameters
        ----------
        filename : str | Path
            Path to save the graphic file to.

        title : str, default: "PyVista Export"
            Title to use within the file properties.

        raster : bool, default: True
            Attempt to write 3D properties as a raster image.

        painter : bool, default: True
            Configure the exporter to expect a painter-ordered 2D
            rendering, that is, a rendering at a fixed depth where
            primitives are drawn from the bottom up.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(examples.load_airplane(), smooth_shading=True)
        >>> _ = pl.add_background_image(examples.mapfile)
        >>> pl.save_graphic('img.svg')  # doctest:+SKIP

        """
        if self.render_window is None:
            msg = 'This plotter is closed and unable to save a screenshot.'
            raise AttributeError(msg)
        if self._first_time:
            self._on_first_render_request()
            self.render()
        filepath = Path(filename)
        if isinstance(pv.FIGURE_PATH, str) and not filepath.is_absolute():  # pragma: no cover
            filepath = Path(pv.FIGURE_PATH) / filepath
        filepath = filepath.expanduser().resolve()
        extension = get_ext(filepath)

        writer = _vtk.vtkGL2PSExporter()
        modes = {
            '.svg': writer.SetFileFormatToSVG,
            '.eps': writer.SetFileFormatToEPS,
            '.ps': writer.SetFileFormatToPS,
            '.pdf': writer.SetFileFormatToPDF,
            '.tex': writer.SetFileFormatToTeX,
        }
        if extension not in modes:
            msg = (
                f'Extension ({extension}) is an invalid choice.\n\n'
                f'Valid options include: {", ".join(modes.keys())}'
            )
            raise ValueError(msg)
        writer.CompressOff()
        # VTK always appends the lowercase extension
        is_lowercase = filepath.name.endswith(extension)
        prefix = filepath.with_suffix('') if is_lowercase else filepath
        writer.SetFilePrefix(prefix)  # type: ignore[arg-type, ty:invalid-argument-type]
        writer.SetRenderWindow(self.render_window)
        modes[extension]()
        writer.SetTitle(title)
        writer.SetWrite3DPropsAsRasterImage(raster)
        if painter:
            writer.UsePainterSettings()
        writer.Update()
        if not is_lowercase:
            _strip_appended_ext(filepath, extension)

    # fmt: off
    # ruff: disable[E501, FBT001]
    @overload
    def screenshot(self, filename: str | Path | BytesIO | bool | None = ..., *, transparent_background: _TransparentBackgroundOptions | None = ..., return_img: Literal[True] = True, window_size: Sequence[int] | None = ..., scale: int | None = ..., render: bool = ...) -> NDArray[np.uint8]: ...
    @overload
    def screenshot(self, filename: str | Path | BytesIO | bool | None = ..., *, transparent_background: _TransparentBackgroundOptions | None = ..., return_img: Literal[False] = ..., window_size: Sequence[int] | None = ..., scale: int | None = ..., render: bool = ...) -> None: ...
    @overload
    def screenshot(self, filename: str | Path | BytesIO | bool | None = ..., *, transparent_background: _TransparentBackgroundOptions | None = ..., return_img: bool = ..., window_size: Sequence[int] | None = ..., scale: int | None = ..., render: bool = ...) -> NDArray[np.uint8] | None: ...
    # ruff: enable[E501, FBT001]
    # fmt: on
    def screenshot(
        self,
        filename: str | Path | BytesIO | bool | None = None,  # noqa: FBT001
        *,
        transparent_background: _TransparentBackgroundOptions | None = None,
        return_img: bool = True,
        window_size: Sequence[int] | None = None,
        scale: int | None = None,
        render: bool = True,
    ) -> NDArray[np.uint8] | None:
        """Take screenshot at current camera position.

        Parameters
        ----------
        filename : str | Path | io.BytesIO, optional
            Location to write image to. If ``None``, no image is written.

        transparent_background : bool | 'straight' | 'premultiplied', optional
            Whether to make the background transparent. The default is
            looked up on the plotter's theme.

            - ``False`` returns an opaque RGB image.
            - ``True`` returns an RGBA image with a transparent background. Anti-aliased
              edges and translucent surfaces keep the color of the background they were
              blended with.
            - ``'straight'`` returns an RGBA image with straight (unassociated) alpha and
              the background color removed, which is what image viewers, web browsers,
              PNG files, and ``PIL`` expect. Use it for images that are saved or shown.
            - ``'premultiplied'`` returns an RGBA image whose colors are already multiplied
              by alpha (associated alpha) and contain no background color. Use it for
              compositing software and formats that expect colors multiplied by alpha,
              or to filter the image further without halos.

            ``'straight'`` and ``'premultiplied'`` render the scene once more over a black
            background and then restore the background. Fully transparent pixels are
            ``(0, 0, 0, 0)``. FXAA anti-aliasing is not applied, since it does not smooth
            the alpha channel.

            .. versionadded:: 0.50
                The ``'straight'`` and ``'premultiplied'`` options.

            .. versionchanged:: 0.50
                Other values raise a :class:`ValueError`.

        return_img : bool, default: True
            If ``True``, a :class:`numpy.ndarray` of the image will be
            returned.

        window_size : sequence[int], optional
            Set the plotter's size to this ``(width, height)`` before
            taking the screenshot.

        scale : int, optional
            Set the factor to scale the window size to make a higher
            resolution image. If ``None`` this will use the ``image_scale``
            property on this plotter which defaults to one.

        render : bool, default: True
            Render the scene before reading the image so that it reflects
            every change since the last render. The first screenshot of a
            plotter always renders.

            .. versionadded:: 0.50

        Returns
        -------
        numpy.ndarray
            Array containing pixel RGB and alpha. Sized:

            * [Window height x Window width x 3] if
              ``transparent_background`` is set to ``False``.
            * [Window height x Window width x 4] otherwise.

        None
            If ``return_img`` is ``False``.

        See Also
        --------
        :ref:`screenshot_example`

        Examples
        --------
        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> pl = pv.Plotter(off_screen=True)
        >>> actor = pl.add_mesh(sphere)
        >>> pl.screenshot('screenshot.png')  # doctest:+SKIP

        Take a screenshot with a transparent background and remove the background color
        from the anti-aliased edges of the sphere, which makes the image suitable for
        placing over any background.

        >>> image = pl.screenshot(transparent_background='straight')  # doctest:+SKIP

        .. pyvista-plot::
            :force_static:

            Take a screenshot of an opaque sphere and a translucent cube with each
            ``transparent_background`` option.

            >>> import pyvista as pv
            >>> pl = pv.Plotter(off_screen=True, window_size=[150, 150])
            >>> sphere = pv.Sphere(center=(-0.3, 0, 0))
            >>> _ = pl.add_mesh(sphere, color='navy', lighting=False)
            >>> cube = pv.Cube(center=(0.3, 0, 0))
            >>> _ = pl.add_mesh(cube, color='crimson', opacity=0.5, lighting=False)
            >>> pl.view_xy()
            >>> images = {
            ...     str(option): pv.Texture(
            ...         pl.screenshot(transparent_background=option)
            ...     ).to_image()
            ...     for option in [False, True, 'straight', 'premultiplied']
            ... }

            Compare the images over a black background. With ``True``, the white
            background color shows as a light halo around the sphere and lightens the
            cube. ``'straight'`` has neither. ``'premultiplied'`` is for software that
            expects colors multiplied by alpha, and looks darker when shown as straight
            alpha.

            >>> pv.plot_compare(
            ...     images,
            ...     rgba=True,
            ...     background='black',
            ...     label_kwargs={'color': 'darkorange'},
            ...     border_color='gray',
            ...     border_width=6,
            ...     lighting=False,
            ...     show_axes=False,
            ...     cpos='xy',
            ...     zoom='tight',
            ... )

        """
        with self.window_size_context(window_size):
            # configure image filter
            if transparent_background is None:
                transparent_background = self._theme.transparent_background
            _validate_transparent_background(transparent_background)
            self.image_transparent_background = transparent_background

            # This if statement allows you to save screenshots of closed plotters
            # This is needed for the sphinx-gallery to work
            if self.render_window is None:
                # If plotter has been closed...
                # check if last_image exists
                if self.last_image is not None:
                    # Save last image
                    if scale is not None:
                        warn_external(
                            'This plotter is closed and cannot be scaled. '
                            'Using the last saved image. '
                            'Try using the `image_scale` property directly.',
                        )
                    return self._save_image(self.last_image, filename, return_img)
                # Plotter hasn't been rendered or was improperly closed
                msg = 'This plotter is closed and unable to save a screenshot.'
                raise RuntimeError(msg)

            if self._first_time and (
                hasattr(self, 'off_screen') and not self.off_screen
            ):  # 'off_screen' attribute is specific to Plotter objects.
                msg = 'Nothing to screenshot - call .show first or use the off_screen argument'
                raise RuntimeError(msg)

            # if off screen, show has not been called and we must render
            # before extracting an image
            if self._first_time:
                self._on_first_render_request()
                self._render_requested()
            elif render:
                self._render_requested()

            with self.image_scale_context(scale):
                self._make_render_window_current()
                return self._save_image(self.image, filename, return_img)

    def _repr_png_(self) -> bytes | None:
        """Return the last cached screenshot as PNG bytes for IPython display hooks.

        Enables the plotter to render as a static image in IDE plot panes and
        rich notebook frontends (Positron, VS Code Jupyter, JupyterLab). Uses
        :attr:`last_image`, which is populated by :meth:`show` or
        :meth:`screenshot`. Returns ``None`` when no screenshot has been
        captured yet; this method never triggers a render, so IDE variable
        inspectors can probe a plotter without side effects.

        Returns
        -------
        bytes or None
            PNG-encoded image of the most recent screenshot, or ``None`` if
            the plotter has not been rendered.

        """
        import PIL.Image  # noqa: PLC0415

        if self.last_image is None:
            return None
        buf = BytesIO()
        PIL.Image.fromarray(self.last_image).save(buf, format='PNG')
        return buf.getvalue()

    @_wraps(Renderers.set_background)
    def set_background(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderers.set_background``."""
        self.renderers.set_background(*args, **kwargs)

    @_wraps(Renderers.set_color_cycler)
    def set_color_cycler(self, *args, **kwargs) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderers.set_color_cycler``."""
        self.renderers.set_color_cycler(*args, **kwargs)

    def generate_orbital_path(
        self,
        *,
        factor: float = 3.0,
        n_points: int = 20,
        viewup: VectorLikeFloat | None = None,
        shift: float = 0.0,
    ) -> PolyData:
        """Generate an orbital path around the data scene.

        Parameters
        ----------
        factor : float, default: 3.0
            A scaling factor when building the orbital extent.

        n_points : int, default: 20
            Number of points on the orbital path.

        viewup : VectorLikeFloat, optional
            The normal to the orbital plane.

        shift : float, default: 0.0
            Shift the plane up/down from the center of the scene by
            this amount.

        Returns
        -------
        pyvista.PolyData
            PolyData containing the orbital path.

        Examples
        --------
        Generate an orbital path around a sphere.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Sphere())
        >>> viewup = [0, 0, 1]
        >>> orbit = pl.generate_orbital_path(
        ...     factor=2.0, n_points=50, shift=0.0, viewup=viewup
        ... )

        """
        if viewup is None:
            viewup = self._theme.camera.viewup
        center = np.array(self.center)
        bnds = self.bounds
        radius = (bnds.x_max - bnds.x_min) * factor
        y = (bnds.y_max - bnds.y_min) * factor
        radius = max(y, radius)
        center += np.array(viewup) * shift
        return pv.Polygon(center=center, radius=radius, normal=viewup, n_sides=n_points)

    def fly_to(self, point: Sequence[float]) -> None:
        """Move the current camera's focal point to a position point.

        The movement is animated over the number of frames specified in
        ``NumberOfFlyFrames``. The LOD desired frame rate is used.

        Parameters
        ----------
        point : sequence[float]
            Point to fly to in the form of ``(x, y, z)``.

        Examples
        --------
        Animate the camera's focal point from the sphere to the cube.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Sphere(center=(-1, 0, 0)))
        >>> _ = pl.add_mesh(pv.Cube(center=(1, 0, 0)))
        >>> text_actor = pl.add_text("Pressing 'q' will center on the cube")
        >>> pl.show(auto_close=False)  # doctest:+SKIP
        >>> pl.fly_to((1, 0, 0))  # doctest:+SKIP
        >>> pl.remove_actor(text_actor)  # doctest:+SKIP
        >>> pl.show(auto_close=True)  # doctest:+SKIP

        """
        self._get_iren_not_none().fly_to(self.renderer, point)

    def orbit_on_path(
        self,
        path: PolyData | None = None,
        *,
        focus: VectorLikeFloat | None = None,
        step: float = 0.5,
        viewup: VectorLikeFloat | None = None,
        write_frames: bool = False,
        threaded: bool = False,
        progress_bar: bool = False,
    ) -> None:
        """Orbit on the given path focusing on the focus point.

        Parameters
        ----------
        path : pyvista.PolyData
            Path of orbital points. The order in the points is the order of
            travel.

        focus : VectorLikeFloat, optional
            The point of focus the camera. For example ``(0.0, 0.0, 0.0)``.

        step : float, default: 0.5
            The timestep between flying to each camera position. Ignored when
            ``plotter.off_screen = True``.

        viewup : VectorLikeFloat, optional
            The normal to the orbital plane.

        write_frames : bool, default: False
            Assume a file is open and write a frame on each camera
            view during the orbit.

        threaded : bool, default: False
            Run this as a background thread. Generally used within a
            GUI (that is, PyQt).

        progress_bar : bool, default: False
            Show the progress bar when proceeding through the path.
            This can be helpful to show progress when generating
            movies with ``off_screen=True``.

        Examples
        --------
        Plot an orbit around the earth. Save the gif as a temporary file.

        >>> import imageio
        >>> from pathlib import Path
        >>> from tempfile import mkdtemp
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> mesh = examples.load_globe()
        >>> texture = examples.load_globe_texture()
        >>> filename = Path(mkdtemp()) / 'orbit.gif'
        >>> pl = pv.Plotter(window_size=[300, 300])
        >>> _ = pl.add_mesh(mesh, texture=texture, smooth_shading=True)
        >>> pl.open_gif(filename)
        >>> viewup = [0, 0, 1]
        >>> orbit = pl.generate_orbital_path(
        ...     factor=2.0, n_points=24, shift=0.0, viewup=viewup
        ... )
        >>> pl.orbit_on_path(orbit, write_frames=True, viewup=viewup, step=0.02)

        """
        if focus is None:
            focus = self.center
        if viewup is None:
            viewup = self._theme.camera.viewup
        if path is None:
            path = self.generate_orbital_path(viewup=viewup)
        if not is_pyvista_dataset(path):
            path = pv.PolyData(path)  # type: ignore[unreachable]
        points = path.points

        # Make sure the whole scene is visible
        self.camera.thickness = path.length

        if progress_bar:
            try:
                from tqdm import tqdm  # type: ignore[ty:import-not-found]  # noqa: PLC0415
            except ImportError:  # pragma: no cover
                msg = 'Please install `tqdm` to use ``progress_bar=True``'
                raise ImportError(msg)

        # Lets a threaded orbit be cancelled from `close()` so the background
        # thread stops touching this plotter's VTK objects once they're torn down.
        stop_event = threading.Event() if threaded else None

        def orbit() -> None:
            """Define the internal thread for running the orbit."""
            points_seq = tqdm(points) if progress_bar else points

            for point in points_seq:
                if stop_event is not None and stop_event.is_set():
                    # Cancellation is usually observed in the `wait()` below
                    # instead, so reaching this exit is timing-dependent.
                    return  # pragma: no cover
                tstart = time.time()  # include the render time in the step time
                self.set_position(point, render=False)
                self.set_focus(focus, render=False)
                self.set_viewup(viewup, render=False)
                self.renderer.ResetCameraClippingRange()
                if write_frames:
                    self.write_frame()
                else:
                    self.render()
                sleep_time = step - (time.time() - tstart)
                if sleep_time > 0 and (
                    hasattr(self, 'off_screen') and not self.off_screen
                ):  # 'off_screen' attribute is specific to Plotter objects.
                    if stop_event is not None:
                        # no branch: whether close() interrupts the wait or the
                        # wait times out first is timing-dependent
                        if stop_event.wait(sleep_time):  # pragma: no branch
                            return
                    else:  # pragma: no cover
                        # needs a non-threaded run with off_screen=False
                        time.sleep(sleep_time)
            if write_frames:  # pragma: no cover
                self._get_mwriter_not_none().close()

        if threaded:
            self._orbit_stop_event = stop_event
            thread = threading.Thread(target=orbit)
            self._orbit_thread = thread
            thread.start()
        else:
            orbit()

    def export_obj(self, filename: str | Path) -> None:
        """Export scene to OBJ format.

        Parameters
        ----------
        filename : str | Path
            Filename to export the scene to. Must end in ``'.obj'``.

        Examples
        --------
        Export the scene to "scene.obj"

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Sphere())
        >>> pl.export_obj('scene.obj')  # doctest:+SKIP

        """
        if self.render_window is None:
            msg = 'This plotter must still have a render window open.'
            raise RuntimeError(msg)
        if (
            isinstance(pv.FIGURE_PATH, str) and not Path(filename).is_absolute()
        ):  # pragma: no cover
            filename = Path(pv.FIGURE_PATH) / filename
        else:
            filename = Path(filename).expanduser().resolve()

        if get_ext(filename) != '.obj':
            msg = '`filename` must end with ".obj"'
            raise ValueError(msg)

        exporter = _vtk.vtkOBJExporter()
        exporter.SetRenderWindow(self.render_window)
        # VTK adds the extension, and only strips a folder ending in ``/`` from texture names
        if filename.name.endswith('.obj'):
            exporter.SetFilePrefix(filename.with_suffix('').as_posix())
            exporter.Write()
            return

        # VTK only writes a lowercase ``.obj``, so rename it without touching an existing one
        with tempfile.TemporaryDirectory(dir=filename.parent) as folder:
            exporter.SetFilePrefix(Path(folder, filename.stem).as_posix())
            exporter.Write()
            for path in Path(folder).iterdir():
                name = filename.name if get_ext(path) == '.obj' else path.name
                path.replace(filename.with_name(name))

    @property
    def _datasets(self) -> list[DataSet]:
        """Return a list of all datasets associated with this plotter."""
        datasets = []
        for renderer in self.renderers:
            for actor in renderer.actors.values():
                mapper = actor.GetMapper() if hasattr(actor, 'GetMapper') else None  # type: ignore[ty:not-callable]

                # ignore any mappers whose inputs are not datasets
                if _mapper_has_data_set_input(mapper):
                    if isinstance(mapper, _BaseMapper) and mapper.dataset is not None:
                        datasets.append(mapper.dataset)
                    else:
                        datasets.append(wrap(_mapper_get_data_set_input(mapper)))

        return datasets

    def __del__(self) -> None:
        """Delete the plotter."""
        # We have to check here if the plotter was only partially initialized
        if self._initialized and not self._closed:
            self.close()
        self.deep_clean()
        if self._initialized:
            del self.renderers

    def add_background_image(
        self,
        image_path: str | Path,
        *,
        scale: float = 1.0,
        auto_resize: bool = True,
        as_global: bool = True,
    ) -> None:
        """Add a background image to a plot.

        Parameters
        ----------
        image_path : str
            Path to an image file.

        scale : float, default: 1.0
            Scale the image larger or smaller relative to the size of
            the window. The image height is scaled to the height of the
            render window, or of the subplot when ``as_global=False``.
            Its aspect ratio is preserved, so the image is cropped
            horizontally where it is too wide to fit.

        auto_resize : bool, default: True
            Resize the background when the render window changes size.

        as_global : bool, default: True
            When multiple render windows are present, setting
            ``as_global=False`` will cause the background to only
            appear in one window.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(pv.Sphere())
        >>> pl.add_background_image(examples.mapfile)
        >>> pl.show()

        """
        if self.renderers.has_active_background_renderer:
            msg = (
                'A background image already exists.  '
                'Remove it with ``remove_background_image`` '
                'before adding one'
            )
            raise RuntimeError(msg)

        # Need to change the number of layers to support an additional
        # background layer
        if not self._has_background_layer:
            self.render_window.SetNumberOfLayers(3)  # type: ignore[union-attr, ty:missing-union-attribute]
        renderer = self.renderers.add_background_renderer(image_path, scale, as_global=as_global)
        self.render_window.AddRenderer(renderer)  # type: ignore[union-attr, ty:missing-union-attribute]

        # set up autoscaling of the image
        if auto_resize:  # pragma: no cover
            self._get_iren_not_none().add_observer('ModifiedEvent', renderer.resize)

    @_wraps(Renderers.remove_background_image)
    def remove_background_image(self) -> None:  # numpydoc ignore=PR01,RT01
        """Wrap ``Renderers.remove_background_image``."""
        self.renderers.remove_background_image()

        # return the active renderer to the top, otherwise flat background
        # will not be rendered
        self.renderer.layer = 0

    def _on_first_render_request(self) -> None:
        """Once an image or render is officially requested, run this routine.

        For example on the show call or any screenshot producing code.
        """
        # reset unless camera for the first render unless camera is set
        if self._first_time:
            for renderer in self.renderers:
                if not renderer.camera.is_set:
                    renderer.camera_position = renderer.get_default_cam_pos()
                    renderer.ResetCamera()
            self._first_time = False

    def reset_camera_clipping_range(self) -> None:
        """Reset camera clipping planes.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> mesh = pv.Sphere()
        >>> _ = pl.add_mesh(mesh)
        >>> pl.camera.clipping_range = (1.0, 10.0)
        >>> pl.reset_camera_clipping_range()
        >>> pl.camera.clipping_range != (1.0, 10.0)
        True

        """
        self.renderer.ResetCameraClippingRange()

    def add_light(self, light: Light | _vtk.vtkLight, *, only_active: bool = False) -> None:
        """Add a Light to the scene.

        Parameters
        ----------
        light : Light | :vtk:`vtkLight`
            The light to be added.

        only_active : bool, default: False
            If ``True``, only add the light to the active
            renderer. The default is that every renderer adds the
            light. To add the light to an arbitrary renderer, see
            :func:`pyvista.Renderer.add_light`.

        Examples
        --------
        Create a plotter that we initialize with no lights, and add a
        cube and a single headlight to it.

        >>> import pyvista as pv
        >>> pl = pv.Plotter(lighting='none')
        >>> _ = pl.add_mesh(pv.Cube())
        >>> light = pv.Light(color='cyan', light_type='headlight')
        >>> pl.add_light(light)
        >>> pl.show()

        """
        renderers = [self.renderer] if only_active else self.renderers
        for renderer in renderers:
            renderer.add_light(light)

    def remove_all_lights(self, *, only_active: bool = False) -> None:
        """Remove all lights from the scene.

        Parameters
        ----------
        only_active : bool, default: False
            If ``True``, only remove lights from the active
            renderer. The default is that lights are stripped from
            every renderer.

        Examples
        --------
        Create a plotter and remove all lights after initialization.
        Note how the mesh rendered is completely flat

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> pl.remove_all_lights()
        >>> pl.renderer.lights
        []
        >>> _ = pl.add_mesh(pv.Sphere(), show_edges=True)
        >>> pl.show()

        Note how this differs from a plot with default lighting

        >>> pv.Sphere().plot(show_edges=True, lighting=True)

        """
        renderers = [self.renderer] if only_active else self.renderers
        for renderer in renderers:
            renderer.remove_all_lights()

    def where_is(self, name: str) -> list[tuple[int, int]]:
        """Return the subplot coordinates of a given actor.

        Parameters
        ----------
        name : str
            Actor's name.

        Returns
        -------
        list[tuple[int, int]]
            A list with the subplot coordinates of the actor.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter(shape=(2, 2))
        >>> pl.subplot(0, 0)
        >>> _ = pl.add_mesh(pv.Box(), name='box')
        >>> pl.subplot(0, 1)
        >>> _ = pl.add_mesh(pv.Sphere(), name='sphere')
        >>> pl.subplot(1, 0)
        >>> _ = pl.add_mesh(pv.Box(), name='box')
        >>> pl.subplot(1, 1)
        >>> _ = pl.add_mesh(pv.Cone(), name='cone')
        >>> pl.where_is('box')
        [(0, 0), (1, 0)]

        >>> pl.show()

        """
        locations = []
        for index, renderer in enumerate(self.renderers):
            if name in renderer.actors:
                loc = np.atleast_1d(self.renderers.index_to_loc(index))
                locations.append((int(loc[0]), int(loc[1])))
        return locations

    # =======================================================================
    # Picking—forwarding shims for plotter.picking component.
    # =======================================================================

    @_wraps(PickingComponent.disable_picking)
    def disable_picking(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.picking.PickingComponent.disable_picking`."""
        return self.picking.disable_picking(*args, **kwargs)

    @_wraps(PickingComponent.get_pick_position)
    def get_pick_position(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.picking.PickingComponent.get_pick_position`."""
        return self.picking.get_pick_position(*args, **kwargs)

    @_wraps(PickingComponent.pick_click_position)
    def pick_click_position(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.picking.PickingComponent.pick_click_position`."""
        return self.picking.pick_click_position(*args, **kwargs)

    @_wraps(PickingComponent.pick_mouse_position)
    def pick_mouse_position(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.picking.PickingComponent.pick_mouse_position`."""
        return self.picking.pick_mouse_position(*args, **kwargs)

    @_wraps(PickingComponent.enable_point_picking)
    def enable_point_picking(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.picking.PickingComponent.enable_point_picking`."""
        return self.picking.enable_point_picking(*args, **kwargs)

    @_wraps(PickingComponent.enable_rectangle_picking)
    def enable_rectangle_picking(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.picking.PickingComponent.enable_rectangle_picking`.

        See the component method for full documentation.

        """
        return self.picking.enable_rectangle_picking(*args, **kwargs)

    @_wraps(PickingComponent.enable_surface_point_picking)
    def enable_surface_point_picking(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to ``PickingComponent.enable_surface_point_picking``.

        See :meth:`~pyvista.plotting.picking.PickingComponent.enable_surface_point_picking`.

        """
        return self.picking.enable_surface_point_picking(*args, **kwargs)

    @_wraps(PickingComponent.enable_mesh_picking)
    def enable_mesh_picking(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.picking.PickingComponent.enable_mesh_picking`."""
        return self.picking.enable_mesh_picking(*args, **kwargs)

    @_wraps(PickingComponent.enable_rectangle_through_picking)
    def enable_rectangle_through_picking(
        self, *args, **kwargs
    ) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to ``PickingComponent.enable_rectangle_through_picking``.

        See :meth:`~pyvista.plotting.picking.PickingComponent.enable_rectangle_through_picking`.

        """
        return self.picking.enable_rectangle_through_picking(*args, **kwargs)

    @_wraps(PickingComponent.enable_rectangle_visible_picking)
    def enable_rectangle_visible_picking(
        self, *args, **kwargs
    ) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to ``PickingComponent.enable_rectangle_visible_picking``.

        See :meth:`~pyvista.plotting.picking.PickingComponent.enable_rectangle_visible_picking`.

        """
        return self.picking.enable_rectangle_visible_picking(*args, **kwargs)

    @_wraps(PickingComponent.enable_cell_picking)
    def enable_cell_picking(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.picking.PickingComponent.enable_cell_picking`."""
        return self.picking.enable_cell_picking(*args, **kwargs)

    @_wraps(PickingComponent.enable_element_picking)
    def enable_element_picking(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.picking.PickingComponent.enable_element_picking`."""
        return self.picking.enable_element_picking(*args, **kwargs)

    @_wraps(PickingComponent.enable_block_picking)
    def enable_block_picking(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.picking.PickingComponent.enable_block_picking`."""
        return self.picking.enable_block_picking(*args, **kwargs)

    @_wraps(PickingComponent.enable_fly_to_right_click)
    def enable_fly_to_right_click(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.picking.PickingComponent.enable_fly_to_right_click`.

        See the component method for full documentation.

        """
        return self.picking.enable_fly_to_right_click(*args, **kwargs)

    @_wraps(PickingComponent.fly_to_mouse_position)
    def fly_to_mouse_position(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.picking.PickingComponent.fly_to_mouse_position`."""
        return self.picking.fly_to_mouse_position(*args, **kwargs)

    @_wraps(PickingComponent.enable_path_picking)
    def enable_path_picking(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.picking.PickingComponent.enable_path_picking`."""
        return self.picking.enable_path_picking(*args, **kwargs)

    @_wraps(PickingComponent.enable_geodesic_picking)
    def enable_geodesic_picking(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.picking.PickingComponent.enable_geodesic_picking`.

        See the component method for full documentation.

        """
        return self.picking.enable_geodesic_picking(*args, **kwargs)

    @_wraps(PickingComponent.enable_horizon_picking)
    def enable_horizon_picking(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.picking.PickingComponent.enable_horizon_picking`."""
        return self.picking.enable_horizon_picking(*args, **kwargs)

    @property
    def picked_point(self) -> Any:  # numpydoc ignore=RT01
        """Picked point.

        Forwarded from :attr:`~pyvista.plotting.picking.PickingComponent.picked_point`.

        """
        return self.picking.picked_point

    @property
    def picked_actor(self) -> Any:  # numpydoc ignore=RT01
        """Picked actor.

        Forwarded from :attr:`~pyvista.plotting.picking.PickingComponent.picked_actor`.

        """
        return self.picking.picked_actor

    @property
    def picked_mesh(self) -> Any:  # numpydoc ignore=RT01
        """Picked mesh.

        Forwarded from :attr:`~pyvista.plotting.picking.PickingComponent.picked_mesh`.

        """
        return self.picking.picked_mesh

    @property
    def picked_cells(self) -> Any:  # numpydoc ignore=RT01
        """Picked cells.

        Forwarded from :attr:`~pyvista.plotting.picking.PickingComponent.picked_cells`.

        """
        return self.picking.picked_cells

    @property
    def picked_block_index(self) -> Any:  # numpydoc ignore=RT01
        """Picked block index.

        Forwarded from :attr:`~pyvista.plotting.picking.PickingComponent.picked_block_index`.

        """
        return self.picking.picked_block_index

    @property
    def picked_path(self) -> Any:  # numpydoc ignore=RT01
        """Picked path polyline.

        Forwarded from ``PickingComponent.picked_path``.

        """
        return self.picking.picked_path

    @property
    def picked_geodesic(self) -> Any:  # numpydoc ignore=RT01
        """Picked geodesic polyline.

        Forwarded from ``PickingComponent.picked_geodesic``.

        """
        return self.picking.picked_geodesic

    @property
    def picked_horizon(self) -> Any:  # numpydoc ignore=RT01
        """Picked horizon ribbon surface.

        Forwarded from ``PickingComponent.picked_horizon``.

        """
        return self.picking.picked_horizon

    # =======================================================================
    # Widgets—forwarding shims for plotter.widgets component.
    # =======================================================================

    @_wraps(WidgetComponent.add_box_widget)
    def add_box_widget(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_box_widget`."""
        return self.widgets.add_box_widget(*args, **kwargs)

    @_wraps(WidgetComponent.clear_box_widgets)
    def clear_box_widgets(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.clear_box_widgets`."""
        return self.widgets.clear_box_widgets(*args, **kwargs)

    @_wraps(WidgetComponent.add_mesh_clip_box)
    def add_mesh_clip_box(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_mesh_clip_box`."""
        return self.widgets.add_mesh_clip_box(*args, **kwargs)

    @_wraps_overloaded(WidgetComponent.add_plane_widget)
    def add_plane_widget(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_plane_widget`."""
        return self.widgets.add_plane_widget(*args, **kwargs)

    @_wraps(WidgetComponent.clear_plane_widgets)
    def clear_plane_widgets(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.clear_plane_widgets`."""
        return self.widgets.clear_plane_widgets(*args, **kwargs)

    @_wraps(WidgetComponent.add_mesh_clip_plane)
    def add_mesh_clip_plane(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_mesh_clip_plane`."""
        return self.widgets.add_mesh_clip_plane(*args, **kwargs)

    @_wraps_overloaded(WidgetComponent.add_volume_clip_plane)
    def add_volume_clip_plane(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_volume_clip_plane`."""
        return self.widgets.add_volume_clip_plane(*args, **kwargs)

    @_wraps(WidgetComponent.add_mesh_slice)
    def add_mesh_slice(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_mesh_slice`."""
        return self.widgets.add_mesh_slice(*args, **kwargs)

    @_wraps(WidgetComponent.add_mesh_slice_orthogonal)
    def add_mesh_slice_orthogonal(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_mesh_slice_orthogonal`.

        See the component method for full documentation.

        """
        return self.widgets.add_mesh_slice_orthogonal(*args, **kwargs)

    @_wraps(WidgetComponent.add_line_widget)
    def add_line_widget(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_line_widget`."""
        return self.widgets.add_line_widget(*args, **kwargs)

    @_wraps(WidgetComponent.clear_line_widgets)
    def clear_line_widgets(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.clear_line_widgets`."""
        return self.widgets.clear_line_widgets(*args, **kwargs)

    @_wraps(WidgetComponent.add_text_slider_widget)
    def add_text_slider_widget(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_text_slider_widget`."""
        return self.widgets.add_text_slider_widget(*args, **kwargs)

    @_wraps(WidgetComponent.add_slider_widget)
    def add_slider_widget(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_slider_widget`."""
        return self.widgets.add_slider_widget(*args, **kwargs)

    @_wraps(WidgetComponent.clear_slider_widgets)
    def clear_slider_widgets(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.clear_slider_widgets`."""
        return self.widgets.clear_slider_widgets(*args, **kwargs)

    @_wraps(WidgetComponent.add_mesh_threshold)
    def add_mesh_threshold(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_mesh_threshold`."""
        return self.widgets.add_mesh_threshold(*args, **kwargs)

    @_wraps(WidgetComponent.add_mesh_isovalue)
    def add_mesh_isovalue(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_mesh_isovalue`."""
        return self.widgets.add_mesh_isovalue(*args, **kwargs)

    @_wraps(WidgetComponent.add_spline_widget)
    def add_spline_widget(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_spline_widget`."""
        return self.widgets.add_spline_widget(*args, **kwargs)

    @_wraps(WidgetComponent.clear_spline_widgets)
    def clear_spline_widgets(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.clear_spline_widgets`."""
        return self.widgets.clear_spline_widgets(*args, **kwargs)

    @_wraps(WidgetComponent.add_mesh_slice_spline)
    def add_mesh_slice_spline(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_mesh_slice_spline`."""
        return self.widgets.add_mesh_slice_spline(*args, **kwargs)

    @_wraps(WidgetComponent.add_measurement_widget)
    def add_measurement_widget(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_measurement_widget`."""
        return self.widgets.add_measurement_widget(*args, **kwargs)

    @_wraps(WidgetComponent.clear_measure_widgets)
    def clear_measure_widgets(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.clear_measure_widgets`."""
        return self.widgets.clear_measure_widgets(*args, **kwargs)

    @_wraps_overloaded(WidgetComponent.add_sphere_widget)
    def add_sphere_widget(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_sphere_widget`."""
        return self.widgets.add_sphere_widget(*args, **kwargs)

    @_wraps(WidgetComponent.clear_sphere_widgets)
    def clear_sphere_widgets(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.clear_sphere_widgets`."""
        return self.widgets.clear_sphere_widgets(*args, **kwargs)

    @_wraps(WidgetComponent.add_affine_transform_widget)
    def add_affine_transform_widget(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to ``WidgetComponent.add_affine_transform_widget``.

        See :meth:`~pyvista.plotting.widgets.WidgetComponent.add_affine_transform_widget`.

        """
        return self.widgets.add_affine_transform_widget(*args, **kwargs)

    @_wraps(WidgetComponent.add_checkbox_button_widget)
    def add_checkbox_button_widget(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_checkbox_button_widget`.

        See the component method for full documentation.

        """
        return self.widgets.add_checkbox_button_widget(*args, **kwargs)

    @_wraps(WidgetComponent.add_radio_button_widget)
    def add_radio_button_widget(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_radio_button_widget`."""
        return self.widgets.add_radio_button_widget(*args, **kwargs)

    @_wraps(WidgetComponent.clear_radio_button_widgets)
    def clear_radio_button_widgets(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.clear_radio_button_widgets`.

        See the component method for full documentation.

        """
        return self.widgets.clear_radio_button_widgets(*args, **kwargs)

    @_wraps(WidgetComponent.add_camera_orientation_widget)
    def add_camera_orientation_widget(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to ``WidgetComponent.add_camera_orientation_widget``.

        See :meth:`~pyvista.plotting.widgets.WidgetComponent.add_camera_orientation_widget`.

        """
        return self.widgets.add_camera_orientation_widget(*args, **kwargs)

    @_wraps(WidgetComponent.clear_camera_widgets)
    def clear_camera_widgets(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.clear_camera_widgets`."""
        return self.widgets.clear_camera_widgets(*args, **kwargs)

    @_wraps(WidgetComponent.clear_button_widgets)
    def clear_button_widgets(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.clear_button_widgets`."""
        return self.widgets.clear_button_widgets(*args, **kwargs)

    @_wraps(WidgetComponent.add_logo_widget)
    def add_logo_widget(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_logo_widget`."""
        return self.widgets.add_logo_widget(*args, **kwargs)

    @_wraps(WidgetComponent.clear_logo_widgets)
    def clear_logo_widgets(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.clear_logo_widgets`."""
        return self.widgets.clear_logo_widgets(*args, **kwargs)

    @_wraps(WidgetComponent.add_camera3d_widget)
    def add_camera3d_widget(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.add_camera3d_widget`."""
        return self.widgets.add_camera3d_widget(*args, **kwargs)

    @_wraps(WidgetComponent.clear_camera3d_widgets)
    def clear_camera3d_widgets(self, *args, **kwargs) -> Any:  # numpydoc ignore=PR01,RT01
        """Forward to :meth:`~pyvista.plotting.widgets.WidgetComponent.clear_camera3d_widgets`."""
        return self.widgets.clear_camera3d_widgets(*args, **kwargs)

    # =======================================================================
    # Widgets—deprecated forwarding properties for state collections.
    # =======================================================================

    @property
    def camera_widgets(self) -> list[Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.camera_widgets``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.camera_widgets`` instead.

        """
        warn_external(
            '``Plotter.camera_widgets`` is deprecated; '
            'use ``Plotter.widgets.camera_widgets`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.camera_widgets

    @property
    def box_widgets(self) -> list[Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.box_widgets``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.box_widgets`` instead.

        """
        warn_external(
            '``Plotter.box_widgets`` is deprecated; use ``Plotter.widgets.box_widgets`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.box_widgets

    @property
    def box_clipped_meshes(self) -> list[Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.box_clipped_meshes``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.box_clipped_meshes`` instead.

        """
        warn_external(
            '``Plotter.box_clipped_meshes`` is deprecated; '
            'use ``Plotter.widgets.box_clipped_meshes`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.box_clipped_meshes

    @property
    def plane_widgets(self) -> list[Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.plane_widgets``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.plane_widgets`` instead.

        """
        warn_external(
            '``Plotter.plane_widgets`` is deprecated; '
            'use ``Plotter.widgets.plane_widgets`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.plane_widgets

    @property
    def plane_clipped_meshes(self) -> list[Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.plane_clipped_meshes``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.plane_clipped_meshes`` instead.

        """
        warn_external(
            '``Plotter.plane_clipped_meshes`` is deprecated; '
            'use ``Plotter.widgets.plane_clipped_meshes`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.plane_clipped_meshes

    @property
    def plane_sliced_meshes(self) -> list[Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.plane_sliced_meshes``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.plane_sliced_meshes`` instead.

        """
        warn_external(
            '``Plotter.plane_sliced_meshes`` is deprecated; '
            'use ``Plotter.widgets.plane_sliced_meshes`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.plane_sliced_meshes

    @property
    def line_widgets(self) -> list[Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.line_widgets``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.line_widgets`` instead.

        """
        warn_external(
            '``Plotter.line_widgets`` is deprecated; '
            'use ``Plotter.widgets.line_widgets`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.line_widgets

    @property
    def slider_widgets(self) -> list[Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.slider_widgets``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.slider_widgets`` instead.

        """
        warn_external(
            '``Plotter.slider_widgets`` is deprecated; '
            'use ``Plotter.widgets.slider_widgets`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.slider_widgets

    @property
    def threshold_meshes(self) -> list[Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.threshold_meshes``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.threshold_meshes`` instead.

        """
        warn_external(
            '``Plotter.threshold_meshes`` is deprecated; '
            'use ``Plotter.widgets.threshold_meshes`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.threshold_meshes

    @property
    def isovalue_meshes(self) -> list[Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.isovalue_meshes``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.isovalue_meshes`` instead.

        """
        warn_external(
            '``Plotter.isovalue_meshes`` is deprecated; '
            'use ``Plotter.widgets.isovalue_meshes`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.isovalue_meshes

    @property
    def spline_widgets(self) -> list[Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.spline_widgets``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.spline_widgets`` instead.

        """
        warn_external(
            '``Plotter.spline_widgets`` is deprecated; '
            'use ``Plotter.widgets.spline_widgets`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.spline_widgets

    @property
    def spline_sliced_meshes(self) -> list[Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.spline_sliced_meshes``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.spline_sliced_meshes`` instead.

        """
        warn_external(
            '``Plotter.spline_sliced_meshes`` is deprecated; '
            'use ``Plotter.widgets.spline_sliced_meshes`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.spline_sliced_meshes

    @property
    def sphere_widgets(self) -> list[Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.sphere_widgets``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.sphere_widgets`` instead.

        """
        warn_external(
            '``Plotter.sphere_widgets`` is deprecated; '
            'use ``Plotter.widgets.sphere_widgets`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.sphere_widgets

    @property
    def button_widgets(self) -> list[Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.button_widgets``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.button_widgets`` instead.

        """
        warn_external(
            '``Plotter.button_widgets`` is deprecated; '
            'use ``Plotter.widgets.button_widgets`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.button_widgets

    @property
    def radio_button_widget_dict(self) -> dict[str, Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.radio_button_widget_dict``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.radio_button_widget_dict`` instead.

        """
        warn_external(
            '``Plotter.radio_button_widget_dict`` is deprecated; '
            'use ``Plotter.widgets.radio_button_widget_dict`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.radio_button_widget_dict

    @property
    def radio_button_title_dict(self) -> dict[str, Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.radio_button_title_dict``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.radio_button_title_dict`` instead.

        """
        warn_external(
            '``Plotter.radio_button_title_dict`` is deprecated; '
            'use ``Plotter.widgets.radio_button_title_dict`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.radio_button_title_dict

    @property
    def distance_widgets(self) -> list[Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.distance_widgets``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.distance_widgets`` instead.

        """
        warn_external(
            '``Plotter.distance_widgets`` is deprecated; '
            'use ``Plotter.widgets.distance_widgets`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.distance_widgets

    @property
    def logo_widgets(self) -> list[Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.logo_widgets``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.logo_widgets`` instead.

        """
        warn_external(
            '``Plotter.logo_widgets`` is deprecated; '
            'use ``Plotter.widgets.logo_widgets`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.logo_widgets

    @property
    def camera3d_widgets(self) -> list[Any]:  # numpydoc ignore=RT01
        """Forward to ``WidgetComponent.camera3d_widgets``.

        .. deprecated:: 0.48
           Use ``Plotter.widgets.camera3d_widgets`` instead.

        """
        warn_external(
            '``Plotter.camera3d_widgets`` is deprecated; '
            'use ``Plotter.widgets.camera3d_widgets`` instead.',
            PyVistaDeprecationWarning,
        )
        return self.widgets.camera3d_widgets


# Register built-in plotter components. Imperative (not decorator on
# ``ScalarBars``) to avoid circular imports between ``plotter.py`` and
# the component modules it imports.
_register_plotter_component('scalar_bars', target_cls=BasePlotter)(ScalarBars)
_register_plotter_component('picking', target_cls=BasePlotter)(PickingComponent)
_register_plotter_component('widgets', target_cls=BasePlotter)(WidgetComponent)


class Plotter(_NoNewAttrMixin, BasePlotter):
    """Plotting object to display VTK meshes or NumPy arrays.

    Parameters
    ----------
    off_screen : bool, optional
        Renders off screen when ``True``. Useful for automated
        screenshots.

    notebook : bool, optional
        When ``True``, the resulting plot is placed inline a jupyter
        notebook. Assumes a jupyter console is active. Automatically
        enables ``off_screen``.

    shape : sequence[int], optional
        Number of sub-render windows inside of the main window.
        Specify two across with ``shape=(2, 1)`` and a two by two grid
        with ``shape=(2, 2)``. By default there is only one render
        window. Can also accept a string descriptor as shape. E.g.:

        * ``shape="3|1"`` means 3 plots on the left and 1 on the right,
        * ``shape="4/2"`` means 4 plots on top and 2 at the bottom.

    groups : list, optional
        A list of sequences that defines the grouping of the subplots.
        Each group is given as ``(rows, cols)``, where each entry is a
        row/column index or a :class:`slice`, and the group spans from
        the smallest to the largest index it covers. The subplots in a
        group are merged into a single renderer. Groups may not
        overlap. See :ref:`multi_window_example` for a full example.

    row_weights : sequence[float], optional
        The relative heights of the rows, used to size the subplots
        when the plot window is resized. Must have one entry per row.
        Defaults to equal weights.

    col_weights : sequence[float], optional
        The relative widths of the columns, used to size the subplots
        when the plot window is resized. Must have one entry per
        column. Defaults to equal weights.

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
        Color of the border and/or subplot seams. Defaults to
        :attr:`pyvista.global_theme.border_color
        <pyvista.plotting.themes.Theme.border_color>`. Accepts a string,
        rgb list, or hex color string. For example:

            * ``color='white'``
            * ``color='w'``
            * ``color=[1.0, 1.0, 1.0]``
            * ``color='#FFFFFF'``

    border_width : float, optional
        Width of the border and/or subplot seams in pixels, when
        enabled. Defaults to :attr:`pyvista.global_theme.border_width
        <pyvista.plotting.themes.Theme.border_width>`.

    window_size : sequence[int], optional
        Window size in pixels. Defaults to ``[1024, 768]``, unless
        set differently in the relevant theme's ``window_size``
        property.

    line_smoothing : bool, default: False
        If ``True``, enable line smoothing.

    point_smoothing : bool, default: False
        If ``True``, enable point smoothing.

    polygon_smoothing : bool, default: False
        If ``True``, enable polygon smoothing.

    splitting_position : float, optional
        The position, between ``0`` and ``1``, at which to place the
        splitting line between plots when ``shape`` is given as a
        string descriptor such as ``"3|1"``. Defaults to
        :attr:`pyvista.global_theme.multi_rendering_splitting_position
        <pyvista.plotting.themes.Theme.multi_rendering_splitting_position>`.

    title : str, optional
        Title of the plotting window. Defaults to
        :attr:`pyvista.global_theme.title
        <pyvista.plotting.themes.Theme.title>`.

    lighting : str, default: 'light kit"
        Lighting to set up for the plotter. Accepted options:

        * ``'light kit'``: a vtk Light Kit composed of 5 lights.
        * ``'three lights'``: illumination using 3 lights.
        * ``'none'``: no light sources at instantiation.

        The default is a ``'light kit'`` (to be precise, 5 separate
        lights that act like a Light Kit).

    theme : pyvista.plotting.themes.Theme | str, optional
        Plot-specific theme. Accepts a ``Theme`` instance or a registered
        theme name (for example, ``'dark'``); see :func:`~pyvista.registered_themes`.

    image_scale : int, optional
        Scale factor when saving screenshots. Image sizes will be
        the ``window_size`` multiplied by this scale factor.

    stereo : StereoType | bool, optional
        Enable stereo rendering. If True, defaults to Anaglyph.

    See Also
    --------
    pyvista.plot
    pyvista.plot_compare
    pyvista.plot_arrows

    Examples
    --------
    >>> import pyvista as pv
    >>> mesh = pv.Cube()
    >>> another_mesh = pv.Sphere()
    >>> pl = pv.Plotter()
    >>> actor = pl.add_mesh(mesh, color='red', style='wireframe', line_width=4)
    >>> actor = pl.add_mesh(another_mesh, color='blue')
    >>> pl.show()

    """

    last_update_time = 0.0

    def __init__(
        self,
        *,
        off_screen: bool | None = None,
        notebook: bool | None = None,
        shape: Sequence[int] | str = (1, 1),
        groups: Sequence[Sequence[int | slice]] | None = None,
        row_weights: Sequence[int] | None = None,
        col_weights: Sequence[int] | None = None,
        border: BorderOptions | None = None,
        border_color: ColorLike | None = None,
        border_width: float | None = None,
        window_size: Sequence[int] | None = None,
        line_smoothing: bool = False,
        point_smoothing: bool = False,
        polygon_smoothing: bool = False,
        splitting_position: float | None = None,
        title: str | None = None,
        lighting: LightingOptions | None = 'light kit',
        theme: Theme | ThemeOptions | str | None = None,
        image_scale: int | None = None,
        stereo: StereoType | bool = False,
    ) -> None:
        """Initialize a vtk plotting object."""
        super().__init__(
            shape=shape,
            border=border,
            border_color=border_color,
            border_width=border_width,
            groups=groups,
            row_weights=row_weights,
            col_weights=col_weights,
            splitting_position=splitting_position,
            title=title,
            lighting=lighting,
            theme=theme,
            image_scale=image_scale,
        )
        # reset partial initialization flag
        self._initialized = False

        log.debug('Plotter init start')

        # check if a plotting backend is enabled
        _warn_xserver()

        if off_screen is None:
            off_screen = pv.OFF_SCREEN

        if notebook is None:
            if self._theme.notebook is not None:
                notebook = self._theme.notebook
            else:
                notebook = scooby.in_ipykernel()

        self.notebook = notebook
        if self.notebook or pv.ON_SCREENSHOT:
            off_screen = True
        self.off_screen = off_screen

        # initialize render window
        self._render_window = _vtk.vtkRenderWindow()
        self.render_window.SetMultiSamples(0)  # type: ignore[union-attr, ty:missing-union-attribute]
        self.render_window.SetBorders(True)  # type: ignore[union-attr, ty:missing-union-attribute]
        if line_smoothing:
            self.render_window.LineSmoothingOn()  # type: ignore[union-attr, ty:missing-union-attribute]
        if point_smoothing:
            self.render_window.PointSmoothingOn()  # type: ignore[union-attr, ty:missing-union-attribute]
        if polygon_smoothing:
            self.render_window.PolygonSmoothingOn()  # type: ignore[union-attr, ty:missing-union-attribute]

        for renderer in self.renderers:
            self.render_window.AddRenderer(renderer)  # type: ignore[union-attr, ty:missing-union-attribute]

        # Add the shadow renderer to allow us to capture interactions within
        # a given viewport
        # https://vtk.org/pipermail/vtkusers/2018-June/102030.html
        number_or_layers = self.render_window.GetNumberOfLayers()  # type: ignore[union-attr, ty:missing-union-attribute]
        current_layer = self.renderer.GetLayer()
        self.render_window.SetNumberOfLayers(number_or_layers + 1)  # type: ignore[union-attr, ty:missing-union-attribute]
        self.render_window.AddRenderer(self.renderers.shadow_renderer)  # type: ignore[union-attr, ty:missing-union-attribute]
        self.renderers.shadow_renderer.SetLayer(current_layer + 1)
        self.renderers.shadow_renderer.SetInteractive(False)  # never needs to capture

        # Border overlay renderer draws the outer frame and/or interior
        # subplot seams in window-normalized coordinates from a single
        # actor so that neighboring subplots can't render inconsistent
        # copies of the same boundary line.
        border_overlay = self.renderers.border_overlay_renderer
        if border_overlay is not None:
            number_or_layers = self.render_window.GetNumberOfLayers()  # type: ignore[union-attr, ty:missing-union-attribute]
            self.render_window.SetNumberOfLayers(number_or_layers + 1)  # type: ignore[union-attr, ty:missing-union-attribute]
            self.render_window.AddRenderer(border_overlay)  # type: ignore[union-attr, ty:missing-union-attribute]
            border_overlay.SetLayer(number_or_layers)

        if self.off_screen:
            self.render_window.SetOffScreenRendering(1)  # type: ignore[union-attr, ty:missing-union-attribute]
            # On macOS, vtkCocoaRenderWindow creates an NSWindow even for
            # off-screen rendering, which shows a dock icon and requires
            # the main thread.  Disconnecting from NSView creates a
            # standalone CGL context instead—no dock icon, no
            # main-thread requirement, and enables background-thread rendering.
            _prepare_offscreen_macos_render_window(self.render_window)
            # vtkGenericRenderWindowInteractor has no event loop and
            # allows the display client to close on Linux when
            # off_screen.  We still want an interactor for off screen
            # plotting since there are some widgets (like the axes
            # widget) that need an interactor
            interactor = _vtk.vtkGenericRenderWindowInteractor()
        else:
            interactor = None

        # Add ren win and interactor
        self.iren = RenderWindowInteractor(self, light_follow_camera=False, interactor=interactor)
        self.iren.set_render_window(self.render_window)  # type: ignore[arg-type, ty:invalid-argument-type]
        self.reset_key_events()
        self._get_iren_not_none().enable_interactor_style()
        self.iren.add_observer('KeyPressEvent', self.key_press_event)

        # Set camera widget based on theme. This requires that an
        # interactor be present.
        if self.theme._enable_camera_orientation_widget:
            self.add_camera_orientation_widget()

        # Set background
        self.set_background(self._theme.background)

        # Set window size
        self._window_size_unset = False
        if window_size is None:
            self.window_size = self._theme.window_size
            if self.window_size == pv.plotting.themes.Theme().window_size:
                self._window_size_unset = True
        else:
            self.window_size = window_size

        if self._theme.depth_peeling.enabled and self.enable_depth_peeling():
            for renderer in self.renderers:
                renderer.enable_depth_peeling()

        # set anti_aliasing based on theme
        if self.theme.anti_aliasing:
            self.enable_anti_aliasing(self.theme.anti_aliasing)  # type: ignore[arg-type, ty:invalid-argument-type]

        if self.theme.camera.parallel_projection:
            self.enable_parallel_projection()

        self.parallel_scale = self.theme.camera.parallel_scale

        if isinstance(stereo, StereoType):
            self._enable_stereo_rendering(stereo)
        elif stereo:
            self._enable_stereo_rendering()

        # some cleanup only necessary for fully initialized plotters
        self._initialized = True
        log.debug('Plotter init stop')

    def show(
        self,
        *,
        title: str | None = None,
        window_size: Sequence[int] | None = None,
        interactive: bool = True,
        auto_close: bool | None = None,
        interactive_update: bool = False,
        full_screen: bool | None = None,
        screenshot: str | Path | BytesIO | bool | None = False,
        return_img: bool = False,
        cpos: CameraPositionOptions | None = None,
        jupyter_backend: JupyterBackendOptions | str | None = None,
        return_viewer: bool = False,
        return_cpos: bool | None = None,
        before_close_callback: Callable[[Plotter], None] | None = None,
        store_image_depth: bool = False,
        **kwargs,
    ) -> _ShowReturnType:
        """Display the plotting window.

        .. versionchanged:: 0.47
            The last image depth is no longer automatically stored. You must
            enable ``store_image_depth=True`` within :meth:`show` to
            obtain the image depth after the :class:`pyvista.Plotter` has been
            closed.

        .. versionadded:: 0.47
           Added the ``store_image_depth`` parameter to allow storing image depth
           for use with :meth:`get_image_depth`.

        Parameters
        ----------
        title : str, optional
            Title of plotting window. Defaults to
            :attr:`pyvista.global_theme.title <pyvista.plotting.themes.Theme.title>`.

        window_size : list[int], optional
            Window size in pixels. Defaults to
            :attr:`pyvista.global_theme.window_size <pyvista.plotting.themes.Theme.window_size>`.

        interactive : bool, optional
            Enabled by default. Allows user to pan and move figure.
            Defaults to
            :attr:`pyvista.global_theme.interactive <pyvista.plotting.themes.Theme.interactive>`.

        auto_close : bool, optional
            Exits plotting session when user closes the window when
            interactive is ``True``. Defaults to
            :attr:`pyvista.global_theme.auto_close <pyvista.plotting.themes.Theme.auto_close>`.

        interactive_update : bool, default: False
            Allows user to non-blocking draw, user should call
            :func:`Plotter.update` in each iteration.

        full_screen : bool, optional
            Opens window in full screen. When enabled, ignores
            ``window_size``. Defaults to
            :attr:`pyvista.global_theme.full_screen <pyvista.plotting.themes.Theme.full_screen>`.

        screenshot : str | Path | io.BytesIO | bool, default: False
            Take a screenshot of the initial state of the plot. If a string,
            it specifies the path to which the screenshot is saved. If
            ``True``, the screenshot is returned as an array. For interactive
            screenshots it's recommended to first call ``show()`` with
            ``auto_close=False`` to set the scene, then save the screenshot in
            a separate call to ``show()`` or :func:`Plotter.screenshot`.
            See also the ``before_close_callback`` parameter for an
            alternative.

        return_img : bool, default: False
            Returns a NumPy array representing the last image along
            with the camera position.

        cpos : sequence[sequence[float]], optional
            The camera position. You can also set this with
            :attr:`Plotter.camera_position`.

        jupyter_backend : str, optional
            Jupyter notebook plotting backend to use. One of the
            following:

            * ``'none'`` : Do not display in the notebook.
            * ``'static'`` : Display a static figure.
            * ``'trame'`` : Display a dynamic figure with Trame.
            * ``'html'`` : Use an embeddable HTML scene.

            This can also be set globally with
            :func:`pyvista.set_jupyter_backend`.

            A dictionary ``jupyter_kwargs`` can also be passed to further
            configure how the backend displays.

        return_viewer : bool, default: False
            Return the jupyterlab viewer, scene, or display object when
            plotting with Jupyter notebook. When ``False`` and within a Jupyter
            environment, the scene will be immediately shown within the
            notebook. Set this to ``True`` to return the scene instead.

        return_cpos : bool, optional
            Return the last camera position from the render window
            when enabled. Default based on theme setting. See
            :attr:`pyvista.plotting.themes.Theme.return_cpos`.

        before_close_callback : Callable, optional
            Callback that is called before the plotter is closed.
            The function takes a single parameter, which is the plotter object
            before it closes. An example of use is to capture a screenshot after
            interaction::

                def fun(plotter):
                    plotter.screenshot('file.png')

        store_image_depth : bool, default: False
            Store image depth before closing. Necessary when calling
            :meth:`get_image_depth` after rendering.

        **kwargs : dict, optional
            Developer keyword arguments.

        Returns
        -------
        cpos : CameraPosition
            List of camera position, focal point, and view up.
            Returned only when ``return_cpos=True`` or set in the
            default global or plot theme.

        image : np.ndarray
            NumPy array of the last image when either ``return_img=True``
            or ``screenshot=True`` is set. Optionally contains alpha
            values. Sized:

            * [Window height x Window width x 3] if the theme sets
              ``transparent_background=False``.
            * [Window height x Window width x 4] otherwise.

        widget : Widget | EmbeddableWidget | IFrame | Image
            IPython widget when ``return_viewer=True``.

        Notes
        -----
        Please use the ``q``-key to close the plotter as some
        operating systems (namely Windows) will experience issues
        saving a screenshot if the exit button in the GUI is pressed.

        Examples
        --------
        Simply show the plot of a mesh.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Cube())
        >>> pl.show()

        Take a screenshot interactively. Screenshot will be of the
        first image shown, so use the first call with
        ``auto_close=False`` to set the scene before taking the
        screenshot.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Cube())
        >>> pl.show(auto_close=False)  # doctest:+SKIP
        >>> pl.show(screenshot='my_image.png')  # doctest:+SKIP

        Obtain the camera position when using ``show``.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Sphere())
        >>> pl.show(return_cpos=True)  # doctest:+SKIP
        CameraPosition(position=(1.926, 1.926, 1.926),
                       focal_point=(0.0, 0.0, 0.0),
                       viewup=(0.0, 0.0, 1.0))

        """
        self._show_called = True

        jupyter_kwargs = kwargs.pop('jupyter_kwargs', {})
        assert_empty_kwargs(**kwargs)

        if before_close_callback is None:
            before_close_callback = pv.global_theme._before_close_callback
        self._before_close_callback = before_close_callback

        if interactive_update and auto_close is None:
            auto_close = False
        elif interactive_update and auto_close:
            warn_external(
                textwrap.dedent(
                    """
                    The plotter will close immediately automatically since ``auto_close=True``.
                    Either, do not specify ``auto_close``, or set it to ``False`` if you want to
                    interact with the plotter interactively.
                    """,
                ).strip(),
            )
        elif auto_close is None:
            auto_close = self._theme.auto_close

        if self.render_window is None:
            msg = 'This plotter has been closed and cannot be shown.'
            raise RuntimeError(msg)

        if full_screen is None:
            full_screen = self._theme.full_screen

        if full_screen:
            self.render_window.SetFullScreen(True)
            self.render_window.BordersOn()  # super buggy when disabled
        else:
            if window_size is None:
                window_size = self.window_size
            else:
                self._window_size_unset = False
            self.render_window.SetSize(window_size[0], window_size[1])

        # reset unless camera for the first render unless camera is set
        self.camera_position = cpos  # type: ignore[assignment, ty:invalid-assignment]
        self._on_first_render_request()

        # handle plotter notebook
        if jupyter_backend and not self.notebook:
            warn_external(
                'Not within a jupyter notebook environment.\nIgnoring ``jupyter_backend``.'
            )

        jupyter_disp = None
        if self.notebook:
            if jupyter_backend is None:
                jupyter_backend = self._theme.jupyter_backend

            if jupyter_backend is None or jupyter_backend.lower() != 'none':
                jupyter_disp = handle_plotter(self, backend=jupyter_backend, **jupyter_kwargs)

        self._render_requested()

        # initial double render needed for certain passes when offscreen
        if self.off_screen and 'vtkDepthOfFieldPass' in self.renderer._render_passes._passes:
            self._render_requested()

        # This has to be after the first render for some reason
        if title is None:
            title = self.title
        if title:
            self.render_window.SetWindowName(title)
            self.title = title

        # Keep track of image for sphinx-gallery
        if pv.BUILDING_GALLERY:
            # always save screenshots for sphinx_gallery
            self.last_image = self.screenshot(screenshot, return_img=True, render=False)
            if not _gallery_force_static():
                with contextlib.suppress(ImportError):
                    self.last_vtksz = self._trame_component().export_vtksz(filename=None)

        # See: https://github.com/pyvista/pyvista/issues/186#issuecomment-550993270
        if interactive and not self.off_screen:  # pragma: no cover
            try:  # interrupts will be caught here
                log.debug('Starting iren')
                self.iren.update_style()  # type: ignore[union-attr, ty:missing-union-attribute]
                if not interactive_update:
                    # Workaround for Windows interactor unresponsiveness after focus changes.
                    # See: https://github.com/pyvista/pyvista/issues/8383
                    if os.name == 'nt':
                        vtk_iren = self.iren.interactor  # type: ignore[union-attr]
                        while True:
                            tstart_frame = time.time()
                            vtk_iren.ProcessEvents()
                            if vtk_iren.GetDone():
                                break
                            self.render_window.Render()

                            # target an update rate of 60 FPS
                            telap = time.time() - tstart_frame
                            sleep_ms = int((FPS_1_OVER_60 - telap) * 1000)
                            if sleep_ms > 0:
                                # instead of time.sleep use MsgWaitForMultipleObjects
                                # to pump window messages to avoid the window appearing
                                # unresponsive
                                ctypes.windll.user32.MsgWaitForMultipleObjects(  # type: ignore[attr-defined]
                                    0,
                                    None,
                                    False,
                                    sleep_ms,
                                    0x04FF,  # QS_ALLINPUT
                                )
                    else:
                        self.iren.start()  # type: ignore[union-attr, ty:missing-union-attribute]

            except KeyboardInterrupt:
                log.debug('KeyboardInterrupt')
                self.close()
                raise KeyboardInterrupt
        # In the event that the user hits the exit-button on the GUI  (on
        # Windows OS) then it must be finalized and deleted as accessing it
        # will kill the kernel.
        # Here we check for that and clean it up before moving on to any of
        # the closing routines that might try to still access that
        # render window.
        # Ignore if using a Jupyter display
        _ren_win = self.render_window
        _is_current = _ren_win is not None and _ren_win.IsCurrent()  # type: ignore[redundant-expr]
        if _ren_win is None:
            # Render window was already cleaned up (e.g. plotter.close()
            # called from a key event callback). Nothing left to do.
            pass  # type: ignore[unreachable]  # pragma: no cover
        elif jupyter_disp is None and not _is_current:
            self._clear_render_window()  # The render window is deleted
            # proper screenshots cannot be saved if this happens
            if not auto_close:  # pragma: no cover
                warn_external(
                    '`auto_close` ignored: by clicking the exit button, '
                    'you have destroyed the render window and we have to '
                    'close it out.',
                )
            self.close()
            if screenshot:
                warn_external(
                    'A screenshot is unable to be taken as the render window is not current or '
                    'rendering is suppressed.',
                )
        if _is_current and self._rendered:
            if pv.ON_SCREENSHOT:
                filename = uuid.uuid4().hex
                self.last_image = self.screenshot(filename, return_img=True, render=False)
            else:
                self.last_image = self.screenshot(screenshot, return_img=True, render=False)
            if store_image_depth:
                self.last_image_depth = self.get_image_depth()
        # NOTE: after this point, nothing from the render window can be accessed
        #       as if a user pressed the close button, then it destroys
        #       the render view and a stream of errors will kill the Python
        #       kernel if code here tries to access that renderer.
        #       See issues #135 and #186 for insight before editing the
        #       remainder of this function.

        # Close the render window if requested
        if jupyter_disp is None and auto_close:
            # Plotters are never auto-closed in Jupyter
            self.close()

        if jupyter_disp is not None and not return_viewer:
            # Default behaviour is to display the Jupyter viewer
            try:
                from IPython import display  # type: ignore[ty:import-not-found]  # noqa: PLC0415
            except ImportError:  # pragma: no cover
                msg = 'Install IPython to display an image in a notebook'
                raise ImportError(msg)
            display.display(jupyter_disp)

        # Three possible return values: (cpos, image, widget)
        return_values = tuple(
            val
            for val in (
                self.camera_position if return_cpos else None,
                self.last_image if return_img or screenshot is True else None,
                jupyter_disp if return_viewer else None,
            )
            if val is not None
        )
        if len(return_values) == 1:
            return return_values[0]
        return return_values or None

    def add_title(
        self,
        title: str,
        *,
        font_size: int = 18,
        color: ColorLike | None = None,
        font: FontFamilyOptions | None = None,
        shadow: bool = False,
    ) -> CornerAnnotation:
        """Add text to the top center of the plot.

        This is merely a convenience method that calls ``add_text``
        with ``position='upper_edge'``.

        Parameters
        ----------
        title : str
            The text to add the rendering.

        font_size : float, default: 18
            Sets the size of the title font.

        color : ColorLike, optional
            Either a string, rgb list, or hex color string. Defaults
            to white or the value of the global theme if set. For
            example:

            * ``color='white'``
            * ``color='w'``
            * ``color=[1.0, 1.0, 1.0]``
            * ``color='#FFFFFF'``

        font : str, optional
            Font name may be ``'courier'``, ``'times'``, or ``'arial'``.

        shadow : bool, default: False
            Adds a black shadow to the text.

        Returns
        -------
        output : CornerAnnotation
            Text actor added to plot.

        Examples
        --------
        .. pyvista-plot::
            :force_static:

            >>> import pyvista as pv
            >>> pl = pv.Plotter()
            >>> pl.background_color = 'grey'
            >>> actor = pl.add_title('Plot Title', font='courier', color='k', font_size=40)
            >>> pl.show()

        """
        # add additional spacing from the top of the figure by default
        title = '\n' + title
        return self.add_text(
            title,
            position='upper_edge',
            font_size=font_size,
            color=color,
            font=font,
            shadow=shadow,
            name='title',
            viewport=False,
        )

    def add_cursor(
        self,
        bounds: Sequence[float] = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0),
        focal_point: Sequence[float] = (0.0, 0.0, 0.0),
        color: ColorLike | None = None,
    ) -> Actor:
        """Add a cursor of a PyVista or VTK dataset to the scene.

        Parameters
        ----------
        bounds : sequence[float], default: (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
            Specify the bounds in the format of:

            - ``(x_min, x_max, y_min, y_max, z_min, z_max)``

        focal_point : sequence[float], default: (0.0, 0.0, 0.0)
            The focal point of the cursor.

        color : ColorLike, optional
            Either a string, RGB sequence, or hex color string. For one
            of the following.

            * ``color='white'``
            * ``color='w'``
            * ``color=[1.0, 1.0, 1.0]``
            * ``color='#FFFFFF'``

        Returns
        -------
        pyvista.Actor
            Actor of the 2D cursor.

        Examples
        --------
        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(sphere)
        >>> _ = pl.add_cursor()
        >>> pl.show()

        """
        alg = _vtk.vtkCursor3D()
        alg.SetModelBounds(bounds)
        alg.SetFocalPoint(focal_point)  # type: ignore[call-overload, ty:invalid-argument-type]
        alg.AllOn()
        mapper = DataSetMapper(theme=self._theme)
        mapper.SetInputConnection(alg.GetOutputPort())
        actor = Actor(mapper=mapper)
        self.add_actor(actor)
        actor.prop.color = color

        return actor

    @property
    def meshes(
        self,
    ) -> list[DataSet | MultiBlock[Any]]:  # numpydoc ignore=RT01
        """Return plotter meshes.

        Returns
        -------
        list[DataSet | MultiBlock]
            List of mesh objects such as :class:`pyvista.PolyData`,
            :class:`pyvista.UnstructuredGrid`, etc.

        Examples
        --------
        Add two meshes and inspect their point counts.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(pv.Cube())
        >>> _ = pl.add_mesh(pv.Line())
        >>> [mesh.n_points for mesh in pl.meshes]
        [8, 2]

        """

        def _iter_leaf_props(prop: _vtk.vtkProp) -> Iterator[_vtk.vtkProp]:
            if hasattr(prop, 'GetParts'):
                for part in _PropCollection(prop.GetParts()):  # type: ignore[ty:not-callable]
                    yield from _iter_leaf_props(part)
            else:
                yield prop

        def _append_actor_dataset(prop: _vtk.vtkProp) -> None:
            try:
                mapper = prop.GetMapper()  # type: ignore[attr-defined, ty:missing-attribute]
                dataset = _mapper_get_data_set_input(mapper)
            except AttributeError:
                return
            else:
                if isinstance(dataset, _vtk.vtkDataObject):
                    # Need to update any input connections to ensure a mesh is generated
                    if input_alg := mapper.GetInputAlgorithm():
                        input_alg.Update()
                    meshes.append(pv.wrap(dataset))

        meshes: list[DataSet | MultiBlock[Any]] = []
        for actor in self.actors.values():
            for leaf in _iter_leaf_props(actor):
                _append_actor_dataset(leaf)

        return meshes


# Tracks created plotters.  This is the end of the module as we need to
# define ``BasePlotter`` before including it in the type definition.
#
# When pyvista.BUILDING_GALLERY = False, the objects will be ProxyType, and
# when True, BasePlotter.
_ALL_PLOTTERS: dict[str, BasePlotter] = {}
