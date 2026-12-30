"""Type aliases for type hints."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Literal
from typing import TypeAlias
from typing import TypedDict
from typing import Union

import matplotlib as mpl
import numpy as np
from numpy.typing import NDArray

from pyvista import _vtk
from pyvista.core._typing_core import BoundsTuple as BoundsTuple
from pyvista.core._typing_core import MatrixLikeFloat
from pyvista.core._typing_core import VectorLikeFloat
from pyvista.core._typing_core import _MeshLike

from ._property import CullingOptions as CullingOptions  # noqa: TC001
from .helpers import _ViewOptions
from .renderer import CameraPosition
from .renderer import _RendererAntiAliasingOptions

if TYPE_CHECKING:
    from pyvista.plotting.themes import Theme

    from .charts import Chart2D as Chart2D
    from .charts import ChartBox as ChartBox
    from .charts import ChartMPL as ChartMPL
    from .charts import ChartPie as ChartPie
    from .colors import _ALL_COLORS_LITERAL
    from .colors import _CMCRAMERI_CMAPS_LITERAL
    from .colors import _CMOCEAN_CMAPS_LITERAL
    from .colors import _COLORCET_CMAPS_LITERAL
    from .colors import _MATPLOTLIB_CMAPS_LITERAL
    from .colors import Color as Color
    from .mapper import _BaseMapper

PlottableType: TypeAlias = _MeshLike | str | Path


NamedColormaps = Union[
    '_MATPLOTLIB_CMAPS_LITERAL',
    '_CMOCEAN_CMAPS_LITERAL',
    '_COLORCET_CMAPS_LITERAL',
    '_CMCRAMERI_CMAPS_LITERAL',
]

ColormapOptions = NamedColormaps | list[str] | mpl.colors.Colormap

ColorLike = Union[
    tuple[int, int, int],
    tuple[int, int, int, int],
    tuple[float, float, float],
    tuple[float, float, float, float],
    Sequence[int],
    Sequence[float],
    NDArray[np.floating],
    NDArray[np.integer],
    dict[str, int | float | str],
    str,
    'Color',
    _vtk.vtkColor3ub,
    '_ALL_COLORS_LITERAL',
]
Chart = Union['Chart2D', 'ChartBox', 'ChartPie', 'ChartMPL']
FontFamilyOptions = Literal['courier', 'times', 'arial']
OpacityOptions = Literal[
    'linear',
    'geom',
    'sigmoid',
    'sigmoid_1',
    'sigmoid_2',
    'sigmoid_3',
    'sigmoid_4',
    'sigmoid_5',
    'sigmoid_6',
    'sigmoid_7',
    'sigmoid_8',
    'sigmoid_9',
    'sigmoid_10',
    'sigmoid_15',
    'sigmoid_20',
    'linear_r',
    'geom_r',
    'sigmoid_r',
    'sigmoid_1_r',
    'sigmoid_2_r',
    'sigmoid_3_r',
    'sigmoid_4_r',
    'sigmoid_5_r',
    'sigmoid_6_r',
    'sigmoid_7_r',
    'sigmoid_8_r',
    'sigmoid_9_r',
    'sigmoid_10_r',
    'sigmoid_15_r',
    'sigmoid_20_r',
    'foreground',
]
# Interpolation kinds of `scipy.interpolate.interp1d` that opacity mappings document
_InterpolationKind = Literal[
    'linear', 'nearest', 'zero', 'slinear', 'quadratic', 'cubic', 'previous', 'next'
]
RepresentationOptions = Literal['surface', 'wireframe', 'points']
StyleOptions = RepresentationOptions | Literal['points_gaussian']
LightingOptions = Literal['light kit', 'three lights', 'none']
TrameModeOptions = Literal['trame', 'server', 'client']
BorderOptions = Literal[True, False, 'interior', 'exterior']
_TransparentBackgroundOptions = Literal[True, False, 'straight', 'premultiplied']
_AntiAliasingOptions = Literal[_RendererAntiAliasingOptions, 'msaa']
_ColorbarOrientationOptions = Literal['vertical', 'horizontal']
_VolumeMapperOptions = Literal['fixed_point', 'gpu', 'open_gl', 'smart']
_AddVolumeMapperOptions = Literal[_VolumeMapperOptions, 'ugrid']
# Distinct, user-facing built-in theme names, for autocomplete only. Excludes
# 'default'/'vtk' (legacy aliases for 'document'/the base Theme) and
# 'testing'/'document_build' (internal-only, for pytest/doc builds). All four
# remain valid at runtime as a plain ``str``—see ``pyvista.registered_themes``.
ThemeOptions = Literal[
    'dark',
    'document',
    'document_pro',
    'paraview',
]
_CameraViewOptions = Literal[_ViewOptions, 'iso']
CameraPositionOptions = (
    _CameraViewOptions
    | VectorLikeFloat
    | MatrixLikeFloat
    | Sequence[VectorLikeFloat]
    | CameraPosition
)


class BackfaceArgs(TypedDict, total=False):
    """Keyword arguments accepted by backface property settings."""

    theme: Theme
    interpolation: Literal['Physically based rendering', 'pbr', 'Phong', 'Gouraud', 'Flat']
    color: ColorLike
    style: RepresentationOptions
    metallic: float
    roughness: float
    point_size: float
    opacity: float
    ambient: float
    diffuse: float
    specular: float
    specular_power: float
    show_edges: bool
    edge_color: ColorLike
    render_points_as_spheres: bool
    render_lines_as_tubes: bool
    lighting: bool
    line_width: float
    culling: CullingOptions
    edge_opacity: float


class ScalarBarArgs(TypedDict, total=False):
    """Keyword arguments accepted by :meth:`~pyvista.Plotter.add_scalar_bar`."""

    title: str
    mapper: _BaseMapper
    n_labels: int
    tick_locations: Sequence[float]
    italic: bool
    bold: bool
    title_font_size: float
    title_pad: float
    label_font_size: float
    color: ColorLike
    font_family: FontFamilyOptions
    shadow: bool
    width: float
    height: float
    position_x: float
    position_y: float
    vertical: bool
    stacking_gap: float
    rotate_title: bool
    interactive: bool
    fmt: str
    use_opacity: bool
    outline: bool
    nan_annotation: bool
    below_label: str
    above_label: str
    background_color: ColorLike
    n_colors: int
    fill: bool
    render: bool
    theme: Theme
    unconstrained_font_size: bool


class SilhouetteArgs(TypedDict, total=False):
    """Keyword arguments accepted by silhouette settings."""

    color: ColorLike
    line_width: float
    opacity: float
    feature_angle: float
    decimate: float
