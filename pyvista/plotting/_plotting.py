"""These are private methods we keep out of plotting.py to simplify the module."""

from __future__ import annotations

from collections.abc import Sequence
import itertools
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import overload

import numpy as np
import pyvista_validation as _validation

from pyvista._warn_external import warn_external
from pyvista.core.utilities.arrays import get_array
from pyvista.core.utilities.misc import assert_empty_kwargs

from ._property import _HAS_NATIVE_POINT_SHAPES
from .colors import Color
from .opts import InterpolationType
from .tools import opacity_transfer_function
from .utilities.algorithms import SmoothShadingAlgorithm

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from pyvista.core._typing_core import VectorLikeFloat
    from pyvista.core._typing_core import _Scalar
    from pyvista.core.dataobject import DataObject
    from pyvista.core.dataset import DataSet
    from pyvista.core.utilities.arrays import CellLiteral
    from pyvista.core.utilities.arrays import PointLiteral

    from ._typing import ColorLike
    from ._typing import ColormapOptions
    from ._typing import CullingOptions
    from ._typing import OpacityOptions
    from ._typing import ScalarBarArgs
    from ._typing import StyleOptions
    from .lookup_table import LookupTable
    from .opts import PointSpriteShape
    from .texture import Texture
    from .themes import Theme


@overload
def _validate_clim(
    clim: Any, *, allow_none: Literal[False], allow_descending: bool = ...
) -> tuple[float, float]: ...
@overload
def _validate_clim(
    clim: Any, *, allow_none: bool = ..., allow_descending: bool = ...
) -> tuple[float, float] | None: ...
def _validate_clim(
    clim: Any, *, allow_none: bool = True, allow_descending: bool = False
) -> tuple[float, float] | None:
    """Return a scalar range as a ``(min, max)`` tuple, or ``None`` if it sets no bounds."""
    if allow_none:
        if clim is None:
            return None
        if np.ndim(clim) == 1 and len(clim) == 2 and all(bound is None for bound in clim):
            return None
    if np.ndim(clim) == 0:
        value = _validation.validate_number(
            clim,
            must_be_finite=True,
            dtype_out=float,
            name='clim',
        )
        _validation.check_nonnegative(value, name='clim')
        return (-value, value)
    if allow_descending:
        low, high = _validation.validate_array(
            clim,
            must_have_shape=2,
            must_be_finite=True,
            dtype_out=float,
            name='clim',
        ).tolist()
        return (low, high)
    return _validation.validate_data_range(
        clim,
        must_be_finite=True,
        dtype_out=float,
        name='clim',
    )


def _resolve_scalars_field(
    scalars: NDArray[Any],
    mesh: DataSet,
    preference: PointLiteral | CellLiteral,
) -> PointLiteral | CellLiteral:
    """Decide whether raw NumPy ``scalars`` attach to points or cells.

    Matches by length. When both dimensions coincide (``n_points ==
    n_cells``), falls back to ``preference``.

    Parameters
    ----------
    scalars : numpy.ndarray
        Array whose first axis length determines the association.

    mesh : pyvista.DataSet
        Mesh to match against.

    preference : str
        ``'point'`` or ``'cell'``. Used to break ties when the array
        length matches both dimensions.

    Returns
    -------
    str
        Either ``'point'`` or ``'cell'``.

    Raises
    ------
    ValueError
        If the array length matches neither ``n_points`` nor
        ``n_cells``. Without this check the array would silently be
        dropped and fail cryptically downstream.

    """
    matches_points = scalars.shape[0] == mesh.n_points
    matches_cells = scalars.shape[0] == mesh.n_cells
    if matches_points and matches_cells:
        return preference
    if matches_points:
        return 'point'
    if matches_cells:
        return 'cell'
    msg = (
        f'Length of scalars array ({scalars.shape[0]}) must match either the '
        f'number of points ({mesh.n_points}) or cells ({mesh.n_cells}) in the mesh.'
    )
    raise ValueError(msg)


def reduce_component_scalars(
    scalars: NDArray[Any],
    scalars_name: str,
    component: int | None,
) -> tuple[NDArray[Any], str]:
    """Reduce a 2D scalar array to 1D by magnitude or component index.

    Produces the derived array and synthesized name (``{name}-normed`` for
    magnitude or ``{name}-{component}`` for a component pick) that
    :meth:`DataSetMapper.set_scalars` and smooth-shading pre-processing
    both rely on. Keeping this in one place prevents the two call sites
    from drifting on naming or bounds checks.

    Parameters
    ----------
    scalars : numpy.ndarray
        2D scalar array of shape ``(n, k)``.

    scalars_name : str
        Base name of the input array.

    component : int | None
        Component index to extract, or ``None`` for vector magnitude.

    Returns
    -------
    reduced : numpy.ndarray
        1D array of shape ``(n,)``.

    derived_name : str
        Synthesized name carrying the reduction semantics.

    Raises
    ------
    TypeError
        If ``component`` is neither ``None`` nor an integer.

    ValueError
        If ``component`` is outside ``[0, scalars.shape[1])``.

    """
    if component is None:
        return np.linalg.norm(scalars, axis=1), f'{scalars_name}-normed'
    try:
        component_index = operator.index(component)
    except TypeError:
        msg = 'component must be None or an integer.'
        raise TypeError(msg) from None
    if not 0 <= component_index < scalars.shape[1]:
        msg = (
            'component must be nonnegative and less than the '
            f'dimensionality of the scalars array: {scalars.shape[1]}'
        )
        raise ValueError(msg)
    return np.array(scalars[:, component_index]), f'{scalars_name}-{component_index}'


def _stamp_raw_numpy_scalars(  # noqa: PLR0917
    mesh: DataSet,
    scalars: NDArray[Any],
    scalars_name: str,
    preference: PointLiteral | CellLiteral,
) -> tuple[str, PointLiteral | CellLiteral]:
    """Attach a raw NumPy scalars array to ``mesh`` under a unique name.

    Called from :meth:`Plotter.add_mesh` when the user passes a raw
    NumPy array rather than a named array. Stamping the array on the
    mesh lets downstream pipeline stages (for example, smooth-shading surface
    extraction) carry it forward, and lets callers later mutate the
    array via ``mesh[name] = ...`` to drive re-renders.

    Parameters
    ----------
    mesh : pyvista.DataSet
        Mesh to mutate.

    scalars : numpy.ndarray
        Raw NumPy array whose first axis matches ``n_points`` or
        ``n_cells``.

    scalars_name : str
        Base name to use. A unique suffix is added if the name is
        already in use.

    preference : str
        Disambiguator when the array length matches both dimensions.

    Returns
    -------
    scalars_name : str
        The name actually used (possibly suffixed for uniqueness).

    preference : str
        The resolved field association, ``'point'`` or ``'cell'``.

    """
    scalars_name = _get_generated_scalars_name(mesh, scalars_name)
    preference = _resolve_scalars_field(scalars, mesh, preference)
    if preference == 'point':
        mesh.point_data.set_array(scalars, scalars_name, deep_copy=False)
    else:
        mesh.cell_data.set_array(scalars, scalars_name, deep_copy=False)
    return scalars_name, preference


def _reduce_multicomponent_scalars_on_mesh(  # noqa: PLR0917
    mesh: DataSet,
    scalars: NDArray[Any],
    scalars_name: str,
    component: int | None,
    preference: PointLiteral | CellLiteral,
) -> tuple[NDArray[Any], str, PointLiteral | CellLiteral]:
    """Reduce 2D scalars to 1D and stamp the derived array on ``mesh``.

    Smooth-shading pre-processing cannot defer this reduction to
    :meth:`DataSetMapper.set_scalars`: each ``SmoothShadingAlgorithm``
    ``RequestData`` ``ShallowCopy`` overwrites the mapper's cached
    dataset, wiping any derived array the mapper stamped there. Doing
    the reduction on the user's mesh *before* the pipeline runs means
    the derived array survives surface extraction via the normal data
    propagation path.

    Parameters
    ----------
    mesh : pyvista.DataSet
        Mesh to mutate.

    scalars : numpy.ndarray
        2D scalar array.

    scalars_name : str
        Base name for the derived array.

    component : int | None
        Component index or ``None`` for magnitude.

    preference : str
        Disambiguator when the array length matches both dimensions.

    Returns
    -------
    scalars : numpy.ndarray
        1D derived array.

    scalars_name : str
        Synthesized derived name (``{base}-normed`` or ``{base}-{i}``,
        possibly further suffixed for uniqueness).

    preference : str
        Resolved field association.

    """
    preference = _resolve_scalars_field(scalars, mesh, preference)
    # Reduce first so the derived suffix (``-normed`` or ``-<i>``) is
    # applied to the user-provided base name before any uniqueness check.
    # Otherwise ``vec`` -> ``vec-1`` (uniquify collision with existing
    # ``vec``) -> ``vec-1-1`` (reduction), which is ugly and surprising.
    scalars, scalars_name = reduce_component_scalars(scalars, scalars_name, component)
    scalars_name = _get_generated_scalars_name(mesh, scalars_name)
    if preference == 'point':
        mesh.point_data.set_array(scalars, scalars_name, deep_copy=False)
    else:
        mesh.cell_data.set_array(scalars, scalars_name, deep_copy=False)
    return scalars, scalars_name, preference


def _remap_scalars_through_topology_change(  # noqa: PLR0917
    mesh: DataSet,
    scalars: NDArray[Any],
    original_scalar_name: str | None,
    preference: PointLiteral | CellLiteral,
    input_n_points: int,
) -> NDArray[Any]:
    """Re-resolve ``scalars`` after smooth shading changes topology.

    Surface extraction and/or sharp-edge splitting may drop cells or
    duplicate vertices. This helper picks up the re-indexed values
    from the post-pipeline mesh so they line up with the data the
    mapper will consume.

    Parameters
    ----------
    mesh : pyvista.DataSet
        Post-pipeline mesh.

    scalars : numpy.ndarray
        Pre-pipeline scalars array.

    original_scalar_name : str | None
        If set, the array is resolved by name on ``mesh``. When
        ``None`` (raw NumPy + upstream ``vtkAlgorithm`` input), the
        ``vtkOriginalPointIds`` tracker is used to remap point-length
        scalars.

    preference : str
        Field association for name lookup.

    input_n_points : int
        Number of points in the pre-pipeline mesh, used to detect
        point-length scalars for tracker-based remap.

    Returns
    -------
    numpy.ndarray
        Scalars sized to the post-pipeline mesh. The input is returned
        unchanged if no remap is possible.

    """
    if original_scalar_name is not None:
        resolved = get_array(mesh, original_scalar_name, preference=preference, err=False)
        if resolved is not None:
            return resolved
        return scalars

    tracker_name = SmoothShadingAlgorithm.ORIGINAL_POINT_IDS_NAME
    if tracker_name in mesh.point_data and scalars.shape[0] == input_n_points:
        tracker = np.asarray(mesh.point_data[tracker_name])
        return np.asarray(scalars)[tracker]
    return scalars


def _get_generated_scalars_name(mesh: DataSet, base_name: str) -> str:
    """Return a unique generated scalars name for a mesh.

    Picks ``base_name`` if free on ``point_data``, ``cell_data``, and
    ``field_data``; otherwise appends a numeric suffix.
    """

    def _is_free(name: str) -> bool:
        return (
            name not in mesh.point_data
            and name not in mesh.cell_data
            and name not in mesh.field_data
        )

    if _is_free(base_name):
        return base_name
    return next(f'{base_name}-{i}' for i in itertools.count(1) if _is_free(f'{base_name}-{i}'))


def process_opacity(
    *,
    mesh: DataSet,
    opacity: float | OpacityOptions | str | VectorLikeFloat | None,
    preference: PointLiteral | CellLiteral,
    n_colors: int,
    scalars: NDArray[Any] | None,
    use_transparency: bool,
) -> tuple[bool, float | NDArray[Any] | None]:
    """Process opacity.

    This function accepts an opacity string or array and always
    returns an array that can be applied to a dataset for plotting.

    Parameters
    ----------
    mesh : pyvista.DataSet
        Dataset to process the opacity for.

    opacity : float | str | VectorLikeFloat | None
        Constant opacity, name of a predefined mapping such as
        ``'linear'``, ``'geom'``, ``'sigmoid'`` or ``'sigmoid_10'``,
        name of a cell or point data array, or an array of values.

    preference : str
        When ``mesh.n_points == mesh.n_cells``, this parameter
        sets how the scalars will be mapped to the mesh. If
        ``'point'``, causes the scalars will be associated with
        the mesh points. Can be either ``'point'`` or
        ``'cell'``.

    n_colors : int
        Number of colors to use when displaying the opacity.

    scalars : numpy.ndarray | None
        Dataset scalars. Used to check that a per-element opacity
        array has a matching length.

    use_transparency : bool
        Invert the opacity mappings and make the values correspond
        to transparency.

    Returns
    -------
    custom_opac : bool
        If using custom opacity.

    opacity : float | VectorLikeFloat | None
        Constant opacity, or an array containing the opacity.

    """
    custom_opac = False
    values: float | NDArray[Any] | None
    if isinstance(opacity, str):
        # Get array from mesh
        array = get_array(mesh, opacity, preference=preference)
        if array is None:
            # Or get opacity transfer function (e.g. "linear")
            values = opacity_transfer_function(opacity, n_colors)
        else:
            values = array
            if np.any(values > 1):
                warn_external('Opacity scalars contain values over 1')  # pragma: no cover
            if np.any(values < 0):
                warn_external('Opacity scalars contain values less than 0')  # pragma: no cover
            custom_opac = True
            if scalars is not None and scalars.shape[0] != values.shape[0]:
                msg = 'Opacity array and scalars array must have the same number of elements.'
                raise ValueError(msg)
    elif isinstance(opacity, (np.ndarray, Sequence)):
        values = np.asanyarray(opacity)
        if values.shape[0] in [mesh.n_cells, mesh.n_points]:
            # User could pass an array of opacities for every point/cell
            custom_opac = True
        else:
            values = opacity_transfer_function(values, n_colors)
    else:
        values = opacity

    if use_transparency and values is not None:
        if np.max(values) <= 1.0:
            values = 1 - values
        elif isinstance(values, np.ndarray):
            values = 255 - values

    return custom_opac, values


def _common_arg_parser(
    *,
    dataset: DataObject,
    theme: Theme,
    n_colors: int,
    scalar_bar_args: ScalarBarArgs | None,
    split_sharp_edges: bool | None,
    show_scalar_bar: bool | None,
    render_points_as_spheres: bool | None,
    point_shape: PointSpriteShape | str | None,
    smooth_shading: bool | None,
    pbr: bool | None,
    clim: float | VectorLikeFloat | None,
    cmap: ColormapOptions | LookupTable | None,
    culling: CullingOptions | None,
    name: str | None,
    nan_color: ColorLike | None,
    nan_opacity: float,
    texture: Texture | NDArray[_Scalar] | Literal[False] | None,
    rgb: bool | None,
    style: StyleOptions | None,
    remove_existing_actor: bool | None = None,
    **kwargs: Any,
) -> tuple[
    ScalarBarArgs,
    bool,
    bool,
    float,
    bool,
    PointSpriteShape | str | None,
    bool,
    float | VectorLikeFloat | None,
    ColormapOptions | LookupTable | None,
    CullingOptions | None,
    str,
    Color,
    Texture | NDArray[_Scalar] | None,
    bool | None,
    InterpolationType,
    bool,
    ColorLike,
    StyleOptions,
    float,
]:
    """Parse arguments in common between ``add_volume``, composite, and mesh."""
    # supported aliases
    clim = kwargs.pop('rng', clim)
    cmap = kwargs.pop('colormap', cmap)
    culling = kwargs.pop('backface_culling', culling)
    rgb = kwargs.pop('rgba', rgb)
    vertex_color = kwargs.pop('vertex_color', theme.edge_color)
    vertex_style = kwargs.pop('vertex_style', 'points')
    vertex_opacity = kwargs.pop('vertex_opacity', 1.0)

    if show_scalar_bar is None:
        # use theme unless plotting RGB
        _default = bool(theme.show_scalar_bar or scalar_bar_args)
        show_scalar_bar = False if rgb else _default
    # Avoid mutating input
    parsed_scalar_bar_args: ScalarBarArgs = (
        {'n_colors': n_colors} if scalar_bar_args is None else scalar_bar_args.copy()
    )

    # theme based parameters
    if split_sharp_edges is None:
        split_sharp_edges = theme.split_sharp_edges
    feature_angle = kwargs.pop('feature_angle', theme.sharp_edges_feature_angle)
    if render_points_as_spheres is None:
        if style == 'points_gaussian':
            render_points_as_spheres = False
        else:
            render_points_as_spheres = theme.render_points_as_spheres

    if point_shape is None:
        point_shape = theme.point_shape

    if point_shape is not None and render_points_as_spheres and not _HAS_NATIVE_POINT_SHAPES:
        warn_external(
            f'point_shape={point_shape!r} requires render_points_as_spheres=False. '
            'Disabling render_points_as_spheres.',
        )
        render_points_as_spheres = False

    if smooth_shading is None:
        smooth_shading = True if pbr else theme.smooth_shading

    if name is None:
        name = f'{type(dataset).__name__}({dataset.memory_address})'
        # Default to False when no name is provided
        if remove_existing_actor is None:  # pragma: no cover
            remove_existing_actor = False
    # Default to True when a name is provided (for backwards compatibility)
    elif remove_existing_actor is None:
        remove_existing_actor = True

    nan_color = Color(nan_color, opacity=nan_opacity, default_color=theme.nan_color)

    if texture is False:
        texture = None

    # allow directly specifying interpolation (potential future feature)
    if 'interpolation' in kwargs:
        interpolation = kwargs.pop('interpolation')  # pragma: no cover:
    elif pbr:
        interpolation = InterpolationType.PBR
    elif smooth_shading:
        interpolation = InterpolationType.PHONG
    else:
        interpolation = theme.lighting_params.interpolation

    if 'scalar' in kwargs:
        msg = '`scalar` is an invalid keyword argument. Perhaps you mean `scalars` with an s?'
        raise TypeError(msg)

    assert_empty_kwargs(**kwargs)
    return (
        parsed_scalar_bar_args,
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
    )
