"""An internal module for wrapping the use of mappers."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import cast
from typing import get_args
import weakref

import numpy as np
import pyvista_validation as _validation

import pyvista as pv
from pyvista import _vtk
from pyvista.core._typing_core import BoundsTuple
from pyvista.core._vtk_utilities import DisableVtkSnakeCase
from pyvista.core.formatting_html import _TextReprHTMLMixin
from pyvista.core.utilities.arrays import FieldAssociation
from pyvista.core.utilities.arrays import convert_array
from pyvista.core.utilities.arrays import convert_string_array
from pyvista.core.utilities.arrays import get_array_association
from pyvista.core.utilities.arrays import raise_not_matching
from pyvista.core.utilities.helpers import wrap
from pyvista.core.utilities.misc import _BoundsSizeMixin
from pyvista.core.utilities.misc import _NoNewAttrMixin
from pyvista.core.utilities.misc import abstract_class

from ._plotting import reduce_component_scalars
from .colors import Color
from .colors import get_cmap_safe
from .lookup_table import LookupTable
from .texture import _ColorModeOptions
from .tools import normalize
from .utilities.algorithms import ActiveScalarsAlgorithm
from .utilities.algorithms import set_algorithm_input

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from pyvista import DataSet
    from pyvista import pyvista_ndarray
    from pyvista.core._typing_core import VectorLikeFloat
    from pyvista.core._typing_core import _AnyArrayLike
    from pyvista.core._typing_core import _Real
    from pyvista.core.utilities.arrays import CellLiteral
    from pyvista.core.utilities.arrays import PointLiteral
    from pyvista.themes import Theme  # type: ignore[ty:import-not-found]

    from ._typing import ColorLike
    from ._typing import ColormapOptions
    from ._typing import ScalarBarArgs


# Most values labelled under a categorical scalar bar
_MAX_CATEGORY_LABELS = 10
# Largest table built when every category value gets its own entry
_MAX_CATEGORY_TABLE_SIZE = 65536
# Table size used when the category values are not evenly spaced
_CATEGORY_BAND_TABLE_SIZE = 4096
# Table entries per category, so a volume's transfer function resolves each band
_CATEGORY_ENTRIES_PER_VALUE = 8
# Units in the last place a data range may span and still count as constant
_NEAR_CONSTANT_ULPS = 4

_ScalarMapModeOptions = Literal['default', 'point', 'cell', 'point_field', 'cell_field', 'field']
_ResolveOptions = Literal['off', 'polygon_offset', 'shift_zbuffer']
_BlendModeOptions = Literal['composite', 'maximum', 'minimum', 'average', 'additive']
_BlendModeInputOptions = Literal[
    _BlendModeOptions,
    'comp',
    'max',
    'maximum_intensity',
    'min',
    'minimum_intensity',
    'avg',
    'average_intensity',
    'add',
    'sum',
]


def _category_step(values: NDArray[np.floating]) -> float | None:
    """Return the spacing between category values, or ``None`` if they are not evenly spaced."""
    if len(values) == 1:
        return 1.0
    gaps = np.diff(values)
    step = gaps.min()
    ratios = gaps / step
    evenly_spaced = np.allclose(ratios, np.round(ratios), rtol=0, atol=1e-6)
    if not evenly_spaced or (values[-1] - values[0]) / step + 1 > _MAX_CATEGORY_TABLE_SIZE:
        return None
    return step  # type: ignore[ty:invalid-explicit-return]


def _category_range(values: NDArray[np.floating]) -> tuple[float, float]:
    """Return a scalar range that centers every category value on a table entry."""
    step = _category_step(values)
    if step is None:
        step = np.diff(values).min()
    return float(values[0] - step / 2), float(values[-1] + step / 2)


def _default_scalar_range(
    low: float | np.number[Any] | np.bool_,
    high: float | np.number[Any] | np.bool_,
    dtype: np.dtype[Any],
    *,
    below_range_color: bool = False,
) -> tuple[float, float]:
    """Return the default scalar range of data spanning ``low`` to ``high``.

    Parameters
    ----------
    low : float
        Minimum of the data.

    high : float
        Maximum of the data.

    dtype : numpy.dtype
        Data type the data is stored in.

    below_range_color : bool, default: False
        Whether values below the range are drawn in a separate color.

    Returns
    -------
    tuple[float, float]
        ``(high, high)`` when ``dtype`` is floating, both bounds are finite,
        ``below_range_color`` is ``False`` and the bounds are at most
        ``_NEAR_CONSTANT_ULPS`` units in the last place apart. Otherwise
        ``(low, high)``.

    """
    low, high = float(low), float(high)
    if (
        not below_range_color
        and np.issubdtype(dtype, np.floating)
        and np.isfinite([low, high]).all()
    ):
        ulp = np.spacing(np.abs(np.array([low, high], dtype=dtype)).max())
        if high - low <= _NEAR_CONSTANT_ULPS * ulp:
            return high, high
    return low, high


def _validate_clim(clim: Any) -> tuple[float, float]:
    """Return a scalar range as a validated ``(min, max)`` tuple."""
    if np.ndim(clim) == 0:
        value = float(
            _validation.validate_number(
                clim, must_be_finite=True, must_be_nonnegative=True, name='clim'
            )
        )
        return (-value, value)
    return _validation.validate_data_range(clim, must_be_finite=True, dtype_out=float, name='clim')


def _clim_has_no_bounds(clim: float | VectorLikeFloat | None) -> bool:
    """Return whether a scalar range was given as a pair of ``None`` bounds."""
    if isinstance(clim, np.ndarray):
        clim = clim.tolist()
    return (
        isinstance(clim, (list, tuple)) and len(clim) == 2 and all(bound is None for bound in clim)
    )


def _apply_categories(
    lut: LookupTable, values: NDArray[np.floating], annotations: dict[float, str] | None
) -> list[float]:
    """Give each category value its own table color and return the values to label."""
    if len(lut.values) < len(values):
        msg = (
            f'The colormap has {len(lut.values)} colors but the scalars have '
            f'{len(values)} categories. Use a colormap with at least '
            f'{len(values)} colors.'
        )
        raise ValueError(msg)
    colors = lut.values[: len(values)].copy()
    nan_color = np.array(Color(lut.nan_color).int_rgba)
    low, high = lut.scalar_range
    step = _category_step(values)
    slots = None if step is None else round((high - low) / step)
    if slots is None or not 0 < slots <= _MAX_CATEGORY_TABLE_SIZE:
        step = None
        n_table = _CATEGORY_BAND_TABLE_SIZE
    else:
        n_table = slots * max(
            1, min(_CATEGORY_BAND_TABLE_SIZE // slots, _CATEGORY_ENTRIES_PER_VALUE)
        )
    centers = low + (np.arange(n_table) + 0.5) / n_table * (high - low)
    owner = np.searchsorted((values[:-1] + values[1:]) / 2, centers)
    table = colors[owner]
    if step is not None:
        # Only the band within half a step of a value keeps that value's color
        table[np.abs(centers - values[owner]) > step / 2] = nan_color
    lut.values = table

    annotated = {float(v): str(text) for v, text in annotations.items()} if annotations else {}
    lut.annotations = annotated
    stride = -(-len(values) // _MAX_CATEGORY_LABELS)
    return [float(v) for v in values[::stride] if float(v) not in annotated]


@abstract_class
class _BaseMapper(_NoNewAttrMixin, _BoundsSizeMixin, DisableVtkSnakeCase, _vtk.vtkAbstractMapper):
    """Base Mapper with methods common to other mappers.

    .. note::
        This class is a private internal implementation detail. It is documented
        solely so that its public members, which are inherited by public classes,
        are visible in the documentation.

    Parameters
    ----------
    theme : pyvista.plotting.themes.Theme, optional
        Plot-specific theme.

    **kwargs : dict, optional
        Supports ``interpolate_before_map``.

    """

    def __init__(self, theme: Theme | None = None, **kwargs) -> None:
        # snapshot the theme so later edits to the source theme do not reach this mapper
        self._theme = pv.themes.Theme._from_theme(pv.global_theme if theme is None else theme)
        self.lookup_table = LookupTable()

        self.interpolate_before_map = kwargs.get(
            'interpolate_before_map',
            self._theme.interpolate_before_map,
        )

    @property
    def bounds(self) -> BoundsTuple:  # numpydoc ignore=RT01
        """Return the bounds of this mapper.

        Examples
        --------
        >>> import pyvista as pv
        >>> mapper = pv.DataSetMapper(dataset=pv.Cube())
        >>> mapper.bounds
        BoundsTuple(x_min = -0.5,
                    x_max =  0.5,
                    y_min = -0.5,
                    y_max =  0.5,
                    z_min = -0.5,
                    z_max =  0.5)

        """
        if self.dataset is None:
            # The sentinel VTK leaves in an uninitialized bounding box.
            return BoundsTuple(1.0, -1.0, 1.0, -1.0, 1.0, -1.0)
        return BoundsTuple(*self.GetBounds())

    @property
    def center(self) -> tuple[float, float, float]:
        """Return the center of mapper.

        Returns
        -------
        tuple[float, float, float]
            Center of the active renderer.

        """
        if self.dataset is None:
            return (0.0, 0.0, 0.0)
        return self.GetCenter()

    def copy(self) -> _BaseMapper:
        """Create a copy of this mapper.

        Returns
        -------
        pyvista.DataSetMapper
            A copy of this dataset mapper.

        Examples
        --------
        >>> import pyvista as pv
        >>> mapper = pv.DataSetMapper(dataset=pv.Cube())
        >>> mapper_copy = mapper.copy()

        """
        new_mapper = type(self)(theme=self._theme)
        # even though this uses ShallowCopy, the new mapper no longer retains
        # any connection with the original
        new_mapper.ShallowCopy(self)
        if hasattr(self, 'dataset'):
            new_mapper.dataset = self.dataset
        return new_mapper

    @property
    def scalar_range(self) -> tuple[float, float]:  # numpydoc ignore=RT01
        """Return or set the scalar range.

        Examples
        --------
        Return the scalar range of a mapper.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(mesh, scalars=mesh.points[:, 2])
        >>> actor.mapper.scalar_range
        (-0.5, 0.5)
        >>> pl.close()

        Return the scalar range of a composite dataset. In this example it's
        set to its default value of ``(0.0, 1.0)``.

        >>> import pyvista as pv
        >>> dataset = pv.MultiBlock([pv.Cube(), pv.Sphere(center=(0, 0, 1))])
        >>> pl = pv.Plotter()
        >>> actor, mapper = pl.add_composite(dataset)
        >>> mapper.scalar_range
        (0.0, 1.0)
        >>> pl.close()

        """
        return self.GetScalarRange()

    @scalar_range.setter
    def scalar_range(self, clim: VectorLikeFloat) -> None:
        self.SetScalarRange(*clim)
        self.lookup_table.SetRange(*clim)  # type: ignore[ty:no-matching-overload]

    @property
    def lookup_table(self) -> LookupTable:  # numpydoc ignore=RT01
        """Return or set the lookup table.

        Examples
        --------
        Return the lookup table of a dataset mapper.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(mesh, scalars=mesh.points[:, 2], cmap='bwr')
        >>> actor.mapper.lookup_table
        LookupTable (...)
          Table Range:                (-0.5, 0.5)
          N Values:                   256
          Above Range Color:          None
          Below Range Color:          None
          NAN Color:                  Color(name='dark_gray', hex='#a9a9a9ff', opacity=255)
          Log Scale:                  False
          Color Map:                  "bwr"

        Return the lookup table of a composite dataset mapper.

        >>> import pyvista as pv
        >>> dataset = pv.MultiBlock([pv.Cube(), pv.Sphere(center=(0, 0, 1))])
        >>> pl = pv.Plotter()
        >>> actor, mapper = pl.add_composite(dataset)
        >>> mapper.lookup_table  # doctest:+SKIP
        <vtkmodules.vtkCommonCore.vtkLookupTable(...) at ...>

        """
        return self.GetLookupTable()

    @lookup_table.setter
    def lookup_table(self, table: LookupTable) -> None:
        self.SetLookupTable(table)

    @property
    def color_mode(self) -> _ColorModeOptions:  # numpydoc ignore=RT01
        """Return or set the color mode.

        Either ``'direct'``, or ``'map'``.

        * ``'direct'`` - All integer types are treated as colors with values in
          the range 0-255 and floating types are treated as colors with values
          in the range 0.0-1.0
        * ``'map'`` - All scalar data will be mapped through the lookup table.

        """
        mode = self.GetColorModeAsString().lower()
        if mode == 'mapscalars':
            return 'map'
        return 'direct'

    @color_mode.setter
    def color_mode(self, value: _ColorModeOptions) -> None:
        _validation.check_contains(
            list(get_args(_ColorModeOptions)), must_contain=value, name='Color mode'
        )
        if value == 'direct':
            self.SetColorModeToDirectScalars()
        else:
            self.SetColorModeToMapScalars()

    @property
    def interpolate_before_map(self) -> bool | None:  # numpydoc ignore=RT01
        """Return or set the interpolation of scalars before mapping.

        Enabling makes for a smoother scalars display. When ``False``,
        OpenGL will interpolate the mapped colors which can result in
        showing colors that are not present in the color map.

        Examples
        --------
        Disable interpolation before mapping.

        >>> import pyvista as pv
        >>> dataset = pv.MultiBlock([pv.Cube(), pv.Sphere(center=(0, 0, 1))])
        >>> dataset[0].point_data['data'] = dataset[0].points[:, 2]
        >>> dataset[1].point_data['data'] = dataset[1].points[:, 2]
        >>> pl = pv.Plotter()
        >>> actor, mapper = pl.add_composite(
        ...     dataset,
        ...     show_scalar_bar=False,
        ...     n_colors=3,
        ...     cmap='bwr',
        ... )
        >>> mapper.interpolate_before_map = False
        >>> pl.show()

        Enable interpolation before mapping.

        >>> pl = pv.Plotter()
        >>> actor, mapper = pl.add_composite(
        ...     dataset,
        ...     show_scalar_bar=False,
        ...     n_colors=3,
        ...     cmap='bwr',
        ... )
        >>> mapper.interpolate_before_map = True
        >>> pl.show()

        See :ref:`interpolate_before_map_example` for additional
        explanation regarding this attribute.

        """
        return bool(self.GetInterpolateScalarsBeforeMapping())

    @interpolate_before_map.setter
    def interpolate_before_map(self, value: bool) -> None:
        self.SetInterpolateScalarsBeforeMapping(value)

    @property
    def array_name(self) -> str:  # numpydoc ignore=RT01
        """Return or set the array name or number and component to color by.

        Examples
        --------
        Show the name of the active scalars in the mapper.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> mesh['my_scalars'] = mesh.points[:, 2]
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(mesh, scalars='my_scalars')
        >>> actor.mapper.array_name
        'my_scalars'
        >>> pl.close()

        """
        return self.GetArrayName()

    @array_name.setter
    def array_name(self, name: str) -> None:
        self.SetArrayName(name)

    @property
    def scalar_map_mode(self) -> _ScalarMapModeOptions:  # numpydoc ignore=RT01
        """Return or set the scalar map mode.

        Examples
        --------
        Show that the scalar map mode is set to ``'point'`` when setting the
        active scalars to point data.

        >>> import pyvista as pv
        >>> dataset = pv.MultiBlock([pv.Cube(), pv.Sphere(center=(0, 0, 1))])
        >>> dataset[0].point_data['data'] = dataset[0].points[:, 2]
        >>> dataset[1].point_data['data'] = dataset[1].points[:, 2]
        >>> pl = pv.Plotter()
        >>> actor, mapper = pl.add_composite(
        ...     dataset, scalars='data', show_scalar_bar=False
        ... )
        >>> mapper.scalar_map_mode
        'point'
        >>> pl.close()

        """
        # map vtk strings to more sensible strings
        vtk_to_pv: dict[str, _ScalarMapModeOptions] = {
            'Default': 'default',
            'UsePointData': 'point',
            'UseCellData': 'cell',
            'UsePointFieldData': 'point_field',
            'UseCellFieldData': 'cell_field',
            'UseFieldData': 'field',
        }
        return vtk_to_pv[self.GetScalarModeAsString()]

    @scalar_map_mode.setter
    def scalar_map_mode(self, scalar_mode: str | FieldAssociation) -> None:
        if isinstance(scalar_mode, FieldAssociation):
            scalar_mode = scalar_mode.name
        scalar_mode = scalar_mode.lower()
        _validation.check_contains(
            list(get_args(_ScalarMapModeOptions)),
            must_contain=scalar_mode,
            name='scalar_map_mode',
        )
        if scalar_mode == 'default':
            self.SetScalarModeToDefault()
        elif scalar_mode == 'point':
            self.SetScalarModeToUsePointData()
        elif scalar_mode == 'cell':
            self.SetScalarModeToUseCellData()
        elif scalar_mode == 'point_field':
            self.SetScalarModeToUsePointFieldData()
        elif scalar_mode == 'cell_field':
            self.SetScalarModeToUseCellFieldData()
        else:
            self.SetScalarModeToUseFieldData()

    @property
    def scalar_visibility(self) -> bool:  # numpydoc ignore=RT01
        """Return or set the scalar visibility.

        Examples
        --------
        Show that scalar visibility is ``False``.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(mesh)
        >>> actor.mapper.scalar_visibility
        False
        >>> pl.close()

        Show that scalar visibility is ``True``.

        >>> import pyvista as pv
        >>> dataset = pv.MultiBlock([pv.Cube(), pv.Sphere(center=(0, 0, 1))])
        >>> dataset[0].point_data['data'] = dataset[0].points[:, 2]
        >>> dataset[1].point_data['data'] = dataset[1].points[:, 2]
        >>> pl = pv.Plotter()
        >>> actor, mapper = pl.add_composite(dataset, scalars='data')
        >>> mapper.scalar_visibility
        True
        >>> pl.close()

        """
        return bool(self.GetScalarVisibility())

    @scalar_visibility.setter
    def scalar_visibility(self, value: bool) -> None:
        self.SetScalarVisibility(value)

    @property
    def static(self) -> bool:  # numpydoc ignore=RT01
        """Return or set whether the mapper treats its input as static.

        A static mapper skips checking its input pipeline for updates when
        rendering.

        .. versionadded:: 0.49

        """
        return bool(self.GetStatic())

    @static.setter
    def static(self, value: bool) -> None:
        self.SetStatic(value)

    def update(self) -> None:
        """Update this mapper."""
        self.Update()


class _BaseDataSetMapper(_TextReprHTMLMixin, _BaseMapper):
    """Base wrapper for :vtk:`vtkDataSetMapper`.

    .. note::
        This class is a private internal implementation detail. It is documented
        solely so that its public members, which are inherited by public classes,
        are visible in the documentation.

    Parameters
    ----------
    dataset : pyvista.DataSet, optional
        Dataset to assign to this mapper.

    theme : pyvista.plotting.themes.Theme, optional
        Plot-specific theme.

    Notes
    -----
    Auto scalar-range state machine. The private attribute
    ``_use_default_scalar_range`` tracks whether the scalar range is
    still derived from the mapped array (``True``) or has been pinned by
    the caller (``False``). It starts ``True``. Setting ``scalar_range``
    directly, or calling :meth:`set_scalars` with an explicit ``clim``,
    flips it to ``False`` via ``_set_scalar_range``. Activating direct colors
    (:meth:`as_rgba`, an opacity array, ``rgb``) pins it too, since those arrays
    hold colors, not data. While ``True``,
    the range auto-refreshes from the mapped array in
    ``_maybe_set_default_scalar_range``, which is called from
    :meth:`set_active_scalars` and the ``dataset`` setter. Once
    ``False``, auto-refresh is suppressed so user-supplied ``clim``
    values are preserved.

    """

    _cmap = None

    def __init__(
        self,
        dataset: DataSet | None = None,
        theme: Theme | None = None,
    ) -> None:
        """Initialize this class."""
        super().__init__(theme=theme)
        self._use_default_scalar_range = True
        # _BaseMapper creates a bare LookupTable() which does not honor the
        # theme cmap. Apply it here so auto-range paths (set_active_scalars
        # -> _maybe_set_default_scalar_range) see the theme colors before
        # any set_scalars call.
        self.lookup_table.apply_cmap(self._theme.cmap, self.lookup_table.n_values)
        self._input_dataset_ref: weakref.ref[DataSet] | None = None
        if dataset is not None:
            self.dataset = dataset

    @property
    def _active_scalars_algo(self) -> ActiveScalarsAlgorithm | None:
        """Return the spliced active-scalars algorithm, if any.

        Derived from the mapper's VTK input connection rather than stored on
        the instance: a ``__dict__`` reference would close an uncollectable
        Python<->C++ cycle whenever the mapper's Python wrapper dies before
        its C++ object. VTK's "ghost" mechanism then keeps the old
        ``__dict__`` (and thus the algorithm's Python object) alive as long
        as the mapper's C++ object lives, while the algorithm's pipeline
        consumer references keep that C++ object alive -- and neither
        Python's nor VTK's garbage collector can traverse the full loop.

        A ``weakref`` (like ``_input_dataset_ref``) is not an option: this
        dict entry was the *only* strong Python reference to the algorithm
        (``vtkPythonAlgorithm`` does not keep its Python half alive), so a
        weak one would die as soon as ``set_active_scalars`` returned even
        though the C++ algorithm stays spliced in the pipeline. Deriving
        from the pipeline instead re-wraps on demand; VTK's ghost dict
        restores the wrapper's class and state on resurrection.
        """
        conn = cast('_vtk.vtkAlgorithmOutput | None', self.GetInputConnection(0, 0))
        producer = conn.GetProducer() if conn is not None else None
        return producer if isinstance(producer, ActiveScalarsAlgorithm) else None

    @property
    def dataset(self) -> DataSet | None:  # numpydoc ignore=RT01
        """Return or set the dataset assigned to this mapper."""
        if self._input_dataset is not None:
            return self._input_dataset
        # Fall back to the VTK pipeline input when the mapper was wired up
        # with a vtkAlgorithm rather than a direct DataSet assignment.
        return cast('DataSet | None', wrap(_mapper_get_data_set_input(self)))

    @dataset.setter
    def dataset(
        self,
        obj: DataSet | _vtk.vtkAlgorithm | _vtk.vtkAlgorithmOutput,
    ) -> None:
        if isinstance(obj, (_vtk.vtkAlgorithm, _vtk.vtkAlgorithmOutput)):
            self._input_dataset = None
        else:
            self._input_dataset = obj
        if self._active_scalars_algo is not None:
            # Reconnect pipeline: new input -> algo -> mapper
            set_algorithm_input(self._active_scalars_algo, obj)
            set_algorithm_input(self, self._active_scalars_algo)
        else:
            set_algorithm_input(self, obj)
        # Static mappers skip input-pipeline updates during rendering. An
        # explicit input replacement must therefore update the newly connected
        # pipeline once before rendering resumes.
        if self.static:
            self.update()
        self._maybe_set_default_scalar_range()

    @property
    def scalar_range(self) -> tuple[float, float]:  # numpydoc ignore=RT01
        """Return or set the scalar range."""
        return self.GetScalarRange()

    @scalar_range.setter
    def scalar_range(self, clim: VectorLikeFloat) -> None:
        self._set_scalar_range(clim, use_default=False)

    # Avoid ref cycles by using weakref
    @property
    def _input_dataset(self) -> DataSet | None:
        return None if self._input_dataset_ref is None else self._input_dataset_ref()

    @_input_dataset.setter
    def _input_dataset(self, dataset: DataSet | None) -> None:
        self._input_dataset_ref = None if dataset is None else weakref.ref(dataset)

    @property
    def array_name(self) -> str:  # numpydoc ignore=RT01
        """Return or set the array name or number and component to color by.

        Setter behavior depends on whether the array can be resolved on
        an upstream dataset without running the pipeline:

        * If ``_scalar_source_dataset`` exposes an array with the
          given name, route through ``set_active_scalars`` so a
          spliced ``ActiveScalarsAlgorithm`` activates the array on
          each ``RequestData`` (and ``_maybe_set_default_scalar_range``
          picks a default ``clim``).
        * Otherwise fall back to the raw VTK ``SetArrayName``. This path
          is hit when the mapper is wired to a pipeline whose output
          topology/arrays only materialize after ``Update()``, for
          example a ``SmoothShadingAlgorithm`` producing post-surface
          scalars. In that case an existing active-scalars algorithm
          (if any) is updated in place; otherwise name resolution
          happens on the first render.
        """
        return self.GetArrayName()

    @array_name.setter
    def array_name(self, name: str) -> None:
        dataset = self._scalar_source_dataset
        if dataset is not None:
            if self.scalar_map_mode == 'cell':
                association = get_array_association(dataset, name, preference='cell')
            else:
                association = get_array_association(dataset, name, preference='point')
            if association == FieldAssociation.POINT:
                self.set_active_scalars(name, preference='point')
                return
            if association == FieldAssociation.CELL:
                self.set_active_scalars(name, preference='cell')
                return

        self.SetArrayName(name)
        if self._active_scalars_algo is not None:
            # The algorithm's setter calls Modified() on change, so the
            # next render re-runs the pipeline against the new array.
            self._active_scalars_algo.scalars_name = name

    @property
    def _scalar_source_dataset(self) -> DataSet | None:
        """Return a dataset suitable for resolving mapped scalar arrays.

        Used by ``array_name`` and ``set_active_scalars`` to find an array
        by name without forcing a pipeline update. Walks at most one stage
        upstream: if the mapper's cached dataset is empty, peek at the
        direct producer's port-0 input. For longer pipelines (e.g.
        ``source -> callback -> active_scalars -> mapper``) this returns
        the last stage's input, not the original source. That is enough
        to resolve array names because each stage's ``RequestData``
        forwards arrays via ``ShallowCopy``.
        """
        dataset = self.dataset
        if dataset is not None and dataset.n_arrays > 0:
            return dataset

        input_connection = cast('_vtk.vtkAlgorithmOutput | None', self.GetInputConnection(0, 0))
        if input_connection is not None:
            input_algorithm = input_connection.GetProducer()
            if input_algorithm.GetNumberOfInputPorts() == 0:
                return dataset
            source = input_algorithm.GetInputDataObject(0, 0)
            if isinstance(source, _vtk.vtkDataSet):
                return wrap(source)

        return dataset

    @property
    def _mapped_scalars(self) -> pyvista_ndarray | None:
        """Return the scalars this mapper is configured to display.

        When an :class:`ActiveScalarsAlgorithm` is managing the active
        scalars, the dataset's own ``active_scalars`` may point to a
        different array. This property always returns the correct array.
        """
        if self.dataset is None:
            return None
        if self._active_scalars_algo is not None:
            name = self._active_scalars_algo.scalars_name
            if self._active_scalars_algo.preference == 'cell':
                return self.dataset.cell_data[name]
            return self.dataset.point_data[name]
        return self.dataset.active_scalars

    def _maybe_set_default_scalar_range(self, dataset: DataSet | None = None) -> None:
        """Set the scalar range from mapped scalars while defaults are active."""
        if not self._use_default_scalar_range:
            return

        try:
            scalars = self._mapped_scalars
        except KeyError:
            scalars = None
        if scalars is None and self._active_scalars_algo is not None:
            dataset = dataset or self._scalar_source_dataset
            if dataset is None:
                return
            name = self._active_scalars_algo.scalars_name
            if self._active_scalars_algo.preference == 'cell' and name in dataset.cell_data:
                scalars = dataset.cell_data[name]
            elif self._active_scalars_algo.preference == 'point' and name in dataset.point_data:
                scalars = dataset.point_data[name]
        if scalars is None:
            return

        array = np.asarray(scalars)
        if array.size == 0:
            return
        if np.issubdtype(array.dtype, np.complexfloating):
            array = array.real
        if array.dtype == np.bool_:
            clim = (0.0, 1.0)
        elif np.issubdtype(array.dtype, np.number):
            if np.isnan(array).all():
                return
            clim = _default_scalar_range(
                np.nanmin(array),
                np.nanmax(array),
                array.dtype,
                below_range_color=self.lookup_table.below_range_color is not None,
            )
        else:
            return

        self._set_scalar_range(clim, use_default=True)

    def _set_scalar_range(self, clim: VectorLikeFloat, *, use_default: bool) -> None:
        """Set the scalar range and track whether it is user-defined."""
        scalar_range = (float(clim[0]), float(clim[1]))
        self.SetScalarRange(*scalar_range)
        self.lookup_table.scalar_range = scalar_range
        self._use_default_scalar_range = use_default

    def as_rgba(self) -> None:
        """Convert the active scalars to RGBA.

        This method is used to convert the active scalars to a fixed RGBA array
        and is used for certain mappers that do not support the "map" color
        mode.

        """
        if self.color_mode == 'direct':
            return

        if self.dataset is not None:
            scalars = self._mapped_scalars
            if scalars is None:
                # Nothing is mapped, so there is no RGBA array to build
                return
            self.dataset.point_data.pop('__rgba__', None)
            self.dataset.cell_data.pop('__rgba__', None)
            self._configure_scalars_mode(
                scalars=self.lookup_table(scalars),
                scalars_name='__rgba__',
                preference=self.scalar_map_mode,
                direct_scalars_color_mode=True,
            )

    def set_active_scalars(
        self,
        name: str,
        preference: PointLiteral | CellLiteral = 'point',
    ) -> None:
        """Set the active scalars for this mapper without mutating its dataset.

        Inserts an :class:`ActiveScalarsAlgorithm` between the mapper's
        current input and the mapper itself. The algorithm sets the active
        scalars on a shallow copy of the input data, so the original
        dataset is never mutated and the same dataset can be shared across
        multiple mappers with different active scalars.

        If an algorithm is already in place, it is updated in place.

        Parameters
        ----------
        name : str
            Name of the scalars array to set as active.

        preference : str, default: 'point'
            Either ``'point'`` or ``'cell'``.

        See Also
        --------
        clear_active_scalars
        set_scalars

        """
        source_dataset = self._scalar_source_dataset
        algo = self._active_scalars_algo
        if algo is None:
            algo = ActiveScalarsAlgorithm(name=name, preference=preference)
            # Splice the algo between the mapper and its current input.
            # Prefer the existing pipeline connection so upstream
            # modifications propagate on re-render. If no connection exists
            # yet (for example on a freshly copied mapper), fall back to the
            # cached dataset input instead of wiring a null VTK connection.
            input_conn = cast('_vtk.vtkAlgorithmOutput | None', self.GetInputConnection(0, 0))
            if input_conn is not None:
                algo.SetInputConnection(0, input_conn)
            elif self._input_dataset is not None:
                set_algorithm_input(algo, self._input_dataset)
            # The pipeline connection is the only reference kept: see
            # _active_scalars_algo for why it must not land in __dict__.
            self.SetInputConnection(0, algo.GetOutputPort())
        else:
            algo.scalars_name = name
            algo.preference = preference
        # Also point the mapper at the array directly. SetInputConnection
        # above clears the VTK-level array name, so this must come last.
        self.SetArrayName(name)
        self.scalar_map_mode = preference
        self._maybe_set_default_scalar_range(source_dataset)

    def clear_active_scalars(self) -> None:
        """Detach the active scalars algorithm, if any.

        Reconnects the mapper directly to its original input. This is the
        inverse of :meth:`set_active_scalars` and is typically used when
        switching back to solid-color rendering.

        See Also
        --------
        set_active_scalars

        """
        algo = self._active_scalars_algo
        if algo is None:
            return
        if self._input_dataset is not None:
            set_algorithm_input(self, self._input_dataset)
        else:
            in_conn = algo.GetInputConnection(0, 0)
            if in_conn is not None:
                self.SetInputConnection(0, in_conn)

    def copy(self) -> _BaseMapper:
        """Create a copy of this mapper.

        Reproduces the active-scalars pipeline so the copy maps the same
        array as the original while remaining independent of it.

        Returns
        -------
        pyvista.DataSetMapper
            A copy of this dataset mapper with its own active-scalars
            pipeline.

        """
        new_mapper = cast('_BaseDataSetMapper', super().copy())
        new_mapper._input_dataset = self._input_dataset
        if self._active_scalars_algo is not None:
            new_mapper.set_active_scalars(
                self._active_scalars_algo.scalars_name,
                self._active_scalars_algo.preference,
            )
        new_mapper._set_scalar_range(self.scalar_range, use_default=self._use_default_scalar_range)
        return new_mapper

    def _configure_scalars_mode(
        self,
        *,
        scalars: NDArray[Any],
        scalars_name: str,
        preference: PointLiteral | CellLiteral | str,
        direct_scalars_color_mode: bool,
        overwrite: bool = False,
    ) -> None:
        """Configure scalar mode.

        Parameters
        ----------
        scalars : numpy.ndarray
            Array of scalars to assign to the mapper.

        scalars_name : str
            If the name of this array exists, scalars is ignored. Otherwise,
            the scalars will be added to the existing dataset and this
            parameter is the name to assign the scalars.

        preference : str
            Either ``'point'`` or ``'cell'``.

        direct_scalars_color_mode : bool
            When ``True``, scalars are treated as RGB colors. When
            ``False``, scalars are mapped to the color table.

        overwrite : bool, default: False
            Replace an existing array named ``scalars_name`` with ``scalars``.

        """
        scalar_range = self.scalar_range
        dataset = self.dataset
        if dataset is not None:
            if scalars.shape[0] == dataset.n_points and scalars.shape[0] == dataset.n_cells:
                use_points = preference == 'point'
                use_cells = not use_points
            else:
                use_points = scalars.shape[0] == dataset.n_points
                use_cells = scalars.shape[0] == dataset.n_cells

            # Set active scalars via an internal algorithm rather than mutating
            # the dataset directly.  This allows multiple mappers to share the
            # same dataset while each independently controlling which array is
            # active (see https://github.com/pyvista/pyvista/issues/542).
            if use_points:
                if (
                    overwrite
                    or scalars_name not in dataset.point_data
                    or scalars_name == pv.DEFAULT_SCALARS_NAME
                ):
                    dataset.point_data.set_array(scalars, scalars_name, deep_copy=False)
                self.set_active_scalars(scalars_name, 'point')
                self.scalar_map_mode = 'point'
            elif use_cells:
                if (
                    overwrite
                    or scalars_name not in dataset.cell_data
                    or scalars_name == pv.DEFAULT_SCALARS_NAME
                ):
                    dataset.cell_data.set_array(scalars, scalars_name, deep_copy=False)
                self.set_active_scalars(scalars_name, 'cell')
                self.scalar_map_mode = 'cell'
            else:
                raise_not_matching(scalars, dataset)

            self.color_mode = 'direct' if direct_scalars_color_mode else 'map'
            if direct_scalars_color_mode:
                # A direct color array holds colors, so keep the range of the data
                self._set_scalar_range(scalar_range, use_default=False)

    def set_scalars(
        self,
        scalars: _AnyArrayLike,
        scalars_name: str,
        *,
        n_colors: int = 256,
        scalar_bar_args: ScalarBarArgs | None = None,
        rgb: bool | None = None,
        component: int | None = None,
        preference: PointLiteral | CellLiteral = 'point',
        custom_opac: bool = False,
        annotations: dict[float, str] | None = None,
        log_scale: bool = False,
        nan_color: ColorLike | None = None,
        above_color: ColorLike | None = None,
        below_color: ColorLike | None = None,
        cmap: ColormapOptions | LookupTable | None = None,
        flip_scalars: bool = False,
        opacity: NDArray[_Real] | None = None,
        categories: bool | int = False,
        clim: float | VectorLikeFloat | None = None,
    ) -> None:
        """Set the scalars on this mapper.

        Parameters
        ----------
        scalars : numpy.ndarray
            Array of scalars to assign to the mapper.

        scalars_name : str
            If the name of this array exists, scalars is ignored. Otherwise,
            the scalars will be added to the existing dataset and this
            parameter is the name to assign the scalars.

        n_colors : int, default: 256
            Number of colors to use when displaying scalars.

        scalar_bar_args : dict, optional
            Dictionary of keyword arguments to pass when adding the
            scalar bar to the scene. For options, see
            :func:`pyvista.Plotter.add_scalar_bar`.

        rgb : bool, default: False
            If an 2 dimensional array is passed as the scalars, plot
            those values as RGB(A) colors. ``rgba`` is also an
            accepted alias for this. Opacity (the A) is optional. If
            a scalars array ending with ``"_rgba"`` is passed, the default
            becomes ``True``. This can be overridden by setting this
            parameter to ``False``.

        component : int, optional
            Set component of vector valued scalars to plot. Must be
            nonnegative, if supplied. If ``None``, the magnitude of
            the vector is plotted.

        preference : str, default: 'Point'
            When ``dataset.n_points == dataset.n_cells`` and setting scalars,
            this parameter sets how the scalars will be mapped to the mesh.
            Can be either ``'point'`` or ``'cell'``.

        custom_opac : bool, default: False
            Use custom opacity.

        annotations : dict, optional
            Pass a dictionary of annotations. Keys are the float
            values in the scalars range to annotate on the scalar bar
            and the values are the string annotations.

        log_scale : bool, default: False
            Use log scale when mapping data to colors. Scalars less
            than zero are mapped to the smallest representable
            positive float.

        nan_color : ColorLike, optional
            The color to use for all ``NaN`` values in the plotted
            scalar array.

        above_color : ColorLike, optional
            Solid color for values below the scalars range
            (``clim``). This will automatically set the scalar bar
            ``above_label`` to ``'above'``.

        below_color : ColorLike, optional
            Solid color for values below the scalars range
            (``clim``). This will automatically set the scalar bar
            ``below_label`` to ``'below'``.

        cmap : str | list | pyvista.LookupTable
            Name of the Matplotlib colormap to use when mapping the
            ``scalars``. See available Matplotlib colormaps. Only applicable
            for when displaying ``scalars``.
            ``colormap`` is also an accepted alias for this. If
            ``colorcet`` or ``cmocean`` are installed, their colormaps can be
            specified by name.

            You can also specify a list of colors to override an existing
            colormap with a custom one. For example, to create a three color
            colormap you might specify ``['green', 'red', 'blue']``.

            This parameter also accepts a :class:`pyvista.LookupTable`. If this
            is set, all parameters controlling the color map like ``n_colors``
            will be ignored.

        flip_scalars : bool, default: False
            Flip direction of ``cmap``. Most colormaps allow ``*_r`` suffix to do
            this as well.

        opacity : numpy.ndarray, optional
            Opacity mapping for the scalars array. With ``custom_opac`` this is
            one value per point or cell. Otherwise it is applied to the lookup
            table and is either ``n_colors`` in length or shorter.

        categories : bool | int, default: False
            If ``True``, each unique value in the scalar array gets its own
            color and is labelled on the scalar bar, and values between them
            take the NaN color. An integer is used as the ``n_colors``
            argument instead.

            .. versionchanged:: 0.50
                ``True`` gives every unique value its own color instead of
                spreading the colormap evenly over the scalar range.

        clim : VectorLikeFloat | float, optional
            Color bar range for scalars. Defaults to minimum and
            maximum of scalars array, or ``(max, max)`` when they differ only
            by floating-point rounding and ``below_color`` is not set.
            Example: ``(-1, 2)``. A single value ``c`` is the range ``(-c, c)``.

        """
        if _clim_has_no_bounds(clim):
            clim = None
        elif clim is not None:
            clim = _validate_clim(clim)

        if scalar_bar_args is None:
            scalar_bar_args = {'n_colors': n_colors}

        if not isinstance(scalars, np.ndarray):
            scalars = np.asarray(scalars)

        # An array derived here is renamed, and replaces any stale copy of that name
        original_scalars_name = scalars_name
        if custom_opac:
            scalars_name = '__custom_rgba'

        digitized = False
        if not np.issubdtype(scalars.dtype, np.number) and not isinstance(
            cmap,
            pv.LookupTable,
        ):
            digitized = True
            # we can rapidly handle bools
            if scalars.dtype == np.bool_:
                cats = np.array([b'False', b'True'], dtype='|S5')
                values = np.array([0, 1])
                clim = [-0.5, 1.5]
            else:
                # If str array, digitize and annotate
                cats, scalars = np.unique(scalars.astype('|S'), return_inverse=True)
                values = np.unique(scalars)
                clim = [np.min(values) - 0.5, np.max(values) + 0.5]
                scalars_name = f'{scalars_name}-digitized'

            n_colors = len(cats)
            scalar_bar_args.setdefault('n_labels', 0)

            self.lookup_table.SetAnnotations(convert_array(values), convert_string_array(cats))

        # Use only the real component if an array is complex
        if np.issubdtype(scalars.dtype, np.complexfloating):
            scalars = scalars.astype(float)
            scalars_name = f'{scalars_name}-real'

        if scalars.ndim != 1:
            if rgb:
                pass
            elif scalars.ndim == 2 and (
                scalars.shape[0] == self.dataset.n_points  # type: ignore[union-attr, ty:missing-union-attribute]
                or scalars.shape[0] == self.dataset.n_cells  # type: ignore[union-attr, ty:missing-union-attribute]
            ):
                scalars, scalars_name = reduce_component_scalars(scalars, scalars_name, component)
            else:
                scalars = scalars.ravel()

        if scalars.dtype == np.bool_:
            scalars = scalars.astype(np.float64)

        category_values = None
        if (
            categories is True
            and not digitized
            and not rgb
            and not isinstance(cmap, pv.LookupTable)
        ):
            category_values = np.unique(scalars[~np.isnan(scalars)]).astype(float)
            if category_values.size:
                n_colors = len(category_values)
                if clim is None:
                    clim = _category_range(category_values)
            else:
                category_values = None

        # Set scalars range
        use_default_scalar_range = clim is None
        if clim is None:
            # Collapse rounding noise to one value unless a below-range color is shown
            scalar_range = _default_scalar_range(
                np.nanmin(scalars),
                np.nanmax(scalars),
                scalars.dtype,
                below_range_color=bool(below_color)
                or self.lookup_table.below_range_color is not None,
            )
        else:
            scalar_range = (float(clim[0]), float(clim[1]))

        if log_scale and scalar_range[0] <= 0:
            scalar_range = (sys.float_info.min, scalar_range[1])

        if np.any(scalar_range) and not rgb:
            self._set_scalar_range(scalar_range, use_default=use_default_scalar_range)

        if isinstance(cmap, pv.LookupTable):
            self.lookup_table = cmap
            self._set_scalar_range(self.lookup_table.scalar_range, use_default=False)
        else:
            self.lookup_table.scalar_range = self.scalar_range
            # Set default map
            if cmap is None:
                cmap = pv.global_theme.cmap if self._theme is None else self._theme.cmap

            # have to add the attribute to pass it onward to some classes
            if isinstance(cmap, str):
                self._cmap = cmap
            if categories and categories is not True and isinstance(categories, int):
                n_colors = categories

            self.lookup_table.apply_cmap(cmap, n_colors)

            # Set opactities
            if isinstance(opacity, np.ndarray) and not custom_opac:
                self.lookup_table.apply_opacity(opacity)

            if flip_scalars:
                self.lookup_table.values[:] = self.lookup_table.values[::-1]

            if custom_opac:
                if opacity is None:
                    msg = 'Custom opacity requires an opacity array.'
                    raise ValueError(msg)
                # need to round the colors here since we're
                # directly displaying the colors
                if scalar_range[0] != scalar_range[1]:
                    hue = normalize(scalars, minimum=scalar_range[0], maximum=scalar_range[1])
                else:
                    hue = np.zeros(scalars.shape)
                rounded = np.round(hue * n_colors) / n_colors
                rgba: NDArray[np.floating] = get_cmap_safe(cmap)(rounded) * 255
                rgba[:, -1] *= opacity
                scalars = rgba.astype(np.uint8)

            # configure the lookup table
            if nan_color:
                self.lookup_table.nan_color = nan_color
            if above_color:
                self.lookup_table.above_range_color = above_color
                scalar_bar_args.setdefault('above_label', 'above')
            if below_color:
                self.lookup_table.below_range_color = below_color
                scalar_bar_args.setdefault('below_label', 'below')
            if category_values is not None:
                labels = _apply_categories(self.lookup_table, category_values, annotations)
                scalar_bar_args.setdefault('tick_locations', labels)
                integral = np.array_equal(category_values, np.round(category_values))
                scalar_bar_args.setdefault('fmt', '%.0f' if integral else '%g')
            elif isinstance(annotations, dict):
                self.lookup_table.annotations = annotations
            self.lookup_table.log_scale = log_scale

        self._configure_scalars_mode(
            scalars=scalars,
            scalars_name=scalars_name,
            preference=preference,
            direct_scalars_color_mode=rgb or custom_opac,
            overwrite=scalars_name != original_scalars_name,
        )

        if isinstance(self, PointGaussianMapper):
            self.as_rgba()

    @property
    def cmap(self) -> str | None:  # numpydoc ignore=RT01
        """Colormap assigned to this mapper.

        See :ref:`named_colormaps` for supported colormaps.
        """
        return self._cmap

    @property
    def resolve(self) -> _ResolveOptions:
        """Set or return the global flag to avoid z-buffer resolution.

        A global flag that controls whether the coincident topology
        (for example, a line on top of a polygon) is shifted to avoid
        z-buffer resolution (and hence rendering problems).

        If not off, there are two methods to choose from.
        ``polygon_offset`` uses graphics systems calls to shift polygons,
        lines, and points from each other.
        ``shift_zbuffer`` is a legacy method that is used to remap the z-buffer
        to distinguish vertices, lines, and polygons,
        but does not always produce acceptable results.
        You should only use the ``polygon_offset`` method (or none) at this point.

        Returns
        -------
        str
            Global flag to avoid z-buffer resolution.
            Must be either ``off``, ``polygon_offset`` or ``shift_zbuffer``.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples

        >>> mesh = examples.download_tri_quadratic_hexahedron()
        >>> surface_sep = mesh.separate_cells().extract_surface(
        ...     algorithm=None, nonlinear_subdivision=4
        ... )
        >>> edges = surface_sep.extract_feature_edges()
        >>> surface = mesh.extract_surface(algorithm=None, nonlinear_subdivision=4)

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(surface, smooth_shading=True, split_sharp_edges=True)
        >>> actor = pl.add_mesh(edges, color='k', line_width=3)
        >>> actor.mapper.resolve = 'polygon_offset'
        >>> pl.show()

        """
        vtk_to_pv: dict[int, _ResolveOptions] = {
            _vtk.VTK_RESOLVE_OFF: 'off',
            _vtk.VTK_RESOLVE_POLYGON_OFFSET: 'polygon_offset',
            _vtk.VTK_RESOLVE_SHIFT_ZBUFFER: 'shift_zbuffer',
        }
        return vtk_to_pv[self.GetResolveCoincidentTopology()]

    @resolve.setter
    def resolve(self, resolve: _ResolveOptions) -> None:
        _validation.check_contains(
            list(get_args(_ResolveOptions)), must_contain=resolve, name='Resolve'
        )
        if resolve == 'off':
            self.SetResolveCoincidentTopologyToOff()
        elif resolve == 'polygon_offset':
            self.SetResolveCoincidentTopologyToPolygonOffset()
        else:
            self.SetResolveCoincidentTopologyToShiftZBuffer()

    def set_custom_opacity(
        self,
        opacity: NDArray[np.floating],
        *,
        color: ColorLike,
        n_colors: int,
        preference: PointLiteral | CellLiteral = 'point',
    ) -> None:
        """Set custom opacity.

        Parameters
        ----------
        opacity : numpy.ndarray
            Opacity array to color the dataset. Array length must match either
            the number of points or cells.

        color : ColorLike
            The color to use with the opacity array.

        n_colors : int
            Number of colors to use.

        preference : str, default: 'point'
            Either ``'point'`` or ``'cell'``. Used when the number of cells
            matches the number of points.

        """
        dataset = self.dataset
        if dataset is None:  # pragma: no cover
            msg = 'Cannot set a custom opacity without a dataset.'
            raise ValueError(msg)

        # Create a custom RGBA array to supply our opacity to
        if opacity.size == dataset.n_points:
            rgba = np.empty((dataset.n_points, 4), np.uint8)
        elif opacity.size == dataset.n_cells:
            rgba = np.empty((dataset.n_cells, 4), np.uint8)
        else:  # pragma: no cover
            msg = (
                f'Opacity array size ({opacity.size}) does not equal '
                f'the number of points ({dataset.n_points}) or the '
                f'number of cells ({dataset.n_cells}).'
            )
            raise ValueError(msg)

        default_color = self._theme.color if self._theme is not None else pv.global_theme.color

        rgba[:, :-1] = Color(color, default_color=default_color).int_rgb
        rgba[:, -1] = np.around(opacity * 255)

        self.color_mode = 'direct'
        self.lookup_table.n_values = n_colors
        self._configure_scalars_mode(
            scalars=rgba, scalars_name='', preference=preference, direct_scalars_color_mode=True
        )

    def __repr__(self) -> str:
        """Representation of the mapper."""
        mapper_attr = [
            f'{type(self).__name__} ({hex(id(self))})',
            f'  Scalar visibility:           {self.scalar_visibility}',
            f'  Scalar range:                {self.scalar_range}',
            f'  Interpolate before mapping:  {self.interpolate_before_map}',
            f'  Scalar map mode:             {self.scalar_map_mode}',
            f'  Color mode:                  {self.color_mode}',
            '',
        ]

        mapper_attr.append('Attached dataset:')
        mapper_attr.append(str(self.dataset))

        return '\n'.join(mapper_attr)


class DataSetMapper(_BaseDataSetMapper, _vtk.vtkDataSetMapper):  # type: ignore[ty:incompatible-property-override]
    """Wrap :vtk:`vtkDataSetMapper`.

    Parameters
    ----------
    dataset : pyvista.DataSet, optional
        Dataset to assign to this mapper.

    theme : pyvista.plotting.themes.Theme, optional
        Plot-specific theme.

    Examples
    --------
    Create a mapper outside :class:`pyvista.Plotter` and assign it to an
    actor.

    >>> import pyvista as pv
    >>> mesh = pv.Cube()
    >>> mapper = pv.DataSetMapper(dataset=mesh)
    >>> actor = pv.Actor(mapper=mapper)
    >>> actor.plot()

    """

    def __init__(
        self,
        dataset: DataSet | None = None,
        theme: Theme | None = None,
    ) -> None:
        """Initialize this class."""
        super().__init__(dataset=dataset, theme=theme)


class _PolyDataMapper(_BaseDataSetMapper, _vtk.vtkPolyDataMapper):  # type: ignore[ty:incompatible-property-override]
    """Wrap :vtk:`vtkPolyDataMapper`.

    Maps vertex attributes directly, as :attr:`pyvista.Actor.line_style` requires.

    Parameters
    ----------
    dataset : pyvista.PolyData, optional
        Dataset to assign to this mapper.

    theme : pyvista.plotting.themes.Theme, optional
        Plot-specific theme.

    """

    def __init__(
        self,
        dataset: DataSet | None = None,
        theme: Theme | None = None,
    ) -> None:
        """Initialize this class."""
        super().__init__(dataset=dataset, theme=theme)


class PointGaussianMapper(_BaseDataSetMapper, _vtk.vtkPointGaussianMapper):  # type: ignore[ty:incompatible-property-override]
    """Wrap :vtk:`vtkPointGaussianMapper`.

    Parameters
    ----------
    theme : pyvista.plotting.themes.Theme, optional
        The theme to be used.
    emissive : bool, optional
        Whether or not the point should appear emissive. Default is set by the
        theme's ``lighting_params.emissive``.
    scale_factor : float, default: 1.0
        Scale factor applied to the point size.

    """

    def __init__(
        self,
        theme: Theme | None = None,
        emissive: bool | None = None,  # noqa: FBT001
        scale_factor: float = 1.0,
    ) -> None:
        super().__init__(theme=theme)
        if emissive is None:
            emissive = self._theme.lighting_params.emissive
        self.emissive = emissive
        self.scale_factor = scale_factor

    @property
    def emissive(self) -> bool:  # numpydoc ignore=RT01
        """Set or return emissive.

        This treats points as emissive light sources. Two points that overlap
        will have their brightness combined.
        """
        return bool(self.GetEmissive())

    @emissive.setter
    def emissive(self, value: bool) -> None:
        self.SetEmissive(value)

    @property
    def scale_factor(self) -> float:  # numpydoc ignore=RT01
        """Set or return the scale factor.

        Ranges from 0 to 1. A value of 0 will cause the splats to be rendered
        as simple points. Defaults to 1.0.

        """
        return self.GetScaleFactor()

    @scale_factor.setter
    def scale_factor(self, value: float) -> None:
        self.SetScaleFactor(value)

    @property
    def scale_array(self) -> str:  # numpydoc ignore=RT01
        """Set or return the name of the array used to scale the splats.

        Scalars used to scale the Gaussian points. Accepts a string
        name of an array that is present on the mesh.

        Notes
        -----
        Setting this automatically sets ``scale_factor = 1.0``.

        Examples
        --------
        Plot spheres using `style='points_gaussian'` style and scale them by
        radius.

        .. pyvista-plot::
           :force_static:

           >>> import numpy as np
           >>> import pyvista as pv
           >>> n_spheres = 1_000
           >>> rng = np.random.default_rng(seed=0)
           >>> pos = rng.random((n_spheres, 3))
           >>> rad = rng.random(n_spheres) * 0.01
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
        return self.GetScaleArray()

    @scale_array.setter
    def scale_array(self, name: str) -> None:
        if not self.dataset:  # pragma: no cover
            msg = 'Missing dataset.'
            raise RuntimeError(msg)
        if name not in self.dataset.point_data:
            available_arrays = ', '.join(self.dataset.point_data.keys())
            msg = (
                f'Point array "{name}" does not exist. '
                f'Available point arrays are: {available_arrays}'
            )
            raise KeyError(msg)

        self.scale_factor = 1.0
        self.SetScaleArray(name)

    def use_circular_splat(self, opacity: float = 1.0) -> None:
        """Set the fragment shader code to create a circular splat.

        Parameters
        ----------
        opacity : float, default: 1.0
            Desired opacity between 0 and 1.

        Notes
        -----
        This very close to ParaView's PointGaussianMapper, but uses opacity to
        modify the scale as the opacity cannot be set from the actor's property.

        """
        self.SetSplatShaderCode(
            '//VTK::Color::Impl\n'
            'float dist = dot(offsetVCVSOutput.xy,offsetVCVSOutput.xy);\n'
            'if (dist > 1.0) {\n'
            '  discard;\n'
            '} else {\n'
            f'  float scale = ({opacity} - dist);\n'
            '  ambientColor *= scale;\n'
            '  diffuseColor *= scale;\n'
            '}\n',
        )
        # maintain consistency with the default style
        self.scale_factor *= 1.5

    def use_default_splat(self) -> None:
        """Clear the fragment shader and use the default splat."""
        self.SetSplatShaderCode(None)  # type: ignore[arg-type, ty:invalid-argument-type]
        self.scale_factor /= 1.5

    def __repr__(self) -> str:
        """Representation of the Gaussian mapper."""
        mapper_attr = [
            f'{type(self).__name__} ({hex(id(self))})',
            f'  Scalar visibility:           {self.scalar_visibility}',
            f'  Scalar range:                {self.scalar_range}',
            f'  Emissive:                    {self.emissive}',
            f'  Scale Factor:                {self.scale_factor}',
            f'  Using custom splat:          {self.GetSplatShaderCode() is None}',
            '',
        ]

        mapper_attr.append('Attached dataset:')
        mapper_attr.append(str(self.dataset))

        return '\n'.join(mapper_attr)


@abstract_class
class _BaseVolumeMapper(_BaseMapper):
    """Volume mapper class to override methods and attributes for to volume mappers.

    .. note::
        This class is a private internal implementation detail. It is documented
        solely so that its public members, which are inherited by public classes,
        are visible in the documentation.

    Parameters
    ----------
    theme : pyvista.plotting.themes.Theme, optional
        Plot-specific theme.

    """

    def __init__(self, theme: Theme | None = None) -> None:
        """Initialize this class."""
        super().__init__(theme=theme)
        self._lut = LookupTable()
        self._scalar_range = (0.0, 256.0)

    @property
    def interpolate_before_map(self) -> bool | None:  # numpydoc ignore=RT01
        """Interpolate before map is not supported with volume mappers."""
        return None

    @interpolate_before_map.setter
    def interpolate_before_map(self, value: bool | None) -> None:
        pass

    @property
    def dataset(self) -> DataSet | None:  # numpydoc ignore=RT01
        """Return or set the dataset assigned to this mapper."""
        return wrap(_mapper_get_data_set_input(self))

    @dataset.setter
    def dataset(
        self,
        obj: DataSet | _vtk.vtkAlgorithm | _vtk.vtkAlgorithmOutput,
    ) -> None:
        set_algorithm_input(self, obj)

    @property
    def lookup_table(self) -> LookupTable:  # numpydoc ignore=RT01
        """Return or set the lookup table used to map scalars to colors."""
        return self._lut

    @lookup_table.setter
    def lookup_table(self, lut: LookupTable) -> None:
        self._lut = lut

    @property
    def scalar_range(self) -> tuple[float, float]:  # numpydoc ignore=RT01
        """Return or set the scalar range."""
        return self._scalar_range

    @scalar_range.setter
    def scalar_range(self, clim: VectorLikeFloat) -> None:
        if self.lookup_table is not None:
            self.lookup_table.SetRange(*clim)  # type: ignore[ty:no-matching-overload]
        low, high = clim
        self._scalar_range = (float(low), float(high))

    @property
    def blend_mode(self) -> _BlendModeOptions:  # numpydoc ignore=RT01
        """Return or set the blend mode.

        One of the following. The getter returns the first name of each line, and
        the setter also accepts the shorthands after it:

        * ``"composite"`` or ``"comp"``
        * ``"maximum"``, ``"max"`` or ``"maximum_intensity"``
        * ``"minimum"``, ``"min"`` or ``"minimum_intensity"``
        * ``"average"``, ``"avg"`` or ``"average_intensity"``
        * ``"additive"``, ``"add"`` or ``"sum"``

        Also accepts integer values corresponding to
        :vtk:`vtkVolumeMapper.BlendModes`. For example
        :vtk:`vtkVolumeMapper.COMPOSITE_BLEND`.

        """
        value = self.GetBlendMode()
        modes: dict[int, _BlendModeOptions] = {
            0: 'composite',
            1: 'maximum',
            2: 'minimum',
            3: 'average',
            4: 'additive',
        }
        mode = modes.get(value)
        if mode is None:  # pragma: no cover
            msg = f'Unsupported blend mode return value {value}'
            raise NotImplementedError(msg)
        return mode

    @blend_mode.setter
    def blend_mode(self, value: _BlendModeInputOptions | int) -> None:
        _validation.check_instance(value, (str, int), name='blend_mode')
        if isinstance(value, int):
            self.SetBlendMode(value)
        else:
            mode = _validation.check_contains(
                get_args(_BlendModeInputOptions), must_contain=value.lower(), name='blend_mode'
            )
            if mode in ['additive', 'add', 'sum']:
                self.SetBlendModeToAdditive()
            elif mode in ['average', 'avg', 'average_intensity']:
                self.SetBlendModeToAverageIntensity()
            elif mode in ['composite', 'comp']:
                self.SetBlendModeToComposite()
            elif mode in ['maximum', 'max', 'maximum_intensity']:
                self.SetBlendModeToMaximumIntensity()
            else:
                self.SetBlendModeToMinimumIntensity()

    def __del__(self) -> None:
        if hasattr(self, '_lut'):
            del self._lut


class FixedPointVolumeRayCastMapper(_BaseVolumeMapper, _vtk.vtkFixedPointVolumeRayCastMapper):  # type: ignore[ty:incompatible-property-override]
    """Wrap :vtk:`vtkFixedPointVolumeRayCastMapper`.

    Parameters
    ----------
    theme : pyvista.plotting.themes.Theme, optional
        Plot-specific theme.

    """

    def __init__(self, theme: Theme | None = None) -> None:
        """Initialize this class."""
        super().__init__(theme=theme)
        self.AutoAdjustSampleDistancesOff()


class GPUVolumeRayCastMapper(_BaseVolumeMapper, _vtk.vtkGPUVolumeRayCastMapper):  # type: ignore[ty:incompatible-property-override]
    """Wrap :vtk:`vtkGPUVolumeRayCastMapper`.

    Parameters
    ----------
    theme : pyvista.plotting.themes.Theme, optional
        Plot-specific theme.

    """

    def __init__(self, theme: Theme | None = None) -> None:
        """Initialize this class."""
        super().__init__(theme=theme)
        self.AutoAdjustSampleDistancesOff()


class OpenGLGPUVolumeRayCastMapper(_BaseVolumeMapper, _vtk.vtkOpenGLGPUVolumeRayCastMapper):  # type: ignore[ty:incompatible-property-override]
    """Wrap :vtk:`vtkOpenGLGPUVolumeRayCastMapper`.

    Parameters
    ----------
    theme : pyvista.plotting.themes.Theme, optional
        Plot-specific theme.

    """

    def __init__(self, theme: Theme | None = None) -> None:
        """Initialize this class."""
        super().__init__(theme=theme)
        self.AutoAdjustSampleDistancesOff()


class SmartVolumeMapper(_BaseVolumeMapper, _vtk.vtkSmartVolumeMapper):  # type: ignore[ty:incompatible-property-override]
    """Wrap :vtk:`vtkSmartVolumeMapper`.

    Parameters
    ----------
    theme : pyvista.plotting.themes.Theme, optional
        Plot-specific theme.

    """

    def __init__(self, theme: Theme | None = None) -> None:
        """Initialize this class."""
        super().__init__(theme=theme)
        self.AutoAdjustSampleDistancesOff()
        self.InteractiveAdjustSampleDistancesOff()


class UnstructuredGridVolumeRayCastMapper(  # type: ignore[ty:incompatible-property-override]
    _BaseVolumeMapper, _vtk.vtkUnstructuredGridVolumeRayCastMapper
):
    """Wrap :vtk:`vtkUnstructuredGridVolumeMapper`.

    Parameters
    ----------
    theme : pyvista.plotting.themes.Theme, optional
        Plot-specific theme.

    """

    def __init__(self, theme: Theme | None = None) -> None:
        """Initialize this class."""
        super().__init__(theme=theme)
        self.AutoAdjustSampleDistancesOff()


def _mapper_has_data_set_input(mapper: Any) -> bool:
    """Check if mapper has a data set input using the appropriate method.

    Some mappers use ``GetDataSetInput``, others use ``GetInputAsDataSet``. This has
    been standardized to ``GetDataSetInput`` in VTK >= 9.5.
    """
    return hasattr(mapper, 'GetDataSetInput') or hasattr(mapper, 'GetInputAsDataSet')


def _prop_get_data_set_input(prop: _vtk.vtkProp) -> _vtk.vtkDataSet | None:
    """Return the data set a prop's mapper reads, or ``None`` when it has no such mapper."""
    mapper = prop.GetMapper() if hasattr(prop, 'GetMapper') else None  # type: ignore[ty:not-callable]
    return _mapper_get_data_set_input(mapper) if _mapper_has_data_set_input(mapper) else None


def _mapper_get_data_set_input(mapper: Any) -> _vtk.vtkDataSet:
    """Get data set input from mapper using the appropriate method.

    Some mappers use ``GetDataSetInput``, others use ``GetInputAsDataSet``. This has
    been standardized to ``GetDataSetInput`` in VTK >= 9.5.
    """
    return (
        mapper.GetDataSetInput()
        if hasattr(mapper, 'GetDataSetInput')
        else mapper.GetInputAsDataSet()
    )
