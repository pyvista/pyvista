"""Global configuration for PyVista core (non-plotting) behavior.

This module exposes :data:`pyvista.global_config`, a singleton :class:`Config`
instance that holds process-wide settings for the ``pyvista.core`` layer. It is
a sibling to :data:`pyvista.global_theme` (defined in
:mod:`pyvista.plotting.themes`) and shares the same machinery: both inherit
from :class:`_ConfigBase` and behave the same way for attribute access,
dict-style item access, ``to_dict`` / ``from_dict`` serialization, and equality
comparison.

The base class lives here in :mod:`pyvista.core` rather than in
:mod:`pyvista.plotting` so that the core layer does not depend on plotting.
:mod:`pyvista.plotting.themes` imports :class:`_ConfigBase` from here to build
the plotting theme hierarchy.

To add a new core setting:

1. Add an underscore-prefixed slot to ``Config.__slots__``.
2. Initialize it in :meth:`Config.__init__`.
3. Expose it via a public ``@property`` getter / setter pair that reads and
   writes the underscore slot. The setter should validate its input.

That is the same pattern used by every theme subclass, so the two hierarchies
stay symmetrical and ``to_dict`` / ``from_dict`` round-tripping works without
any extra code.

Examples
--------
Disable the default array-length check that :func:`pyvista.wrap` performs on
every VTK object it wraps:

>>> import pyvista as pv
>>> pv.global_config.validate_on_wrap = False
>>> pv.global_config.validate_on_wrap = True  # restore default

Access a setting via dict-style lookup:

>>> pv.global_config['validate_on_wrap']
True

Show the VTK-inherited API in :func:`dir` (and IDE tab-completion):

>>> pv.global_config.show_vtk_api = True
>>> pv.global_config.show_vtk_api = False  # restore default

Dump the current config to a plain dict (useful for logging or round-tripping):

>>> pv.global_config.to_dict()
{'array_reshaping': 'grid', 'points_dtype': None, 'show_vtk_api': False, 'validate_on_wrap': True}

"""

from __future__ import annotations

import copy
import itertools
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import Literal
from typing import cast

import numpy as np

from pyvista._warn_external import warn_external
from pyvista.core.formatting_html import _TextReprHTMLMixin

if TYPE_CHECKING:
    from typing import Self

    from numpy.typing import DTypeLike

    from ._array_reshaping import ArrayReshaper
    from ._array_reshaping import _ArrayReshapingPresets

_PointsDtypeOptions = Literal['preserve', 'float32', 'float64'] | None


# Mostly from https://stackoverflow.com/questions/56579348/how-can-i-force-subclasses-to-have-slots
class _ForceSlots(type):
    """Metaclass to force classes and subclasses to have ``__slots__``."""

    @classmethod
    def __prepare__(  # type: ignore[override]
        cls,
        name: str,
        bases: tuple[type, ...],
        **kwargs: Any,
    ) -> dict[str, Any]:
        super_prepared = super().__prepare__(cls, name, bases, **kwargs)  # type: ignore[arg-type, call-arg, misc, ty:invalid-argument-type, ty:too-many-positional-arguments]
        super_prepared['__slots__'] = ()
        return super_prepared  # type: ignore[return-value, ty:invalid-explicit-return]


class _ConfigBase(_TextReprHTMLMixin, metaclass=_ForceSlots):
    """Shared base class for PyVista config objects.

    Provides dict-style item access, ``from_dict`` / ``to_dict`` serialization,
    and equality comparison. Used as the base for both the core
    :class:`pyvista.core.config.Config` and every node of the plotting
    :class:`pyvista.plotting.themes.Theme` hierarchy.

    Subclasses must list every attribute as an underscore-prefixed entry in
    their ``__slots__`` and expose each one via a public ``@property`` getter
    / setter pair that reads and writes the underscore slot.

    .. note::
        This class is a private internal implementation detail. It is documented
        solely so that its public members, which are inherited by public classes,
        are visible in the documentation.

    """

    __slots__: ClassVar[list[str]] = []  # type: ignore[ty:incompatible-mutable-override]

    # Slot names (without the leading underscore) that ``to_dict`` omits and
    # ``from_dict`` ignores even though they live in ``__slots__``. Subclasses may
    # override this with their own ``frozenset``.
    _TO_DICT_SKIP: ClassVar[frozenset[str]] = frozenset()

    @classmethod
    def from_dict(cls, dict_: dict[str, Any]) -> Self:
        """Create an instance from a dictionary of attribute values.

        Parameters
        ----------
        dict_ : dict
            Mapping of public attribute name to value, as produced by
            :meth:`to_dict`. An attribute that is not listed keeps its default
            value, also within a nested config object. A key that is not a
            valid attribute of ``cls``, or whose value its setter rejects, is
            skipped with a warning instead of raising, so a dict saved by a
            different pyvista version or on a different machine can still be
            loaded.

        Returns
        -------
        Self
            New instance of ``cls`` populated from ``dict_``.

        """
        return cls._from_dict(dict_, strict=False)

    @classmethod
    def _from_dict(cls, dict_: dict[str, Any], *, strict: bool) -> Self:
        """Create an instance from ``dict_``, raising a setter's rejection when ``strict``."""
        inst = cls()
        inst._update_from_dict(dict_, strict=strict)
        return inst

    def _update_from_dict(self, dict_: dict[str, Any], *, strict: bool) -> None:
        """Set the attributes listed in ``dict_``, keeping the values it does not list."""
        cls = type(self)
        skip = cls._TO_DICT_SKIP
        for key, value in dict_.items():
            if key in skip:
                continue
            if not hasattr(self, key):
                msg = f'{cls.__name__!r} has no attribute {key!r}. Ignoring it.'
                warn_external(msg)
                continue
            attr = getattr(self, key)
            try:
                if isinstance(attr, _ConfigBase):
                    nested = copy.copy(attr)  # it may be shared with another config
                    nested._update_from_dict(value, strict=strict)
                    setattr(self, key, nested)
                elif hasattr(attr, 'from_dict'):
                    setattr(self, key, attr.from_dict(value))
                else:
                    setattr(self, key, value)
            except (ImportError, OSError, TypeError, ValueError) as exc:
                if strict:
                    raise
                msg = f'{cls.__name__!r} cannot set {key!r} to {value!r}. Ignoring it.\n{exc}'
                warn_external(msg)

    def to_dict(self) -> dict[str, Any]:
        """Return config parameters as a dictionary.

        Returns
        -------
        dict
            Mapping of public attribute name to its current value. Nested
            config objects are recursively serialized via their own
            ``to_dict``. Names listed in ``_TO_DICT_SKIP`` are omitted.

        """
        skip = type(self)._TO_DICT_SKIP
        dict_: dict[str, Any] = {}
        for key in self._all__slots__():
            name = key[1:]  # strip the leading underscore
            if name in skip:
                continue
            value = getattr(self, key)
            if hasattr(value, 'to_dict'):
                dict_[name] = value.to_dict()
            else:
                dict_[name] = value
        return dict_

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _ConfigBase):
            return False
        for attr_name in other._all__slots__():
            attr = getattr(self, attr_name)
            other_attr = getattr(other, attr_name)
            if (
                isinstance(attr, (tuple, list)) and tuple(attr) != tuple(other_attr)
            ) or not attr == other_attr:
                return False
        return True

    __hash__ = None  # type: ignore[assignment]  # https://github.com/pyvista/pyvista/pull/7671

    def __getitem__(self, key: str) -> Any:
        """Get a value via a key (backwards-compatible dict access)."""
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        """Set a value via a key (backwards-compatible dict access)."""
        setattr(self, key, value)

    @classmethod
    def _all__slots__(cls) -> tuple[str, ...]:
        """Return all slot names including parent classes."""
        mro = cls.mro()
        return tuple(itertools.chain.from_iterable(c.__slots__ for c in mro if c is not object))  # type: ignore[attr-defined, ty:missing-attribute]


class Config(_ConfigBase):
    """PyVista core configuration.

    Holds process-wide settings that affect ``pyvista.core`` behavior. The
    singleton instance is exposed as ``pyvista.global_config``. This is the
    sibling of ``pyvista.global_theme`` for plotting (rendering) settings.
    See :ref:`configuration` for an overview of all global settings.

    See Also
    --------
    pyvista.plotting.themes.Theme
        Plotting counterpart, exposed as ``pyvista.global_theme``.

    Examples
    --------
    Disable the default array-length check performed by :func:`pyvista.wrap`:

    >>> import pyvista as pv
    >>> pv.global_config.validate_on_wrap = False
    >>> pv.global_config.validate_on_wrap = True  # restore default

    """

    __slots__ = ['_array_reshaping', '_points_dtype', '_show_vtk_api', '_validate_on_wrap']

    def __init__(self) -> None:
        self._validate_on_wrap: bool = True
        self._show_vtk_api: bool = False
        self._points_dtype: _PointsDtypeOptions = None
        self._array_reshaping: _ArrayReshapingPresets | ArrayReshaper = 'grid'

    def __repr__(self) -> str:
        header = 'PyVista Config'
        lines = [header, '-' * len(header)]
        lines.extend(f'{key[1:]:<25}: {getattr(self, key)}' for key in self._all__slots__())
        return '\n'.join(lines)

    @property
    def validate_on_wrap(self) -> bool:  # numpydoc ignore=RT01
        """Return or set whether :func:`pyvista.wrap` validates data arrays.

        When ``True`` (the default), :func:`pyvista.wrap` performs a cheap
        array-length sanity check on every VTK object it wraps and emits a
        :class:`~pyvista.InvalidMeshWarning` if any point or cell data array
        has a tuple count that does not match the dataset's point or cell
        count. Set to ``False`` to skip this check globally when the cost
        matters in tight loops and the caller trusts their inputs.

        Notes
        -----
        Per-call control is also available via the ``validate`` keyword on
        :func:`pyvista.wrap`, :func:`pyvista.read`, and
        :meth:`pyvista.BaseReader.read`. The per-call keyword takes
        precedence; this global setting is consulted only when the per-call
        keyword is left at its default ``None``.

        .. versionadded:: 0.48

        Examples
        --------
        >>> import pyvista as pv
        >>> pv.global_config.validate_on_wrap
        True
        >>> pv.global_config.validate_on_wrap = False
        >>> pv.global_config.validate_on_wrap = True  # restore default

        """
        return self._validate_on_wrap

    @validate_on_wrap.setter
    def validate_on_wrap(self, value: bool) -> None:
        # Defensive runtime check for dynamic call sites (e.g. JSON-driven
        # configuration). Static callers are already constrained by the
        # ``bool`` annotation above, so mypy treats the branch below as
        # unreachable.
        if not isinstance(value, bool):
            msg = f'`validate_on_wrap` must be a bool, got {type(value).__name__}.'  # type: ignore[unreachable]
            raise TypeError(msg)
        self._validate_on_wrap = value

    @property
    def points_dtype(self) -> _PointsDtypeOptions:  # numpydoc ignore=RT01
        """Return or set the :attr:`~pyvista.DataSet.points` dtype used by filters and sources.

        Many VTK algorithms generate single-precision points even when the input has
        double-precision points, and a few do the reverse, so the ``points`` dtype can
        change underneath you partway through a pipeline. This setting makes the dtype a
        property of the session rather than of whichever algorithm happens to run.

        Where it is not ``None`` it is enforced everywhere PyVista wraps the output of a
        VTK algorithm, which covers every filter, every geometry and parametric source,
        and the generated points of :class:`~pyvista.ImageData` and
        :class:`~pyvista.RectilinearGrid`. Constructing a dataset keeps the array you
        pass, so ``pv.PolyData(points)`` has the dtype of ``points``; the geometry
        factories are sources, so ``pv.Triangle(points)`` follows the setting.

        ``None``
            The default. PyVista does not intervene and each algorithm produces
            whatever dtype it produces, which is the behavior of every release before
            0.49.

        ``'preserve'``
            A filter's output points have the same dtype as its input points, so a
            filter never changes the dtype. This covers the meshes that store their
            points; :class:`~pyvista.ImageData` and :class:`~pyvista.RectilinearGrid`
            generate theirs from the origin and spacing, or from the coordinate arrays,
            so they constrain nothing. Sources have no input either, and keep the dtype
            VTK generates. A filter that builds one of those as an intermediate takes
            the dtype from it rather than from the input, so
            :meth:`~pyvista.DataSetFilters.voxelize` and
            :meth:`~pyvista.PolyDataFilters.reconstruct_surface` still produce single
            precision from a double-precision mesh. Ask for ``'float64'`` where the
            output dtype has to be certain.

        ``'float32'``
            Every source and filter generates single-precision points, including the
            ones that would otherwise generate double precision.

        ``'float64'``
            Every source and filter generates double-precision points.

        Copying or recasting a dataset is not a source and keeps the points it was
        given, so ``mesh.copy()`` and ``mesh.cast_to_pointset()`` never change dtype.

        .. warning::

            A dtype can always be delivered; the precision behind it cannot. Some
            algorithms cannot run in double at all -- :vtk:`vtkShrinkFilter` has no
            precision setting -- so they compute in single and their output is cast
            back up. The points are then ``float64`` holding values that are only
            single precision, and calling
            :meth:`~pyvista.core.pointset._PointSetBase.points_to_double` on them
            recovers nothing: the digits went when the filter ran. A ``float64``
            points array is not on its own evidence of double-precision values.

            Every such cast warns with :class:`~pyvista.PrecisionWarning`,
            naming the algorithm, so the fabrication is never silent. Casting the other
            way does not warn: discarding digits below the input's own representation
            error loses nothing that was there.

        The setter accepts ``'preserve'``, ``None``, and anything
        :class:`numpy.dtype` resolves to ``numpy.float32`` or ``numpy.float64`` (for
        example ``np.float64``, ``'double'``, or ``float``).

        Notes
        -----
        An explicit ``'float32'`` or ``'float64'`` is requested from the algorithm
        first, via ``SetOutputPointsPrecision``, so the computation itself is done in
        that precision wherever VTK supports it, and only the algorithms that ignore
        the request need their output cast afterwards. ``'preserve'`` asks for nothing:
        VTK's own default already matches the input for all but a handful, and
        requesting it anyway would widen more than the points for some filters.

        That request reaches whatever else the algorithm generates at the same
        precision, so an explicit dtype is not confined to the points. Transforming a
        mesh with :meth:`~pyvista.DataObjectFilters.transform` and
        ``transform_all_input_vectors=True`` under ``'float64'`` gives the transformed
        vector arrays ``float64`` as well, doubling their memory. Arrays the filter
        does not transform keep the dtype they had.

        .. versionadded:: 0.49

        Examples
        --------
        By default a filter produces whatever VTK produces, and
        :vtk:`vtkShrinkFilter` produces single precision.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> mesh = examples.cells.Hexahedron()
        >>> mesh.points.dtype
        dtype('float64')
        >>> mesh.shrink(1.0).points.dtype
        dtype('float32')

        Ask for the dtype to survive the filter instead. It does, and because this
        filter cannot compute in double, the widened points are reported as holding
        single-precision values.

        >>> import warnings
        >>> pv.global_config.points_dtype = 'preserve'
        >>> with warnings.catch_warnings(record=True) as caught:
        ...     warnings.simplefilter('always')
        ...     shrunk = mesh.shrink(1.0)
        >>> shrunk.points.dtype
        dtype('float64')
        >>> print(caught[0].message)
        vtkShrinkFilter generated float32 points, and cannot generate the float64...
        The output points are cast to float64, but hold float32 values.

        Treat that as an error instead wherever the fabricated precision is not
        acceptable. This is a standard warnings filter, so it can be scoped to a
        block, a module, or a whole session, and set from ``-W`` or pytest as well.

        >>> with warnings.catch_warnings():
        ...     warnings.filterwarnings('error', category=pv.PrecisionWarning)
        ...     try:
        ...         _ = mesh.shrink(1.0)
        ...     except pv.PrecisionWarning as error:
        ...         print(f'raised: {type(error).__name__}')
        raised: PrecisionWarning

        Sources follow the setting too.

        >>> pv.global_config.points_dtype = 'float64'
        >>> pv.Sphere().points.dtype
        dtype('float64')

        >>> pv.global_config.points_dtype = None  # restore default

        """
        return self._points_dtype

    @points_dtype.setter
    def points_dtype(self, value: _PointsDtypeOptions | DTypeLike) -> None:
        if value is None:
            self._points_dtype = None
            return
        if isinstance(value, str) and value == 'preserve':
            self._points_dtype = 'preserve'
            return
        # `np.dtype(None)` is float64, so a value that is not a dtype at all must not
        # reach `np.dtype` as a stand-in for "unset".
        msg = f"`points_dtype` must be None, 'preserve', 'float32', or 'float64', got {value!r}."
        try:
            name = np.dtype(value).name
        except TypeError:
            # Names no dtype at all, so it is the wrong kind of value rather than the
            # wrong dtype, as it is for `numpy.dtype` itself.
            raise TypeError(msg) from None
        if name not in ('float32', 'float64'):
            raise ValueError(msg)
        self._points_dtype = cast('_PointsDtypeOptions', name)

    @property
    def show_vtk_api(self) -> bool:  # numpydoc ignore=RT01
        """Return or set whether VTK-inherited attributes appear in :func:`dir`.

        When ``False`` (the default), attributes inherited from VTK base
        classes are hidden from :func:`dir` and tab-completion on PyVista
        objects that wrap VTK types (data objects, :class:`~pyvista.Renderer`,
        :class:`~pyvista.Actor`, :class:`~pyvista.Property`, etc.). This keeps
        the public surface curated for data-science IDEs such as Positron's
        Variables pane and VS Code's Jupyter extension, and for IPython /
        Jupyter tab-completion. VTK methods remain fully callable regardless
        of this setting.

        When ``True``, the full VTK API is enumerated alongside the PyVista
        API, which is useful for VTK developers who want to discover the raw
        VTK method surface via introspection.

        .. warning::

            This option requires runtime inspection and does not work with all developer
            tools, for example, it has no effect when using PyCharm. This is because it relies on
            calling the object's ``__dir__`` method for generating auto-completion
            suggestions. Tools like PyCharm that only use static analysis for
            auto-completion are therefore unaffected.

        Notes
        -----
        The ``snake_case`` VTK aliases (``number_of_points``, ``deep_copy``, and so on) are
        controlled separately by :func:`pyvista.vtk_snake_case`. When
        ``snake_case`` is not ``'allow'`` (the default), those names are hidden
        from :func:`dir` regardless of this setting, because accessing them
        would already raise ``PyVistaAttributeError``.
        Enabling ``snake_case`` surfaces the ``snake_case`` names in :func:`dir`;
        ``show_vtk_api`` only controls the CamelCase VTK API.

        .. versionadded:: 0.48

        Examples
        --------
        >>> import pyvista as pv
        >>> pv.global_config.show_vtk_api
        False
        >>> pv.global_config.show_vtk_api = True
        >>> pv.global_config.show_vtk_api = False  # restore default

        """
        return self._show_vtk_api

    @show_vtk_api.setter
    def show_vtk_api(self, value: bool) -> None:
        if not isinstance(value, bool):
            msg = f'`show_vtk_api` must be a bool, got {type(value).__name__}.'  # type: ignore[unreachable]
            raise TypeError(msg)
        self._show_vtk_api = value

    @property
    def array_reshaping(self) -> _ArrayReshapingPresets | ArrayReshaper:  # numpydoc ignore=RT01
        """Return or set the layout of :attr:`~pyvista.DataSetAttributes.reshaped` arrays.

        Set a preset name or an :class:`~pyvista.ArrayReshaper`. The default is
        ``'grid'``, and :meth:`pyvista.ArrayReshaper.presets` describes every preset.

        .. versionadded:: 0.50

        See Also
        --------
        :ref:`reshape_data_arrays_example`
            Reshaping arrays from NumPy, imaging and medical imaging libraries.

        Examples
        --------
        >>> import numpy as np
        >>> import pyvista as pv
        >>> image = pv.ImageData(dimensions=(4, 3, 2))
        >>> image.point_data['data'] = range(image.n_points)
        >>> image.point_data['vectors'] = image.points
        >>> pv.global_config.array_reshaping
        'grid'
        >>> image.point_data.reshaped['data'].shape
        (4, 3, 2)
        >>> image.point_data.reshaped['vectors'].shape
        (4, 3, 2, 3)

        >>> pv.global_config.array_reshaping = 'zyx'
        >>> image.point_data.reshaped['vectors'].shape
        (2, 3, 4, 3)

        >>> pv.global_config.array_reshaping = 'channels_first'
        >>> image.point_data.reshaped['vectors'].shape
        (3, 4, 3, 2)

        Set an RGB image as returned by ``numpy.asarray(PIL.Image.open(...))``.

        >>> pv.global_config.array_reshaping = 'image'
        >>> rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        >>> photo = pv.ImageData(dimensions=(640, 480, 1))
        >>> photo.point_data.reshaped['rgb'] = rgb
        >>> photo.point_data['rgb'].shape
        (307200, 3)

        Show 9-component arrays as 3x3 matrices.

        >>> pv.global_config.array_reshaping = 'tensor'
        >>> mesh = pv.Sphere()
        >>> mesh.point_data['stress'] = np.zeros((mesh.n_points, 9))
        >>> mesh.point_data.reshaped['stress'].shape
        (842, 3, 3)

        >>> pv.global_config.array_reshaping = 'grid'  # restore default

        """
        return self._array_reshaping

    @array_reshaping.setter
    def array_reshaping(self, value: _ArrayReshapingPresets | ArrayReshaper) -> None:
        from ._array_reshaping import _resolve_reshaper  # noqa: PLC0415

        _resolve_reshaper(value)
        self._array_reshaping = value


global_config = Config()
