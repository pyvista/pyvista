"""Core helper utilities."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import cast
from typing import get_args
from typing import overload

import numpy as np
import pyvista_validation as _validation
from typing_extensions import TypeIs

import pyvista as pv
from pyvista import _vtk

from . import transformations
from .fileio import from_meshio
from .fileio import from_trimesh
from .fileio import is_meshio_mesh
from .fileio import is_trimesh_mesh

if TYPE_CHECKING:
    import meshio
    from numpy.typing import NDArray
    import trimesh

    from pyvista import DataObject
    from pyvista import DataSet
    from pyvista import ExplicitStructuredGrid
    from pyvista import ImageData
    from pyvista import MultiBlock
    from pyvista import PartitionedDataSet
    from pyvista import PointSet
    from pyvista import PolyData
    from pyvista import RectilinearGrid
    from pyvista import StructuredGrid
    from pyvista import Table
    from pyvista import UnstructuredGrid
    from pyvista import pyvista_ndarray
    from pyvista.core._typing_core import MatrixLikeFloat
    from pyvista.core._typing_core import VectorLikeFloat
    from pyvista.core._typing_core import WrappableType
    from pyvista.core._typing_core import _NumericScalar
    from pyvista.core._typing_core import _Scalar
    from pyvista.core._typing_core import _VolumeArray

_NORMALS = {
    'x': [1, 0, 0],
    'y': [0, 1, 0],
    'z': [0, 0, 1],
    '-x': [-1, 0, 0],
    '-y': [0, -1, 0],
    '-z': [0, 0, -1],
}
_AxisNameOptions = Literal['x', 'y', 'z']
_AxisIndexOptions = Literal[0, 1, 2]
_NormalsLiteral = Literal[_AxisNameOptions, '-x', '-y', '-z']


def _dataset_array_lengths_match(obj: DataSet) -> bool:
    """Return ``True`` when every point/cell data array length matches the geometry.

    Direct Python loop over the underlying VTK arrays. Used as a fast-path
    short-circuit by :func:`_warn_if_invalid_data`: when this returns ``True``
    the slow :meth:`~pyvista.DataObject.validate_mesh` machinery can be skipped
    entirely. The check is the same one performed by
    ``validate_mesh('data', ...)`` (its ``cell_data_wrong_length`` and
    ``point_data_wrong_length`` fields), so skipping the slow path is
    semantically equivalent for valid datasets.

    As a secondary role this loop also auto-names any unnamed array to
    ``Unnamed_<i>``. The old ``validate_mesh`` path triggered the same rename
    implicitly by iterating :meth:`DataSetAttributes.keys`; downstream code
    (notably :meth:`DataSetFilters.contour`) relies on that name being present
    after :func:`wrap`. The rename is O(1) per array and cheap, so doing it
    here keeps the fast path observationally equivalent to the old path.

    See https://github.com/pyvista/pyvista/issues/8473 for the motivating
    benchmarks.

    """
    n_points = obj.GetNumberOfPoints()
    n_cells = obj.GetNumberOfCells()
    ok = True
    for attrs, expected in (
        (obj.GetPointData(), n_points),
        (obj.GetCellData(), n_cells),
    ):
        for i in range(attrs.GetNumberOfArrays()):
            arr = attrs.GetAbstractArray(i)
            if arr is None:
                continue
            if not arr.GetName():
                arr.SetName(f'Unnamed_{i}')
            if arr.GetNumberOfTuples() != expected:
                ok = False
    return ok


def _composite_array_lengths_match(obj: MultiBlock[Any] | PartitionedDataSet) -> bool:
    """Recursively apply :func:`_dataset_array_lengths_match` to every leaf DataSet."""
    for i in range(len(obj)):
        block = obj[i]
        if block is None:
            continue
        if isinstance(block, pv.MultiBlock):
            if not _composite_array_lengths_match(block):
                return False
        elif not _dataset_array_lengths_match(block):
            return False
    return True


def _warn_if_invalid_data(obj: DataObject) -> None:
    if not hasattr(obj, 'validate_mesh'):
        return
    # Fast path avoiding the slow validate_mesh machinery on the common valid case.
    if isinstance(obj, pv.DataSet) and _dataset_array_lengths_match(obj):
        return
    if isinstance(obj, (pv.MultiBlock, pv.PartitionedDataSet)) and _composite_array_lengths_match(
        obj,
    ):
        return
    obj.validate_mesh('data', action='warn')


# vtkDataSet overloads
# Overload types should match the mappings in the `pyvista._wrappers` dict
# Overloads should be ordered from narrow types (child class) to general types (parent class)
# fmt: off
# ruff: disable[E501]
@overload
def wrap(dataset: _vtk.vtkPolyData, *, validate: bool | None = ...) -> PolyData: ...  # type: ignore[overload-overlap]
@overload
def wrap(dataset: _vtk.vtkStructuredGrid, *, validate: bool | None = ...) -> StructuredGrid: ...  # type: ignore[overload-overlap]
@overload
def wrap(dataset: _vtk.vtkExplicitStructuredGrid, *, validate: bool | None = ...) -> ExplicitStructuredGrid: ...  # type: ignore[overload-overlap]
@overload
def wrap(dataset: _vtk.vtkUnstructuredGrid, *, validate: bool | None = ...) -> UnstructuredGrid: ...  # type: ignore[overload-overlap]
@overload
def wrap(dataset: _vtk.vtkPointSet, *, validate: bool | None = ...) -> PointSet: ...
@overload
def wrap(dataset: _vtk.vtkRectilinearGrid, *, validate: bool | None = ...) -> RectilinearGrid: ...
@overload
def wrap(dataset: _vtk.vtkStructuredPoints, *, validate: bool | None = ...) -> ImageData: ...
@overload
def wrap(dataset: _vtk.vtkImageData, *, validate: bool | None = ...) -> ImageData: ...
@overload
def wrap(dataset: _vtk.vtkMultiBlockDataSet, *, validate: bool | None = ...) -> MultiBlock: ...
@overload
def wrap(dataset: _vtk.vtkTable, *, validate: bool | None = ...) -> Table: ...
@overload
def wrap(dataset: _vtk.vtkPartitionedDataSet, *, validate: bool | None = ...) -> PartitionedDataSet: ...
# General catch-all cases
@overload
def wrap(dataset: _vtk.vtkDataSet, *, validate: bool | None = ...) -> DataSet: ...
@overload
def wrap(dataset: _vtk.vtkDataObject, *, validate: bool | None = ...) -> DataObject: ...
# Misc overloads
@overload
def wrap(dataset: _VolumeArray, *, validate: bool | None = ...) -> PolyData | ImageData: ...  # type: ignore[overload-overlap]
@overload
def wrap(dataset: VectorLikeFloat | MatrixLikeFloat, *, validate: bool | None = ...) -> PolyData: ...
@overload
def wrap(dataset: _vtk.vtkDataArray, *, validate: bool | None = ...) -> pyvista_ndarray: ...
@overload
def wrap(dataset: None, *, validate: bool | None = ...) -> None: ...
# Third-party meshes
@overload
def wrap(dataset: trimesh.Trimesh, *, validate: bool | None = ...) -> PolyData: ...
@overload
def wrap(dataset: meshio.Mesh, *, validate: bool | None = ...) -> UnstructuredGrid: ...
# ruff: enable[E501]
# fmt: on
def wrap(  # noqa: PLR0911
    dataset: WrappableType,
    *,
    validate: bool | None = None,
) -> DataObject | pyvista_ndarray | None:
    """Wrap any given VTK data object to its appropriate PyVista data object.

    Other formats that are supported include:

    * 2D :class:`numpy.ndarray` of XYZ vertices
    * Sequence of XYZ vertices, or a single XYZ vertex
    * 3D :class:`numpy.ndarray` representing a volume. Values will be scalars.
    * 3D :class:`trimesh.Trimesh` mesh using :func:`~pyvista.from_trimesh`.
    * 3D :class:`meshio.Mesh` mesh using :func:`~pyvista.from_meshio`.

    .. versionchanged:: 0.38.0
        If the passed object is already a wrapped PyVista object, then
        this is no-op and will return that object directly. In previous
        versions of PyVista, this would perform a shallow copy.

    .. versionchanged:: 0.47

        If wrapping a ``Trimesh`` object, any arrays are now wrapped directly
        (no copies).

    .. versionchanged:: 0.50

        Sequences of XYZ vertices are wrapped as :class:`~pyvista.PolyData`.

    Parameters
    ----------
    dataset : WrappableType
        Dataset to wrap.

    validate : bool, optional
        When ``True``, confirm that every point and cell data array on the
        wrapped VTK dataset has a tuple count that matches the dataset's
        point or cell count, and emit a :class:`~pyvista.InvalidMeshWarning`
        on any mismatch. When ``False``, skip the check entirely. When
        ``None`` (the default), honor
        :attr:`pyvista.core.config.Config.validate_on_wrap` (which itself
        defaults to ``True``).

        Pass ``validate=False`` in hot loops where the caller already trusts
        the input, or set
        ``pyvista.global_config.validate_on_wrap = False`` to disable the
        check globally. This only affects raw VTK dataset inputs;
        ``meshio`` and ``trimesh`` paths perform their own checks
        independently.

        .. versionadded:: 0.48

    Returns
    -------
    pyvista.DataObject | pyvista.pyvista_ndarray | None
        The PyVista wrapped dataset.

    Examples
    --------
    Wrap a NumPy array representing a random point cloud.

    >>> import numpy as np
    >>> import pyvista as pv
    >>> points = np.random.default_rng().random((10, 3))
    >>> cloud = pv.wrap(points)
    >>> cloud
    PolyData (...)
      N Cells:    10
      N Points:   10
      N Strips:   0
      X Bounds:   ...
      Y Bounds:   ...
      Z Bounds:   ...
      N Arrays:   0

    Wrap a VTK object.

    >>> import pyvista as pv
    >>> import vtk
    >>> points = vtk.vtkPoints()
    >>> p = [1.0, 2.0, 3.0]
    >>> vertices = vtk.vtkCellArray()
    >>> pid = points.InsertNextPoint(p)
    >>> _ = vertices.InsertNextCell(1)
    >>> _ = vertices.InsertCellPoint(pid)
    >>> point = vtk.vtkPolyData()
    >>> _ = point.SetPoints(points)
    >>> _ = point.SetVerts(vertices)
    >>> mesh = pv.wrap(point)
    >>> mesh
    PolyData (...)
      N Cells:    1
      N Points:   1
      N Strips:   0
      X Bounds:   1.000e+00, 1.000e+00
      Y Bounds:   2.000e+00, 2.000e+00
      Z Bounds:   3.000e+00, 3.000e+00
      N Arrays:   0

    Wrap a Trimesh object.

    >>> import trimesh
    >>> import pyvista as pv
    >>> points = [[0, 0, 0], [0, 0, 1], [0, 1, 0]]
    >>> faces = [[0, 1, 2]]
    >>> tmesh = trimesh.Trimesh(points, faces=faces, process=False)
    >>> mesh = pv.wrap(tmesh)
    >>> mesh  # doctest:+SKIP
    PolyData (0x7fc55ff27ad0)
      N Cells:  1
      N Points: 3
      X Bounds: 0.000e+00, 0.000e+00
      Y Bounds: 0.000e+00, 1.000e+00
      Z Bounds: 0.000e+00, 1.000e+00
      N Arrays: 0

    """
    # Return if None
    if dataset is None:
        return None

    if isinstance(dataset, tuple(pv._wrappers.values())):
        # Return object if it is already wrapped
        return cast('DataObject', dataset)

    if isinstance(dataset, (list, tuple)):
        dataset = _validation.validate_arrayNx3(
            dataset, dtype_out=float, name='Sequence of points'
        )

    # Check if dataset is a numpy array.  We do this first since
    # pyvista_ndarray contains a VTK type that we don't want to
    # directly wrap.
    if isinstance(dataset, (np.ndarray, pv.pyvista_ndarray)):
        if (dataset.ndim == 1 and dataset.shape[0] == 3) or (
            dataset.ndim == 2 and dataset.shape[1] == 3  # type: ignore[ty:index-out-of-bounds]
        ):
            # `PolyData` raises for points that are not real numbers
            return pv.PolyData(cast('NDArray[_Scalar]', dataset))
        elif dataset.ndim == 3:
            mesh = pv.ImageData(dimensions=dataset.shape)
            if isinstance(dataset, pv.pyvista_ndarray):
                # this gets rid of pesky VTK reference since we're raveling this
                dataset = np.asarray(dataset)
            mesh['values'] = dataset.ravel(order='F')
            mesh.active_scalars_name = 'values'
            return mesh
        else:
            msg = (
                'NumPy array could not be wrapped. `pv.wrap` only supports '
                f'ndarray with shape (3,) or (N, 3) or (X, Y, Z). Got {dataset.shape}'
            )
            raise NotImplementedError(msg)

    # wrap VTK arrays as pyvista_ndarray
    if isinstance(dataset, _vtk.vtkDataArray):
        return pv.pyvista_ndarray(dataset)

    # Check if a dataset is a VTK type
    if hasattr(dataset, 'GetClassName'):
        key = dataset.GetClassName()  # type: ignore[ty:not-callable]
        try:
            wrapped_vtk: DataObject = pv._wrappers[key](dataset)  # type: ignore[ty:invalid-argument-type, ty:no-matching-overload]
        except KeyError:
            msg = f'VTK data type ({key}) is not currently supported by pyvista.'
            raise TypeError(msg)
        else:
            should_validate = pv.global_config.validate_on_wrap if validate is None else validate
            if should_validate:
                _warn_if_invalid_data(wrapped_vtk)
            return wrapped_vtk

    # wrap meshio
    if is_meshio_mesh(dataset):
        return from_meshio(cast('meshio.Mesh', dataset))

    # wrap trimesh
    if is_trimesh_mesh(dataset):
        return from_trimesh(cast('trimesh.Trimesh', dataset))

    # otherwise, flag tell the user we can't wrap this object
    msg = f'Unable to wrap ({type(dataset)}) into a pyvista type.'
    raise NotImplementedError(msg)


def is_pyvista_dataset(obj: Any) -> TypeIs[DataSet | MultiBlock | PartitionedDataSet]:
    """Return ``True`` if the object is a PyVista wrapped dataset.

    Parameters
    ----------
    obj : Any
        Any object to test.

    Returns
    -------
    bool
        ``True`` when the object is a :class:`pyvista.DataSet`.

    """
    return isinstance(obj, (pv.DataSet, pv.MultiBlock, pv.PartitionedDataSet))


def generate_plane(normal: VectorLikeFloat, origin: VectorLikeFloat) -> _vtk.vtkPlane:
    """Return a :vtk:`vtkPlane`.

    Parameters
    ----------
    normal : VectorLikeFloat
        Three item sequence representing the normal of the plane.

    origin : VectorLikeFloat
        Three item sequence representing the origin of the plane.

    Returns
    -------
    :vtk:`vtkPlane`
        VTK plane.

    """
    plane = _vtk.vtkPlane()
    # NORMAL MUST HAVE MAGNITUDE OF 1
    normal_ = _validation.validate_array3(normal, dtype_out=float, name='normal')
    normal_ = normal_ / np.linalg.norm(normal_)
    plane.SetNormal(*normal_)
    plane.SetOrigin(*origin)  # type: ignore[ty:no-matching-overload]
    return plane


def _validate_plane_origin_and_normal(  # noqa: PLR0917
    mesh: DataObject,
    origin: VectorLikeFloat | None,
    normal: VectorLikeFloat | _NormalsLiteral | None,
    plane: PolyData | None,
    default_normal: _NormalsLiteral,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    def _get_origin_and_normal_from_plane(
        plane_: PolyData,
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        _validation.check_instance(plane_, pv.PolyData, name='plane')

        if (dimensionality := plane_.dimensionality) != 2:
            msg = (
                f'The plane mesh must be planar. Got a non-planar mesh with dimensionality of '
                f'{dimensionality}.'
            )
            raise ValueError(msg)
        origin = plane_.points.mean(axis=0)
        normal = plane_.point_normals.mean(axis=0)
        return origin, normal

    if plane is not None:
        if normal is not None or origin is not None:
            msg = 'The `normal` and `origin` parameters cannot be set when `plane` is specified.'
            raise ValueError(msg)
        origin_, normal_ = _get_origin_and_normal_from_plane(plane)
    else:
        normal = default_normal if normal is None else normal
        normal = _NORMALS[normal.lower()] if isinstance(normal, str) else normal
        normal_ = _validation.validate_array3(normal, dtype_out=float, name='normal')

        # find center of data if origin not specified
        origin = mesh.center if origin is None else origin
        origin_ = _validation.validate_array3(origin, dtype_out=float, name='origin')
    if not np.any(normal_):
        msg = '`normal` must be a non-zero vector.'
        raise ValueError(msg)
    return origin_, normal_


# fmt: off
# ruff: disable[E501]
@overload
def axis_rotation(points: NDArray[np.floating], angle: float, *, inplace: Literal[False] = False, deg: bool = ..., axis: str = ...) -> NDArray[np.float64]: ...
@overload
def axis_rotation(points: NDArray[np.integer], angle: float, *, inplace: Literal[False] = False, deg: bool = ..., axis: str = ...) -> NDArray[np.float64]: ...
@overload
def axis_rotation(points: NDArray[np.floating], angle: float, *, inplace: Literal[True], deg: bool = ..., axis: str = ...) -> None: ...
@overload
def axis_rotation(points: NDArray[np.floating], angle: float, *, inplace: bool = ..., deg: bool = ..., axis: str = ...) -> NDArray[np.float64] | None: ...
# ruff: enable[E501]
# fmt: on
def axis_rotation(
    points: NDArray[np.floating | np.integer],
    angle: float,
    *,
    inplace: bool = False,
    deg: bool = True,
    axis: str = 'z',
) -> NDArray[np.float64] | None:
    """Rotate points by angle about an axis.

    Parameters
    ----------
    points : numpy.ndarray
        Array of points with shape ``(N, 3)``.

    angle : float
        Rotation angle.

    inplace : bool, default: False
        Updates points in-place while returning nothing.

    deg : bool, default: True
        If ``True``, the angle is interpreted as degrees instead of
        radians.

    axis : str, default: "z"
        Name of axis to rotate about. Valid options are ``'x'``, ``'y'``,
        and ``'z'``.

    Returns
    -------
    numpy.ndarray | None
        Rotated points as ``float64``, or ``None`` when ``inplace=True``.

    Examples
    --------
    Rotate a set of points by 90 degrees about the x-axis in-place.

    >>> import numpy as np
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> points = examples.load_airplane().points
    >>> points_orig = points.copy()
    >>> pv.axis_rotation(points, 90, axis='x', deg=True, inplace=True)
    >>> assert np.all(np.isclose(points[:, 0], points_orig[:, 0]))
    >>> assert np.all(np.isclose(points[:, 1], -points_orig[:, 2]))
    >>> assert np.all(np.isclose(points[:, 2], points_orig[:, 1]))

    """
    axis_ = _validation.check_contains(
        get_args(_AxisNameOptions), must_contain=axis.lower(), name='axis'
    )
    axis_to_vec = {'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1)}
    rot_mat = transformations.axis_angle_rotation(axis_to_vec[axis_], angle, deg=deg)
    if inplace:
        transformations.apply_transformation_to_points(
            rot_mat, cast('NDArray[np.floating]', points), inplace=True
        )
        return None
    return cast(
        'NDArray[np.float64]', transformations.apply_transformation_to_points(rot_mat, points)
    )


def is_inside_bounds(
    point: float | VectorLikeFloat,
    bounds: VectorLikeFloat,
) -> bool:
    """Check if a point is inside a set of bounds.

    This is implemented through recursion so that this is N-dimensional.

    Parameters
    ----------
    point : float | VectorLikeFloat
        Three item Cartesian point (that is, ``[x, y, z]``).

    bounds : VectorLikeFloat
        Six item bounds in the form of ``(x_min, x_max, y_min, y_max, z_min, z_max)``.

    Returns
    -------
    bool
        ``True`` when ``point`` is inside ``bounds``.

    """
    if isinstance(point, (int, float)):
        point = [point]
    if not isinstance(point, (np.ndarray, Sequence)):
        msg = f'Unknown input data type ({type(point)}).'  # type: ignore[unreachable]
        raise TypeError(msg)
    if len(bounds) < 2 * len(point) or len(bounds) % 2 != 0:
        msg = 'Bounds mismatch point dimensionality'
        raise ValueError(msg)
    return _is_inside_bounds(deque(point), deque(bounds))


def _is_inside_bounds(
    point: deque[float | _NumericScalar],
    bounds: deque[float | _NumericScalar],
) -> bool:
    """Recursively check if a point is inside a set of bounds."""
    if len(point) < 1:
        return True
    p = point.popleft()
    lower, upper = bounds.popleft(), bounds.popleft()
    if lower <= p <= upper:
        return _is_inside_bounds(point, bounds)
    return False
