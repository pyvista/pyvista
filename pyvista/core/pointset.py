"""Sub-classes and wrappers for :vtk:`vtkPointSet`."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Sequence
import contextlib
import functools
from pathlib import Path
import re
import textwrap
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import Literal
from typing import NoReturn
from typing import cast
from typing import overload

import numpy as np
import pyvista_validation as _validation
from pyvista_validation.check import _is_integer

import pyvista as pv
from pyvista import _vtk
from pyvista._version import _is_deprecation_due
from pyvista._warn_external import warn_external
from pyvista.core._vtk_utilities import _SUPPORTS_ORIENTED_POLYHEDRON_FACES
from pyvista.core._vtk_utilities import _SUPPORTS_POLYHEDRON_FACE_CELL_ARRAYS
from pyvista.core.errors import PyVistaDeprecationWarning
from pyvista.core.errors import VTKVersionError

from ._structured_data import _StructuredDataMixin
from .cell import CellArray
from .cell import _get_connectivity
from .cell import _get_connectivity_array
from .cell import _get_irregular_cells
from .cell import _get_offset_array
from .cell import _get_offsets
from .cell import _get_regular_cells
from .cell import _invalid_polyhedron_face_streams
from .cell import _make_cell_array
from .celltype import CellType
from .dataset import DataSet
from .errors import CellSizeError
from .errors import PointSetCellOperationError
from .errors import PointSetDimensionReductionError
from .errors import PointSetNotSupported
from .filters import DataSetFilters
from .filters import PolyDataFilters
from .filters import StructuredGridFilters
from .filters import UnstructuredGridFilters
from .filters import _get_output
from .utilities.arrays import convert_array
from .utilities.cells import _get_regular_cells_from_dict
from .utilities.cells import create_mixed_cells
from .utilities.cells import get_mixed_cells
from .utilities.cells import numpy_to_idarr
from .utilities.fileio import _CompressionOptions
from .utilities.fileio import _map_extensions
from .utilities.fileio import get_ext
from .utilities.misc import _wraps
from .utilities.misc import abstract_class
from .utilities.points import vtk_points
from .utilities.writer import _HDF_WRITERS
from .utilities.writer import BaseWriter
from .utilities.writer import EnSightWriter
from .utilities.writer import HoudiniPolyDataWriter
from .utilities.writer import IVWriter
from .utilities.writer import OBJWriter
from .utilities.writer import PLYWriter
from .utilities.writer import PolyDataWriter
from .utilities.writer import SimplePointsWriter
from .utilities.writer import STLWriter
from .utilities.writer import StructuredGridWriter
from .utilities.writer import UnstructuredGridWriter
from .utilities.writer import XMLPolyDataWriter
from .utilities.writer import XMLStructuredGridWriter
from .utilities.writer import XMLUnstructuredGridWriter
from .utilities.writer_registry import _get_ext_handler as _get_writer_ext_handler

if TYPE_CHECKING:
    from typing import Any
    from typing import Self

    from numpy.typing import NDArray

    from pyvista.core._typing_core import _Real

    from ._typing_core import ArrayLikeFloat
    from ._typing_core import ArrayLikeInt
    from ._typing_core import BoundsTuple
    from ._typing_core import CellArrayLike
    from ._typing_core import CellsLike
    from ._typing_core import MatrixLikeFloat
    from ._typing_core import MatrixLikeInt
    from ._typing_core import VectorLikeBool
    from ._typing_core import VectorLikeFloat
    from ._typing_core import VectorLikeInt
    from ._typing_core import _GenericT
    from ._typing_core import _NumericArray
    from .filters.data_object import _NestedMeshValidationFields
    from .pyvista_ndarray import pyvista_ndarray
    from .utilities.cells import _CellsDictValue


DEFAULT_INPLACE_WARNING = (
    'You did not specify a value for `inplace` and the default value will '
    'be changing to `False` in future versions for point-based meshes (e.g., '
    '`PolyData`). Please make sure you are not assuming this to be an inplace '
    'operation.'
)


@abstract_class
class _PointSetBase(DataSet):
    """PyVista's equivalent of :vtk:`vtkPointSet`.

    This holds methods common to PolyData and UnstructuredGrid.

    .. note::
        This class is a private internal implementation detail. It is documented
        solely so that its public members, which are inherited by public classes,
        are visible in the documentation.

    """

    _WRITERS: ClassVar[dict[str, type[BaseWriter]]] = _map_extensions(SimplePointsWriter)

    def center_of_mass(self, *, scalars_weight: bool = False) -> NDArray[np.float64]:
        """Return the coordinates for the center of mass of the mesh.

        Parameters
        ----------
        scalars_weight : bool, default: False
            Flag for using the mesh scalars as weights.

        Returns
        -------
        numpy.ndarray
            Coordinates for the center of mass.

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Sphere(center=(1, 1, 1))
        >>> mesh.center_of_mass()
        array([1., 1., 1.])

        """
        alg = _vtk.vtkCenterOfMass()
        alg.SetInputDataObject(self)
        alg.SetUseScalarsAsWeights(scalars_weight)
        alg.Update()
        return np.array(alg.GetCenter())

    def shallow_copy(self, to_copy: DataSet) -> None:  # type: ignore[override]
        """Create a shallow copy from a different dataset into this one.

        This method mutates this dataset and returns ``None``.

        Parameters
        ----------
        to_copy : pyvista.DataSet
            Data object to perform the shallow copy from.

        """
        # Set default points if needed
        if not to_copy.GetPoints():
            to_copy.SetPoints(_vtk.vtkPoints())
        DataSet.shallow_copy(self, cast('_vtk.vtkDataObject', to_copy))

    def points_to_double(self) -> Self:
        """Convert the points datatype to double precision.

        Returns
        -------
        pyvista.PointSet
            Pointset with points in double precision.

        Notes
        -----
        This operates in place.

        .. warning::

            Converting up does not recover precision that has already been lost. If a
            filter computed in single precision, its output holds single-precision
            values whatever dtype they are given afterwards. See
            :attr:`pyvista.core.config.Config.points_dtype` for finding out where that
            happens.

        See Also
        --------
        points_to_single

        :attr:`pyvista.core.config.Config.points_dtype`
            Set the points dtype for a whole session instead of one mesh.

        Examples
        --------
        Create a mesh that has points of the type ``float32`` and
        convert the points to ``float64``.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> mesh.points.dtype
        dtype('float32')
        >>> _ = mesh.points_to_double()
        >>> mesh.points.dtype
        dtype('float64')

        """
        if self.points.dtype != np.double:
            self.points = self.points.astype(np.double)
        return self

    def points_to_single(self) -> Self:
        """Convert the points datatype to single precision.

        .. versionadded:: 0.49

        Returns
        -------
        pyvista.PointSet
            Pointset with points in single precision.

        Notes
        -----
        This operates in place.

        See Also
        --------
        points_to_double

        :attr:`pyvista.core.config.Config.points_dtype`
            Set the points dtype for a whole session instead of one mesh.

        Examples
        --------
        Create a mesh that has points of the type ``float64`` and
        convert the points to ``float32``.

        >>> import pyvista as pv
        >>> mesh = pv.PolyData([[0.0, 0.0, 0.0]])
        >>> mesh.points.dtype
        dtype('float64')
        >>> _ = mesh.points_to_single()
        >>> mesh.points.dtype
        dtype('float32')

        """
        if self.points.dtype != np.single:
            self.points = self.points.astype(np.single)
        return self


class PointSet(_PointSetBase, _vtk.vtkPointSet):
    """Concrete class for storing a set of points.

    This is a concrete class representing a set of points that specifies the
    interface for datasets that explicitly use "point" arrays to represent
    geometry. This class is useful for improving the performance of filters on
    point clouds, but not plotting.

    For further details see :vtk:`vtkPointSet`.

    Parameters
    ----------
    var_inp : PointSet, :vtk:`vtkPointSet`, MatrixLikeFloat, optional
        Flexible input type. Can be a :vtk:`vtkPointSet`, in which case
        this PointSet object will be copied if ``deep=True`` and will
        be a shallow copy if ``deep=False``.

        List, NumPy array, or sequence containing point locations. Must be an
        ``(N, 3)`` array of points.

    deep : bool, default: False
        Whether to copy the input ``points``, or to create a PointSet from them
        without copying them. Setting ``deep=True`` ensures that the original
        arrays can be modified outside the mesh without affecting the
        mesh.

    force_float : bool, default: True
        Casts the datatype to ``float32`` if points datatype is non-float. Set
        this to ``False`` to allow non-float types, though this may lead to
        truncation of intermediate floats when transforming datasets.

    validate : bool | MeshValidationFields | sequence[MeshValidationFields], default: False
        Validate the mesh using :meth:`~pyvista.DataObjectFilters.validate_mesh` after
        initialization. Set this to ``True`` to validate all fields, or specify any
        combination of fields allowed by ``validate_mesh``.

        .. versionadded:: 0.47

    Examples
    --------
    Create a simple point cloud of 10 points from a NumPy array.

    >>> import numpy as np
    >>> import pyvista as pv
    >>> rng = np.random.default_rng(seed=0)
    >>> points = rng.random((10, 3))
    >>> pset = pv.PointSet(points)

    Plot the pointset. Note: this casts to a :class:`pyvista.PolyData`
    internally when plotting.

    >>> pset.plot(point_size=10)

    """

    def __init__(
        self,
        var_inp: PointSet | _vtk.vtkPointSet | MatrixLikeFloat | VectorLikeFloat | None = None,
        *,
        deep: bool = False,
        force_float: bool = True,
        validate: bool | _NestedMeshValidationFields = False,
    ) -> None:
        """Initialize the pointset."""
        super().__init__()

        if var_inp is None:
            return
        elif isinstance(var_inp, _vtk.vtkPointSet):
            if deep:
                self.deep_copy(var_inp)
            else:
                self.shallow_copy(var_inp)  # type: ignore[arg-type]
        else:
            self.SetPoints(vtk_points(var_inp, deep=deep, force_float=force_float))

        if validate:
            self._validate_mesh(validate)

    def __repr__(self) -> str:
        """Return the standard representation."""
        return DataSet.__repr__(self)

    def __str__(self) -> str:
        """Return the standard str representation."""
        return DataSet.__str__(self)

    def cast_to_polydata(self, *, deep: bool = True) -> PolyData:
        """Cast this dataset to polydata.

        Parameters
        ----------
        deep : bool, deep: True
            Whether to copy the pointset points, or to create a PolyData
            without copying them. Setting ``deep=True`` ensures that the
            original arrays can be modified outside the PolyData without
            affecting the PolyData.

        Returns
        -------
        pyvista.PolyData
            PointSet cast to a ``pyvista.PolyData``.

        """
        pdata = PolyData(self.points, deep=deep)
        if deep:
            pdata.point_data.update(self.point_data)  # update performs deep copy
        else:
            for key, value in self.point_data.items():
                pdata.point_data[key] = value
        if deep:
            pdata.GetFieldData().DeepCopy(self.GetFieldData())
        else:
            pdata.GetFieldData().ShallowCopy(self.GetFieldData())
        pdata._sync_user_dict()
        return pdata

    def cast_to_unstructured_grid(self) -> UnstructuredGrid:
        """Cast this dataset to :class:`pyvista.UnstructuredGrid`.

        A deep copy of the points and point data is made.

        Returns
        -------
        pyvista.UnstructuredGrid
            Dataset cast to a :class:`pyvista.UnstructuredGrid`.

        Examples
        --------
        Cast a :class:`pyvista.PointSet` to a
        :class:`pyvista.UnstructuredGrid`.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> mesh = examples.download_cloud_dark_matter()
        >>> type(mesh)
        <class 'pyvista.core.pointset.PointSet'>
        >>> grid = mesh.cast_to_unstructured_grid()
        >>> type(grid)
        <class 'pyvista.core.pointset.UnstructuredGrid'>

        """
        return self.cast_to_polydata(deep=False).cast_to_unstructured_grid()

    @functools.wraps(DataSet.plot)
    def plot(self, *args, **kwargs) -> Any:  # numpydoc ignore=RT01,PR01
        """Cast to PolyData and plot."""
        pdata = self.cast_to_polydata(deep=False)
        kwargs.setdefault('style', 'points')
        return pdata.plot(*args, **kwargs)

    @_wraps(DataSetFilters.threshold)
    def threshold(self, *args, **kwargs) -> PointSet:  # type: ignore[override]  # numpydoc ignore=RT01,PR01
        """Cast to PolyData and threshold.

        Need this because cell-wise operations fail for PointSets.
        """
        return self.cast_to_polydata(deep=False).threshold(*args, **kwargs).cast_to_pointset()

    @_wraps(DataSetFilters.threshold_percent)
    def threshold_percent(self, *args, **kwargs) -> PointSet:  # type: ignore[override]  # numpydoc ignore=RT01,PR01
        """Cast to PolyData and threshold.

        Need this because cell-wise operations fail for PointSets.
        """
        return (
            self.cast_to_polydata(deep=False).threshold_percent(*args, **kwargs).cast_to_pointset()
        )

    @_wraps(DataSetFilters.explode)
    def explode(self, *args, **kwargs) -> PointSet:  # type: ignore[override]  # numpydoc ignore=RT01,PR01
        """Cast to PolyData and explode.

        The explode filter relies on cells.

        """
        return self.cast_to_polydata(deep=False).explode(*args, **kwargs).cast_to_pointset()

    @_wraps(DataSetFilters.delaunay_3d)
    def delaunay_3d(self, *args, **kwargs) -> UnstructuredGrid:  # numpydoc ignore=RT01,PR01
        """Cast to PolyData and run delaunay_3d."""
        return self.cast_to_polydata(deep=False).delaunay_3d(*args, **kwargs)

    @_wraps(PolyDataFilters.reconstruct_surface)
    def reconstruct_surface(self, *args, **kwargs) -> PolyData:  # numpydoc ignore=RT01,PR01
        """Cast to PolyData and reconstruct the surface."""
        return self.cast_to_polydata(deep=False).reconstruct_surface(*args, **kwargs)

    def save(
        self,
        filename: Path | str,
        *,
        binary: bool = True,
        texture: NDArray[np.uint8] | str | None = None,
        compression: _CompressionOptions = 'zlib',
        **writer_kwargs: Any,
    ) -> None:  # numpydoc ignore=PR01
        """Save this point set to file.

        See :meth:`pyvista.DataObject.save` for the parameters.

        .. deprecated:: 0.50
            Saving to ``.xyz`` is deprecated. Use ``.txt`` for the same
            plain list of points.

        """
        file_ext = get_ext(Path(filename).expanduser())
        if file_ext == '.xyz' and _get_writer_ext_handler(file_ext) is None:
            warn_external(
                'Saving a PointSet to `.xyz` is deprecated, since `.xyz` is the PLOT3D '
                'grid extension. Use `.txt` for the same plain list of points.',
                PyVistaDeprecationWarning,
            )
            if _is_deprecation_due((0, 53)):  # pragma: no cover
                msg = 'Convert this deprecation warning into an error.'
                raise RuntimeError(msg)
            if pv.version_info >= (0, 54):  # pragma: no cover
                msg = "Remove '.xyz' from the PointSet writers."
                raise RuntimeError(msg)
        super().save(
            filename,
            binary=binary,
            texture=texture,
            compression=compression,
            **writer_kwargs,
        )

    @property
    def area(self) -> float:  # numpydoc ignore=RT01
        """Return 0.0 since a PointSet has no area."""
        return 0.0

    @property
    def volume(self) -> float:  # numpydoc ignore=RT01
        """Return 0.0 since a PointSet has no volume."""
        return 0.0

    def contour(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise dimension reducing operations are not supported."""
        msg = 'Contour and other dimension reducing filters are not supported on PointSets'
        raise PointSetNotSupported(msg)

    def cell_data_to_point_data(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise PointSets do not have cells."""
        msg = 'PointSets contain no cells or cell data.'
        raise PointSetNotSupported(msg)

    def point_data_to_cell_data(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise PointSets do not have cells."""
        msg = 'PointSets contain no cells or cell data.'
        raise PointSetNotSupported(msg)

    def ctp(self, *args, **kwargs) -> NoReturn:  # numpydoc ignore=PR01
        """Raise PointSets do not have cells."""
        self.cell_data_to_point_data(*args, **kwargs)

    def ptc(self, *args, **kwargs) -> NoReturn:  # numpydoc ignore=PR01
        """Raise PointSets do not have cells."""
        self.point_data_to_cell_data(*args, **kwargs)

    def triangulate(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise cell operations are not supported."""
        raise PointSetCellOperationError

    def decimate_boundary(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise cell operations are not supported."""
        raise PointSetCellOperationError

    def streamlines_evenly_spaced_2D(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002, N802  # numpydoc ignore=PR01
        """Raise cell operations are not supported."""
        raise PointSetCellOperationError

    def streamlines(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise cell operations are not supported."""
        raise PointSetCellOperationError

    def streamlines_from_source(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise cell operations are not supported."""
        raise PointSetCellOperationError

    def find_cells_along_line(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise cell operations are not supported."""
        raise PointSetCellOperationError

    def tessellate(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise cell operations are not supported."""
        raise PointSetCellOperationError

    def slice(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise dimension reducing operations are not supported."""
        raise PointSetDimensionReductionError

    def slice_along_axis(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise dimension reducing operations are not supported."""
        raise PointSetDimensionReductionError

    def slice_along_line(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise dimension reducing operations are not supported."""
        raise PointSetDimensionReductionError

    def slice_implicit(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise dimension reducing operations are not supported."""
        raise PointSetDimensionReductionError

    def slice_orthogonal(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise dimension reducing operations are not supported."""
        raise PointSetDimensionReductionError

    def shrink(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise cell operations are not supported."""
        raise PointSetCellOperationError

    def separate_cells(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise cell operations are not supported."""
        raise PointSetCellOperationError

    def remove_cells(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise cell operations are not supported."""
        raise PointSetCellOperationError

    def point_is_inside_cell(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise cell operations are not supported."""
        raise PointSetCellOperationError

    def extract_surface(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise extract surface are not supported."""
        raise PointSetCellOperationError

    def extract_geometry(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise extract geometry are not supported.

        ..deprecated:: 0.47

        """
        warn_external(
            '`extract_geometry` is deprecated. Use `extract_surface(algorithm=None)` instead.',
            PyVistaDeprecationWarning,
        )
        if _is_deprecation_due((0, 50)):  # pragma: no cover
            msg = 'Convert this deprecation warning into an error.'
            raise RuntimeError(msg)
        if pv.version_info >= (0, 53):  # pragma: no cover
            msg = 'Remove this deprecated filter.'
            raise RuntimeError(msg)
        raise PointSetCellOperationError

    def extract_cells(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise, since a point cloud has no cells."""
        raise PointSetCellOperationError

    def surface_indices(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise, since a point cloud has no cells."""
        raise PointSetCellOperationError

    def compute_boundary_mesh_quality(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise, since a point cloud has no cells."""
        raise PointSetCellOperationError

    def extract_cells_by_type(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise, since a point cloud has no cells."""
        raise PointSetCellOperationError

    def voxelize(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise, since a point cloud has no cells."""
        raise PointSetCellOperationError

    def voxelize_binary_mask(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise, since a point cloud has no cells."""
        raise PointSetCellOperationError

    def voxelize_rectilinear(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise, since a point cloud has no cells."""
        raise PointSetCellOperationError

    def cell_validator(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise cell operations are not supported."""
        raise PointSetCellOperationError

    def extract_all_edges(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise extract all edges are not supported."""
        raise PointSetCellOperationError

    def compute_cell_sizes(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise extract all edges are not supported."""
        raise PointSetCellOperationError

    def cell_quality(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002  # numpydoc ignore=PR01
        """Raise extract all edges are not supported."""
        raise PointSetCellOperationError

    def _dataset_cell_quality(self, *args, **kwargs) -> NoReturn:  # noqa: ARG002
        """Raise cell operations are not supported.

        This backs ``cell_quality`` when applied to a block within a
        :class:`~pyvista.MultiBlock` via ``generic_filter``, which dispatches
        per-block rather than through the public ``cell_quality`` method.
        """
        raise PointSetCellOperationError


class PolyData(_PointSetBase, PolyDataFilters, _vtk.vtkPolyData):
    """Dataset consisting of surface geometry (for example, vertices, lines, and polygons).

    The surface geometry is defined by its :attr:`~pyvista.DataSet.points` and four separate
    cell connectivity arrays:

    - :attr:`verts` for 0-dimensional :attr:`~pyvista.CellType.VERTEX` and
      :attr:`~pyvista.CellType.POLY_VERTEX` cells.
    - :attr:`lines` for 1-dimensional :attr:`~pyvista.CellType.LINE` and
      :attr:`~pyvista.CellType.POLY_LINE` cells.
    - :attr:`faces` for 2-dimensional :attr:`~pyvista.CellType.TRIANGLE`,
      :attr:`~pyvista.CellType.QUAD`, and :attr:`~pyvista.CellType.POLYGON` cells.
    - :attr:`strips` for 2-dimensional :attr:`~pyvista.CellType.TRIANGLE_STRIP` cells.

    Cell types can be mixed, and any combination of cell connectivity arrays may be specified.

    :class:`~pyvista.PolyData` can be initialized in several ways:

    - Create an empty mesh
    - Initialize from a :vtk:`vtkPolyData`
    - Using points only
    - Using points with ``verts``, faces, lines, and/or strips
    - From a file

    If a points array is provided with no cell connectivity, the :attr:`verts` connectivity is
    populated by default, and each point is automatically associated with a single
    :attr:`~pyvista.CellType.VERTEX` to create a point cloud where :attr:`n_verts` equals
    :attr:`~pyvista.DataSet.n_points`.

    Parameters
    ----------
    var_inp : PolyData, :vtk:`vtkPolyData`, str, sequence, optional
        Flexible input type. Can be a :vtk:`vtkPolyData`, in which case
        this PolyData object will be copied if ``deep=True`` and will
        be a shallow copy if ``deep=False``.

        Also accepts a path, which may be local path as in
        ``'my_mesh.stl'`` or global path like ``'/tmp/my_mesh.ply'``
        or ``'C:/Users/user/my_mesh.ply'``.

        Otherwise, this must be a points array or list containing one
        or more points. Each point must have 3 dimensions. If
        ``faces``, ``lines``, ``strips``, and ``verts`` are all
        ``None``, then the ``PolyData`` object will be created with
        vertex cells with ``n_verts`` equal to the number of ``points``.

    faces : CellArrayLike, optional
        Connectivity of polygonal :attr:`faces`. Can be either a padded connectivity
        array or an explicit cell array object.

        In the padded array format, faces must contain padding
        indicating the number of points in the face. For example, the
        two faces ``[10, 11, 12]`` and ``[20, 21, 22, 23]`` will be
        represented as ``[3, 10, 11, 12, 4, 20, 21, 22, 23]``. This
        lets you have an arbitrary number of points per face.

    lines : CellArrayLike, optional
        Connectivity of :attr:`lines`. Like ``faces``, this can be either a padded
        connectivity array or an explicit cell array object. The padded
        array format requires padding indicating the number of points in
        a line segment. For example, the two line segments ``[0, 1]``
        and ``[1, 2, 3, 4]`` will be represented as
        ``[2, 0, 1, 4, 1, 2, 3, 4]``.

    strips : CellArrayLike optional
        Connectivity of triangle :attr:`strips`. Triangle strips require an
        initial triangle, and the following points of the strip. Each
        triangle is built with the new point and the two previous
        points.

        Just as in ``lines`` and ``faces``, this connectivity can be
        specified as either a padded array or an explicit cell array
        object. The padded array requires a padding indicating the
        number of points. For example, a single triangle strip of the 10
        point indices ``[0, 1, 2, 3, 6, 7, 4, 5, 0, 1]`` requires
        padding of ``10`` and should be input as
        ``[10, 0, 1, 2, 3, 6, 7, 4, 5, 0, 1]``.

    deep : bool, optional
        Whether to copy the inputs, or to create a mesh from them
        without copying them. Setting ``deep=True`` ensures that the
        original arrays can be modified outside the mesh without
        affecting the mesh. Default is ``False``.

    force_ext : str, optional
        If initializing from a file, force the reader to treat the
        file as if it had this extension as opposed to the one in the
        file.

    force_float : bool, optional
        Casts the datatype to ``float32`` if points datatype is
        non-float. Default ``True``. Set this to ``False`` to allow
        non-float types, though this may lead to truncation of
        intermediate floats when transforming datasets.

    verts : CellArrayLike, optional
        The :attr:`verts` connectivity. Like ``faces``, ``lines``, and
        ``strips`` this can be supplied as either a padded array or an
        explicit cell array object. In the padded array format,
        the padding indicates the number of vertices in each cell. For
        example, ``[1, 0, 1, 1, 1, 2]`` indicates three vertex cells
        each with one point, and ``[2, 0, 1, 2, 2, 3]`` indicates two
        polyvertex cells each with two points.

    validate : bool | MeshValidationFields | sequence[MeshValidationFields], default: False
        Validate the mesh using :meth:`~pyvista.DataObjectFilters.validate_mesh` after
        initialization. Set this to ``True`` to validate all fields, or specify any
        combination of fields allowed by ``validate_mesh``.

        .. versionadded:: 0.47

    See Also
    --------
    pyvista.PolyData.from_regular_faces
    pyvista.PolyData.from_irregular_faces

    Examples
    --------
    .. autoopengraph_thumbnail:: 3

    >>> import vtk
    >>> import numpy as np
    >>> from pyvista import examples
    >>> import pyvista as pv

    Seed random number generator for reproducible plots

    >>> rng = np.random.default_rng(seed=0)

    Create an empty mesh.

    >>> mesh = pv.PolyData()

    Initialize from a :vtk:`vtkPolyData` object.

    >>> vtkobj = vtk.vtkPolyData()
    >>> mesh = pv.PolyData(vtkobj)

    Initialize from just points, creating vertices

    >>> points = np.array([[0, 0, 0], [1, 0, 0], [1, 0.5, 0], [0, 0.5, 0]])
    >>> mesh = pv.PolyData(points)

    Initialize from points and faces, creating polygonal faces.

    >>> faces = np.hstack([[3, 0, 1, 2], [3, 0, 3, 2]])
    >>> mesh = pv.PolyData(points, faces)

    Initialize from points and lines.

    >>> lines = np.hstack([[2, 0, 1], [2, 1, 2]])
    >>> mesh = pv.PolyData(points, lines=lines)

    Initialize from points and triangle strips.

    >>> strips = np.hstack([[4, 0, 1, 3, 2]])
    >>> mesh = pv.PolyData(points, strips=strips)

    It is also possible to create with multiple cell types.

    >>> verts = [1, 0]
    >>> lines = [2, 1, 2]
    >>> mesh = pv.PolyData(points, verts=verts, lines=lines)

    Initialize from a filename.

    >>> mesh = pv.PolyData(examples.antfile)

    Construct a set of random line segments using a ``pv.CellArray``.
    Because every line in this example has the same size, in this case
    two points, we can use ``pv.CellArray.from_regular_cells`` to
    construct the ``lines`` cell array. This is the most efficient
    method to construct a cell array.

    >>> n_points = 20
    >>> n_lines = n_points // 2
    >>> points = rng.random((n_points, 3))
    >>> lines = rng.integers(low=0, high=n_points, size=(n_lines, 2))
    >>> mesh = pv.PolyData(points, lines=pv.CellArray.from_regular_cells(lines))
    >>> mesh.cell_data['line_idx'] = np.arange(n_lines)
    >>> mesh.plot(scalars='line_idx')

    Construct a set of random triangle strips using a ``pv.CellArray``.
    Because each strip in this example can have a different number
    of points, we use ``pv.CellArray.from_irregular_cells`` to construct
    the ``strips`` cell array.

    >>> n_strips = 4
    >>> n_verts_per_strip = rng.integers(low=3, high=7, size=n_strips)
    >>> n_points = 10 * sum(n_verts_per_strip)
    >>> points = rng.random((n_points, 3))
    >>> strips = [
    ...     rng.integers(low=0, high=n_points, size=nv) for nv in n_verts_per_strip
    ... ]
    >>> mesh = pv.PolyData(
    ...     points, strips=pv.CellArray.from_irregular_cells(strips)
    ... )
    >>> mesh.cell_data['strip_idx'] = np.arange(n_strips)
    >>> mesh.plot(show_edges=True, scalars='strip_idx')

    Construct a mesh reusing the ``faces`` ``pv.CellArray`` from another
    mesh. The VTK methods ``GetPolys``, ``GetLines``, ``GetStrips``, and
    ``GetVerts`` return the underlying ``CellArray`` objects for the ``faces``,
    ``lines``, ``strips``, and ``verts`` properties respectively.
    Reusing cell arrays like this can be a performance optimization for
    large meshes because it avoids allocating new arrays.

    >>> small_sphere = pv.Sphere().compute_normals()
    >>> inflated_points = (
    ...     small_sphere.points + 0.1 * small_sphere.point_data['Normals']
    ... )
    >>> larger_sphere = pv.PolyData(inflated_points, faces=small_sphere.GetPolys())
    >>> pl = pv.Plotter()
    >>> _ = pl.add_mesh(small_sphere, color='red', show_edges=True)
    >>> _ = pl.add_mesh(larger_sphere, color='blue', opacity=0.3, show_edges=True)
    >>> pl.show()

    """

    _WRITERS: ClassVar[dict[str, type[BaseWriter]]] = _map_extensions(
        HoudiniPolyDataWriter,
        IVWriter,
        OBJWriter,
        PLYWriter,
        PolyDataWriter,
        STLWriter,
        XMLPolyDataWriter,
        *_HDF_WRITERS,
    )

    def __init__(
        self,
        var_inp: PolyData
        | _vtk.vtkPolyData
        | str
        | Path
        | MatrixLikeFloat
        | VectorLikeFloat
        | None = None,
        faces: CellArrayLike | None = None,
        *,
        lines: CellArrayLike | None = None,
        strips: CellArrayLike | None = None,
        deep: bool = False,
        force_ext: str | None = None,
        force_float: bool = True,
        verts: CellArrayLike | None = None,
        validate: bool | _NestedMeshValidationFields = False,
    ) -> None:
        """Initialize the polydata."""
        local_parms = locals()
        super().__init__()

        # allow empty input
        if var_inp is None:
            return

        # filename
        opt_kwarg = ['faces', 'lines']
        if isinstance(var_inp, (str, Path)):
            for kwarg in opt_kwarg:
                if local_parms[kwarg]:
                    msg = 'No other arguments should be set when first parameter is a string'
                    raise ValueError(msg)
            self._from_file(var_inp, force_ext=force_ext)  # is filename
            if validate:
                self._validate_mesh(validate)
            return

        # PolyData-like
        if isinstance(var_inp, _vtk.vtkPolyData):
            for kwarg in opt_kwarg:
                if local_parms[kwarg]:
                    msg = 'No other arguments should be set when first parameter is a PolyData'
                    raise ValueError(msg)
            if deep:
                self.deep_copy(var_inp)
            else:
                self.shallow_copy(var_inp)  # type: ignore[arg-type]
            if validate:
                self._validate_mesh(validate)
            return

        # First parameter is points
        if isinstance(var_inp, (np.ndarray, list, _vtk.vtkDataArray)):
            self.SetPoints(vtk_points(var_inp, deep=deep, force_float=force_float))

        else:
            msg = f"""
                Invalid Input type:

                Expected first argument to be either a:
                - vtkPolyData
                - pyvista.PolyData
                - numeric numpy.ndarray (1 or 2 dimensions)
                - List (flat or nested with 3 points per vertex)
                - vtkDataArray

                Instead got: {type(var_inp)}"""
            raise TypeError(textwrap.dedent(msg.strip('\n')))

        # At this point, points have been setup, add faces and/or lines
        if faces is lines is strips is verts is None:
            # one cell per point (point cloud case)
            verts = self._make_vertex_cells(self.n_points)

        for k, v in (('verts', verts), ('strips', strips), ('faces', faces), ('lines', lines)):
            if v is None:
                continue

            # These properties can be supplied as either arrays or pre-constructed `CellArray`s
            if not isinstance(v, _vtk.vtkCellArray):
                try:
                    v = CellArray(v)  # noqa: PLW2901
                except CellSizeError as err:
                    # Raise an additional error so user knows which property triggered the error
                    msg = f'`{k}` cell array size is invalid.'
                    raise CellSizeError(msg) from err

            setattr(self, k, v)

        if validate:
            self._validate_mesh(validate)

    def _post_file_load_processing(self) -> None:
        """Execute after loading a PolyData from file."""
        # When loading files with just point arrays, create and
        # set the polydata vertices
        if self.n_points > 0 and self.n_cells == 0:
            self.verts = self._make_vertex_cells(self.n_points)

    def __repr__(self) -> str:
        """Return the standard representation."""
        return DataSet.__repr__(self)

    def __str__(self) -> str:
        """Return the standard str representation."""
        return DataSet.__str__(self)

    @staticmethod
    def _make_vertex_cells(npoints: int) -> CellArray:
        connectivity = cast(
            'NDArray[np.signedinteger]', np.arange(npoints, dtype=pv.ID_TYPE).reshape(-1, 1)
        )
        return CellArray.from_regular_cells(connectivity)

    @property
    def verts(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return or set the vertex padded connectivity array.

        Like all padded VTK connectivity arrays, the array is structured as::

           [n0, p0_0, p0_1, ..., p0_n, n1, p1_0, p1_1, ..., p1_n, ...]

        where ``n0`` is the number of points in vertex 0, and ``pX_Y`` is
        point Y in vertex X.

        Vertices can be a single :attr:`~pyvista.CellType.VERTEX` cell with connectivity
        to a single point, or a :attr:`~pyvista.CellType.POLY_VERTEX` with connectivity
        to multiple points.

        For example, a single vertex and polyvertex with five points might be represented as::

           [1, 0, 5, 3, 2, 4, 1, 5]

        Where the two separate vertex cells are ``[1, 0]`` and ``[5, 3, 2, 4, 1, 5]``.

        See Also
        --------
        n_verts
        lines, faces, strips
            Padded connectivity arrays for other :class:`~pyvista.PolyData` cell types.

        Returns
        -------
        numpy.ndarray
            Array of vertex cell connectivity.

        Examples
        --------
        Create a point cloud polydata and return the vertex cells.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> rng = np.random.default_rng(seed=0)
        >>> points = rng.random((5, 3))
        >>> pdata = pv.PolyData(points)
        >>> pdata.verts
        array([1, 0, 1, 1, 1, 2, 1, 3, 1, 4]...)

        Set vertex cells. Note how the mesh plots both the surface
        mesh and the additional vertices in a single plot.

        >>> mesh = pv.Plane(i_resolution=3, j_resolution=3)
        >>> mesh.verts = np.vstack(
        ...     (
        ...         np.ones(mesh.n_points, dtype=np.int64),
        ...         np.arange(mesh.n_points),
        ...     )
        ... ).T
        >>> mesh.plot(
        ...     color='lightblue',
        ...     render_points_as_spheres=True,
        ...     point_size=60,
        ... )

        Vertex cells can also be set to a ``CellArray``. The following
        ``verts`` assignment is equivalent to the one above.

        >>> mesh.verts = pv.CellArray.from_regular_cells(
        ...     np.arange(mesh.n_points).reshape((-1, 1))
        ... )

        """
        self.GetVerts().ExportLegacyFormat(arr := _vtk.vtkIdTypeArray())
        return _vtk.vtk_to_numpy(arr)

    @verts.setter
    def verts(self, verts: CellArrayLike) -> None:
        if isinstance(verts, _vtk.vtkCellArray):
            self.SetVerts(verts)
        else:
            self.SetVerts(CellArray(verts))

    @property
    def lines(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the lines connectivity array.

        Like all padded VTK connectivity arrays, the array is structured as::

           [n0, p0_0, p0_1, ..., p0_n, n1, p1_0, p1_1, ..., p1_n, ...]

        where ``n0`` is the number of points in line 0, and ``pX_Y`` is
        point Y in line X.

        Lines can be a single :attr:`~pyvista.CellType.LINE` cell with connectivity
        to two points, or a :attr:`~pyvista.CellType.POLY_LINE` with connectivity
        to any number of points.

        For example, a single line and polyline with five points might be represented as::

           [2, 0, 1, 5, 3, 2, 4, 6, 5]

        Where the two separate line cells are ``[2, 0, 1]`` and ``[5, 3, 2, 4, 6, 5]``.

        Lines can also be set by assigning a :class:`~pyvista.CellArray`.

        See Also
        --------
        n_lines
        verts, faces, strips
            Padded connectivity arrays for other :class:`~pyvista.PolyData` cell types.

        Examples
        --------
        Return the lines from a spline.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> points = np.random.default_rng().random((3, 3))
        >>> spline = pv.Spline(points, 10)
        >>> spline.lines
        array([10,  0,  1,  2,  3,  4,  5,  6,  7,  8,  9]...)

        """
        self.GetLines().ExportLegacyFormat(arr := _vtk.vtkIdTypeArray())
        return _vtk.vtk_to_numpy(arr).ravel()

    @lines.setter
    def lines(self, lines: CellArrayLike) -> None:
        if isinstance(lines, _vtk.vtkCellArray):
            self.SetLines(lines)
        else:
            self.SetLines(CellArray(lines))

    @property
    def faces(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the polygonal faces padded connectivity array.

        Like all padded VTK connectivity arrays, the array is structured as::

           [n0, p0_0, p0_1, ..., p0_n, n1, p1_0, p1_1, ..., p1_n, ...]

        where ``n0`` is the number of points in face 0, and ``pX_Y`` is
        point Y in face X.

        Faces can be :attr:`~pyvista.CellType.TRIANGLE`, :attr:`~pyvista.CellType.QUAD`,
        or :attr:`~pyvista.CellType.POLYGON` cells.

        For example, a triangle and a quadrilateral might be represented as::

           [3, 0, 1, 2, 4, 0, 1, 3, 4]

        Where the two individual faces are ``[3, 0, 1, 2]`` and ``[4, 0, 1, 3, 4]``.

        Faces can also be set by assigning a :class:`~pyvista.CellArray` object
        instead of an array.

        Returns
        -------
        numpy.ndarray
            Array of face connectivity.

        See Also
        --------
        n_faces
        verts, lines, strips
            Padded connectivity arrays for other :class:`~pyvista.PolyData` cell types.
        pyvista.PolyData.regular_faces, pyvista.PolyData.irregular_faces
            Initialize :class:`~pyvista.PolyData` from faces.

        Notes
        -----
        The array returned cannot be modified in place and will raise a
        ``ValueError`` if attempted.

        You can, however, set the faces directly. See the example.

        Examples
        --------
        >>> import pyvista as pv
        >>> plane = pv.Plane(i_resolution=2, j_resolution=2)
        >>> plane.faces
        array([4, 0, 1, 4, 3, 4, 1, 2, 5, 4, 4, 3, 4, 7, 6, 4, 4, 5, 8, 7]...)

        Note how the faces contain a "padding" indicating the number
        of points per face:

        >>> plane.faces.reshape(-1, 5)
        array([[4, 0, 1, 4, 3],
               [4, 1, 2, 5, 4],
               [4, 3, 4, 7, 6],
               [4, 4, 5, 8, 7]]...)

        Set the faces directly. The following example creates a simple plane
        with a single square faces and modifies it to have two triangles
        instead.

        >>> mesh = pv.Plane(i_resolution=1, j_resolution=1)
        >>> mesh.faces = [3, 0, 1, 2, 3, 3, 2, 1]
        >>> mesh.faces
        array([3, 0, 1, 2, 3, 3, 2, 1]...)

        """
        self.GetPolys().ExportLegacyFormat(arr := _vtk.vtkIdTypeArray())
        array = _vtk.vtk_to_numpy(arr)
        # Flag this array as read only to ensure users do not attempt to write to it.
        array.flags['WRITEABLE'] = False
        return array

    @faces.setter
    def faces(self, faces: CellArrayLike) -> None:
        if isinstance(faces, _vtk.vtkCellArray):
            self.SetPolys(faces)
        else:
            # TODO: faster to mutate in-place if array is same size?
            self.SetPolys(CellArray(faces))

    @property
    def regular_faces(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return a face array of point indices when all faces have the same size.

        Returns
        -------
        numpy.ndarray
            Array of face indices with shape (``n_faces``, ``face_size``).

        See Also
        --------
        pyvista.PolyData.faces

        Raises
        ------
        ValueError
            If the mesh's faces are irregular.

        Examples
        --------
        Get the regular face array of a plane with 2x2 arrangement of cells
        as a 4x4 array.

        >>> import pyvista as pv
        >>> plane = pv.Plane(i_resolution=2, j_resolution=2)
        >>> plane.regular_faces
        array([[0, 1, 4, 3],
               [1, 2, 5, 4],
               [3, 4, 7, 6],
               [4, 5, 8, 7]]...)

        """
        regular_faces = _get_regular_cells(self.GetPolys())
        if len(regular_faces) != self.GetNumberOfPolys():
            offsets = _get_offset_array(self.GetPolys())
            sizes = sorted(np.unique(np.diff(offsets)).tolist())
            msg = (
                f'Mesh does not have regular faces. '
                f'Multiple face sizes detected with different number of points: {sizes}'
            )
            raise ValueError(msg)
        return regular_faces

    @regular_faces.setter
    def regular_faces(self, faces: MatrixLikeInt) -> None:  # numpydoc ignore=PR01
        """Set the face cells from an (``n_faces``, ``face_size``) array."""
        self.faces = CellArray.from_regular_cells(faces)

    @classmethod
    def from_regular_faces(
        cls,
        points: MatrixLikeFloat,
        faces: MatrixLikeInt,
        *,
        deep: bool = False,
    ) -> PolyData:
        """Alternate :class:`pyvista.PolyData` constructor from points and regular face arrays.

        Parameters
        ----------
        points : MatrixLikeFloat
            A (``n_points``, 3) array of points.

        faces : MatrixLikeInt
            A (``n_faces``, ``face_size``) array of face indices. For a triangle mesh,
            ``face_size = 3``.

        deep : bool, default: False
            Whether to deep copy the faces array into :vtk:`vtkCellArray` connectivity data.

        Returns
        -------
        pyvista.PolyData
            The newly constructed mesh.

        See Also
        --------
        pyvista.PolyData.from_irregular_faces

        Examples
        --------
        Construct a tetrahedron from four triangles

        >>> import pyvista as pv
        >>> points = [[1.0, 1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, 1]]
        >>> faces = [[0, 1, 2], [1, 3, 2], [0, 2, 3], [0, 3, 1]]
        >>> tetra = pv.PolyData.from_regular_faces(points, faces)
        >>> tetra.plot()

        """
        return cls(points, faces=CellArray.from_regular_cells(faces, deep=deep))

    @property
    def irregular_faces(self) -> tuple[NDArray[np.signedinteger], ...]:  # numpydoc ignore=RT01
        """Return a tuple of face arrays.

        Returns
        -------
        tuple[numpy.ndarray]
            Tuple of length ``n_faces`` where each element is an array of point
            indices for points in that face.

        See Also
        --------
        pyvista.PolyData.faces
        pyvista.PolyData.regular_faces

        Examples
        --------
        Get the face arrays of the five faces of a pyramid.

        >>> import pyvista as pv
        >>> pyramid = pv.Pyramid().extract_surface(algorithm=None)
        >>> pyramid.irregular_faces  # doctest: +NORMALIZE_WHITESPACE
        (array([0, 4, 3], dtype=int32),
         array([0, 1, 4], dtype=int32),
         array([0, 3, 2, 1], dtype=int32),
         array([1, 2, 4], dtype=int32),
         array([2, 3, 4], dtype=int32))

        """
        return _get_irregular_cells(self.GetPolys())

    @irregular_faces.setter
    def irregular_faces(self, faces: Sequence[VectorLikeInt]) -> None:  # numpydoc ignore=PR01
        """Set the faces from a sequence of face arrays."""
        self.faces = CellArray.from_irregular_cells(faces)  # type: ignore[arg-type]

    @classmethod
    def from_irregular_faces(
        cls, points: MatrixLikeFloat, faces: Sequence[VectorLikeInt]
    ) -> PolyData:
        """Alternate :class:`pyvista.PolyData` constructor from points and ragged face arrays.

        Parameters
        ----------
        points : MatrixLikeFloat
            A (``n_points``, 3) array of points.

        faces : Sequence[VectorLikeInt]
            A sequence of face vectors containing point indices.

        Returns
        -------
        pyvista.PolyData
            The newly constructed mesh.

        See Also
        --------
        pyvista.PolyData.from_regular_faces

        Examples
        --------
        Construct a pyramid from five points and five faces

        >>> import pyvista as pv
        >>> points = [
        ...     (1, 1, 0),
        ...     (-1, 1, 0),
        ...     (-1, -1, 0),
        ...     (1, -1, 0),
        ...     (0, 0, 1.61),
        ... ]
        >>> faces = [
        ...     (0, 1, 2, 3),
        ...     (0, 3, 4),
        ...     (0, 4, 1),
        ...     (3, 2, 4),
        ...     (2, 1, 4),
        ... ]
        >>> pyramid = pv.PolyData.from_irregular_faces(points, faces)
        >>> pyramid.plot()

        """
        return cls(points, faces=CellArray.from_irregular_cells(faces))  # type: ignore[arg-type]

    @property
    def strips(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return or set the strips padded connectivity array.

        Like all padded VTK connectivity arrays, the array is structured as::

           [n0, p0_0, p0_1, ..., p0_n, n1, p1_0, p1_1, ..., p1_n, ...]

        where ``n0`` is the number of points in strip 0, and ``pX_Y`` is
        point Y in strip X.

        Only the connectivity of :attr:`~pyvista.CellType.TRIANGLE_STRIP` cells is stored in this
        array.

        For example, two strips with one and two triangles, respectively, might look like::

           [3, 0, 1, 2, 4, 3, 4, 5, 6]

        Where the individual strips are ``[3, 0, 1, 2]`` and ``[4, 3, 4, 5, 6]``.

        Returns
        -------
        numpy.ndarray
            Array of strip indices.

        See Also
        --------
        n_strips
        verts, lines, faces
            Padded connectivity arrays for other :class:`~pyvista.PolyData` cell types.

        Examples
        --------
        >>> import pyvista as pv
        >>> polygon = pv.Rectangle()
        >>> extruded = polygon.extrude((0, 0, 1), capping=False)
        >>> extruded.strips
        array([4, 0, 1, 4, 5, 4, 1, 2, 5, 6, 4, 2, 3, 6, 7, 4, 3, 0, 7, 4]...)
        >>> extruded.n_strips
        4

        """
        self.GetStrips().ExportLegacyFormat(arr := _vtk.vtkIdTypeArray())
        return _vtk.vtk_to_numpy(arr)

    @strips.setter
    def strips(self, strips: CellArrayLike) -> None:
        if isinstance(strips, _vtk.vtkCellArray):
            self.SetStrips(strips)
        else:
            self.SetStrips(CellArray(strips))

    @property
    def is_all_triangles(self) -> bool:  # numpydoc ignore=RT01
        """Return if all the faces of the :class:`pyvista.PolyData` are triangles.

        .. versionchanged:: 0.50
            A mesh with triangle strips is no longer all triangles.

        Returns
        -------
        bool
            ``True`` if all the faces of the :class:`pyvista.PolyData`
            are triangles and it contains no vertices, lines or strips.

        Examples
        --------
        Show a mesh from :func:`pyvista.Plane` is not composed of all
        triangles.

        >>> import pyvista as pv
        >>> plane = pv.Plane()
        >>> plane.is_all_triangles
        False

        Show that the mesh from :func:`pyvista.Sphere` contains only
        triangles.

        >>> sphere = pv.Sphere()
        >>> sphere.is_all_triangles
        True

        """
        # Need to make sure there are only face cells and no lines/verts/strips
        if not self.n_faces or self.n_lines or self.n_verts or self.n_strips:
            return False

        # early return if not all triangular
        if self.GetPolys().GetNumberOfConnectivityIds() % 3:
            return False

        # next, check if there are three points per face
        return self.GetPolys().IsHomogeneous() == 3

    def __sub__(self, cutting_mesh: PolyData) -> PolyData:
        """Compute boolean difference of two meshes."""
        return self.boolean_difference(cutting_mesh)

    def __isub__(self, cutting_mesh: PolyData) -> Self:
        """Compute boolean difference of two meshes and update this mesh."""
        self.copy_from(self.boolean_difference(cutting_mesh), deep=False)
        return self

    def __and__(self, other_mesh: PolyData) -> PolyData:
        """Compute boolean intersection of two meshes."""
        return self.boolean_intersection(other_mesh)

    def __or__(self, other_mesh: PolyData) -> PolyData:
        """Compute boolean union of two meshes."""
        return self.boolean_union(other_mesh)

    @property
    def vert_offsets(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the offsets array of the vertex cells.

        The offsets array has ``n_verts + 1`` values and stores the index into
        :attr:`vert_connectivity` at which each vertex cell begins. The point ids of
        vertex cell ``i`` are ``vert_connectivity[vert_offsets[i]:vert_offsets[i + 1]]``.

        Vertices, lines, faces, and strips are held in four separate cell arrays, each
        with its own offsets and connectivity. ``len(vert_offsets) - 1`` is therefore
        :attr:`n_verts`, not :attr:`~pyvista.DataSet.n_cells`.

        .. versionadded:: 0.49

        Returns
        -------
        numpy.ndarray
            Array of vertex cell offsets with ``n_verts + 1`` values.

        See Also
        --------
        vert_connectivity
            Point ids that define the vertex cells.
        n_verts
            Number of vertex cells, one less than the size of this array.
        verts
            Vertex cells in the legacy padded format.
        line_offsets, face_offsets, strip_offsets
            Offsets arrays of the other :class:`~pyvista.PolyData` cell types.

        Notes
        -----
        The returned array is read-only and cannot be modified in place. To change
        the offsets, assign a new array to this property. The new offsets must remain
        consistent with the current :attr:`vert_connectivity`; to replace both at once,
        assign a :class:`pyvista.CellArray` to :attr:`verts`. See the examples below.

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.PolyData([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        >>> mesh.vert_offsets
        array([0, 1, 2, 3]...)

        The offsets and connectivity together describe each vertex cell.

        >>> mesh.vert_connectivity[mesh.vert_offsets[0] : mesh.vert_offsets[1]]
        array([0]...)

        The array is read-only and writing to it raises a ``ValueError``.

        >>> mesh.vert_offsets.flags['WRITEABLE']
        False

        Assign a new array instead. Here the three point ids are re-partitioned into a
        single polyvertex cell.

        >>> mesh.vert_offsets = [0, 3]
        >>> mesh.n_verts
        1

        To replace the offsets and connectivity together, assign a
        :class:`pyvista.CellArray` to :attr:`verts`.

        >>> mesh.verts = pv.CellArray.from_arrays([0, 1, 2], [0, 1])
        >>> mesh.n_verts
        2

        """
        return _get_offsets(self.GetVerts())

    @vert_offsets.setter
    def vert_offsets(self, offsets: VectorLikeInt) -> None:
        self.SetVerts(_make_cell_array(offsets, self.vert_connectivity))

    @property
    def vert_connectivity(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the connectivity array of the vertex cells.

        The connectivity array stores the point ids of every vertex cell, one cell after
        another and without any padding. Use :attr:`vert_offsets` to determine where
        each vertex cell begins and ends.

        Vertices, lines, faces, and strips are held in four separate cell arrays, each
        with its own offsets and connectivity.

        .. versionadded:: 0.49

        Returns
        -------
        numpy.ndarray
            Point ids that define the vertex cells.

        See Also
        --------
        vert_offsets
            Index into this array at which each vertex cell begins.
        n_verts
            Number of vertex cells.
        verts
            Vertex cells in the legacy padded format.
        line_connectivity, face_connectivity, strip_connectivity
            Connectivity arrays of the other :class:`~pyvista.PolyData` cell types.

        Notes
        -----
        The returned array is read-only and cannot be modified in place. To change the
        connectivity, assign a new array to this property. The input is copied, so the
        mesh never aliases an array that may be modified later. To replace the offsets
        and connectivity together, assign a :class:`pyvista.CellArray` to :attr:`verts`.

        Where that copy is too expensive, assign a :class:`pyvista.CellArray` built with
        :meth:`~pyvista.CellArray.from_arrays` and ``deep=False`` to :attr:`verts`, and
        keep a reference to the connectivity array. The mesh then wraps that array, so
        writing to it changes the vertex cells without any copy. Nothing validates the
        point ids written this way.

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.PolyData([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        >>> mesh.vert_connectivity
        array([0, 1, 2]...)

        The array is read-only and writing to it raises a ``ValueError``.

        >>> mesh.vert_connectivity.flags['WRITEABLE']
        False

        Assign a new array instead. Here the order of the vertex cells is reversed.

        >>> mesh.vert_connectivity = [2, 1, 0]
        >>> mesh.vert_connectivity
        array([2, 1, 0]...)

        For a mesh large enough that the copy matters, keep the connectivity array and
        edit it in place.

        >>> import numpy as np
        >>> connectivity = np.array([0, 1, 2], dtype=pv.ID_TYPE)
        >>> mesh.verts = pv.CellArray.from_arrays(
        ...     [0, 1, 2, 3], connectivity, deep=False
        ... )
        >>> connectivity[:] = [2, 0, 1]
        >>> mesh.vert_connectivity
        array([2, 0, 1]...)

        """
        return _get_connectivity(self.GetVerts())

    @vert_connectivity.setter
    def vert_connectivity(self, connectivity: VectorLikeInt) -> None:
        self.SetVerts(_make_cell_array(self.vert_offsets, connectivity))

    @property
    def line_offsets(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the offsets array of the line cells.

        The offsets array has ``n_lines + 1`` values and stores the index into
        :attr:`line_connectivity` at which each line begins. The point ids of line ``i``
        are ``line_connectivity[line_offsets[i]:line_offsets[i + 1]]``.

        Vertices, lines, faces, and strips are held in four separate cell arrays, each
        with its own offsets and connectivity. ``len(line_offsets) - 1`` is therefore
        :attr:`n_lines`, not :attr:`~pyvista.DataSet.n_cells`.

        .. versionadded:: 0.49

        Returns
        -------
        numpy.ndarray
            Array of line offsets with ``n_lines + 1`` values.

        See Also
        --------
        line_connectivity
            Point ids that define the lines.
        n_lines
            Number of line cells, one less than the size of this array.
        lines
            Lines in the legacy padded format.
        vert_offsets, face_offsets, strip_offsets
            Offsets arrays of the other :class:`~pyvista.PolyData` cell types.

        Notes
        -----
        The returned array is read-only and cannot be modified in place. To change
        the offsets, assign a new array to this property. The new offsets must remain
        consistent with the current :attr:`line_connectivity`; to replace both at once,
        assign a :class:`pyvista.CellArray` to :attr:`lines`. See the examples below.

        Examples
        --------
        >>> import pyvista as pv
        >>> points = [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 0.0]]
        >>> mesh = pv.Spline(points, 10)
        >>> mesh.line_offsets
        array([ 0, 10]...)

        The offsets and connectivity together describe each line.

        >>> mesh.line_connectivity[mesh.line_offsets[0] : mesh.line_offsets[1]]
        array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]...)

        The array is read-only and writing to it raises a ``ValueError``.

        >>> mesh.line_offsets.flags['WRITEABLE']
        False

        Assign a new array instead. Here the single polyline is split into two.

        >>> mesh.line_offsets = [0, 5, 10]
        >>> mesh.n_lines
        2

        To replace the offsets and connectivity together, assign a
        :class:`pyvista.CellArray` to :attr:`lines`.

        >>> mesh.lines = pv.CellArray.from_arrays([0, 2], [0, 9])
        >>> mesh.n_lines
        1

        """
        return _get_offsets(self.GetLines())

    @line_offsets.setter
    def line_offsets(self, offsets: VectorLikeInt) -> None:
        self.SetLines(_make_cell_array(offsets, self.line_connectivity))

    @property
    def line_connectivity(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the connectivity array of the line cells.

        The connectivity array stores the point ids of every line, one line after
        another and without any padding. Use :attr:`line_offsets` to determine where
        each line begins and ends.

        Vertices, lines, faces, and strips are held in four separate cell arrays, each
        with its own offsets and connectivity.

        .. versionadded:: 0.49

        Returns
        -------
        numpy.ndarray
            Point ids that define the lines.

        See Also
        --------
        line_offsets
            Index into this array at which each line begins.
        n_lines
            Number of line cells.
        lines
            Lines in the legacy padded format.
        vert_connectivity, face_connectivity, strip_connectivity
            Connectivity arrays of the other :class:`~pyvista.PolyData` cell types.

        Notes
        -----
        The returned array is read-only and cannot be modified in place. To change the
        connectivity, assign a new array to this property. The input is copied, so the
        mesh never aliases an array that may be modified later. To replace the offsets
        and connectivity together, assign a :class:`pyvista.CellArray` to :attr:`lines`.

        Where that copy is too expensive, assign a :class:`pyvista.CellArray` built with
        :meth:`~pyvista.CellArray.from_arrays` and ``deep=False`` to :attr:`lines`, and
        keep a reference to the connectivity array. The mesh then wraps that array, so
        writing to it changes the lines without any copy. Nothing validates the point
        ids written this way.

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Line()
        >>> mesh.line_connectivity
        array([0, 1]...)

        The array is read-only and writing to it raises a ``ValueError``.

        >>> mesh.line_connectivity.flags['WRITEABLE']
        False

        Assign a new array instead. Here the line is reversed.

        >>> mesh.line_connectivity = [1, 0]
        >>> mesh.line_connectivity
        array([1, 0]...)

        For a mesh large enough that the copy matters, keep the connectivity array and
        edit it in place.

        >>> import numpy as np
        >>> connectivity = np.array([0, 1], dtype=pv.ID_TYPE)
        >>> mesh.lines = pv.CellArray.from_arrays([0, 2], connectivity, deep=False)
        >>> connectivity[:] = [1, 0]
        >>> mesh.line_connectivity
        array([1, 0]...)

        """
        return _get_connectivity(self.GetLines())

    @line_connectivity.setter
    def line_connectivity(self, connectivity: VectorLikeInt) -> None:
        self.SetLines(_make_cell_array(self.line_offsets, connectivity))

    @property
    def face_offsets(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the offsets array of the polygonal faces.

        The offsets array has ``n_faces + 1`` values and stores the index into
        :attr:`face_connectivity` at which each face begins. The point ids of face ``i``
        are ``face_connectivity[face_offsets[i]:face_offsets[i + 1]]``.

        Vertices, lines, faces, and strips are held in four separate cell arrays, each
        with its own offsets and connectivity. ``len(face_offsets) - 1`` is therefore
        :attr:`n_faces`, which is only equal to :attr:`~pyvista.DataSet.n_cells` for a
        mesh made up of faces alone.

        .. versionadded:: 0.49

        Returns
        -------
        numpy.ndarray
            Array of face offsets with ``n_faces + 1`` values.

        See Also
        --------
        face_connectivity
            Point ids that define the faces.
        n_faces
            Number of faces, one less than the size of this array.
        faces
            Faces in the legacy padded format.
        regular_faces
            Faces as a 2D array, when every face has the same size.
        vert_offsets, line_offsets, strip_offsets
            Offsets arrays of the other :class:`~pyvista.PolyData` cell types.
        pyvista.UnstructuredGrid.cell_offsets
            Equivalent property for an unstructured grid.

        Notes
        -----
        The returned array is read-only and cannot be modified in place. To change
        the offsets, assign a new array to this property. The new offsets must remain
        consistent with the current :attr:`face_connectivity`; to replace both at once,
        assign a :class:`pyvista.CellArray` to :attr:`faces`. See the examples below.

        Examples
        --------
        >>> import pyvista as pv
        >>> points = pv.Rectangle().points
        >>> mesh = pv.PolyData.from_regular_faces(points, [[0, 1, 2], [1, 3, 2]])
        >>> mesh.face_offsets
        array([0, 3, 6]...)

        The offsets and connectivity together describe each face.

        >>> mesh.face_connectivity[mesh.face_offsets[0] : mesh.face_offsets[1]]
        array([0, 1, 2]...)

        The array is read-only and writing to it raises a ``ValueError``.

        >>> mesh.face_offsets.flags['WRITEABLE']
        False

        Assign a new array instead. Here the six connectivity ids are re-partitioned
        into three 2-point cells.

        >>> mesh.face_offsets = [0, 2, 4, 6]
        >>> mesh.n_faces
        3

        To replace the offsets and connectivity together, assign a
        :class:`pyvista.CellArray` to :attr:`faces`.

        >>> mesh.faces = pv.CellArray.from_arrays([0, 4], [0, 1, 3, 2])
        >>> mesh.n_faces
        1

        """
        return _get_offsets(self.GetPolys())

    @face_offsets.setter
    def face_offsets(self, offsets: VectorLikeInt) -> None:
        self.SetPolys(_make_cell_array(offsets, self.face_connectivity))

    @property
    def face_connectivity(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the connectivity array of the polygonal faces.

        The connectivity array stores the point ids of every face, one face after
        another and without any padding. Use :attr:`face_offsets` to determine where
        each face begins and ends.

        Vertices, lines, faces, and strips are held in four separate cell arrays, each
        with its own offsets and connectivity.

        .. versionadded:: 0.49

        Returns
        -------
        numpy.ndarray
            Point ids that define the faces.

        See Also
        --------
        face_offsets
            Index into this array at which each face begins.
        n_faces
            Number of faces.
        faces
            Faces in the legacy padded format.
        vert_connectivity, line_connectivity, strip_connectivity
            Connectivity arrays of the other :class:`~pyvista.PolyData` cell types.
        pyvista.UnstructuredGrid.cell_connectivity
            Equivalent property for an unstructured grid.

        Notes
        -----
        The returned array is read-only and cannot be modified in place. To change the
        connectivity, assign a new array to this property. The input is copied, so the
        mesh never aliases an array that may be modified later. To replace the offsets
        and connectivity together, assign a :class:`pyvista.CellArray` to :attr:`faces`.

        Where that copy is too expensive, assign a :class:`pyvista.CellArray` built with
        :meth:`~pyvista.CellArray.from_arrays` and ``deep=False`` to :attr:`faces`, and
        keep a reference to the connectivity array. The mesh then wraps that array, so
        writing to it changes the faces without any copy. Nothing validates the point
        ids written this way.

        Examples
        --------
        >>> import pyvista as pv
        >>> points = pv.Rectangle().points
        >>> mesh = pv.PolyData.from_regular_faces(points, [[0, 1, 2], [1, 3, 2]])
        >>> mesh.face_connectivity
        array([0, 1, 2, 1, 3, 2]...)

        The array is read-only and writing to it raises a ``ValueError``.

        >>> mesh.face_connectivity.flags['WRITEABLE']
        False

        Assign a new array instead. Here the winding of both triangles is reversed.

        >>> mesh.face_connectivity = [2, 1, 0, 2, 3, 1]
        >>> mesh.face_connectivity
        array([2, 1, 0, 2, 3, 1]...)

        For a mesh large enough that the copy matters, keep the connectivity array and
        edit it in place.

        >>> import numpy as np
        >>> connectivity = np.array([0, 1, 2, 1, 3, 2], dtype=pv.ID_TYPE)
        >>> mesh.faces = pv.CellArray.from_arrays([0, 3, 6], connectivity, deep=False)
        >>> connectivity[:] = [0, 2, 1, 1, 2, 3]
        >>> mesh.face_connectivity
        array([0, 2, 1, 1, 2, 3]...)

        Note that arrays derived from the old topology, such as ``'Normals'``, are not
        recomputed by either approach and should be removed or regenerated.

        """
        return _get_connectivity(self.GetPolys())

    @face_connectivity.setter
    def face_connectivity(self, connectivity: VectorLikeInt) -> None:
        self.SetPolys(_make_cell_array(self.face_offsets, connectivity))

    @property
    def strip_offsets(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the offsets array of the triangle strips.

        The offsets array has ``n_strips + 1`` values and stores the index into
        :attr:`strip_connectivity` at which each strip begins. The point ids of strip
        ``i`` are ``strip_connectivity[strip_offsets[i]:strip_offsets[i + 1]]``.

        Vertices, lines, faces, and strips are held in four separate cell arrays, each
        with its own offsets and connectivity. ``len(strip_offsets) - 1`` is therefore
        :attr:`n_strips`, not :attr:`~pyvista.DataSet.n_cells`.

        .. versionadded:: 0.49

        Returns
        -------
        numpy.ndarray
            Array of strip offsets with ``n_strips + 1`` values.

        See Also
        --------
        strip_connectivity
            Point ids that define the strips.
        n_strips
            Number of strips, one less than the size of this array.
        strips
            Strips in the legacy padded format.
        vert_offsets, line_offsets, face_offsets
            Offsets arrays of the other :class:`~pyvista.PolyData` cell types.

        Notes
        -----
        The returned array is read-only and cannot be modified in place. To change
        the offsets, assign a new array to this property. The new offsets must remain
        consistent with the current :attr:`strip_connectivity`; to replace both at once,
        assign a :class:`pyvista.CellArray` to :attr:`strips`. See the examples below.

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Rectangle().extrude((0, 0, 1), capping=False)
        >>> mesh.strip_offsets
        array([ 0,  4,  8, 12, 16]...)

        The offsets and connectivity together describe each strip.

        >>> mesh.strip_connectivity[mesh.strip_offsets[0] : mesh.strip_offsets[1]]
        array([0, 1, 4, 5]...)

        The array is read-only and writing to it raises a ``ValueError``.

        >>> mesh.strip_offsets.flags['WRITEABLE']
        False

        Assign a new array instead. Here the four strips are merged into two.

        >>> mesh.strip_offsets = [0, 8, 16]
        >>> mesh.n_strips
        2

        To replace the offsets and connectivity together, assign a
        :class:`pyvista.CellArray` to :attr:`strips`.

        >>> mesh.strips = pv.CellArray.from_arrays([0, 4], [0, 1, 4, 5])
        >>> mesh.n_strips
        1

        """
        return _get_offsets(self.GetStrips())

    @strip_offsets.setter
    def strip_offsets(self, offsets: VectorLikeInt) -> None:
        self.SetStrips(_make_cell_array(offsets, self.strip_connectivity))

    @property
    def strip_connectivity(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the connectivity array of the triangle strips.

        The connectivity array stores the point ids of every strip, one strip after
        another and without any padding. Use :attr:`strip_offsets` to determine where
        each strip begins and ends.

        Vertices, lines, faces, and strips are held in four separate cell arrays, each
        with its own offsets and connectivity.

        .. versionadded:: 0.49

        Returns
        -------
        numpy.ndarray
            Point ids that define the strips.

        See Also
        --------
        strip_offsets
            Index into this array at which each strip begins.
        n_strips
            Number of strips.
        strips
            Strips in the legacy padded format.
        vert_connectivity, line_connectivity, face_connectivity
            Connectivity arrays of the other :class:`~pyvista.PolyData` cell types.

        Notes
        -----
        The returned array is read-only and cannot be modified in place. To change the
        connectivity, assign a new array to this property. The input is copied, so the
        mesh never aliases an array that may be modified later. To replace the offsets
        and connectivity together, assign a :class:`pyvista.CellArray` to :attr:`strips`.

        Where that copy is too expensive, assign a :class:`pyvista.CellArray` built with
        :meth:`~pyvista.CellArray.from_arrays` and ``deep=False`` to :attr:`strips`, and
        keep a reference to the connectivity array. The mesh then wraps that array, so
        writing to it changes the strips without any copy. Nothing validates the point
        ids written this way.

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Rectangle().extrude((0, 0, 1), capping=False)
        >>> mesh.strip_connectivity[:4]
        array([0, 1, 4, 5]...)

        The array is read-only and writing to it raises a ``ValueError``.

        >>> mesh.strip_connectivity.flags['WRITEABLE']
        False

        Assign a new array instead. Here the first strip is wound the other way.

        >>> connectivity = mesh.strip_connectivity.copy()
        >>> connectivity[:4] = [1, 0, 5, 4]
        >>> mesh.strip_connectivity = connectivity
        >>> mesh.strip_connectivity[:4]
        array([1, 0, 5, 4]...)

        For a mesh large enough that the copy matters, keep the connectivity array and
        edit it in place.

        >>> import numpy as np
        >>> connectivity = np.array([0, 1, 4, 5], dtype=pv.ID_TYPE)
        >>> mesh.strips = pv.CellArray.from_arrays([0, 4], connectivity, deep=False)
        >>> connectivity[:] = [1, 0, 5, 4]
        >>> mesh.strip_connectivity
        array([1, 0, 5, 4]...)

        """
        return _get_connectivity(self.GetStrips())

    @strip_connectivity.setter
    def strip_connectivity(self, connectivity: VectorLikeInt) -> None:
        self.SetStrips(_make_cell_array(self.strip_offsets, connectivity))

    @property
    def _offset_array(self) -> NDArray[np.signedinteger]:
        """Return the array used to store cell offsets.

        .. deprecated:: 0.49
            Use :attr:`face_offsets` instead. Note that :attr:`face_offsets` is
            read-only, whereas this property returns a writeable array.

        Notes
        -----
        Since VTK 9.6.2 a cell array with equal-sized cells stores its offsets
        implicitly, in which case the array returned here is generated on access
        rather than being a view of VTK's memory.

        """
        # Deprecated on 0.49.0, error on 0.52.0, estimated removal on 0.53.0
        # Unused internally since #8873, but geovista reads it, so it gets a deprecation
        # cycle rather than being deleted; see tests/core/test_polydata.py
        warn_external(
            '`PolyData._offset_array` is deprecated. Use `PolyData.face_offsets` '
            'instead, which returns a read-only array.',
            PyVistaDeprecationWarning,
        )
        if pv.version_info >= (0, 52):  # pragma: no cover
            msg = 'Convert this deprecation warning into an error.'
            raise RuntimeError(msg)
        if pv.version_info >= (0, 53):  # pragma: no cover
            msg = 'Remove `PolyData._offset_array`.'
            raise RuntimeError(msg)
        return _get_offset_array(self.GetPolys())

    @property
    def _connectivity_array(self) -> NDArray[np.signedinteger]:
        """Return the array with the point ids that define the cells' connectivity.

        .. deprecated:: 0.49
            Use :attr:`face_connectivity` instead. Note that :attr:`face_connectivity`
            is read-only, whereas this property returns a writeable array.

        """
        # Deprecated on 0.49.0, error on 0.52.0, estimated removal on 0.53.0
        warn_external(
            '`PolyData._connectivity_array` is deprecated. Use '
            '`PolyData.face_connectivity` instead, which returns a read-only array.',
            PyVistaDeprecationWarning,
        )
        if pv.version_info >= (0, 52):  # pragma: no cover
            msg = 'Convert this deprecation warning into an error.'
            raise RuntimeError(msg)
        if pv.version_info >= (0, 53):  # pragma: no cover
            msg = 'Remove `PolyData._connectivity_array`.'
            raise RuntimeError(msg)
        return _get_connectivity_array(self.GetPolys())

    @property
    def n_lines(self) -> int:  # numpydoc ignore=RT01
        """Return the number of line cells.

        This is the total number of :attr:`~pyvista.CellType.LINE` and
        :attr:`~pyvista.CellType.POLY_LINE` cells defined in the :attr:`lines` connectivity array.

        See Also
        --------
        lines
        n_verts, n_faces, n_strips
            Number of cells in other connectivity arrays.
        pyvista.DataSet.n_cells, pyvista.DataSet.n_points
            Number of total cells and points in this mesh.

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Line()
        >>> mesh.n_lines, mesh.n_cells
        (1, 1)

        """
        return self.GetNumberOfLines()

    @property
    def n_verts(self) -> int:  # numpydoc ignore=RT01
        """Return the number of vertex cells.

        This is the total number of :attr:`~pyvista.CellType.VERTEX` and
        :attr:`~pyvista.CellType.POLY_VERTEX` cells defined in the :attr:`verts` connectivity
        array.

        .. note::
            The number of vertices is separate and distinct from :attr:`~pyvista.DataSet.n_points`,
            as it's possible for :class:`~pyvista.PolyData` to have :attr:`~pyvista.DataSet.points`
            but no :attr:`verts`.

        See Also
        --------
        verts
        n_lines, n_faces, n_strips
            Number of cells in other connectivity arrays.
        pyvista.DataSet.n_cells, pyvista.DataSet.n_points
            Number of total cells and points in this mesh.

        Examples
        --------
        Create a simple mesh containing just two points and return the
        number of vertices and cells. By default, when constructing a PolyData with points but no
        cells, vertices are automatically created, one per point.

        >>> import pyvista as pv
        >>> mesh = pv.PolyData([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        >>> mesh.n_points, mesh.n_verts, mesh.n_cells
        (2, 2, 2)

        If any other cells are specified, these vertices are not created.

        >>> import pyvista as pv
        >>> mesh = pv.PolyData([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]], lines=[2, 0, 1])
        >>> mesh.n_points, mesh.n_verts, mesh.n_cells
        (2, 0, 1)

        """
        return self.GetNumberOfVerts()

    @property
    def n_strips(self) -> int:  # numpydoc ignore=RT01
        """Return the number of triangle strips.

        This is the total number of :attr:`~pyvista.CellType.TRIANGLE_STRIP` cells defined in the
        :attr:`strips` connectivity array.

        See Also
        --------
        strips
        n_verts, n_lines, n_faces
            Number of cells in other connectivity arrays.
        pyvista.DataSet.n_cells, pyvista.DataSet.n_points
            Number of total cells and points in this mesh.

        Examples
        --------
        Create a simple mesh with one triangle strip and return the
        number of triangles.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> vertices = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
        >>> strip = np.array([3, 0, 1, 2])
        >>> mesh = pv.PolyData(vertices, strips=strip)
        >>> mesh.n_strips, mesh.n_cells
        (1, 1)

        """
        return self.GetNumberOfStrips()

    @property
    def n_faces(self) -> int:  # numpydoc ignore=RT01
        """Return the number of polygonal faces.

        This is the total number of :attr:`~pyvista.CellType.TRIANGLE`,
        :attr:`~pyvista.CellType.QUAD`, and :attr:`~pyvista.CellType.POLYGON` cells defined in
        the :attr:`faces` connectivity array.

        See Also
        --------
        faces
        n_verts, n_lines, n_strips
            Number of cells in other connectivity arrays.
        pyvista.DataSet.n_cells, pyvista.DataSet.n_points
            Number of total cells and points in this mesh.

        Examples
        --------
        Create a mesh with one face and one line

        >>> import pyvista as pv
        >>> mesh = pv.PolyData(
        ...     [(0.0, 0, 0), (1, 0, 0), (0, 1, 0)],
        ...     faces=[3, 0, 1, 2],
        ...     lines=[2, 0, 1],
        ... )
        >>> mesh.n_cells, mesh.n_faces, mesh.n_lines
        (2, 1, 1)

        """
        return self.GetNumberOfPolys()

    @property
    def n_faces_strict(self) -> int:  # numpydoc ignore=RT01
        """Return the number of polygonal faces.

        .. deprecated:: 0.49
            Use :attr:`n_faces` instead. As of v0.49, :attr:`n_faces` returns the
            number of polygonal faces, identical to ``n_faces_strict``.

        """
        # Deprecated on 0.49.0, estimated removal on 0.51.0
        warn_external(
            '`n_faces_strict` is deprecated. Use `n_faces` instead, '
            'which now returns the number of polygonal faces.',
            PyVistaDeprecationWarning,
        )
        return self.GetNumberOfPolys()

    def save(
        self,
        filename: Path | str,
        *,
        binary: bool = True,
        texture: NDArray[np.uint8] | str | None = None,
        recompute_normals: bool = True,
        compression: _CompressionOptions = 'zlib',
        **writer_kwargs: Any,
    ) -> None:
        """Write a surface mesh to disk.

        Written file may be an ASCII or binary ply, stl, or vtk mesh
        file.

        Parameters
        ----------
        filename : str, Path
            Filename of mesh to be written. File type is inferred from
            the extension of the filename unless overridden with
            ``ftype``, for example ``'.ply'``, ``'.vtp'``, ``'.stl'``,
            ``'.vtk'``, ``'.geo'``, ``'.obj'`` or ``'.iv'``.

        binary : bool, default: True
            Writes the file as binary when ``True`` and ASCII when ``False``.

        texture : str, numpy.ndarray, optional
            Write a single texture array to file when using a PLY
            file. Texture array must be a 3 or 4 component array with
            the datatype ``np.uint8``. Array may be a cell array or a
            point array, and may also be a string if the array already
            exists in the PolyData.

            If a string is provided, the texture array will be saved
            to disk as that name. If an array is provided, the
            texture array will be saved as ``'RGBA'`` if the array
            contains an alpha channel (that is, 4 component array), or
            as ``'RGB'`` if the array is just a 3 component array.

            .. note::
               This feature is only available when saving PLY files.

        recompute_normals : bool, default: True
            When ``True``, if ply or stl format is chosen, the face normals
            are computed in place to ensure the mesh is properly saved.
            Set this to ``False`` to save instead the already existing normal
            array in the PolyData.

        compression : str or None, default: 'zlib'
            The compression type to use when ``binary`` is ``True``
            and VTK writer is of type :vtk:`vtkXMLWriter`. This
            argument has no effect otherwise. Acceptable values are
            ``'zlib'``, ``'lz4'``, ``'lzma'``, and ``None``. ``None``
            indicates no compression.

            .. versionadded:: 0.47

        **writer_kwargs : dict, optional
            Additional keyword arguments forwarded verbatim to a custom
            writer registered via :func:`pyvista.register_writer`. When
            the target extension dispatches to a built-in VTK writer or
            to the pickle path, passing any extra keyword arguments
            raises :class:`TypeError`.

            .. versionadded:: 0.48

        Notes
        -----
        Binary files write much faster than ASCII and have a smaller
        file size.

        Examples
        --------
        Save a mesh as a STL.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> sphere.save('my_mesh.stl')  # doctest:+SKIP

        Save a mesh as a PLY.

        >>> sphere = pv.Sphere()
        >>> sphere.save('my_mesh.ply')  # doctest:+SKIP

        Save a mesh as a PLY with a texture array. Here we also
        create a simple RGB array representing the texture.

        >>> import numpy as np
        >>> sphere = pv.Sphere()
        >>> texture = np.zeros((sphere.n_points, 3), np.uint8)
        >>> # Just the green channel is set as a repeatedly
        >>> # decreasing value
        >>> texture[:, 1] = np.arange(sphere.n_points)[::-1]
        >>> sphere.point_data['my_texture'] = texture
        >>> sphere.save('my_mesh.ply', texture='my_texture')  # doctest:+SKIP

        Alternatively, provide just the texture array. This will be
        written to the file as ``'RGB'`` since it does not contain an
        alpha channel.

        >>> sphere.save('my_mesh.ply', texture=texture)  # doctest:+SKIP

        Save a mesh as a VTK file.

        >>> sphere = pv.Sphere()
        >>> sphere.save('my_mesh.vtk')  # doctest:+SKIP

        """
        filename = Path(filename).expanduser().resolve()
        ftype = get_ext(filename)
        # Recompute normals prior to save.  Corrects a bug were some
        # triangular meshes are not saved correctly
        if ftype in ['.stl', '.ply'] and recompute_normals:
            with contextlib.suppress(TypeError):
                self.compute_normals(inplace=True)
        super().save(
            filename,
            binary=binary,
            texture=texture,
            compression=compression,
            **writer_kwargs,
        )

    @property
    def volume(self) -> float:  # numpydoc ignore=RT01
        """Return the approximate volume of the dataset.

        This will throw a VTK error/warning if not a closed surface.

        Returns
        -------
        float
            Total volume of the mesh.

        Examples
        --------
        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> sphere.volume
        0.5183

        """
        if self.n_points == 0 or self.n_cells == 0:
            return 0.0
        mprop = _vtk.vtkMassProperties()
        mprop.SetInputData(self.triangulate())
        return mprop.GetVolume()

    @property
    def point_normals(self) -> pyvista_ndarray:  # numpydoc ignore=RT01
        """Return the point normals.

        The active point normals are returned if they exist. Otherwise, they
        are computed with :func:`~pyvista.PolyDataFilters.compute_normals`
        using the default options.

        Returns
        -------
        pyvista.pyvista_ndarray
            Array of point normals.

        Examples
        --------
        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> normals = sphere.point_normals
        >>> normals.shape
        (842, 3)
        >>> normals[:3]
        pyvista_ndarray([[ 0.        ,  0.        ,  1.        ],
                         [ 0.        ,  0.        , -1.        ],
                         [ 0.10811902,  0.        ,  0.99413794]], dtype=float32)

        """
        if self.point_data.active_normals is not None:
            normals = self.point_data.active_normals
        else:
            normals = self.compute_normals(cell_normals=False, inplace=False).point_data['Normals']
        return normals

    @property
    def cell_normals(self) -> pyvista_ndarray:  # numpydoc ignore=RT01
        """Return the cell normals.

        The active cell normals are returned if they exist. Otherwise, they
        are computed with :func:`~pyvista.PolyDataFilters.compute_normals`
        using the default options.

        Returns
        -------
        pyvista.pyvista_ndarray
            Array of cell normals.

        Examples
        --------
        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> sphere.cell_normals
        pyvista_ndarray([[ 0.05413816,  0.00569015,  0.9985172 ],
                         [ 0.05177207,  0.01682176,  0.9985172 ],
                         [ 0.04714328,  0.02721819,  0.9985172 ],
                         ...,
                         [ 0.26742265, -0.02810723, -0.96316934],
                         [ 0.1617585 , -0.01700151, -0.9866839 ],
                         [ 0.1617585 , -0.01700151, -0.9866839 ]],
                        shape=(1680, 3), dtype=float32)

        """
        if self.cell_data.active_normals is not None:
            normals = self.cell_data.active_normals
        else:
            normals = self.compute_normals(point_normals=False, inplace=False).cell_data['Normals']
        return normals

    @property
    def face_normals(self) -> pyvista_ndarray:  # numpydoc ignore=RT01
        """Return the cell normals.

        Alias to :func:`PolyData.cell_normals`.

        Returns
        -------
        pyvista.pyvista_ndarray
            Array of face normals.

        Examples
        --------
        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> sphere.face_normals
        pyvista_ndarray([[ 0.05413816,  0.00569015,  0.9985172 ],
                         [ 0.05177207,  0.01682176,  0.9985172 ],
                         [ 0.04714328,  0.02721819,  0.9985172 ],
                         ...,
                         [ 0.26742265, -0.02810723, -0.96316934],
                         [ 0.1617585 , -0.01700151, -0.9866839 ],
                         [ 0.1617585 , -0.01700151, -0.9866839 ]],
                        shape=(1680, 3), dtype=float32)

        """
        return self.cell_normals

    @property
    def obbTree(self) -> _vtk.vtkOBBTree:  # noqa: N802  # numpydoc ignore=RT01
        """Return the OBB tree of the polydata.

        An OBB tree is an object to generate oriented bounding box (OBB)
        trees. An oriented bounding box is a bounding box that does not
        necessarily line up along coordinate axes. The OBB tree is a
        hierarchical tree structure of such boxes, where deeper levels of OBB
        confine smaller regions of space.

        .. warning::

            This property is expensive to compute and is therefore cached. If the mesh's
            geometry is modified, the obb tree will no longer be valid.

        .. deprecated:: 0.49
            This property is primarily for internal use only, and the vtkOBBTree locator does
            not reliably find intersections in some cases.

        """
        return self._obb_tree

    def _count_open_edges(self, *, include_non_manifold: bool) -> int:
        """Count boundary edges and optionally non-manifold edges."""
        alg = _vtk.vtkFeatureEdges()
        alg.FeatureEdgesOff()
        alg.BoundaryEdgesOn()
        alg.SetNonManifoldEdges(include_non_manifold)
        alg.ManifoldEdgesOff()
        alg.SetInputDataObject(self)
        alg.Update()
        return alg.GetOutput().GetNumberOfCells()

    @property
    def n_open_edges(self) -> int:  # numpydoc ignore=RT01
        """Return the number of boundary edges on this mesh.

        A boundary edge belongs to only one face. Non-manifold edges shared by
        three or more faces are not included; :attr:`is_manifold` checks both.

        .. versionchanged:: 0.50
            Non-manifold edges are no longer included in this count.

        Examples
        --------
        Return the number of open edges on a sphere.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> sphere.n_open_edges
        0

        Return the number of open edges on a plane.

        >>> plane = pv.Plane(i_resolution=1, j_resolution=1)
        >>> plane.n_open_edges
        4

        """
        return self._count_open_edges(include_non_manifold=False)

    @property
    def is_manifold(self) -> bool:  # numpydoc ignore=RT01
        """Return whether the mesh has neither boundary nor non-manifold edges.

        Examples
        --------
        Show a sphere is manifold.

        >>> import pyvista as pv
        >>> pv.Sphere().is_manifold
        True

        Show a plane is not manifold.

        >>> pv.Plane().is_manifold
        False

        """
        return self._count_open_edges(include_non_manifold=True) == 0


@abstract_class
class PointGrid(_PointSetBase):
    """Class in common with structured and unstructured grids.

    Parameters
    ----------
    *args : Any, optional
        Unused.

        .. deprecated:: 0.49
            These arguments have never had any effect and will be removed.

    **kwargs : dict, optional
        Unused.

        .. deprecated:: 0.49
            These arguments have never had any effect and will be removed.

    """

    def __init__(self, *args, **kwargs) -> None:
        """Initialize the point grid."""
        if args or kwargs:
            warn_external(
                'Passing unused arguments to `PointGrid` is deprecated and they will be '
                'removed. Remove them from the call.',
                PyVistaDeprecationWarning,
            )
        super().__init__()

    def plot_curvature(
        self: Self, curv_type: Literal['mean', 'gaussian', 'maximum', 'minimum'] = 'mean', **kwargs
    ) -> Any:
        """Plot the curvature of the external surface of the grid.

        Parameters
        ----------
        curv_type : str, default: "mean"
            One of the following strings indicating curvature types.
            - ``'mean'``
            - ``'gaussian'``
            - ``'maximum'``
            - ``'minimum'``

        **kwargs : dict, optional
            Optional keyword arguments. See :func:`pyvista.plot`.

        Returns
        -------
        list
            Camera position, focal point, and view up. Returned when
            ``return_cpos`` is ``True``.

        """
        trisurf = self.extract_surface(
            algorithm=None, pass_cellid=False, pass_pointid=False
        ).triangulate()
        return trisurf.plot_curvature(curv_type, **kwargs)


def _require_polyhedron_face_cell_arrays(name: str) -> None:
    """Raise if the installed VTK does not keep the polyhedron faces in cell arrays."""
    if not _SUPPORTS_POLYHEDRON_FACE_CELL_ARRAYS:
        msg = (
            f'`UnstructuredGrid.{name}` requires VTK 9.4 or newer. Earlier versions '
            f'store a polyhedron as a single padded face stream with no offsets or '
            f'connectivity arrays of its own; use `polyhedron_faces` and '
            f'`polyhedron_face_locations` instead.'
        )
        raise VTKVersionError(msg)


def _require_oriented_polyhedron_faces(name: str) -> None:
    """Raise if the installed VTK has no oriented polyhedron faces."""
    if not _SUPPORTS_ORIENTED_POLYHEDRON_FACES:
        msg = (
            f'`UnstructuredGrid.{name}` requires VTK 10 or newer. '
            f'Use `{name.removeprefix("oriented_")}` instead.'
        )
        raise VTKVersionError(msg)


def _warn_deprecated_polyhedron_property(name: str) -> None:
    """Warn that a polyhedron property is replaced where VTK has the oriented faces."""
    if not _SUPPORTS_ORIENTED_POLYHEDRON_FACES:
        return
    # deprecated 0.50.0, remove once VTK 9.7 is no longer supported
    msg = (
        f'`{name}` is deprecated. Use `oriented_{name}` instead, in which a face shared '
        f'by two cells may be stored once.'
    )
    warn_external(msg, PyVistaDeprecationWarning)


# Nonlinear cell types and the linear cell type spanned by their corner points
_LINEAR_CELL_TYPES: dict[int, CellType] = {
    cell_type: linear_type
    for cell_type in CellType
    if (linear_type := cell_type._linear_type) not in (None, cell_type)
}


class UnstructuredGrid(PointGrid, UnstructuredGridFilters, _vtk.vtkUnstructuredGrid):
    """Dataset used for arbitrary combinations of all possible cell types.

    Can be initialized by the following:

    - Creating an empty grid
    - From a :vtk:`vtkPolyData` or :vtk:`vtkStructuredGrid` object
    - From cell, cell types, and point arrays
    - From a file

    Parameters
    ----------
    *args : str, :vtk:`vtkUnstructuredGrid`, iterable
        See examples below.

    deep : bool, default: False
        Whether to deep copy a :vtk:`vtkUnstructuredGrid` object.
        Default is ``False``. Keyword only.

    validate : bool | MeshValidationFields | sequence[MeshValidationFields], default: False
        Validate the mesh using :meth:`~pyvista.DataObjectFilters.validate_mesh` after
        initialization. Set this to ``True`` to validate all fields, or specify any
        combination of fields allowed by ``validate_mesh``.

        .. versionadded:: 0.47

    **kwargs : dict, optional
        Additional keyword arguments passed when reading from a file or loading
        from arrays.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> import vtk

    Create an empty grid

    >>> grid = pv.UnstructuredGrid()

    Copy a :vtk:`vtkUnstructuredGrid`

    >>> vtkgrid = vtk.vtkUnstructuredGrid()
    >>> grid = pv.UnstructuredGrid(vtkgrid)

    From a filename.

    >>> grid = pv.UnstructuredGrid(examples.hexbeamfile)
    >>> grid.plot(show_edges=True)

    From arrays. Here we create a single tetrahedron.

    >>> cells = [4, 0, 1, 2, 3]
    >>> celltypes = [pv.CellType.TETRA]
    >>> points = [
    ...     [1.0, 1.0, 1.0],
    ...     [1.0, -1.0, -1.0],
    ...     [-1.0, 1.0, -1.0],
    ...     [-1.0, -1.0, 1.0],
    ... ]
    >>> grid = pv.UnstructuredGrid(cells, celltypes, points)
    >>> grid.plot(show_edges=True)

    """

    _WRITERS: ClassVar[dict[str, type[BaseWriter]]] = _map_extensions(
        EnSightWriter, UnstructuredGridWriter, XMLUnstructuredGridWriter, *_HDF_WRITERS
    )

    def __init__(
        self,
        *args,
        deep: bool = False,
        validate: bool | _NestedMeshValidationFields = False,
        **kwargs,
    ) -> None:
        """Initialize the unstructured grid."""
        super().__init__()

        if not args:
            return
        if len(args) == 1:
            if isinstance(args[0], _vtk.vtkUnstructuredGrid):
                if deep:
                    self.deep_copy(args[0])
                else:
                    self.shallow_copy(args[0])  # type: ignore[arg-type]

            elif isinstance(args[0], (str, Path)):
                self._from_file(args[0], **kwargs)

            elif isinstance(args[0], (_vtk.vtkStructuredGrid, _vtk.vtkPolyData)):
                vtkappend = _vtk.vtkAppendFilter()
                vtkappend.AddInputData(args[0])
                vtkappend.Update()
                self.shallow_copy(vtkappend.GetOutput())

            else:
                itype = type(args[0])
                msg = f'Cannot work with input type {itype}'
                raise TypeError(msg)

        # Cell dictionary creation
        elif len(args) == 2 and isinstance(args[0], dict) and isinstance(args[1], np.ndarray):
            self._from_cells_dict(args[0], args[1], deep=deep)
            self._check_for_consistency()

        elif len(args) == 3:
            arg0_is_seq = isinstance(args[0], (np.ndarray, Sequence))
            arg1_is_seq = isinstance(args[1], (np.ndarray, Sequence))
            arg2_is_seq = isinstance(args[2], (np.ndarray, Sequence))

            if all([arg0_is_seq, arg1_is_seq, arg2_is_seq]):
                self._from_arrays(args[0], args[1], args[2], deep=deep, **kwargs)
                self._check_for_consistency()
            else:
                msg = 'All input types must be sequences.'
                raise TypeError(msg)
        else:
            msg = (
                'Invalid parameters.  Initialization with arrays requires the '
                'following arrays:\n`cells`, `cell_type`, `points`'
            )
            raise TypeError(msg)

        if validate:
            self._validate_mesh(validate)

    def __repr__(self) -> str:
        """Return the standard representation."""
        return DataSet.__repr__(self)

    def __str__(self) -> str:
        """Return the standard str representation."""
        return DataSet.__str__(self)

    def _from_cells_dict(
        self,
        cells_dict: dict[np.uint8, _CellsDictValue],
        points: NDArray[_Real],
        *,
        deep: bool = True,
    ) -> None:
        if points.ndim != 2 or points.shape[-1] != 3:
            msg = 'Points array must be a [M, 3] array'
            raise ValueError(msg)

        nr_points = points.shape[0]
        regular_cells = _get_regular_cells_from_dict(cells_dict, nr_points)
        if regular_cells is None:
            cell_types, cells = create_mixed_cells(cells_dict, nr_points)
            self._from_arrays(cells, cell_types, points, deep=deep)
        else:
            cell_types, connectivity = regular_cells
            if not deep:
                connectivity = connectivity.copy()
            vtkcells = CellArray.from_regular_cells(connectivity, deep=deep)
            self._from_arrays(vtkcells, cell_types, points, deep=deep)

    def _from_arrays(
        self,
        cells: CellsLike | CellArray,
        cell_type: VectorLikeInt,
        points: MatrixLikeFloat,
        *,
        deep: bool = True,
        force_float: bool = True,
    ) -> None:
        """Create VTK unstructured grid from NumPy arrays.

        Parameters
        ----------
        cells : sequence[int]
            Array of cells. Each cell contains the number of points in the
            cell and the node numbers of the cell.

        cell_type : VectorLikeInt
            Cell types of each cell. Each cell type numbers can be found from
            vtk documentation. More efficient if using ``np.uint8``. See
            example below.

        points : MatrixLikeFloat
            NumPy array containing point locations.

        deep : bool, default: True
            When ``True``, makes a copy of the points array. Default
            ``False``. Cells and cell types are always copied.

        force_float : bool, default: True
            Casts the datatype to ``float32`` if points datatype is
            non-float. Set this to ``False`` to allow non-float types,
            though this may lead to truncation of intermediate floats when
            transforming datasets.

        Examples
        --------
        >>> import numpy as np
        >>> import pyvista as pv
        >>> cell0_ids = [8, 0, 1, 2, 3, 4, 5, 6, 7]
        >>> cell1_ids = [8, 8, 9, 10, 11, 12, 13, 14, 15]
        >>> cells = np.hstack((cell0_ids, cell1_ids))
        >>> cell_type = np.array(
        ...     [pv.CellType.HEXAHEDRON, pv.CellType.HEXAHEDRON], np.int8
        ... )

        >>> cell1 = np.array(
        ...     [
        ...         [0, 0, 0],
        ...         [1, 0, 0],
        ...         [1, 1, 0],
        ...         [0, 1, 0],
        ...         [0, 0, 1],
        ...         [1, 0, 1],
        ...         [1, 1, 1],
        ...         [0, 1, 1],
        ...     ],
        ...     dtype=np.float32,
        ... )

        >>> cell2 = np.array(
        ...     [
        ...         [0, 0, 2],
        ...         [1, 0, 2],
        ...         [1, 1, 2],
        ...         [0, 1, 2],
        ...         [0, 0, 3],
        ...         [1, 0, 3],
        ...         [1, 1, 3],
        ...         [0, 1, 3],
        ...     ],
        ...     dtype=np.float32,
        ... )

        >>> points = np.vstack((cell1, cell2))

        >>> grid = pv.UnstructuredGrid(cells, cell_type, points)

        """
        # convert to arrays upfront
        cell_type_array = np.asarray(cell_type)
        if cell_type_array.ndim == 2 and 1 in cell_type_array.shape:
            cell_type_array = cell_type_array.ravel()
        cell_type_array = _validation.validate_arrayN_unsigned(
            cell_type_array, dtype_out=np.uint8, name='cell_type'
        )
        point_array = np.asarray(points)

        # Convert to vtk arrays
        vtkcells = cells if isinstance(cells, _vtk.vtkCellArray) else CellArray(np.asarray(cells))
        self._check_cell_arrays(vtkcells, cell_type_array)
        vtk_cell_types = _vtk.numpy_to_vtk(cell_type_array, deep=deep)

        self.SetPoints(vtk_points(point_array, deep=deep, force_float=force_float))

        self.SetCells(vtk_cell_types, vtkcells)

    @staticmethod
    def _check_cell_arrays(cells: _vtk.vtkCellArray, cell_types: NDArray[np.uint8]) -> None:
        """Raise before VTK sees a cell type count mismatch or a malformed polyhedron."""
        n_cells = cells.GetNumberOfCells()
        if cell_types.size != n_cells:
            msg = (
                f'Number of cell types ({cell_types.size}) must match '
                f'the number of cells ({n_cells})'
            )
            raise ValueError(msg)
        if n_cells == 0 or cell_types.max() < CellType.POLYHEDRON:
            return
        invalid = _invalid_polyhedron_face_streams(
            _get_offset_array(cells), _get_connectivity_array(cells), cell_types
        )
        if invalid.any():
            msg = (
                f'Invalid polyhedron face stream for cell {np.flatnonzero(invalid)[0]}. '
                'Expected [n_faces, n_points, point_ids..., ...] with one record per face.'
            )
            raise CellSizeError(msg)

    def _check_for_consistency(self) -> None:
        """Check if size of offsets and ``celltypes`` match the number of cells.

        Checks if the number of offsets and ``celltypes`` correspond to
        the number of cells. Called after initialization of the self
        from arrays.
        """
        if self.n_cells != self.celltypes.size:
            msg = (
                f'Number of cell types ({self.celltypes.size}) '
                f'must match the number of cells {self.n_cells})'
            )
            raise ValueError(msg)

        if self.n_cells != self.cell_offsets.size - 1:  # pragma: no cover
            msg = (
                f'Size of the offsets ({self.cell_offsets.size}) '
                f'must be one greater than the number of cells ({self.n_cells})'
            )
            raise ValueError(msg)

    @property
    def cells(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the cell data as a NumPy object.

        This is the old style VTK data layout::

           [n0, p0_0, p0_1, ..., p0_n, n1, p1_0, p1_1, ..., p1_n, ...]

        where ``n0`` is the number of points in cell 0, and ``pX_Y`` is
        point Y in cell X.

        For example, a triangle and a line might be represented as::

           [3, 0, 1, 2, 2, 0, 1]

        Where the two individual cells would be ``[3, 0, 1, 2]`` and ``[2, 0, 1]``.

        See Also
        --------
        pyvista.DataSet.get_cell
        pyvista.UnstructuredGrid.cell_connectivity
        pyvista.UnstructuredGrid.cell_offsets
        pyvista.UnstructuredGrid.polyhedron_faces
        pyvista.UnstructuredGrid.polyhedron_face_locations

        Notes
        -----
        The array returned cannot be modified in place and will raise a
        ``ValueError`` if attempted.

        You can, however, set the cells directly. See the example.

        For ``POLYHEDRON`` cells, only the points of each cell are stored here. The
        faces are stored separately, so this array is not the connectivity array used
        to define the cell. Use :attr:`~pyvista.UnstructuredGrid.polyhedron_faces` and
        :attr:`~pyvista.UnstructuredGrid.polyhedron_face_locations` to get them.

        Examples
        --------
        Return the indices of the first two cells from the example hex
        beam. Note how the cells have "padding" indicating the number
        of points per cell.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> grid = examples.load_hexbeam()
        >>> grid.cells[:18]
        array([ 8,  0,  2,  8,  7, 27, 36, 90, 81,  8,  2,  1,  4,  8, 36, 18, 54,
               90]...)

        While you cannot change the array inplace, you can overwrite it. For example:

        >>> grid.cells = [8, 0, 1, 2, 3, 4, 5, 6, 7]

        Create a grid with a single tetrahedron defined as a polyhedron. The cells
        only contain its four points and not its faces.

        >>> points = [[0, 0, 0], [1, 0, 0], [0.5, 0.5, 0], [0, 0, 1]]
        >>> faces = [4, 3, 0, 1, 2, 3, 0, 1, 3, 3, 0, 2, 3, 3, 1, 2, 3]
        >>> grid = pv.UnstructuredGrid(
        ...     [len(faces), *faces], [pv.CellType.POLYHEDRON], points
        ... )
        >>> grid.cells
        array([4, 0, 1, 2, 3]...)

        """
        # Flag this array as read only to ensure users do not attempt to write to it.
        self._get_cells().ExportLegacyFormat(arr := _vtk.vtkIdTypeArray())
        array = _vtk.vtk_to_numpy(arr)
        array.flags['WRITEABLE'] = False
        return array

    @cells.setter
    def cells(self, cells: VectorLikeInt) -> None:
        vtk_idarr = numpy_to_idarr(cells, deep=False, return_ind=False)
        self._get_cells().ImportLegacyFormat(vtk_idarr)

    def _get_cells(self) -> _vtk.vtkCellArray:
        cells = self.GetCells()
        return _vtk.vtkCellArray() if cells is None else cells  # type: ignore[redundant-expr]

    @property
    def faces(self) -> NDArray[np.signedinteger] | None:
        """Return the polyhedron faces.

        .. deprecated:: 0.45.0
            This property is deprecated and will be removed in a future release.
            VTK has deprecated ``GetFaces`` and ``GetFaceLocations`` in VTK 9.4 and
            may be removed in a future release of VTK. Please use
            ``polyhedron_faces`` instead.

        Returns
        -------
        numpy.ndarray | None
            Array of faces.

        """
        return convert_array(self.GetFaces())

    @property
    def polyhedron_faces(self) -> NDArray[np.signedinteger]:
        """Return the polyhedron faces.

        .. deprecated:: 0.50
            With VTK 10 or newer, use
            :attr:`oriented_polyhedron_faces` instead.
            No warning is emitted with an older VTK.

        Returns
        -------
        numpy.ndarray
            Array of faces.

        """
        _warn_deprecated_polyhedron_property('polyhedron_faces')
        return self._polyhedron_faces

    @property
    def _polyhedron_faces(self) -> NDArray[np.signedinteger]:
        """Return the polyhedron faces as VTK stores them."""
        if pv.vtk_version_info < (9, 4):
            polyhedron_faces = pv.convert_array(self.GetFaces())

            if polyhedron_faces is None:
                return np.array([], dtype=int)

            cell_faces = []
            i = 0

            while i < len(polyhedron_faces):
                faces_: list[VectorLikeInt] = []
                n_faces = polyhedron_faces[i]
                i += 1

                while len(faces_) < n_faces:
                    n_vertices = polyhedron_faces[i]
                    faces_.append([n_vertices, *polyhedron_faces[i + 1 : i + 1 + n_vertices]])
                    i += n_vertices + 1

                cell_faces.append(np.concatenate(faces_))

            return np.concatenate(cell_faces)

        else:
            faces = self._stored_polyhedron_faces()
            if faces is None:
                return np.array([], dtype=int)  # type: ignore[unreachable]

            faces.ExportLegacyFormat(arr := _vtk.vtkIdTypeArray())
            return convert_array(arr)

    @property
    def face_locations(self) -> NDArray[np.signedinteger] | None:
        """Return polyhedron face locations.

        .. deprecated:: 0.45.0
            This property is deprecated and will be removed in a future release.
            VTK has deprecated ``GetFaces`` and ``GetFaceLocations`` in VTK 9.4 and
            may be removed in a future release of VTK. Please use
            ``polyhedron_face_locations`` instead.

        Returns
        -------
        numpy.ndarray | None
            Array of face locations.

        """
        return convert_array(self.GetFaceLocations())

    @property
    def polyhedron_face_locations(self) -> NDArray[np.signedinteger]:
        """Return the polyhedron face locations.

        .. deprecated:: 0.50
            With VTK 10 or newer, use
            :attr:`oriented_polyhedron_face_locations` instead.
            No warning is emitted with an older VTK.

        Returns
        -------
        numpy.ndarray
            Array of faces.

        """
        _warn_deprecated_polyhedron_property('polyhedron_face_locations')
        return self._polyhedron_face_locations

    @property
    def _polyhedron_face_locations(self) -> NDArray[np.signedinteger]:
        """Return the polyhedron face locations as VTK stores them."""
        if pv.vtk_version_info < (9, 4):
            polyhedron_faces = pv.convert_array(self.GetFaces())

            if polyhedron_faces is None:
                return np.array([], dtype=int)

            i, face_counts = 0, []

            while i < len(polyhedron_faces):
                n_faces = polyhedron_faces[i]
                face_counts.append(n_faces)
                face_count = 0
                i += 1

                while face_count < n_faces:
                    i += int(polyhedron_faces[i]) + 1
                    face_count += 1

            locations = [[0]] * self.n_cells
            face_count = 0

            for cell_id, n_faces in zip(
                np.flatnonzero(self.celltypes == pv.CellType.POLYHEDRON),
                face_counts,
                strict=True,
            ):
                locations[cell_id] = [n_faces, *(np.arange(n_faces) + face_count)]
                face_count += n_faces

            return np.concatenate(locations)

        else:
            faces = self._stored_polyhedron_face_locations()
            if faces is None:
                return np.array([], dtype=int)  # type: ignore[unreachable]

            faces.ExportLegacyFormat(arr := _vtk.vtkIdTypeArray())
            return convert_array(arr)

    def _stored_polyhedron_faces(self) -> _vtk.vtkCellArray | None:
        """Return the polyhedron faces cell array as VTK stores it."""
        if _SUPPORTS_ORIENTED_POLYHEDRON_FACES:
            return self.GetOrientedPolyhedronFaces()
        return self.GetPolyhedronFaces()

    def _stored_polyhedron_face_locations(self) -> _vtk.vtkCellArray | None:
        """Return the polyhedron face locations cell array as VTK stores it."""
        if _SUPPORTS_ORIENTED_POLYHEDRON_FACES:
            return self.GetOrientedPolyhedronFaceLocations()
        return self.GetPolyhedronFaceLocations()

    def _get_polyhedron_faces(self, name: str) -> _vtk.vtkCellArray:
        """Return the polyhedron faces cell array, or raise on a VTK that has none."""
        _require_polyhedron_face_cell_arrays(name)
        faces = self._stored_polyhedron_faces()
        return _vtk.vtkCellArray() if faces is None else faces  # type: ignore[redundant-expr]

    def _get_polyhedron_face_locations(self, name: str) -> _vtk.vtkCellArray:
        """Return the polyhedron face locations cell array, or raise on an old VTK."""
        _require_polyhedron_face_cell_arrays(name)
        locations = self._stored_polyhedron_face_locations()
        return _vtk.vtkCellArray() if locations is None else locations  # type: ignore[redundant-expr]

    @property
    def polyhedron_face_offsets(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the offsets array of the polyhedron faces.

        Every :attr:`~pyvista.CellType.POLYHEDRON` in the grid contributes its faces to
        one shared cell array. The offsets array has one value per face plus one, and
        stores the index into :attr:`polyhedron_face_connectivity` at which each face
        begins. The point ids of face ``i`` run from ``polyhedron_face_offsets[i]`` to
        ``polyhedron_face_offsets[i + 1]`` in :attr:`polyhedron_face_connectivity`.

        The faces are shared across the whole grid, so which of them belong to which
        cell is recorded separately in :attr:`polyhedron_face_location_offsets` and
        :attr:`polyhedron_face_location_connectivity`.

        A grid holding no polyhedron has no faces for VTK to store, and the array is
        ``[0]``.

        .. deprecated:: 0.50
            With VTK 10 or newer, use
            :attr:`oriented_polyhedron_face_offsets` instead.
            No warning is emitted with an older VTK.

        .. versionadded:: 0.49

        Returns
        -------
        numpy.ndarray
            Array of face offsets with one value per polyhedron face plus one.

        Raises
        ------
        pyvista.core.errors.VTKVersionError
            If VTK is older than 9.4, which stores polyhedra as a single padded face
            stream instead.

        See Also
        --------
        polyhedron_face_connectivity
            Point ids that define the faces.
        polyhedron_face_location_offsets
            Index into the face ids at which each cell begins.
        polyhedron_faces
            Faces in the legacy padded format.
        cell_offsets
            Offsets of the cells themselves, which do not describe a polyhedron.

        Notes
        -----
        This property is read-only. VTK can only replace the faces together with the
        cells, the cell types and the face locations, so there is no way to assign the
        faces alone without leaving the grid inconsistent. Build a new grid instead.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> grid = examples.cells.Polyhedron()
        >>> grid.polyhedron_face_offsets
        array([ 0,  3,  6,  9, 12]...)

        The single tetrahedral polyhedron has four triangular faces.

        >>> len(grid.polyhedron_face_offsets) - 1
        4

        The offsets and connectivity together describe each face.

        >>> start, stop = grid.polyhedron_face_offsets[:2]
        >>> grid.polyhedron_face_connectivity[start:stop]
        array([0, 2, 1]...)

        """
        _warn_deprecated_polyhedron_property('polyhedron_face_offsets')
        return _get_offsets(self._get_polyhedron_faces('polyhedron_face_offsets'))

    @property
    def polyhedron_face_connectivity(
        self,
    ) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the connectivity array of the polyhedron faces.

        The connectivity array stores the point ids of every polyhedron face in the
        grid, one face after another and without any padding. Use
        :attr:`polyhedron_face_offsets` to determine where each face begins and ends.

        .. deprecated:: 0.50
            With VTK 10 or newer, use
            :attr:`oriented_polyhedron_face_connectivity` instead.
            No warning is emitted with an older VTK.

        .. versionadded:: 0.49

        Returns
        -------
        numpy.ndarray
            Point ids that define the polyhedron faces.

        Raises
        ------
        pyvista.core.errors.VTKVersionError
            If VTK is older than 9.4, which stores polyhedra as a single padded face
            stream instead.

        See Also
        --------
        polyhedron_face_offsets
            Index into this array at which each face begins.
        polyhedron_face_location_connectivity
            Ids of the faces that make up each cell.
        polyhedron_faces
            Faces in the legacy padded format.
        cell_connectivity
            Connectivity of the cells themselves, which is empty for a polyhedron.

        Notes
        -----
        This property is read-only. VTK can only replace the faces together with the
        cells, the cell types and the face locations, so there is no way to assign the
        faces alone without leaving the grid inconsistent. Build a new grid instead.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> grid = examples.cells.Polyhedron()
        >>> grid.polyhedron_face_connectivity
        array([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]...)

        The array is read-only and writing to it raises a ``ValueError``.

        >>> grid.polyhedron_face_connectivity.flags['WRITEABLE']
        False

        """
        _warn_deprecated_polyhedron_property('polyhedron_face_connectivity')
        return _get_connectivity(self._get_polyhedron_faces('polyhedron_face_connectivity'))

    @property
    def polyhedron_face_location_offsets(
        self,
    ) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the offsets array of the polyhedron face locations.

        The offsets array has :attr:`~pyvista.DataSet.n_cells` ``+ 1`` values and stores
        the index into :attr:`polyhedron_face_location_connectivity` at which each cell
        begins. The face ids of cell ``i`` run from
        ``polyhedron_face_location_offsets[i]`` to
        ``polyhedron_face_location_offsets[i + 1]`` in
        :attr:`polyhedron_face_location_connectivity`.

        Every cell has an entry, not just the polyhedra. A cell that is not a
        :attr:`~pyvista.CellType.POLYHEDRON` has no faces of its own, so its two offsets
        are equal and its slice is empty. A grid holding no polyhedron at all has no
        face locations for VTK to store, and the array is ``[0]``.

        .. deprecated:: 0.50
            With VTK 10 or newer, use
            :attr:`oriented_polyhedron_face_location_offsets` instead.
            No warning is emitted with an older VTK.

        .. versionadded:: 0.49

        Returns
        -------
        numpy.ndarray
            Array of face location offsets with ``n_cells + 1`` values.

        Raises
        ------
        pyvista.core.errors.VTKVersionError
            If VTK is older than 9.4, which stores polyhedra as a single padded face
            stream instead.

        See Also
        --------
        polyhedron_face_location_connectivity
            Ids of the faces that make up each cell.
        polyhedron_face_offsets
            Index into the point ids at which each face begins.
        polyhedron_face_locations
            Face locations in the legacy padded format.

        Notes
        -----
        This property is read-only. VTK can only replace the face locations together
        with the cells, the cell types and the faces, so there is no way to assign them
        alone without leaving the grid inconsistent. Build a new grid instead.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> grid = examples.cells.Polyhedron()
        >>> grid.polyhedron_face_location_offsets
        array([0, 4]...)

        There is one entry per cell regardless of whether the cell is a polyhedron.

        >>> len(grid.polyhedron_face_location_offsets) - 1 == grid.n_cells
        True

        """
        _warn_deprecated_polyhedron_property('polyhedron_face_location_offsets')
        return _get_offsets(
            self._get_polyhedron_face_locations('polyhedron_face_location_offsets')
        )

    @property
    def polyhedron_face_location_connectivity(
        self,
    ) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the connectivity array of the polyhedron face locations.

        The connectivity array stores the ids of the faces that make up each cell, one
        cell after another and without any padding. A face id indexes
        :attr:`polyhedron_face_offsets`. Use
        :attr:`polyhedron_face_location_offsets` to determine where each cell begins and
        ends.

        .. deprecated:: 0.50
            With VTK 10 or newer, use
            :attr:`oriented_polyhedron_face_location_connectivity` instead.
            No warning is emitted with an older VTK.

        .. versionadded:: 0.49

        Returns
        -------
        numpy.ndarray
            Ids of the faces that make up each cell.

        Raises
        ------
        pyvista.core.errors.VTKVersionError
            If VTK is older than 9.4, which stores polyhedra as a single padded face
            stream instead.

        See Also
        --------
        polyhedron_face_location_offsets
            Index into this array at which each cell begins.
        polyhedron_face_connectivity
            Point ids that define the faces these ids refer to.
        polyhedron_face_locations
            Face locations in the legacy padded format.

        Notes
        -----
        This property is read-only. VTK can only replace the face locations together
        with the cells, the cell types and the faces, so there is no way to assign them
        alone without leaving the grid inconsistent. Build a new grid instead.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> grid = examples.cells.Polyhedron()
        >>> grid.polyhedron_face_location_connectivity
        array([0, 1, 2, 3]...)

        Follow a face id back to the point ids of that face.

        >>> face = grid.polyhedron_face_location_connectivity[0]
        >>> start, stop = grid.polyhedron_face_offsets[face : face + 2]
        >>> grid.polyhedron_face_connectivity[start:stop]
        array([0, 2, 1]...)

        """
        _warn_deprecated_polyhedron_property('polyhedron_face_location_connectivity')
        return _get_connectivity(
            self._get_polyhedron_face_locations('polyhedron_face_location_connectivity')
        )

    @property
    def oriented_polyhedron_faces(self) -> NDArray[np.signedinteger]:
        """Return the oriented polyhedron faces.

        Each face is stored as its number of points followed by its point ids. A
        face shared by two cells may be stored once, and
        :attr:`oriented_polyhedron_face_locations` records which cells use it and in
        which direction.

        Requires VTK 10 or newer.

        .. versionadded:: 0.50

        Returns
        -------
        numpy.ndarray
            Array of faces in the legacy padded format.

        See Also
        --------
        oriented_polyhedron_face_offsets
            Index at which each face begins, without padding.
        oriented_polyhedron_face_connectivity
            Point ids of the faces, without padding.
        oriented_polyhedron_face_locations
            Faces that make up each cell.

        Examples
        --------
        >>> from pyvista import examples
        >>> grid = examples.cells.Polyhedron()
        >>> grid.oriented_polyhedron_faces  # doctest:+SKIP
        array([3, 0, 2, 1, 3, 0, 1, 3, 3, 0, 3, 2, 3, 1, 2, 3])

        """
        _require_oriented_polyhedron_faces('oriented_polyhedron_faces')
        return self._polyhedron_faces

    @property
    def oriented_polyhedron_face_locations(self) -> NDArray[np.signedinteger]:
        """Return the oriented polyhedron face locations.

        Each cell is stored as its number of faces followed by the ids of those faces
        in :attr:`oriented_polyhedron_faces`. A face shared by two cells may be stored
        once, and the cell that traverses face ``n`` in reverse lists it as
        ``-(n + 1)``.

        Requires VTK 10 or newer.

        .. versionadded:: 0.50

        Returns
        -------
        numpy.ndarray
            Array of face locations in the legacy padded format.

        See Also
        --------
        oriented_polyhedron_face_location_offsets
            Index at which each cell begins, without padding.
        oriented_polyhedron_face_location_connectivity
            Face ids of the cells, without padding.
        oriented_polyhedron_faces
            Faces these ids refer to.

        Examples
        --------
        >>> from pyvista import examples
        >>> grid = examples.cells.Polyhedron()
        >>> grid.oriented_polyhedron_face_locations  # doctest:+SKIP
        array([4, 0, 1, 2, 3])

        """
        _require_oriented_polyhedron_faces('oriented_polyhedron_face_locations')
        return self._polyhedron_face_locations

    @property
    def oriented_polyhedron_face_offsets(self) -> NDArray[np.signedinteger]:
        """Return the offsets array of the oriented polyhedron faces.

        The array has one value per stored face plus one. The point ids of face ``i``
        run from ``oriented_polyhedron_face_offsets[i]`` to
        ``oriented_polyhedron_face_offsets[i + 1]`` in
        :attr:`oriented_polyhedron_face_connectivity`. A face shared by two cells may
        be stored once.

        Requires VTK 10 or newer.

        .. versionadded:: 0.50

        Returns
        -------
        numpy.ndarray
            Array of face offsets.

        See Also
        --------
        oriented_polyhedron_face_connectivity
            Point ids that define the faces.
        oriented_polyhedron_face_location_offsets
            Index into the face ids at which each cell begins.
        oriented_polyhedron_faces
            Faces in the legacy padded format.

        Examples
        --------
        >>> from pyvista import examples
        >>> grid = examples.cells.Polyhedron()
        >>> grid.oriented_polyhedron_face_offsets  # doctest:+SKIP
        array([ 0,  3,  6,  9, 12])

        """
        name = 'oriented_polyhedron_face_offsets'
        _require_oriented_polyhedron_faces(name)
        return _get_offsets(self._get_polyhedron_faces(name))

    @property
    def oriented_polyhedron_face_connectivity(self) -> NDArray[np.signedinteger]:
        """Return the connectivity array of the oriented polyhedron faces.

        The array stores the point ids of every stored polyhedron face, one face after
        another and without any padding. Use :attr:`oriented_polyhedron_face_offsets`
        to determine where each face begins and ends.

        Requires VTK 10 or newer.

        .. versionadded:: 0.50

        Returns
        -------
        numpy.ndarray
            Array of face point ids.

        See Also
        --------
        oriented_polyhedron_face_offsets
            Index at which each face begins.
        oriented_polyhedron_face_location_connectivity
            Ids of the faces that make up each cell.
        oriented_polyhedron_faces
            Faces in the legacy padded format.

        Examples
        --------
        >>> from pyvista import examples
        >>> grid = examples.cells.Polyhedron()
        >>> grid.oriented_polyhedron_face_connectivity  # doctest:+SKIP
        array([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])

        """
        name = 'oriented_polyhedron_face_connectivity'
        _require_oriented_polyhedron_faces(name)
        return _get_connectivity(self._get_polyhedron_faces(name))

    @property
    def oriented_polyhedron_face_location_offsets(self) -> NDArray[np.signedinteger]:
        """Return the offsets array of the oriented polyhedron face locations.

        The array has :attr:`~pyvista.DataSet.n_cells` ``+ 1`` values. The face ids of
        cell ``i`` run from ``oriented_polyhedron_face_location_offsets[i]`` to
        ``oriented_polyhedron_face_location_offsets[i + 1]`` in
        :attr:`oriented_polyhedron_face_location_connectivity`.

        Requires VTK 10 or newer.

        .. versionadded:: 0.50

        Returns
        -------
        numpy.ndarray
            Array of face location offsets.

        See Also
        --------
        oriented_polyhedron_face_location_connectivity
            Ids of the faces that make up each cell.
        oriented_polyhedron_face_offsets
            Index into the point ids at which each face begins.
        oriented_polyhedron_face_locations
            Face locations in the legacy padded format.

        Examples
        --------
        >>> from pyvista import examples
        >>> grid = examples.cells.Polyhedron()
        >>> grid.oriented_polyhedron_face_location_offsets  # doctest:+SKIP
        array([0, 4])

        """
        name = 'oriented_polyhedron_face_location_offsets'
        _require_oriented_polyhedron_faces(name)
        return _get_offsets(self._get_polyhedron_face_locations(name))

    @property
    def oriented_polyhedron_face_location_connectivity(self) -> NDArray[np.signedinteger]:
        """Return the connectivity array of the oriented polyhedron face locations.

        The array stores the ids of the faces that make up each cell, one cell after
        another and without any padding. A face id ``n >= 0`` indexes
        :attr:`oriented_polyhedron_face_offsets`. A face shared by two cells may be
        stored once, and the cell that traverses face ``n`` in reverse lists it as
        ``-(n + 1)``.

        Requires VTK 10 or newer.

        .. versionadded:: 0.50

        Returns
        -------
        numpy.ndarray
            Array of face ids.

        See Also
        --------
        oriented_polyhedron_face_location_offsets
            Index at which each cell begins.
        oriented_polyhedron_face_connectivity
            Point ids that define the faces.
        oriented_polyhedron_face_locations
            Face locations in the legacy padded format.

        Examples
        --------
        >>> from pyvista import examples
        >>> grid = examples.cells.Polyhedron()
        >>> grid.oriented_polyhedron_face_location_connectivity  # doctest:+SKIP
        array([0, 1, 2, 3])

        """
        name = 'oriented_polyhedron_face_location_connectivity'
        _require_oriented_polyhedron_faces(name)
        return _get_connectivity(self._get_polyhedron_face_locations(name))

    @property
    def cells_dict(  # numpydoc ignore=RT01
        self,
    ) -> dict[np.uint8, NDArray[np.signedinteger] | list[NDArray[np.signedinteger]]]:
        """Return a dictionary that contains all cells mapped from cell types.

        This function returns a :class:`numpy.ndarray` for each cell
        type in an ordered fashion. For a cell type whose cells all have
        the same number of points the value is a single ``[N, D]`` array;
        for a cell type with a data-defined number of points whose cells
        differ in size (for example, :attr:`~pyvista.CellType.POLYGON`) the value
        is instead a list of ``N`` 1D arrays, one per cell.

        .. versionchanged:: 0.46

            An empty dict ``{}`` is returned instead of ``None`` if
            the input is empty.

        .. versionchanged:: 0.49

            Cell types with a data-defined number of points are now
            supported (previously this raised a ``ValueError``).

        Returns
        -------
        dict
            A dictionary mapping containing all cells of this unstructured grid.
            Structure: cell type (:class:`numpy.uint8`) -> cells (:class:`numpy.ndarray`).

        See Also
        --------
        pyvista.DataSet.get_cell

        Examples
        --------
        Return the cells dictionary of the sample hex beam. Note how
        there is only one key/value pair as the hex beam example is
        composed of only all hexahedral cells, which is
        ``CellType.HEXAHEDRON``, which evaluates to 12.

        Also note how there is no padding for the cell array. This
        approach may be more helpful than the ``cells`` property when
        extracting cells.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> hex_beam = pv.read(examples.hexbeamfile)
        >>> hex_beam.cells_dict  # doctest:+SKIP
        {12: array([[ 0,  2,  8,  7, 27, 36, 90, 81],
                [ 2,  1,  4,  8, 36, 18, 54, 90],
                [ 7,  8,  6,  5, 81, 90, 72, 63],
                ...
                [44, 26, 62, 98, 11, 10, 13, 17],
                [89, 98, 80, 71, 16, 17, 15, 14],
                [98, 62, 53, 80, 17, 13, 12, 15]])}

        """
        return get_mixed_cells(self)

    @property
    def cell_offsets(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the offsets array.

        The offsets array has :attr:`~pyvista.DataSet.n_cells` ``+ 1`` values and
        stores the index into :attr:`cell_connectivity` at which each cell begins. The
        point ids of cell ``i`` are ``cell_connectivity[cell_offsets[i]:cell_offsets[i + 1]]``.

        .. versionadded:: 0.49

        Returns
        -------
        numpy.ndarray
            Array of cell offsets with ``n_cells + 1`` values.

        See Also
        --------
        cell_connectivity
            Point ids that define the cells.
        cells
            Cells in the legacy padded format.
        celltypes
            Cell type of each cell.
        pyvista.PolyData.face_offsets
            Equivalent property for the faces of a polygonal mesh.
        polyhedron_face_offsets
            Offsets for the faces of polyhedral cells, which VTK stores separately
            from the cell offsets.

        Notes
        -----
        The returned array is read-only and cannot be modified in place. To change
        the offsets, assign a new array to this property. The number of cells must
        not change, since :attr:`celltypes` must stay in sync; to change the number
        of cells, assign to :attr:`cells` or build a new grid. See the examples below.

        Examples
        --------
        Return the cell offset array. Since this mesh is composed of all hexahedral
        cells, note how each cell starts at 8 greater than the prior cell.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> hex_beam = pv.read(examples.hexbeamfile)
        >>> hex_beam.cell_offsets
        array([  0,   8,  16,  24,  32,  40,  48,  56,  64,  72,  80,  88,  96,
               104, 112, 120, 128, 136, 144, 152, 160, 168, 176, 184, 192, 200,
               208, 216, 224, 232, 240, 248, 256, 264, 272, 280, 288, 296, 304,
               312, 320]...)

        The array is read-only and writing to it raises a ``ValueError``.

        >>> hex_beam.cell_offsets.flags['WRITEABLE']
        False

        """
        return _get_offsets(self._get_cells())

    @cell_offsets.setter
    def cell_offsets(self, offsets: VectorLikeInt) -> None:
        self._replace_cell_array(_make_cell_array(offsets, self.cell_connectivity))

    @property
    def cell_connectivity(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the connectivity array.

        The connectivity array stores the point ids of every cell, one cell after
        another and without any padding. It is effectively :attr:`cells` without the
        padding. Use :attr:`cell_offsets` to determine where each cell begins and ends.

        .. versionchanged:: 0.49
            The property is now settable, and modifying the returned array in place is
            deprecated.

        .. warning::
            Modifying the returned array in place is deprecated. The array becomes
            read-only in v0.52, matching :attr:`pyvista.PolyData.face_connectivity`
            and :attr:`pyvista.CellArray.cell_connectivity`. Assign a new array to
            this property instead.

            No runtime warning is emitted, since nothing can hook
            ``ndarray.__setitem__``. This is a documentation-only deprecation, so do
            not expect a warning to tell you when the array is written to.

        Returns
        -------
        numpy.ndarray
            Point ids that define the cells.

        See Also
        --------
        cell_offsets
            Index into this array at which each cell begins.
        cells
            Cells in the legacy padded format.
        pyvista.DataSet.get_cell
        pyvista.PolyData.face_connectivity
            Equivalent property for the faces of a polygonal mesh.
        polyhedron_face_connectivity
            Point ids for the faces of polyhedral cells, which VTK stores separately
            from the cell connectivity.

        Notes
        -----
        The returned array is still writeable, but modifying it in place is deprecated
        and it becomes read-only in v0.52. To change the connectivity, assign a new
        array to this property. The input is copied, so the grid never aliases an array
        that may be modified later. The new connectivity must remain consistent with the
        current :attr:`cell_offsets`; to replace both at once, assign to :attr:`cells`
        or build a new grid.

        Unlike :attr:`pyvista.PolyData.faces`, :attr:`cells` does not accept a
        :class:`pyvista.CellArray`, so a grid cannot wrap connectivity that the caller
        keeps a handle to. Every route here copies.

        Examples
        --------
        Return the cell connectivity for the first two cells.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> hex_beam = pv.read(examples.hexbeamfile)
        >>> hex_beam.cell_connectivity[:16]
        array([ 0,  2,  8,  7, 27, 36, 90, 81,  2,  1,  4,  8, 36, 18, 54, 90]...)

        Assign a new array to change it.

        >>> connectivity = hex_beam.cell_connectivity.copy()
        >>> connectivity[0] = 1
        >>> hex_beam.cell_connectivity = connectivity
        >>> hex_beam.cell_connectivity[:8]
        array([ 1,  2,  8,  7, 27, 36, 90, 81]...)

        To change the number of cells, or the number of points in a cell of fixed
        size, build a new grid so that :attr:`celltypes` can change with it.

        >>> grid = pv.UnstructuredGrid(
        ...     [8, 0, 2, 8, 7, 27, 36, 90, 81],
        ...     [pv.CellType.HEXAHEDRON],
        ...     hex_beam.points,
        ... )
        >>> grid.n_cells
        1

        Note that arrays derived from the old topology are not recomputed by either
        approach and should be removed or regenerated.

        """
        # Deprecated writeability on 0.49.0. Unlike `PolyData.face_connectivity` and
        # `CellArray.cell_connectivity`, which are new names and read-only from the
        # start, this property already existed and returned a writeable array, so the
        # array stays writeable for a transition period rather than breaking callers.
        if pv.version_info >= (0, 52):  # pragma: no cover
            msg = (
                'Make `UnstructuredGrid.cell_connectivity` read-only, matching '
                '`PolyData.face_connectivity` and `CellArray.cell_connectivity`.'
            )
            raise RuntimeError(msg)
        return _get_connectivity_array(self._get_cells())

    @cell_connectivity.setter
    def cell_connectivity(self, connectivity: VectorLikeInt) -> None:
        self._replace_cell_array(_make_cell_array(self.cell_offsets, connectivity))

    def _replace_cell_array(self, cell_array: CellArray) -> None:
        """Replace the cell array, keeping :attr:`celltypes` in sync.

        :attr:`celltypes` is not part of the cell array, so it is carried over
        unchanged. The new cells must therefore still be described by it: both the
        number of cells and, for every cell type with a fixed size, the number of
        points per cell.

        A polyhedron is described by a separate face stream which the cell array does
        not carry, so grids containing one are rejected rather than silently emptied.

        """
        celltypes = self.celltypes
        if CellType.POLYHEDRON in celltypes:
            msg = (
                "Cell type 'POLYHEDRON' cannot be modified by setting `cell_offsets` or "
                '`cell_connectivity` because a polyhedron is defined by its faces, not a '
                'flat list of point indices. Set `cells` or create a new '
                '`UnstructuredGrid` instead.'
            )
            raise ValueError(msg)

        new_sizes = np.diff(cell_array.cell_offsets)
        old_sizes = np.diff(self.cell_offsets)
        n_cells = cell_array.n_cells
        if n_cells != celltypes.size:
            msg = (
                f'Number of cells ({n_cells}) does not match the number of cell types '
                f'({celltypes.size}). The number of cells cannot be changed by setting '
                f'`cell_offsets` or `cell_connectivity` because `celltypes` must stay '
                f'in sync. Set `cells` or create a new `UnstructuredGrid` instead.'
            )
            raise ValueError(msg)

        # Only cells whose size changed are checked. A cell type with a variable
        # number of points, e.g. POLYGON, may be resized freely, and a mesh that was
        # already inconsistent is left as it was rather than being newly rejected.
        resized = np.flatnonzero(new_sizes != old_sizes)
        for index in resized:
            cell_type = CellType(int(celltypes[index]))
            try:
                expected = cell_type.n_points
            except ValueError:
                continue
            msg = (
                f'Cell {index} would have {new_sizes[index]} '
                f'points but its cell type {cell_type.name} requires {expected}. '
                f'Setting `cell_offsets` or `cell_connectivity` must keep every cell '
                f'consistent with `celltypes`. Set `cells` or create a new '
                f'`UnstructuredGrid` instead.'
            )
            raise ValueError(msg)

        self.SetCells(self._get_cell_types_array(), cell_array)

    def linear_copy(self, *, deep: bool = False) -> UnstructuredGrid:
        """Return a copy of the unstructured grid containing only linear cells.

        Each nonlinear cell below becomes the linear cell through its corner
        points. Its other points stay in the grid, unused by the new cell.
        Call :meth:`~pyvista.UnstructuredGridFilters.remove_unused_points` or
        :meth:`~pyvista.UnstructuredGridFilters.clean` on the output to remove them.

        {_linear_copy_docs_insert()}

        .. versionchanged:: 0.50

            All of the cell types above are converted, and each converted
            cell keeps only its corner points.

        Parameters
        ----------
        deep : bool, default: False
            When ``True``, makes a copy of the points array.
            Cells and cell types are always copied.

        Returns
        -------
        pyvista.UnstructuredGrid
            UnstructuredGrid containing only linear cells when
            ``deep=False``.

        """
        lgrid = self.copy(deep=deep)

        celltypes = self.celltypes
        cell_array = self._get_cells()
        offsets = _get_offset_array(cell_array)
        connectivity = _get_connectivity_array(cell_array)
        sizes = np.diff(offsets)

        linear_types = celltypes.copy()
        linear_sizes = sizes.copy()
        for value in np.unique(celltypes).tolist():
            if (linear_type := _LINEAR_CELL_TYPES.get(value)) is None:
                continue
            mask = celltypes == value
            linear_types[mask] = linear_type
            if linear_type == CellType.POLYGON:
                linear_sizes[mask] = sizes[mask] // 2
            else:
                linear_sizes[mask] = linear_type.n_points

        if np.array_equal(linear_sizes, sizes):
            cells = _vtk.vtkCellArray()
            cells.DeepCopy(cell_array)
        else:
            linear_offsets = np.empty_like(offsets)
            linear_offsets[0] = 0
            np.cumsum(linear_sizes, out=linear_offsets[1:])
            # VTK lists the corner points before the other points of each cell.
            indices = np.repeat(offsets[:-1] - linear_offsets[:-1], linear_sizes)
            indices += np.arange(linear_offsets[-1], dtype=offsets.dtype)
            cells = CellArray.from_arrays(linear_offsets, connectivity[indices])

        vtk_cell_type = _vtk.numpy_to_vtk(linear_types, deep=True)
        if pv.vtk_version_info >= (9, 5):
            face_locations = self._stored_polyhedron_face_locations()
            faces = self._stored_polyhedron_faces()
            lgrid.SetPolyhedralCells(vtk_cell_type, cells, face_locations, faces)
        else:
            vtk_offset = self.GetCellLocationsArray()
            lgrid.SetCells(vtk_cell_type, vtk_offset, cells)

        return lgrid

    @property
    def celltypes(self) -> NDArray[np.uint8]:  # numpydoc ignore=RT01
        """Return the cell types array.

        The array contains integer values corresponding to the :attr:`pyvista.Cell.type`
        of each cell in the dataset. See the :class:`pyvista.CellType` enum for more
        information about cell type.

        Returns
        -------
        numpy.ndarray
            Array of cell types.

        Examples
        --------
        This mesh contains only linear hexahedral cells, type
        :attr:`pyvista.CellType.HEXAHEDRON`, which evaluates to 12.

        >>> from pyvista import examples
        >>> hex_beam = examples.load_hexbeam()
        >>> hex_beam.celltypes
        array([12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
               12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
               12, 12, 12, 12, 12, 12], dtype=uint8)

        Compare this to :attr:`~pyvista.DataSet.distinct_cell_types`.

        >>> hex_beam.distinct_cell_types
        {<CellType.HEXAHEDRON: 12>}

        """
        return _vtk.vtk_to_numpy(self._get_cell_types_array())

    def _get_cell_types_array(self) -> _vtk.vtkUnsignedCharArray:
        array = (
            self.GetCellTypes() if pv.vtk_version_info >= (9, 6, 0) else self.GetCellTypesArray()
        )

        if array is None:
            array = _vtk.vtkUnsignedCharArray()
        return array

    @property
    def offset(self) -> NDArray[np.signedinteger]:  # numpydoc ignore=RT01
        """Return the cell locations array.

        This is the location of the start of each cell in
        :attr:`cell_connectivity`.

        .. deprecated:: 0.49
            Use :attr:`cell_offsets` instead.

        Returns
        -------
        numpy.ndarray
            Array of cell offsets indicating the start of each cell.

        Notes
        -----
        The array returned is immutable and cannot be written to. If you
        need to modify this array, create a copy of it using
        :func:`numpy.copy`.

        """
        # Deprecated on 0.49.0, error on 0.52.0, estimated removal on 0.53.0
        warn_external(
            '`UnstructuredGrid.offset` is deprecated. Use `UnstructuredGrid.cell_offsets` '
            'instead.',
            PyVistaDeprecationWarning,
        )
        if pv.version_info >= (0, 52):  # pragma: no cover
            msg = 'Convert this deprecation warning into an error.'
            raise RuntimeError(msg)
        if pv.version_info >= (0, 53):  # pragma: no cover
            msg = 'Remove `UnstructuredGrid.offset`.'
            raise RuntimeError(msg)
        return _get_offsets(self._get_cells())

    def cast_to_explicit_structured_grid(self) -> ExplicitStructuredGrid:
        """Cast to an explicit structured grid.

        Returns
        -------
        pyvista.ExplicitStructuredGrid
            An explicit structured grid.

        Raises
        ------
        TypeError
            If the unstructured grid doesn't have the ``'BLOCK_I'``,
            ``'BLOCK_J'`` and ``'BLOCK_K'`` cells arrays.

        See Also
        --------
        pyvista.ExplicitStructuredGrid.cast_to_unstructured_grid

        Examples
        --------
        >>> from pyvista import examples
        >>> grid = examples.load_explicit_structured()
        >>> grid.plot(color='w', show_edges=True, show_bounds=True)

        >>> grid = grid.hide_cells(range(80, 120))
        >>> grid.plot(color='w', show_edges=True, show_bounds=True)

        >>> grid = grid.cast_to_unstructured_grid()
        >>> grid.plot(color='w', show_edges=True, show_bounds=True)

        >>> grid = grid.cast_to_explicit_structured_grid()
        >>> grid.plot(color='w', show_edges=True, show_bounds=True)

        """
        s1 = {'BLOCK_I', 'BLOCK_J', 'BLOCK_K'}
        s2 = self.cell_data.keys()
        if not s1.issubset(s2):
            msg = "'BLOCK_I', 'BLOCK_J' and 'BLOCK_K' cell arrays are required"
            raise TypeError(msg)
        alg = _vtk.vtkUnstructuredGridToExplicitStructuredGrid()
        alg.SetInputData(self)
        alg.SetInputArrayToProcess(0, 0, 0, 1, 'BLOCK_I')
        alg.SetInputArrayToProcess(1, 0, 0, 1, 'BLOCK_J')
        alg.SetInputArrayToProcess(2, 0, 0, 1, 'BLOCK_K')
        alg.Update()
        grid = _get_output(alg, output_type=pv.ExplicitStructuredGrid)
        grid.cell_data.remove('ConnectivityFlags')  # unrequired
        return grid


class StructuredGrid(
    _StructuredDataMixin, PointGrid, StructuredGridFilters, _vtk.vtkStructuredGrid
):
    """Dataset used for topologically regular arrays of data.

    Can be initialized in one of the following several ways:

    * Create empty grid.
    * Initialize from a filename.
    * Initialize from a :vtk:`vtkStructuredGrid` object.
    * Initialize directly from one or more :class:`numpy.ndarray`. See the
      example or the documentation of ``uinput``.

    Parameters
    ----------
    uinput : str, Path, StructuredGrid, :vtk:`vtkStructuredGrid`, numpy.ndarray, optional
        Filename, dataset, or array to initialize the structured grid from. If
        a filename is passed, pyvista will attempt to load it as a
        :class:`StructuredGrid`. If passed a :vtk:`vtkStructuredGrid`, it will
        be wrapped as a deep copy.

        If a :class:`numpy.ndarray` is provided and ``y`` and ``z`` are empty, this array will
        define the points of this :class:`StructuredGrid`. Set the dimensions with
        :attr:`~pyvista.core._structured_data._StructuredDataMixin.dimensions`.

        Otherwise, this parameter will be loaded as the ``x`` points, and ``y``
        and ``z`` points must be set. The shape of this array defines the shape
        of the structured data and the shape should be ``(dimx, dimy,
        dimz)``. Missing trailing dimensions are assumed to be ``1``.

    y : numpy.ndarray, optional
        Coordinates of the points in y direction. If this is passed, ``uinput``
        must be a :class:`numpy.ndarray` and match the shape of ``y``.

    z : numpy.ndarray, optional
        Coordinates of the points in z direction. If this is passed, ``uinput``
        and ``y`` must be a :class:`numpy.ndarray` and match the shape of ``z``.

    deep : bool, default: False
        Whether to deep copy a StructuredGrid object.
        Default is ``False``. Keyword only.

    validate : bool | MeshValidationFields | sequence[MeshValidationFields], default: False
        Validate the mesh using :meth:`~pyvista.DataObjectFilters.validate_mesh` after
        initialization. Set this to ``True`` to validate all fields, or specify any
        combination of fields allowed by ``validate_mesh``.

        .. versionadded:: 0.47

    **kwargs : dict, optional
        Additional keyword arguments passed when reading from a file or loading
        from arrays.

    Examples
    --------
    >>> import pyvista as pv
    >>> import vtk
    >>> import numpy as np

    Create an empty structured grid.

    >>> grid = pv.StructuredGrid()

    Initialize from a :vtk:`vtkStructuredGrid` object

    >>> vtkgrid = vtk.vtkStructuredGrid()
    >>> grid = pv.StructuredGrid(vtkgrid)

    Create from NumPy arrays using :func:`numpy.meshgrid`.

    >>> xrng = np.linspace(-5, 5, 10)
    >>> yrng = np.linspace(-8, 8, 4)
    >>> zrng = np.linspace(-7, 4, 20)
    >>> x, y, z = np.meshgrid(xrng, yrng, zrng, indexing='ij')
    >>> grid = pv.StructuredGrid(x, y, z)
    >>> grid
    StructuredGrid (...)
      N Cells:      513
      N Points:     800
      X Bounds:     -5.000e+00, 5.000e+00
      Y Bounds:     -8.000e+00, 8.000e+00
      Z Bounds:     -7.000e+00, 4.000e+00
      Dimensions:   10, 4, 20
      N Arrays:     0

    Note how the grid dimensions match the shape of the input arrays.

    >>> (xrng.size, yrng.size, zrng.size)
    (10, 4, 20)

    """

    _WRITERS: ClassVar[dict[str, type[StructuredGridWriter | XMLStructuredGridWriter]]] = (
        _map_extensions(StructuredGridWriter, XMLStructuredGridWriter)  # type: ignore[assignment]
    )

    def __init__(
        self,
        uinput: StructuredGrid
        | _vtk.vtkStructuredGrid
        | ArrayLikeFloat
        | str
        | Path
        | None = None,
        y: ArrayLikeFloat | None = None,
        z: ArrayLikeFloat | None = None,
        *,
        deep: bool = False,
        validate: bool | _NestedMeshValidationFields = False,
        **kwargs,
    ) -> None:
        """Initialize the structured grid."""
        super().__init__()

        if isinstance(uinput, _vtk.vtkStructuredGrid):
            if deep:
                self.deep_copy(uinput)
            else:
                self.shallow_copy(uinput)  # type: ignore[arg-type]
        elif isinstance(uinput, (str, Path)):
            self._from_file(uinput, **kwargs)
        elif (
            isinstance(uinput, np.ndarray)
            and isinstance(y, np.ndarray)
            and isinstance(z, np.ndarray)
        ):
            self._from_arrays(uinput, y, z, **kwargs)
        elif isinstance(uinput, np.ndarray) and y is None and z is None:
            self.points = _validation.validate_arrayNx3(uinput, reshape=True, name='uinput')
        elif uinput is None:
            # do nothing, initialize as empty structured grid
            pass
        else:
            msg = (
                'Invalid parameters. Expecting one of the following:\n'
                ' - No arguments\n'
                ' - Filename as the only argument\n'
                ' - StructuredGrid as the only argument\n'
                ' - Single `numpy.ndarray` as the only argument'
                ' - Three `numpy.ndarray` as the first three arguments'
            )
            raise TypeError(msg)

        if validate:
            self._validate_mesh(validate)

    def __repr__(self) -> str:
        """Return the standard representation."""
        return DataSet.__repr__(self)

    def __str__(self) -> str:
        """Return the standard str representation."""
        return DataSet.__str__(self)

    def _from_arrays(
        self,
        x: _NumericArray,
        y: _NumericArray,
        z: _NumericArray,
        *,
        force_float: bool = True,
    ) -> None:
        """Create VTK structured grid directly from NumPy arrays.

        Parameters
        ----------
        x : numpy.ndarray
            Position of the points in x direction.

        y : numpy.ndarray
            Position of the points in y direction.

        z : numpy.ndarray
            Position of the points in z direction.

        force_float : bool, optional
            Casts the datatype to ``float32`` if points datatype is
            non-float. Default ``True``. Set this to ``False`` to allow
            non-float types, though this may lead to truncation of
            intermediate floats when transforming datasets.

        """
        if not (x.shape == y.shape == z.shape):
            msg = 'Input point array shapes must match exactly'
            raise ValueError(msg)

        # make the output points the same precision as the input arrays
        points = np.empty((x.size, 3), x.dtype)
        points[:, 0] = x.ravel('F')
        points[:, 1] = y.ravel('F')
        points[:, 2] = z.ravel('F')

        # ensure that the inputs are 3D
        dim = list(x.shape)
        while len(dim) < 3:
            dim.append(1)

        # Create structured grid
        self.SetDimensions(dim)
        self.SetPoints(vtk_points(points, force_float=force_float))

    def _check_dimensions(self, dims: tuple[int, int, int]) -> None:
        """Raise if ``dims`` does not match the number of points."""
        n_points = self.n_points
        if n_points and np.prod(dims) != n_points:
            msg = (
                f'Dimensions {dims} do not match the {n_points} points of the '
                f'`{type(self).__name__}`. Set the points before the dimensions.'
            )
            raise ValueError(msg)

    @property
    def x(self) -> NDArray[_Real]:  # numpydoc ignore=RT01
        """Return the X coordinates of all points.

        Returns
        -------
        numpy.ndarray
            NumPy array of all X coordinates.

        Examples
        --------
        >>> import pyvista as pv
        >>> import numpy as np
        >>> xrng = np.arange(-10, 10, 1, dtype=np.float32)
        >>> yrng = np.arange(-10, 10, 2, dtype=np.float32)
        >>> zrng = np.arange(-10, 10, 5, dtype=np.float32)
        >>> x, y, z = np.meshgrid(xrng, yrng, zrng, indexing='ij')
        >>> grid = pv.StructuredGrid(x, y, z)
        >>> grid.x.shape
        (20, 10, 4)

        """
        return self._reshape_point_array(self.points[:, 0])

    @property
    def y(self) -> NDArray[_Real]:  # numpydoc ignore=RT01
        """Return the Y coordinates of all points."""
        return self._reshape_point_array(self.points[:, 1])

    @property
    def z(self) -> NDArray[_Real]:  # numpydoc ignore=RT01
        """Return the Z coordinates of all points."""
        return self._reshape_point_array(self.points[:, 2])

    @property
    def points_matrix(self) -> NDArray[_Real]:  # numpydoc ignore=RT01
        """Points as a 4-D matrix, with x/y/z along the last dimension."""
        return self.points.reshape((*self.dimensions, 3), order='F')

    @overload
    def __getitem__(
        self, key: str | tuple[str, Literal['cell', 'point', 'field']]
    ) -> pyvista_ndarray: ...
    @overload
    def __getitem__(self, key: tuple[int | slice, int | slice, int | slice]) -> StructuredGrid: ...
    def __getitem__(
        self,
        key: str | tuple[str, Literal['cell', 'point', 'field']] | tuple[int | slice, ...],
    ) -> pyvista_ndarray | StructuredGrid:
        """Slice subsets of the StructuredGrid, or extract an array field."""
        # legacy behavior which looks for a point or cell array
        if not isinstance(key, tuple) or isinstance(key[0], str):
            return super().__getitem__(key)

        # convert slice to VOI specification - only "basic indexing" is supported
        # The VOI is in extent space, so shift the indices by the offset
        offset = self.offset
        voi: list[int] = []
        rate = []
        if len(key) != 3:
            msg = 'Slices must have exactly 3 dimensions.'
            raise RuntimeError(msg)
        for i, k in enumerate(key):
            if isinstance(k, Iterable):
                msg = 'Fancy indexing with iterable is not supported.'
                raise TypeError(msg)
            if isinstance(k, (int, np.integer)):
                start = stop = int(k)
                step = 1
            elif isinstance(k, slice):
                start = k.start if k.start is not None else 0
                stop = k.stop - 1 if k.stop is not None else self.dimensions[i]
                step = k.step if k.step is not None else 1
            voi.extend((start + offset[i], stop + offset[i]))
            rate.append(step)

        return self.extract_subset(voi, rate, boundary=False)

    def hide_cells(self, ind: VectorLikeInt | VectorLikeBool, *, inplace: bool = False) -> Self:
        """Hide cells without deleting them.

        Hides cells by setting the ``ghost_cells`` array to ``HIDDENCELL``.

        Parameters
        ----------
        ind : VectorLikeInt | VectorLikeBool
            List or array of cell indices to be hidden. The array can
            also be a boolean array of the same size as the number of
            cells.

        inplace : bool, default: False
            Updates mesh in-place.

        Returns
        -------
        pyvista.StructuredGrid
            Structured grid with hidden cells.

        Examples
        --------
        Hide part of the middle of a structured surface.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> x = np.arange(-10, 10, 0.25)
        >>> y = np.arange(-10, 10, 0.25)
        >>> z = 0
        >>> x, y, z = np.meshgrid(x, y, z)
        >>> grid = pv.StructuredGrid(x, y, z)
        >>> grid = grid.hide_cells(range(79 * 30, 79 * 50))
        >>> grid.plot(color=True, show_edges=True)

        """
        if not inplace:
            return self.copy().hide_cells(ind, inplace=True)
        if isinstance(ind, np.ndarray):
            if ind.dtype == np.bool_ and ind.size != self.n_cells:
                msg = f'Boolean array size must match the number of cells ({self.n_cells})'
                raise ValueError(msg)
        ghost_cells = np.zeros(self.n_cells, np.uint8)
        ghost_cells[np.asarray(ind)] = _vtk.vtkDataSetAttributes.HIDDENCELL

        # NOTE: cells cannot be removed from a structured grid, only
        # hidden setting ghost_cells to a value besides
        # vtk.vtkDataSetAttributes.HIDDENCELL will not hide them
        # properly, additionally, calling self.RemoveGhostCells will
        # have no effect

        # add but do not make active
        self.cell_data.set_array(ghost_cells, _vtk.vtkDataSetAttributes.GhostArrayName())
        return self

    def hide_points(self, ind: VectorLikeBool | VectorLikeInt) -> None:
        """Hide points without deleting them.

        Hides points by setting the ``ghost_points`` array to ``HIDDENPOINT``.

        Parameters
        ----------
        ind : VectorLikeBool | VectorLikeInt
            Vector of point indices to be hidden. The vector can also be a
            boolean array of the same size as the number of points.

        Examples
        --------
        Hide part of the middle of a structured surface.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> x = np.arange(-10, 10, 0.25)
        >>> y = np.arange(-10, 10, 0.25)
        >>> z = 0
        >>> x, y, z = np.meshgrid(x, y, z)
        >>> grid = pv.StructuredGrid(x, y, z)
        >>> grid.hide_points(range(80 * 30, 80 * 50))
        >>> grid.plot(color=True, show_edges=True)

        """
        if isinstance(ind, np.ndarray):
            if ind.dtype == np.bool_ and ind.size != self.n_points:
                msg = f'Boolean array size must match the number of points ({self.n_points})'
                raise ValueError(msg)
        ghost_points = np.zeros(self.n_points, np.uint8)
        ghost_points[np.asarray(ind)] = _vtk.vtkDataSetAttributes.HIDDENPOINT

        # add but do not make active
        self.point_data.set_array(ghost_points, _vtk.vtkDataSetAttributes.GhostArrayName())

    def cast_to_explicit_structured_grid(self) -> ExplicitStructuredGrid:
        """Cast to an explicit structured grid.

        Returns
        -------
        pyvista.ExplicitStructuredGrid
            An explicit structured grid.

        Raises
        ------
        TypeError
            If the structured grid is not 3D (that is, any dimension is 1).

        """
        if any(n == 1 for n in self.dimensions):
            msg = 'Only 3D structured grid can be casted to an explicit structured grid.'
            raise TypeError(msg)

        ni, nj, nk = self.dimensions
        grid = self.cast_to_unstructured_grid()

        s1 = {'BLOCK_I', 'BLOCK_J', 'BLOCK_K'}
        if not s1.issubset(self.cell_data):
            i, j, k = np.unravel_index(
                np.arange(self.n_cells),
                shape=(ni - 1, nj - 1, nk - 1),
                order='F',
            )
            # The block indices are in extent space, from which VTK sets the extent
            offset = self.offset
            grid.cell_data['BLOCK_I'] = i + offset[0]
            grid.cell_data['BLOCK_J'] = j + offset[1]
            grid.cell_data['BLOCK_K'] = k + offset[2]

        explicit_grid = grid.cast_to_explicit_structured_grid()

        if not s1.issubset(self.cell_data):
            for key in s1:
                explicit_grid.cell_data.pop(key, None)

        return explicit_grid

    def _reshape_point_array(self, array: NDArray[_GenericT]) -> NDArray[_GenericT]:
        """Reshape point data to a 3-D matrix."""
        return array.reshape(self.dimensions, order='F')

    def _reshape_cell_array(self, array: NDArray[_GenericT]) -> NDArray[_GenericT]:
        """Reshape cell data to a 3-D matrix."""
        cell_dims = np.array(self.dimensions) - 1
        cell_dims[cell_dims == 0] = 1
        return array.reshape(cell_dims, order='F')


class ExplicitStructuredGrid(_StructuredDataMixin, PointGrid, _vtk.vtkExplicitStructuredGrid):
    """Extend the functionality of the :vtk:`vtkExplicitStructuredGrid` class.

    Can be initialized by the following:

    - Creating an empty grid
    - From a :vtk:`vtkStructuredGrid`, :vtk:`vtkExplicitStructuredGrid` or
      :vtk:`vtkUnstructuredGrid` object
    - From a VTU or VTK file
    - From ``dims`` and ``corners`` arrays
    - From ``dims``, ``cells`` and ``points`` arrays

    Parameters
    ----------
    *args : :vtk:`vtkExplicitStructuredGrid`, :vtk:`vtkUnstructuredGrid`, str, Sequence
        See examples below.

    deep : bool, default: False
        Whether to deep copy a :vtk:`vtkUnstructuredGrid` object.

    validate : bool | MeshValidationFields | sequence[MeshValidationFields], default: False
        Validate the mesh using :meth:`~pyvista.DataObjectFilters.validate_mesh` after
        initialization. Set this to ``True`` to validate all fields, or specify any
        combination of fields allowed by ``validate_mesh``.

        .. versionadded:: 0.47

    Examples
    --------
    >>> import numpy as np
    >>> import pyvista as pv
    >>>
    >>> # grid size: ni*nj*nk cells; si, sj, sk steps
    >>> ni, nj, nk = 4, 5, 6
    >>> si, sj, sk = 20, 10, 1
    >>>
    >>> # create raw coordinate grid
    >>> grid_ijk = np.mgrid[
    ...     : (ni + 1) * si : si,
    ...     : (nj + 1) * sj : sj,
    ...     : (nk + 1) * sk : sk,
    ... ]
    >>>
    >>> # repeat array along each Cartesian axis for connectivity
    >>> for axis in range(1, 4):
    ...     grid_ijk = grid_ijk.repeat(2, axis=axis)
    >>>
    >>> # slice off unnecessarily doubled edge coordinates
    >>> grid_ijk = grid_ijk[:, 1:-1, 1:-1, 1:-1]
    >>>
    >>> # reorder and reshape to VTK order
    >>> corners = grid_ijk.transpose().reshape(-1, 3)
    >>>
    >>> dims = np.array([ni, nj, nk]) + 1
    >>> grid = pv.ExplicitStructuredGrid(dims, corners)
    >>> grid = grid.compute_connectivity()
    >>> grid.plot(show_edges=True)

    """

    _WRITERS: ClassVar[dict[str, type[BaseWriter]]] = _map_extensions(
        UnstructuredGridWriter, XMLUnstructuredGridWriter
    )

    _has_fixed_dimensions: ClassVar[bool] = True

    def __init__(
        self, *args, deep: bool = False, validate: bool | _NestedMeshValidationFields = False
    ) -> None:
        """Initialize the explicit structured grid."""
        super().__init__()
        self.SetExtent(0, -1, 0, -1, 0, -1)  # vtkExplicitStructuredGrid leaves it uninitialized
        n = len(args)
        if n > 3:
            msg = 'Too many args to create ExplicitStructuredGrid.'
            raise ValueError(msg)
        if n == 1:
            arg0 = args[0]
            if isinstance(arg0, _vtk.vtkExplicitStructuredGrid):
                if deep:
                    self.deep_copy(arg0)
                else:
                    self.shallow_copy(arg0)  # type: ignore[arg-type]
            elif isinstance(arg0, (_vtk.vtkStructuredGrid, _vtk.vtkUnstructuredGrid)):
                grid = arg0.cast_to_explicit_structured_grid()  # type: ignore[union-attr]
                self.shallow_copy(grid)
            elif isinstance(arg0, (str, Path)):
                grid = UnstructuredGrid(arg0)
                grid = grid.cast_to_explicit_structured_grid()
                self.shallow_copy(grid)
        elif n == 2:
            arg0, arg1 = args
            if isinstance(arg0, tuple):
                arg0 = np.asarray(arg0)
            if isinstance(arg1, list):
                arg1 = np.asarray(arg1)
            arg0_is_arr = isinstance(arg0, np.ndarray)
            arg1_is_arr = isinstance(arg1, np.ndarray)
            if all([arg0_is_arr, arg1_is_arr]):
                self._from_arrays(arg0, arg1)
        elif n == 3:
            arg0, arg1, arg2 = args
            arg0 = np.asarray(arg0)
            arg1 = np.asarray(arg1) if not isinstance(arg1, dict) else arg1
            arg2 = np.asarray(arg2)
            self._from_cells_points(arg0, arg1, arg2)

        if validate:
            self._validate_mesh(validate)

    def __repr__(self) -> str:
        """Return the standard representation."""
        return DataSet.__repr__(self)

    def __str__(self) -> str:
        """Return the standard ``str`` representation."""
        return DataSet.__str__(self)

    def _from_arrays(self, dims: VectorLikeInt, corners: MatrixLikeFloat) -> None:
        """Create a VTK explicit structured grid from NumPy arrays.

        Parameters
        ----------
        dims : VectorLikeInt
            A sequence of integers with shape (3,) containing the
            topological dimensions of the grid.

        corners : MatrixLikeFloat
            A sequence of numbers with shape ``(number of corners, 3)``
            containing the coordinates of the corner points.

        """
        if len(dims) != 3:
            msg = 'Expected dimensions to be length 3.'
            raise ValueError(msg)

        ni, nj, nk = np.asanyarray(dims) - 1
        corners = np.reshape(corners, (2 * ni, 2 * nj, 2 * nk, 3), order='F')
        points = np.column_stack(
            [
                np.column_stack(
                    (
                        corners_[::2, ::2, ::2].ravel(order='F'),
                        corners_[1::2, ::2, ::2].ravel(order='F'),
                        corners_[1::2, 1::2, ::2].ravel(order='F'),
                        corners_[::2, 1::2, ::2].ravel(order='F'),
                        corners_[::2, ::2, 1::2].ravel(order='F'),
                        corners_[1::2, ::2, 1::2].ravel(order='F'),
                        corners_[1::2, 1::2, 1::2].ravel(order='F'),
                        corners_[::2, 1::2, 1::2].ravel(order='F'),
                    )
                ).ravel()
                for corners_ in corners.transpose((3, 0, 1, 2))
            ]
        )
        cells = np.arange(8 * ni * nj * nk).reshape((ni * nj * nk, 8))
        self._from_cells_points(dims, {CellType.HEXAHEDRON: cells}, points)

    def _from_cells_points(
        self,
        dims: VectorLikeInt,
        cells: CellsLike | dict[int, MatrixLikeInt],
        points: MatrixLikeFloat,
    ) -> None:
        """Create a VTK explicit structured grid from cells and points arrays.

        Parameters
        ----------
        dims : VectorLikeInt
            A sequence of integers with shape (3,) containing the
            topological dimensions of the grid.

        cells : VectorLikeInt | dict[int, MatrixLikeInt]
            Array of cells. Each cell contains the number of points in the
            cell and the node numbers of the cell.

        points : MatrixLikeFloat
            NumPy array containing point locations.

        """
        if len(dims) != 3:
            msg = 'Expected dimensions to be length 3.'
            raise ValueError(msg)

        else:
            n_cells = np.prod([n - 1 for n in dims])

        if isinstance(cells, dict):
            celltypes = list(cells)

            if not (len(celltypes) == 1 and celltypes[0] == CellType.HEXAHEDRON):
                msg = f'Expected cells to be a single cell of type {CellType.HEXAHEDRON}.'
                raise ValueError(msg)

            regular_cells = np.asarray(cells[celltypes[0]])
            if regular_cells.shape != (n_cells, 8):
                msg = f'Expected cells to be of shape ({n_cells}, 8)'
                raise ValueError(msg)

            cell_array = CellArray.from_regular_cells(regular_cells)

        elif len(cells) != 9 * n_cells:
            msg = f'Expected cells to be length {9 * n_cells}'
            raise ValueError(msg)
        else:
            cell_array = CellArray(cells)

        self.SetDimensions(dims[0], dims[1], dims[2])  # type: ignore[arg-type]
        self.SetCells(cell_array)
        self.SetPoints(vtk_points(points))

    def cast_to_unstructured_grid(self) -> UnstructuredGrid:
        """Cast to an unstructured grid.

        Returns
        -------
        UnstructuredGrid
            An unstructured grid. VTK adds the ``'BLOCK_I'``,
            ``'BLOCK_J'`` and ``'BLOCK_K'`` cell arrays. These arrays
            are required to restore the explicit structured grid.

        See Also
        --------
        pyvista.DataSetFilters.extract_cells : Extract a subset of a dataset.
        pyvista.UnstructuredGrid.cast_to_explicit_structured_grid
            Cast an unstructured grid to an explicit structured grid.

        Notes
        -----
        The ghost cell array is disabled before casting the
        unstructured grid in order to allow the original structure
        and attributes data of the explicit structured grid to be
        restored. If you don't need to restore the explicit
        structured grid later or want to extract an unstructured
        grid from the visible subgrid, use the ``extract_cells``
        filter and the cell indices where the ghost cell array is
        ``0``.

        Examples
        --------
        >>> from pyvista import examples
        >>> grid = examples.load_explicit_structured()
        >>> grid.plot(color='w', show_edges=True, show_bounds=True)

        >>> grid = grid.hide_cells(range(80, 120))
        >>> grid.plot(color='w', show_edges=True, show_bounds=True)

        >>> grid = grid.cast_to_unstructured_grid()
        >>> grid.plot(color='w', show_edges=True, show_bounds=True)

        >>> grid = grid.cast_to_explicit_structured_grid()
        >>> grid.plot(color='w', show_edges=True, show_bounds=True)

        """
        grid = ExplicitStructuredGrid()
        grid.copy_structure(self)
        alg = _vtk.vtkExplicitStructuredGridToUnstructuredGrid()
        alg.SetInputDataObject(grid)
        alg.Update()
        ugrid = _get_output(alg, output_type=pv.UnstructuredGrid)
        ugrid.cell_data.remove('vtkOriginalCellIds')  # unrequired
        ugrid.copy_attributes(self)  # copy ghost cell array and other arrays
        return ugrid

    def clean(
        self,
        *,
        tolerance: float = 0,
        remove_unused_points: bool = True,
        produce_merge_map: bool = True,
        average_point_data: bool = True,
        merging_array_name: str | None = None,
        progress_bar: bool = False,
    ) -> ExplicitStructuredGrid:
        """Merge duplicate points and remove unused points in an ExplicitStructuredGrid.

        This filter, merging coincident points as defined by a merging
        tolerance and optionally removes unused points. The filter does not
        modify the topology of the input dataset, nor change the types of
        cells. It may however, renumber the cell connectivity ids.

        This filter casts the grid to an UnstructuredGrid to clean it, then
        casts the cleaned unstructured grid to an explicit structured grid.

        Parameters
        ----------
        tolerance : float, default: 0.0
            The absolute point merging tolerance.

        remove_unused_points : bool, default: True
            Indicate whether points unused by any cell are removed from the
            output. Note that when this is off, the filter can successfully
            process datasets with no cells (and just points). If on in this
            case, and there are no cells, the output will be empty.

        produce_merge_map : bool, default: False
            Indicate whether a merge map should be produced on output.
            The merge map, if requested, maps each input point to its
            output point id, or provides a value of -1 if the input point
            is not used in the output. The merge map is associated with
            the filter's output field data and is named ``"PointMergeMap"``.

        average_point_data : bool, default: True
            Indicate whether point coordinates and point data of merged points
            are averaged. When ``True``, the data coordinates and attribute
            values of all merged points are averaged. When ``False``, the point
            coordinate and data of the single remaining merged point is
            retained.

        merging_array_name : str, optional
            If a ``merging_array_name`` is specified and exists in the
            ``point_data``, then point merging will switch into a mode where
            merged points must be both geometrically coincident and have
            matching point data. When set, ``tolerance`` has no effect.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        ExplicitStructuredGrid
            Cleaned explicit structured grid.

        """
        grid = (
            self.cast_to_unstructured_grid()
            .clean(
                tolerance=tolerance,
                remove_unused_points=remove_unused_points,
                produce_merge_map=produce_merge_map,
                average_point_data=average_point_data,
                merging_array_name=merging_array_name,
                progress_bar=progress_bar,
            )
            .cast_to_explicit_structured_grid()
        )

        s1 = {'BLOCK_I', 'BLOCK_J', 'BLOCK_K'}
        if not s1.issubset(self.cell_data):
            for key in s1:
                grid.cell_data.pop(key, None)

        return grid

    def save(
        self,
        filename: Path | str,
        *,
        binary: bool = True,
        texture: NDArray[np.uint8] | str | None = None,
        compression: _CompressionOptions = 'zlib',
        **writer_kwargs: Any,
    ) -> None:
        """Save this VTK object to file.

        Parameters
        ----------
        filename : Path, str
            Output file name. VTU and VTK extensions are supported.

        binary : bool, default: True
            If ``True``, write as binary, else ASCII.

        texture : np.ndarray, str, None
            Ignored argument. Kept to maintain compatibility with supertype.

        compression : str or None, default: 'zlib'
            The compression type to use when ``binary`` is ``True``
            and VTK writer is of type :vtk:`vtkXMLWriter`. This
            argument has no effect otherwise. Acceptable values are
            ``'zlib'``, ``'lz4'``, ``'lzma'``, and ``None``. ``None``
            indicates no compression.

            .. versionadded:: 0.47

        **writer_kwargs : dict, optional
            Additional keyword arguments forwarded verbatim to a custom
            writer registered via :func:`pyvista.register_writer`. When
            the target extension dispatches to a built-in VTK writer or
            to the pickle path, passing any extra keyword arguments
            raises :class:`TypeError`.

            .. versionadded:: 0.48

        Notes
        -----
        VTK adds the ``'BLOCK_I'``, ``'BLOCK_J'`` and ``'BLOCK_K'``
        cell arrays. These arrays are required to restore the explicit
        structured grid.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> grid = examples.load_explicit_structured()  # doctest:+SKIP
        >>> grid = grid.hide_cells(range(80, 120))  # doctest:+SKIP
        >>> grid.save('grid.vtu')  # doctest:+SKIP

        >>> grid = pv.ExplicitStructuredGrid('grid.vtu')  # doctest:+SKIP
        >>> grid.plot(color='w', show_edges=True, show_bounds=True)  # doctest:+SKIP

        >>> grid.show_cells()  # doctest:+SKIP
        >>> grid.plot(color='w', show_edges=True, show_bounds=True)  # doctest:+SKIP

        """
        if texture is not None:
            msg = 'Cannot save texture of a pointset.'
            raise ValueError(msg)
        grid = self.cast_to_unstructured_grid()
        grid.save(filename, binary=binary, compression=compression, **writer_kwargs)

    def hide_cells(self, ind: VectorLikeInt, *, inplace: bool = False) -> Self:
        """Hide specific cells.

        Hides cells by setting the ghost cell array to ``HIDDENCELL``.

        Parameters
        ----------
        ind : VectorLikeInt
            Cell indices to be hidden. A boolean array of the same
            size as the number of cells also is acceptable.

        inplace : bool, default: False
            This method is applied to this grid if ``True``
            or to a copy otherwise.

        Returns
        -------
        output : ExplicitStructuredGrid | None
            A deep copy of this grid if ``inplace=False`` with the
            hidden cells, or this grid with the hidden cells if
            otherwise.

        Examples
        --------
        >>> from pyvista import examples
        >>> grid = examples.load_explicit_structured()
        >>> grid = grid.hide_cells(range(80, 120))
        >>> grid.plot(color='w', show_edges=True, show_bounds=True)

        """
        ind_arr = np.asanyarray(ind)

        if inplace:
            array = np.zeros(self.n_cells, dtype=np.uint8)
            array[ind_arr] = _vtk.vtkDataSetAttributes.HIDDENCELL
            name = _vtk.vtkDataSetAttributes.GhostArrayName()
            self.cell_data[name] = array
            return self

        grid = self.copy()
        grid.hide_cells(ind, inplace=True)
        return grid

    def show_cells(self, *, inplace: bool = False) -> Self:
        """Show hidden cells.

        Shows hidden cells by setting the ghost cell array to ``0``
        where ``HIDDENCELL``.

        Parameters
        ----------
        inplace : bool, default: False
            This method is applied to this grid if ``True``
            or to a copy otherwise.

        Returns
        -------
        ExplicitStructuredGrid
            A deep copy of this grid if ``inplace=False`` with the
            hidden cells shown. Otherwise, this dataset with the
            shown cells.

        Examples
        --------
        >>> from pyvista import examples
        >>> grid = examples.load_explicit_structured()
        >>> grid = grid.hide_cells(range(80, 120))
        >>> grid.plot(color='w', show_edges=True, show_bounds=True)

        >>> grid = grid.show_cells()
        >>> grid.plot(color='w', show_edges=True, show_bounds=True)

        """
        if inplace:
            name = _vtk.vtkDataSetAttributes.GhostArrayName()
            if name in self.cell_data.keys():
                array = self.cell_data[name]
                ind = np.argwhere(array == _vtk.vtkDataSetAttributes.HIDDENCELL)
                array[ind] = 0
            return self
        else:
            grid = self.copy()
            grid.show_cells(inplace=True)
            return grid

    def _set_extent(self, extent: list[int]) -> None:
        """Set the extent, keeping the cells and links that ``SetExtent`` resets."""
        cells, links = self.GetCells(), self.GetLinks()
        self.SetLinks(None)  # type: ignore[arg-type]  # SetExtent resets the links in place
        self.SetExtent(extent)
        self.SetCells(cells)
        self.SetLinks(links)

    @property
    def visible_bounds(self) -> BoundsTuple:  # numpydoc ignore=RT01
        """Return the bounding box of the visible cells.

        Different from ``bounds``, which returns the bounding box of the
        complete grid, this method returns the bounding box of the
        visible cells, where the ghost cell array is not
        ``HIDDENCELL``.

        Returns
        -------
        tuple[float, float, float]
            The limits of the visible grid in the X, Y, and Z
            directions respectively.

        Examples
        --------
        >>> from pyvista import examples
        >>> grid = examples.load_explicit_structured()
        >>> grid = grid.hide_cells(range(80, 120))
        >>> grid.bounds
        BoundsTuple(x_min =  0.0,
                    x_max = 80.0,
                    y_min =  0.0,
                    y_max = 50.0,
                    z_min =  0.0,
                    z_max =  6.0)

        >>> grid.visible_bounds
        BoundsTuple(x_min =  0.0,
                    x_max = 80.0,
                    y_min =  0.0,
                    y_max = 50.0,
                    z_min =  0.0,
                    z_max =  4.0)

        """
        name = _vtk.vtkDataSetAttributes.GhostArrayName()
        if name in self.cell_data:
            array = self.cell_data[name]
            grid = self.extract_cells(array == 0)
            return grid.bounds
        else:
            return self.bounds

    # fmt: off
    # ruff: disable[E501]
    @overload
    def cell_id(self, coords: Sequence[int] | Sequence[np.integer | np.bool_]) -> int | None: ...
    @overload
    def cell_id(self, coords: Sequence[Sequence[int]] | Sequence[Sequence[np.integer | np.bool_]]) -> NDArray[np.intp] | None: ...
    @overload
    def cell_id(self, coords: ArrayLikeInt) -> int | NDArray[np.intp] | None: ...
    # ruff: enable[E501]
    # fmt: on
    def cell_id(self, coords: ArrayLikeInt) -> int | NDArray[np.intp] | None:
        """Return the cell ID.

        The cell structured coordinates are the ``(i, j, k)`` index of a cell
        along the grid's three structured axes, with ``(0, 0, 0)`` being the
        first cell. This method maps those coordinates to the flat cell ID used
        to index the grid's cells.

        Parameters
        ----------
        coords : ArrayLikeInt
            Cell structured coordinates.

        Returns
        -------
        output : int | numpy.ndarray | None
            Cell ID for a single set of coordinates, or an array of cell IDs
            for several. ``None`` if ``coords`` is outside the grid extent.

        See Also
        --------
        pyvista.ExplicitStructuredGrid.cell_coords : Return the cell structured coordinates.

        Examples
        --------
        >>> from pyvista import examples
        >>> grid = examples.load_explicit_structured()
        >>> grid.cell_id((3, 4, 0))
        19

        >>> coords = [(3, 4, 0), (3, 2, 1), (1, 0, 2), (2, 3, 2)]
        >>> grid.cell_id(coords)
        array([19, 31, 41, 54])

        """
        # `vtk.vtkExplicitStructuredGrid.ComputeCellId` is not used
        # here because this method returns invalid cell IDs when
        # `coords` is outside the grid extent.
        array = np.asarray(coords)
        if array.dtype != np.bool_ and not _is_integer(array):
            msg = f'Cell coordinates must be integers, got dtype {array.dtype}.'
            raise TypeError(msg)
        index = tuple(array.T) if array.ndim == 2 else array
        dims = self.dimensions
        try:
            ind = np.ravel_multi_index(index, np.array(dims) - 1, order='F')
        except ValueError:
            return None
        else:
            return ind if isinstance(ind, np.ndarray) else int(ind)

    def cell_coords(
        self,
        ind: int | VectorLikeInt,
    ) -> NDArray[np.intp] | None:
        """Return the cell structured coordinates.

        The cell structured coordinates are the ``(i, j, k)`` index of a cell
        along the grid's three structured axes, with ``(0, 0, 0)`` being the
        first cell. This method is the inverse of :meth:`cell_id`, mapping a
        flat cell ID back to its structured coordinates.

        Parameters
        ----------
        ind : int | VectorLikeInt
            Cell IDs.

        Returns
        -------
        output : numpy.ndarray | None
            Cell structured coordinates. ``None`` if ``ind`` is
            outside the grid extent.

        See Also
        --------
        pyvista.ExplicitStructuredGrid.cell_id : Return the cell ID.

        Examples
        --------
        >>> from pyvista import examples
        >>> grid = examples.load_explicit_structured()
        >>> grid.cell_coords(19)
        array([3, 4, 0])

        >>> grid.cell_coords((19, 31, 41, 54))
        array([[3, 4, 0],
               [3, 2, 1],
               [1, 0, 2],
               [2, 3, 2]])

        """
        index = ind if isinstance(ind, int) else np.asarray(ind)
        if not isinstance(index, int) and index.dtype != np.bool_ and not _is_integer(index):
            msg = f'Cell IDs must be integers, got dtype {index.dtype}.'
            raise TypeError(msg)
        dims = self.dimensions
        try:
            coords = np.unravel_index(index, np.array(dims) - 1, order='F')
        except ValueError:
            return None
        else:
            if isinstance(coords[0], np.ndarray):
                return np.stack(coords, axis=1)
            return np.asanyarray(coords)  # type: ignore[unreachable]

    def neighbors(self, ind: int | VectorLikeInt, rel: str = 'connectivity') -> list[int]:
        """Return the indices of neighboring cells.

        Parameters
        ----------
        ind : int | VectorLikeInt
            Cell IDs.

        rel : str, default: "connectivity"
            Defines the neighborhood relationship. If
            ``'topological'``, returns the ``(i-1, j, k)``, ``(i+1, j,
            k)``, ``(i, j-1, k)``, ``(i, j+1, k)``, ``(i, j, k-1)``
            and ``(i, j, k+1)`` cells. If ``'connectivity'``
            (default), returns only the topological neighbors
            considering faces connectivity. If ``'geometric'``,
            returns the cells in the ``(i-1, j)``, ``(i+1, j)``,
            ``(i,j-1)`` and ``(i, j+1)`` vertical cell groups whose
            faces intersect.

        Returns
        -------
        list[int]
            Indices of neighboring cells.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> grid = examples.load_explicit_structured()
        >>> cell = grid.extract_cells(31)
        >>> ind = grid.neighbors(31)
        >>> neighbors = grid.extract_cells(ind)
        >>> pl = pv.Plotter()
        >>> _ = pl.add_axes()
        >>> _ = pl.add_mesh(cell, color='r', show_edges=True)
        >>> _ = pl.add_mesh(neighbors, color='w', show_edges=True)
        >>> pl.show()

        """

        def connectivity(ind: int) -> list[int]:
            indices = []
            cell_coords = self.cell_coords(ind)
            cell_points = self.get_cell(ind).points
            if cell_points.shape[0] == 8:
                faces = [
                    [(-1, 0, 0), (0, 4, 7, 3), (1, 5, 6, 2)],
                    [(+1, 0, 0), (1, 2, 6, 5), (0, 3, 7, 4)],
                    [(0, -1, 0), (0, 1, 5, 4), (3, 2, 6, 7)],
                    [(0, +1, 0), (3, 7, 6, 2), (0, 4, 5, 1)],
                    [(0, 0, -1), (0, 3, 2, 1), (4, 7, 6, 5)],
                    [(0, 0, +1), (4, 5, 6, 7), (0, 1, 2, 3)],
                ]
                for f in faces:
                    coords = np.sum([cell_coords, f[0]], axis=0)
                    neighbor = self.cell_id(coords)
                    if neighbor is not None:
                        points = self.get_cell(int(neighbor)).points
                        if points.shape[0] == 8:
                            a1 = cell_points[f[1], :]
                            a2 = points[f[2], :]
                            if np.array_equal(a1, a2):
                                indices.append(int(neighbor))
            return indices

        def topological(ind: int) -> list[int]:
            indices = []
            cell_coords = self.cell_coords(ind)
            cell_neighbors = [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]
            for n in cell_neighbors:
                coords = np.sum([cell_coords, n], axis=0)
                neighbor = self.cell_id(coords)
                if neighbor is not None:
                    indices.append(int(neighbor))
            return indices

        def geometric(ind: int) -> list[int]:
            indices = []
            cell_coords = self.cell_coords(ind)
            cell_points = self.get_cell(ind).points
            if cell_points.shape[0] == 8:
                for k in [-1, 1]:
                    coords = np.sum([cell_coords, (0, 0, k)], axis=0)
                    neighbor = self.cell_id(coords)
                    if neighbor is not None:
                        indices.append(int(neighbor))
                faces = [
                    [(-1, 0, 0), (0, 4, 3, 7), (1, 5, 2, 6)],
                    [(+1, 0, 0), (2, 6, 1, 5), (3, 7, 0, 4)],
                    [(0, -1, 0), (1, 5, 0, 4), (2, 6, 3, 7)],
                    [(0, +1, 0), (3, 7, 2, 6), (0, 4, 1, 5)],
                ]
                nk = self.dimensions[2]
                for f in faces:
                    cell_z = cell_points[f[1], 2]
                    cell_z = np.abs(cell_z)
                    cell_z = cell_z.reshape((2, 2))
                    cell_zmin = cell_z.min(axis=1)
                    cell_zmax = cell_z.max(axis=1)
                    coords = np.sum([cell_coords, f[0]], axis=0)
                    for k in range(nk):
                        coords[2] = k
                        neighbor = self.cell_id(coords)
                        if neighbor is not None:
                            points = self.get_cell(int(neighbor)).points
                            if points.shape[0] == 8:
                                z = points[f[2], 2]
                                z = np.abs(z)
                                z = z.reshape((2, 2))
                                zmin = z.min(axis=1)
                                zmax = z.max(axis=1)
                                if (
                                    (zmax[0] > cell_zmin[0] and zmin[0] < cell_zmax[0])
                                    or (zmax[1] > cell_zmin[1] and zmin[1] < cell_zmax[1])
                                    or (zmin[0] > cell_zmax[0] and zmax[1] < cell_zmin[1])
                                    or (zmin[1] > cell_zmax[1] and zmax[0] < cell_zmin[0])
                                ):
                                    indices.append(int(neighbor))
            return indices

        if isinstance(ind, int):
            ind = [ind]

        rel_map = {
            'connectivity': connectivity,
            'geometric': geometric,
            'topological': topological,
        }

        if rel not in rel_map:
            msg = (
                f'Invalid value for `rel` of {rel}. Should be one of the '
                f'following\n{rel_map.keys()}'
            )
            raise ValueError(msg)
        rel_func = rel_map[rel]

        indices = set()
        for i in ind:
            indices.update(rel_func(int(i)))
        return sorted(indices)

    def compute_connectivity(self, *, inplace: bool = False) -> Self:
        """Compute the faces connectivity flags array.

        This method checks the faces connectivity of the cells with
        their topological neighbors. The result is stored in the
        array of integers ``'ConnectivityFlags'``. Each value in this
        array must be interpreted as a binary number, where the digits
        shows the faces connectivity of a cell with its topological
        neighbors -Z, +Z, -Y, +Y, -X and +X respectively. For example,
        a cell with ``'ConnectivityFlags'`` equal to ``27``
        (``011011``) indicates that this cell is connected by faces
        with their neighbors ``(0, 0, 1)``, ``(0, -1, 0)``,
        ``(-1, 0, 0)`` and ``(1, 0, 0)``.

        Parameters
        ----------
        inplace : bool, default: False
            This method is applied to this grid if ``True``
            or to a copy otherwise.

        Returns
        -------
        ExplicitStructuredGrid
            A deep copy of this grid if ``inplace=False``, or this
            DataSet if otherwise.

        See Also
        --------
        ExplicitStructuredGrid.compute_connections
            Compute an array with the number of connected cell faces.

        Examples
        --------
        >>> from pyvista import examples
        >>>
        >>> grid = examples.load_explicit_structured()
        >>> grid = grid.compute_connectivity()
        >>> grid.plot(show_edges=True, scalars='ConnectivityFlags')

        """
        if inplace:
            self.ComputeFacesConnectivityFlagsArray()
            return self
        else:
            grid = self.copy()
            grid.compute_connectivity(inplace=True)
            return grid

    def compute_connections(self, *, inplace: bool = False) -> Self:
        """Compute an array with the number of connected cell faces.

        This method calculates the number of topological cell
        neighbors connected by faces. The results are stored in the
        ``'number_of_connections'`` cell array.

        Parameters
        ----------
        inplace : bool, default: False
            This method is applied to this grid if ``True`` or to a copy
            otherwise.

        Returns
        -------
        ExplicitStructuredGrid
            A deep copy of this grid if ``inplace=False`` or this
            DataSet if otherwise.

        See Also
        --------
        ExplicitStructuredGrid.compute_connectivity : Compute the faces connectivity flags array.

        Examples
        --------
        >>> from pyvista import examples
        >>> grid = examples.load_explicit_structured()
        >>> grid = grid.compute_connections()
        >>> grid.plot(show_edges=True)

        """
        if inplace:
            if 'ConnectivityFlags' in self.cell_data:
                array = self.cell_data['ConnectivityFlags']
            else:
                grid = self.compute_connectivity(inplace=False)
                array = grid.cell_data['ConnectivityFlags']
            array = array.reshape((-1, 1))  # type: ignore[assignment]
            array = array.astype(np.uint8)  # type: ignore[assignment]
            array = np.unpackbits(array, axis=1)  # type: ignore[assignment]
            array = array.sum(axis=1)  # type: ignore[assignment]
            self.cell_data['number_of_connections'] = array
            return self
        else:
            return self.copy().compute_connections(inplace=True)


def _linear_copy_docs_insert(indent: str) -> str:
    """Format the cell types converted by ``linear_copy`` as nested bullets."""
    groups: dict[CellType, list[CellType]] = {}
    for cell_type, linear_type in _LINEAR_CELL_TYPES.items():
        groups.setdefault(linear_type, []).append(CellType(cell_type))
    lines = []
    for linear_type, cell_types in sorted(groups.items()):
        lines += [f'- :attr:`~pyvista.CellType.{linear_type.name}`', '']
        lines += [f'  - :attr:`~pyvista.CellType.{cell_type.name}`' for cell_type in cell_types]
        lines.append('')
    return '\n'.join(f'{indent}{line}' if line else '' for line in lines).strip()


# Fill the placeholder in the `linear_copy` docstring with the converted cell types.
placeholder = '{_linear_copy_docs_insert()}'
method = UnstructuredGrid.linear_copy
if method.__doc__ is not None:
    if match := re.search(rf'^( *){re.escape(placeholder)}', method.__doc__, re.MULTILINE):
        method.__doc__ = method.__doc__.replace(placeholder, _linear_copy_docs_insert(match[1]))
    else:
        msg = f'{method.__name__!r} docs are missing the linear cell types placeholder.'
        raise RuntimeError(msg)
