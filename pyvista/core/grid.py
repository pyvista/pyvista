"""Sub-classes for :vtk:`vtkRectilinearGrid` and :vtk:`vtkImageData`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import Literal
from typing import overload

import numpy as np
import pyvista_validation as _validation

import pyvista as pv
from pyvista import _vtk
from pyvista._version import _is_deprecation_due
from pyvista._warn_external import warn_external
from pyvista.core.errors import PyVistaDeprecationWarning
from pyvista.core.utilities.fileio import _map_extensions
from pyvista.core.utilities.writer import BaseWriter
from pyvista.core.utilities.writer import BMPWriter
from pyvista.core.utilities.writer import DataSetWriter
from pyvista.core.utilities.writer import JPEGWriter
from pyvista.core.utilities.writer import NIFTIImageWriter
from pyvista.core.utilities.writer import PNGWriter
from pyvista.core.utilities.writer import PNMWriter
from pyvista.core.utilities.writer import RectilinearGridWriter
from pyvista.core.utilities.writer import TIFFWriter
from pyvista.core.utilities.writer import XMLImageDataWriter
from pyvista.core.utilities.writer import XMLRectilinearGridWriter

from ._structured_data import _extent_from
from ._structured_data import _StructuredDataMixin
from .dataset import DataSet
from .filters import ImageDataFilters
from .filters import RectilinearGridFilters
from .filters import _get_output
from .filters import _points_dtype
from .filters.data_object import _copy_active_attributes
from .filters.rectilinear_grid import _validate_mixed
from .utilities._reflection import _orient_structured_cells
from .utilities._reflection import _reorder_block
from .utilities._reflection import _reorder_structured_arrays
from .utilities.arrays import array_from_vtkmatrix
from .utilities.arrays import convert_array
from .utilities.arrays import raise_has_duplicates
from .utilities.arrays import vtkmatrix_from_array
from .utilities.misc import _wraps
from .utilities.misc import abstract_class

if TYPE_CHECKING:
    from typing import Self

    from numpy.typing import NDArray

    from pyvista import StructuredGrid
    from pyvista import UnstructuredGrid
    from pyvista import pyvista_ndarray
    from pyvista.core._typing_core import MatrixLikeFloat
    from pyvista.core._typing_core import RotationLike
    from pyvista.core._typing_core import TransformLike
    from pyvista.core._typing_core import VectorLikeFloat
    from pyvista.core._typing_core import VectorLikeInt
    from pyvista.core._typing_core import _Real
    from pyvista.core._typing_core import _Scalar

    from .filters.data_object import _NestedMeshValidationFields


def _deprecate_grid_conversion(name: str) -> None:
    """Warn that a conversion method of a grid is deprecated."""
    # deprecated 0.50.0, convert to error in 0.53.0, remove 0.54.0
    if _is_deprecation_due((0, 53)):  # pragma: no cover
        msg = 'Convert this deprecation warning into an error.'
        raise RuntimeError(msg)
    if _is_deprecation_due((0, 54)):  # pragma: no cover
        msg = 'Remove `Grid.to_hexahedra` and `Grid.to_quads`.'
        raise RuntimeError(msg)
    msg = f'`{name}` is deprecated. Use `convert_axis_aligned_cells` instead.'
    warn_external(msg, PyVistaDeprecationWarning)


@abstract_class
class Grid(_StructuredDataMixin, DataSet):
    """A class full of common methods for non-pointset grids."""

    def _convert_points_precision(self, points: NDArray[np.floating]) -> NDArray[np.floating]:
        """Apply :attr:`pyvista.core.config.Config.points_dtype` to points generated on demand."""
        # `'preserve'` leaves these alone: they are generated rather than stored, so
        # there is no dtype of the caller's to preserve.
        dtype = _points_dtype()
        if dtype is None or points.dtype == dtype:
            return points
        return points.astype(dtype)

    def to_hexahedra(self: Self) -> UnstructuredGrid:
        """Convert voxels to hexahedra.

        Convert this mesh to :class:`~pyvista.UnstructuredGrid` with
        :attr:`~pyvista.CellType.HEXAHEDRON` cells. Equivalent to
        :meth:`~pyvista.DataSet.cast_to_unstructured_grid` except the output has
        hexahedra instead of :attr:`~pyvista.CellType.VOXEL` cells.

        .. note::

            The points, cells, and arrays of the output may be ordered differently from
            the input for a mirrored mesh: an :class:`~pyvista.ImageData` whose
            :attr:`~pyvista.ImageData.direction_matrix` has a negative determinant, or a
            :class:`~pyvista.RectilinearGrid` with descending coordinates. One index axis
            is reversed for these to keep the cells valid.

        .. versionadded:: 0.48

        .. deprecated:: 0.50
            Use :meth:`~pyvista.UnstructuredGridFilters.convert_axis_aligned_cells`
            instead. It accepts a mesh of any dimensionality and keeps the points,
            cells, and arrays of a mirrored mesh in their order.

        Returns
        -------
        pyvista.UnstructuredGrid
            Mesh with :attr:`~pyvista.CellType.HEXAHEDRON` cells.

        Raises
        ------
        ValueError
            If the input is not 3-dimensional.

        See Also
        --------
        to_quads
        pyvista.ImageData.to_tetrahedra
        pyvista.RectilinearGrid.to_tetrahedra
        pyvista.UnstructuredGridFilters.convert_axis_aligned_cells
        pyvista.DataSet.cast_to_unstructured_grid

        """
        _deprecate_grid_conversion('to_hexahedra')
        if (dim := self.dimensionality) != 3:
            msg = f'Input must be 3-dimensional. Got {dim}-dimensional input instead.'
            if dim == 2:
                msg += '\nUse `convert_axis_aligned_cells` instead.'
            raise ValueError(msg)
        return self.cast_to_structured_grid().cast_to_unstructured_grid()

    def to_quads(self: Self) -> UnstructuredGrid:
        """Convert pixels to quads.

        Convert this mesh to :class:`~pyvista.UnstructuredGrid` with
        :attr:`~pyvista.CellType.QUAD` cells. Equivalent to
        :meth:`~pyvista.DataSet.cast_to_unstructured_grid` except the output has
        quads instead of :attr:`~pyvista.CellType.PIXEL` cells.

        .. versionadded:: 0.48

        .. deprecated:: 0.50
            Use :meth:`~pyvista.UnstructuredGridFilters.convert_axis_aligned_cells`
            instead. It accepts a mesh of any dimensionality, and the quads of a
            mirrored mesh face the opposite side.

        Returns
        -------
        pyvista.UnstructuredGrid
            Mesh with :attr:`~pyvista.CellType.QUAD` cells.

        Raises
        ------
        ValueError
            If the input is not 2-dimensional.

        See Also
        --------
        to_hexahedra
        pyvista.ImageData.to_tetrahedra
        pyvista.RectilinearGrid.to_tetrahedra
        pyvista.UnstructuredGridFilters.convert_axis_aligned_cells
        pyvista.DataSet.cast_to_unstructured_grid

        """
        _deprecate_grid_conversion('to_quads')
        if (dim := self.dimensionality) != 2:
            msg = f'Input must be 2-dimensional. Got {dim}-dimensional input instead.'
            if dim == 3:
                msg += '\nUse `convert_axis_aligned_cells` instead.'
            raise ValueError(msg)
        return self.cast_to_structured_grid().cast_to_unstructured_grid()


class RectilinearGrid(Grid, RectilinearGridFilters, _vtk.vtkRectilinearGrid):  # type: ignore[ty:incompatible-property-override]
    """Dataset with variable spacing in the three coordinate directions.

    Can be initialized in several ways:

    * Create empty grid
    * Initialize from a :vtk:`vtkRectilinearGrid` object
    * Initialize directly from the point arrays

    Parameters
    ----------
    *args : str, pathlib.Path, :vtk:`vtkRectilinearGrid`, numpy.ndarray, optional
        Filename, dataset, or up to three point arrays to initialize the
        rectilinear grid from. If a filename is passed, pyvista will attempt to
        load it as a :class:`RectilinearGrid`. If passed a
        :vtk:`vtkRectilinearGrid`, it will be wrapped. If one to three
        :class:`numpy.ndarray` are passed, they are used as the x, y, and z
        point coordinates.

    check_duplicates : bool, optional
        Check for duplications in any arrays that are passed. Defaults to
        ``False``. If ``True``, an error is raised if there are any duplicate
        values in any of the array-valued input arguments.

    deep : bool, optional
        Whether to deep copy a :vtk:`vtkRectilinearGrid` object.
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

    Create an empty grid.

    >>> grid = pv.RectilinearGrid()

    Initialize from a :vtk:`vtkRectilinearGrid` object

    >>> vtkgrid = vtk.vtkRectilinearGrid()
    >>> grid = pv.RectilinearGrid(vtkgrid)

    Create from NumPy arrays.

    >>> xrng = np.arange(-10, 10, 2)
    >>> yrng = np.arange(-10, 10, 5)
    >>> zrng = np.arange(-10, 10, 1)
    >>> grid = pv.RectilinearGrid(xrng, yrng, zrng)
    >>> grid.plot(show_edges=True)

    """

    _WRITERS: ClassVar[dict[str, type[BaseWriter[Any]]]] = _map_extensions(
        RectilinearGridWriter, XMLRectilinearGridWriter
    )

    _has_fixed_dimensions: ClassVar[bool] = True
    _fixed_dimensions_hint: ClassVar[str] = (
        'Set the x, y and z coordinates to resize it, or the offset to shift its extent.'
    )

    def __init__(
        self: Self,
        *args,
        check_duplicates: bool = False,
        deep: bool = False,
        validate: bool | _NestedMeshValidationFields = False,
        **kwargs,
    ) -> None:  # numpydoc ignore=PR01,RT01
        """Initialize the rectilinear grid."""
        super().__init__(**kwargs)

        if len(args) == 1:
            if isinstance(args[0], _vtk.vtkRectilinearGrid):
                if deep:
                    self.deep_copy(args[0])
                else:
                    self.shallow_copy(args[0])
            elif isinstance(args[0], (str, Path)):
                self._from_file(args[0], **kwargs)
            elif isinstance(args[0], (np.ndarray, Sequence)):
                self._from_arrays(
                    x=np.asanyarray(args[0]),
                    y=None,
                    z=None,
                    check_duplicates=check_duplicates,
                )
            else:
                msg = f'Type ({type(args[0])}) not understood by `RectilinearGrid`'
                raise TypeError(msg)

        elif len(args) == 3 or len(args) == 2:
            arg0_is_arr = isinstance(args[0], (np.ndarray, Sequence))
            arg1_is_arr = isinstance(args[1], (np.ndarray, Sequence))
            arg2_is_arr = isinstance(args[2], (np.ndarray, Sequence)) if len(args) == 3 else False

            if all([arg0_is_arr, arg1_is_arr, arg2_is_arr]):
                self._from_arrays(
                    x=np.asanyarray(args[0]),
                    y=np.asanyarray(args[1]),
                    z=np.asanyarray(args[2]),  # type: ignore[misc, ty:index-out-of-bounds]
                    check_duplicates=check_duplicates,
                )
            elif all([arg0_is_arr, arg1_is_arr]):
                self._from_arrays(
                    x=np.asanyarray(args[0]),
                    y=np.asanyarray(args[1]),
                    z=None,
                    check_duplicates=check_duplicates,
                )
            else:
                msg = 'Arguments not understood by `RectilinearGrid`.'
                raise TypeError(msg)
        elif args:
            msg = 'Too many args to create RectilinearGrid.'
            raise ValueError(msg)

        if validate:
            self._validate_mesh(validate)

    def __repr__(self: Self) -> str:
        """Return the default representation."""
        return DataSet.__repr__(self)

    def __str__(self: Self) -> str:
        """Return the str representation."""
        return DataSet.__str__(self)

    def _update_dimensions(self: Self) -> None:
        """Update the dimensions to the coordinates, keeping the offset."""
        self._set_extent(_extent_from(self.offset, (len(self.x), len(self.y), len(self.z))))

    def _from_arrays(
        self: Self,
        *,
        x: NDArray[_Scalar],
        y: NDArray[_Scalar] | None,
        z: NDArray[_Scalar] | None,
        check_duplicates: bool = False,
    ) -> None:
        """Create VTK rectilinear grid directly from NumPy arrays.

        Each array gives the unique coordinates of the mesh along each axial
        direction. To help ensure you are using this correctly, we take the unique
        values of each argument.

        Parameters
        ----------
        x : numpy.ndarray
            Coordinates of the points in x direction.

        y : numpy.ndarray | None
            Coordinates of the points in y direction.

        z : numpy.ndarray | None
            Coordinates of the points in z direction.

        check_duplicates : bool, optional
            Check for duplications in any arrays that are passed.

        """
        # Set the coordinates along each axial direction
        # Must at least be an x array
        if check_duplicates:
            raise_has_duplicates(x)

        # edges are shown as triangles if x is not floating point
        if not np.issubdtype(x.dtype, np.floating):
            x = x.astype(float)
        self.SetXCoordinates(convert_array(x.ravel()))
        if y is not None:
            if check_duplicates:
                raise_has_duplicates(y)
            if not np.issubdtype(y.dtype, np.floating):
                y = y.astype(float)
            self.SetYCoordinates(convert_array(y.ravel()))
        if z is not None:
            if check_duplicates:
                raise_has_duplicates(z)
            if not np.issubdtype(z.dtype, np.floating):
                z = z.astype(float)
            self.SetZCoordinates(convert_array(z.ravel()))
        # Ensure dimensions are properly set
        self._update_dimensions()

    @property
    def meshgrid(
        self: Self,
    ) -> tuple[NDArray[_Real], NDArray[_Real], NDArray[_Real]]:
        """Return a meshgrid of NumPy arrays for this mesh.

        This simply returns a :func:`numpy.meshgrid` of the
        coordinates for this mesh in ``ij`` indexing. These are a copy
        of the points of this mesh.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
            Tuple of NumPy arrays representing the points of this mesh.

        """
        x, y, z = np.meshgrid(self.x, self.y, self.z, indexing='ij')
        return x, y, z

    @property  # type: ignore[override]
    def points(self: Self) -> NDArray[_Real]:
        """Return a copy of the points as an ``(n, 3)`` NumPy array.

        Returns
        -------
        numpy.ndarray
            Array of points.

        Notes
        -----
        Points of a :class:`pyvista.RectilinearGrid` cannot be
        set. Set point coordinates with :attr:`RectilinearGrid.x`,
        :attr:`RectilinearGrid.y`, or :attr:`RectilinearGrid.z`.

        Examples
        --------
        >>> import numpy as np
        >>> import pyvista as pv
        >>> xrng = np.arange(-10, 10, 10, dtype=float)
        >>> yrng = np.arange(-10, 10, 10, dtype=float)
        >>> zrng = np.arange(-10, 10, 10, dtype=float)
        >>> grid = pv.RectilinearGrid(xrng, yrng, zrng)
        >>> grid.points
        array([[-10., -10., -10.],
               [  0., -10., -10.],
               [-10.,   0., -10.],
               [  0.,   0., -10.],
               [-10., -10.,   0.],
               [  0., -10.,   0.],
               [-10.,   0.,   0.],
               [  0.,   0.,   0.]])

        """
        if pv.vtk_version_info >= (9, 4, 0):
            points = convert_array(self.GetPoints().GetData())
        else:
            xx, yy, zz = self.meshgrid
            points = np.c_[xx.ravel(order='F'), yy.ravel(order='F'), zz.ravel(order='F')]
        return self._convert_points_precision(points)

    @points.setter
    def points(  # type: ignore[ty:incompatible-property-override]
        self: Self,
        points: MatrixLikeFloat | VectorLikeFloat | _vtk.vtkPoints,  # noqa: ARG002
    ) -> None:  # numpydoc ignore=PR01
        """Raise an AttributeError.

        This setter overrides the base class's setter to ensure a user
        does not attempt to set them.
        """
        msg = (
            'The points cannot be set. The points of '
            '`RectilinearGrid` are defined in each axial direction. Please '
            'use the `x`, `y`, and `z` setters individually.'
        )
        raise AttributeError(msg)

    @property
    def x(self: Self) -> NDArray[_Real]:
        """Return or set the coordinates along the X-direction.

        Returns
        -------
        numpy.ndarray
            Array of points along the X-direction.

        Examples
        --------
        Return the x coordinates of a RectilinearGrid.

        >>> import numpy as np
        >>> import pyvista as pv
        >>> xrng = np.arange(-10, 10, 10, dtype=float)
        >>> yrng = np.arange(-10, 10, 10, dtype=float)
        >>> zrng = np.arange(-10, 10, 10, dtype=float)
        >>> grid = pv.RectilinearGrid(xrng, yrng, zrng)
        >>> grid.x
        array([-10.,   0.])

        Set the x coordinates of a RectilinearGrid.

        >>> grid.x = [-10.0, 0.0, 10.0]
        >>> grid.x
        array([-10.,   0.,  10.])

        """
        return convert_array(self.GetXCoordinates())

    @x.setter
    def x(self: Self, coords: VectorLikeFloat) -> None:
        self.SetXCoordinates(convert_array(coords))
        self._update_dimensions()
        self.Modified()

    @property
    def y(self: Self) -> NDArray[_Real]:
        """Return or set the coordinates along the Y-direction.

        Returns
        -------
        numpy.ndarray
            Array of points along the Y-direction.

        Examples
        --------
        Return the y coordinates of a RectilinearGrid.

        >>> import numpy as np
        >>> import pyvista as pv
        >>> xrng = np.arange(-10, 10, 10, dtype=float)
        >>> yrng = np.arange(-10, 10, 10, dtype=float)
        >>> zrng = np.arange(-10, 10, 10, dtype=float)
        >>> grid = pv.RectilinearGrid(xrng, yrng, zrng)
        >>> grid.y
        array([-10.,   0.])

        Set the y coordinates of a RectilinearGrid.

        >>> grid.y = [-10.0, 0.0, 10.0]
        >>> grid.y
        array([-10.,   0.,  10.])

        """
        return convert_array(self.GetYCoordinates())

    @y.setter
    def y(self: Self, coords: VectorLikeFloat) -> None:
        self.SetYCoordinates(convert_array(coords))
        self._update_dimensions()
        self.Modified()

    @property
    def z(self: Self) -> NDArray[_Real]:
        """Return or set the coordinates along the Z-direction.

        Returns
        -------
        numpy.ndarray
            Array of points along the Z-direction.

        Examples
        --------
        Return the z coordinates of a RectilinearGrid.

        >>> import numpy as np
        >>> import pyvista as pv
        >>> xrng = np.arange(-10, 10, 10, dtype=float)
        >>> yrng = np.arange(-10, 10, 10, dtype=float)
        >>> zrng = np.arange(-10, 10, 10, dtype=float)
        >>> grid = pv.RectilinearGrid(xrng, yrng, zrng)
        >>> grid.z
        array([-10.,   0.])

        Set the z coordinates of a RectilinearGrid.

        >>> grid.z = [-10.0, 0.0, 10.0]
        >>> grid.z
        array([-10.,   0.,  10.])

        """
        return convert_array(self.GetZCoordinates())

    @z.setter
    def z(self: Self, coords: VectorLikeFloat) -> None:
        self.SetZCoordinates(convert_array(coords))
        self._update_dimensions()
        self.Modified()

    def cast_to_structured_grid(self: Self) -> StructuredGrid:
        """Cast this rectilinear grid to a :class:`~pyvista.StructuredGrid`.

        .. note::

            Casting converts :class:`~pyvista.CellType.PIXEL` cells to
            :class:`~pyvista.CellType.QUAD` cells for 2D inputs, and
            :class:`~pyvista.CellType.VOXEL` cells to :class:`~pyvista.CellType.HEXAHEDRON` cells
            for 3D inputs. To preserve cell type, use
            :meth:`~pyvista.DataSet.cast_to_unstructured_grid` instead.

            A 3D grid with descending coordinates may have one index axis reversed to keep
            its cells valid, so the points, cells, and arrays of the output may be ordered
            differently from the input, and from the output of
            :meth:`~pyvista.DataSet.cast_to_unstructured_grid`.

        Returns
        -------
        pyvista.StructuredGrid
            This grid as a structured grid.

        """
        alg = _vtk.vtkRectilinearGridToPointSet()
        alg.SetInputData(self)
        alg.Update()
        out = _get_output(alg, output_type=pv.StructuredGrid)
        out.offset = self.offset
        _orient_structured_cells(out)
        return out


class ImageData(Grid, ImageDataFilters, _vtk.vtkImageData):  # type: ignore[ty:incompatible-property-override]
    """Models datasets with uniform spacing in the three coordinate directions.

    Can be initialized in one of several ways:

    - Create empty grid
    - Initialize from a :vtk:`vtkImageData` object
    - Initialize based on dimensions, cell spacing, and origin.

    .. versionchanged:: 0.33.0
        First argument must now be either a path or
        :vtk:`vtkImageData`. Use keyword arguments to specify the
        dimensions, spacing, and origin of the uniform grid.

    .. versionchanged:: 0.37.0
        The ``dims`` parameter has been renamed to ``dimensions``.

    Parameters
    ----------
    uinput : str | :vtk:`vtkImageData` | ImageData, optional
        Filename or dataset to initialize the uniform grid from. If
        set, remainder of arguments are ignored.

    dimensions : sequence[int], optional
        :attr:`~pyvista.core._structured_data._StructuredDataMixin.dimensions` of the uniform grid.

    spacing : sequence[float], default: (1.0, 1.0, 1.0)
        :attr:`spacing` of the uniform grid in each dimension. Must be positive.

    origin : sequence[float], default: (0.0, 0.0, 0.0)
        :attr:`origin` of the uniform grid.

    deep : bool, default: False
        Whether to deep copy a :vtk:`vtkImageData` object. Keyword only.

    direction_matrix : RotationLike, optional
        The :attr:`direction_matrix` is a 3x3 matrix which controls the orientation of
        the image data.

        .. versionadded:: 0.45

    offset : int | VectorLikeInt, default: (0, 0, 0)
        The offset defines the minimum
        :attr:`~pyvista.core._structured_data._StructuredDataMixin.extent` of the image.
        Offset values can be positive or negative. In physical space, the offset is
        relative to the image's :attr:`origin`.

        .. versionadded:: 0.45

    validate : bool | MeshValidationFields | sequence[MeshValidationFields], default: False
        Validate the mesh using :meth:`~pyvista.DataObjectFilters.validate_mesh` after
        initialization. Set this to ``True`` to validate all fields, or specify any
        combination of fields allowed by ``validate_mesh``.

        .. versionadded:: 0.47

    Examples
    --------
    Create an empty ImageData.

    >>> import pyvista as pv
    >>> grid = pv.ImageData()

    Initialize from a :vtk:`vtkImageData` object.

    >>> import vtk
    >>> vtkgrid = vtk.vtkImageData()
    >>> grid = pv.ImageData(vtkgrid)

    Initialize using just the grid dimensions and default
    spacing and origin. These must be keyword arguments.

    >>> grid = pv.ImageData(dimensions=(10, 10, 10))

    Initialize using dimensions and spacing.

    >>> grid = pv.ImageData(
    ...     dimensions=(10, 10, 10),
    ...     spacing=(2, 1, 5),
    ... )

    Initialize using dimensions, spacing, and an origin.

    >>> grid = pv.ImageData(
    ...     dimensions=(10, 10, 10),
    ...     spacing=(2, 1, 5),
    ...     origin=(10, 35, 50),
    ... )

    Initialize from another ImageData.

    >>> grid = pv.ImageData(
    ...     dimensions=(10, 10, 10),
    ...     spacing=(2, 1, 5),
    ...     origin=(10, 35, 50),
    ... )
    >>> grid_from_grid = pv.ImageData(grid)
    >>> grid_from_grid == grid
    True

    """

    _WRITERS: ClassVar[dict[str, type[BaseWriter[Any]]]] = _map_extensions(
        BMPWriter,
        DataSetWriter,
        JPEGWriter,
        NIFTIImageWriter,
        PNGWriter,
        PNMWriter,
        TIFFWriter,
        XMLImageDataWriter,
    )

    def __init__(
        self: Self,
        uinput: ImageData | _vtk.vtkImageData | str | Path | None = None,
        *,
        dimensions: VectorLikeInt | None = None,
        spacing: VectorLikeFloat = (1.0, 1.0, 1.0),
        origin: VectorLikeFloat = (0.0, 0.0, 0.0),
        deep: bool = False,
        direction_matrix: RotationLike | None = None,
        offset: int | VectorLikeInt | None = None,
        validate: bool | _NestedMeshValidationFields = False,
    ) -> None:
        """Initialize the uniform grid."""
        super().__init__()

        # first argument must be either vtkImageData or a path
        if uinput is not None:
            if isinstance(uinput, _vtk.vtkImageData):
                if deep:
                    self.deep_copy(uinput)
                else:
                    self.shallow_copy(uinput)
            elif isinstance(uinput, (str, Path)):
                self._from_file(uinput)
            else:
                msg = (  # type: ignore[unreachable]
                    'First argument, ``uinput`` must be either ``vtkImageData`` '
                    f'or a path, not {type(uinput)}.  Use keyword arguments to '
                    'specify dimensions, spacing, and origin. For example:\n\n'
                    '    >>> grid = pv.ImageData(\n'
                    '    ...     dimensions=(10, 10, 10),\n'
                    '    ...     spacing=(2, 1, 5),\n'
                    '    ...     origin=(10, 35, 50),\n'
                    '    ... )\n'
                )
                raise TypeError(msg)
        else:
            if dimensions is not None:
                self.dimensions = dimensions
            self.origin = origin
            self.spacing = spacing
            if direction_matrix is not None:
                self.direction_matrix = direction_matrix
            if offset is not None:
                self.offset = offset

        if validate:
            self._validate_mesh(validate)

    def __repr__(self: Self) -> str:
        """Return the default representation."""
        return DataSet.__repr__(self)

    def __str__(self: Self) -> str:
        """Return the default str representation."""
        return DataSet.__str__(self)

    # fmt: off
    # ruff: disable[E501]
    @overload
    def __getitem__(self, key: tuple[str, Literal['cell', 'point', 'field']] | str) -> pyvista_ndarray: ...
    @overload
    def __getitem__(self, key: tuple[int | slice | tuple[int, int], int | slice | tuple[int, int], int | slice | tuple[int, int]]) -> ImageData: ...
    # ruff: enable[E501]
    # fmt: on
    def __getitem__(  # type: ignore[ty:lost-keyword-for-regular-parameter]
        self,
        key: tuple[str, Literal['cell', 'point', 'field']]
        | str
        | tuple[
            int | slice | tuple[int, int],
            int | slice | tuple[int, int],
            int | slice | tuple[int, int],
        ],
    ) -> ImageData | pyvista_ndarray:
        """Search for a data array or slice with IJK indexing."""
        # Return point, cell, or field data
        if isinstance(key, str) or (
            isinstance(key, tuple) and len(key) > 0 and isinstance(key[0], str)  # type: ignore[redundant-expr]
        ):
            return super().__getitem__(key)
        return self.extract_subset(self._compute_voi_from_index(key), rebase_coordinates=False)

    def _compute_voi_from_index(
        self,
        indices: tuple[
            int | slice | tuple[int, int] | list[int],
            int | slice | tuple[int, int] | list[int],
            int | slice | tuple[int, int] | list[int],
        ],
        *,
        index_mode: Literal['extent', 'dimensions'] = 'dimensions',
        strict_index: bool = False,
    ) -> NDArray[np.signedinteger]:
        """Compute VOI extents from indexing values."""
        _validation.check_contains(
            ['extent', 'dimensions'], must_contain=index_mode, name='index_mode'
        )
        if not (isinstance(indices, tuple) and len(indices) == 3):  # type: ignore[redundant-expr]
            msg = 'Exactly 3 slices must be specified, one for each IJK-coordinate axis.'  # type: ignore[unreachable]
            raise IndexError(msg)

        dims = self.dimensions
        extent = self.extent
        voi = list(extent)
        warned_negative_extent = False

        for axis, slicer in enumerate(indices):
            _validation.check_instance(slicer, (int, tuple, list, slice), name='index')

            offset = extent[axis * 2]
            index_offset = 0 if index_mode == 'extent' else offset
            default_start = offset if index_mode == 'extent' else 0
            default_stop = default_start + dims[axis]
            # deprecated 0.50.0, convert to error in 0.53.0, remove 0.54.0
            neg_wrap_limit = 0 if index_mode == 'dimensions' else min(0, offset)
            can_wrap_neg = index_mode == 'dimensions' or offset < dims[axis]

            if isinstance(slicer, (list, tuple)):
                rng = _validation.validate_array(
                    slicer,
                    must_have_dtype=int,
                    must_have_ndim=1,
                    must_have_length=2,
                    to_list=True,
                )
                slicer = slice(*rng)  # noqa: PLW2901

            if isinstance(slicer, slice):
                raw_start = slicer.start
                raw_stop = slicer.stop
                if raw_start is not None:
                    raw_start = int(
                        _validation.validate_number(raw_start, must_be_integer=True, name='index')
                    )
                if raw_stop is not None:
                    raw_stop = int(
                        _validation.validate_number(raw_stop, must_be_integer=True, name='index')
                    )
                start = raw_start if raw_start is not None else default_start
                stop = raw_stop if raw_stop is not None else default_stop
                step = slicer.step
                if step not in (None, 1):
                    msg = 'Only contiguous slices with step=1 are supported.'
                    raise ValueError(msg)

                wrap_start = can_wrap_neg and raw_start is not None and raw_start < neg_wrap_limit
                can_wrap_stop = (
                    index_mode == 'dimensions' or wrap_start or raw_start is None or raw_start >= 0
                )
                wrap_stop = (
                    can_wrap_neg
                    and can_wrap_stop
                    and raw_stop is not None
                    and (
                        raw_stop < neg_wrap_limit
                        or (
                            index_mode == 'extent'
                            and raw_stop < 0
                            and (
                                wrap_start
                                or (raw_start is not None and raw_start >= 0)
                                or (
                                    raw_start is None
                                    and offset + dims[axis] > 0
                                    and raw_stop + dims[axis] > max(0, offset)
                                )
                            )
                        )
                    )
                )
                if wrap_start or wrap_stop:
                    if index_mode == 'extent' and not warned_negative_extent:
                        warned_negative_extent = True
                        msg = (
                            "Negative indexing with `index_mode='extent'` is deprecated and "
                            'will be treated as literal extent coordinates in a future version. '
                            "Use explicit extent coordinates or `index_mode='dimensions'`."
                        )
                        warn_external(msg, PyVistaDeprecationWarning)
                    if wrap_start:
                        start += dims[axis]
                        if index_mode == 'extent' and raw_stop is None and offset > 0:
                            stop = dims[axis]
                    elif (
                        index_mode == 'extent'
                        and raw_start is None
                        and offset < 0
                        and (stop + dims[axis] if wrap_stop else stop) > 0
                    ):
                        start = 0
                    if wrap_stop:
                        stop += dims[axis]

            else:  # isinstance(slicer, int)
                min_allowed = -dims[axis] if index_mode == 'dimensions' else offset
                max_allowed = (offset if index_mode == 'extent' else 0) + dims[axis] - 1
                is_deprecated_neg = (
                    index_mode == 'extent'
                    and can_wrap_neg
                    and offset - dims[axis] <= slicer < neg_wrap_limit
                )
                if not is_deprecated_neg and (slicer < min_allowed or slicer > max_allowed):
                    msg = (
                        f'index {slicer} is out of bounds for axis {axis} with size {dims[axis]}.'
                        f'\nValid range of valid index values (inclusive) is '
                        f'[{min_allowed}, {max_allowed}].'
                    )
                    raise IndexError(msg)
                if (index_mode == 'dimensions' and slicer < 0) or is_deprecated_neg:
                    if is_deprecated_neg and not warned_negative_extent:
                        warned_negative_extent = True
                        msg = (
                            "Negative indexing with `index_mode='extent'` is deprecated and "
                            'will be treated as literal extent coordinates in a future version. '
                            "Use explicit extent coordinates or `index_mode='dimensions'`."
                        )
                        warn_external(msg, PyVistaDeprecationWarning)
                    slicer += dims[axis]  # noqa: PLW2901
                start = slicer
                stop = start + 1

            voi[axis * 2] = index_offset + start
            voi[axis * 2 + 1] = index_offset + stop - 1

        clipped = pv.ImageDataFilters._clip_extent(voi, clip_to=self.extent)
        if strict_index and any(
            v_min < e_min or v_min > e_max or v_max < e_min or v_max > e_max
            for v_min, v_max, e_min, e_max in zip(
                voi[::2], voi[1::2], extent[::2], extent[1::2], strict=True
            )
        ):
            msg = (
                f'The requested volume of interest {tuple(voi)} '
                f"is outside the input's extent {extent}."
            )
            raise IndexError(msg)
        if any(c_min > c_max for c_min, c_max in zip(clipped[::2], clipped[1::2], strict=True)):
            msg = (
                f'The requested volume of interest {tuple(voi)} '
                f"does not intersect the input's extent {extent}."
            )
            raise IndexError(msg)
        return clipped

    @property  # type: ignore[override]
    def points(self: Self) -> NDArray[np.floating]:
        """Build a copy of the implicitly defined points as a NumPy array.

        Returns
        -------
        numpy.ndarray
            Array of points representing the image data.

        Notes
        -----
        The ``points`` for a :class:`pyvista.ImageData` cannot be set.

        Examples
        --------
        >>> import pyvista as pv
        >>> grid = pv.ImageData(dimensions=(2, 2, 2))
        >>> grid.points
        array([[0., 0., 0.],
               [1., 0., 0.],
               [0., 1., 0.],
               [1., 1., 0.],
               [0., 0., 1.],
               [1., 0., 1.],
               [0., 1., 1.],
               [1., 1., 1.]])

        """
        if pv.vtk_version_info >= (9, 4, 0):
            points = convert_array(self.GetPoints().GetData())

        # Handle empty case
        elif not all(self.dimensions):
            points = np.zeros((0, 3))

        else:
            # Map each structured index to physical space, as VTK does, by adding the
            # contribution of each axis, laid out as (nz, ny, nx) so that x varies fastest
            extent = self.extent
            matrix = self.index_to_physical_matrix
            # A non-finite or huge geometry gives non-finite points
            with np.errstate(invalid='ignore', over='ignore'):
                i, j, k = (
                    np.arange(extent[2 * axis], extent[2 * axis + 1] + 1, dtype=float)[
                        :, np.newaxis
                    ]
                    * matrix[:3, axis]
                    for axis in range(3)
                )
                points = (
                    k[:, np.newaxis, np.newaxis]
                    + j[np.newaxis, :, np.newaxis]
                    + (i + matrix[:3, 3])[np.newaxis, np.newaxis]
                ).reshape(-1, 3)

        return self._convert_points_precision(points)

    @points.setter
    def points(  # type: ignore[ty:incompatible-property-override]
        self: Self,
        points: MatrixLikeFloat | VectorLikeFloat | _vtk.vtkPoints,  # noqa: ARG002
    ) -> None:  # numpydoc ignore=PR01
        """Points cannot be set.

        This setter overrides the base class's setter to ensure a user does not
        attempt to set them. See https://github.com/pyvista/pyvista/issues/713.

        """
        msg = (
            'The points cannot be set. The points of '
            '`ImageData`/`vtkImageData` are implicitly defined by the '
            '`origin`, `spacing`, and `dimensions` of the grid.'
        )
        raise AttributeError(msg)

    @property
    def x(self: Self) -> NDArray[np.floating]:  # numpydoc ignore=RT01
        """Return all the X points.

        Examples
        --------
        >>> import pyvista as pv
        >>> grid = pv.ImageData(dimensions=(2, 2, 2))
        >>> grid.x
        array([0., 1., 0., 1., 0., 1., 0., 1.])

        """
        return self.points[:, 0]

    @property
    def y(self: Self) -> NDArray[np.floating]:  # numpydoc ignore=RT01
        """Return all the Y points.

        Examples
        --------
        >>> import pyvista as pv
        >>> grid = pv.ImageData(dimensions=(2, 2, 2))
        >>> grid.y
        array([0., 0., 1., 1., 0., 0., 1., 1.])

        """
        return self.points[:, 1]

    @property
    def z(self: Self) -> NDArray[np.floating]:  # numpydoc ignore=RT01
        """Return all the Z points.

        Examples
        --------
        >>> import pyvista as pv
        >>> grid = pv.ImageData(dimensions=(2, 2, 2))
        >>> grid.z
        array([0., 0., 0., 0., 1., 1., 1., 1.])

        """
        return self.points[:, 2]

    @property
    def origin(self: Self) -> tuple[float]:  # numpydoc ignore=RT01
        """Return the origin of the grid (bottom southwest corner).

        Examples
        --------
        >>> import pyvista as pv
        >>> grid = pv.ImageData(dimensions=(5, 5, 5))
        >>> grid.origin
        (0.0, 0.0, 0.0)

        Show how the origin is in the bottom "southwest" corner of the
        ImageData.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(grid, show_edges=True)
        >>> _ = pl.add_axes_at_origin(ylabel=None)
        >>> pl.camera_position = 'xz'
        >>> pl.show()

        Set the origin to ``(1, 1, 1)`` and show how this shifts the
        ImageData.

        >>> grid.origin = (1, 1, 1)
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(grid, show_edges=True)
        >>> _ = pl.add_axes_at_origin(ylabel=None)
        >>> pl.camera_position = 'xz'
        >>> pl.show()

        """
        return self.GetOrigin()  # type: ignore[return-value, ty:invalid-explicit-return]

    @origin.setter
    def origin(self: Self, origin: VectorLikeFloat) -> None:
        self.SetOrigin(*origin)  # type: ignore[ty:no-matching-overload]
        self.Modified()

    @property
    def spacing(self: Self) -> tuple[float, float, float]:  # numpydoc ignore=RT01
        """Return or set the spacing for each axial direction.

        Notes
        -----
        Spacing must be non-negative. While VTK accepts negative
        spacing, this results in unexpected behavior. See:
        https://github.com/pyvista/pyvista/issues/1967

        Examples
        --------
        Create a 5 x 5 x 5 uniform grid.

        >>> import pyvista as pv
        >>> grid = pv.ImageData(dimensions=(5, 5, 5))
        >>> grid.spacing
        (1.0, 1.0, 1.0)
        >>> grid.plot(show_edges=True)

        Modify the spacing to ``(1, 2, 3)``

        >>> grid.spacing = (1, 2, 3)
        >>> grid.plot(show_edges=True)

        """
        return self.GetSpacing()

    @spacing.setter
    def spacing(self: Self, spacing: VectorLikeFloat) -> None:
        spacing_ = _validation.validate_array3(
            spacing, must_be_in_range=[0, float('inf')], name='spacing'
        )
        self.SetSpacing(*spacing_)  # type: ignore[ty:no-matching-overload]
        self.Modified()

    def _get_attrs(self: Self) -> list[tuple[str, Any, str]]:
        """Return the representation methods (internal helper)."""
        attrs = Grid._get_attrs(self)
        fmt = '{}, {}, {}'.format(*[pv.FLOAT_FORMAT] * 3)
        attrs.append(('Spacing', self.spacing, fmt))
        return attrs

    def cast_to_structured_grid(self: Self) -> StructuredGrid:
        """Cast this image data to a :class:`~pyvista.StructuredGrid`.

        .. note::

            Casting converts :class:`~pyvista.CellType.PIXEL` cells to
            :class:`~pyvista.CellType.QUAD` cells for 2D inputs, and
            :class:`~pyvista.CellType.VOXEL` cells to :class:`~pyvista.CellType.HEXAHEDRON` cells
            for 3D inputs. To preserve cell type, use
            :meth:`~pyvista.DataSet.cast_to_unstructured_grid` instead.

            A 3D image whose :attr:`direction_matrix` has a negative determinant, that is,
            one that mirrors the image, has one index axis reversed to keep its cells valid, so
            the points, cells, and arrays of the output may be ordered differently from the
            input, and from the output of
            :meth:`~pyvista.DataSet.cast_to_unstructured_grid`.

        Returns
        -------
        pyvista.StructuredGrid
            This grid as a structured grid.

        """
        alg = _vtk.vtkImageToStructuredGrid()
        alg.SetInputData(self)
        alg.Update()
        out = _get_output(alg, output_type=pv.StructuredGrid)
        out.offset = self.offset
        _orient_structured_cells(out)
        _copy_active_attributes(self, out)
        return out

    def cast_to_rectilinear_grid(self: Self) -> RectilinearGrid:
        """Cast this uniform grid to a rectilinear grid.

        .. versionchanged:: 0.50
            The coordinates of the output always ascend, so its points and arrays are
            reordered for an image with a turned or reversed index axis.

        Returns
        -------
        pyvista.RectilinearGrid
            This uniform grid as a rectilinear grid.

        """
        rectilinear_coords, axes, signs = self._generate_rectilinear_coords()
        grid = pv.RectilinearGrid(*rectilinear_coords)
        grid.offset = self.offset
        grid.point_data.update(self.point_data)
        grid.cell_data.update(self.cell_data)
        grid.field_data.update(self.field_data)
        _reorder_structured_arrays(grid, self.dimensions, axes=axes, signs=signs)
        grid.copy_meta_from(self, deep=True)
        _copy_active_attributes(self, grid)
        return grid

    def _generate_rectilinear_coords(
        self: Self,
    ) -> tuple[list[NDArray[np.float64]], NDArray[np.intp], NDArray[np.float64]]:
        """Generate rectilinear coordinates (internal helper).

        Returns
        -------
        list[numpy.ndarray]
            Ascending rectilinear coordinates over the three dimensions.

        numpy.ndarray
            Index axis that lies along each dimension.

        numpy.ndarray
            Sign of the index axis that lies along each dimension.

        """
        dims = self.dimensions
        spacing = self.spacing
        origin = self.origin
        offset = self.offset
        direction = self.direction_matrix

        # The index axis that lies along each coordinate axis
        axes = np.argmax(np.abs(direction), axis=1)
        aligned = np.zeros((3, 3))
        aligned[range(3), axes] = 1
        # Off-axis rotation is not supported by RectilinearGrid
        if len(set(axes.tolist())) == 3 and np.allclose(np.abs(direction), aligned):
            signs = np.sign(direction[range(3), axes])
        else:
            msg = (
                'Rectilinear grid does not support off-axis rotations.\n'
                'Consider removing off-axis rotations from the `direction_matrix`, '
                'or casting to StructuredGrid instead.'
            )
            raise ValueError(msg)

        # Use linspace to avoid rounding error accumulation
        ijk = [np.linspace(offset[i], offset[i] + dims[i] - 1, dims[i]) for i in range(3)]
        coords = [ijk[axes[i]] * spacing[axes[i]] * signs[i] + origin[i] for i in range(3)]
        # A reversed index axis gives descending coordinates, which are sorted to ascend
        coords = [np.sort(coord) for coord in coords]
        return coords, axes, signs

    @_wraps(RectilinearGridFilters.to_tetrahedra)
    def to_tetrahedra(
        self: Self, *args, **kwargs
    ) -> UnstructuredGrid:  # numpydoc ignore=PR01,RT01
        """Cast to a rectangular grid and then convert to tetrahedra."""
        # The cast may reorder the cells, so find the image cell of each grid cell
        _, axes, signs = self._generate_rectilinear_coords()
        cell_dimensions = np.maximum(np.array(self.dimensions) - 1, 1)
        image_cell_ids = _reorder_block(
            np.arange(self.n_cells), cell_dimensions, axes=axes, signs=signs
        )
        mixed = _validate_mixed(mixed=kwargs.get('mixed', False), n_cells=self.n_cells)
        if isinstance(mixed, np.ndarray):
            kwargs['mixed'] = mixed[image_cell_ids]
        output = self.cast_to_rectilinear_grid().to_tetrahedra(*args, **kwargs)
        if 'vtkOriginalCellIds' in output.cell_data:
            grid_cell_ids = output.cell_data['vtkOriginalCellIds']
            image_ids = image_cell_ids[grid_cell_ids].astype(grid_cell_ids.dtype, copy=False)
            output.cell_data['vtkOriginalCellIds'] = image_ids
        return output

    @property
    def direction_matrix(self: Self) -> NDArray[np.float64]:
        """Set or get the direction matrix.

        The direction matrix is a 3x3 matrix which controls the orientation of the
        image data.

        .. versionadded:: 0.45

        Returns
        -------
        np.ndarray
            Direction matrix as a 3x3 NumPy array.

        """
        return array_from_vtkmatrix(self.GetDirectionMatrix())

    @direction_matrix.setter
    def direction_matrix(self: Self, matrix: RotationLike) -> None:
        self.SetDirectionMatrix(vtkmatrix_from_array(_validation.validate_transform3x3(matrix)))

    @property
    def index_to_physical_matrix(self: Self) -> NDArray[np.float64]:
        """Return or set 4x4 matrix to transform index space (``ijk``) to physical space (``xyz``).

        .. note::
            Setting this property modifies the object's :class:`~pyvista.ImageData.origin`,
            :class:`~pyvista.ImageData.spacing`, and :class:`~pyvista.ImageData.direction_matrix`
            properties.

        .. versionadded:: 0.45

        Returns
        -------
        np.ndarray
            4x4 transformation matrix.

        """
        return array_from_vtkmatrix(self.GetIndexToPhysicalMatrix())

    @index_to_physical_matrix.setter
    def index_to_physical_matrix(
        self: Self, matrix: TransformLike
    ) -> None:  # numpydoc ignore=GL08
        T, R, N, S, K = pv.Transform(matrix).decompose()
        if not np.allclose(K, np.eye(3)):
            msg = (
                'The transformation has a shear component which is not supported by ImageData.\n'
                'Cast to StructuredGrid first to fully support shear transformations, or use\n'
                '`Transform.decompose()` to remove this component.'
            )
            raise ValueError(msg)

        self.origin = T
        self.direction_matrix = R * N
        self.spacing = S

    @property
    def physical_to_index_matrix(self: Self) -> NDArray[np.float64]:
        """Return or set the 4x4 matrix from physical (``xyz``) to index (``ijk``) space.

        .. note::
            Setting this property modifies the object's :class:`~pyvista.ImageData.origin`,
            :class:`~pyvista.ImageData.spacing`, and :class:`~pyvista.ImageData.direction_matrix`
            properties.

        .. versionadded:: 0.45

        Returns
        -------
        np.ndarray
            4x4 transformation matrix.

        """
        return array_from_vtkmatrix(self.GetPhysicalToIndexMatrix())

    @physical_to_index_matrix.setter
    def physical_to_index_matrix(
        self: Self, matrix: TransformLike
    ) -> None:  # numpydoc ignore=GL08
        self.index_to_physical_matrix = pv.Transform(matrix).inverse_matrix
