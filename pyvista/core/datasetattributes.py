"""Implements DataSetAttributes, which represents and manipulates datasets."""

from __future__ import annotations

import contextlib
import copy as copylib
from typing import TYPE_CHECKING
from typing import Any
from typing import TypeVar
from typing import overload

import numpy as np

from pyvista import _vtk
from pyvista.core._vtk_utilities import DisableVtkSnakeCase
from pyvista.core._vtk_utilities import VTKObjectWrapperCheckSnakeCase

from .formatting_html import _data_array_section
from .formatting_html import build_repr_html
from .pyvista_ndarray import pyvista_ndarray
from .utilities.arrays import FieldAssociation
from .utilities.arrays import _warn_scalar_array
from .utilities.arrays import convert_array
from .utilities.arrays import copy_vtk_array
from .utilities.misc import _NoNewAttrMixin

_T = TypeVar('_T')

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Mapping
    from typing import Self

    from numpy.typing import NDArray
    import pandas  # type: ignore[ty:import-not-found]
    import pyarrow  # type: ignore[ty:import-not-found]

    from pyvista import DataSet

    from ._array_reshaping import ReshapedArrays
    from ._typing_core import MatrixLikeFloat
    from ._typing_core import _AnyArrayLike

# from https://vtk.org/doc/nightly/html/vtkDataSetAttributes_8h_source.html
attr_type = [
    'SCALARS',  # 0
    'VECTORS',  # 1
    'NORMALS',  # 2
    'TCOORDS',  # 3
    'TENSORS',  # 4
    'GLOBALIDS',  # 5
    'PEDIGREEIDS',  # 6
    'EDGEFLAG',  # 7
    'TANGENTS',  # 8
    'RATIONALWEIGHTS',  # 9
    'HIGHERORDERDEGREES',  # 10
    '',  # 11  (not an attribute)
]

# used to check if default args have changed in pop
_SENTINEL = pyvista_ndarray([])


# These helpers take the raw VTK attributes so that DataSet can use them without
# constructing a DataSetAttributes wrapper, which is what makes its properties slow.
def _array_names(field_data: _vtk.vtkFieldData) -> list[str]:
    """Return the array names of a VTK field data object, naming any unnamed arrays."""
    names = []
    for i in range(field_data.GetNumberOfArrays()):
        array = field_data.GetAbstractArray(i)
        name = array.GetName()
        if not name:  # pragma: no cover
            name = f'Unnamed_{i}'
            array.SetName(name)
        names.append(name)
    return names


def _active_scalars_name(attributes: _vtk.vtkDataSetAttributes) -> str | None:
    """Return the active scalars name of a VTK attributes object, naming it if unnamed."""
    scalars = attributes.GetScalars()
    if scalars is None:
        return None
    name = scalars.GetName()
    if name is None:
        _array_names(attributes)
        name = scalars.GetName()
    return str(name)


def _active_vectors_name(attributes: _vtk.vtkDataSetAttributes) -> str | None:
    """Return the active vectors name of a VTK attributes object."""
    vectors = attributes.GetVectors()
    return None if vectors is None else str(vectors.GetName())


class DataSetAttributes(_NoNewAttrMixin, DisableVtkSnakeCase, VTKObjectWrapperCheckSnakeCase):
    """Python friendly wrapper of :vtk:`vtkDataSetAttributes`.

    This class provides the ability to pick one of the present arrays as the
    currently active array for each attribute type by implementing a
    ``dict`` like interface.

    When adding data arrays but not desiring to set them as active
    scalars or vectors, use :func:`DataSetAttributes.set_array`.

    When adding directional data (such as velocity vectors), use
    :func:`DataSetAttributes.set_vectors`.

    When adding non-directional data (such as temperature values or
    multi-component scalars like RGBA values), use
    :func:`DataSetAttributes.set_scalars`.

    .. versionchanged:: 0.32.0
        The ``[]`` operator no longer allows integers. Use
        :func:`DataSetAttributes.get_array` to retrieve an array
        using an index.

    Parameters
    ----------
    vtkobject : :vtk:`vtkFieldData`
        The vtk object to wrap as a :class:`~pyvista.DataSetAttributes`,
        usually an instance of :vtk:`vtkCellData`, :vtk:`vtkPointData`, or
        :vtk:`vtkFieldData`.

    dataset : DataSet | :vtk:`vtkDataSet`
        The dataset containing the ``vtkobject``.

    association : FieldAssociation
        The array association type of the ``vtkobject``.

    Notes
    -----
    When printing out the point arrays, you can see which arrays are
    the active scalars, vectors, normals, and texture coordinates.
    In the arrays list, ``SCALARS`` denotes that these are the active
    scalars, ``VECTORS`` denotes that these arrays are tagged as the
    active vectors data (that is, data with magnitude and direction) and
    so on.

    Examples
    --------
    Store data with point association in a DataSet.

    >>> import pyvista as pv
    >>> mesh = pv.Cube()
    >>> mesh.point_data['my_data'] = range(mesh.n_points)
    >>> data = mesh.point_data['my_data']
    >>> data
    pyvista_ndarray([0, 1, 2, 3, 4, 5, 6, 7])

    Change the data array and show that this is reflected in the DataSet.

    >>> data[:] = 0
    >>> mesh.point_data['my_data']
    pyvista_ndarray([0, 0, 0, 0, 0, 0, 0, 0])

    Remove the array.

    >>> del mesh.point_data['my_data']
    >>> 'my_data' in mesh.point_data
    False

    Print the available arrays from dataset attributes.

    >>> import numpy as np
    >>> mesh = pv.Plane(i_resolution=1, j_resolution=1)
    >>> mesh.point_data.set_array(range(4), 'my-data')
    >>> mesh.point_data.set_array(range(5, 9), 'my-other-data')
    >>> vectors0 = np.random.default_rng().random((4, 3))
    >>> mesh.point_data.set_vectors(vectors0, 'vectors0')
    >>> vectors1 = np.random.default_rng().random((4, 3))
    >>> mesh.point_data.set_vectors(vectors1, 'vectors1')
    >>> mesh.point_data
    pyvista DataSetAttributes
    Association     : POINT
    Active Scalars  : None
    Active Vectors  : vectors1
    Active Texture  : TextureCoordinates
    Active Normals  : Normals
    Contains arrays :
        TextureCoordinates      float32    (4, 2)               TCOORDS
        Normals                 float32    (4, 3)               NORMALS
        my-data                 int64      (4,)
        my-other-data           int64      (4,)
        vectors1                float64    (4, 3)               VECTORS
        vectors0                float64    (4, 3)

    """

    def __init__(
        self: Self,
        vtkobject: _vtk.vtkFieldData,
        dataset: DataSet | _vtk.vtkDataSet,
        association: FieldAssociation,
    ) -> None:  # numpydoc ignore=PR01,RT01
        """Initialize DataSetAttributes."""
        super().__init__(vtkobject=vtkobject)
        self.dataset = dataset
        self.association = association

    def __repr__(self: Self) -> str:
        """Printable representation of DataSetAttributes."""
        info = ['pyvista DataSetAttributes']
        array_info = ' None'
        if self:
            lines = []
            for i, (name, array) in enumerate(self.items()):
                if len(name) > 23:
                    name = f'{name[:20]}...'  # noqa: PLW2901
                try:
                    arr_type = attr_type[self.IsArrayAnAttribute(i)]
                except (IndexError, TypeError, AttributeError):  # pragma: no cover
                    arr_type = ''

                # special treatment for vector data
                if self.association in [FieldAssociation.POINT, FieldAssociation.CELL]:
                    if name == self.active_vectors_name:
                        arr_type = 'VECTORS'
                line = f'{name[:23]:<24}{array.dtype!s:<11}{array.shape!s:<20} {arr_type}'.strip()
                lines.append(line)
            array_info = '\n    ' + '\n    '.join(lines)

        info.append(f'Association     : {self.association.name}')
        if self.association in [FieldAssociation.POINT, FieldAssociation.CELL]:
            info.append(f'Active Scalars  : {self.active_scalars_name}')
            info.append(f'Active Vectors  : {self.active_vectors_name}')
            info.append(f'Active Texture  : {self.active_texture_coordinates_name}')
            info.append(f'Active Normals  : {self.active_normals_name}')

        info.append(f'Contains arrays :{array_info}')
        return '\n'.join(info)

    def _html_array_info(
        self: Self, *, show_shape: bool = False, show_range: bool = False
    ) -> list[tuple[str, int, str, str, str]]:
        """Return ``(name, n_components, dtype, shape, range)`` rows for the HTML ``repr``."""
        import pyvista as pv  # noqa: PLC0415

        fmt = pv.FLOAT_FORMAT
        result: list[tuple[str, int, str, str, str]] = []
        for name, arr in self.items():
            ncomp = arr.shape[1] if arr.ndim > 1 else 1
            shape = str(tuple(arr.shape)) if show_shape else ''
            range_str = ''
            if show_range and arr.size > 0 and np.issubdtype(arr.dtype, np.number):
                range_str = f'[{fmt.format(np.nanmin(arr))}, {fmt.format(np.nanmax(arr))}]'
            result.append((name, ncomp, str(arr.dtype), shape, range_str))
        return result

    def _repr_html_(self: Self) -> str:
        """Return a pretty representation for Jupyter notebooks."""
        kind = (
            'field' if self.association == FieldAssociation.NONE else self.association.name.lower()
        )
        title = f'{kind.capitalize()} Data'
        if self.association in [FieldAssociation.POINT, FieldAssociation.CELL]:
            section = _data_array_section(
                title,
                self._html_array_info(show_range=True),
                active_scalars=self.active_scalars_name,
                active_vectors=self.active_vectors_name,
                active_normals=self.active_normals_name,
                active_tcoords=self.active_texture_coordinates_name,
            )
        else:
            section = _data_array_section(title, self._html_array_info(show_shape=True))
        return build_repr_html(
            type(self).__name__,
            '',
            header_badges=[kind, f'{len(self)} array{"" if len(self) == 1 else "s"}'],
            sections=[section],
            text_repr=repr(self),
        )

    # fmt: off
    @overload
    def get(self: Self, key: str, value: None = None) -> pyvista_ndarray | None: ...
    @overload
    def get(self: Self, key: str, value: _T) -> pyvista_ndarray | _T: ...
    # fmt: on
    def get(self: Self, key: str, value: _T | None = None) -> pyvista_ndarray | _T | None:
        """Return the value of the item with the specified key.

        Parameters
        ----------
        key : str
            Name of the array item you want to return the value from.

        value : Any, optional
            A value to return if the key does not exist. Default
            is ``None``.

        Returns
        -------
        Any
            Array if the ``key`` exists in the dataset, otherwise
            ``value``.

        Examples
        --------
        Show that the default return value for a non-existent key is
        ``None``.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.point_data['my_data'] = range(mesh.n_points)
        >>> mesh.point_data.get('my-other-data')

        """
        if key in self:
            return self[key]
        return value

    def __bool__(self: Self) -> bool:
        """Return ``True`` when there are arrays present."""
        return bool(self.GetNumberOfArrays())

    def __getitem__(self: Self, key: str) -> pyvista_ndarray:
        """Implement ``[]`` operator.

        Accepts an array name.
        """
        if not isinstance(key, str):
            msg = 'Only strings are valid keys for DataSetAttributes.'  # type: ignore[unreachable]
            raise TypeError(msg)
        return self.get_array(key)

    def _ipython_key_completions_(self: Self) -> list[str]:
        """Tab completion of IPython."""
        return self.keys()

    def __setitem__(
        self: Self, key: str, value: _AnyArrayLike
    ) -> None:  # numpydoc ignore=PR01,RT01
        """Implement setting with the ``[]`` operator."""
        if not isinstance(key, str):
            msg = 'Only strings are valid keys for DataSetAttributes.'  # type: ignore[unreachable]
            raise TypeError(msg)

        has_arr = key in self
        self.set_array(value, name=key)

        # do not make array active if it already exists.  This covers
        # an inplace update like self.point_data[key] += 1
        if has_arr:
            return

        # make active if not field data and there isn't already an active scalar
        if (
            self.association
            in [
                FieldAssociation.POINT,
                FieldAssociation.CELL,
            ]
            and self.active_scalars_name is None
        ):
            self.active_scalars_name = key

    def __delitem__(self: Self, key: str) -> None:
        """Implement del with array name or index."""
        if not isinstance(key, str):
            msg = 'Only strings are valid keys for DataSetAttributes.'  # type: ignore[unreachable]
            raise TypeError(msg)

        self.remove(key)

    def __contains__(self: Self, name: str) -> bool:
        """Implement the ``in`` operator.

        Uses VTK's native ``HasArray`` for an O(1) lookup, avoiding the
        cost of materialising every array name into a Python list. Falls
        back to ``self.keys()`` for the empty-name lookup so that
        ``keys()``'s legacy auto-rename side-effect (renaming any
        unnamed arrays to ``Unnamed_<i>``) still fires; some plotter
        codepaths (notably ``set_custom_opacity`` for array-valued
        ``opacity=`` arguments) inject anonymous arrays and rely on that
        side-effect to give them a unique, lookup-able name before
        downstream code activates them.
        """
        if name:
            return bool(self.VTKObject.HasArray(name))
        return name in self.keys()

    def __iter__(self: Self) -> Iterator[str]:
        """Implement for loop iteration."""
        yield from self.keys()

    def __len__(self: Self) -> int:
        """Return the number of arrays."""
        return self.VTKObject.GetNumberOfArrays()

    @property
    def reshaped(self: Self) -> ReshapedArrays:
        """Return a view of these arrays with their data reshaped.

        The layout is set by :attr:`pyvista.global_config.array_reshaping
        <pyvista.core.config.Config.array_reshaping>`. Call the view with a
        preset name or an :class:`~pyvista.ArrayReshaper` for another layout.

        .. versionadded:: 0.50

        Returns
        -------
        pyvista.ReshapedArrays
            Shaped view of the arrays.

        See Also
        --------
        :ref:`reshape_data_arrays_example`
            Reshaping arrays from NumPy, imaging and medical imaging libraries.

        Examples
        --------
        Set a 3D NumPy array as point data of an image, indexed along x, y, and z.

        >>> import numpy as np
        >>> import pyvista as pv
        >>> x, y, z = np.meshgrid(
        ...     np.arange(4), np.arange(3), np.arange(2), indexing='ij'
        ... )
        >>> image = pv.ImageData(dimensions=(4, 3, 2))
        >>> image.point_data.reshaped['x'] = x
        >>> image.point_data.reshaped['x'].shape
        (4, 3, 2)

        The stored array is flat.

        >>> image.point_data['x'].shape
        (24,)

        Vectors keep their components on the last axis.

        >>> image.point_data['vectors'] = image.points
        >>> image.point_data.reshaped['vectors'].shape
        (4, 3, 2, 3)

        Cell data takes the cell dimensions.

        >>> image.cell_data['ids'] = range(image.n_cells)
        >>> image.cell_data.reshaped['ids'].shape
        (3, 2, 1)

        The reshaped arrays are views, so editing them edits the dataset.

        >>> image.point_data.reshaped['x'][0, 0, 0] = 99
        >>> int(image.point_data['x'][0])
        99

        Use another layout for one access.

        >>> image.point_data.reshaped('zyx')['x'].shape
        (2, 3, 4)

        """
        from ._array_reshaping import ReshapedArrays  # noqa: PLC0415

        return ReshapedArrays(self)

    @property
    def active_scalars(self: Self) -> pyvista_ndarray | None:
        """Return the active scalars.

        .. versionchanged:: 0.32.0
            Can no longer be used to set the active scalars. Either use
            :func:`DataSetAttributes.set_scalars` or if the array
            already exists, assign to
            :attr:`pyvista.DataSetAttributes.active_scalars_name`.

        Returns
        -------
        Optional[pyvista_ndarray]
            Active scalars.

        Examples
        --------
        Associate point data to a simple cube mesh and show that the
        active scalars in the point array are the most recently added
        array.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> mesh = pv.Cube()
        >>> mesh.point_data['data0'] = np.arange(mesh.n_points)
        >>> mesh.point_data.active_scalars
        pyvista_ndarray([0, 1, 2, 3, 4, 5, 6, 7])

        """
        self._raise_field_data_no_scalars_vectors_normals()
        scalars = self.VTKObject.GetScalars()  # Optimization: skip the __getattr__ forwarding
        if scalars is not None:
            dataset, association = self.dataset, self.association
            array = pyvista_ndarray(scalars, dataset=dataset, association=association)
            return self._patch_type(
                array, vtk_arr=scalars, dataset=dataset, association=association
            )
        return None

    @property
    def active_vectors(self: Self) -> pyvista_ndarray | None:
        """Return the active vectors as a ``pyvista_ndarray``.

        .. versionchanged:: 0.32.0
            Can no longer be used to set the active vectors. Either use
            :func:`DataSetAttributes.set_vectors` or if the array
            already exists, assign to
            :attr:`pyvista.DataSetAttributes.active_vectors_name`.

        Returns
        -------
        Optional[pyvista_ndarray]
            Active vectors as a ``pyvista_ndarray``.

        Examples
        --------
        Associate point data to a simple cube mesh and show that the
        active vectors in the point array are the most recently added
        array.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> mesh = pv.Cube()
        >>> vectors = np.random.default_rng().random((mesh.n_points, 3))
        >>> mesh.point_data.set_vectors(vectors, 'my-vectors')
        >>> vectors_out = mesh.point_data.active_vectors
        >>> vectors_out.shape
        (8, 3)

        """
        self._raise_field_data_no_scalars_vectors_normals()
        vectors = self.VTKObject.GetVectors()
        if vectors is not None:
            return pyvista_ndarray(vectors, dataset=self.dataset, association=self.association)
        return None

    @property
    def valid_array_len(self: Self) -> int | None:
        """Return the length data should be when added to the dataset.

        If there are no restrictions, returns ``None``.

        Returns
        -------
        Optional[int]
            Length data should be when added to the dataset.

        Examples
        --------
        Show that valid array lengths match the number of points and
        cells for point and cell arrays, and there is no length limit
        for field data.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.n_points, mesh.n_cells
        (8, 6)
        >>> mesh.point_data.valid_array_len
        8
        >>> mesh.cell_data.valid_array_len
        6
        >>> mesh.field_data.valid_array_len is None
        True

        """
        if self.association == FieldAssociation.POINT:
            return self.dataset.GetNumberOfPoints()
        if self.association == FieldAssociation.CELL:
            return self.dataset.GetNumberOfCells()
        return None

    def get_array(self: Self, key: str | int) -> pyvista_ndarray:
        """Get an array in this object.

        Parameters
        ----------
        key : str | int
            The name or index of the array to return. Arrays are
            ordered within VTK DataSetAttributes, and this feature is
            mirrored here.

        Returns
        -------
        pyvista.pyvista_ndarray
            Returns a :class:`pyvista.pyvista_ndarray`.

        Raises
        ------
        KeyError
            If the key does not exist.

        Notes
        -----
        This is provided since arrays are ordered within VTK and can
        be indexed via an int. When getting an array, you can just
        use the key of the array with the ``[]`` operator with the
        name of the array.

        Examples
        --------
        Store data with point association in a DataSet.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.clear_data()
        >>> mesh.point_data['my_data'] = range(mesh.n_points)

        Access using an index.

        >>> mesh.point_data.get_array(0)
        pyvista_ndarray([0, 1, 2, 3, 4, 5, 6, 7])

        Access using a key.

        >>> mesh.point_data.get_array('my_data')
        pyvista_ndarray([0, 1, 2, 3, 4, 5, 6, 7])

        """
        if not isinstance(key, str):  # the bounds check only applies to an integer index
            self._raise_index_out_of_bounds(index=key)
        # Optimization: call the VTK object directly rather than through __getattr__ forwarding
        vtk_arr = self.VTKObject.GetAbstractArray(key)
        if vtk_arr is None:
            msg = f'{key}'
            raise KeyError(msg)
        dataset, association = self.dataset, self.association
        narray = pyvista_ndarray(vtk_arr, dataset=dataset, association=association)
        return self._patch_type(narray, vtk_arr=vtk_arr, dataset=dataset, association=association)

    def _patch_type(
        self: Self,
        narray: pyvista_ndarray,
        *,
        vtk_arr: _vtk.vtkAbstractArray,
        dataset: DataSet | _vtk.vtkDataSet,
        association: FieldAssociation,
    ) -> pyvista_ndarray:
        """Return the array viewed as ``bool`` or ``complex``."""
        name = vtk_arr.GetName()
        association_name = association.name
        # A filter output inherits the input's names, so the array may no longer hold bytes
        bitarray_names = dataset._association_bitarray_names[association_name]  # type: ignore[union-attr, ty:missing-attribute]
        if name in bitarray_names and narray.dtype == np.uint8:
            return narray.view(np.bool_)  # type: ignore[return-value, ty:invalid-explicit-return]
        if name in dataset._association_complex_names[association_name]:  # type: ignore[union-attr, ty:missing-attribute]
            if narray.dtype == np.float32:
                narray = narray.view(np.complex64)  # type: ignore[assignment, ty:invalid-assignment]
            if narray.dtype == np.float64:
                narray = narray.view(np.complex128)  # type: ignore[assignment, ty:invalid-assignment]
            # remove singleton dimensions to match the behavior of the rest of 1D VTK arrays
            return narray.squeeze()
        return narray

    def set_array(self: Self, data: _AnyArrayLike, name: str, *, deep_copy: bool = False) -> None:
        """Add an array to this object.

        Use this method when adding arrays to the DataSet. If
        needed, these arrays can later be assigned to become the
        active scalars, vectors, normals, or texture coordinates with:

        * :attr:`active_scalars_name`
        * :attr:`active_vectors_name`
        * :attr:`active_normals_name`
        * :attr:`active_texture_coordinates_name`

        .. deprecated:: 0.50
            Setting a scalar is deprecated. Broadcast the value with
            :func:`numpy.full` to set point or cell data, or use
            :attr:`~pyvista.DataObject.user_dict` to store scalar metadata.

        Parameters
        ----------
        data : numpy.ndarray | sequence
            Array of data.

        name : str
            Name to assign to the data. If this name already exists,
            it will be overwritten.

        deep_copy : bool, optional
            When ``True`` makes a full copy of the array.

        Notes
        -----
        You can simply use the ``[]`` operator to add an array to the
        dataset. Note that this will automatically become the active
        scalars.

        Examples
        --------
        Add a point array to a mesh.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> data = range(mesh.n_points)
        >>> mesh.point_data.set_array(data, 'my-data')
        >>> mesh.point_data['my-data']
        pyvista_ndarray([0, 1, 2, 3, 4, 5, 6, 7])

        Add a cell array to a mesh.

        >>> cell_data = range(mesh.n_cells)
        >>> mesh.cell_data.set_array(cell_data, 'my-data')
        >>> mesh.cell_data['my-data']
        pyvista_ndarray([0, 1, 2, 3, 4, 5])

        Add field data to a mesh.

        >>> field_data = range(3)
        >>> mesh.field_data.set_array(field_data, 'my-data')
        >>> mesh.field_data['my-data']
        pyvista_ndarray([0, 1, 2])

        """
        if not isinstance(name, str):
            msg = '`name` must be a string'  # type: ignore[unreachable]
            raise TypeError(msg)

        vtk_arr = self._prepare_array(data=data, name=name, deep_copy=deep_copy)
        self.VTKObject.AddArray(vtk_arr)
        self.VTKObject.Modified()

    def set_scalars(
        self: Self,
        scalars: _AnyArrayLike,
        name: str = 'scalars',
        *,
        deep_copy: bool = False,
    ) -> None:
        """Set the active scalars of the dataset with an array.

        In VTK and PyVista, scalars are a quantity that has no
        direction. This can include data with multiple components
        (such as RGBA values) or just one component (such as
        temperature data).

        See :func:`DataSetAttributes.set_vectors` when adding arrays
        that contain magnitude and direction.

        Parameters
        ----------
        scalars : numpy.ndarray | sequence
            Array of data.

        name : str, default: 'scalars'
            Name to assign the scalars.

        deep_copy : bool, default: False
            When ``True`` makes a full copy of the array.

        Notes
        -----
        When adding directional data (such as velocity vectors), use
        :func:`DataSetAttributes.set_vectors`.

        Complex arrays will be represented internally as a 2 component float64
        array. This is due to limitations of VTK's native datatypes.

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.clear_data()
        >>> scalars = range(mesh.n_points)
        >>> mesh.point_data.set_scalars(scalars, 'my-scalars')
        >>> mesh.point_data
        pyvista DataSetAttributes
        Association     : POINT
        Active Scalars  : my-scalars
        Active Vectors  : None
        Active Texture  : None
        Active Normals  : None
        Contains arrays :
            my-scalars              int64      (8,)                 SCALARS

        """
        vtk_arr = self._prepare_array(data=scalars, name=name, deep_copy=deep_copy)
        self.VTKObject.SetScalars(vtk_arr)
        self.VTKObject.Modified()

    def set_vectors(
        self: Self,
        vectors: MatrixLikeFloat,
        name: str,
        *,
        deep_copy: bool = False,
    ) -> None:
        """Set the active vectors of this data attribute.

        Vectors are a quantity that has magnitude and direction, such
        as normal vectors or a velocity field.

        The vectors data must contain three components per cell or point. Use
        :func:`DataSetAttributes.set_scalars` when adding non-directional data.

        Parameters
        ----------
        vectors : MatrixLikeFloat
            Data shaped ``(n, 3)`` where n matches the number of points or cells.

        name : str
            Name of the vectors.

        deep_copy : bool, default: False
            When ``True`` makes a full copy of the array. When ``False``, the
            data references the original array without copying it.

        Notes
        -----
        PyVista and VTK treats vectors and scalars differently when performing
        operations. Vector data, unlike scalar data, is rotated along with the
        geometry when the DataSet is passed through a transformation filter.

        When adding non-directional data (such temperature values or
        multi-component scalars like RGBA values), you can also use
        :func:`DataSetAttributes.set_scalars`.

        Examples
        --------
        Add random vectors to a mesh as point data.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> mesh = pv.Cube()
        >>> mesh.clear_data()
        >>> vectors = np.random.default_rng().random((mesh.n_points, 3))
        >>> mesh.point_data.set_vectors(vectors, 'my-vectors')
        >>> mesh.point_data
        pyvista DataSetAttributes
        Association     : POINT
        Active Scalars  : None
        Active Vectors  : my-vectors
        Active Texture  : None
        Active Normals  : None
        Contains arrays :
            my-vectors              float64    (8, 3)               VECTORS

        """
        # prepare the array and add an attribute so that we can track this as a vector
        vtk_arr = self._prepare_array(data=vectors, name=name, deep_copy=deep_copy)

        n_comp = vtk_arr.GetNumberOfComponents()
        if n_comp != 3:
            msg = f'Vector array should contain 3 components, got {n_comp}'
            raise ValueError(msg)

        # check if there are current vectors, if so, we need to keep
        # this array around since setting active vectors will remove
        # this array.
        current_vectors = self.GetVectors()

        # now we can set the active vectors and add back in the old vectors as an array
        self.VTKObject.SetVectors(vtk_arr)
        if current_vectors is not None:
            self.VTKObject.AddArray(current_vectors)

        self.VTKObject.Modified()

    def _prepare_array(
        self: Self,
        *,
        data: _AnyArrayLike,
        name: str,
        deep_copy: bool,
    ) -> _vtk.vtkAbstractArray:  # numpydoc ignore=PR01,RT01
        """Prepare an array to be added to this dataset.

        Notes
        -----
        This method also adds metadata necessary for VTK to support non-VTK
        compatible datatypes like ``numpy.complex128`` or ``numpy.bool_`` to
        the underlying dataset.

        """
        if data is None:
            msg = '``data`` cannot be None.'  # type: ignore[unreachable]
            raise TypeError(msg)

        # convert to numpy type if necessary
        data = np.asanyarray(data)

        association = self.association
        dataset = self.dataset
        if association is FieldAssociation.POINT:
            array_len = dataset.GetNumberOfPoints()
        elif association is FieldAssociation.CELL:
            array_len = dataset.GetNumberOfCells()
        else:
            array_len = 1 if data.ndim == 0 else data.shape[0]

        if data.ndim == 0:
            _warn_scalar_array(name, association)
            data = np.full(array_len, data)
        if data.shape[0] != array_len:
            msg = (
                f"Invalid array shape. Array '{name}' has length ({data.shape[0]}) "
                f'but a length of ({array_len}) was expected.'
            )
            raise ValueError(msg)
        if data.ndim > 1 and 0 in data.shape[1:]:
            msg = (
                f'Invalid array shape. Arrays with zero components are not allowed. '
                f"Array '{name}' cannot have shape {data.shape}."
            )
            raise ValueError(msg)
        # attempt to reuse the existing pointer to underlying VTK data
        if isinstance(data, pyvista_ndarray):
            # pyvista_ndarray already contains the reference to the vtk object
            # pyvista needs to use the copy of this object rather than wrapping
            # the array (which leaves a C++ pointer uncollected.
            if data.VTKObject is not None:
                # VTK doesn't support strides, therefore we can't directly
                # point to the underlying object
                if data.flags.c_contiguous:
                    # no reason to return a shallow copy if the array and name
                    # are identical, just return the underlying array name
                    if not deep_copy and data.VTKObject.GetName() == name:
                        return data.VTKObject

                    vtk_arr = copy_vtk_array(data.VTKObject, deep=deep_copy)
                    if isinstance(name, str):
                        vtk_arr.SetName(name)
                    return vtk_arr

        # reset data association (look the name sets up once, they are reused below)
        bitarray_names = dataset._association_bitarray_names[association.name]  # type: ignore[union-attr, ty:missing-attribute]
        complex_names = dataset._association_complex_names[association.name]  # type: ignore[union-attr, ty:missing-attribute]
        bitarray_names.discard(name)
        complex_names.discard(name)

        kind = data.dtype.kind
        if kind == 'b':  # np.bool_
            bitarray_names.add(name)
            data = data.view(np.uint8)
        elif kind == 'c':  # np.complexfloating
            if data.dtype not in (np.complex64, np.complex128):
                msg = (
                    'Only numpy.complex64 or numpy.complex128 is supported when '
                    'setting dataset attributes'
                )
                raise ValueError(msg)

            if data.ndim != 1:
                if data.shape[1] != 1:
                    msg = 'Complex data must be single dimensional.'
                    raise ValueError(msg)
            complex_names.add(name)

            # complex data is stored internally as a contiguous 2 component
            # float arrays
            if data.dtype == np.complex64:
                data = data.view(np.float32).reshape(-1, 2)
            else:
                data = data.view(np.float64).reshape(-1, 2)

        shape = data.shape
        if data.ndim == 3:
            # Array of matrices. We need to make sure the order in
            # memory is right.  If row major (C/C++),
            # transpose. VTK wants column major (Fortran order). The deep
            # copy later will make sure that the array is contiguous.
            # If column order but not contiguous, transpose so that the
            # deep copy below does not happen.
            size = data.dtype.itemsize
            if (data.strides[1] / size == 3 and data.strides[2] / size == 1) or (
                data.strides[1] / size == 1
                and data.strides[2] / size == 3
                and not data.flags.contiguous
            ):
                data = data.transpose(0, 2, 1)

        # If array is not contiguous, make a deep copy that is contiguous
        if not data.flags.contiguous:
            data = np.ascontiguousarray(data)

        # Flatten array of matrices to array of vectors
        if len(shape) == 3:
            data = data.reshape(shape[0], shape[1] * shape[2])

        # Swap bytes from big to little endian.
        if data.dtype.byteorder == '>':
            data = data.byteswap(inplace=True)

        # this handles the case when an input array is directly added to the
        # output. We want to make sure that the array added to the output is not
        # referring to the input dataset.
        copy = data.view(np.ndarray)

        return convert_array(copy, name, deep=deep_copy)

    def remove(self: Self, key: str) -> None:
        """Remove an array.

        Parameters
        ----------
        key : str
            The name of the array to remove.

        Notes
        -----
        You can also use the ``del`` statement.

        Examples
        --------
        Add a point data array to a DataSet and then remove it.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.point_data['my_data'] = range(mesh.n_points)
        >>> mesh.point_data.remove('my_data')

        Show that the array no longer exists in ``point_data``.

        >>> 'my_data' in mesh.point_data
        False

        """
        if not isinstance(key, str):
            msg = 'Only strings are valid keys for DataSetAttributes.'  # type: ignore[unreachable]
            raise TypeError(msg)

        if key not in self:
            msg = f'{key} not present.'
            raise KeyError(msg)

        with contextlib.suppress(KeyError):
            self.dataset._association_bitarray_names[self.association.name].remove(key)  # type: ignore[union-attr, ty:missing-attribute]
        self.VTKObject.RemoveArray(key)
        self.VTKObject.Modified()

    def pop(
        self: Self, key: str, default: pyvista_ndarray | _T = _SENTINEL
    ) -> pyvista_ndarray | _T:
        """Remove an array and return it.

        Parameters
        ----------
        key : str
            The name of the array to remove and return.

        default : Any, optional
            If default is not given and key is not in the dictionary,
            a KeyError is raised.

        Returns
        -------
        pyvista_ndarray
            Requested array.

        Examples
        --------
        Add a point data array to a DataSet and then remove it.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.point_data['my_data'] = range(mesh.n_points)
        >>> mesh.point_data.pop('my_data')
        pyvista_ndarray([0, 1, 2, 3, 4, 5, 6, 7])

        Show that the array no longer exists in ``point_data``.

        >>> 'my_data' in mesh.point_data
        False

        """
        if not isinstance(key, str):
            msg = 'Only strings are valid keys for DataSetAttributes.'  # type: ignore[unreachable]
            raise TypeError(msg)

        if key not in self:
            if default is _SENTINEL:
                msg = f'{key} not present.'
                raise KeyError(msg)
            return default

        narray = self.get_array(key)

        self.remove(key)
        return narray

    def items(self: Self) -> list[tuple[str, pyvista_ndarray]]:
        """Return a list of (array name, array value) tuples.

        Returns
        -------
        list
            List of keys and values.

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.clear_data()
        >>> mesh.cell_data['data0'] = [0] * mesh.n_cells
        >>> mesh.cell_data['data1'] = range(mesh.n_cells)
        >>> mesh.cell_data.items()  # doctest: +NORMALIZE_WHITESPACE
        [('data0', pyvista_ndarray([0, 0, 0, 0, 0, 0])),
         ('data1', pyvista_ndarray([0, 1, 2, 3, 4, 5]))]

        """
        return list(zip(self.keys(), self.values(), strict=True))

    def keys(self: Self) -> list[str]:
        """Return the names of the arrays as a list.

        Returns
        -------
        list
            List of keys.

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> mesh.clear_data()
        >>> mesh.point_data['data0'] = [0] * mesh.n_points
        >>> mesh.point_data['data1'] = range(mesh.n_points)
        >>> mesh.point_data.keys()
        ['data0', 'data1']

        """
        return _array_names(self.VTKObject)

    def values(self: Self) -> list[pyvista_ndarray]:
        """Return the arrays as a list.

        Returns
        -------
        list
            List of arrays.

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.clear_data()
        >>> mesh.cell_data['data0'] = [0] * mesh.n_cells
        >>> mesh.cell_data['data1'] = range(mesh.n_cells)
        >>> mesh.cell_data.values()
        [pyvista_ndarray([0, 0, 0, 0, 0, 0]), pyvista_ndarray([0, 1, 2, 3, 4, 5])]

        """
        # Optimization: lookup by index instead of by name for O(1) instead of O(N) performance
        return [self.get_array(i) for i in range(self.VTKObject.GetNumberOfArrays())]

    def _iter_flat_columns(self: Self) -> Iterator[tuple[str, NDArray[Any]]]:
        """Yield ``(column_name, 1d_ndarray)`` pairs with multi-component arrays expanded.

        Shared helper for :meth:`to_arrow`, :meth:`to_pandas`, and
        :meth:`__arrow_c_stream__`. Raises :class:`ValueError` when the
        attribute set isn't row-aligned (field data), when any array's
        leading dimension doesn't match :attr:`valid_array_len`, or when
        expanding multi-component arrays would produce duplicate column
        names.
        """
        n_rows = self.valid_array_len
        if n_rows is None:
            msg = (
                'Cannot build a tabular view of field data: field arrays may have '
                'differing lengths and are not row-aligned. Use point_data or cell_data.'
            )
            raise ValueError(msg)
        seen: set[str] = set()

        def _emit(col_name: str, values: NDArray[Any]) -> tuple[str, NDArray[Any]]:
            if col_name in seen:
                msg = (
                    f'Column name collision on {col_name!r}: multiple arrays would map '
                    f'to the same column after multi-component expansion. Rename or '
                    f'drop an array to proceed.'
                )
                raise ValueError(msg)
            seen.add(col_name)
            return col_name, values

        for name, array in self.items():
            arr = np.asarray(array)
            if arr.shape[0] != n_rows:
                msg = (
                    f'Array {name!r} has leading dimension {arr.shape[0]}, '
                    f'expected {n_rows}; cannot build a tabular view.'
                )
                raise ValueError(msg)
            if arr.ndim == 1:
                yield _emit(name, arr)
            else:
                flat = arr.reshape(n_rows, -1)
                for i in range(flat.shape[1]):
                    yield _emit(f'{name}_{i}', flat[:, i])

    def to_arrow(self: Self) -> pyarrow.Table:
        """Return this attribute set as a :class:`pyarrow.Table`.

        Each array becomes a column. Multi-component arrays (for example, a
        ``(N, 3)`` vector field) are expanded to one column per component,
        named ``{array_name}_{i}``. Only ``point_data`` and ``cell_data``
        can be converted. ``field_data`` raises :class:`ValueError`
        because its arrays may have differing lengths.

        Requires :mod:`pyarrow`.

        Returns
        -------
        pyarrow.Table
            Table with one column per (expanded) array and
            :attr:`valid_array_len` rows.

        Notes
        -----
        Memory sharing with the underlying VTK buffers is mixed:

        - 1D contiguous numeric columns (scalar arrays) wrap the VTK
          buffer zero-copy. The Arrow column and the VTK array point at
          the same memory.
        - Expanded multi-component columns (``{name}_{i}``) come from
          strided slices and are copied into contiguous buffers.
        - Booleans, complex numbers, and strings go through pyvista's
          existing VTK conversion and are copied.

        Arrow buffers are immutable by contract, so consumers cannot
        mutate VTK memory through the returned table.

        Examples
        --------
        >>> import pyarrow
        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.clear_data()
        >>> mesh.point_data['scalars'] = range(mesh.n_points)
        >>> table = mesh.point_data.to_arrow()
        >>> table.num_rows
        8

        """
        try:
            import pyarrow as pa  # type: ignore[ty:import-not-found]  # noqa: PLC0415
        except ImportError:  # pragma: no cover
            msg = 'Install ``pyarrow`` to use this feature.'
            raise ImportError(msg) from None
        names: list[str] = []
        arrays: list[pa.Array] = []
        for name, col in self._iter_flat_columns():
            names.append(name)
            arrays.append(pa.array(col))
        return pa.table(arrays, names=names)

    def to_pandas(self: Self) -> pandas.DataFrame:
        """Return this attribute set as a :class:`pandas.DataFrame`.

        Each array becomes a column. Multi-component arrays are expanded
        to one column per component, named ``{array_name}_{i}``. Only
        ``point_data`` and ``cell_data`` can be converted.
        ``field_data`` raises :class:`ValueError`.

        Requires :mod:`pandas`.

        Returns
        -------
        pandas.DataFrame
            DataFrame with one column per (expanded) array and
            :attr:`valid_array_len` rows.

        Notes
        -----
        Pandas consolidates the dict of columns into internal blocks
        during construction, which copies the data. The returned
        DataFrame is effectively a snapshot and does not share memory
        with VTK. Callers that need zero-copy access should use
        :meth:`to_arrow` instead.

        Examples
        --------
        >>> import pandas
        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.clear_data()
        >>> mesh.point_data['scalars'] = range(mesh.n_points)
        >>> df = mesh.point_data.to_pandas()
        >>> list(df.columns)
        ['scalars']

        """
        try:
            import pandas as pd  # type: ignore[ty:import-not-found]  # noqa: PLC0415
        except ImportError:  # pragma: no cover
            msg = 'Install ``pandas`` to use this feature.'
            raise ImportError(msg) from None
        return pd.DataFrame(dict(self._iter_flat_columns()))

    def __arrow_c_stream__(self: Self, requested_schema: object | None = None) -> object:
        """Export via the Arrow PyCapsule interface.

        Implements `the Arrow PyCapsule interface
        <https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html>`_
        so pandas, polars, DuckDB, ibis, narwhals, and other Arrow-aware
        consumers can ingest ``point_data`` / ``cell_data`` directly.

        Delegates to :meth:`to_arrow`, so the same memory-sharing rules
        apply: scalar 1D columns are zero-copy, multi-component expanded
        columns are copied.

        Requires :mod:`pyarrow`.
        """
        return self.to_arrow().__arrow_c_stream__(requested_schema)

    def clear(self: Self) -> None:
        """Remove all arrays in this object.

        Examples
        --------
        Add an array to ``point_data`` to a DataSet and then clear the
        ``point_data``.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.clear_data()
        >>> mesh.point_data['my_data'] = range(mesh.n_points)
        >>> len(mesh.point_data)
        1
        >>> mesh.point_data.clear()
        >>> len(mesh.point_data)
        0

        """
        for array_name in self.keys():
            self.remove(key=array_name)

    def update(
        self: Self,
        array_dict: Mapping[str, _AnyArrayLike] | DataSetAttributes,
        *,
        copy: bool = True,
    ) -> None:
        """Update arrays in this object from another dictionary or dataset attributes.

        For each key, value given, add the pair. If it already exists, replace
        it with the new array. These arrays will be copied.

        Parameters
        ----------
        array_dict : dict, DataSetAttributes
            A mapping of ``(array name, array)`` pairs or a
            :class:`pyvista.DataSetAttributes`.

        copy : bool, default: True
            If ``True``, arrays from ``array_dict`` are copied to this object.

        Examples
        --------
        Add two arrays to ``point_data`` using ``update``.

        >>> import numpy as np
        >>> from pyvista import examples
        >>> mesh = examples.load_uniform()
        >>> n = len(mesh.point_data)
        >>> arrays = {
        ...     'foo': np.arange(mesh.n_points),
        ...     'rand': np.random.default_rng().random(mesh.n_points),
        ... }
        >>> mesh.point_data.update(arrays)
        >>> mesh.point_data
        pyvista DataSetAttributes
        Association     : POINT
        Active Scalars  : Spatial Point Data
        Active Vectors  : None
        Active Texture  : None
        Active Normals  : None
        Contains arrays :
            Spatial Point Data      float64    (1000,)              SCALARS
            foo                     int64      (1000,)
            rand                    float64    (1000,)

        """
        for name, array in array_dict.items():
            self._update_array(name=name, array=array, copy=copy)

    def _update_array(
        self: Self,
        *,
        name: str,
        array: _AnyArrayLike,
        copy: bool,
    ) -> None:
        if copy:
            self[name] = array.copy() if isinstance(array, np.ndarray) else copylib.copy(array)
        else:
            self[name] = array

    def _raise_index_out_of_bounds(self: Self, index: Any) -> None:
        """Raise a KeyError if array index is out of bounds."""
        if isinstance(index, int):
            max_index = self.VTKObject.GetNumberOfArrays()
            if not 0 <= index < max_index:
                msg = f'Array index ({index}) out of range [0, {max_index - 1}]'
                raise KeyError(msg)

    def _raise_field_data_no_scalars_vectors_normals(self: Self) -> None:
        """Raise a ``TypeError`` if FieldData."""
        if self.association == FieldAssociation.NONE:
            msg = 'FieldData does not have active scalars or vectors or normals.'
            raise TypeError(msg)

    @property
    def active_scalars_name(self: Self) -> str | None:
        """Return name of the active scalars.

        Returns
        -------
        Optional[str]
            Name of the active scalars.

        Examples
        --------
        Add two arrays to the mesh point data. Note how the first array becomes
        the active scalars since the ``mesh`` contained no scalars.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> mesh.point_data['my_data'] = range(mesh.n_points)
        >>> mesh.point_data['my_other_data'] = range(mesh.n_points)
        >>> mesh.point_data.active_scalars_name
        'my_data'

        Set the name of the active scalars.

        >>> mesh.point_data.active_scalars_name = 'my_other_data'
        >>> mesh.point_data.active_scalars_name
        'my_other_data'

        """
        return _active_scalars_name(self.VTKObject)

    @active_scalars_name.setter
    def active_scalars_name(self: Self, name: str | None) -> None:
        """Set name of the active scalars.

        Parameters
        ----------
        name : str
            Name of the active scalars.

        """
        # permit setting no active scalars
        if name is None:
            self.VTKObject.SetActiveScalars(None)
            return
        self._raise_field_data_no_scalars_vectors_normals()
        # Optimization: check the VTK array class rather than wrapping the array for its dtype
        vtk_arr = self.VTKObject.GetAbstractArray(name)
        # only vtkDataArray subclasses can be set as active attributes
        if isinstance(vtk_arr, _vtk.vtkDataArray):
            self.VTKObject.SetActiveScalars(name)
        elif not isinstance(vtk_arr, _vtk.vtkStringArray):
            # raises KeyError for missing keys and TypeError for unsupported arrays
            self.get_array(name)

    @property
    def _active_normals_name(self: Self) -> str | None:
        """Return name of the active normals.

        Returns
        -------
        Optional[str]
            Name of the active normals.

        Examples
        --------
        Create a mesh add a new point array with normals.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> mesh = pv.Sphere()
        >>> normals = np.random.default_rng().random((mesh.n_points, 3))
        >>> mesh.point_data['my-normals'] = normals

        Set the active normals.

        >>> mesh.point_data._active_normals_name = 'my-normals'
        >>> mesh.point_data._active_normals_name
        'my-normals'

        """
        normals = self.VTKObject.GetNormals()
        return None if normals is None else str(normals.GetName())

    @_active_normals_name.setter
    def _active_normals_name(self: Self, name: str | None) -> None:
        """Set name of the active normals.

        Parameters
        ----------
        name : str
            Name of the active normals.

        """
        # permit setting no active
        if name is None:
            self.SetActiveNormals(None)
            return
        self._raise_field_data_no_scalars_vectors_normals()
        if name not in self:
            msg = f'DataSetAttribute does not contain "{name}"'
            raise KeyError(msg)
        # verify that the array has the correct number of components
        n_comp = self.GetArray(name).GetNumberOfComponents()
        if n_comp != 3:
            msg = f'{name} needs 3 components, has ({n_comp})'
            raise ValueError(msg)
        self.SetActiveNormals(name)

    @property
    def active_vectors_name(self: Self) -> str | None:
        """Return name of the active vectors.

        Returns
        -------
        Optional[str]
            Name of the active vectors.

        Examples
        --------
        >>> import pyvista as pv
        >>> import numpy as np
        >>> mesh = pv.Sphere()
        >>> mesh.point_data.set_vectors(
        ...     np.random.default_rng().random((mesh.n_points, 3)),
        ...     'my-vectors',
        ... )
        >>> mesh.point_data.active_vectors_name
        'my-vectors'

        """
        return _active_vectors_name(self.VTKObject)

    @active_vectors_name.setter
    def active_vectors_name(self: Self, name: str | None) -> None:
        """Set name of the active vectors.

        Parameters
        ----------
        name : str
            Name of the active vectors.

        """
        # permit setting no active
        if name is None:
            self.SetActiveVectors(None)
            return
        self._raise_field_data_no_scalars_vectors_normals()
        if name not in self:
            msg = f'DataSetAttribute does not contain "{name}"'
            raise KeyError(msg)
        # verify that the array has the correct number of components
        n_comp = self.GetArray(name).GetNumberOfComponents()
        if n_comp != 3:
            msg = f'{name} needs 3 components, has ({n_comp})'
            raise ValueError(msg)
        self.SetActiveVectors(name)

    def __eq__(self: Self, other: object) -> bool:
        """Test dict-like equivalency."""

        def array_equal_nan(array1: NDArray[Any], array2: NDArray[Any]) -> bool:
            # Check with `equal_nan=True` but only for floats since this fails for strings
            # See numpy/numpy#16377
            return (
                np.issubdtype(np.asanyarray(array1).dtype, np.floating)
                and np.issubdtype(np.asanyarray(array2).dtype, np.floating)
                and np.array_equal(array1, array2, equal_nan=True)
            )

        # here we check if other is the same class or a subclass of self.
        if not isinstance(other, type(self)):
            return False

        if set(self.keys()) != set(other.keys()):
            return False

        # verify the value of the arrays
        for key, value in other.items():
            if not np.array_equal(value, self[key]) and not array_equal_nan(value, self[key]):
                return False

        # check the name of the active attributes
        if self.association != FieldAssociation.NONE:
            for name in ['scalars', 'vectors', 'texture_coordinates', 'normals']:
                attr = f'active_{name}_name'
                if getattr(other, attr) != getattr(self, attr):
                    return False

        return True

    __hash__ = None  # type: ignore[assignment]  # https://github.com/pyvista/pyvista/pull/7671

    @property
    def active_normals(self: Self) -> pyvista_ndarray | None:
        """Return the normals.

        Returns
        -------
        pyvista_ndarray | None
            Normals of this dataset attribute. ``None`` if no normals have been
            set.

        Notes
        -----
        Field data will have no normals.

        Examples
        --------
        First, compute cell normals.

        >>> import pyvista as pv
        >>> mesh = pv.Plane(i_resolution=1, j_resolution=1)
        >>> mesh.point_data
        pyvista DataSetAttributes
        Association     : POINT
        Active Scalars  : None
        Active Vectors  : None
        Active Texture  : TextureCoordinates
        Active Normals  : Normals
        Contains arrays :
            TextureCoordinates      float32    (4, 2)               TCOORDS
            Normals                 float32    (4, 3)               NORMALS

        >>> mesh.point_data.active_normals
        pyvista_ndarray([[0., 0., 1.],
                         [0., 0., 1.],
                         [0., 0., 1.],
                         [0., 0., 1.]], dtype=float32)

        Assign normals to the cell arrays. An array will be added
        named ``"Normals"``.

        >>> mesh.cell_data.active_normals = [[0.0, 0.0, 1.0]]
        >>> mesh.cell_data
        pyvista DataSetAttributes
        Association     : CELL
        Active Scalars  : None
        Active Vectors  : None
        Active Texture  : None
        Active Normals  : Normals
        Contains arrays :
            Normals                 float64    (1, 3)               NORMALS

        """
        self._raise_no_normals()
        vtk_normals = self.VTKObject.GetNormals()
        if vtk_normals is not None:
            return pyvista_ndarray(vtk_normals, dataset=self.dataset, association=self.association)
        return None

    @active_normals.setter
    def active_normals(self: Self, normals: MatrixLikeFloat) -> None:
        """Set the normals.

        Parameters
        ----------
        normals : MatrixLikeFloat
            Normals of this dataset attribute.

        """
        self._raise_no_normals()
        normals = np.asarray(normals)
        if normals.ndim != 2:
            msg = 'Normals must be a 2-dimensional array'
            raise ValueError(msg)
        valid_length = self.valid_array_len
        if normals.shape[0] != valid_length:
            msg = (
                f'Number of normals ({normals.shape[0]}) must match '
                f'number of points ({valid_length})'
            )
            raise ValueError(msg)
        if normals.shape[1] != 3:
            msg = f'Normals must have exactly 3 components, not ({normals.shape[1]})'
            raise ValueError(msg)

        vtkarr = _vtk.numpyTovtkDataArray(normals, name='Normals')
        self.SetNormals(vtkarr)
        self.Modified()

    @property
    def active_normals_name(self: Self) -> str | None:
        """Return the name of the normals array.

        Returns
        -------
        str | None
            Name of the active normals array.

        Examples
        --------
        First, compute cell normals.

        >>> import pyvista as pv
        >>> mesh = pv.Plane(i_resolution=1, j_resolution=1)
        >>> mesh_w_normals = mesh.compute_normals()
        >>> mesh_w_normals.point_data.active_normals_name
        'Normals'

        """
        self._raise_no_normals()
        normals = self.VTKObject.GetNormals()
        return None if normals is None else str(normals.GetName())

    @active_normals_name.setter
    def active_normals_name(self: Self, name: str | None) -> None:
        """Set the name of the normals array.

        Parameters
        ----------
        name : str
            Name of the active normals array.

        """
        # permit setting no active
        if name is None:
            self.SetActiveNormals(None)
            return
        self._raise_no_normals()
        self.SetActiveNormals(name)

    def _raise_no_normals(self: Self) -> None:
        """Raise AttributeError when attempting access normals for field data."""
        if self.association == FieldAssociation.NONE:
            msg = 'FieldData does not have active normals.'
            raise AttributeError(msg)

    def _raise_no_texture_coordinates(self: Self) -> None:
        """Raise AttributeError when attempting access ``texture_coordinates`` for field data."""
        if self.association == FieldAssociation.NONE:
            msg = 'FieldData does not have active texture coordinates.'
            raise AttributeError(msg)

    @property
    def active_texture_coordinates(self: Self) -> pyvista_ndarray | None:
        """Return the active texture coordinates array.

        Returns
        -------
        pyvista.pyvista_ndarray | None
            Array of the active texture coordinates.

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.point_data.active_texture_coordinates
        pyvista_ndarray([[-0.,  0.],
                         [ 0.,  0.],
                         [ 0.,  1.],
                         [-0.,  1.],
                         [-1.,  0.],
                         [-1.,  1.],
                         [ 1.,  1.],
                         [ 1.,  0.]], dtype=float32)

        """
        self._raise_no_texture_coordinates()
        texture_coordinates = self.VTKObject.GetTCoords()
        if texture_coordinates is not None:
            return pyvista_ndarray(
                texture_coordinates,
                dataset=self.dataset,
                association=self.association,
            )
        return None

    @active_texture_coordinates.setter
    def active_texture_coordinates(
        self: Self,
        texture_coordinates: NDArray[np.floating],
    ) -> None:
        """Set the active texture coordinates array.

        Parameters
        ----------
        texture_coordinates : np.ndarray
            Array of the active texture coordinates.

        """
        self._raise_no_texture_coordinates()
        if not isinstance(texture_coordinates, np.ndarray):
            msg = 'Texture coordinates must be a numpy array'  # type: ignore[unreachable]
            raise TypeError(msg)
        if texture_coordinates.ndim != 2:
            msg = 'Texture coordinates must be a 2-dimensional array'
            raise ValueError(msg)
        valid_length = self.valid_array_len
        if texture_coordinates.shape[0] != valid_length:
            msg = (
                f'Number of texture coordinates ({texture_coordinates.shape[0]}) '
                f'must match number of points ({valid_length})'
            )
            raise ValueError(msg)
        if texture_coordinates.shape[1] != 2:
            msg = (
                f'Texture coordinates must only have 2 components, '
                f'not ({texture_coordinates.shape[1]})'
            )
            raise ValueError(msg)
        vtkarr = _vtk.numpyTovtkDataArray(texture_coordinates, name='Texture Coordinates')
        self.SetTCoords(vtkarr)
        self.Modified()

    @property
    def active_texture_coordinates_name(self: Self) -> str | None:
        """Return the name of the active texture coordinates array.

        Returns
        -------
        Optional[str]
            Name of the active texture coordinates array.

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.point_data.active_texture_coordinates_name
        'TCoords'

        """
        self._raise_no_texture_coordinates()
        texture_coordinates = self.VTKObject.GetTCoords()
        return None if texture_coordinates is None else str(texture_coordinates.GetName())

    @active_texture_coordinates_name.setter
    def active_texture_coordinates_name(self: Self, name: str | None) -> None:
        """Set the name of the active texture coordinates array.

        Parameters
        ----------
        name : str
            Name of the active texture coordinates array.

        """
        if name is None:
            self.SetActiveTCoords(None)
            return

        self._raise_no_texture_coordinates()
        vtk_arr = self.VTKObject.GetAbstractArray(name)
        # only vtkDataArray subclasses can be set as active attributes
        if isinstance(vtk_arr, _vtk.vtkDataArray):
            self.VTKObject.SetActiveTCoords(name)
        elif not isinstance(vtk_arr, _vtk.vtkStringArray):
            # raises KeyError for missing keys and TypeError for unsupported arrays
            self.get_array(name)
