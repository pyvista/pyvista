"""Wrappers for :vtk:`vtkDataObject`.

The data objects does not have any sort of spatial reference.

"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING
from typing import Never

import numpy as np

from pyvista import _vtk
from pyvista._warn_external import warn_external
from pyvista.core.errors import PyVistaDeprecationWarning

from .dataobject import DataObject
from .datasetattributes import DataSetAttributes
from .formatting_html import _data_array_section
from .formatting_html import build_repr_html
from .utilities.arrays import FieldAssociation
from .utilities.arrays import FieldLiteral
from .utilities.arrays import RowLiteral
from .utilities.arrays import get_array
from .utilities.arrays import row_array

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

    from numpy.typing import NDArray
    import pandas  # type: ignore[ty:import-not-found]
    import pyarrow  # type: ignore[ty:import-not-found]

    from pyvista import pyvista_ndarray
    from pyvista.core._typing_core import MatrixLikeFloat
    from pyvista.core._typing_core import VectorLikeFloat
    from pyvista.core._typing_core import _AnyArrayLike
    from pyvista.core._typing_core import _NumericArray


class Table(DataObject, _vtk.vtkTable):  # type: ignore[ty:incompatible-property-override]
    """Wrapper for the :vtk:`vtkTable` class.

    Create by passing a 2D NumPy array of shape (``n_rows`` by ``n_columns``)
    or from a dictionary containing NumPy arrays.

    Parameters
    ----------
    *args : :vtk:`vtkTable`, numpy.ndarray, dict, pandas.DataFrame, optional
        Data source used to initialize the table.

    deep : bool, default: True
        Deep copy the input when initializing from a :vtk:`vtkTable`.

    **kwargs : dict, optional
        Unused.

        .. deprecated:: 0.49
            These arguments have never had any effect and will be removed.

    Examples
    --------
    >>> import pyvista as pv
    >>> import numpy as np
    >>> arrays = np.random.default_rng().random((100, 3))
    >>> table = pv.Table(arrays)

    """

    def __init__(self, *args, deep: bool = True, **kwargs) -> None:
        """Initialize the table."""
        if kwargs:
            warn_external(
                'Passing unused keyword arguments to `Table` is deprecated and they will '
                'be removed. Remove them from the call.',
                PyVistaDeprecationWarning,
            )
        super().__init__()
        if len(args) == 1:
            if isinstance(args[0], _vtk.vtkTable):
                if deep:
                    self.deep_copy(args[0])
                else:
                    self.shallow_copy(args[0])
            elif isinstance(args[0], (np.ndarray, list)):
                self._from_arrays(args[0])
            elif isinstance(args[0], dict):
                self._from_dict(args[0])
            elif (
                args[0].__class__.__name__ == 'DataFrame'
                and args[0].__class__.__module__.split('.')[0] == 'pandas'
            ):
                self._from_pandas(args[0])
            else:
                msg = f'Table unable to be made from ({type(args[0])})'
                raise TypeError(msg)

    @staticmethod
    def _prepare_arrays(arrays: MatrixLikeFloat | VectorLikeFloat) -> _NumericArray:
        arrays = np.asarray(arrays)
        if arrays.ndim == 1:
            return np.reshape(arrays, (1, -1))
        elif arrays.ndim == 2:
            return arrays.T
        else:
            msg = 'Only 1D or 2D arrays are supported by Tables.'
            raise ValueError(msg)

    def _from_arrays(self, arrays: MatrixLikeFloat | VectorLikeFloat) -> None:
        np_table = self._prepare_arrays(arrays)
        for i, array in enumerate(np_table):
            self.row_arrays[f'Array {i}'] = array

    def _from_dict(self, array_dict: Mapping[str, object]) -> None:
        arrays: dict[str, NDArray[Any]] = {}
        for name, array in array_dict.items():
            if not (isinstance(array, np.ndarray) and array.ndim < 3):
                msg = 'Dictionary must contain only NumPy arrays with maximum of 2D.'
                raise ValueError(msg)
            arrays[name] = array
        for name, array in arrays.items():
            self.row_arrays[name] = array

    def _from_pandas(self, data_frame: pandas.DataFrame) -> None:
        for name in data_frame.keys():
            self.row_arrays[name] = data_frame[name].values

    @property
    def n_rows(self) -> int:
        """Return the number of rows.

        Returns
        -------
        int
            The number of rows.

        """
        return self.GetNumberOfRows()

    @n_rows.setter
    def n_rows(self, n: int) -> None:
        """Set the number of rows.

        Parameters
        ----------
        n : int
            The number of rows.

        """
        self.SetNumberOfRows(n)

    @property
    def n_columns(self) -> int:
        """Return the number of columns.

        Returns
        -------
        int
            The number of columns.

        """
        return self.GetNumberOfColumns()

    @property
    def n_arrays(self) -> int:
        """Return the number of columns.

        Alias for: ``n_columns``.

        Returns
        -------
        int
            The number of columns.

        """
        return self.n_columns

    def _row_array(self, name: str | int) -> pyvista_ndarray:
        """Return row scalars of a VTK object.

        Parameters
        ----------
        name : str | int
            Name or index of the row scalars to retrieve.

        Returns
        -------
        pyvista.pyvista_ndarray
            NumPy array of the row.

        """
        return self.row_arrays.get_array(name)

    @property
    def row_arrays(self) -> DataSetAttributes:
        """Return the all row arrays.

        Returns
        -------
        pyvista.DataSetAttributes
            The all row arrays.

        """
        return DataSetAttributes(
            vtkobject=self.GetRowData(),
            dataset=self,  # type: ignore[mypy:arg-type, ty:invalid-argument-type]
            association=FieldAssociation.ROW,
        )

    def keys(self) -> list[str]:
        """Return the table keys.

        Returns
        -------
        list
            List of the array names of this table.

        """
        return self.row_arrays.keys()

    def items(self) -> list[tuple[str, pyvista_ndarray]]:
        """Return the table items.

        Returns
        -------
        list
            List containing tuples pairs of the name and array of the table arrays.

        """
        return self.row_arrays.items()

    def values(self) -> list[pyvista_ndarray]:
        """Return the table values.

        Returns
        -------
        list
            List of the table arrays.

        """
        return self.row_arrays.values()

    def update(
        self,
        data: DataSetAttributes | Mapping[str, _AnyArrayLike] | MatrixLikeFloat | VectorLikeFloat,
    ) -> None:
        """Set the table data using a dict-like update.

        Parameters
        ----------
        data : DataSetAttributes | Mapping | MatrixLikeFloat | VectorLikeFloat
            Other dataset attributes, a mapping of names to arrays, or array data to
            update from.

        """
        arrays: DataSetAttributes | Mapping[str, _AnyArrayLike]
        if isinstance(data, (DataSetAttributes, Mapping)):
            arrays = data
        else:
            # Allow table updates using array data
            arrays = {f'Array {i}': array for i, array in enumerate(self._prepare_arrays(data))}
        self.row_arrays.update(arrays)
        self.Modified()

    def pop(self, name: str) -> pyvista_ndarray:
        """Pop off an array by the specified name.

        Parameters
        ----------
        name : str
            Name of the row array.

        Returns
        -------
        pyvista.pyvista_ndarray
            PyVista array.

        """
        return self.row_arrays.pop(name)

    def __getitem__(self, index: str | int) -> pyvista_ndarray:
        """Search row data for an array."""
        return self._row_array(name=index)

    def _ipython_key_completions_(self) -> list[str]:
        return self.keys()

    def get(self, index: str | int) -> pyvista_ndarray:
        """Get an array by its name.

        Parameters
        ----------
        index : int or str
            Index or name of the row.

        Returns
        -------
        pyvista.pyvista_ndarray
            PyVista array.

        """
        return self[index]

    def __setitem__(self, name: str, scalars: _AnyArrayLike) -> None:
        """Add/set an array in the ``row_arrays``."""
        self.row_arrays[name] = scalars

    def _remove_array(self, _: FieldAssociation, key: str) -> None:
        """Remove a single array by name from each field (internal helper)."""
        self.row_arrays.remove(key)

    def __delitem__(self, name: str) -> None:
        """Remove an array by the specified name."""
        del self.row_arrays[name]

    def __iter__(self) -> Iterator[pyvista_ndarray]:
        """Return the iterator across all arrays."""
        for array_name in self.row_arrays:
            yield self.row_arrays[array_name]

    def _get_attrs(self) -> list[tuple[str, Any, str]]:
        """Return the representation methods."""
        attrs = []
        attrs.append(('N Rows', self.n_rows, '{}'))
        return attrs

    def _repr_html_(self) -> str:
        """Return a pretty representation for Jupyter notebooks.

        It includes header details and information about all arrays.

        """
        sections: list[str] = []

        # Row data arrays
        arrays: list[tuple[str, int, str, str, str]] = []
        for i in range(self.n_arrays):
            key = self.GetRowData().GetArrayName(i)
            arr = row_array(self, key)
            ncomp = 0 if arr is None else arr.shape[1] if arr.ndim > 1 else 1
            dtype = 'None' if arr is None else str(arr.dtype)
            range_str = ''
            if arr is not None and arr.size > 0 and np.issubdtype(arr.dtype, np.number):
                fmt = '{:.3e}'
                range_str = f'[{fmt.format(np.nanmin(arr))}, {fmt.format(np.nanmax(arr))}]'
            arrays.append((key, ncomp, dtype, '', range_str))

        if arrays:
            sections.append(_data_array_section('Row Data', arrays))

        return build_repr_html(
            obj_type='Table',
            mesh_type='Table',
            header_badges=[
                f'{self.n_rows:,} rows',
                f'{self.n_arrays} arrays',
            ],
            sections=sections,
            text_repr=self.head(display=False, html=False),
        )

    def __repr__(self) -> str:
        """Return the object representation."""
        return self.head(display=False, html=False)

    def __str__(self) -> str:
        """Return the object string representation."""
        return self.head(display=False, html=False)

    def to_pandas(self) -> pandas.DataFrame:
        """Create a Pandas DataFrame from this Table.

        Returns
        -------
        pandas.DataFrame
            This table represented as a pandas dataframe.

        """
        try:
            import pandas as pd  # type: ignore[ty:import-not-found]  # noqa: PLC0415
        except ImportError:  # pragma: no cover
            msg = 'Install ``pandas`` to use this feature.'
            raise ImportError(msg)
        data_frame = pd.DataFrame()
        for name, array in self.items():
            data_frame[name] = array
        return data_frame

    def to_arrow(self) -> pyarrow.Table:
        """Return this table as a :class:`pyarrow.Table`.

        Each row array becomes a column with the same name and ``dtype``.

        Requires :mod:`pyarrow`.

        Returns
        -------
        pyarrow.Table
            This table represented as an Arrow Table.

        Notes
        -----
        1D contiguous numeric columns wrap the underlying VTK buffer
        zero-copy. Booleans, complex numbers, and strings go through
        pyvista's existing VTK conversion and are copied. Arrow buffers
        are immutable by contract, so consumers cannot mutate VTK memory
        through the returned table.

        Examples
        --------
        >>> import pyarrow
        >>> import numpy as np
        >>> import pyvista as pv
        >>> table = pv.Table({'a': np.arange(3), 'b': np.array([0.5, 1.5, 2.5])})
        >>> table.to_arrow().schema.names
        ['a', 'b']

        """
        try:
            import pyarrow as pa  # type: ignore[ty:import-not-found]  # noqa: PLC0415
        except ImportError:  # pragma: no cover
            msg = 'Install ``pyarrow`` to use this feature.'
            raise ImportError(msg) from None
        return pa.table({name: np.asarray(array) for name, array in self.items()})

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object:
        """Export via the Arrow PyCapsule interface.

        Implements `the Arrow PyCapsule interface
        <https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html>`_
        by delegating to :meth:`to_arrow`, so pandas, polars, DuckDB,
        ibis, narwhals, and other Arrow-aware consumers can ingest this
        table directly. Scalar 1D columns cross the boundary zero-copy.

        Requires :mod:`pyarrow`.
        """
        return self.to_arrow().__arrow_c_stream__(requested_schema)

    def save(self, *args, **kwargs) -> Never:  # pragma: no cover  # numpydoc ignore=PR01
        """Save the table."""
        msg = "Please use the `to_pandas` method and harness Pandas' wonderful file IO methods."
        raise NotImplementedError(msg)

    def get_data_range(  # type: ignore[mypy:override, ty:incompatible-method-override]
        self,
        arr: str | None = None,
        preference: FieldLiteral | RowLiteral = 'row',
    ) -> tuple[float, float]:
        """Get the min and max of a named array.

        Parameters
        ----------
        arr : str, numpy.ndarray, optional
            The name of the array to get the range. If ``None``, the active scalar
            is used.

        preference : str, optional
            When scalars is specified, this is the preferred array type
            to search for in the dataset. Must be either ``'row'`` or
            ``'field'``.

        Returns
        -------
        tuple
            ``(min, max)`` of the array.

        """
        if arr is None:
            # use the first array in the row data
            arr = self.GetRowData().GetArrayName(0)
        if isinstance(arr, str):
            arr = get_array(self, arr, preference=preference)  # type: ignore[mypy:assignment, ty:invalid-assignment]
        # If array has no tuples return a NaN range
        if arr.size == 0 or not np.issubdtype(arr.dtype, np.number):  # type: ignore[mypy:attr-defined, ty:missing-attribute]
            return (np.nan, np.nan)
        # Use the array range
        return np.nanmin(arr), np.nanmax(arr)  # type: ignore[mypy:call-overload, ty:no-matching-overload]

    @property
    def is_empty(self) -> bool:  # numpydoc ignore=RT01
        """Return ``True`` if the table has no rows and no columns.

        .. versionadded:: 0.45

        Examples
        --------
        >>> import pyvista as pv
        >>> import numpy as np
        >>> table = pv.Table()
        >>> table.is_empty
        True

        >>> arrays = np.random.default_rng().random((100, 3))
        >>> table = pv.Table(arrays)
        >>> table.is_empty
        False

        """
        return self.n_rows == 0 and self.n_columns == 0
