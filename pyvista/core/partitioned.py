"""Contains the PartitionedDataSet class."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import MutableSequence
from typing import TYPE_CHECKING
from typing import overload

import pyvista as pv
from pyvista import _vtk

from .dataobject import DataObject
from .errors import PartitionedDataSetsNotSupported
from .formatting_html import _children_section
from .formatting_html import build_repr_html
from .utilities.fileio import _map_extensions
from .utilities.helpers import is_pyvista_dataset
from .utilities.helpers import wrap
from .utilities.writer import _HDF_WRITERS
from .utilities.writer import XMLPartitionedDataSetWriter

if TYPE_CHECKING:
    from typing import Any
    from typing import ClassVar
    from typing import Self

    from .dataset import DataSet
    from .utilities.arrays import CellLiteral
    from .utilities.arrays import FieldLiteral
    from .utilities.arrays import PointLiteral
    from .utilities.writer import BaseWriter


class PartitionedDataSet(DataObject, MutableSequence, _vtk.vtkPartitionedDataSet):  # type: ignore[mypy:type-arg, ty:incompatible-property-override, ty:missing-type-argument]
    """Wrapper for the :vtk:`vtkPartitionedDataSet` class.

    DataSet which composite dataset to encapsulates a dataset consisting of partitions.

    Parameters
    ----------
    *args : :vtk:`vtkPartitionedDataSet` | sequence[DataSet], optional
        Partitioned dataset to wrap or datasets to use as partitions.

    **kwargs : dict, optional
        Supports ``deep``; only ``deep=True`` is supported.

    Examples
    --------
    >>> import pyvista as pv
    >>> data = [
    ...     pv.Sphere(center=(2, 0, 0)),
    ...     pv.Cube(center=(0, 2, 0)),
    ...     pv.Cone(),
    ... ]
    >>> partitions = pv.PartitionedDataSet(data)
    >>> len(partitions)
    3

    """

    plot = pv._plot.plot

    _WRITERS: ClassVar[dict[str, type[BaseWriter]]] = _map_extensions(
        XMLPartitionedDataSetWriter, *_HDF_WRITERS
    )

    def __init__(self, *args, **kwargs) -> None:
        """Initialize the PartitionedDataSet."""
        super().__init__()
        if len(args) == 1:
            if isinstance(args[0], _vtk.vtkPartitionedDataSet):
                deep = kwargs.get('deep', True)
                if deep:
                    self.deep_copy(args[0])
                else:
                    raise PartitionedDataSetsNotSupported
            elif isinstance(args[0], (list, tuple)):
                for partition in args[0]:
                    self.append(partition)
        self.wrap_nested()

    def wrap_nested(self) -> None:
        """Ensure that all nested data structures are wrapped as PyVista datasets.

        This is performed in place.

        """
        for i in range(self.n_partitions):
            partition = self.GetPartition(i)
            if not is_pyvista_dataset(partition):
                self.SetPartition(i, wrap(partition))

    @overload
    def __getitem__(self, index: int) -> DataSet | None: ...  # pragma: no cover

    @overload
    def __getitem__(self, index: slice) -> PartitionedDataSet: ...  # pragma: no cover

    def __getitem__(self, index: int | slice) -> DataSet | PartitionedDataSet | None:
        """Get a partition by its index."""
        if isinstance(index, slice):
            return PartitionedDataSet([self[i] for i in range(self.n_partitions)[index]])
        else:
            if index < -self.n_partitions or index >= self.n_partitions:
                msg = f'index ({index}) out of range for this dataset.'
                raise IndexError(msg)
            if index < 0:
                index = self.n_partitions + index
            return wrap(self.GetPartition(index))

    # fmt: off
    # ruff: disable[E501]
    @overload
    def __setitem__(self, index: int, data: DataSet | None) -> None: ...  # pragma: no cover
    @overload
    def __setitem__(self, index: slice, data: Iterable[DataSet | None]) -> None: ...  # pragma: no cover
    # ruff: enable[E501]
    # fmt: on

    def __setitem__(
        self,
        index: int | slice,
        data: DataSet | Iterable[DataSet | None] | None,
    ) -> None:
        """Set a partition with a VTK data object."""
        if isinstance(index, slice):
            if not isinstance(data, Iterable):
                msg = 'Setting a slice requires an iterable of datasets.'
                raise TypeError(msg)
            for i, d in zip(range(self.n_partitions)[index], data, strict=True):
                self.SetPartition(i, d)  # type: ignore[mypy:arg-type, ty:invalid-argument-type]  # VTK accepts None
        else:
            if index < -self.n_partitions or index >= self.n_partitions:
                msg = f'index ({index}) out of range for this dataset.'
                raise IndexError(msg)
            if index < 0:
                index = self.n_partitions + index
            if data is not None and not isinstance(data, _vtk.vtkDataSet):
                msg = 'Setting an index requires a dataset or None.'
                raise TypeError(msg)
            self.SetPartition(index, data)  # type: ignore[mypy:arg-type, ty:invalid-argument-type]  # VTK accepts None

    def __delitem__(self, index: int | slice) -> None:
        """Remove a partition at the specified index are not supported."""
        raise PartitionedDataSetsNotSupported

    def insert(self, index: int, dataset: DataSet) -> None:  # numpydoc ignore=PR01
        """Insert data before index."""
        index = range(self.n_partitions)[index]
        self.n_partitions += 1
        for i in reversed(range(index, self.n_partitions - 1)):
            self[i + 1] = self[i]
        self[index] = dataset

    def pop(self, index: int = -1) -> None:  # noqa: ARG002  # numpydoc ignore=PR01
        """Pop off a partition at the specified index are not supported."""
        raise PartitionedDataSetsNotSupported

    def _get_attrs(self: Self) -> list[tuple[str, Any, str]]:
        """Return the representation methods (internal helper)."""
        attrs = []
        attrs.append(('N Cells', self.n_cells, '{}'))
        attrs.append(('N Points', self.n_points, '{}'))
        attrs.append(('N Partitions', self.n_partitions, '{}'))
        return attrs

    def _repr_html_(self) -> str:
        """Define a pretty representation for Jupyter notebooks."""
        sections: list[str] = []

        # Partitions
        children = [
            (f'{i}', type(p).__name__ if (p := self[i]) is not None else 'None', '')
            for i in range(self.n_partitions)
        ]
        if children:
            sections.append(_children_section('Partitions', children))

        return build_repr_html(
            obj_type=type(self).__name__,
            mesh_type='PartitionedDataSet',
            header_badges=[
                f'{self.n_points:,} points',
                f'{self.n_cells:,} cells',
                f'{self.n_partitions} partitions',
            ],
            sections=sections,
            text_repr=repr(self),
        )

    def __repr__(self) -> str:
        """Define an adequate representation."""
        fmt = f'{type(self).__name__} ({hex(id(self))})\n'
        max_len = max(len(attr[0]) for attr in self._get_attrs()) + 4
        row = f'  {{:{max_len}s}}' + '{}\n'
        for attr in self._get_attrs():
            try:
                fmt += row.format(attr[0], attr[2].format(*attr[1]))
            except TypeError:
                fmt += row.format(attr[0], attr[2].format(attr[1]))
        return fmt.strip()

    def __str__(self) -> str:
        """Return the str representation of the multi partition."""
        return PartitionedDataSet.__repr__(self)

    def __len__(self) -> int:
        """Return the number of partitions."""
        return self.n_partitions

    def copy_meta_from(
        self: Self, ido: PartitionedDataSet, *, deep: bool
    ) -> None:  # numpydoc ignore=PR01
        """Copy pyvista meta data onto this object from another object."""

    def copy(self: Self, *, deep: bool = True) -> Self:
        """Return a copy of the PartitionedDataSet.

        Parameters
        ----------
        deep : bool, default: True
            When ``True``, make a full copy of the object.

        Returns
        -------
        pyvista.PartitionedDataSet
           Deep or shallow copy of the ``PartitionedDataSet``.

        Examples
        --------
        >>> import pyvista as pv
        >>> data = [
        ...     pv.Sphere(center=(2, 0, 0)),
        ...     pv.Cube(center=(0, 2, 0)),
        ...     pv.Cone(),
        ... ]
        >>> partitions = pv.PartitionedDataSet(data)
        >>> new_partitions = partitions.copy()
        >>> len(new_partitions)
        3

        """
        thistype = type(self)
        newobject = thistype()
        if deep:
            newobject.deep_copy(self)
        else:
            raise PartitionedDataSetsNotSupported
        newobject.copy_meta_from(self, deep=deep)
        newobject.wrap_nested()
        return newobject

    @property
    def n_partitions(self) -> int:
        """Return the number of partitions.

        Returns
        -------
        int
            The number of partitions.

        """
        return self.GetNumberOfPartitions()

    @n_partitions.setter
    def n_partitions(self, n: int) -> None:
        self.SetNumberOfPartitions(n)
        self.Modified()

    @property
    def is_empty(self) -> bool:  # numpydoc ignore=RT01
        """Return ``True`` if there are no partitions.

        .. versionadded:: 0.46

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.PartitionedDataSet()
        >>> mesh.is_empty
        True

        >>> mesh.append(pv.Sphere())
        >>> mesh.is_empty
        False

        """
        return self.n_partitions == 0

    @property
    def n_points(self) -> int:  # numpydoc ignore=RT01
        """Return the total number of points in all partitions.

        .. versionadded:: 0.50

        Examples
        --------
        >>> import pyvista as pv
        >>> partitions = pv.PartitionedDataSet([pv.Sphere(), pv.Cube()])
        >>> partitions.n_points
        850

        """
        return self.GetNumberOfPoints()

    @property
    def n_cells(self) -> int:  # numpydoc ignore=RT01
        """Return the total number of cells in all partitions.

        .. versionadded:: 0.50

        Examples
        --------
        >>> import pyvista as pv
        >>> partitions = pv.PartitionedDataSet([pv.Sphere(), pv.Cube()])
        >>> partitions.n_cells
        1686

        """
        return self.GetNumberOfCells()

    def append(self, dataset: DataSet) -> None:
        """Add a data set to the next partition index.

        Parameters
        ----------
        dataset : pyvista.DataSet
            Dataset to append to this partitioned dataset.

        """
        index = self.n_partitions
        self.n_partitions += 1
        self[index] = dataset

    def get_data_range(  # numpydoc ignore=RT01,PR01
        self: Self, name: str | None, preference: PointLiteral | CellLiteral | FieldLiteral
    ) -> tuple[float, float]:  # pragma: no cover
        """Get the non-NaN min and max of a named array."""
        return DataObject.get_data_range(self, name=name, preference=preference)
