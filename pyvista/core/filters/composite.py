"""Filters module with a class to manage filters/algorithms for composite datasets."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import overload

import numpy as np

import pyvista as pv
from pyvista import _vtk
from pyvista._version import _is_deprecation_due
from pyvista._warn_external import warn_external
from pyvista.core.errors import PyVistaDeprecationWarning
from pyvista.core.filters import _apply_points_dtype
from pyvista.core.filters import _get_output
from pyvista.core.filters import _update_alg
from pyvista.core.filters.data_object import DataObjectFilters
from pyvista.core.filters.data_set import DataSetFilters
from pyvista.core.filters.data_set import _outline_corners_filter
from pyvista.core.filters.data_set import _turned_image_as_unstructured
from pyvista.core.filters.data_set import _warn_off_axis_output
from pyvista.core.utilities.helpers import wrap
from pyvista.core.utilities.misc import abstract_class

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from pyvista import MultiBlock
    from pyvista import PolyData
    from pyvista import UnstructuredGrid
    from pyvista.core._typing_core import _DataSetType
    from pyvista.core.composite import _TypeMultiBlockLeaf


@abstract_class
class CompositeFilters(DataObjectFilters):
    """An internal class to manage filters/algorithms for composite datasets."""

    def generic_filter(  # type:ignore[misc]
        self: MultiBlock[Any],
        function: str | Callable[..., _TypeMultiBlockLeaf],
        /,
        *args,
        **kwargs,
    ) -> MultiBlock:
        """Apply any filter to all nested blocks recursively.

        This filter applies a user-specified function or method to all blocks in
        this :class:`~pyvista.MultiBlock`.

        .. note::

            If an ``inplace`` keyword is used, this ``MultiBlock`` is modified
            in-place along with all blocks. Blocks are updated one at a time, so
            if the filter raises for a block, the blocks before it are already
            modified.

        .. note::

            By default, the specified ``function`` is not applied to any ``None``
            blocks. These are simply skipped and passed through to the output.

            For advanced use, it is possible to apply the filter to ``None`` blocks
            by using the undocumented keyword ``_skip_none=False``.

        .. versionadded:: 0.45

        Parameters
        ----------
        function : Callable | str
            Callable function or name of the method to apply to each block. The function
            should accept a :class:`~pyvista.DataSet` as input and return either a
            :class:`~pyvista.DataSet` or :class:`~pyvista.MultiBlock` as output.

        *args : Any, optional
            Arguments to use with the specified ``function``.

        **kwargs : Any, optional
            Keyword arguments to use with the specified ``function``.

        Returns
        -------
        MultiBlock
            Filtered dataset.

        Raises
        ------
        Exception
            The error a block raises is re-raised as is, with the index, name, and
            type of that block added to its message.

            .. versionchanged:: 0.50

                The error keeps its own class. Previously every error was replaced by
                a ``RuntimeError``.

        TypeError
            If ``inplace=True`` and the filter returns a new dataset for a block
            instead of updating that block.

            .. versionadded:: 0.50

        See Also
        --------
        pyvista.MultiBlock.flatten
        pyvista.MultiBlock.recursive_iterator
        pyvista.MultiBlock.clean

        Examples
        --------
        Create a :class:`~pyvista.MultiBlock` with various mesh types.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> import numpy as np
        >>> volume = examples.load_uniform()
        >>> poly = examples.load_ant()
        >>> unstructured = examples.load_tetbeam()
        >>> multi = pv.MultiBlock([volume, poly, unstructured])

        >>> [type(block) for block in multi]  # doctest: +NORMALIZE_WHITESPACE
        [<class 'pyvista.core.grid.ImageData'>,
         <class 'pyvista.core.pointset.PolyData'>,
         <class 'pyvista.core.pointset.UnstructuredGrid'>]

        Use the generic filter to apply :meth:`~pyvista.DataSet.cast_to_unstructured_grid`
        to all blocks.

        >>> filtered = multi.generic_filter('cast_to_unstructured_grid')

        >>> [type(block) for block in filtered]  # doctest: +NORMALIZE_WHITESPACE
        [<class 'pyvista.core.pointset.UnstructuredGrid'>,
         <class 'pyvista.core.pointset.UnstructuredGrid'>,
         <class 'pyvista.core.pointset.UnstructuredGrid'>]

        Use the :meth:`~pyvista.DataSetFilters.partition` filter on all blocks.
        Any arguments can be specified as though the filter is being used directly.

        >>> filtered = multi.generic_filter('partition', 4, as_composite=True)

        Any function can be used as long as it returns a :class:`~pyvista.DataSet` or
        :class:`~pyvista.MultiBlock`. For example, we can normalize each block
        independently to have bounds between ``-0.5`` and ``0.5``.

        >>> def normalize_bounds(dataset):
        ...     # Center the dataset
        ...     dataset = dataset.translate(-np.array(dataset.center))
        ...     # Scale the dataset
        ...     factor = 1 / np.array(dataset.bounds_size)
        ...     return dataset.scale(factor)

        >>> filtered = multi.generic_filter(normalize_bounds)
        >>> filtered
        MultiBlock[ImageData | PolyData | UnstructuredGrid] (...)
          N Cells:    1841
          N Points:   1585
          N Blocks:   3
          Depth:      1
          X Bounds:   -5.000e-01, 5.000e-01
          Y Bounds:   -5.000e-01, 5.000e-01
          Z Bounds:   -5.000e-01, 5.000e-01

        The generic filter will fail if the filter can only be applied to some blocks
        but not others. For example, it is not possible to use the
        :meth:`~pyvista.ImageDataFilters.resample` filter generically since the
        ``MultiBlock`` above is heterogeneous and contains some blocks which are not
        :class:`~pyvista.ImageData`.

        >>> multi.generic_filter('resample', 0.5)  # doctest:+SKIP
        AttributeError: The filter 'resample'
        could not be applied to the block at index 1 with name 'Block-01' and type PolyData:
        'PolyData' object has no attribute 'resample'

        Use a custom function instead to apply the generic filter conditionally. Here we
        filter the image blocks but simply pass-through a copy of any other blocks.

        >>> def conditional_resample(dataset, *args, **kwargs):
        ...     if isinstance(dataset, pv.ImageData):
        ...         return dataset.resample(*args, **kwargs)
        ...     return dataset.copy()

        >>> filtered = multi.generic_filter(conditional_resample, 0.5)

        """
        # Set default undocumented kwargs. A function is used here to prevent IDEs from
        # suggesting these keywords to users.

        def get_iterator_kwargs(kwargs_: dict[str, Any]) -> tuple[bool, bool]:
            # Skip None blocks by default
            skip_none_: bool = kwargs_.pop('_skip_none', True)
            # Do not skip empty blocks by default
            skip_empty_: bool = kwargs_.pop('_skip_empty', False)
            return skip_none_, skip_empty_

        skip_none, skip_empty = get_iterator_kwargs(kwargs)

        def describe_block(
            ids_: tuple[int, ...], name_: str, block_: _TypeMultiBlockLeaf
        ) -> str:  # numpydoc ignore=PR01
            """Describe a block by its index, name, and type."""
            if len(ids_) == 1:
                nested, index = ' ', str(ids_[0])
            else:
                nested, index = ' nested ', _format_nested_index(ids_)
            return (
                f'the{nested}block at index {index} with '
                f"name '{name_}' and type {type(block_).__name__}"
            )

        def apply_filter(  # noqa: PLR0917
            function_: str | Callable[..., _TypeMultiBlockLeaf],
            ids_: tuple[int, ...],
            name_: str,
            block_: _TypeMultiBlockLeaf,
        ) -> _TypeMultiBlockLeaf:
            try:
                function_ = (
                    getattr(block_, function_)
                    if isinstance(function_, str)
                    else functools.partial(function_, block_)
                )
                output_ = function_(**kwargs) if len(args) == 0 else function_(*args, **kwargs)
            except Exception as e:
                # Name the block in the error, keeping the error's own class
                func_name = (
                    function_.func if isinstance(function_, functools.partial) else function_
                )
                msg = (
                    f"The filter '{func_name}'\n"
                    f'could not be applied to {describe_block(ids_, name_, block_)}'
                )
                e.args = (f'{msg}:\n{e}' if str(e) else f'{msg}.', *e.args[1:])
                raise
            return output_

        def get_iterator(
            multi: MultiBlock[Any], *, skip_none_: bool, skip_empty_: bool
        ) -> Iterator[tuple[tuple[int, ...], str, _TypeMultiBlockLeaf]]:
            # `nested_ids` makes every id a tuple, which the overloads cannot prove here
            return multi.recursive_iterator(  # type: ignore[return-value, ty:invalid-explicit-return]
                'all', skip_none=skip_none_, skip_empty=skip_empty_, nested_ids=True
            )

        # Apply filter in-place
        inplace = kwargs.get('inplace')
        if inplace:
            for ids, name, block in get_iterator(
                self, skip_none_=skip_none, skip_empty_=skip_empty
            ):
                block_output = apply_filter(function, ids, name, block)
                if isinstance(block_output, pv.DataObject) and block_output is not block:
                    func_name = getattr(function, '__name__', function)
                    msg = (
                        f"The filter '{func_name}' returned a new "
                        f'{type(block_output).__name__} for\n'
                        f'{describe_block(ids, name, block)}.\n'
                        f'With `inplace=True` the filter must update the block and return it '
                        f'or `None`.'
                    )
                    raise TypeError(msg)
            return self

        # Create a copy and replace all the blocks
        output = pv.MultiBlock()
        output.shallow_copy(self, recursive=True)
        for ids, name, block in get_iterator(output, skip_none_=skip_none, skip_empty_=skip_empty):
            filtered = apply_filter(function, ids, name, block)
            # Only replace if necessary
            if filtered is not block:
                output.replace(ids, filtered)
        return output

    def extract_geometry(self) -> PolyData:
        """Extract the surface the geometry of all blocks.

        Place this filter at the end of a pipeline before a polydata
        consumer such as a polydata mapper to extract geometry from
        all blocks and append them to one polydata object.

        Returns
        -------
        pyvista.PolyData
            Surface of the composite dataset.

        """
        msg = '`extract_geometry` is deprecated. Use `extract_surface(algorithm=None)` instead.'
        warn_external(msg, PyVistaDeprecationWarning)
        if _is_deprecation_due((0, 50)):  # pragma: no cover
            msg = 'Convert this deprecation warning into an error.'
            raise RuntimeError(msg)
        if pv.version_info >= (0, 51):  # pragma: no cover
            msg = 'Remove this deprecated filter.'
            raise RuntimeError(msg)
        return self._composite_geometry_filter()

    def _composite_geometry_filter(self) -> PolyData:
        gf = _vtk.vtkCompositeDataGeometryFilter()
        gf.SetInputData(self)
        _update_alg(gf)
        return _apply_points_dtype(wrap(gf.GetOutputDataObject(0)), algorithm=gf)

    def combine(  # type: ignore[misc]
        self: MultiBlock[Any], *, merge_points: bool = False, tolerance: float = 0.0
    ) -> UnstructuredGrid:
        """Combine all blocks into a single unstructured grid.

        Parameters
        ----------
        merge_points : bool, default: False
            Merge coincident points. The default differs from
            :func:`pyvista.merge`, which merges points by default.

            .. versionchanged:: 0.50
                Points of nested blocks are merged in a single pass, so a nonzero
                ``tolerance`` gives the same result as for the equivalent flat
                :class:`~pyvista.MultiBlock`.

        tolerance : float, default: 0.0
            The absolute tolerance to use to find coincident points when
            ``merge_points=True``.

        Returns
        -------
        pyvista.UnstructuredGrid
            Combined blocks.

        Examples
        --------
        Combine blocks within a multiblock without merging points.

        >>> import pyvista as pv
        >>> block = pv.MultiBlock(
        ...     [
        ...         pv.Cube(clean=False),
        ...         pv.Cube(center=(1, 0, 0), clean=False),
        ...     ]
        ... )
        >>> merged = block.combine()
        >>> merged.n_points
        48

        Combine blocks and merge points

        >>> merged = block.combine(merge_points=True)
        >>> merged.n_points
        12

        """
        alg = _vtk.vtkAppendFilter()
        n_inputs = 0
        for block in self.recursive_iterator(skip_none=True):
            alg.AddInputData(_turned_image_as_unstructured(block))
            n_inputs += 1
        if n_inputs == 0:
            # Nothing to append, so give back an empty grid
            return pv.UnstructuredGrid()
        alg.SetMergePoints(merge_points)
        alg.SetTolerance(tolerance)
        _update_alg(alg)
        output: _vtk.vtkUnstructuredGrid = alg.GetOutputDataObject(0)
        combined = _apply_points_dtype(wrap(output), algorithm=alg)
        return _warn_off_axis_output(combined, *self.recursive_iterator(skip_none=True))

    def outline(  # type: ignore[misc]
        self: MultiBlock[Any],
        *,
        generate_faces: bool = False,
        nested: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Produce an outline of the full extent for the all blocks in this composite dataset.

        Parameters
        ----------
        generate_faces : bool, default: False
            Generate solid faces for the box.

        nested : bool, default: False
            If ``True``, these creates individual outlines for each nested dataset.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Mesh containing the outline.

        """
        if nested:
            return DataSetFilters.outline(
                self,
                generate_faces=generate_faces,
                progress_bar=progress_bar,
            )
        box = pv.Box(bounds=self.bounds)
        return box.outline(generate_faces=generate_faces, progress_bar=progress_bar)

    # fmt: off
    # ruff: disable[E501]
    @overload
    def outline_corners(self: MultiBlock[Any], *, factor: float = ..., nested: Literal[False] = ..., progress_bar: bool = ...) -> PolyData: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def outline_corners(self: MultiBlock, *, factor: float = ..., nested: Literal[True] = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet | None]
    def outline_corners(self: MultiBlock[_DataSetType | None], *, factor: float = ..., nested: Literal[True] = ..., progress_bar: bool = ...) -> MultiBlock[PolyData | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet]
    def outline_corners(self: MultiBlock[_DataSetType], *, factor: float = ..., nested: Literal[True] = ..., progress_bar: bool = ...) -> MultiBlock[PolyData]: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def outline_corners(self: MultiBlock[Any], *, factor: float = ..., nested: Literal[True] = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def outline_corners(self: MultiBlock, *, factor: float = ..., nested: bool = ..., progress_bar: bool = ...) -> PolyData | MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet | None]
    def outline_corners(self: MultiBlock[_DataSetType | None], *, factor: float = ..., nested: bool = ..., progress_bar: bool = ...) -> PolyData | MultiBlock[PolyData | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet]
    def outline_corners(self: MultiBlock[_DataSetType], *, factor: float = ..., nested: bool = ..., progress_bar: bool = ...) -> PolyData | MultiBlock[PolyData]: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def outline_corners(self: MultiBlock[Any], *, factor: float = ..., nested: bool = ..., progress_bar: bool = ...) -> PolyData | MultiBlock: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def outline_corners(  # type: ignore[misc]
        self: MultiBlock[Any],
        *,
        factor: float = 0.2,
        nested: bool = False,
        progress_bar: bool = False,
    ) -> PolyData | MultiBlock:
        """Produce an outline of the corners for the all blocks in this composite dataset.

        Parameters
        ----------
        factor : float, default: 0.2
            Controls the relative size of the corners to the length of
            the corresponding bounds.

        nested : bool, default: False
            If ``True``, these creates individual outlines for each nested dataset.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData | pyvista.MultiBlock
            Mesh containing outlined corners. One mesh for the whole composite,
            or a :class:`~pyvista.MultiBlock` holding one outline per block when
            ``nested=True``.

        """
        if nested:
            alg = _outline_corners_filter(self, factor=factor, progress_bar=progress_bar)
            return _get_output(alg, output_type=pv.MultiBlock)
        box = pv.Box(bounds=self.bounds)
        return box.outline_corners(factor=factor, progress_bar=progress_bar)

    def _compute_normals(  # type: ignore[misc]
        self: MultiBlock[Any],
        *,
        cell_normals: bool = True,
        point_normals: bool = True,
        split_vertices: bool = False,
        flip_normals: bool = False,
        consistent_normals: bool = True,
        auto_orient_normals: bool = False,
        non_manifold_traversal: bool = True,
        feature_angle: float = 30.0,
        track_vertices: bool = False,
        progress_bar: bool = False,
    ) -> MultiBlock:
        """Compute point and/or cell normals for a multi-block dataset."""
        if not self.is_all_polydata:
            msg = (
                'This multiblock contains non-PolyData datasets. Convert all the '
                'datasets to PolyData with `as_polydata`'
            )
            raise RuntimeError(msg)

        # track original point indices
        if split_vertices and track_vertices:
            for block in self.recursive_iterator(skip_none=True):
                ids = np.arange(block.n_points, dtype=pv.ID_TYPE)
                block.point_data.set_array(ids, 'pyvistaOriginalPointIds')

        alg = _vtk.vtkPolyDataNormals()
        alg.SetComputeCellNormals(cell_normals)
        alg.SetComputePointNormals(point_normals)
        alg.SetSplitting(split_vertices)
        alg.SetFlipNormals(flip_normals)
        alg.SetConsistency(consistent_normals)
        alg.SetAutoOrientNormals(auto_orient_normals)
        alg.SetNonManifoldTraversal(non_manifold_traversal)
        alg.SetFeatureAngle(feature_angle)
        alg.SetInputData(self)
        _update_alg(alg, progress_bar=progress_bar, message='Computing Normals')
        return _get_output(alg, output_type=pv.MultiBlock)


def _format_nested_index(index: tuple[int, ...]) -> str:
    return ''.join([f'[{ind}]' for ind in index])
