"""Filters module with class to manage filters/algorithms for structured grid datasets."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import pyvista as pv
from pyvista import _vtk
from pyvista.core.filters import _get_output
from pyvista.core.filters.data_set import DataSetFilters
from pyvista.core.utilities.misc import abstract_class

if TYPE_CHECKING:
    from pyvista.core._typing_core import VectorLikeInt
    from pyvista.core.pointset import StructuredGrid


@abstract_class
class StructuredGridFilters(DataSetFilters):
    """An internal class to manage filters/algorithms for structured grid datasets."""

    def extract_subset(
        self,
        voi: VectorLikeInt,
        rate: VectorLikeInt = (1, 1, 1),
        *,
        boundary: bool = False,
    ) -> StructuredGrid:
        r"""Select piece (for example, volume of interest).

        To use this filter set the VOI ``ivar`` which are i-j-k min/max
        indices that specify a rectangular region in the data. They are in
        the same index space as the extent, so they include the offset. You
        can also specify a sampling rate to subsample the data, which divides
        the extent of each sampled axis by its rate, as for
        :meth:`pyvista.ImageDataFilters.extract_subset`.

        Typical applications of this filter are to extract a slice
        from a volume for image processing, subsampling large volumes
        to reduce data size, or extracting regions of a volume with
        interesting data.

        Parameters
        ----------
        voi : VectorLikeInt
            Length 6 iterable of ``int``\ s: ``(x_min, x_max, y_min, y_max, z_min, z_max)``.
            These bounds specify the volume of interest in i-j-k min/max indices. Must be within
            this mesh's :attr:`~pyvista.core._structured_data._StructuredDataMixin.extent`.

        rate : VectorLikeInt, default: (1, 1, 1)
            Length 3 iterable of ``int``\ s: ``(xrate, yrate, zrate)``.

        boundary : bool, default: False
            Control whether to enforce that the "boundary" of the grid
            is output in the subsampling process. (This only has
            effect when the rate in any direction is not equal to
            1). When this is on, the subsampling will always include
            the boundary of the grid even if the sample rate is
            not an even multiple of the grid dimensions.

        Returns
        -------
        pyvista.StructuredGrid
            StructuredGrid with extracted subset.

        Examples
        --------
        Split a grid in half.

        >>> import numpy as np
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> grid = examples.load_structured()
        >>> voi_1 = grid.extract_subset([0, 80, 0, 40, 0, 1], boundary=True)
        >>> voi_2 = grid.extract_subset([0, 80, 40, 80, 0, 1], boundary=True)

        For fun, add the two grids back together and show they are
        identical to the original grid.

        >>> joined = voi_1.concatenate(voi_2, axis=1)
        >>> assert np.allclose(grid.points, joined.points)

        """
        alg = _vtk.vtkExtractGrid()
        alg.SetVOI(voi)  # type: ignore[mypy:arg-type, ty:invalid-argument-type]
        alg.SetInputDataObject(self)
        alg.SetSampleRate(rate)  # type: ignore[mypy:arg-type, ty:invalid-argument-type]
        alg.SetIncludeBoundary(boundary)
        alg.Update()
        output = _get_output(alg, output_type=pv.StructuredGrid)
        rates = [int(r) for r in rate]
        if any(r != 1 for r in rates):
            # VTK rebases a sampled axis to 0. Divide its extent by the rate instead, as for
            # ImageData, rounding down.
            extent = self.extent  # type: ignore[mypy:attr-defined, ty:missing-attribute]
            output.offset = [
                offset if r == 1 else max(int(voi[2 * i]), extent[2 * i]) // r
                for i, (r, offset) in enumerate(zip(rates, output.offset, strict=True))
            ]
        return output

    def concatenate(
        self, other: StructuredGrid, axis: int, tolerance: float = 0.0
    ) -> StructuredGrid:
        """Concatenate a structured grid to this grid.

        Joins structured grids into a single structured grid. Grids
        must be of compatible dimension, and must be coincident along
        the seam. Grids must have the same point and cell data. Field
        data is ignored. The output keeps this grid's offset.

        Parameters
        ----------
        other : pyvista.StructuredGrid
            Structured grid to concatenate.

        axis : int
            Axis along which to concatenate.

        tolerance : float, default: 0.0
            Tolerance for point coincidence along joining seam.

        Returns
        -------
        pyvista.StructuredGrid
            Concatenated grid.

        Examples
        --------
        Split a grid in half and join them.

        >>> import numpy as np
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> grid = examples.load_structured()
        >>> voi_1 = grid.extract_subset([0, 80, 0, 40, 0, 1], boundary=True)
        >>> voi_2 = grid.extract_subset([0, 80, 40, 80, 0, 1], boundary=True)
        >>> joined = voi_1.concatenate(voi_2, axis=1)
        >>> f'{grid.dimensions} same as {joined.dimensions}'
        '(80, 80, 1) same as (80, 80, 1)'

        """
        if axis > 2:
            msg = 'Concatenation axis must be <= 2.'
            raise RuntimeError(msg)

        # check dimensions are compatible
        for i, (dim1, dim2) in enumerate(zip(self.dimensions, other.dimensions, strict=True)):  # type: ignore[mypy:attr-defined, ty:missing-attribute]
            if i == axis:
                continue
            if dim1 != dim2:
                msg = (
                    f'StructuredGrids with dimensions {self.dimensions} and {other.dimensions} '  # type: ignore[mypy:attr-defined, ty:missing-attribute]
                    'are not compatible.'
                )
                raise ValueError(msg)

        # check point/cell variables are the same
        if set(self.point_data.keys()) != set(other.point_data.keys()):  # type: ignore[mypy:attr-defined, ty:missing-attribute]
            msg = 'Grid to concatenate has different point array names.'
            raise RuntimeError(msg)
        if set(self.cell_data.keys()) != set(other.cell_data.keys()):  # type: ignore[mypy:attr-defined, ty:missing-attribute]
            msg = 'Grid to concatenate has different cell array names.'
            raise RuntimeError(msg)

        # check that points are coincident (within tolerance) along seam
        if not np.allclose(
            np.take(self.points_matrix, indices=-1, axis=axis),  # type: ignore[mypy:attr-defined, ty:missing-attribute]
            np.take(other.points_matrix, indices=0, axis=axis),
            atol=tolerance,
        ):
            msg = (
                f'Grids cannot be joined along axis {axis}, as points '
                f'are not coincident within tolerance of {tolerance}.'
            )
            raise RuntimeError(msg)

        # slice to cut off the repeated grid face
        slice_spec = [slice(None, None, None)] * 3
        slice_spec[axis] = slice(0, -1, None)
        slice_spec = tuple(slice_spec)  # type: ignore[mypy:assignment] # trigger basic indexing

        # concatenate points, cutting off duplicate
        new_points = np.concatenate(
            (self.points_matrix[slice_spec], other.points_matrix),  # type: ignore[mypy:attr-defined, ty:missing-attribute]
            axis=axis,
        )

        # concatenate point arrays, cutting off duplicate
        new_point_data = {}
        for name, point_array in self.point_data.items():  # type: ignore[mypy:attr-defined, ty:missing-attribute]
            arr_1 = self._reshape_point_array(point_array)  # type: ignore[mypy:attr-defined, ty:missing-attribute]
            arr_2 = other._reshape_point_array(other.point_data[name])
            if not np.array_equal(
                np.take(arr_1, indices=-1, axis=axis),
                np.take(arr_2, indices=0, axis=axis),
            ):
                msg = (
                    f'Grids cannot be joined along axis {axis}, as field '
                    f'`{name}` is not identical along the seam.'
                )
                raise RuntimeError(msg)
            new_point_data[name] = np.concatenate((arr_1[slice_spec], arr_2), axis=axis).ravel(
                order='F',
            )

        new_dims = np.array(self.dimensions)  # type: ignore[mypy:attr-defined, ty:missing-attribute]
        new_dims[axis] += other.dimensions[axis] - 1

        # concatenate cell arrays
        new_cell_data = {}
        for name, cell_array in self.cell_data.items():  # type: ignore[mypy:attr-defined, ty:missing-attribute]
            arr_1 = self._reshape_cell_array(cell_array)  # type: ignore[mypy:attr-defined, ty:missing-attribute]
            arr_2 = other._reshape_cell_array(other.cell_data[name])
            new_cell_data[name] = np.concatenate((arr_1, arr_2), axis=axis).ravel(order='F')

        # assemble output
        joined = pv.StructuredGrid()
        joined.dimensions = list(new_dims)
        joined.points = new_points.reshape((-1, 3), order='F')
        joined.offset = self.offset  # type: ignore[mypy:attr-defined, ty:missing-attribute]
        joined.point_data.update(new_point_data)
        joined.cell_data.update(new_cell_data)

        return joined
