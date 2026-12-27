"""Filters module with the class to manage filters/algorithms for rectilinear grid datasets."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pyvista_validation as _validation

import pyvista as pv
from pyvista import _vtk
from pyvista.core.errors import MissingDataError
from pyvista.core.filters import _get_output
from pyvista.core.filters import _update_alg
from pyvista.core.filters._axis_aligned import convert_axis_aligned_cells
from pyvista.core.filters.data_object import _copy_active_attributes
from pyvista.core.utilities.misc import _wraps_overloaded
from pyvista.core.utilities.misc import abstract_class

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from pyvista import RectilinearGrid
    from pyvista import UnstructuredGrid


def _validate_mixed(
    *, mixed: str | Sequence[int] | NDArray[np.integer] | bool, n_cells: int
) -> str | NDArray[np.integer] | bool:
    """Validate ``mixed`` and return a sequence as an integer array with one value per cell."""
    _validation.check_instance(mixed, (str, bool, np.ndarray, Sequence), name='mixed')
    if isinstance(mixed, (str, bool)):
        return mixed
    return _validation.validate_array(
        mixed, must_have_length=n_cells, must_be_integer=True, dtype_out=int, name='mixed'
    )


@abstract_class
class RectilinearGridFilters:
    """An internal class to manage filters/algorithms for rectilinear grid datasets."""

    @_wraps_overloaded(convert_axis_aligned_cells)
    def convert_axis_aligned_cells(
        self: RectilinearGrid, *args, **kwargs
    ) -> UnstructuredGrid:  # numpydoc ignore=PR01,RT01
        """Wrap ``convert_axis_aligned_cells``."""
        return convert_axis_aligned_cells(self, *args, **kwargs)

    def to_tetrahedra(
        self,
        tetra_per_cell: int = 5,
        *,
        mixed: str | Sequence[int] | bool = False,
        pass_cell_ids: bool = True,
        pass_data: bool = True,
        progress_bar: bool = False,
    ) -> UnstructuredGrid:
        """Create a tetrahedral mesh structured grid.

        Parameters
        ----------
        tetra_per_cell : int, default: 5
            The number of tetrahedrons to divide each cell into. Can be
            either ``5``, ``6``, or ``12``. If ``mixed=True``, this value is
            overridden.

        mixed : str, bool, sequence, default: False
            When set, subdivides some cells into 5 and some cells into 12. Set
            to ``True`` to use the active cell scalars of the
            :class:`pyvista.RectilinearGrid` to be either 5 or 12 to
            determining the number of tetrahedra to generate per cell.

            When a sequence, uses these values to subdivide the cells. When a
            string uses a cell array rather than the active array to determine
            the number of tetrahedra to generate per cell.

        pass_cell_ids : bool, default: True
            Set to ``True`` to make the tetrahedra have scalar data indicating
            which cell they came from in the original
            :class:`pyvista.RectilinearGrid`. The name of this array is
            ``'vtkOriginalCellIds'`` within the ``cell_data``.

        pass_data : bool, default: True
            Set to ``True`` to make the tetrahedra mesh have the cell data from
            the original :class:`pyvista.RectilinearGrid`. This uses
            ``pass_cell_ids=True`` internally. If ``True``, ``pass_cell_ids``
            will also be set to ``True``.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.UnstructuredGrid
            UnstructuredGrid containing the tetrahedral cells.

        Notes
        -----
        Splitting a cell into 12 tetrahedra adds a point at the cell's center, so the
        output has more points than the input. With ``pass_data=True`` the point data
        at each added point is the mean of that cell's corner values.

        Examples
        --------
        Divide a rectangular grid into tetrahedrons. Each cell contains by
        default 5 tetrahedrons.

        Create and plot the grid.

        >>> import numpy as np
        >>> import pyvista as pv
        >>> xrng = np.linspace(0, 1, 2)
        >>> yrng = np.linspace(0, 1, 2)
        >>> zrng = np.linspace(0, 2, 3)
        >>> grid = pv.RectilinearGrid(xrng, yrng, zrng)
        >>> grid.plot()

        Now, generate the tetrahedra plot in the exploded view of the cell.

        >>> tet_grid = grid.to_tetrahedra()
        >>> tet_grid.explode(factor=0.5).plot(show_edges=True)

        Take the same grid but divide the first cell into 5 cells and the other
        cell into 12 tetrahedrons per cell.

        >>> tet_grid = grid.to_tetrahedra(mixed=[5, 12])
        >>> tet_grid.explode(factor=0.5).plot(show_edges=True)

        """
        alg = _vtk.vtkRectilinearGridToTetrahedra()
        alg.SetRememberVoxelId(pass_cell_ids or pass_data)
        # The filter reads 5 or 12 from the active cell scalars, so name the array on a copy
        mesh = self
        valid_mixed = _validate_mixed(mixed=mixed, n_cells=self.n_cells)  # type: ignore[mypy:attr-defined, ty:missing-attribute]
        if valid_mixed is not False:
            if isinstance(valid_mixed, str):
                mesh = self.copy(deep=False)  # type: ignore[mypy:attr-defined, ty:missing-attribute]
                mesh.cell_data.active_scalars_name = valid_mixed
            elif isinstance(valid_mixed, np.ndarray):
                mesh = self.copy(deep=False)  # type: ignore[mypy:attr-defined, ty:missing-attribute]
                mesh.cell_data['_MIXED_CELLS_'] = valid_mixed
                mesh.cell_data.active_scalars_name = '_MIXED_CELLS_'
            elif self.cell_data.active_scalars_name is None:  # type: ignore[mypy:attr-defined, ty:missing-attribute]
                msg = (
                    '`mixed=True` reads the active cell scalars to choose 5 or 12 tetrahedra '
                    'per cell, but this grid has no active cell scalars.'
                )
                raise ValueError(msg)
            alg.SetTetraPerCellTo5And12()
        else:
            if tetra_per_cell not in [5, 6, 12]:
                msg = f'`tetra_per_cell` should be either 5, 6, or 12, not {tetra_per_cell}'
                raise ValueError(msg)

            # Edge case causing a seg-fault where grid is flat in one dimension
            # See: https://gitlab.kitware.com/vtk/vtk/-/issues/18650
            if 1 in self.dimensions and tetra_per_cell == 12:  # type: ignore[mypy:attr-defined, ty:missing-attribute]
                msg = (
                    'Cannot split cells into 12 tetrahedrals when at least '
                    f'one dimension is 1. Dimensions are {self.dimensions}.'  # type: ignore[mypy:attr-defined, ty:missing-attribute]
                )
                raise RuntimeError(msg)

            alg.SetTetraPerCell(tetra_per_cell)

        alg.SetInputData(mesh)
        _update_alg(alg, progress_bar=progress_bar, message='Converting to tetrahedra')
        out = _get_output(alg, output_type=pv.UnstructuredGrid)

        if pass_data:
            # algorithm stores original cell ids in active scalars
            # this does not preserve active scalars, but we need to
            # keep active scalars until they are renamed
            voxel_ids = np.asarray(out.cell_data.active_scalars)
            for name in self.cell_data:  # type: ignore[mypy:attr-defined, ty:missing-attribute]
                if name != out.cell_data.active_scalars_name:
                    out[name] = self.cell_data[name][out.cell_data.active_scalars]  # type: ignore[mypy:attr-defined, ty:missing-attribute]

            # Interpolate onto the center point added to every cell split into 12
            centers = split = None
            if self.point_data and out.n_points > self.n_points:  # type: ignore[mypy:attr-defined, ty:missing-attribute]
                split = np.flatnonzero(
                    np.bincount(voxel_ids, minlength=self.n_cells) == 12  # type: ignore[mypy:attr-defined, ty:missing-attribute]
                )
                centers = self.point_data_to_cell_data()  # type: ignore[mypy:attr-defined, ty:missing-attribute]
            for name in self.point_data:  # type: ignore[mypy:attr-defined, ty:missing-attribute]
                values = self.point_data[name]  # type: ignore[mypy:attr-defined, ty:missing-attribute]
                if centers is not None:
                    values = np.concatenate((values, centers.cell_data[name][split]))
                out[name] = values

        if alg.GetRememberVoxelId():
            # original cell_ids are not named and are the active scalars
            voxel_ids_name = out.cell_data.active_scalars_name
            if voxel_ids_name is None:  # pragma: no cover
                msg = 'The tetrahedralized grid has no voxel ids.'
                raise MissingDataError(msg)
            out.cell_data.set_array(out.cell_data.pop(voxel_ids_name), 'vtkOriginalCellIds')

        if pass_data:
            # Adding the arrays made the first of each active, so the input's choice is restored
            _copy_active_attributes(self, out)  # type: ignore[mypy:arg-type, ty:invalid-argument-type]

        return out
