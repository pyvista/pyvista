"""Conversion of voxels and pixels to hexahedra and quads."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Literal
from typing import NoReturn
from typing import overload

import numpy as np

import pyvista as pv
from pyvista.core.celltype import CellType
from pyvista.core.utilities._reflection import _AXIS_ALIGNED_TYPES
from pyvista.core.utilities._reflection import _reorder_corners
from pyvista.core.utilities._reflection import _replace_cells

if TYPE_CHECKING:
    from pyvista import ImageData
    from pyvista import RectilinearGrid
    from pyvista import UnstructuredGrid
    from pyvista.core._typing_core._dataset_types import _UnstructuredGridType

# The corners of a pixel in the order of a quad
_QUAD_CORNERS = np.array([0, 1, 3, 2])

# The corners of a quad in the opposite order, which makes it face the other way
_REVERSED_QUAD_CORNERS = np.array([0, 3, 2, 1])

# The corners of a voxel in the order of a hexahedron
_HEXAHEDRON_CORNERS = np.array([0, 1, 3, 2, 4, 5, 7, 6])

# The corners of a mirrored voxel, with the two opposite faces of the hexahedron swapped
_MIRRORED_HEXAHEDRON_CORNERS = _HEXAHEDRON_CORNERS[[4, 5, 6, 7, 0, 1, 2, 3]]


def _is_mirrored_grid(mesh: ImageData | RectilinearGrid) -> bool:
    """Return whether the axes of an image or rectilinear grid are left-handed."""
    if isinstance(mesh, pv.ImageData):
        return bool(np.linalg.det(mesh.direction_matrix) < 0)
    return sum(axis[-1] < axis[0] for axis in (mesh.x, mesh.y, mesh.z)) % 2 == 1


# fmt: off
# ruff: disable[E501]
@overload  # UnstructuredGrid
def convert_axis_aligned_cells(mesh: _UnstructuredGridType, *, inplace: bool = ...) -> _UnstructuredGridType: ...
@overload  # ImageData, RectilinearGrid in place
def convert_axis_aligned_cells(mesh: ImageData | RectilinearGrid, *, inplace: Literal[True]) -> NoReturn: ...
@overload  # ImageData, RectilinearGrid
def convert_axis_aligned_cells(mesh: ImageData | RectilinearGrid, *, inplace: bool = ...) -> UnstructuredGrid: ...
# ruff: enable[E501]
# fmt: on
def convert_axis_aligned_cells(  # noqa: D417  # numpydoc ignore=PR01
    mesh: UnstructuredGrid | ImageData | RectilinearGrid,
    *,
    inplace: bool = False,
) -> UnstructuredGrid:
    """Convert voxels to hexahedra and pixels to quads.

    :attr:`~pyvista.CellType.VOXEL` and :attr:`~pyvista.CellType.PIXEL` cells are
    similar to :attr:`~pyvista.CellType.HEXAHEDRON` and :attr:`~pyvista.CellType.QUAD`
    cells, respectively, but are assumed to be aligned with the coordinate axes. This
    assumption makes computations with voxels and pixels faster than with their more
    general counterparts.

    The assumption always holds for an axis-aligned :class:`~pyvista.ImageData` or
    :class:`~pyvista.RectilinearGrid`, but it can break when these cells are stored in
    an :class:`~pyvista.UnstructuredGrid`. A rotation or a reflection, for example,
    turns the cells off the axes or mirrors them. The cells are then invalid, and
    downstream filters and properties return incorrect results without an error. The
    :attr:`~pyvista.DataSet.volume` is incorrect, for example.

    Use this filter in pipelines where an :class:`~pyvista.ImageData` or
    :class:`~pyvista.RectilinearGrid` is first filtered into an
    :class:`~pyvista.UnstructuredGrid`, such as with
    :meth:`~pyvista.DataSetFilters.threshold`, and is then transformed, such as with
    :meth:`~pyvista.DataObjectFilters.transform`. Hexahedra and quads can take any
    orientation.

    This filter is available for :class:`~pyvista.UnstructuredGrid`,
    :class:`~pyvista.ImageData` and :class:`~pyvista.RectilinearGrid` meshes, which are
    the mesh types that can have these cells.

    - An :class:`~pyvista.UnstructuredGrid` keeps its other cells as they are.
    - An :class:`~pyvista.ImageData` or :class:`~pyvista.RectilinearGrid` is cast to
      an :class:`~pyvista.UnstructuredGrid`, and is valid for any
      :attr:`~pyvista.ImageData.direction_matrix`.

    The points, cells, and arrays stay in the same order. Voxels that are mirrored,
    for example by a reflection, are converted to hexahedra with a positive volume.

    .. note::
        Converting an :class:`~pyvista.ImageData` or :class:`~pyvista.RectilinearGrid`
        directly, and converting the output of its
        :meth:`~pyvista.DataSet.cast_to_unstructured_grid`, give the same cells with
        the same points, but a cell may list its points in a different order. Both
        results are valid. Converting a flat image or rectilinear grid directly also
        keeps the side its cells face, which :attr:`~pyvista.CellType.PIXEL` cells
        cannot store.

    .. note::
        Converting an image before extracting cells from it, for example with
        :meth:`~pyvista.DataSetFilters.threshold`, is faster when most of the cells
        are kept, unless its :attr:`~pyvista.ImageData.direction_matrix` mirrors the
        image. Converting afterward is faster when few cells are kept.

    .. versionadded:: 0.50

    Parameters
    ----------
    inplace : bool, default: False
        If ``True`` the mesh is updated in-place, otherwise a copy is returned.
        Only an :class:`~pyvista.UnstructuredGrid` can be updated in-place.

    Returns
    -------
    pyvista.UnstructuredGrid
        Mesh with hexahedra and quads in place of voxels and pixels.

    Raises
    ------
    TypeError
        If ``inplace`` is ``True`` and the mesh is not an
        :class:`~pyvista.UnstructuredGrid`.

    See Also
    --------
    pyvista.Grid.to_hexahedra
    pyvista.Grid.to_quads
    pyvista.DataSet.cast_to_unstructured_grid
    pyvista.UnstructuredGrid.linear_copy

    Examples
    --------
    Convert the voxels of an unstructured grid.

    >>> import pyvista as pv
    >>> grid = pv.ImageData(dimensions=(3, 3, 3)).cast_to_unstructured_grid()
    >>> grid.distinct_cell_types
    {<CellType.VOXEL: 11>}
    >>> converted = grid.convert_axis_aligned_cells()
    >>> converted.distinct_cell_types
    {<CellType.HEXAHEDRON: 12>}

    Threshold an image. The output is an :class:`~pyvista.UnstructuredGrid` with one
    voxel of unit volume for each cell that is kept.

    >>> from pyvista import examples
    >>> image = examples.load_uniform()
    >>> voxels = image.threshold(100)
    >>> voxels.n_cells
    311
    >>> voxels.volume
    311.0

    Rotate the voxels off the axes. This emits an
    :class:`~pyvista.InvalidMeshWarning`, which is ignored here, and the volume is no
    longer correct.

    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter('ignore', pv.InvalidMeshWarning)
    ...     rotated = voxels.rotate_z(45)
    >>> print(f'{rotated.volume:.1f}')
    155.5

    Convert the voxels before the rotation instead. There is no warning, and the
    volume is unchanged.

    >>> rotated = voxels.convert_axis_aligned_cells().rotate_z(45)
    >>> print(f'{rotated.volume:.1f}')
    311.0

    Convert an :class:`~pyvista.ImageData` that is turned off the axes directly.

    >>> image = pv.ImageData(dimensions=(3, 3, 3)).rotate_z(30)
    >>> grid = image.convert_axis_aligned_cells()
    >>> grid.distinct_cell_types
    {<CellType.HEXAHEDRON: 12>}
    >>> grid.validate_mesh().is_valid
    True

    """
    if isinstance(mesh, pv.UnstructuredGrid):
        output = mesh if inplace else mesh.copy()
    elif inplace:
        msg = (
            f'Cannot use inplace=True for {type(mesh).__name__} input. Only '
            f'UnstructuredGrid inputs can be converted in place.'
        )
        raise TypeError(msg)
    elif not (mirrored := _is_mirrored_grid(mesh)) or mesh.dimensionality < 3:
        # The structured cast keeps the order of a grid that is flat or not mirrored
        output = mesh.cast_to_structured_grid().cast_to_unstructured_grid()
        fixed_precision = pv.global_config.points_dtype in ('float32', 'float64')
        if isinstance(mesh, pv.RectilinearGrid) and not fixed_precision:
            # The structured cast makes the points of a single precision grid double
            precision = np.result_type(mesh.x, mesh.y, mesh.z)
            if output.points.dtype != precision:
                output.points = output.points.astype(precision)
        if mirrored and CellType.QUAD in output.distinct_cell_types:
            # Quads face along the third axis of the grid, which mirroring an axis reverses
            connectivity = output.cell_connectivity.copy()
            _reorder_corners(connectivity, output.cell_offsets[:-1], _REVERSED_QUAD_CORNERS)
            cells = pv.CellArray.from_arrays(output.cell_offsets, connectivity)
            _replace_cells(output, cells, output.celltypes)
        return output
    else:
        # Cast without the warning about cells off the axes, since they are converted below
        output = mesh._cast_to_unstructured_grid()
    if output.distinct_cell_types.isdisjoint(_AXIS_ALIGNED_TYPES):
        return output

    celltypes = output.celltypes
    offsets = output.cell_offsets
    connectivity = output.cell_connectivity.copy()
    converted_types = celltypes.copy()
    pixels = np.flatnonzero(celltypes == CellType.PIXEL)
    voxels = np.flatnonzero(celltypes == CellType.VOXEL)
    converted_types[pixels] = CellType.QUAD
    converted_types[voxels] = CellType.HEXAHEDRON
    _reorder_corners(connectivity, offsets[pixels], _QUAD_CORNERS)

    starts = offsets[voxels]
    if isinstance(mesh, pv.RectilinearGrid):
        # The cast keeps the corner order of a rectilinear grid, which is mirrored here
        mirrored_voxels = np.full(len(starts), fill_value=True)
    else:
        # The voxels of an image all have the same handedness
        checked = starts if isinstance(mesh, pv.UnstructuredGrid) else starts[:1]
        points = np.asarray(output.points)
        origin, i_end, j_end, k_end = (
            points.take(connectivity.take(checked + corner), axis=0) for corner in (0, 1, 2, 4)
        )
        # A voxel is mirrored when the three edges at its first corner are left-handed
        normal = np.cross(i_end - origin, j_end - origin)
        mirrored_voxels = np.einsum('ij,ij->i', normal, k_end - origin) < 0
        if checked is not starts:
            mirrored_voxels = np.full(len(starts), mirrored_voxels.any())
    _reorder_corners(connectivity, starts[~mirrored_voxels], _HEXAHEDRON_CORNERS)
    _reorder_corners(connectivity, starts[mirrored_voxels], _MIRRORED_HEXAHEDRON_CORNERS)

    _replace_cells(output, pv.CellArray.from_arrays(offsets, connectivity), converted_types)
    return output
