"""Reorder the cells of reflected meshes so they keep their orientation."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import numpy as np

import pyvista as pv
from pyvista import _vtk
from pyvista._warn_external import warn_external
from pyvista.core._structured_data import _extent_from
from pyvista.core._vtk_utilities import _SUPPORTS_POLYHEDRON_FACE_CELL_ARRAYS
from pyvista.core.celltype import CellType
from pyvista.core.filters import _update_alg

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from pyvista import DataSet
    from pyvista import ExplicitStructuredGrid
    from pyvista import ImageData
    from pyvista import RectilinearGrid
    from pyvista import StructuredGrid
    from pyvista import UnstructuredGrid

# Cells that the VTK reflection filters reorder into invalid cells
_UNORDERED_TYPES = (
    CellType.TRIANGLE_STRIP,
    CellType.BIQUADRATIC_TRIANGLE,
    CellType.QUADRATIC_POLYGON,
)


def _reversed_order(cell_type: int, size: int) -> NDArray[np.intp]:
    """Return the order of a cell's points that reverses a biquadratic triangle or polygon."""
    if cell_type == CellType.BIQUADRATIC_TRIANGLE:
        return np.array([0, 2, 1, 5, 4, 3, 6])
    # Reverse the corners from the first, then the edge midpoints between them
    n_corners = size // 2
    return np.concatenate((-np.arange(n_corners) % n_corners, size - 1 - np.arange(n_corners)))


def _restore_cells(reordered: UnstructuredGrid, mesh: UnstructuredGrid) -> None:
    """Give cells of the restored types the mesh's points, reversed for the quadratic types."""
    if mesh.distinct_cell_types.isdisjoint(_RESTORED_TYPES):
        return
    celltypes = mesh.celltypes
    restored = np.isin(celltypes, _RESTORED_TYPES)
    offsets = mesh.cell_offsets
    sizes = np.diff(offsets)
    connectivity = mesh.cell_connectivity.copy()
    # Cells of every other type keep their size, so they fill the same places
    others = ~np.repeat(restored, sizes)
    reordered_others = ~np.repeat(restored, np.diff(reordered.cell_offsets))
    connectivity[others] = reordered.cell_connectivity[reordered_others]
    # Triangle strips keep the order of their points: one with an even number of points
    # cannot be flipped without a repeated point, so none are, to keep them all alike
    for cell_type in (CellType.BIQUADRATIC_TRIANGLE, CellType.QUADRATIC_POLYGON):
        ids = np.flatnonzero(celltypes == cell_type)
        for size in np.unique(sizes[ids]):
            rows = offsets[ids[sizes[ids] == size], np.newaxis] + np.arange(size)
            connectivity[rows] = connectivity[rows[:, _reversed_order(cell_type, int(size))]]
    # The cell array is replaced in place, which keeps the faces of polyhedra
    reordered.GetCells().DeepCopy(pv.CellArray.from_arrays(offsets, connectivity))


# Cells that are only valid with their edges along the axes
_AXIS_ALIGNED_TYPES = (CellType.VOXEL, CellType.PIXEL)

# Cells that keep the mesh's order of points when the VTK filter reorders the others
_RESTORED_TYPES = (*_UNORDERED_TYPES, *_AXIS_ALIGNED_TYPES)

# Size of a matrix component, relative to the largest of its axis, below which it is rounding
_AXIS_RTOL = float(np.finfo(np.float32).eps)

# Largest difference between the scores of two reorders that count as equally close
_TIE_ATOL = 1e-8

# Largest summed edge of an explicit grid's cells, relative to the longest, that counts as none
_NO_EDGE_RTOL = 1e-6

# The most cells of an explicit grid that are measured for its handedness
_HANDEDNESS_SAMPLE_SIZE = 512

# The cell arrays that hold the index of each cell along the axes of an explicit grid
_BLOCK_INDEX_NAMES = ('BLOCK_I', 'BLOCK_J', 'BLOCK_K')

# The source axes and signs of each reorder of three axes that mirrors them and undoes itself
_MIRROR_AXES = np.array([(0, 1, 2)] * 4 + [(0, 2, 1)] * 2 + [(1, 0, 2)] * 2 + [(2, 1, 0)] * 2)
_MIRROR_SIGNS = np.array(
    [
        (1.0, 1.0, -1.0),
        (1.0, -1.0, 1.0),
        (-1.0, 1.0, 1.0),
        (-1.0, -1.0, -1.0),
        (1.0, 1.0, 1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, 1.0),
        (-1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, -1.0),
    ]
)


def _axis_images(matrix: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Return which axes the transformation maps each axis onto, ignoring rounding error."""
    linear = np.abs(matrix[:3, :3])
    # An axis scaled to zero maps onto no axis
    return linear > _AXIS_RTOL * linear.max(axis=0)


def _keeps_axes(matrix: NDArray[np.float64]) -> bool:
    """Return whether a transformation maps each axis onto at most one axis."""
    return bool(np.all(np.count_nonzero(_axis_images(matrix), axis=0) <= 1))


def _warn_off_axis_cells(mesh: UnstructuredGrid, matrix: NDArray[np.float64]) -> None:
    """Warn if a transformation puts voxels or pixels off the axes."""
    if _keeps_axes(matrix) or mesh.distinct_cell_types.isdisjoint(_AXIS_ALIGNED_TYPES):
        return
    msg = (
        'VOXEL or PIXEL cells are turned off the coordinate axes, where they are invalid. '
        'Downstream computations assume axis-aligned cells and return incorrect results, '
        'e.g. a wrong volume or area.\nConvert them to HEXAHEDRON and QUAD cells with '
        '`convert_axis_aligned_cells`.'
    )
    warn_external(msg, pv.InvalidMeshWarning)


def _unshare_cells(mesh: UnstructuredGrid) -> None:
    """Give the mesh its own copy of its cells, which it may share with another mesh."""
    structure = pv.UnstructuredGrid()
    structure.copy_structure(mesh)
    structure.SetPoints(_vtk.vtkPoints())
    copied = pv.UnstructuredGrid()
    copied.DeepCopy(structure)
    points = mesh.GetPoints()
    mesh.copy_structure(copied)
    mesh.SetPoints(points)


def _replace_cells(
    mesh: UnstructuredGrid, cells: pv.CellArray, celltypes: NDArray[np.uint8]
) -> None:
    """Give the mesh new cells and cell types, keeping its polyhedron faces."""
    types = _vtk.numpy_to_vtk(celltypes, deep=True)
    if _SUPPORTS_POLYHEDRON_FACE_CELL_ARRAYS:
        faces = (mesh.GetPolyhedronFaceLocations(), mesh.GetPolyhedronFaces())
        mesh.SetPolyhedralCells(types, cells, *faces)
    else:
        locations = _vtk.numpy_to_vtkIdTypeArray(
            cells.cell_offsets[:-1].astype(pv.ID_TYPE), deep=True
        )
        mesh.SetCells(types, locations, cells, mesh.GetFaceLocations(), mesh.GetFaces())


def _corner_order(
    targets: NDArray[np.intp], positive: NDArray[np.bool_], axes: list[int]
) -> NDArray[np.intp]:
    """Return the order that lists a cell's corners along x first once its axes are moved."""
    n_corners = 1 << len(axes)
    # A corner's index holds one bit for each axis, set at the upper end of that axis
    upper = (np.arange(n_corners)[:, np.newaxis] >> np.arange(len(axes))) & 1
    upper = np.where(positive[axes], upper, 1 - upper)
    moved = upper @ (1 << np.argsort(np.argsort(targets[axes])))
    order = np.empty(n_corners, dtype=int)
    order[moved] = np.arange(n_corners)
    return order


def _reorder_corners(
    connectivity: NDArray[np.integer], starts: NDArray[np.integer], order: NDArray[np.integer]
) -> None:
    """Reorder in place the corners of the cells that start at the given offsets."""
    n_corners = order.shape[-1]
    if order.ndim == 1 and len(starts) * n_corners == len(connectivity):
        # Every cell is one of these, so the connectivity is one row per cell
        connectivity[:] = connectivity.reshape(-1, n_corners)[:, order].ravel()
    elif len(starts):
        starts = starts[:, np.newaxis]
        connectivity[starts + np.arange(n_corners)] = connectivity[starts + order]


def _align_voxels_and_pixels(mesh: UnstructuredGrid, matrix: NDArray[np.float64]) -> None:
    """Reorder the corners of voxels and pixels whose axes a transformation swaps or reverses."""
    images = _axis_images(matrix)
    one_to_one = (images.sum(axis=0) == 1).all() and (images.sum(axis=1) == 1).all()
    targets = np.argmax(images, axis=0)
    positive = matrix[targets, range(3)] > 0
    if not one_to_one or (np.array_equal(targets, range(3)) and positive.all()):
        return
    if mesh.distinct_cell_types.isdisjoint(_AXIS_ALIGNED_TYPES):
        return
    celltypes = mesh.celltypes
    offsets = mesh.cell_offsets
    connectivity = mesh.cell_connectivity.copy()

    voxels = offsets[np.flatnonzero(celltypes == CellType.VOXEL)]
    _reorder_corners(connectivity, voxels, _corner_order(targets, positive, [0, 1, 2]))

    pixels = offsets[np.flatnonzero(celltypes == CellType.PIXEL)]
    if len(pixels):
        extent = np.ptp(np.reshape(mesh.bounds, (3, 2)), axis=1)
        flat_axis: np.intp | NDArray[np.intp]
        if np.any(extent == 0):
            # Every pixel of a flat mesh is flat along the same axis
            flat_axis = np.argmin(extent)
        else:
            # A pixel is flat along the axis that its diagonal does not span
            points = mesh.points
            diagonal = points[connectivity[pixels + 3]] - points[connectivity[pixels]]
            flat_axis = np.argmin(np.abs(diagonal), axis=1)
        orders = np.array(
            [_corner_order(targets, positive, axes) for axes in ([1, 2], [0, 2], [0, 1])]
        )
        _reorder_corners(connectivity, pixels, orders[np.argsort(targets)[flat_axis]])

    _unshare_cells(mesh)
    # The cell array is replaced in place, which keeps the faces of polyhedra
    mesh.GetCells().DeepCopy(pv.CellArray.from_arrays(offsets.copy(), connectivity))


def _warn_reflected_strips(mesh: DataSet) -> None:
    """Warn if a reflection reverses the orientation of the mesh's triangle strips."""
    if isinstance(mesh, pv.PolyData):
        has_strips = bool(mesh.n_strips)
    elif isinstance(mesh, pv.UnstructuredGrid):
        has_strips = CellType.TRIANGLE_STRIP in mesh.distinct_cell_types
    else:
        return
    if has_strips:
        msg = (
            'The reflection reverses the orientation of TRIANGLE_STRIP cells. '
            'Use `triangulate` before reflecting to preserve it.'
        )
        warn_external(msg, RuntimeWarning)


def _mirror_cells(mesh: DataSet) -> DataSet:
    """Return a reflected mesh with cells other than strips reordered to keep their orientation."""
    if isinstance(mesh, pv.PolyData):
        output = mesh._reverse_sense(
            reverse_cells=True, reverse_normals=False, inplace=False, progress_bar=False
        )
        if mesh.n_strips:
            # Triangle strips keep the order of their points, as in an unstructured grid
            output.strips = mesh.strips
        return output
    if isinstance(mesh, pv.UnstructuredGrid):
        if mesh.distinct_cell_types.issubset(_AXIS_ALIGNED_TYPES):
            # Voxels and pixels are reordered by the matrix, not by the VTK filter
            return mesh
        # Only the cells the VTK filter reorders are used, not the points it moves
        structure = pv.UnstructuredGrid()
        structure.copy_structure(mesh)
        # vtkReflectionFilter is deprecated
        axis_aligned = pv.vtk_version_info >= (9, 5)
        alg: _vtk.vtkAxisAlignedReflectionFilter | _vtk.vtkReflectionFilter
        if axis_aligned:
            alg = aligned = _vtk.vtkAxisAlignedReflectionFilter()
            # Any plane gives the same cells, since the reflected points are not used
            aligned.SetPlaneModeToXMin()
        else:
            alg = _vtk.vtkReflectionFilter()
        alg.SetInputData(structure)
        alg.SetCopyInput(False)
        # It warns about the unordered cells
        with pv.vtk_verbosity('off'), pv.VtkErrorCatcher(send_to_logging=False):
            _update_alg(alg)
        output = alg.GetOutput()
        reordered = pv.UnstructuredGrid(
            output.GetPartitionAsDataObject(0, 0) if axis_aligned else output
        )
        _restore_cells(reordered, mesh)
        points = mesh.GetPoints()
        mesh.copy_structure(reordered)
        mesh.SetPoints(points)
    return mesh


def _unit_columns(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the columns of an array as unit vectors, or zero for a column without length."""
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        # Scaling by the largest component first keeps the length within range
        scaled = vectors / np.abs(vectors).max(axis=0)
        return np.nan_to_num(scaled / np.linalg.norm(scaled, axis=0), posinf=0.0, neginf=0.0)


def _closest_mirror(
    frame: NDArray[np.float64], matrix: NDArray[np.float64], flat: NDArray[np.bool_]
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Return the source and sign of each index axis that mirror a reflected mesh's axes.

    The columns of ``frame`` are the directions of the reflected index axes, and ``flat``
    marks those with a single point. New axis ``i`` is axis ``axes[i]`` times ``signs[i]``,
    chosen to stay closest to the original axes.
    """
    units = _unit_columns(frame)
    with np.errstate(invalid='ignore', over='ignore'):
        original_units = _unit_columns(np.linalg.inv(matrix[:3, :3]) @ units)
    axes, signs = _MIRROR_AXES, _MIRROR_SIGNS
    # Entry (i, j) is how far reflected axis j points along original axis i
    alignment = original_units.T @ units
    scores = (signs * alignment[np.arange(3), axes]).sum(axis=1)
    # Reordering a flat axis changes no cell, so the other axes are the ones to mirror
    kept = np.flatnonzero(flat)
    scores[np.any((axes[:, kept] != kept) | (signs[:, kept] < 0), axis=1)] = -np.inf
    # Scores within rounding error of the best tie
    tied = scores >= scores.max() - _TIE_ATOL
    # A tie goes to the reorder whose axes point furthest along the coordinate axes
    scores = np.where(tied, (signs * units[np.arange(3), axes]).sum(axis=1), -np.inf)
    choice = np.argmax(scores >= scores.max() - _TIE_ATOL)
    return axes[choice], signs[choice]


def _reorder_block(
    array: NDArray[Any],
    dimensions: NDArray[np.integer],
    *,
    axes: NDArray[np.intp],
    signs: NDArray[np.float64],
) -> NDArray[Any]:
    """Return the array of a block of points or cells, reordered like the block's axes."""
    # Arrays are ordered with the first axis varying fastest, so the array's axes are reversed
    order = (*(2 - axes[::-1]), 3)
    flip = tuple(int(axis) for axis in 2 - np.flatnonzero(signs < 0))
    block = array.reshape(*dimensions[::-1], -1).transpose(order)
    return np.flip(block, axis=flip).reshape(array.shape)


def _reorder_structured_arrays(
    output: ImageData | RectilinearGrid | StructuredGrid,
    dimensions: tuple[int, int, int],
    *,
    axes: NDArray[np.intp],
    signs: NDArray[np.float64],
) -> None:
    """Reorder a structured mesh's arrays to match the reorder of its index axes."""
    if np.array_equal(axes, [0, 1, 2]) and np.all(signs > 0):
        return

    point_dimensions = np.array(dimensions)
    cell_dimensions = np.maximum(point_dimensions - 1, 1)
    for attributes, dims in (
        (output.point_data, point_dimensions),
        (output.cell_data, cell_dimensions),
    ):
        for name, array in attributes.items():
            attributes[name] = _reorder_block(array, dims, axes=axes, signs=signs)


def _mirrored_axes(
    frame: NDArray[np.float64],
    matrix: NDArray[np.float64],
    dimensions: tuple[int, int, int],
    *,
    right_handed: bool,
) -> tuple[NDArray[np.intp], NDArray[np.float64]] | None:
    """Return the reorder of a reflected mesh's index axes that keeps it valid.

    The columns of ``frame`` are the directions of the reflected index axes. Nothing is
    returned for a mesh that needs no reorder.
    """
    flat = np.array(dimensions) == 1
    # A line has no orientation, and a mesh that was left-handed is right-handed once reflected
    if np.count_nonzero(flat) > 1 or (right_handed and not flat.any()):
        return None
    axes, signs = _closest_mirror(frame, matrix, flat)
    if flat.any() and np.linalg.det(_unit_columns(frame)[:, axes] * signs) < 0:
        # Reversing the flat axis of an image makes its direction matrix right-handed
        signs = np.where(flat, -1.0, signs)
    return axes, signs


def _has_right_handed_cells(block: NDArray[np.float64]) -> bool:
    """Return whether the cells of a block of points ordered ``(k, j, i)`` are right-handed."""
    # A sample of the cells, as the edges along each index axis at two opposite corners
    k, j, i = (np.unique(np.linspace(0, size - 2, 8).astype(int)) for size in block.shape[:3])
    first, last = block[np.ix_(k, j, i)], block[np.ix_(k + 1, j + 1, i + 1)]
    i_edge = np.stack([block[np.ix_(k, j, i + 1)] - first, last - block[np.ix_(k + 1, j + 1, i)]])
    j_edge = np.stack([block[np.ix_(k, j + 1, i)] - first, last - block[np.ix_(k + 1, j, i + 1)]])
    k_edge = np.stack([block[np.ix_(k + 1, j, i)] - first, last - block[np.ix_(k, j + 1, i + 1)]])
    return _are_right_handed(i_edge, j_edge, k_edge)


def _are_right_handed(
    i_edge: NDArray[np.float64], j_edge: NDArray[np.float64], k_edge: NDArray[np.float64]
) -> bool:
    """Return whether edges along the three index axes of cells are right-handed as a whole."""
    # Scaling by the longest edge keeps the volumes within range
    longest = max(np.abs(i_edge).max(), np.abs(j_edge).max(), np.abs(k_edge).max()) or 1.0
    volumes = np.einsum(
        '...i,...i', np.cross(i_edge / longest, j_edge / longest), k_edge / longest
    )
    return bool(volumes.sum() > 0)


def _mirror_structured(
    output: ImageData | StructuredGrid | ExplicitStructuredGrid, matrix: NDArray[np.float64]
) -> None:
    """Reorder the index axes of a reflected structured mesh to keep its cells valid."""
    if output.n_points == 0:
        return
    if isinstance(output, pv.ExplicitStructuredGrid):
        _mirror_explicit_cells(output, matrix)
        return
    dimensions = output.dimensions
    if isinstance(output, pv.ImageData):
        frame = output.index_to_physical_matrix[:3, :3]
        right_handed = bool(np.linalg.det(_unit_columns(frame)) > 0)
    else:
        # The mean direction from the first to the last points along each index axis
        block = np.asarray(output.points).reshape(*dimensions[::-1], 3)
        frame = np.zeros((3, 3))
        for axis in range(3):
            span = np.take(block, -1, axis=2 - axis) - np.take(block, 0, axis=2 - axis)
            frame[:, axis] = span.reshape(-1, 3).mean(axis=0)
        # A grid that closes on itself has no span, so its cells give its handedness
        right_handed = min(dimensions) > 1 and _has_right_handed_cells(block)
    reorder = _mirrored_axes(frame, matrix, dimensions, right_handed=right_handed)
    if reorder is None:
        return
    axes, signs = reorder
    offset = np.array(output.offset)
    sizes = np.array(dimensions)[axes]
    extent = _extent_from(offset, sizes)
    if isinstance(output, pv.ImageData):
        # The offset is kept, so the origin moves to where the reordered index zero lies
        first = np.where(signs > 0, offset[axes] - offset, offset[axes] + sizes - 1 + offset)
        origin = np.array(output.origin) + frame[:, axes] @ first
        # Each index axis takes the spacing and direction of its source
        spacing = np.array(output.spacing)[axes]
        # Adding zero turns a negative zero into zero
        direction = output.direction_matrix[:, axes] * signs + 0.0
        output.extent = extent
        output.origin = origin
        output.spacing = spacing
        output.direction_matrix = direction
    else:
        points = _reorder_block(block.reshape(-1, 3), np.array(dimensions), axes=axes, signs=signs)
        output.extent = extent
        output.points = points
    _reorder_structured_arrays(output, dimensions, axes=axes, signs=signs)


# The place of each corner of a hexahedron along its three axes
_HEXAHEDRON_CORNERS = np.array(
    [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
)

# The corners an edge joins along each axis, for the edges at two opposite corners of a hexahedron
_HEXAHEDRON_EDGES = (((0, 1), (7, 6)), ((0, 3), (5, 6)), ((0, 4), (2, 6)))


def _sampled_cells_are_right_handed(
    points: NDArray[np.floating[Any]], hexahedra: NDArray[np.integer[Any]]
) -> bool:
    """Return whether a sample of hexahedra is right-handed as a whole."""
    n_cells = len(hexahedra)
    sample_ids = np.unique(np.linspace(0, n_cells - 1, _HANDEDNESS_SAMPLE_SIZE).astype(int))
    corners = points[hexahedra[sample_ids]].astype(float)
    # Two edges along each axis, so a cell that is collapsed at one corner still counts
    i_edges, j_edges, k_edges = (
        np.stack([corners[:, end] - corners[:, start] for start, end in edges])
        for edges in _HEXAHEDRON_EDGES
    )
    return _are_right_handed(i_edges, j_edges, k_edges)


def _summed_cell_edges(
    points: NDArray[np.floating[Any]], hexahedra: NDArray[np.integer[Any]]
) -> NDArray[np.float64]:
    """Return the edges of hexahedra summed along each index axis, one axis per column."""
    # How often each point is each corner of a cell
    counts = np.stack([np.bincount(corner, minlength=len(points)) for corner in hexahedra.T])
    # A point is added at the far end of an axis and subtracted at the near end
    weights = np.where(_HEXAHEDRON_CORNERS.T == 1, 1.0, -1.0)
    summed = ((weights @ counts) @ points).T
    # The edges cancel along an axis the cells wind around, which leaves only rounding
    lengths = np.abs(summed).max(axis=0)
    summed[:, lengths <= _NO_EDGE_RTOL * lengths.max()] = 0.0
    return summed


def _mirrored_corner_order(axes: NDArray[np.intp], signs: NDArray[np.float64]) -> list[int]:
    """Return the old corner of a hexahedron that each corner takes when its axes are reordered."""
    # Each new corner is the old corner at the same place along the old axes
    old_corners = np.empty_like(_HEXAHEDRON_CORNERS)
    old_corners[:, axes] = np.where(signs > 0, _HEXAHEDRON_CORNERS, 1 - _HEXAHEDRON_CORNERS)
    return [_HEXAHEDRON_CORNERS.tolist().index(corner) for corner in old_corners.tolist()]


def _mirror_explicit_cells(output: ExplicitStructuredGrid, matrix: NDArray[np.float64]) -> None:
    """Reorder the cells of a reflected explicit structured grid to keep them valid."""
    # Imported here to avoid a circular import
    from pyvista.core.cell import _get_connectivity_array  # noqa: PLC0415

    hexahedra = _get_connectivity_array(output.GetCells()).reshape(-1, 8)
    n_cells = len(hexahedra)
    if n_cells == 0:
        return
    points = np.asarray(output.points)
    dimensions = output.dimensions
    reorder = _mirrored_axes(
        _summed_cell_edges(points, hexahedra),
        matrix,
        dimensions,
        right_handed=_sampled_cells_are_right_handed(points, hexahedra),
    )
    if reorder is None:
        return
    axes, signs = reorder

    # The cells are reordered like a block, then the corners of each cell
    cell_dimensions = np.array(dimensions) - 1
    cell_ids = _reorder_block(np.arange(n_cells), cell_dimensions, axes=axes, signs=signs)
    # The links describe the old cells, and setting the extent resets them in place
    output.SetLinks(None)  # type: ignore[arg-type]
    # The extent setter rejects a change of dimensions
    output.SetExtent(*_extent_from(output.offset, np.array(dimensions)[axes]))
    corner_order = _mirrored_corner_order(axes, signs)
    output.SetCells(pv.CellArray.from_regular_cells(hexahedra[cell_ids][:, corner_order]))
    for name in output.cell_data.keys():
        output.cell_data[name] = output.cell_data[name][cell_ids]
    # Each cell's index along the axes, which starts at the offset
    indices = np.unravel_index(np.arange(n_cells), cell_dimensions[axes], order='F')
    for name, index, start in zip(_BLOCK_INDEX_NAMES, indices, output.offset, strict=True):
        if name in output.cell_data:
            output.cell_data[name] = (index + start).astype(output.cell_data[name].dtype)
    if 'ConnectivityFlags' in output.cell_data:
        output.compute_connectivity(inplace=True)


def _orient_structured_cells(output: StructuredGrid) -> None:
    """Reverse an index axis of a structured grid built from a left-handed grid."""
    dimensions = output.dimensions
    # Only the cells of a 3D grid have a volume that can be negative
    if min(dimensions) < 2:
        return
    block = np.asarray(output.points).reshape(*dimensions[::-1], 3)
    # Left-handed cells become right-handed when one axis is reversed, here the k axis.
    # Cells without volume are neither, and are left as they are.
    left_handed = _has_right_handed_cells(block[::-1])
    if not left_handed:
        return
    # A cast keeps the source's order of points, so a left-handed source gives cells
    # that are inside out. Reversing one index axis mirrors them without moving any.
    axes, signs = np.arange(3), np.array([-1.0, 1.0, 1.0])
    points = _reorder_block(block.reshape(-1, 3), np.array(dimensions), axes=axes, signs=signs)
    output.points = points
    _reorder_structured_arrays(output, dimensions, axes=axes, signs=signs)
