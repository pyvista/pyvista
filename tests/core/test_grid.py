from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING
from typing import get_args
import weakref

from hypothesis import given
from hypothesis import strategies as st
import numpy as np
import pytest

import pyvista as pv
from pyvista import CellType
from pyvista import _vtk
from pyvista import examples
from pyvista._version import _is_deprecation_due
from pyvista.core._structured_data import _StructuredDataMixin
from pyvista.core._typing_core import _StructuredDataSet
from pyvista.core._vtk_utilities import _SUPPORTS_FIXED_SIZE_STORAGE
from pyvista.core.errors import AmbiguousDataError
from pyvista.core.errors import CellSizeError
from pyvista.core.errors import MissingDataError
from pyvista.examples import cells

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

test_path = str(Path(__file__).resolve().parent)

# must be manually set until pytest adds parametrize with fixture feature
HEXBEAM_CELLS_BOOL = np.ones(40, dtype=bool)  # matches hexbeam.n_cells == 40
STRUCTGRID_CELLS_BOOL = np.ones(729, dtype=bool)  # struct_grid.n_cells == 729
STRUCTGRID_POINTS_BOOL = np.ones(1000, dtype=bool)  # struct_grid.n_points == 1000


def test_volume(hexbeam):
    assert hexbeam.volume > 0.0


def test_init_from_polydata(sphere):
    unstruct_grid = pv.UnstructuredGrid(sphere)
    assert unstruct_grid.n_points == sphere.n_points
    assert unstruct_grid.n_cells == sphere.n_cells
    assert np.all(unstruct_grid.celltypes == 5)
    assert len(unstruct_grid.celltypes) == sphere.n_cells


def test_init_from_structured(struct_grid):
    unstruct_grid = pv.UnstructuredGrid(struct_grid)
    assert unstruct_grid.points.shape[0] == struct_grid.x.size
    assert np.all(unstruct_grid.celltypes == 12)
    assert len(unstruct_grid.celltypes) == struct_grid.n_cells


def test_init_from_unstructured(hexbeam):
    grid = pv.UnstructuredGrid(hexbeam, deep=True)
    grid.points += 1
    assert not np.any(grid.points == hexbeam.points)

    grid = pv.UnstructuredGrid(hexbeam)
    grid.points += 1
    assert np.array_equal(grid.points, hexbeam.points)


def test_init_from_numpy_arrays():
    cells = [[8, 0, 1, 2, 3, 4, 5, 6, 7], [8, 8, 9, 10, 11, 12, 13, 14, 15]]
    cells = np.array(cells).ravel()
    cell_type = np.array([CellType.HEXAHEDRON, CellType.HEXAHEDRON])
    cell1 = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        dtype=np.float32,
    )

    cell2 = np.array(
        [
            [0, 0, 2],
            [1, 0, 2],
            [1, 1, 2],
            [0, 1, 2],
            [0, 0, 3],
            [1, 0, 3],
            [1, 1, 3],
            [0, 1, 3],
        ],
        dtype=np.float32,
    )

    points = np.vstack((cell1, cell2))
    grid = pv.UnstructuredGrid(cells, cell_type, points)

    assert grid.number_of_points == 16
    assert grid.number_of_cells == 2


def test_init_bad_input():
    with pytest.raises(TypeError, match='Cannot work with input type'):
        pv.UnstructuredGrid(np.array(1))

    with pytest.raises(TypeError, match=r'points must have real numbers.'):
        pv.UnstructuredGrid(np.array([2, 0, 1]), np.array(1), 'woa')

    rnd_generator = np.random.default_rng()
    points = rnd_generator.random((4, 3))
    celltypes = [pv.CellType.TETRA]
    cells = np.array([5, 0, 1, 2, 3])

    match = re.escape(
        'Cell array size is invalid. Size (5) does not match expected size (6). This is likely due to invalid connectivity array.'  # noqa: E501
    )
    with pytest.raises(CellSizeError, match=match):
        pv.UnstructuredGrid(cells, celltypes, points)

    with pytest.raises(TypeError, match='requires the following arrays'):
        pv.UnstructuredGrid(*range(5))

    with pytest.raises(TypeError, match=r'All input types must be sequences.'):
        pv.UnstructuredGrid(*range(3))


def test_check_consistency_raises(mocker: MockerFixture):
    mocker.patch.object(pv.UnstructuredGrid, 'n_cells')
    mocker.patch.object(pv.UnstructuredGrid, 'celltypes')

    grid = pv.UnstructuredGrid()

    with pytest.raises(ValueError):  # noqa: PT011
        grid._check_for_consistency()


def create_hex_example():
    cells = np.array([8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 10, 11, 12, 13, 14, 15])
    cell_type = np.array([CellType.HEXAHEDRON, CellType.HEXAHEDRON], np.int32)

    cell1 = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        dtype=np.float32,
    )

    cell2 = np.array(
        [
            [0, 0, 2],
            [1, 0, 2],
            [1, 1, 2],
            [0, 1, 2],
            [0, 0, 3],
            [1, 0, 3],
            [1, 1, 3],
            [0, 1, 3],
        ],
        dtype=np.float32,
    )

    points = np.vstack((cell1, cell2))
    return cells, cell_type, points


def test_init_from_arrays():
    cells, cell_type, points = create_hex_example()
    grid = pv.UnstructuredGrid(cells, cell_type, points, deep=False)

    assert grid.n_cells == 2
    assert np.allclose(cells, grid.cells)
    assert np.allclose(grid.cell_connectivity, np.arange(16))

    # grid.cells is not mutable
    assert not grid.cells.flags['WRITEABLE']

    # but attribute can be set
    new_cells = [8, 0, 1, 2, 3, 4, 5, 6, 7]
    grid.cells = [8, 0, 1, 2, 3, 4, 5, 6, 7]
    assert np.allclose(grid.cells, new_cells)


@pytest.mark.parametrize('multiple_cell_types', [False, True])
@pytest.mark.parametrize('flat_cells', [False, True])
def test_init_from_dict(multiple_cell_types, flat_cells):
    # Try mixed construction
    vtk_cell_format, cell_type, points = create_hex_example()

    offsets = np.array([0, 8, 16])
    cells_hex = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]])
    input_cells_dict = {CellType.HEXAHEDRON: cells_hex}

    if multiple_cell_types:
        cells_quad = np.array([[16, 17, 18, 19]])

        cell3 = np.array([[0, 0, -1], [1, 0, -1], [1, 1, -1], [0, 1, -1]])

        points = np.vstack((points, cell3))
        input_cells_dict[CellType.QUAD] = cells_quad

        # Update expected vtk cell arrays
        vtk_cell_format = np.concatenate([vtk_cell_format, [4], np.squeeze(cells_quad)])
        offsets = np.concatenate([offsets, [20]])
        cell_type = np.concatenate([cell_type, [CellType.QUAD]])

    if flat_cells:
        input_cells_dict = {k: v.reshape([-1]) for k, v in input_cells_dict.items()}

    grid = pv.UnstructuredGrid(input_cells_dict, points, deep=False)

    assert np.all(grid.cell_offsets == offsets)
    assert grid.n_cells == (3 if multiple_cell_types else 2)
    if not multiple_cell_types and _SUPPORTS_FIXED_SIZE_STORAGE:
        assert grid.GetCells().IsStorageFixedSize()
    assert np.all(grid.cells == vtk_cell_format)
    assert np.allclose(
        grid.cell_connectivity,
        (np.arange(20) if multiple_cell_types else np.arange(16)),
    )

    # Now fetch the arrays
    output_cells_dict = grid.cells_dict

    assert np.all(
        output_cells_dict[CellType.HEXAHEDRON].reshape([-1])
        == input_cells_dict[CellType.HEXAHEDRON].reshape([-1]),
    )

    if multiple_cell_types:
        assert np.all(
            output_cells_dict[CellType.QUAD].reshape([-1])
            == input_cells_dict[CellType.QUAD].reshape([-1]),
        )

    # Test for some errors
    # Invalid index (<0)
    input_cells_dict[CellType.HEXAHEDRON] -= 1

    with pytest.raises(ValueError):  # noqa: PT011
        pv.UnstructuredGrid(input_cells_dict, points, deep=False)

    # Restore
    input_cells_dict[CellType.HEXAHEDRON] += 1

    # Invalid index (>= nr_points)
    input_cells_dict[CellType.HEXAHEDRON].flat[0] = points.shape[0]

    with pytest.raises(ValueError):  # noqa: PT011
        pv.UnstructuredGrid(input_cells_dict, points, deep=False)

    input_cells_dict[CellType.HEXAHEDRON] -= 1

    # Incorrect size
    with pytest.raises(ValueError):  # noqa: PT011
        pv.UnstructuredGrid(
            {CellType.HEXAHEDRON: cells_hex.reshape([-1])[:-1]}, points, deep=False
        )

    # Unknown cell type
    with pytest.raises(ValueError):  # noqa: PT011
        pv.UnstructuredGrid({255: cells_hex}, points, deep=False)

    # Dynamic sizes cell type
    with pytest.raises(ValueError):  # noqa: PT011
        pv.UnstructuredGrid({CellType.POLYGON: cells_hex.reshape([-1])}, points, deep=False)

    # Non-integer arrays
    with pytest.raises(ValueError):  # noqa: PT011
        pv.UnstructuredGrid(
            {CellType.HEXAHEDRON: cells_hex.reshape([-1])[:-1].astype(np.float32)},
            points,
        )

    # Invalid point dimensions
    with pytest.raises(ValueError):  # noqa: PT011
        pv.UnstructuredGrid(input_cells_dict, points[..., :-1])


def test_init_from_dict_variable_length():
    rng = np.random.default_rng(seed=0)

    # Higher-order Lagrange triangle (TRI10): its point count is data-defined, so a
    # 2D [N, D] array sets D points per cell. This is the case from issue #8628.
    points = rng.normal(size=(10, 3))
    conn = np.arange(10).reshape(1, 10)
    grid = pv.UnstructuredGrid({CellType.LAGRANGE_TRIANGLE: conn}, points)
    assert grid.n_cells == 1
    assert grid.celltypes[0] == CellType.LAGRANGE_TRIANGLE
    assert grid.get_cell(0).n_points == 10
    assert np.all(grid.cells_dict[CellType.LAGRANGE_TRIANGLE] == conn)
    if _SUPPORTS_FIXED_SIZE_STORAGE:
        assert grid.GetCells().IsStorageFixedSize()

    # Ragged polygons (a triangle and a pentagon) passed as a sequence of index
    # arrays of differing length, and the resulting mesh has the expected geometry.
    square = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    grid = pv.UnstructuredGrid({CellType.POLYGON: [np.arange(4)]}, square)
    assert grid.n_cells == 1
    assert grid.extract_surface(algorithm='dataset_surface').area == pytest.approx(1.0)

    # A single dict mixing a fixed-size and a variable-size, ragged cell type.
    points = rng.normal(size=(13, 3))
    triangle = np.array([[0, 1, 2]])
    polygons = [np.array([3, 4, 5, 6]), np.array([7, 8, 9, 10, 11, 12])]
    grid = pv.UnstructuredGrid(
        {CellType.TRIANGLE: triangle, CellType.POLYGON: polygons},
        points,
    )
    assert grid.n_cells == 3
    out = grid.cells_dict
    assert np.all(out[CellType.TRIANGLE] == triangle)
    assert isinstance(out[CellType.POLYGON], list)
    assert np.all(out[CellType.POLYGON][0] == polygons[0])
    assert np.all(out[CellType.POLYGON][1] == polygons[1])

    # POLYHEDRON is defined by faces, not a point list, so it is rejected.
    with pytest.raises(ValueError, match='POLYHEDRON'):
        pv.UnstructuredGrid({CellType.POLYHEDRON: [np.arange(4)]}, points)

    # A flat 1D array is ambiguous for a variable-length cell type.
    with pytest.raises(ValueError, match='data-defined number of points'):
        pv.UnstructuredGrid({CellType.POLYGON: np.arange(5)}, points)

    # Out-of-range and negative indices are validated for variable-length cells too.
    with pytest.raises(ValueError, match='Non-valid index'):
        pv.UnstructuredGrid({CellType.POLYGON: [np.array([0, 1, 99])]}, points)
    with pytest.raises(ValueError, match='Non-valid index'):
        pv.UnstructuredGrid({CellType.POLYGON: np.array([[0, 1, -1]])}, points)

    # Each ragged cell must be a non-empty 1D integer array; an empty cell is rejected.
    with pytest.raises(ValueError, match='non-empty 1D array'):
        pv.UnstructuredGrid({CellType.POLYGON: [np.array([], dtype=int)]}, points)
    with pytest.raises(ValueError, match='non-empty 1D array'):
        pv.UnstructuredGrid({CellType.POLYGON: [np.array([0.0, 1.0, 2.0])]}, points)

    # timedelta64 is an integer subtype, so it is accepted like int.
    grid = pv.UnstructuredGrid({CellType.POLYGON: [np.array([0, 1, 2], dtype='m8[s]')]}, points)
    assert grid.get_cell(0).point_ids == [0, 1, 2]

    # A 2D [N, D] integer array is N cells of D points each, also alongside other types.
    cells = {
        CellType.POLYGON: np.array([[0, 1, 2, 3], [1, 2, 3, 4]]),
        CellType.TRIANGLE: np.array([[0, 1, 2]]),
    }
    grid = pv.UnstructuredGrid(cells, points)
    assert grid.celltypes.tolist() == [CellType.POLYGON, CellType.POLYGON, CellType.TRIANGLE]
    assert grid.get_cell(1).point_ids == [1, 2, 3, 4]


@pytest.mark.parametrize(
    'stream',
    [
        pytest.param([], id='empty'),
        pytest.param([0], id='zero-faces'),
        pytest.param([-1], id='negative-faces'),
        pytest.param([1], id='missing-face-size'),
        pytest.param([1, -1], id='negative-face-size'),
        pytest.param([1, 4, 0, 1, 2], id='truncated-face'),
        pytest.param([2, 3, 0, 1, 2], id='too-many-faces'),
        pytest.param([1, 3, 0, 1, 2, 0], id='trailing-data'),
        pytest.param([3, 0, 2, 1, 3, 0, 1, 3, 3, 0, 3, 2, 3, 1, 2, 3], id='missing-face-count'),
    ],
)
def test_init_polyhedron_invalid_face_stream(stream, mocker: MockerFixture):
    set_cells = mocker.patch.object(pv.UnstructuredGrid, 'SetCells')
    with pytest.raises(CellSizeError, match=r'Invalid polyhedron face stream for cell 0'):
        pv.UnstructuredGrid([len(stream), *stream], [CellType.POLYHEDRON], np.zeros((4, 3)))
    set_cells.assert_not_called()


@pytest.mark.parametrize('cell_index', [0, 1, 2])
def test_init_polyhedron_invalid_face_stream_in_mixed_grid(cell_index, mocker: MockerFixture):
    cells = [[4, 0, 1, 2, 3] for _ in range(3)]
    cells[cell_index] = [4, 1, 3, 0, 1]
    celltypes = [CellType.TETRA] * 3
    celltypes[cell_index] = CellType.POLYHEDRON
    set_cells = mocker.patch.object(pv.UnstructuredGrid, 'SetCells')
    with pytest.raises(CellSizeError, match=f'polyhedron face stream for cell {cell_index}'):
        pv.UnstructuredGrid([item for cell in cells for item in cell], celltypes, np.zeros((4, 3)))
    set_cells.assert_not_called()


def test_init_second_polyhedron_invalid_face_stream(mocker: MockerFixture):
    faces = [3, 0, 2, 1, 3, 0, 1, 3, 3, 0, 3, 2, 3, 1, 2, 3]
    cells = [len(faces) + 1, 4, *faces, 4, 0, 1, 2, 3, 4, 1, 3, 0, 1]
    celltypes = [CellType.POLYHEDRON, CellType.TETRA, CellType.POLYHEDRON]
    set_cells = mocker.patch.object(pv.UnstructuredGrid, 'SetCells')
    with pytest.raises(CellSizeError, match='polyhedron face stream for cell 2'):
        pv.UnstructuredGrid(cells, celltypes, np.zeros((4, 3)))
    set_cells.assert_not_called()


def test_init_polyhedron_missing_face_count_real_stream(mocker: MockerFixture):
    # Faces from pyvista/pyvista#8234
    faces = [
        [21, 20, 0, 1, 4],
        [14, 15, 16],
        [14, 15, 4, 1, 7, 8, 3],
        [8, 7, 13, 11],
        [3, 8, 11, 10],
        [7, 1, 0, 2, 12, 13],
        [12, 9, 10, 11, 13],
        [9, 6, 18, 17, 16, 14, 3, 10],
        [2, 5, 6, 9, 12],
        [17, 21, 4, 15, 16],
        [0, 20, 19, 5, 2],
        [20, 21, 17, 18, 19],
        [19, 18, 6, 5],
    ]
    stream = [value for face in faces for value in [len(face), *face]]
    points = np.zeros((22, 3))
    grid = pv.UnstructuredGrid(
        [len(stream) + 1, len(faces), *stream], [CellType.POLYHEDRON], points
    )
    assert grid.get_cell(0).n_faces == len(faces)

    set_cells = mocker.patch.object(pv.UnstructuredGrid, 'SetCells')
    with pytest.raises(CellSizeError, match=r'polyhedron.*face'):
        pv.UnstructuredGrid([len(stream), *stream], [CellType.POLYHEDRON], points)
    set_cells.assert_not_called()


@pytest.mark.parametrize('column_vector', [True, False])
@pytest.mark.parametrize('polyhedron_first', [True, False])
def test_init_multiple_polyhedra_with_other_cells(polyhedron_first, column_vector):
    faces = [3, 0, 2, 1, 3, 0, 1, 3, 3, 0, 3, 2, 3, 1, 2, 3]
    other_faces = [3, 4, 6, 5, 3, 4, 5, 7, 3, 4, 7, 6, 3, 5, 6, 7]
    polyhedron = [len(faces) + 1, 4, *faces]
    other_polyhedron = [len(other_faces) + 1, 4, *other_faces]
    tetrahedron = [4, 0, 1, 2, 3]
    if polyhedron_first:
        connectivity = [*polyhedron, *tetrahedron, *other_polyhedron]
        celltypes = [CellType.POLYHEDRON, CellType.TETRA, CellType.POLYHEDRON]
    else:
        connectivity = [*tetrahedron, *polyhedron, *other_polyhedron]
        celltypes = [CellType.TETRA, CellType.POLYHEDRON, CellType.POLYHEDRON]
    points = np.vstack([np.zeros((4, 3)), np.ones((4, 3))])
    input_types = np.asarray(celltypes).reshape(-1, 1) if column_vector else celltypes
    grid = pv.UnstructuredGrid(connectivity, input_types, points)

    assert grid.celltypes.tolist() == celltypes
    for cell_index, cell_type in enumerate(celltypes):
        cell = grid.get_cell(cell_index)
        assert cell.type == cell_type
        assert cell.n_faces == 4
        assert set(cell.point_ids) == ({4, 5, 6, 7} if cell_index == 2 else {0, 1, 2, 3})
    assert grid.polyhedron_faces.tolist() == [*faces, *other_faces]


@pytest.mark.parametrize('shape', [(1, 2, 1), (2, 1, 1)])
def test_init_polyhedron_rejects_multicomponent_cell_types(shape, mocker: MockerFixture):
    faces = [3, 0, 2, 1, 3, 0, 1, 3, 3, 0, 3, 2, 3, 1, 2, 3]
    cells = [len(faces) + 1, 4, *faces, 4, 0, 1, 2, 3]
    celltypes = np.array([CellType.POLYHEDRON, CellType.TETRA]).reshape(shape)
    set_cells = mocker.patch.object(pv.UnstructuredGrid, 'SetCells')
    with pytest.raises(ValueError, match=r'cell_type has shape .* which is not allowed'):
        pv.UnstructuredGrid(cells, celltypes, np.zeros((4, 3)))
    set_cells.assert_not_called()


def test_init_polyhedron_scalar_cell_type():
    faces = [3, 0, 2, 1, 3, 0, 1, 3, 3, 0, 3, 2, 3, 1, 2, 3]
    cells = [len(faces) + 1, 4, *faces]
    grid = pv.UnstructuredGrid(cells, np.array(CellType.POLYHEDRON), np.zeros((4, 3)))
    assert grid.get_cell(0).type == CellType.POLYHEDRON
    assert grid.get_cell(0).n_faces == 4


@pytest.mark.parametrize('too_many_types', [True, False])
def test_init_polyhedron_cell_types_count_mismatch(too_many_types, mocker: MockerFixture):
    faces = [3, 0, 2, 1, 3, 0, 1, 3, 3, 0, 3, 2, 3, 1, 2, 3]
    polyhedron = [len(faces) + 1, 4, *faces]
    cells = polyhedron if too_many_types else [*polyhedron, 4, 0, 1, 2, 3]
    celltypes = [CellType.POLYHEDRON, CellType.TETRA] if too_many_types else [CellType.POLYHEDRON]
    set_cells = mocker.patch.object(pv.UnstructuredGrid, 'SetCells')
    with pytest.raises(ValueError, match=r'Number of cell types.*must match the number of cells'):
        pv.UnstructuredGrid(cells, celltypes, np.zeros((4, 3)))
    set_cells.assert_not_called()


def test_init_polyhedron():
    polyhedron_nodes = [
        [0.02, 0.0, 0.02],  # 17
        [0.02, 0.01, 0.02],  # 18
        [0.03, 0.01, 0.02],  # 19
        [0.035, 0.005, 0.02],  # 20
        [0.03, 0.0, 0.02],  # 21
        [0.02, 0.0, 0.03],  # 22
        [0.02, 0.01, 0.03],  # 23
        [0.03, 0.01, 0.03],  # 24
        [0.035, 0.005, 0.03],  # 25
        [0.03, 0.0, 0.03],  # 26
    ]
    nodes = np.array(polyhedron_nodes)

    polyhedron_connectivity = [
        3,
        5,
        17,
        18,
        19,
        20,
        21,
        4,
        17,
        18,
        23,
        22,
        4,
        17,
        21,
        26,
        22,
    ]
    cells = np.array([len(polyhedron_connectivity), *polyhedron_connectivity])
    cell_type = np.array([pv.CellType.POLYHEDRON])
    grid = pv.UnstructuredGrid(cells, cell_type, nodes)

    assert grid.n_cells == len(cell_type)
    assert grid.get_cell(0).type == pv.CellType.POLYHEDRON


def test_cells_dict_hexbeam_file():
    grid = pv.UnstructuredGrid(examples.hexbeamfile)
    cells = np.delete(grid.cells, np.arange(0, grid.cells.size, 9)).reshape([-1, 8])

    assert np.all(grid.cells_dict[CellType.HEXAHEDRON] == cells)


def test_cells_dict_variable_length():
    # A single polygon round-trips through the cells dict (variable-length cell type).
    cells_poly = np.concatenate([[5], np.arange(5)])
    cells_types = np.array([CellType.POLYGON])
    points = np.random.default_rng().normal(size=(5, 3))
    grid = pv.UnstructuredGrid(cells_poly, cells_types, points)

    assert np.all(grid.cells_dict[CellType.POLYGON] == np.arange(5))

    grid.celltypes[:] = 255
    # Unknown cell types
    with pytest.raises(ValueError):  # noqa: PT011
        _ = grid.cells_dict


def test_cells_dict_ragged_polygons():
    # Polygons of differing sizes come back as a list of one index array per cell.
    triangle = np.array([0, 1, 2])
    pentagon = np.array([3, 4, 5, 6, 7])
    cells = np.concatenate([[len(triangle)], triangle, [len(pentagon)], pentagon])
    cells_types = np.array([CellType.POLYGON, CellType.POLYGON])
    points = np.random.default_rng().normal(size=(8, 3))
    grid = pv.UnstructuredGrid(cells, cells_types, points)

    out = grid.cells_dict[CellType.POLYGON]
    assert isinstance(out, list)
    assert np.all(out[0] == triangle)
    assert np.all(out[1] == pentagon)


def test_cells_dict_polyhedron_raises():
    # A polyhedron is defined by its faces, not a flat point list, so reading a grid
    # that contains one back into a cells dict is rejected (mirrors the init guard).
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    face_stream = [4, 3, 0, 1, 2, 3, 0, 1, 3, 3, 0, 2, 3, 3, 1, 2, 3]
    cells = np.array([len(face_stream), *face_stream])
    cell_types = np.array([CellType.POLYHEDRON])
    grid = pv.UnstructuredGrid(cells, cell_types, points)
    assert grid.get_cell(0).type == CellType.POLYHEDRON

    with pytest.raises(ValueError, match='POLYHEDRON'):
        _ = grid.cells_dict


def test_cells_dict_empty_grid():
    grid = pv.UnstructuredGrid()
    assert grid.cells_dict == {}


def test_cells_dict_alternating_cells():
    cells = np.concatenate([[4], [1, 2, 3, 4], [3], [0, 1, 2], [4], [0, 1, 5, 6]])
    cells_types = np.array([CellType.QUAD, CellType.TRIANGLE, CellType.QUAD])
    points = np.random.default_rng().normal(size=(3 + 2 * 2, 3))
    grid = pv.UnstructuredGrid(cells, cells_types, points)

    cells_dict = grid.cells_dict

    assert np.all(grid.cell_offsets == np.array([0, 4, 7, 11]))
    assert np.all(cells_dict[CellType.QUAD] == np.array([cells[1:5], cells[-4:]]))
    assert np.all(cells_dict[CellType.TRIANGLE] == [0, 1, 2])


def test_destructor():
    ugrid = examples.load_hexbeam()
    ref = weakref.ref(ugrid)
    del ugrid
    assert ref() is None


def test_surface_indices(hexbeam):
    surf = hexbeam.extract_surface(algorithm=None)
    surf_ind = surf.point_data['vtkOriginalPointIds']
    assert np.allclose(surf_ind, hexbeam.surface_indices())


def test_extract_feature_edges(hexbeam):
    edges = hexbeam.extract_feature_edges(90, progress_bar=True)
    assert edges.n_points

    edges = hexbeam.extract_feature_edges(180, progress_bar=True)
    assert not edges.n_points


def test_triangulate_inplace(hexbeam):
    hexbeam.triangulate(inplace=True)
    assert (hexbeam.celltypes == CellType.TETRA).all()


@pytest.mark.parametrize('binary', [True, False])
@pytest.mark.parametrize('extension', pv.UnstructuredGrid._WRITERS)
def test_save(extension, binary, tmpdir, hexbeam):
    if extension == '.case':
        pytest.skip('Tests for EnSightWriter are prepared in a separate test function.')
        return

    filename = str(tmpdir.mkdir('tmpdir').join(f'tmp.{extension}'))
    if extension in pv.HDFWriter.extensions and not binary:
        with pytest.raises(
            ValueError, match=rf'\{extension} files can only be written in binary format'
        ):
            hexbeam.save(filename, binary=binary)
        return

    hexbeam.save(filename, binary=binary)

    grid = pv.UnstructuredGrid(filename)
    assert grid.cells.shape == hexbeam.cells.shape
    assert grid.points.shape == hexbeam.points.shape

    grid = pv.read(filename)
    assert grid.cells.shape == hexbeam.cells.shape
    assert grid.points.shape == hexbeam.points.shape
    assert isinstance(grid, pv.UnstructuredGrid)


@pytest.mark.parametrize('ext', ['.case', '.CASE'])
@pytest.mark.parametrize('stem', ['tmp', 'tmp.v1'])
def test_ensight_save_keeps_name(tmp_path, hexbeam, stem, ext):
    """The main file keeps its name and extension around the process number."""
    hexbeam.save(tmp_path / f'{stem}{ext}')

    cases = [path for path in tmp_path.iterdir() if path.suffix.lower() == '.case']
    assert [path.name for path in cases] == [f'{stem}.0{ext}']
    assert pv.read(cases[0])[0].n_cells == hexbeam.n_cells


@pytest.mark.parametrize('binary', [True, False])
@pytest.mark.parametrize('extension', ['.case'])
def test_ensight_save(extension, binary, tmpdir, hexbeam):
    filename = str(tmpdir.mkdir('tmpdir').join(f'tmp{extension}'))
    if not binary:
        with pytest.raises(ValueError, match=r'.case files can only be written in binary format'):
            hexbeam.save(filename, binary=binary)
        return

    hexbeam.save(filename, binary=binary)

    output_filename = list(Path(filename).parent.glob('*.case'))
    expected_pattern = re.compile(r'^tmp\.[0-9]+\.case$')

    assert len(output_filename) == 1
    assert expected_pattern.match(output_filename[0].name)
    output_filename = str(output_filename[0])

    grid = pv.MultiBlock(output_filename)['VTK Part']
    assert grid.cells.shape == hexbeam.cells.shape
    assert grid.points.shape == hexbeam.points.shape

    grid = pv.read(output_filename)['VTK Part']
    assert grid.cells.shape == hexbeam.cells.shape
    assert grid.points.shape == hexbeam.points.shape
    assert isinstance(grid, pv.UnstructuredGrid)


def test_pathlib_read_write(tmpdir, hexbeam):
    path = Path(str(tmpdir.mkdir('tmpdir').join('tmp.vtk')))
    assert not path.is_file()
    hexbeam.save(path)
    assert path.is_file()

    grid = pv.UnstructuredGrid(path)
    assert grid.cells.shape == hexbeam.cells.shape
    assert grid.points.shape == hexbeam.points.shape

    grid = pv.read(path)
    assert grid.cells.shape == hexbeam.cells.shape
    assert grid.points.shape == hexbeam.points.shape
    assert isinstance(grid, pv.UnstructuredGrid)


def test_init_bad_filename():
    filename = str(Path(test_path) / 'test_grid.py')
    with pytest.raises(IOError):  # noqa: PT011
        pv.UnstructuredGrid(filename)

    with pytest.raises(FileNotFoundError):
        pv.UnstructuredGrid('not a file')


def test_save_bad_extension():
    # Don't assert on the full list of valid extensions because plugin
    # packages registered via the ``pyvista.writers`` entry-point group
    # can extend it (e.g. pyvista_zarr adding ``.zarr``). Verify the
    # bad-extension framing and that all the built-in extensions are
    # listed; that's the contract users rely on.
    builtin_exts = ['.vtu', '.vtk']
    # ``.pv`` / ``.zvtk`` come from the optional ``pyvista-zstd`` plugin which
    # is only installed in envs that pin VTK >= 9.4 (see tox.ini).
    if importlib.util.find_spec('pyvista_zstd') is not None:
        builtin_exts.extend(['.pv', '.zvtk'])
    if pv.vtk_version_info >= (9, 4):
        builtin_exts.append('.vtkhdf')

    with pytest.raises(ValueError, match='Invalid file extension') as excinfo:
        pv.UnstructuredGrid().save('file.abc')

    message = str(excinfo.value)
    assert (
        "Invalid file extension '.abc' for data type "
        "<class 'pyvista.core.pointset.UnstructuredGrid'>" in message
    )
    for ext in builtin_exts:
        assert f"'{ext}'" in message, f'Built-in extension {ext} missing from error message'


@pytest.mark.parametrize(
    ('nonlinear_input', 'linear_output'),
    [
        (cells.QuadraticQuadrilateral(), cells.Quadrilateral()),
        (cells.QuadraticTriangle(), cells.Triangle()),
        (cells.QuadraticTetrahedron(), cells.Tetrahedron()),
        (cells.QuadraticPyramid(), cells.Pyramid()),
        (cells.QuadraticWedge(), cells.Wedge()),
        (cells.QuadraticHexahedron(), cells.Hexahedron()),
    ],
)
def test_linear_copy(nonlinear_input, linear_output):
    assert not nonlinear_input.get_cell(0).IsLinear()
    lgrid = nonlinear_input.linear_copy()
    assert lgrid.get_cell(0).IsLinear()
    assert lgrid.n_points == nonlinear_input.n_points
    assert lgrid.n_points != linear_output.n_points
    assert lgrid.n_cells == linear_output.n_cells


def test_linear_copy_surf_elem():
    cells = np.array([8, 0, 1, 2, 3, 4, 5, 6, 7, 6, 8, 9, 10, 11, 12, 13], np.int32)
    celltypes = np.array([CellType.QUADRATIC_QUAD, CellType.QUADRATIC_TRIANGLE], np.uint8)

    cell0 = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.1, 0.0],
        [1.1, 0.5, 0.0],
        [0.5, 0.9, 0.0],
        [0.1, 0.5, 0.0],
    ]

    cell1 = [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.5, 0.5, 1.0],
        [0.5, 0.0, 1.3],
        [0.7, 0.7, 1.3],
        [0.1, 0.1, 1.3],
    ]

    points = np.vstack((cell0, cell1))
    grid = pv.UnstructuredGrid(cells, celltypes, points, deep=False)
    lgrid = grid.linear_copy()

    qfilter = _vtk.vtkMeshQuality()
    qfilter.SetInputData(lgrid)
    qfilter.Update()
    qual = pv.wrap(qfilter.GetOutput())['Quality']
    assert np.allclose(qual, [1, 1.4], atol=0.01)


_NONLINEAR_CELL_TYPES = [
    cell_type for cell_type in CellType if not cell_type.is_linear and cell_type.vtk_class
]


def _corner_edges(cell):
    """Return the corner point ids of each edge of a cell, as frozensets."""
    if cell.dimension == 1:
        points = cell.points
        distances = np.linalg.norm(points[:, None] - points[None], axis=-1)
        i, j = np.unravel_index(np.argmax(distances), distances.shape)
        return {frozenset((cell.point_ids[i], cell.point_ids[j]))}
    ids, counts = np.unique(
        [pid for edge in cell.edges for pid in edge.point_ids], return_counts=True
    )
    corners = set(ids[counts > 1].tolist())
    return {frozenset(edge.point_ids) & corners for edge in cell.edges}


def _mean_normal(grid):
    """Return the unit mean cell normal of a grid's subdivided surface."""
    surface = grid.extract_surface(algorithm='dataset_surface', nonlinear_subdivision=3)
    normals = surface.compute_normals(
        cell_normals=True, point_normals=False, auto_orient_normals=False
    )['Normals']
    mean = normals.mean(axis=0)
    return mean / np.linalg.norm(mean)


def _assert_linear_copy_keeps_corners(grid):
    """Assert the linear copy of a one-cell grid keeps its corners and orientation."""
    lgrid = grid.linear_copy()
    linear_cell = lgrid.get_cell(0)
    assert linear_cell.is_linear
    assert linear_cell.dimension == grid.get_cell(0).dimension
    linear_edges = (
        {frozenset(edge.point_ids) for edge in linear_cell.edges}
        if linear_cell.dimension > 1
        else {frozenset(linear_cell.point_ids)}
    )
    assert linear_edges == _corner_edges(grid.get_cell(0))
    if linear_cell.dimension == 2:
        assert np.allclose(_mean_normal(lgrid), _mean_normal(grid))
    assert lgrid.validate_mesh('wrong_number_of_points').is_valid
    assert np.array_equal(lgrid.points, grid.points)


def test_nonlinear_cell_types_have_linear_type():
    """Test every concrete nonlinear cell type maps to a linear cell type."""
    assert _NONLINEAR_CELL_TYPES
    for cell_type in _NONLINEAR_CELL_TYPES:
        assert cell_type._linear_type is not None, cell_type.name
        assert cell_type._linear_type.is_linear


@pytest.mark.parametrize('cell_type', _NONLINEAR_CELL_TYPES, ids=lambda cell_type: cell_type.name)
def test_linear_copy_keeps_corner_points(cell_type):
    """Test each nonlinear cell type becomes the linear cell through its corners."""
    _assert_linear_copy_keeps_corners(examples.cells.generate_cell_blocks(cell_type)[0])


@pytest.mark.parametrize('cell_order', [2, 4])
@pytest.mark.parametrize(
    'make_cell',
    [
        cells.LagrangeCurve,
        cells.LagrangeTriangle,
        cells.LagrangeQuadrilateral,
        cells.LagrangeTetrahedron,
        cells.LagrangeHexahedron,
        cells.LagrangeWedge,
        cells.BezierCurve,
        cells.BezierTriangle,
        cells.BezierQuadrilateral,
        cells.BezierTetrahedron,
        cells.BezierHexahedron,
        cells.BezierWedge,
    ],
)
def test_linear_copy_higher_order(make_cell, cell_order):
    """Test Lagrange and Bezier cells of other orders become the linear cell of their corners."""
    _assert_linear_copy_keeps_corners(make_cell(cell_order=cell_order))


def _straight_sided_grid(cell_type):
    """Return a one-cell grid of a cell type whose edges are straight."""
    if cell_type == CellType.QUADRATIC_POLYGON:
        corners = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
        points = np.vstack([corners, (corners + np.roll(corners, -1, axis=0)) / 2])
        return pv.UnstructuredGrid({cell_type: np.arange(8)[None]}, points)
    grid = examples.cells.generate_cell_blocks(
        cell_type, generator='source', unsupported_action='skip'
    )[0]
    return examples.cells.generate_cell_blocks(cell_type)[0] if grid is None else grid


@pytest.mark.needs_vtk_version(9, 7, reason='Older vtk computes negative wedge volumes')
@pytest.mark.parametrize('cell_type', _NONLINEAR_CELL_TYPES, ids=lambda cell_type: cell_type.name)
def test_linear_copy_keeps_size_and_bounds(cell_type):
    """Test a straight-sided cell keeps its signed size and bounds."""
    grid = _straight_sided_grid(cell_type)
    lgrid = grid.linear_copy()

    size = ('Length', 'Area', 'Volume')[cell_type.dimension - 1]
    assert np.allclose(lgrid.compute_cell_sizes()[size], grid.compute_cell_sizes()[size])
    assert np.allclose(lgrid.get_cell(0).bounds, grid.get_cell(0).bounds)


def test_linear_copy_empty():
    """Test an empty grid stays empty."""
    lgrid = pv.UnstructuredGrid().linear_copy()
    assert lgrid.n_cells == 0


def test_linear_copy_unknown_cell_type():
    """Test a cell type unknown to CellType is kept unchanged."""
    grid = pv.UnstructuredGrid([4, 0, 1, 2, 3], [99], np.eye(4, 3))
    lgrid = grid.linear_copy()
    assert lgrid.celltypes.tolist() == [99]
    assert np.array_equal(lgrid.cell_connectivity, grid.cell_connectivity)


def test_linear_copy_mixed_cells():
    """Test a grid of mixed cell types converts each cell and keeps cell data."""
    expected = {
        CellType.QUADRATIC_TETRA: (CellType.TETRA, 4),
        CellType.QUADRATIC_POLYGON: (CellType.POLYGON, 4),
        CellType.HEXAHEDRON: (CellType.HEXAHEDRON, 8),
        CellType.BIQUADRATIC_QUAD: (CellType.QUAD, 4),
    }
    parts = [
        cells.QuadraticTetrahedron(),
        cells.QuadraticPolygon(),
        cells.Hexahedron(),
        cells.BiQuadraticQuadrilateral(),
    ]
    grid = pv.merge(parts, merge_points=False)
    grid.cell_data['ids'] = np.arange(grid.n_cells)
    lgrid = grid.linear_copy()

    assert lgrid.n_cells == len(expected)
    for i, cell_type in enumerate(grid.celltypes):
        linear_type, n_corners = expected[cell_type]
        assert lgrid.get_cell(i).type == linear_type
        assert lgrid.get_cell(i).point_ids == grid.get_cell(i).point_ids[:n_corners]
    assert lgrid.validate_mesh('wrong_number_of_points').is_valid
    assert np.array_equal(lgrid.cell_data['ids'], grid.cell_data['ids'])


@pytest.mark.parametrize('dtype', [np.int32, np.int64])
@pytest.mark.parametrize('make_cell', [cells.Hexahedron, cells.QuadraticHexahedron])
@pytest.mark.parametrize('deep', [False, True])
def test_linear_copy_storage(make_cell, dtype, deep):
    """Test the copy keeps the connectivity dtype and shares points only when shallow."""
    grid = make_cell()
    grid._replace_cell_array(
        pv.CellArray.from_arrays(
            grid.cell_offsets.astype(dtype), grid.cell_connectivity.astype(dtype)
        )
    )
    lgrid = grid.linear_copy(deep=deep)

    assert lgrid.cell_connectivity.dtype == dtype
    assert lgrid.cell_offsets.dtype == dtype
    assert not np.shares_memory(lgrid.cell_connectivity, grid.cell_connectivity)
    assert not np.shares_memory(lgrid.celltypes, grid.celltypes)
    assert np.shares_memory(lgrid.points, grid.points) == (not deep)


@pytest.mark.parametrize('deep', [True, False])
def test_linear_copy_keeps_polyhedron(deep):
    """Test polyhedron cells and their faces are kept unchanged."""
    grid = pv.merge([cells.QuadraticTetrahedron(), cells.Polyhedron()], merge_points=False)
    lgrid = grid.linear_copy(deep=deep)

    # The order of the merged cells depends on the VTK version
    tetra = grid.celltypes.tolist().index(CellType.QUADRATIC_TETRA)
    polyhedron = 1 - tetra
    assert lgrid.celltypes[tetra] == CellType.TETRA
    assert lgrid.celltypes[polyhedron] == CellType.POLYHEDRON
    assert lgrid.get_cell(tetra).point_ids == grid.get_cell(tetra).point_ids[:4]
    assert lgrid.get_cell(polyhedron).point_ids == grid.get_cell(polyhedron).point_ids
    faces = [face.point_ids for face in grid.get_cell(polyhedron).faces]
    assert [face.point_ids for face in lgrid.get_cell(polyhedron).faces] == faces
    if pv.vtk_version_info >= (9, 4):
        shared = np.shares_memory(
            lgrid.polyhedron_face_connectivity, grid.polyhedron_face_connectivity
        )
        assert shared == (not deep)


@pytest.mark.parametrize('invert', [True, False])
def test_extract_cells(hexbeam, invert):
    ind = [1, 2, 3]
    n_ind = [i for i in range(hexbeam.n_cells) if i not in ind] if invert else ind

    assert 'vtkOriginalPointIds' not in hexbeam.point_data
    assert 'vtkOriginalCellIds' not in hexbeam.cell_data

    part_beam = hexbeam.extract_cells(ind, invert=invert)
    assert part_beam.n_cells == len(n_ind)
    assert part_beam.n_points < hexbeam.n_points
    assert np.allclose(part_beam.cell_data['vtkOriginalCellIds'], n_ind)

    # should be no side effects
    assert 'vtkOriginalPointIds' not in hexbeam.point_data
    assert 'vtkOriginalCellIds' not in hexbeam.cell_data

    mask = np.zeros(hexbeam.n_cells, dtype=bool)
    mask[ind] = True
    part_beam = hexbeam.extract_cells(ind, invert=invert)
    assert part_beam.n_cells == len(n_ind)
    assert part_beam.n_points < hexbeam.n_points
    assert np.allclose(part_beam.cell_data['vtkOriginalCellIds'], n_ind)

    ind = np.vstack(([1, 2], [4, 5]))[:, 0]
    part_beam = hexbeam.extract_cells(ind)


def test_merge(hexbeam):
    grid = hexbeam.copy()
    grid.points[:, 0] += 1
    unmerged = grid.merge(hexbeam, inplace=False, merge_points=False)

    grid.merge(hexbeam, inplace=True, merge_points=True)
    assert grid.n_points > hexbeam.n_points
    assert grid.n_points < unmerged.n_points


@pytest.mark.needs_vtk_version(
    less_than=(9, 5, 0), reason='Main always has priority for vtk >= 9.5.'
)
def test_merge_not_main(hexbeam):
    grid = hexbeam.copy()
    grid.points[:, 0] += 1
    unmerged = grid.merge(hexbeam, inplace=False, merge_points=False, main_has_priority=False)

    grid.merge(hexbeam, inplace=True, merge_points=True)
    assert grid.n_points > hexbeam.n_points
    assert grid.n_points < unmerged.n_points


def test_merge_order():
    key = 'data'
    main = examples.cells.Quadrilateral()
    main_array = [0, 0, 0, 0]
    main.point_data[key] = main_array
    main_celltype = main.celltypes[0]

    other = examples.cells.Pixel()
    other_array = [1, 1, 1, 1]
    other.point_data[key] = other_array
    other_celltype = other.celltypes[0]

    merged = main.merge(other)
    expected_array = main_array
    actual_array = merged.point_data[key]
    assert np.array_equal(actual_array, expected_array)

    if pv.vtk_version_info >= (9, 5, 0):
        expected_celltypes = [main_celltype, other_celltype]
    else:
        expected_celltypes = [other_celltype, main_celltype]
    actual_celltypes = merged.celltypes
    assert np.array_equal(actual_celltypes, expected_celltypes)


def test_merge_list(hexbeam):
    grid_a = hexbeam.copy()
    grid_a.points[:, 0] += 1

    grid_b = hexbeam.copy()
    grid_b.points[:, 1] += 1

    grid_a.merge([hexbeam, grid_b], inplace=True, merge_points=True)
    assert grid_a.n_points > hexbeam.n_points


def test_merge_invalid(hexbeam, sphere):
    with pytest.raises(TypeError):
        sphere.merge([hexbeam], inplace=True)


def test_rectilinear_grid_too_many_args_raises():
    with pytest.raises(ValueError, match='Too many args'):
        pv.RectilinearGrid([0, 1], [0, 1], [0, 1], [0, 1])


def test_init_structured_raise():
    with pytest.raises(TypeError, match='Invalid parameters'):
        pv.StructuredGrid(['a', 'b', 'c'])
    with pytest.raises(TypeError, match='positional argument'):
        pv.StructuredGrid([0, 1], [0, 1], [0, 1], [0, 1])


def test_init_structured(struct_grid):
    xrng = np.arange(-10, 10, 2, dtype=np.float32)
    yrng = np.arange(-10, 10, 2, dtype=np.float32)
    zrng = np.arange(-10, 10, 2, dtype=np.float32)
    x, y, z = np.meshgrid(xrng, yrng, zrng)
    grid = pv.StructuredGrid(x, y, z)
    assert np.allclose(struct_grid.x, x)
    assert np.allclose(struct_grid.y, y)
    assert np.allclose(struct_grid.z, z)

    grid_a = pv.StructuredGrid(grid, deep=True)
    grid_a.points += 1
    assert not np.any(grid_a.points == grid.points)

    grid_a = pv.StructuredGrid(grid)
    grid_a.points += 1
    assert np.array_equal(grid_a.points, grid.points)


@pytest.fixture
def structured_points():
    x = np.arange(-10, 10, 0.25)
    y = np.arange(-10, 10, 0.25)
    x, y = np.meshgrid(x, y)
    r = np.sqrt(x**2 + y**2)
    z = np.sin(r)
    source = np.empty((x.size, 3), x.dtype)
    source[:, 0] = x.ravel('F')
    source[:, 1] = y.ravel('F')
    source[:, 2] = z.ravel('F')
    return source, (*x.shape, 1)


def test_no_copy_polydata_init():
    source = np.random.default_rng().random((100, 3))
    mesh = pv.PolyData(source)
    pts = mesh.points
    pts /= 2
    assert np.array_equal(mesh.points, pts)
    assert np.may_share_memory(mesh.points, pts)
    assert np.array_equal(mesh.points, source)
    assert np.may_share_memory(mesh.points, source)


def test_no_copy_polydata_points_setter():
    source = np.random.default_rng().random((100, 3))
    mesh = pv.PolyData()
    mesh.points = source
    pts = mesh.points
    pts /= 2
    assert np.array_equal(mesh.points, pts)
    assert np.may_share_memory(mesh.points, pts)
    assert np.array_equal(mesh.points, source)
    assert np.may_share_memory(mesh.points, source)


def test_no_copy_structured_mesh_init(structured_points):
    source, dims = structured_points
    mesh = pv.StructuredGrid(source)
    mesh.dimensions = dims
    pts = mesh.points
    pts /= 2
    assert np.array_equal(mesh.points, pts)
    assert np.may_share_memory(mesh.points, pts)
    assert np.array_equal(mesh.points, source)
    assert np.may_share_memory(mesh.points, source)


def test_no_copy_structured_mesh_points_setter(structured_points):
    source, dims = structured_points
    mesh = pv.StructuredGrid()
    mesh.points = source
    mesh.dimensions = dims
    pts = mesh.points
    pts /= 2
    assert np.array_equal(mesh.points, pts)
    assert np.may_share_memory(mesh.points, pts)
    assert np.array_equal(mesh.points, source)
    assert np.may_share_memory(mesh.points, source)


def test_no_copy_pointset_init():
    source = np.random.default_rng().random((100, 3))
    mesh = pv.PointSet(source)
    pts = mesh.points
    pts /= 2
    assert np.array_equal(mesh.points, pts)
    assert np.may_share_memory(mesh.points, pts)
    assert np.array_equal(mesh.points, source)
    assert np.may_share_memory(mesh.points, source)


def test_no_copy_pointset_points_setter():
    source = np.random.default_rng().random((100, 3))
    mesh = pv.PointSet()
    mesh.points = source
    pts = mesh.points
    pts /= 2
    assert np.array_equal(mesh.points, pts)
    assert np.may_share_memory(mesh.points, pts)
    assert np.array_equal(mesh.points, source)
    assert np.may_share_memory(mesh.points, source)


def test_no_copy_unstructured_grid_points_setter():
    source = np.random.default_rng().random((100, 3))
    mesh = pv.UnstructuredGrid()
    mesh.points = source
    pts = mesh.points
    pts /= 2
    assert np.array_equal(mesh.points, pts)
    assert np.may_share_memory(mesh.points, pts)
    assert np.array_equal(mesh.points, source)
    assert np.may_share_memory(mesh.points, source)


def test_no_copy_rectilinear_grid():
    xrng = np.arange(-10, 10, 2, dtype=float)
    yrng = np.arange(-10, 10, 5, dtype=float)
    zrng = np.arange(-10, 10, 1, dtype=float)
    mesh = pv.RectilinearGrid(xrng, yrng, zrng)
    x = mesh.x
    x /= 2
    assert np.array_equal(mesh.x, x)
    assert np.may_share_memory(mesh.x, x)
    assert np.array_equal(mesh.x, xrng)
    assert np.may_share_memory(mesh.x, xrng)
    y = mesh.y
    y /= 2
    assert np.array_equal(mesh.y, y)
    assert np.may_share_memory(mesh.y, y)
    assert np.array_equal(mesh.y, yrng)
    assert np.may_share_memory(mesh.y, yrng)
    z = mesh.z
    z /= 2
    assert np.array_equal(mesh.z, z)
    assert np.may_share_memory(mesh.z, z)
    assert np.array_equal(mesh.z, zrng)
    assert np.may_share_memory(mesh.z, zrng)


def test_grid_repr(struct_grid):
    str_ = str(struct_grid)
    assert 'StructuredGrid' in str_
    assert f'N Points:     {struct_grid.n_points}\n' in str_

    repr_ = repr(struct_grid)
    assert 'StructuredGrid' in repr_
    assert f'N Points:     {struct_grid.n_points}\n' in repr_


def test_slice_structured(struct_grid):
    sliced = struct_grid[1, :, 1:3]  # three different kinds of slices
    assert sliced.dimensions == (1, struct_grid.dimensions[1], 2)

    # check that points are in the right place
    assert struct_grid.x[1, :, 1:3].ravel() == pytest.approx(sliced.x.ravel())
    assert struct_grid.y[1, :, 1:3].ravel() == pytest.approx(sliced.y.ravel())
    assert struct_grid.z[1, :, 1:3].ravel() == pytest.approx(sliced.z.ravel())

    with pytest.raises(TypeError):
        # fancy indexing error
        struct_grid[[1, 2, 3], :, 1:3]

    with pytest.raises(RuntimeError):
        # incorrect number of dims error
        struct_grid[:, :]


@pytest.mark.parametrize('offset', [(0, 0, 0), (10, -3, 2)])
def test_slice_structured_keeps_offset(offset):
    grid = pv.ImageData(dimensions=(5, 4, 3)).cast_to_structured_grid()
    expected = grid[1:3, :, 0]
    grid.offset = offset
    sliced = grid[1:3, :, 0]
    assert sliced.dimensions == expected.dimensions == (2, 4, 1)
    assert np.array_equal(sliced.points, expected.points)
    # Slicing a slice indexes from its own first point
    assert np.array_equal(sliced[1:2, :, :].points, grid[2:3, :, 0].points)


@pytest.mark.parametrize(
    'cast',
    [
        lambda grid: grid.cast_to_structured_grid(),
        lambda grid: grid.cast_to_rectilinear_grid(),
        lambda grid: grid.cast_to_rectilinear_grid().cast_to_structured_grid(),
        lambda grid: grid.cast_to_structured_grid().cast_to_explicit_structured_grid(),
    ],
    ids=[
        'ImageData-StructuredGrid',
        'ImageData-RectilinearGrid',
        'RectilinearGrid-StructuredGrid',
        'StructuredGrid-ExplicitStructuredGrid',
    ],
)
def test_cast_keeps_offset(cast):
    image = pv.ImageData(dimensions=(3, 4, 2), offset=(1, -2, 3))
    cast_grid = cast(image)
    assert cast_grid.offset == image.offset
    assert cast_grid.dimensions == image.dimensions
    assert np.allclose(cast_grid.points, image.points)


@pytest.mark.parametrize(
    ('offset', 'key', 'image_data_raises'),
    [
        ((0, 0, 0), (slice(1, None, 2), slice(None), 0), True),
        ((10, -3, 2), (slice(1, None, 2), slice(None), 0), True),
        ((-5, 4, -4), (slice(1, None, 2), slice(None), 0), False),
        ((0, 0, 0), (slice(None, None, 3),) * 3, False),
        ((10, -3, 2), (slice(None, None, 3),) * 3, True),
        ((-5, 4, -4), (slice(None, None, 3),) * 3, True),
        # A start below the extent clamps to its first point
        ((0, 0, 0), (slice(-2, None, 2), slice(None), 0), False),
        ((10, -3, 2), (slice(-2, None, 2), slice(None), 0), False),
        ((-5, 4, -4), (slice(-2, None, 2), slice(None), 0), True),
    ],
)
def test_slice_structured_with_step_matches_image_data(offset, key, image_data_raises):
    image = pv.ImageData(dimensions=(9, 7, 5), offset=offset)
    grid = image.cast_to_structured_grid()
    sliced = grid[key]
    voi, rate = [], []
    for k, lo, hi in zip(key, image.extent[::2], image.extent[1::2], strict=True):
        if isinstance(k, int):
            voi.extend((lo + k, lo + k))
            rate.append(1)
        else:
            voi.extend((lo + (k.start or 0), hi))
            rate.append(k.step or 1)
    # ImageData rejects a VOI outside its extent, so clamp it there
    clamped = [
        max(v, e) if i % 2 == 0 else v
        for i, (v, e) in enumerate(zip(voi, image.extent, strict=True))
    ]
    assert grid.extract_subset(voi, rate=rate).extent == sliced.extent
    assert sliced.offset == tuple(lo // r for lo, r in zip(clamped[::2], rate, strict=True))

    rebased = image.extract_subset(clamped, rate=rate)
    assert sliced.dimensions == rebased.dimensions
    assert np.allclose(sliced.points, rebased.points)

    if image_data_raises:
        with pytest.raises(ValueError, match='must be multiples of the sampling rate'):
            image.extract_subset(clamped, rate=rate, rebase_coordinates=False)
    else:
        unrebased = image.extract_subset(clamped, rate=rate, rebase_coordinates=False)
        assert sliced.extent == unrebased.extent


def test_structured_grid_concatenate_keeps_offset():
    grid = pv.ImageData(dimensions=(3, 4, 2)).cast_to_structured_grid()
    grid.offset = (1, -2, 3)
    other = grid.translate((2.0, 0.0, 0.0))
    other.offset = (0, 0, 0)
    joined = grid.concatenate(other, axis=0)
    assert joined.offset == grid.offset
    assert joined.dimensions == (5, 4, 2)


@pytest.mark.parametrize('offset', [(0, 0, 0), (7, 7, 7)])
def test_cast_to_explicit_structured_grid_block_arrays(offset):
    # The extent follows the block indices when they are given
    grid = pv.ImageData(dimensions=(3, 4, 2)).cast_to_structured_grid()
    grid.offset = offset
    i, j, k = np.unravel_index(np.arange(grid.n_cells), (2, 3, 1), order='F')
    grid.cell_data['BLOCK_I'] = i + 5
    grid.cell_data['BLOCK_J'] = j
    grid.cell_data['BLOCK_K'] = k
    explicit = grid.cast_to_explicit_structured_grid()
    assert explicit.offset == (5, 0, 0)
    assert explicit.cell_data['BLOCK_I'].min() == 5


def test_invalid_init_structured():
    xrng = np.arange(-10, 10, 2)
    yrng = np.arange(-10, 10, 2)
    zrng = np.arange(-10, 10, 2)
    x, y, z = np.meshgrid(xrng, yrng, zrng)
    z = z[:, :, :2]
    with pytest.raises(ValueError):  # noqa: PT011
        pv.StructuredGrid(x, y, z)


@pytest.mark.parametrize('binary', [True, False])
@pytest.mark.parametrize('extension', pv.StructuredGrid._WRITERS)
def test_save_structured(extension, binary, tmpdir, struct_grid):
    filename = str(tmpdir.mkdir('tmpdir').join(f'tmp.{extension}'))
    struct_grid.save(filename, binary=binary)

    grid = pv.StructuredGrid(filename)
    assert grid.x.shape == struct_grid.y.shape
    assert grid.n_cells
    assert grid.points.shape == struct_grid.points.shape

    grid = pv.read(filename)
    assert grid.x.shape == struct_grid.y.shape
    assert grid.n_cells
    assert grid.points.shape == struct_grid.points.shape
    assert isinstance(grid, pv.StructuredGrid)


def test_load_structured_bad_filename():
    with pytest.raises(FileNotFoundError):
        pv.StructuredGrid('not a file')

    filename = str(Path(test_path) / 'test_grid.py')
    with pytest.raises(IOError):  # noqa: PT011
        pv.StructuredGrid(filename)


def test_instantiate_by_filename():
    ex = examples

    # actual mapping of example file to datatype
    fname_to_right_type = {
        ex.antfile: pv.PolyData,
        ex.planefile: pv.PolyData,
        ex.hexbeamfile: pv.UnstructuredGrid,
        ex.spherefile: pv.PolyData,
        ex.uniformfile: pv.ImageData,
        ex.rectfile: pv.RectilinearGrid,
    }

    # a few combinations of wrong type
    fname_to_wrong_type = {
        ex.antfile: pv.UnstructuredGrid,  # actual data is PolyData
        ex.planefile: pv.StructuredGrid,  # actual data is PolyData
        ex.rectfile: pv.UnstructuredGrid,  # actual data is StructuredGrid
    }

    # load the files into the right types
    for fname, right_type in fname_to_right_type.items():
        data = right_type(fname)
        assert data.n_points > 0

    # load the files into the wrong types
    for fname, wrong_type in fname_to_wrong_type.items():
        with pytest.raises(TypeError):
            data = wrong_type(fname)


def test_create_rectilinear_grid_from_specs():
    # 3D example
    xrng = np.arange(-10, 10, 2)
    yrng = np.arange(-10, 10, 5)
    zrng = np.arange(-10, 10, 1)
    grid = pv.RectilinearGrid(xrng)
    assert grid.n_cells == 9
    assert grid.n_points == 10
    grid = pv.RectilinearGrid(xrng, yrng)
    assert grid.n_cells == 9 * 3
    assert grid.n_points == 10 * 4
    grid = pv.RectilinearGrid(xrng, yrng, zrng)
    assert grid.n_cells == 9 * 3 * 19
    assert grid.n_points == 10 * 4 * 20
    assert grid.bounds == (-10.0, 8.0, -10.0, 5.0, -10.0, 9.0)

    # with Sequence
    xrng = [0, 1]
    yrng = [0, 1, 2]
    zrng = [0, 1, 2, 3]
    grid = pv.RectilinearGrid(xrng)
    assert grid.n_cells == 1
    assert grid.n_points == 2
    grid = pv.RectilinearGrid(xrng, yrng)
    assert grid.n_cells == 2
    assert grid.n_points == 6
    grid = pv.RectilinearGrid(xrng, yrng, zrng)
    assert grid.n_cells == 6
    assert grid.n_points == 24

    # 2D example
    cell_spacings = np.array([1.0, 1.0, 2.0, 2.0, 5.0, 10.0])
    x_coordinates = np.cumsum(cell_spacings)
    y_coordinates = np.cumsum(cell_spacings)
    grid = pv.RectilinearGrid(x_coordinates, y_coordinates)
    assert grid.n_cells == 5 * 5
    assert grid.n_points == 6 * 6
    assert grid.bounds == (1.0, 21.0, 1.0, 21.0, 0.0, 0.0)


def test_create_rectilinear_after_init():
    x = np.array([0, 1, 2])
    y = np.array([0, 5, 8])
    z = np.array([3, 2, 1])
    grid = pv.RectilinearGrid()
    grid.x = x
    assert grid.dimensions == (3, 1, 1)
    grid.y = y
    assert grid.dimensions == (3, 3, 1)
    grid.z = z
    assert grid.dimensions == (3, 3, 3)
    assert np.allclose(grid.x, x)
    assert np.allclose(grid.y, y)
    assert np.allclose(grid.z, z)


def test_create_rectilinear_grid_from_file():
    grid = examples.load_rectilinear()
    assert grid.n_cells == 16146
    assert grid.n_points == 18144
    assert grid.bounds == (-350.0, 1350.0, -400.0, 1350.0, -850.0, 0.0)
    assert grid.n_arrays == 1


def test_read_rectilinear_grid_from_file():
    grid = pv.read(examples.rectfile)
    assert grid.n_cells == 16146
    assert grid.n_points == 18144
    assert grid.bounds == (-350.0, 1350.0, -400.0, 1350.0, -850.0, 0.0)
    assert grid.n_arrays == 1


def test_read_rectilinear_grid_from_pathlib():
    grid = pv.RectilinearGrid(Path(examples.rectfile))
    assert grid.n_cells == 16146
    assert grid.n_points == 18144
    assert grid.bounds == (-350.0, 1350.0, -400.0, 1350.0, -850.0, 0.0)
    assert grid.n_arrays == 1


def test_raise_rectilinear_grid_non_unique():
    rng_uniq = np.arange(4.0)
    rng_dupe = np.array([0, 1, 2, 2], dtype=float)
    with pytest.raises(ValueError, match='Array contains duplicate values'):
        pv.RectilinearGrid(rng_dupe, check_duplicates=True)
    with pytest.raises(ValueError, match='Array contains duplicate values'):
        pv.RectilinearGrid(rng_uniq, rng_dupe, check_duplicates=True)
    with pytest.raises(ValueError, match='Array contains duplicate values'):
        pv.RectilinearGrid(rng_uniq, rng_uniq, rng_dupe, check_duplicates=True)


def test_cast_rectilinear_grid():
    grid = pv.read(examples.rectfile)
    # The file carries cell data only.
    grid.point_data['point_values'] = np.arange(grid.n_points)
    structured = grid.cast_to_structured_grid()
    assert isinstance(structured, pv.StructuredGrid)
    assert structured.n_points == grid.n_points
    assert structured.n_cells == grid.n_cells
    assert np.allclose(structured.points, grid.points)
    for k, v in grid.point_data.items():
        assert np.allclose(structured.point_data[k], v)
    for k, v in grid.cell_data.items():
        assert np.allclose(structured.cell_data[k], v)


def _polydata(dtype):
    mesh = pv.Sphere()
    mesh.points = mesh.points.astype(dtype)
    return mesh


def _structured_grid(dtype):
    coords = np.mgrid[0:3, 0:3, 0:3].astype(dtype)
    return pv.StructuredGrid(*coords)


def _unstructured_grid(dtype):
    mesh = examples.cells.Hexahedron()
    mesh.points = mesh.points.astype(dtype)
    return mesh


def _point_set(dtype):
    return pv.PointSet(np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=dtype))


def _rectilinear_grid(dtype):
    grid = pv.RectilinearGrid()
    grid.x = np.array([0.1, 0.2, 0.3], dtype=dtype)
    grid.y = np.array([0.0, 1.0], dtype=dtype)
    grid.z = np.array([0.0], dtype=dtype)
    return grid


@pytest.mark.parametrize(
    'builder',
    [_polydata, _structured_grid, _unstructured_grid, _point_set, _rectilinear_grid],
)
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_cast_to_unstructured_grid_preserves_point_precision(builder, dtype):
    mesh = builder(dtype)

    ugrid = mesh.cast_to_unstructured_grid()

    assert ugrid.points.dtype == dtype
    assert ugrid.n_points == mesh.n_points
    assert np.allclose(ugrid.bounds, mesh.bounds)


def test_cast_image_data_to_unstructured_grid_is_double():
    # ImageData stores no points, so its always-double origin and spacing are
    # the only source of precision; the cast must not downcast them (#7931).
    image = pv.ImageData(dimensions=(3, 3, 3), spacing=(0.1, 0.2, 0.3))

    ugrid = image.cast_to_unstructured_grid()

    assert ugrid.points.dtype == np.float64
    assert ugrid.n_points == image.n_points
    assert ugrid.n_cells == image.n_cells
    assert np.allclose(ugrid.bounds, image.bounds)


def test_vtk_append_filter_implicit_geometry_precision_bug():
    # vtkAppendFilter falls back to float32 for RectilinearGrid/ImageData
    # because it infers precision via vtkPointSet.GetPoints(), which returns
    # None for implicit-geometry datasets. This test asserts the bug exists so
    # that when it is patched upstream (see
    # https://gitlab.kitware.com/vtk/vtk/-/work_items/19965), the workaround
    # in cast_to_unstructured_grid can be removed.
    alg = pv._vtk.vtkAppendFilter()

    grid = pv.RectilinearGrid()
    grid.x = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    grid.y = np.array([0.0, 1.0], dtype=np.float64)
    grid.z = np.array([0.0], dtype=np.float64)

    alg.AddInputData(grid)
    alg.Update()

    # Without the workaround, vtkAppendFilter downcasts float64 → float32.
    # If this assertion fails, the VTK bug has been fixed and the workaround
    # in cast_to_unstructured_grid() can be removed.
    assert alg.GetOutput().GetPoints().GetDataType() != 11  # 11 == VTK_DOUBLE


@pytest.mark.parametrize('as_rectilinear', [True, False])
def test_cast_grid_scalars_and_cell_type(as_rectilinear):
    """Test cell type and scalars after casting to structured or unstructured grid."""
    scalars_name = 'data'
    grid2d = pv.ImageData(dimensions=(3, 2, 1))
    grid2d.point_data[scalars_name] = range(grid2d.n_points)

    grid3d = pv.ImageData(dimensions=(2, 2, 2))
    grid3d.point_data[scalars_name] = range(grid3d.n_points)

    grid2d = grid2d.cast_to_rectilinear_grid() if as_rectilinear else grid2d
    grid3d = grid3d.cast_to_rectilinear_grid() if as_rectilinear else grid3d

    assert grid2d.get_cell(0).type == pv.CellType.PIXEL
    assert grid3d.get_cell(0).type == pv.CellType.VOXEL

    structured2d = grid2d.cast_to_structured_grid()
    structured3d = grid3d.cast_to_structured_grid()
    assert structured2d.active_scalars_name == scalars_name
    assert structured3d.active_scalars_name == scalars_name
    assert structured2d.get_cell(0).type == pv.CellType.QUAD
    assert structured3d.get_cell(0).type == pv.CellType.HEXAHEDRON

    unstructured2d = grid2d.cast_to_unstructured_grid()
    unstructured3d = grid3d.cast_to_unstructured_grid()
    assert unstructured2d.active_scalars_name == scalars_name
    assert unstructured3d.active_scalars_name == scalars_name
    assert unstructured2d.get_cell(0).type == pv.CellType.PIXEL
    assert unstructured3d.get_cell(0).type == pv.CellType.VOXEL

    assert structured2d.cast_to_unstructured_grid() != unstructured2d
    assert structured3d.cast_to_unstructured_grid() != unstructured3d


@pytest.mark.filterwarnings(
    'ignore:`to_hexahedra` is deprecated:pyvista.PyVistaDeprecationWarning'
)
@pytest.mark.parametrize('as_rectilinear', [True, False])
def test_to_hexahedra(uniform, rectilinear, as_rectilinear):
    grid = rectilinear if as_rectilinear else uniform
    hexahedra = grid.to_hexahedra()
    assert isinstance(hexahedra, pv.UnstructuredGrid)
    assert hexahedra.distinct_cell_types == {pv.CellType.HEXAHEDRON}
    assert hexahedra.n_cells == grid.n_cells
    assert hexahedra.n_points == grid.n_points
    assert hexahedra.active_scalars_name == grid.active_scalars_name
    match = 'Input must be 3-dimensional. Got 0-dimensional input instead.'
    with pytest.raises(ValueError, match=match):
        type(grid)().to_hexahedra()

    match = (
        'Input must be 3-dimensional. Got 2-dimensional input instead.\n'
        'Use `convert_axis_aligned_cells` instead.'
    )
    with pytest.raises(ValueError, match=match):
        pv.ImageData(dimensions=(2, 2, 1)).to_hexahedra()

    match = 'Input must be 3-dimensional. Got 1-dimensional input instead.'
    with pytest.raises(ValueError, match=match):
        pv.ImageData(dimensions=(3, 1, 1)).to_hexahedra()


@pytest.mark.filterwarnings('ignore:`to_quads` is deprecated:pyvista.PyVistaDeprecationWarning')
@pytest.mark.parametrize('as_rectilinear', [True, False])
def test_to_quads(as_rectilinear):
    # Build a 2D ImageData directly. The shared ``image`` fixture goes
    # through the ``texture`` fixture (``Plotter.screenshot``) which can
    # abort the xdist worker on older VTK + headless rendering, and that
    # crash is unrelated to the ``to_quads`` filter under test.
    image = pv.ImageData(dimensions=(4, 3, 1))
    image['scalars'] = np.arange(image.n_points)
    grid = image.cast_to_rectilinear_grid() if as_rectilinear else image
    quads = grid.to_quads()
    assert isinstance(quads, pv.UnstructuredGrid)
    assert quads.distinct_cell_types == {pv.CellType.QUAD}
    assert quads.n_cells == grid.n_cells
    assert quads.n_points == grid.n_points
    assert quads.active_scalars_name == grid.active_scalars_name
    match = 'Input must be 2-dimensional. Got 0-dimensional input instead.'
    with pytest.raises(ValueError, match=match):
        type(grid)().to_quads()

    match = (
        'Input must be 2-dimensional. Got 3-dimensional input instead.\n'
        'Use `convert_axis_aligned_cells` instead.'
    )
    with pytest.raises(ValueError, match=match):
        pv.ImageData(dimensions=(2, 2, 2)).to_quads()

    match = 'Input must be 2-dimensional. Got 1-dimensional input instead.'
    with pytest.raises(ValueError, match=match):
        pv.ImageData(dimensions=(3, 1, 1)).to_quads()


@pytest.mark.parametrize(
    ('dimensions', 'method'), [((2, 2, 2), 'to_hexahedra'), ((2, 2, 1), 'to_quads')]
)
@pytest.mark.parametrize('grid_type', [pv.ImageData, pv.RectilinearGrid])
def test_to_hexahedra_to_quads_deprecated(grid_type, dimensions, method):
    grid = pv.ImageData(dimensions=dimensions)
    if grid_type is pv.RectilinearGrid:
        grid = grid.cast_to_rectilinear_grid()
    match = f'`{method}` is deprecated. Use `convert_axis_aligned_cells` instead.'
    with pytest.warns(pv.PyVistaDeprecationWarning, match=re.escape(match)):
        converted = getattr(grid, method)()
    assert converted == grid.convert_axis_aligned_cells()
    if _is_deprecation_due((0, 53)):  # pragma: no cover
        msg = 'Convert this deprecation warning into an error.'
        raise RuntimeError(msg)
    if _is_deprecation_due((0, 54)):  # pragma: no cover
        msg = 'Remove `Grid.to_hexahedra` and `Grid.to_quads`.'
        raise RuntimeError(msg)


def test_create_image_data_from_specs():
    # empty
    grid = pv.ImageData()

    # create ImageData
    dims = (10, 10, 10)
    grid = pv.ImageData(dimensions=dims)  # Using default spacing and origin
    assert grid.dimensions == dims
    assert grid.extent == (0, 9, 0, 9, 0, 9)
    assert grid.origin == (0.0, 0.0, 0.0)
    assert grid.spacing == (1.0, 1.0, 1.0)

    # Using default origin
    spacing = (2, 1, 5)
    grid = pv.ImageData(dimensions=dims, spacing=spacing)
    assert grid.dimensions == dims
    assert grid.origin == (0.0, 0.0, 0.0)
    assert grid.spacing == spacing
    origin = (10, 35, 50)

    # Everything is specified
    grid = pv.ImageData(dimensions=dims, spacing=spacing, origin=origin)
    assert grid.dimensions == dims
    assert grid.origin == origin
    assert grid.spacing == spacing

    # ensure negative spacing is not allowed
    match = 'spacing values must all be greater than or equal to 0.0.'
    with pytest.raises(ValueError, match=match):
        grid = pv.ImageData(dimensions=dims, spacing=(-1, 1, 1))

    # uniform grid from a uniform grid
    grid = pv.ImageData(dimensions=dims, spacing=spacing, origin=origin)
    grid_from_grid = pv.ImageData(grid)
    assert grid == grid_from_grid

    # and is a copy
    grid.origin = (0, 0, 0)
    assert grid != grid_from_grid


def test_image_data_init_kwargs():
    vector = (1, 2, 3)
    image = pv.ImageData(dimensions=vector)
    assert image.dimensions == vector

    image = pv.ImageData(spacing=vector)
    assert image.spacing == vector

    image = pv.ImageData(origin=vector)
    assert image.origin == vector

    matrix = np.eye(3) * 2
    image = pv.ImageData(direction_matrix=matrix)
    assert np.allclose(image.direction_matrix, matrix)

    image = pv.ImageData(offset=vector)
    assert np.allclose(image.offset, vector)


@pytest.mark.parametrize('dims', [None, (0, 0, 0)])
def test_image_data_empty_init(dims):
    image = pv.ImageData(dimensions=dims)
    assert image.n_points == 0
    assert image.n_cells == 0
    assert image.area == 0
    assert image.volume == 0

    points = image.points
    assert np.array_equal(points, np.zeros((0, 3)))


def test_image_data_points_match_vtk():
    image = pv.ImageData(
        dimensions=(3, 4, 2),
        spacing=(0.5, 2.0, 3.0),
        origin=(1.0, 2.0, 3.0),
        direction_matrix=[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        offset=(1, -2, 0),
    )
    expected = [image.GetPoint(i) for i in range(image.n_points)]
    assert np.allclose(image.points, expected)


@pytest.mark.parametrize('dims', [(1, 0, 0), (0, 1, 0), (0, 0, 1)])
def test_image_data_mixed_zero_dimensions(dims):
    match = re.escape(f'Dimensions {dims} must be all zero (empty) or all positive.')
    with pytest.raises(ValueError, match=match):
        pv.ImageData(dimensions=dims)

    vtk_image = _vtk.vtkImageData()
    vtk_image.SetDimensions(*dims)
    image = pv.wrap(vtk_image)
    assert image.n_points == 0
    assert image.n_cells == 0
    assert image.area == 0
    assert image.volume == 0

    points = image.points
    assert np.array_equal(points, np.zeros((0, 3)))


def test_image_data_invald_args():
    with pytest.raises(TypeError):
        pv.ImageData(1)


def test_uniform_setters():
    grid = pv.ImageData()
    grid.dimensions = (10, 10, 10)
    assert grid.GetDimensions() == (10, 10, 10)
    assert grid.dimensions == (10, 10, 10)
    grid.spacing = (5, 2, 1)
    assert grid.GetSpacing() == (5, 2, 1)
    assert grid.spacing == (5, 2, 1)
    grid.origin = (6, 27.7, 19.8)
    assert grid.GetOrigin() == (6, 27.7, 19.8)
    assert grid.origin == (6, 27.7, 19.8)


def test_create_image_data_from_file():
    grid = examples.load_uniform()
    assert grid.n_cells == 729
    assert grid.n_points == 1000
    assert grid.bounds == (0.0, 9.0, 0.0, 9.0, 0.0, 9.0)
    assert grid.n_arrays == 2
    assert grid.dimensions == (10, 10, 10)


def test_read_image_data_from_file():
    grid = pv.read(examples.uniformfile)
    assert grid.n_cells == 729
    assert grid.n_points == 1000
    assert grid.bounds == (0.0, 9.0, 0.0, 9.0, 0.0, 9.0)
    assert grid.n_arrays == 2
    assert grid.dimensions == (10, 10, 10)


def test_read_image_data_from_pathlib():
    grid = pv.ImageData(Path(examples.uniformfile))
    assert grid.n_cells == 729
    assert grid.n_points == 1000
    assert grid.bounds == (0.0, 9.0, 0.0, 9.0, 0.0, 9.0)
    assert grid.n_arrays == 2
    assert grid.dimensions == (10, 10, 10)


def test_cast_uniform_to_structured():
    grid = examples.load_uniform()
    structured = grid.cast_to_structured_grid()
    assert structured.n_points == grid.n_points
    assert structured.n_arrays == grid.n_arrays
    assert structured.bounds == grid.bounds


def test_cast_uniform_to_rectilinear():
    grid = examples.load_uniform()
    grid.offset = (1, 2, 3)
    grid.direction_matrix = np.diag((-1.0, 1.0, 1.0))  # on-axis rotation is allowed
    grid.spacing = (1.1, 2.2, 3.3)
    rectilinear = grid.cast_to_rectilinear_grid()
    assert rectilinear.n_points == grid.n_points
    assert rectilinear.n_arrays == grid.n_arrays
    assert rectilinear.bounds == grid.bounds

    grid.direction_matrix = pv.Transform().rotate_x(30).matrix[:3, :3]
    match = (
        'Rectilinear grid does not support off-axis rotations.\n'
        'Consider removing off-axis rotations from the `direction_matrix`, '
        'or casting to StructuredGrid instead.'
    )
    with pytest.raises(ValueError, match=match):
        grid.cast_to_rectilinear_grid()


@pytest.mark.needs_vtk_version((9, 7), reason='Older VTK flags every voxel as invalid')
@pytest.mark.parametrize('axes', list(itertools.permutations(range(3))))
@pytest.mark.parametrize('signs', list(itertools.product((1, -1), repeat=3)))
@pytest.mark.parametrize('dimensions', [(2, 3, 4), (2, 3, 1), (2, 1, 4), (1, 3, 4)])
def test_cast_turned_image_to_voxels(dimensions, axes, signs):
    direction = np.zeros((3, 3))
    direction[list(axes), range(3)] = signs
    image = pv.ImageData(dimensions=dimensions, spacing=(1, 2, 3), direction_matrix=direction)

    voxels = image.cast_to_unstructured_grid()

    voxels.validate_mesh(action='error')
    assert voxels.volume == pytest.approx(image.volume)
    assert voxels.area == pytest.approx(image.area)
    for cell in voxels.cell:
        # Voxels and pixels list their corners along x first, then y, then z
        x, y, z = np.round(cell.points, 6).T
        assert np.array_equal(np.lexsort((x, y, z)), np.arange(cell.n_points))


def _assert_cast_keeps_geometry(cast, grid):
    """Assert that a cast keeps its cells valid and its arrays with its geometry."""
    cast.validate_mesh(action='error')
    assert cast.volume == pytest.approx(grid.volume)
    assert cast.bounds == pytest.approx(grid.bounds)
    assert cast.dimensions == grid.dimensions
    assert cast.offset == grid.offset
    # Each array holds the index of the point or cell it belongs to, so it stays with it
    points = {tuple(point): index for index, point in enumerate(np.round(grid.points, 6))}
    assert np.array_equal(
        cast.point_data['point_ids'],
        [points[tuple(point)] for point in np.round(cast.points, 6)],
    )
    grid_centers = np.round(grid.cell_centers().points, 6)
    centers = {tuple(center): index for index, center in enumerate(grid_centers)}
    assert np.array_equal(
        cast.cell_data['cell_ids'],
        [centers[tuple(center)] for center in np.round(cast.cell_centers().points, 6)],
    )


@pytest.mark.needs_vtk_version((9, 7), reason='Older VTK flags every hexahedron as invalid')
@pytest.mark.parametrize('axes', list(itertools.permutations(range(3))))
@pytest.mark.parametrize('signs', list(itertools.product((1, -1), repeat=3)))
def test_cast_turned_image_to_structured(axes, signs):
    direction = np.zeros((3, 3))
    direction[list(axes), range(3)] = signs
    image = pv.ImageData(dimensions=(2, 3, 4), spacing=(1, 2, 3), direction_matrix=direction)
    image.point_data['point_ids'] = np.arange(image.n_points)
    image.cell_data['cell_ids'] = np.arange(image.n_cells)

    structured = image.cast_to_structured_grid()

    _assert_cast_keeps_geometry(structured, image)
    if np.linalg.det(direction) > 0:
        # A right-handed grid needs no reorder of its points
        assert np.array_equal(structured.points, image.points)


@pytest.mark.needs_vtk_version((9, 7), reason='Older VTK flags every hexahedron as invalid')
@pytest.mark.parametrize('signs', list(itertools.product((1, -1), repeat=3)))
def test_cast_rectilinear_to_structured_keeps_handedness(signs):
    grid = pv.RectilinearGrid(*[np.array([0.0, 1.0, 2.0]) * sign for sign in signs])
    grid.point_data['point_ids'] = np.arange(grid.n_points)
    grid.cell_data['cell_ids'] = np.arange(grid.n_cells)

    structured = grid.cast_to_structured_grid()

    _assert_cast_keeps_geometry(structured, grid)
    if np.prod(signs) > 0:
        # A right-handed grid needs no reorder of its points
        assert np.array_equal(structured.points, grid.points)


def _left_handed_image():
    """Return an image, with an offset, whose direction matrix is a reflection."""
    direction = np.diag([1.0, 1.0, -1.0])
    return pv.ImageData(dimensions=(2, 3, 4), offset=(1, -2, 3), direction_matrix=direction)


def _left_handed_rectilinear_grid():
    """Return a rectilinear grid, with an offset, with descending z coordinates."""
    grid = pv.RectilinearGrid([0.0, 1.0], [0.0, 1.0, 2.0], [0.0, -1.0, -2.0, -3.0])
    grid.offset = (1, -2, 3)
    return grid


def _ids_by_position(positions, ids):
    """Return ids ordered by the position each one belongs to."""
    return ids[np.lexsort(np.round(positions, 6).T)]


@pytest.mark.filterwarnings(
    'ignore:`to_hexahedra` is deprecated:pyvista.PyVistaDeprecationWarning'
)
@pytest.mark.parametrize('left_handed', [_left_handed_image, _left_handed_rectilinear_grid])
def test_left_handed_grid_to_hexahedra(left_handed):
    grid = left_handed()
    grid.point_data['point_ids'] = np.arange(grid.n_points)
    grid.cell_data['cell_ids'] = np.arange(grid.n_cells)

    hexahedra = grid.to_hexahedra()

    assert hexahedra.distinct_cell_types == {pv.CellType.HEXAHEDRON}
    assert hexahedra.compute_cell_sizes()['Volume'].min() > 0
    assert np.array_equal(
        _ids_by_position(hexahedra.points, hexahedra.point_data['point_ids']),
        _ids_by_position(grid.points, grid.point_data['point_ids']),
    )
    assert np.array_equal(
        _ids_by_position(hexahedra.cell_centers().points, hexahedra.cell_data['cell_ids']),
        _ids_by_position(grid.cell_centers().points, grid.cell_data['cell_ids']),
    )


@pytest.mark.parametrize('left_handed', [_left_handed_image, _left_handed_rectilinear_grid])
def test_cast_left_handed_grid_to_structured_keeps_offset(left_handed):
    grid = left_handed()

    structured = grid.cast_to_structured_grid()

    assert structured.offset == grid.offset == (1, -2, 3)
    assert structured.dimensions == grid.dimensions
    assert structured.compute_cell_sizes()['Volume'].min() > 0


@pytest.mark.parametrize('as_rectilinear', [False, True])
def test_cast_grid_without_volume_to_structured_keeps_point_order(as_rectilinear):
    image = pv.ImageData(dimensions=(2, 3, 2), spacing=(1, 1, 0))
    grid = image.cast_to_rectilinear_grid() if as_rectilinear else image

    structured = grid.cast_to_structured_grid()

    assert np.array_equal(structured.points, grid.points)


def test_cast_off_axis_image_to_voxels_warns():
    image = pv.ImageData(dimensions=(2, 3, 4)).rotate_z(30)
    with pytest.warns(pv.InvalidMeshWarning, match='off the coordinate axes'):
        image.cast_to_unstructured_grid()


def test_cast_image_data_with_float_spacing_to_rectilinear():
    # https://github.com/pyvista/pyvista/pull/6656
    grid = pv.ImageData(
        dimensions=(10, 10, 10),
        spacing=(27.88888888888889, 28.11111111111111, 28.22222222222222),
        origin=(-126.0, -127.0, -127.0),
    )
    rectilinear = grid.cast_to_rectilinear_grid()
    assert rectilinear.n_points == grid.n_points
    assert rectilinear.n_arrays == grid.n_arrays
    assert rectilinear.bounds == grid.bounds


@pytest.mark.parametrize('offset', [(0, 0, 0), (1, -2, 3)])
@pytest.mark.parametrize('axes', list(itertools.permutations(range(3))))
@pytest.mark.parametrize('signs', [(1, 1, 1), (-1, 1, 1), (1, -1, -1), (1, 1, -1)])
def test_cast_turned_image_to_rectilinear(axes, signs, offset):
    direction = np.zeros((3, 3))
    direction[list(axes), range(3)] = signs
    image = pv.ImageData(
        dimensions=(2, 3, 4),
        spacing=(1, 2, 3),
        origin=(1, 2, 3),
        direction_matrix=direction,
        offset=offset,
    )
    image.point_data['ids'] = np.arange(image.n_points)
    image.cell_data['ids'] = np.arange(image.n_cells)

    rectilinear = image.cast_to_rectilinear_grid()

    coordinates = (rectilinear.x, rectilinear.y, rectilinear.z)
    assert all(np.all(np.diff(coords) > 0) for coords in coordinates)
    assert rectilinear.offset == offset
    assert np.allclose(rectilinear.points, image.points[rectilinear.point_data['ids']])
    centers = image.cell_centers().points
    assert np.allclose(rectilinear.cell_centers().points, centers[rectilinear.cell_data['ids']])


@pytest.mark.parametrize(
    'transform',
    [
        lambda mesh: mesh.rotate_x(90),
        lambda mesh: mesh.rotate_z(180),
        lambda mesh: mesh.rotate_vector((1, 1, 1), 120),
        lambda mesh: mesh.flip_x(),
        lambda mesh: mesh.reflect((1, 1, 0)),
    ],
    ids=['rotate_x_90', 'rotate_z_180', 'rotate_diagonal_120', 'flip_x', 'reflect_diagonal'],
)
def test_cast_to_rectilinear_commutes_with_transform(transform):
    image = pv.ImageData(
        dimensions=(2, 3, 4), spacing=(1, 2, 3), origin=(1, 2, 3), offset=(1, -2, 3)
    )
    image.point_data['ids'] = np.arange(image.n_points)
    image.cell_data['ids'] = np.arange(image.n_cells)

    cast_last = transform(image).cast_to_rectilinear_grid()
    cast_first = transform(image.cast_to_rectilinear_grid())

    assert cast_last.extent == cast_first.extent
    assert np.allclose(cast_last.points, cast_first.points)
    assert np.array_equal(cast_last.point_data['ids'], cast_first.point_data['ids'])
    assert np.array_equal(cast_last.cell_data['ids'], cast_first.cell_data['ids'])


def test_cast_reversed_image_to_rectilinear_can_be_sampled():
    image = pv.ImageData(dimensions=(3, 3, 3), direction_matrix=np.diag([-1.0, 1.0, 1.0]))
    image.point_data['x'] = image.points[:, 0]
    rectilinear = image.cast_to_rectilinear_grid()
    inside = np.array(rectilinear.center) + np.array((0.2, 0.3, 0.4))

    sampled = pv.PolyData(inside).sample(rectilinear)

    assert sampled['vtkValidPointMask'][0] == 1
    assert np.isclose(sampled['x'][0], inside[0])


@pytest.mark.parametrize('angle', [1e-4, 0.2])
def test_cast_slightly_turned_image_to_rectilinear_raises(angle):
    direction = pv.Transform().rotate_z(angle).matrix[:3, :3]
    image = pv.ImageData(dimensions=(3, 3, 3), direction_matrix=direction)
    with pytest.raises(ValueError, match='does not support off-axis rotations'):
        image.cast_to_rectilinear_grid()


def test_cast_image_with_repeated_axis_to_rectilinear_raises():
    direction = [[1, 0, 0], [1, 0, 0], [0, 0, 1]]
    image = pv.ImageData(dimensions=(2, 3, 4), direction_matrix=direction)
    with pytest.raises(ValueError, match='does not support off-axis rotations'):
        image.cast_to_rectilinear_grid()


_ACTIVE_ATTRIBUTES = ('scalars', 'vectors', 'normals', 'texture_coordinates')


def _with_active_arrays(mesh):
    """Return the mesh with a point and cell array active for each attribute."""
    for attributes, size in ((mesh.point_data, mesh.n_points), (mesh.cell_data, mesh.n_cells)):
        if size == 0:
            continue
        # An array that would be picked as the scalars if none were active
        attributes['first'] = np.zeros(size)
        attributes['scalars'] = np.arange(size, dtype=float)
        attributes['vectors'] = np.ones((size, 3))
        attributes['normals'] = np.tile([0.0, 0.0, 1.0], (size, 1))
        attributes['texture_coordinates'] = np.zeros((size, 2))
        attributes['tensors'] = np.zeros((size, 9))
        for name in _ACTIVE_ATTRIBUTES:
            setattr(attributes, f'active_{name}_name', name)
        attributes.VTKObject.SetActiveTensors('tensors')
    return mesh


def _active_names(mesh):
    """Return the name of the active point and cell array of each attribute."""
    names = []
    for attributes in (mesh.point_data, mesh.cell_data):
        names += [getattr(attributes, f'active_{name}_name') for name in _ACTIVE_ATTRIBUTES]
        tensors = attributes.VTKObject.GetTensors()
        names.append(None if tensors is None else tensors.GetName())
    return names


@pytest.mark.parametrize(
    ('source', 'cast'),
    [
        (lambda: pv.ImageData(dimensions=(3, 4, 5)), 'cast_to_structured_grid'),
        (lambda: pv.ImageData(dimensions=(3, 4, 5)), 'cast_to_rectilinear_grid'),
        (lambda: pv.ImageData(dimensions=(3, 4, 5)), 'cast_to_unstructured_grid'),
        (lambda: pv.ImageData(dimensions=(3, 4, 5)), 'convert_axis_aligned_cells'),
        (lambda: pv.ImageData(dimensions=(3, 4, 5)), 'to_tetrahedra'),
        (lambda: pv.ImageData(dimensions=(3, 4, 1)), 'convert_axis_aligned_cells'),
        (lambda: pv.RectilinearGrid(range(3), range(4), range(5)), 'cast_to_structured_grid'),
        (lambda: pv.RectilinearGrid(range(3), range(4), range(5)), 'to_tetrahedra'),
        (lambda: pv.PointSet(np.eye(3)), 'cast_to_polydata'),
        (lambda: pv.PointSet(np.eye(3)), 'cast_to_unstructured_grid'),
    ],
    ids=[
        'image-structured',
        'image-rectilinear',
        'image-unstructured',
        'image-hexahedra',
        'image-tetrahedra',
        'image-quads',
        'rectilinear-structured',
        'rectilinear-tetrahedra',
        'pointset-polydata',
        'pointset-unstructured',
    ],
)
@pytest.mark.parametrize('active_scalars', [True, False])
def test_cast_keeps_active_arrays(source, cast, active_scalars):
    mesh = _with_active_arrays(source())
    if not active_scalars:
        mesh.set_active_scalars(None)
    expected = _active_names(mesh)

    output = getattr(mesh, cast)()

    assert _active_names(output) == expected
    assert output.active_scalars_info == mesh.active_scalars_info
    assert _active_names(mesh) == expected


@pytest.mark.parametrize('active_scalars', [True, False])
def test_slice_image_along_axis_keeps_active_arrays(active_scalars):
    mesh = _with_active_arrays(pv.ImageData(dimensions=(3, 4, 5)))
    if not active_scalars:
        mesh.set_active_scalars(None)

    output = mesh.slice(normal='z')

    assert _active_names(output) == _active_names(mesh)


def test_cast_explicit_structured_to_unstructured_keeps_active_cell_scalars():
    mesh = _with_active_arrays(pv.ImageData(dimensions=(3, 4, 5)).cast_to_structured_grid())
    mesh = mesh.cast_to_explicit_structured_grid()
    mesh.set_active_scalars('scalars', preference='cell')
    mesh.point_data['complex'] = np.arange(mesh.n_points) + 1j
    mesh.cell_data['bool'] = np.arange(mesh.n_cells) % 2 == 0

    output = mesh.cast_to_unstructured_grid()

    assert output.active_scalars_info == mesh.active_scalars_info
    assert _active_names(output) == _active_names(mesh)
    assert output.point_data['complex'].dtype == mesh.point_data['complex'].dtype
    assert output.cell_data['bool'].dtype == mesh.cell_data['bool'].dtype


@pytest.mark.parametrize('pass_cell_data', [True, False])
def test_cast_to_pointset_keeps_active_point_arrays(pass_cell_data):
    mesh = _with_active_arrays(pv.ImageData(dimensions=(3, 4, 5)))
    # Cell arrays with their own names, which the cast adds to the point data
    mesh.cell_data.clear()
    mesh.cell_data['cell_vectors'] = np.ones((mesh.n_cells, 3))
    mesh.cell_data['cell_normals'] = np.tile([0.0, 0.0, 1.0], (mesh.n_cells, 1))
    mesh.cell_data['cell_texture_coordinates'] = np.zeros((mesh.n_cells, 2))
    mesh.cell_data['cell_tensors'] = np.zeros((mesh.n_cells, 9))
    mesh.cell_data.VTKObject.SetActiveTensors('cell_tensors')
    mesh.cell_data.active_vectors_name = 'cell_vectors'
    mesh.cell_data.active_normals_name = 'cell_normals'
    mesh.cell_data.active_texture_coordinates_name = 'cell_texture_coordinates'
    n_point_names = len(_ACTIVE_ATTRIBUTES) + 1
    expected = _active_names(mesh)[:n_point_names]

    output = mesh.cast_to_pointset(pass_cell_data=pass_cell_data)

    assert ('cell_vectors' in output.point_data) == pass_cell_data
    assert _active_names(output)[:n_point_names] == expected


def test_image_data_to_tetrahedra():
    grid = pv.ImageData(dimensions=(2, 2, 2))
    ugrid = grid.to_tetrahedra()
    assert ugrid.n_cells == 5


@pytest.mark.parametrize(
    'direction',
    [np.diag([-1.0, 1.0, 1.0]), [[0, -1, 0], [1, 0, 0], [0, 0, 1]]],
    ids=['reversed', 'turned'],
)
@pytest.mark.parametrize('pass_data', [True, False])
def test_image_data_to_tetrahedra_cell_ids(direction, pass_data):
    image = pv.ImageData(dimensions=(3, 4, 5), direction_matrix=direction)

    tetrahedra = image.to_tetrahedra(pass_data=pass_data)

    # Every tetrahedron lies inside the image cell that its id names
    image_centers = image.cell_centers().points[tetrahedra.cell_data['vtkOriginalCellIds']]
    distances = np.abs(tetrahedra.cell_centers().points - image_centers)
    assert distances.max() < 0.5
    assert image.cell_data.keys() == []
    assert tetrahedra.cell_data.keys() == ['vtkOriginalCellIds']
    grid_ids = image.cast_to_rectilinear_grid().to_tetrahedra().cell_data['vtkOriginalCellIds']
    assert tetrahedra.cell_data['vtkOriginalCellIds'].dtype == grid_ids.dtype


@pytest.mark.parametrize(
    'direction',
    [np.eye(3), np.diag([-1.0, 1.0, 1.0]), [[0, -1, 0], [1, 0, 0], [0, 0, 1]]],
    ids=['identity', 'reversed', 'turned'],
)
def test_image_data_to_tetrahedra_mixed_sequence(direction):
    image = pv.ImageData(dimensions=(3, 4, 5), direction_matrix=direction)
    tetrahedra_per_cell = np.full(image.n_cells, 5)
    tetrahedra_per_cell[[0, 7]] = 12

    tetrahedra = image.to_tetrahedra(mixed=tetrahedra_per_cell)

    cell_ids = tetrahedra.cell_data['vtkOriginalCellIds']
    assert np.array_equal(np.bincount(cell_ids, minlength=image.n_cells), tetrahedra_per_cell)
    # Every tetrahedron lies inside the image cell that its id names
    image_centers = image.cell_centers().points[cell_ids]
    assert np.abs(tetrahedra.cell_centers().points - image_centers).max() < 0.5


@pytest.mark.parametrize(
    'source',
    [
        lambda: pv.ImageData(dimensions=(3, 4, 5)),
        lambda: pv.RectilinearGrid(range(3), range(4), range(5)),
    ],
    ids=['ImageData', 'RectilinearGrid'],
)
@pytest.mark.parametrize(
    ('mixed', 'error', 'match'),
    [
        (123, TypeError, 'mixed must be an instance'),
        ([5, 12], ValueError, 'mixed must have a length'),
        ([5.5] * 24, ValueError, 'mixed must have integer'),
    ],
    ids=['not-sequence', 'wrong-length', 'not-integer'],
)
def test_to_tetrahedra_invalid_mixed_raises(source, mixed, error, match):
    with pytest.raises(error, match=match):
        source().to_tetrahedra(mixed=mixed)


def test_fft_and_rfft(noise_2d):
    grid = pv.ImageData(dimensions=(10, 10, 1))
    with pytest.raises(MissingDataError, match='FFT filter requires point scalars'):
        grid.fft()

    grid['cell_data'] = np.arange(grid.n_cells)
    with pytest.raises(MissingDataError, match='FFT filter requires point scalars'):
        grid.fft()

    name = noise_2d.active_scalars_name
    noise_fft = noise_2d.fft()
    assert noise_fft[name].dtype == np.complex128

    full_pass = noise_2d.fft().rfft()
    assert full_pass[name].dtype == np.complex128

    # expect FFT and and RFFT to transform from time --> freq --> time domain
    assert np.allclose(noise_2d['scalars'], full_pass[name].real)
    assert np.allclose(full_pass[name].imag, 0)

    output_scalars_name = 'out_scalars'
    # also, disable active scalars to check if it will be automatically set
    noise_2d.active_scalars_name = None
    noise_fft = noise_2d.fft(output_scalars_name=output_scalars_name)
    assert output_scalars_name in noise_fft.point_data

    noise_fft = noise_2d.fft()
    noise_fft_inactive_scalars = noise_fft.copy()
    noise_fft_inactive_scalars.active_scalars_name = None
    full_pass = noise_fft_inactive_scalars.rfft()
    assert np.allclose(full_pass.active_scalars, noise_fft.rfft().active_scalars)


@pytest.mark.parametrize(
    ('filter_name', 'args'),
    [('fft', ()), ('rfft', ()), ('low_pass', (1, 1, 1)), ('high_pass', (1, 1, 1))],
)
def test_fft_filters_do_not_modify_input_active_scalars(noise_2d, filter_name, args):
    image = noise_2d.fft()
    name = image.active_scalars_name
    expected = getattr(image, filter_name)(*args)
    image.set_active_scalars(None)

    output = getattr(image, filter_name)(*args)
    assert image.active_scalars_name is None
    assert output.active_scalars_name == name
    assert np.array_equal(output[name], expected[name])


def test_fft_does_not_activate_cell_scalars_on_input():
    image = pv.ImageData(dimensions=(10, 10, 1))
    image.cell_data['cell_data'] = np.arange(image.n_cells)
    image.set_active_scalars(None)

    with pytest.raises(MissingDataError, match='FFT filter requires point scalars'):
        image.fft()
    assert image.active_scalars_name is None


def test_fft_low_pass(noise_2d):
    name = noise_2d.active_scalars_name
    noise_no_scalars = noise_2d.copy()
    noise_no_scalars.clear_data()
    with pytest.raises(MissingDataError, match='FFT filters require point scalars'):
        noise_no_scalars.low_pass(1, 1, 1)

    noise_too_many_scalars = noise_no_scalars.copy()
    noise_too_many_scalars.point_data.set_array(np.arange(noise_2d.n_points), 'a')
    noise_too_many_scalars.point_data.set_array(np.arange(noise_2d.n_points), 'b')
    with pytest.raises(AmbiguousDataError, match='There are multiple point scalars available'):
        noise_too_many_scalars.low_pass(1, 1, 1)

    with pytest.raises(ValueError, match='must be complex data'):
        noise_2d.low_pass(1, 1, 1)

    out_zeros = noise_2d.fft().low_pass(0, 0, 0)
    assert np.allclose(out_zeros[name][1:], 0)

    out = noise_2d.fft().low_pass(1, 1, 1)
    assert not np.allclose(out[name][1:], 0)


def test_fft_high_pass(noise_2d):
    name = noise_2d.active_scalars_name
    out_zeros = noise_2d.fft().high_pass(100000, 100000, 100000)
    assert np.allclose(out_zeros[name], 0)

    out = noise_2d.fft().high_pass(10, 10, 10)
    assert not np.allclose(out[name], 0)


@pytest.mark.parametrize('binary', [True, False])
@pytest.mark.parametrize('extension', ['.vtk', '.vtr'])
def test_save_rectilinear(extension, binary, tmpdir):
    filename = str(tmpdir.mkdir('tmpdir').join(f'tmp.{extension}'))
    ogrid = examples.load_rectilinear()
    ogrid.save(filename, binary=binary)
    grid = pv.RectilinearGrid(filename)
    assert grid.n_cells == ogrid.n_cells
    assert np.allclose(grid.x, ogrid.x)
    assert np.allclose(grid.y, ogrid.y)
    assert np.allclose(grid.z, ogrid.z)
    assert grid.dimensions == ogrid.dimensions
    grid = pv.read(filename)
    assert isinstance(grid, pv.RectilinearGrid)
    assert grid.n_cells == ogrid.n_cells
    assert np.allclose(grid.x, ogrid.x)
    assert np.allclose(grid.y, ogrid.y)
    assert np.allclose(grid.z, ogrid.z)
    assert grid.dimensions == ogrid.dimensions


@pytest.mark.parametrize('binary', [True, False])
@pytest.mark.parametrize('extension', ['.vtk', '.vti'])
@pytest.mark.parametrize('reader', [pv.ImageData, pv.read])
@pytest.mark.parametrize('direction_matrix', [np.eye(3), np.diag((-1, 1, -1))])
def test_save_uniform(extension, binary, tmpdir, uniform, reader, direction_matrix):
    filename = str(tmpdir.mkdir('tmpdir').join(f'tmp{extension}'))
    is_identity_matrix = np.allclose(direction_matrix, np.eye(3))
    uniform.direction_matrix = direction_matrix

    if extension == '.vtk' and not is_identity_matrix:
        match = re.escape(
            'The direction matrix for ImageData cannot be saved using the '
            'Legacy VTK `.vtk` format.'
            '\nSee https://gitlab.kitware.com/vtk/vtk/-/issues/19663 '
            '\nUse the `.vti` extension instead (VTK ImageData format).'
        )
        with pytest.raises(ValueError, match=match):
            uniform.save(filename, binary=binary)
        return

    uniform.save(filename, binary=binary)

    grid = reader(filename)

    if extension == '.vtk' and not is_identity_matrix:
        # Direction matrix is lost
        assert not np.allclose(grid.direction_matrix, uniform.direction_matrix)
        # Add it back manually for equality check
        grid.direction_matrix = uniform.direction_matrix

    assert grid == uniform


def test_grid_points():
    """Test the points methods on ImageData and RectilinearGrid"""
    # test creation of 2d grids
    x = y = range(3)
    z = [0]
    xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')
    points = np.c_[xx.ravel(order='F'), yy.ravel(order='F'), zz.ravel(order='F')]
    grid = pv.ImageData()
    with pytest.raises(AttributeError):
        grid.points = points
    grid.origin = (0.0, 0.0, 0.0)
    grid.dimensions = (3, 3, 1)
    grid.spacing = (1, 1, 1)
    assert grid.n_points == 9
    assert grid.n_cells == 4
    assert np.allclose(grid.points, points)

    points = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
    )
    grid = pv.ImageData()
    grid.dimensions = [2, 2, 2]
    grid.spacing = [1, 1, 1]
    grid.origin = [0.0, 0.0, 0.0]
    assert np.allclose(np.unique(grid.points, axis=0), np.unique(points, axis=0))
    opts = np.c_[grid.x, grid.y, grid.z]
    assert np.allclose(np.unique(opts, axis=0), np.unique(points, axis=0))

    # Now test rectilinear grid
    grid = pv.RectilinearGrid()
    with pytest.raises(AttributeError):
        grid.points = points
    x, y, z = np.array([0, 1, 3]), np.array([0, 2.5, 5]), np.array([0, 1])
    xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')
    grid.x = x
    grid.y = y
    grid.z = z
    assert grid.dimensions == (3, 3, 2)
    assert np.allclose(grid.meshgrid, (xx, yy, zz))
    assert np.allclose(
        grid.points,
        np.c_[xx.ravel(order='F'), yy.ravel(order='F'), zz.ravel(order='F')],
    )


def test_imagedata_direction_matrix():
    # Create image data with a single voxel cell
    image = pv.ImageData(dimensions=(2, 2, 2))
    assert image.n_points == 8
    assert image.n_cells == 1

    initial_bounds = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    assert image.bounds == initial_bounds

    # Test set/get
    expected_matrix = pv.Transform().rotate_vector((1, 2, 3), 30).matrix[:3, :3]
    image.direction_matrix = expected_matrix
    assert np.array_equal(image.direction_matrix, expected_matrix)

    # Test bounds using a transformed reference box
    box = pv.Box(bounds=initial_bounds)
    box.transform(image.index_to_physical_matrix, inplace=True)
    expected_bounds = box.bounds
    assert np.allclose(image.bounds, expected_bounds)

    # Check that filters make use of the direction matrix internally
    image['data'] = np.ones((image.n_points,))
    filtered = image.threshold()
    assert filtered.bounds == expected_bounds

    # Check that points make use of the direction matrix internally
    poly_points = pv.PolyData(image.points)
    assert np.allclose(poly_points.bounds, expected_bounds)


def test_imagedata_direction_matrix_orthonormal(uniform):
    # Test matrix does not enforce orthogonality
    matrix_not_orthonormal = np.reshape(range(1, 10), (3, 3))
    uniform.direction_matrix = matrix_not_orthonormal
    assert np.array_equal(uniform.direction_matrix, matrix_not_orthonormal)


def test_imagedata_index_to_physical_matrix():
    # Create image with arbitrary translation (origin) and rotation (direction)
    image = pv.ImageData()
    vector = (1, 2, 3)
    rotation = pv.Transform().rotate_vector(vector, 30).matrix[:3, :3]
    image.origin = vector
    image.direction_matrix = rotation

    expected_transform = pv.Transform().rotate(rotation).translate(vector)
    ijk_to_xyz = image.index_to_physical_matrix
    assert np.allclose(ijk_to_xyz, expected_transform.matrix)

    xyz_to_ijk = image.physical_to_index_matrix
    assert np.allclose(xyz_to_ijk, expected_transform.inverse_matrix)

    # Test setters
    I3 = np.eye(3)
    I4 = np.eye(4)
    image.index_to_physical_matrix = I4
    assert np.allclose(image.index_to_physical_matrix, I4)
    assert np.allclose(image.spacing, (1, 1, 1))
    assert np.allclose(image.origin, (0, 0, 0))
    assert np.allclose(image.direction_matrix, I3)

    image.physical_to_index_matrix = expected_transform.inverse_matrix
    xyz_to_ijk = image.physical_to_index_matrix
    assert np.allclose(xyz_to_ijk, expected_transform.inverse_matrix)


def test_grid_extract_selection_points(struct_grid):
    grid = pv.UnstructuredGrid(struct_grid)
    sub_grid = grid.extract_points([0])
    assert sub_grid.n_cells == 1

    sub_grid = grid.extract_points(range(100))
    assert sub_grid.n_cells > 1


def test_gaussian_smooth():
    uniform = examples.load_uniform()
    active = uniform.active_scalars_name
    values = uniform.active_scalars

    uniform = uniform.gaussian_smooth(scalars=active)
    assert uniform.active_scalars_name == active
    assert uniform.active_scalars.shape == values.shape
    assert not np.all(uniform.active_scalars == values)
    values = uniform.active_scalars

    uniform = uniform.gaussian_smooth(radius_factor=5, std_dev=1.3)
    assert uniform.active_scalars_name == active
    assert uniform.active_scalars.shape == values.shape
    assert not np.all(uniform.active_scalars == values)


@pytest.mark.parametrize('ind', [range(10), np.arange(10), HEXBEAM_CELLS_BOOL])
def test_remove_cells(ind, hexbeam):
    grid_copy = hexbeam.remove_cells(ind)
    assert grid_copy.n_cells < hexbeam.n_cells


@pytest.mark.parametrize('ind', [range(10), np.arange(10), HEXBEAM_CELLS_BOOL])
def test_remove_cells_not_inplace(ind, hexbeam):
    grid_copy = hexbeam.copy()  # copy to protect
    grid_w_removed = grid_copy.remove_cells(ind)
    assert grid_w_removed.n_cells < hexbeam.n_cells
    assert grid_copy.n_cells == hexbeam.n_cells


def test_remove_cells_invalid(hexbeam):
    grid_copy = hexbeam.copy()
    with pytest.raises(ValueError):  # noqa: PT011
        grid_copy.remove_cells(np.ones(10, dtype=bool), inplace=True)


@pytest.mark.parametrize('ind', [range(10), np.arange(10), STRUCTGRID_CELLS_BOOL])
def test_hide_cells(ind, struct_grid):
    struct_grid.hide_cells(ind, inplace=True)
    assert struct_grid.HasAnyBlankCells()

    out = struct_grid.hide_cells(ind, inplace=False)
    assert id(out) != id(struct_grid)
    assert out.HasAnyBlankCells()

    with pytest.raises(ValueError, match='Boolean array size must match'):
        struct_grid.hide_cells(np.ones(10, dtype=bool), inplace=True)


@pytest.mark.parametrize('ind', [range(10), np.arange(10), STRUCTGRID_POINTS_BOOL])
def test_hide_points(ind, struct_grid):
    struct_grid.hide_points(ind)
    assert struct_grid.HasAnyBlankPoints()

    with pytest.raises(ValueError, match='Boolean array size must match'):
        struct_grid.hide_points(np.ones(10, dtype=bool))


def test_set_extent():
    uni_grid = pv.ImageData(dimensions=[10, 10, 10])
    with pytest.raises(ValueError):  # noqa: PT011
        uni_grid.extent = [0, 1]

    extent = [0, 1, 0, 1, 0, 1]
    uni_grid.extent = extent
    assert np.array_equal(uni_grid.extent, extent)


def test_set_extent_width_spacing():
    grid = pv.ImageData(
        dimensions=(10, 10, 10),
        origin=(-0.5, -0.3, -0.1),
        spacing=(0.1, 0.05, 0.01),
    )
    grid.extent = (5, 9, 0, 9, 0, 9)
    assert np.allclose(grid.x[:5], [0.0, 0.1, 0.2, 0.3, 0.4])


def test_imagedata_offset():
    grid = pv.ImageData()
    offset = (1, 2, 3)
    grid.extent = (offset[0], 9, offset[1], 9, offset[2], 9)
    actual_dimensions = grid.dimensions
    actual_offset = grid.offset
    assert isinstance(actual_offset, tuple)
    assert actual_offset == offset
    # Test to make sure dimensions are unchanged since setting offset
    # modifies the extent which could modify dimensions.
    assert grid.dimensions == actual_dimensions


_EXTENT_GRIDS = {
    'ImageData': lambda: pv.ImageData(dimensions=(3, 4, 5)),
    'RectilinearGrid': lambda: pv.ImageData(dimensions=(3, 4, 5)).cast_to_rectilinear_grid(),
    'StructuredGrid': lambda: pv.ImageData(dimensions=(3, 4, 5)).cast_to_structured_grid(),
    'ExplicitStructuredGrid': examples.load_explicit_structured,
}


@pytest.fixture(params=_EXTENT_GRIDS.values(), ids=_EXTENT_GRIDS.keys())
def extent_grid(request):
    return request.param()


_FIXED_DIMS_GRIDS = ['RectilinearGrid', 'ExplicitStructuredGrid']


@pytest.fixture(params=[_EXTENT_GRIDS[name] for name in _FIXED_DIMS_GRIDS], ids=_FIXED_DIMS_GRIDS)
def fixed_dims_grid(request):
    return request.param()


def test_structured_data_repr_has_dimensions(extent_grid):
    dims = extent_grid.dimensions
    assert f'Dimensions:   {dims[0]}, {dims[1]}, {dims[2]}\n' in repr(extent_grid)


def test_offset_round_trip(extent_grid):
    dims = extent_grid.dimensions
    extent_grid.offset = (-2, 3, -4)
    assert extent_grid.offset == (-2, 3, -4)
    assert isinstance(extent_grid.offset, tuple)
    assert extent_grid.dimensions == dims
    assert extent_grid.extent == (-2, dims[0] - 3, 3, dims[1] + 2, -4, dims[2] - 5)

    extent_grid.offset = 1
    assert extent_grid.offset == (1, 1, 1)
    assert extent_grid.dimensions == dims


def test_extent_round_trip(extent_grid):
    dims = extent_grid.dimensions
    extent = (-1, dims[0] - 2, 5, dims[1] + 4, 0, dims[2] - 1)
    extent_grid.extent = np.array(extent)
    assert extent_grid.extent == extent
    assert isinstance(extent_grid.extent, tuple)
    assert extent_grid.offset == (-1, 5, 0)
    assert extent_grid.dimensions == dims


@pytest.mark.parametrize('deep', [True, False])
def test_extent_preserved_by_copy(extent_grid, deep):
    extent_grid.offset = (-1, 2, -3)
    copied = extent_grid.copy(deep=deep)
    assert copied.extent == extent_grid.extent
    assert copied.offset == (-1, 2, -3)


@pytest.mark.parametrize('name', ['RectilinearGrid', 'StructuredGrid', 'ExplicitStructuredGrid'])
def test_offset_keeps_points(name):
    grid = _EXTENT_GRIDS[name]()
    points = grid.points.copy()
    grid.offset = (-1, 2, -3)
    assert np.array_equal(grid.points, points)


@pytest.mark.parametrize(
    ('offset', 'match'),
    [((1.5, 0, 0), 'integer-like'), ((1, 2), 'shape'), ((1, 2, 3, 4), 'shape')],
)
def test_offset_raises(extent_grid, offset, match):
    with pytest.raises(ValueError, match=match):
        extent_grid.offset = offset


@pytest.mark.parametrize(
    ('extent', 'match'), [((0, 1, 0, 1), 'length'), ((0.5, 1, 0, 1, 0, 1), 'integer-like')]
)
def test_extent_raises(extent_grid, extent, match):
    with pytest.raises(ValueError, match=match):
        extent_grid.extent = extent


_FIXED_DIMENSIONS_HINTS = {
    'RectilinearGrid': (
        'Set the x, y and z coordinates to resize it, or the offset to shift its extent.'
    ),
    'ExplicitStructuredGrid': 'Set the offset to shift the extent instead.',
}


def test_extent_cannot_change_fixed_dimensions(fixed_dims_grid):
    extent = fixed_dims_grid.extent
    dims = fixed_dims_grid.dimensions
    hint = _FIXED_DIMENSIONS_HINTS[type(fixed_dims_grid).__name__]
    match = re.escape(
        f'Cannot change the dimensions of `{type(fixed_dims_grid).__name__}` from {dims} '
        f'to (2, 2, 2). {hint}'
    )
    with pytest.raises(ValueError, match=match):
        fixed_dims_grid.extent = (1, 2, 1, 2, 1, 2)
    assert fixed_dims_grid.extent == extent


def test_fixed_dimensions_cannot_be_set(fixed_dims_grid):
    dims = fixed_dims_grid.dimensions
    name = type(fixed_dims_grid).__name__
    article = 'an' if name == 'ExplicitStructuredGrid' else 'a'
    match = re.escape(
        f'The dimensions of {article} `{name}` are implicitly defined and thus cannot be set. '
        f'{_FIXED_DIMENSIONS_HINTS[name]}'
    )
    with pytest.raises(AttributeError, match=match):
        fixed_dims_grid.dimensions = dims


@pytest.mark.parametrize('attr', ['dimensions', 'extent'])
def test_structured_grid_dimensions_must_match_points(attr):
    grid = _EXTENT_GRIDS['StructuredGrid']()
    grid.offset = (1, 2, 3)
    value = (2, 2, 2) if attr == 'dimensions' else (1, 2, 2, 3, 3, 4)
    match = re.escape(
        'Dimensions (2, 2, 2) do not match the 60 points of the `StructuredGrid`. '
        'Set the points before the dimensions.'
    )
    with pytest.raises(ValueError, match=match):
        setattr(grid, attr, value)
    assert grid.extent == (1, 3, 2, 5, 3, 7)


def test_structured_grid_reshape_keeps_offset():
    grid = _EXTENT_GRIDS['StructuredGrid']()
    grid.offset = (1, 2, 3)
    grid.dimensions = (5, 4, 3)
    assert grid.extent == (1, 5, 2, 5, 3, 5)


def test_empty_structured_grid_dimensions():
    grid = pv.StructuredGrid()
    grid.dimensions = (2, 3, 4)
    assert grid.dimensions == (2, 3, 4)


def test_explicit_structured_grid_empty_extent():
    grid = pv.ExplicitStructuredGrid()
    assert grid.extent == (0, -1, 0, -1, 0, -1)
    assert grid.dimensions == (0, 0, 0)
    assert grid.offset == (0, 0, 0)


@pytest.mark.needs_vtk_version(9, 4, reason='empty extent has a phantom cell and segfaults')
def test_explicit_structured_grid_empty_n_cells():
    assert pv.ExplicitStructuredGrid().n_cells == 0


def test_explicit_structured_grid_offset_keeps_cells():
    grid = examples.load_explicit_structured()
    connectivity = grid.cast_to_unstructured_grid().cell_connectivity
    neighbors = grid.neighbors(10)
    grid.offset = (2, -1, 5)
    assert np.array_equal(grid.cast_to_unstructured_grid().cell_connectivity, connectivity)
    assert grid.neighbors(10) == neighbors


def test_explicit_structured_grid_offset_keeps_links():
    grid = examples.load_explicit_structured()
    grid.BuildLinks()
    links = grid.GetLinks()
    size = links.GetActualMemorySize()
    grid.offset = (2, -1, 5)
    assert grid.GetLinks() is links
    assert links.GetActualMemorySize() == size


def test_image_data_dimensions_keep_offset():
    grid = pv.ImageData(dimensions=(3, 4, 5))
    grid.offset = (1, -2, 3)
    grid.dimensions = (2, 3, 4)
    assert grid.extent == (1, 2, -2, 0, 3, 6)


def test_rectilinear_grid_coordinates_keep_offset():
    grid = _EXTENT_GRIDS['RectilinearGrid']()
    grid.offset = (1, -2, 3)
    grid.x = np.arange(6.0)
    assert grid.extent == (1, 6, -2, 1, 3, 7)
    assert grid.dimensions == (6, 4, 5)


@pytest.mark.parametrize(
    ('dims', 'match'),
    [
        ((1, 2), 'Dimensions has shape'),
        ((-1, 2, 2), 'Dimensions values must all be greater than or equal to 0'),
        ((1.5, 2, 2), 'Dimensions must have integer-like values'),
    ],
)
@pytest.mark.parametrize('name', ['ImageData', 'StructuredGrid'])
def test_dimensions_raises(name, dims, match):
    grid = _EXTENT_GRIDS[name]()
    with pytest.raises(ValueError, match=match):
        grid.dimensions = dims


@pytest.mark.parametrize('extent', [(0, -1, 0, 2, 0, 2), (0, 2, 0, -1, 0, -1)])
def test_extent_mixed_zero_dimensions_raises(extent_grid, extent):
    old_extent = extent_grid.extent
    new_dims = (extent[1] - extent[0] + 1, extent[3] - extent[2] + 1, extent[5] - extent[4] + 1)
    match = re.escape(
        f'Extent {extent} has dimensions {new_dims}, which must be all zero (empty) or all '
        'positive.'
    )
    with pytest.raises(ValueError, match=match):
        extent_grid.extent = extent
    assert extent_grid.extent == old_extent


@pytest.mark.parametrize('name', ['ImageData', 'StructuredGrid'])
def test_dimensions_mixed_zero_raises(name):
    grid = _EXTENT_GRIDS[name]()
    match = re.escape('Dimensions (0, 3, 3) must be all zero (empty) or all positive.')
    with pytest.raises(ValueError, match=match):
        grid.dimensions = (0, 3, 3)


def test_offset_shifts_mixed_zero_grid():
    vtk_image = _vtk.vtkImageData()
    vtk_image.SetDimensions(1, 0, 0)
    image = pv.wrap(vtk_image)
    image.offset = (1, 2, 3)
    assert image.offset == (1, 2, 3)
    assert image.dimensions == (1, 0, 0)

    grid = pv.RectilinearGrid([0.0, 1.0, 2.0], [0.0, 1.0])
    grid.z = np.array([])
    dims = grid.dimensions
    grid.offset = (1, 2, 3)
    assert grid.offset == (1, 2, 3)
    assert grid.dimensions == dims


@pytest.mark.parametrize('make_grid', [_EXTENT_GRIDS['ImageData'], pv.StructuredGrid])
def test_dimensions_all_zero_empties_grid(make_grid):
    grid = make_grid()
    grid.offset = (1, 2, 3)
    grid.dimensions = (0, 0, 0)
    assert grid.dimensions == (0, 0, 0)
    assert grid.offset == (1, 2, 3)
    assert grid.n_points == 0


def test_extent_negative_dimensions_raises(extent_grid):
    extent = extent_grid.extent
    match = re.escape(
        'Extent (5, 0, 0, 1, 0, 1) has negative dimensions (-4, 2, 2). Each maximum must be at '
        'least its minimum minus 1.'
    )
    with pytest.raises(ValueError, match=match):
        extent_grid.extent = (5, 0, 0, 1, 0, 1)
    assert extent_grid.extent == extent


def test_unstructured_grid_cast_to_explicit_structured_grid():
    grid = examples.load_explicit_structured()
    grid = grid.hide_cells(range(80, 120))
    grid = grid.cast_to_unstructured_grid()
    grid = grid.cast_to_explicit_structured_grid()
    assert grid.n_cells == 120
    assert grid.n_points == 210
    assert grid.bounds == (0.0, 80.0, 0.0, 50.0, 0.0, 6.0)
    assert 'BLOCK_I' in grid.cell_data
    assert 'BLOCK_J' in grid.cell_data
    assert 'BLOCK_K' in grid.cell_data
    assert 'vtkGhostType' in grid.cell_data
    assert np.count_nonzero(grid.cell_data['vtkGhostType']) == 40


def test_unstructured_grid_cast_to_explicit_structured_grid_raises():
    with pytest.raises(
        TypeError,
        match="'BLOCK_I', 'BLOCK_J' and 'BLOCK_K' cell arrays are required",
    ):
        pv.UnstructuredGrid().cast_to_explicit_structured_grid()


def test_explicit_structured_grid_init():
    grid = examples.load_explicit_structured()
    assert isinstance(grid, pv.ExplicitStructuredGrid)
    assert grid.n_cells == 120
    assert grid.n_points == 210
    assert grid.bounds == (0.0, 80.0, 0.0, 50.0, 0.0, 6.0)
    assert repr(grid) == str(grid)
    assert 'N Cells' in str(grid)
    assert 'N Points' in str(grid)
    assert 'N Arrays' in str(grid)

    dims = (2, 2, 3)
    cells = {pv.CellType.HEXAHEDRON: np.arange(16).reshape(2, 8)}
    points = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.0, 0.0, 2.0],
        [1.0, 0.0, 2.0],
        [1.0, 1.0, 2.0],
        [0.0, 1.0, 2.0],
    ]
    grid = pv.ExplicitStructuredGrid(dims, cells, points)
    assert grid.n_cells == 2
    assert grid.n_points == 16
    if _SUPPORTS_FIXED_SIZE_STORAGE:
        assert grid.GetCells().IsStorageFixedSize()


def test_explicit_structured_grid_cast_to_unstructured_grid():
    block_i = np.fromstring(
        """
        0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0
        1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1
        2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2
        3 0 1 2 3 0 1 2 3
        """,
        sep=' ',
        dtype=int,
    )

    block_j = np.fromstring(
        """
        0 0 0 0 1 1 1 1 2 2 2 2 3 3 3 3 4 4 4 4 0 0 0 0 1 1 1 1 2 2 2 2 3 3 3 3 4
        4 4 4 0 0 0 0 1 1 1 1 2 2 2 2 3 3 3 3 4 4 4 4 0 0 0 0 1 1 1 1 2 2 2 2 3 3
        3 3 4 4 4 4 0 0 0 0 1 1 1 1 2 2 2 2 3 3 3 3 4 4 4 4 0 0 0 0 1 1 1 1 2 2 2
        2 3 3 3 3 4 4 4 4
        """,
        sep=' ',
        dtype=int,
    )

    block_k = np.fromstring(
        """
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
        1 1 1 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 3 3 3 3 3 3 3 3 3 3 3 3 3 3
        3 3 3 3 3 3 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 5 5 5 5 5 5 5 5 5 5 5
        5 5 5 5 5 5 5 5 5
        """,
        sep=' ',
        dtype=int,
    )

    grid = examples.load_explicit_structured()
    grid = grid.cast_to_unstructured_grid()
    assert isinstance(grid, pv.UnstructuredGrid)
    assert 'BLOCK_I' in grid.cell_data
    assert 'BLOCK_J' in grid.cell_data
    assert 'BLOCK_K' in grid.cell_data
    assert np.array_equal(grid.cell_data['BLOCK_I'], block_i)
    assert np.array_equal(grid.cell_data['BLOCK_J'], block_j)
    assert np.array_equal(grid.cell_data['BLOCK_K'], block_k)


def test_explicit_structured_grid_save():
    grid = examples.load_explicit_structured()
    grid = grid.hide_cells(range(80, 120))
    grid.save('grid.vtu')
    grid = pv.ExplicitStructuredGrid('grid.vtu')
    assert grid.n_cells == 120
    assert grid.n_points == 210
    assert grid.bounds == (0.0, 80.0, 0.0, 50.0, 0.0, 6.0)
    assert np.count_nonzero(grid.cell_data['vtkGhostType']) == 40
    Path('grid.vtu').unlink()


def test_explicit_structured_grid_save_raises():
    with pytest.raises(ValueError, match=r'Cannot save texture of a pointset.'):
        examples.load_explicit_structured().save('test.vtu', texture=np.array([]))


def test_explicit_structured_grid_hide_cells():
    ghost = np.asarray(
        """
     0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
     0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
     0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
     0  0  0  0  0  0  0  0 32 32 32 32 32 32 32 32 32 32 32 32 32 32 32 32
    32 32 32 32 32 32 32 32 32 32 32 32 32 32 32 32 32 32 32 32 32 32 32 32
    """.split(),  # noqa: SIM905
        dtype=np.uint8,
    )

    grid = examples.load_explicit_structured()

    copy = grid.hide_cells(range(80, 120))
    assert isinstance(copy, pv.ExplicitStructuredGrid)
    assert 'vtkGhostType' in copy.cell_data
    assert 'vtkGhostType' not in grid.cell_data
    assert np.array_equal(copy.cell_data['vtkGhostType'], ghost)

    out = grid.hide_cells(range(80, 120), inplace=True)
    assert out is grid
    assert 'vtkGhostType' in grid.cell_data
    assert np.array_equal(grid.cell_data['vtkGhostType'], ghost)


def test_explicit_structured_grid_show_cells():
    grid = examples.load_explicit_structured()
    grid.hide_cells(range(80, 120), inplace=True)

    copy = grid.show_cells()
    assert isinstance(copy, pv.ExplicitStructuredGrid)
    assert 'vtkGhostType' in copy.cell_data
    assert np.count_nonzero(copy.cell_data['vtkGhostType']) == 0
    assert np.count_nonzero(grid.cell_data['vtkGhostType']) == 40

    out = grid.show_cells(inplace=True)
    assert out is grid
    assert np.count_nonzero(grid.cell_data['vtkGhostType']) == 0


def test_explicit_structured_grid_dimensions():
    grid = examples.load_explicit_structured()
    assert isinstance(grid.dimensions, tuple)
    assert isinstance(grid.dimensions[0], int)
    assert len(grid.dimensions) == 3
    assert grid.dimensions == (5, 6, 7)


def test_explicit_structured_grid_visible_bounds():
    grid = examples.load_explicit_structured()
    grid = grid.hide_cells(range(80, 120))
    assert isinstance(grid.visible_bounds, tuple)
    assert all(isinstance(x, float) for x in grid.visible_bounds)
    assert len(grid.visible_bounds) == 6
    assert grid.visible_bounds == (0.0, 80.0, 0.0, 50.0, 0.0, 4.0)


def test_structured_grid_getitem_array():
    grid = pv.StructuredGrid(*np.meshgrid(*[np.arange(4, dtype=float)] * 3, indexing='ij'))
    grid.point_data['data'] = np.arange(grid.n_points)

    assert np.array_equal(grid['data'], grid['data', 'point'])


def test_explicit_structured_grid_cell_id():
    grid = examples.load_explicit_structured()

    ind = grid.cell_id((3, 4, 0))
    assert isinstance(ind, int)
    assert ind == 19

    ind = grid.cell_id([(3, 4, 0), (3, 2, 1), (1, 0, 2), (2, 3, 2)])
    assert isinstance(ind, np.ndarray)
    assert np.issubdtype(ind.dtype, np.integer)
    assert np.array_equal(ind, [19, 31, 41, 54])


def test_explicit_structured_grid_cell_coords():
    grid = examples.load_explicit_structured()

    coords = grid.cell_coords(19)
    assert isinstance(coords, np.ndarray)
    assert np.issubdtype(coords.dtype, np.integer)
    assert np.array_equal(coords, (3, 4, 0))

    coords = grid.cell_coords((19, 31, 41, 54))
    assert isinstance(coords, np.ndarray)
    assert np.issubdtype(coords.dtype, np.integer)
    assert np.array_equal(coords, [(3, 4, 0), (3, 2, 1), (1, 0, 2), (2, 3, 2)])


def test_explicit_structured_grid_cell_id_rejects_floats():
    grid = examples.load_explicit_structured()
    with pytest.raises(TypeError, match='Cell coordinates must be integers, got dtype float64'):
        grid.cell_id((3.0, 4.0, 0.0))


def test_explicit_structured_grid_cell_coords_rejects_floats():
    grid = examples.load_explicit_structured()
    with pytest.raises(TypeError, match='Cell IDs must be integers, got dtype float64'):
        grid.cell_coords((19.0, 31.0))


def test_explicit_structured_grid_cell_lookups_accept_bools():
    grid = examples.load_explicit_structured()
    assert grid.cell_id(np.array([True, False, True])) == grid.cell_id((1, 0, 1))
    assert np.array_equal(grid.cell_coords(np.array([True, False])), grid.cell_coords((1, 0)))


def test_explicit_structured_grid_neighbors():
    grid = examples.load_explicit_structured()

    with pytest.raises(ValueError, match='Invalid value for `rel`'):
        indices = grid.neighbors(0, rel='foo')

    for rel in ['topological', 'connectivity', 'geometric']:
        indices = grid.neighbors(0, rel=rel)
        assert isinstance(indices, list)
        assert all(isinstance(ind, int) for ind in indices)
        assert indices == [1, 4, 20]

        # Cell zero is a neighbor like any other
        assert grid.neighbors(1, rel=rel) == [0, 2, 5, 21]


@pytest.mark.skipif(
    sys.maxsize <= 2**32,
    reason='Fails on 32-bit systems, see https://github.com/pyvista/pyvista/issues/8841',
)
def test_explicit_structured_grid_compute_connectivity():
    connectivity = np.asarray(
        """
    42 43 43 41 46 47 47 45 46 47 47 45 46 47 47 45 38 39 39 37 58 59 59 57
    62 63 63 61 62 63 63 61 62 63 63 61 54 55 55 53 58 59 59 57 62 63 63 61
    62 63 63 61 62 63 63 61 54 55 55 53 58 59 59 57 62 63 63 61 62 63 63 61
    62 63 63 61 54 55 55 53 58 59 59 57 62 63 63 61 62 63 63 61 62 63 63 61
    54 55 55 53 26 27 27 25 30 31 31 29 30 31 31 29 30 31 31 29 22 23 23 21
    """.split(),  # noqa: SIM905
        dtype=int,
    )

    grid = examples.load_explicit_structured()
    assert 'ConnectivityFlags' not in grid.cell_data

    copy = grid.compute_connectivity()
    assert isinstance(copy, pv.ExplicitStructuredGrid)
    assert 'ConnectivityFlags' in copy.cell_data
    assert 'ConnectivityFlags' not in grid.cell_data
    assert np.array_equal(copy.cell_data['ConnectivityFlags'], connectivity)

    out = grid.compute_connectivity(inplace=True)
    assert out is grid
    assert 'ConnectivityFlags' in grid.cell_data
    assert np.array_equal(grid.cell_data['ConnectivityFlags'], connectivity)


@pytest.mark.skipif(
    sys.maxsize <= 2**32,
    reason='Fails on 32-bit systems, see https://github.com/pyvista/pyvista/issues/8841',
)
def test_explicit_structured_grid_compute_connections():
    connections = np.asarray(
        """
    3 4 4 3 4 5 5 4 4 5 5 4 4 5 5 4 3 4 4 3 4 5 5 4 5 6 6 5 5 6 6 5 5 6 6 5 4
    5 5 4 4 5 5 4 5 6 6 5 5 6 6 5 5 6 6 5 4 5 5 4 4 5 5 4 5 6 6 5 5 6 6 5 5 6
    6 5 4 5 5 4 4 5 5 4 5 6 6 5 5 6 6 5 5 6 6 5 4 5 5 4 3 4 4 3 4 5 5 4 4 5 5
    4 4 5 5 4 3 4 4 3
    """.split(),  # noqa: SIM905
        dtype=int,
    )

    grid = examples.load_explicit_structured()
    assert 'number_of_connections' not in grid.cell_data

    copy = grid.compute_connections()
    assert isinstance(copy, pv.ExplicitStructuredGrid)
    assert 'number_of_connections' in copy.cell_data
    assert 'number_of_connections' not in grid.cell_data
    assert np.array_equal(copy.cell_data['number_of_connections'], connections)

    grid.compute_connections(inplace=True)
    assert 'number_of_connections' in grid.cell_data
    assert np.array_equal(grid.cell_data['number_of_connections'], connections)


def test_explicit_structured_grid_raise_init():
    with pytest.raises(ValueError, match='Too many args'):
        pv.ExplicitStructuredGrid(1, 2, 3, True)

    with pytest.raises(ValueError, match='Expected dimensions to be length 3'):
        pv.ExplicitStructuredGrid((1, 2), np.random.default_rng().random((4, 3)))

    with pytest.raises(ValueError, match='Expected dimensions to be length 3'):
        pv.ExplicitStructuredGrid(
            (1, 2),
            np.random.default_rng().integers(10, size=9),
            np.random.default_rng().random((8, 3)),
        )

    with pytest.raises(ValueError, match='Expected cells to be length 54'):
        pv.ExplicitStructuredGrid(
            (2, 3, 4),
            np.random.default_rng().integers(10, size=9 * 6 - 1),
            np.random.default_rng().random((8, 3)),
        )

    with pytest.raises(ValueError, match='Expected cells to be a single cell of type 12'):
        pv.ExplicitStructuredGrid(
            (2, 3, 4),
            {CellType.QUAD: np.random.default_rng().integers(10, size=(10, 8))},
            np.random.default_rng().random((8, 3)),
        )

    with pytest.raises(ValueError, match='Expected cells to be of shape'):
        pv.ExplicitStructuredGrid(
            (2, 3, 4),
            {CellType.HEXAHEDRON: np.random.default_rng().integers(10, size=(10, 8))},
            np.random.default_rng().random((8, 3)),
        )


def test_explicit_structured_grid_clean():
    grid = examples.load_explicit_structured()

    # Duplicate points
    ugrid = grid.cast_to_unstructured_grid().copy()
    cells = ugrid.cells.reshape((ugrid.n_cells, 9))[:, 1:]
    ugrid.cells = np.column_stack(
        (
            np.full(ugrid.n_cells, 8),
            np.arange(8 * ugrid.n_cells).reshape((ugrid.n_cells, 8)),
        )
    ).ravel()
    ugrid.points = np.concatenate(ugrid.points[cells])
    assert ugrid.n_points == 960

    egrid = ugrid.cast_to_explicit_structured_grid().clean()
    assert egrid.n_points == grid.n_points


def test_structured_grid_cast_to_explicit_structured_grid():
    grid = examples.download_office()
    grid = grid.hide_cells(np.arange(80, 120))
    grid = pv.ExplicitStructuredGrid(grid)
    assert grid.n_cells == 7220
    assert grid.n_points == 8400
    assert 'vtkGhostType' in grid.cell_data
    assert (grid.cell_data['vtkGhostType'] > 0).sum() == 40


def test_structured_grid_cast_to_explicit_structured_grid_raises():
    xrng = np.arange(-10, 10, 20, dtype=np.float32)
    x, y, z = np.meshgrid(*[xrng] * 3, indexing='ij')
    grid = pv.StructuredGrid(x, y, z)
    with pytest.raises(
        TypeError,
        match=r'Only 3D structured grid can be casted to an explicit structured grid.',
    ):
        grid.cast_to_explicit_structured_grid()


def test_copy_no_copy_wrap_object(datasets):
    for dataset in datasets:
        # different dataset types have different copy behavior for points
        # use point data which is common
        dataset['data'] = np.ones(dataset.n_points)
        new_dataset = type(dataset)(dataset)
        new_dataset['data'] += 1
        assert np.array_equal(new_dataset['data'], dataset['data'])

    for dataset in datasets:
        # different dataset types have different copy behavior for points
        # use point data which is common
        dataset['data'] = np.ones(dataset.n_points)
        new_dataset = type(dataset)(dataset, deep=True)
        new_dataset['data'] += 1
        assert not np.any(new_dataset['data'] == dataset['data'])


def test_copy_no_copy_wrap_object_vtk9(datasets_vtk9):
    for dataset in datasets_vtk9:
        # different dataset types have different copy behavior for points
        # use point data which is common
        dataset['data'] = np.ones(dataset.n_points)
        new_dataset = type(dataset)(dataset)
        new_dataset['data'] += 1
        assert np.array_equal(new_dataset['data'], dataset['data'])

    for dataset in datasets_vtk9:
        # different dataset types have different copy behavior for points
        # use point data which is common
        dataset['data'] = np.ones(dataset.n_points)
        new_dataset = type(dataset)(dataset, deep=True)
        new_dataset['data'] += 1
        assert not np.any(new_dataset['data'] == dataset['data'])


@pytest.mark.parametrize('grid_class', [pv.RectilinearGrid, pv.ImageData])
@pytest.mark.parametrize(
    ('dimensionality', 'dimensions'),
    [(0, (1, 1, 1)), (1, (1, 42, 1)), (2, (42, 1, 142)), (3, (2, 42, 142))],
)
def test_grid_dimensionality(grid_class, dimensionality, dimensions):
    if grid_class == pv.ImageData:
        grid = grid_class(dimensions=dimensions)
    elif grid_class == pv.RectilinearGrid:
        grid = grid_class(range(dimensions[0]), range(dimensions[1]), range(dimensions[2]))

    assert grid.dimensionality == dimensionality
    assert grid.dimensionality == grid.get_cell(0).GetCellDimension()


@pytest.mark.parametrize('arg', [1, True, object()])
def test_rect_grid_raises(arg):
    with pytest.raises(
        TypeError,
        match=re.escape(f'Type ({type(arg)}) not understood by `RectilinearGrid`'),
    ):
        pv.RectilinearGrid(arg)


@given(args=st.lists(st.none(), min_size=2, max_size=3))
def test_rect_grid_raises_args(args):
    with pytest.raises(
        TypeError,
        match=re.escape('Arguments not understood by `RectilinearGrid`.'),
    ):
        pv.RectilinearGrid(*args)


@pytest.fixture
def empty_poly_cast_to_ugrid():
    def get_cell_types(mesh):
        return (
            mesh.GetCellTypes() if pv.vtk_version_info >= (9, 6, 0) else mesh.GetCellTypesArray()
        )

    cast_ugrid = pv.PolyData().cast_to_unstructured_grid()

    # Likely VTK bug, these should not be None but they are
    assert cast_ugrid.GetCells() is None
    assert get_cell_types(cast_ugrid) is None

    # Make sure a proper ugrid does not have these as None
    ugrid = pv.UnstructuredGrid()
    assert isinstance(ugrid.GetCells(), _vtk.vtkCellArray)
    assert isinstance(get_cell_types(ugrid), _vtk.vtkUnsignedCharArray)

    return cast_ugrid


def test_cells_empty(empty_poly_cast_to_ugrid):
    assert empty_poly_cast_to_ugrid.cells.size == 0


def test_celltypes_empty(empty_poly_cast_to_ugrid, hexbeam):
    celltypes = empty_poly_cast_to_ugrid.celltypes
    assert celltypes.size == 0
    assert celltypes.dtype == hexbeam.celltypes.dtype


def test_cell_connectivity_empty(empty_poly_cast_to_ugrid, hexbeam):
    connectivity = empty_poly_cast_to_ugrid.cell_connectivity
    assert connectivity.size == 0
    assert connectivity.dtype == hexbeam.cell_connectivity.dtype


@pytest.fixture
def appended_images():
    def create_slice(ind: 0):
        im = pv.ImageData(dimensions=(3, 3, 1), offset=(0, 0, ind))
        im.point_data['data'] = np.ones((im.n_points,)) * ind
        return im

    slice0 = create_slice(0)
    slice1 = create_slice(1)

    append = _vtk.vtkImageAppend()
    append.SetAppendAxis(2)
    append.AddInputData(slice0)
    append.AddInputData(slice1)
    append.Update()
    return slice0, slice1, pv.wrap(append.GetOutput())


@pytest.fixture
def appended_images_with_offset(appended_images):
    offset = (1, 2, 3)
    slice0, slice1, appended = appended_images
    slice0.offset = slice0.offset + np.array(offset)
    slice1.offset = slice1.offset + np.array(offset)
    appended.offset = appended.offset + np.array(offset)
    return slice0, slice1, appended


def test_imagedata_slice_index_with_slice(uniform):
    sliced = uniform.slice_index(slice(10), slice(0, 10), slice(None))
    assert sliced == uniform


def test_imagedata_slice_index_strict_index(uniform):
    rng = [None, uniform.dimensions[0] + 1]
    uniform.slice_index(rng)  # No error
    match = (
        'The requested volume of interest (0, 10, 0, 9, 0, 9) '
        "is outside the input's extent (0, 9, 0, 9, 0, 9)."
    )
    with pytest.raises(IndexError, match=re.escape(match)):
        uniform.slice_index(rng, strict_index=True)

    rng = [-uniform.dimensions[0] - 1, None]
    uniform.slice_index(rng)  # No error
    match = (
        'The requested volume of interest (-1, 9, 0, 9, 0, 9) '
        "is outside the input's extent (0, 9, 0, 9, 0, 9)."
    )
    with pytest.raises(IndexError, match=re.escape(match)):
        uniform.slice_index(rng, strict_index=True)


@pytest.mark.parametrize('use_slice_index', [True, False])
@pytest.mark.parametrize('add_offset', [True, False])
def test_imagedata_slice_index_integer(
    appended_images, appended_images_with_offset, add_offset, use_slice_index
):
    meshes = appended_images_with_offset if add_offset else appended_images
    slice0, slice1, appended = meshes

    # Slice with integer
    z = 0
    sliced = appended.slice_index(k=z) if use_slice_index else appended[:, :, z]
    assert sliced == slice0

    # Slice with negative integer
    z = -1
    sliced = appended.slice_index(k=z) if use_slice_index else appended[:, :, z]
    assert sliced == slice1


@pytest.mark.parametrize('use_slice_index', [True, False])
@pytest.mark.parametrize('add_offset', [True, False])
def test_imagedata_slice_index_range(
    appended_images, appended_images_with_offset, add_offset, use_slice_index
):
    meshes = appended_images_with_offset if add_offset else appended_images
    _slice0, _slice1, appended = meshes
    x_dim, y_dim, z_dim = appended.dimensions

    # Slice with index range equal to dimensions
    lower = 0
    sliced = (
        appended.slice_index(i=[lower, x_dim], j=[lower, y_dim], k=[lower, z_dim])
        if use_slice_index
        else appended[lower:x_dim, lower:y_dim, lower:z_dim]
    )
    assert sliced == appended

    # Slice with unspecified start and stop index
    lower = 0
    upper_x = x_dim
    upper_z = z_dim
    sliced = (
        appended.slice_index(i=[None, upper_x], j=[lower, None], k=[lower, upper_z])
        if use_slice_index
        else appended[:upper_x, lower:, lower:upper_z]
    )
    assert sliced == appended


@pytest.mark.parametrize('use_slice_index', [True, False])
@pytest.mark.parametrize('add_offset', [True, False])
def test_imagedata_slice_index_range_upper_bounds(
    appended_images, appended_images_with_offset, add_offset, use_slice_index
):
    meshes = appended_images_with_offset if add_offset else appended_images
    _slice0, _slice1, appended = meshes
    x_dim, y_dim, z_dim = appended.dimensions

    # Slice with upper range larger than dimensions
    lower = 0
    extra = 2
    sliced = (
        appended.slice_index(
            i=[lower, x_dim + extra], j=[lower, y_dim + extra], k=[lower, z_dim + extra]
        )
        if use_slice_index
        else appended[lower : x_dim + extra, lower : y_dim + extra, lower : z_dim + extra]
    )
    assert sliced == appended


@pytest.mark.parametrize('use_slice_index', [True, False])
@pytest.mark.parametrize('add_offset', [True, False])
def test_imagedata_slice_index_negative_range(
    appended_images, appended_images_with_offset, add_offset, use_slice_index
):
    meshes = appended_images_with_offset if add_offset else appended_images
    _slice0, _slice1, appended = meshes
    x_dim, y_dim, z_dim = appended.dimensions

    # Slice with negative stop index
    lower = 0
    upper = -1
    sliced_stop = (
        appended.slice_index(i=[lower, upper], j=[lower, upper], k=[lower, upper])
        if use_slice_index
        else appended[lower:upper, lower:upper, lower:upper]
    )
    assert sliced_stop.dimensions == (x_dim + upper, y_dim + upper, z_dim + upper)

    # Slice with negative start index
    lower = -3
    upper = -1
    sliced_start = (
        appended.slice_index(i=[lower, upper], j=[lower, upper], k=[lower, upper])
        if use_slice_index
        else appended[lower:upper, lower:upper, lower:upper]
    )
    assert sliced_start.dimensions == (x_dim + upper, y_dim + upper, z_dim + upper)
    assert sliced_stop == sliced_start


@pytest.mark.parametrize('use_slice_index', [True, False])
@pytest.mark.parametrize('add_offset', [True, False])
def test_imagedata_slice_index_all_none(
    appended_images, appended_images_with_offset, add_offset, use_slice_index
):
    meshes = appended_images_with_offset if add_offset else appended_images
    _, _, appended = meshes

    if use_slice_index:
        match = 'No indices were provided for slicing.'
        with pytest.raises(TypeError, match=match):
            appended.slice_index()
    else:
        sliced = appended[:, :, :]
        assert sliced == appended


def test_slice_index_indexing_range():
    mesh = pv.ImageData(dimensions=(10, 11, 12))
    mesh['data'] = range(mesh.n_points)
    index = np.array((5, 6, 7))
    offset = (1, 2, 3)
    mesh.offset = offset

    sliced_dimensions = mesh.slice_index(*index, index_mode='dimensions')
    sliced_extent = mesh.slice_index(*(index + offset), index_mode='extent')
    assert sliced_dimensions == sliced_extent


@pytest.mark.parametrize('offset', [(2, 2, 2), (10, 10, 10), (-2, -3, -4)])
def test_slice_index_extent_mode_with_offset(offset):
    mesh = pv.ImageData(dimensions=(5, 5, 5), offset=offset)
    mesh['data'] = np.arange(mesh.n_points)
    k_idx = offset[2] + 2

    # Omitted axes and open slices must preserve the full offset extent
    sliced = mesh.slice_index(k=k_idx, index_mode='extent')
    expected = mesh.slice_index(k=2, index_mode='dimensions')
    assert sliced == expected
    assert sliced.dimensions == (5, 5, 1)
    assert sliced.extent == (
        offset[0],
        offset[0] + 4,
        offset[1],
        offset[1] + 4,
        k_idx,
        k_idx,
    )

    sliced_open = mesh.slice_index(
        i=slice(None), j=[None, None], k=[offset[2] + 1, offset[2] + 4], index_mode='extent'
    )
    assert sliced_open == mesh.slice_index(k=[1, 4], index_mode='dimensions')


def test_slice_index_extent_mode_negative_extent_and_bounds():
    mesh = pv.ImageData(dimensions=(4, 4, 4))
    mesh['data'] = np.arange(mesh.n_points)
    padded = mesh.pad_image(pad_size=2)  # extent (-2, 5, -2, 5, -2, 5)

    # Negative literal integer and ranges in extent mode
    assert padded.slice_index(k=-1, index_mode='extent') == padded.slice_index(
        k=1, index_mode='dimensions'
    )
    assert padded.slice_index(k=[-2, 1], index_mode='extent') == padded.slice_index(
        k=[0, 3], index_mode='dimensions'
    )
    assert padded.slice_index(k=slice(None, 0), index_mode='extent') == padded.slice_index(
        k=slice(None, 2), index_mode='dimensions'
    )

    # Out-of-bounds single integer raises IndexError (values in [offset - dims, offset) warn)
    with pytest.warns(pv.PyVistaDeprecationWarning, match="index_mode='extent'"):
        assert padded.slice_index(k=-3, index_mode='extent') == padded.slice_index(
            k=5, index_mode='extent'
        )
    with pytest.warns(pv.PyVistaDeprecationWarning, match="index_mode='extent'"):
        assert padded.slice_index(k=[-3, 6], index_mode='extent') == padded.slice_index(
            k=[5, 6], index_mode='extent'
        )
    with pytest.warns(pv.PyVistaDeprecationWarning, match="index_mode='extent'"):
        assert padded.slice_index(k=[0, -1], index_mode='extent') == padded.slice_index(
            k=[0, 6], index_mode='extent'
        )
    with pytest.warns(pv.PyVistaDeprecationWarning, match="index_mode='extent'"):
        assert padded.slice_index(
            k=[-8, -2], index_mode='extent', strict_index=True
        ) == padded.slice_index(k=[0, 6], index_mode='extent')
    with pytest.warns(pv.PyVistaDeprecationWarning, match="index_mode='extent'"):
        assert padded.slice_index(k=[-10, -1], index_mode='extent') == padded
    with pytest.warns(pv.PyVistaDeprecationWarning, match="index_mode='extent'"):
        assert padded.slice_index(k=slice(None, -1), index_mode='extent') == padded.slice_index(
            k=[0, 6], index_mode='extent'
        )
    with pytest.warns(pv.PyVistaDeprecationWarning, match="index_mode='extent'"):
        assert padded.slice_index(k=[None, -1], index_mode='extent') == padded.slice_index(
            k=[0, 6], index_mode='extent'
        )
    with pytest.warns(pv.PyVistaDeprecationWarning, match="index_mode='extent'"):
        assert padded.slice_index(k=slice(None, -2), index_mode='extent') == padded.slice_index(
            k=[0, 6], index_mode='extent'
        )
    neg_only = pv.ImageData(dimensions=(5, 5, 5), offset=(0, 0, -10))
    neg_only['data'] = np.arange(neg_only.n_points)
    assert neg_only.slice_index(k=slice(None, -7), index_mode='extent') == neg_only.slice_index(
        k=[0, 3], index_mode='dimensions'
    )
    assert neg_only.slice_index(k=[None, -7], index_mode='extent') == neg_only.slice_index(
        k=[0, 3], index_mode='dimensions'
    )
    with pytest.warns(pv.PyVistaDeprecationWarning, match="index_mode='extent'"):
        assert neg_only.slice_index(
            k=slice(-12, None), index_mode='extent', strict_index=True
        ) == neg_only.slice_index(k=[-7, -5], index_mode='extent')
    with pytest.warns(pv.PyVistaDeprecationWarning, match="index_mode='extent'"):
        assert neg_only.slice_index(k=[None, -12], index_mode='extent') == neg_only.slice_index(
            k=[-10, -7], index_mode='extent'
        )
    pos_small = pv.ImageData(dimensions=(5, 5, 5), offset=(0, 0, 2))
    pos_small['data'] = np.arange(pos_small.n_points)
    with pytest.warns(pv.PyVistaDeprecationWarning, match="index_mode='extent'"):
        assert pos_small.slice_index(k=slice(-1, None), index_mode='extent') == (
            pos_small.slice_index(k=4, index_mode='extent')
        )
    with pytest.warns(pv.PyVistaDeprecationWarning, match="index_mode='extent'"):
        assert pos_small.slice_index(
            k=[None, -1], index_mode='extent', strict_index=True
        ) == pos_small.slice_index(k=[2, 4], index_mode='extent')
    assert pos_small.slice_index(k=np.array([None, 3])) == pos_small.slice_index(k=[None, 3])
    wide = pv.ImageData(dimensions=(256, 2, 2), offset=(50, 0, 0))
    assert wide.slice_index(i=[np.int8(100), None]).dimensions == (156, 2, 2)
    assert wide.slice_index(i=[None, np.int8(-1)]).dimensions == (255, 2, 2)
    with pytest.raises(IndexError, match=r'does not intersect the input\'s extent'):
        padded.slice_index(k=[-2, -2], index_mode='extent')
    with pytest.raises(IndexError, match=r'does not intersect the input\'s extent'):
        padded.slice_index(k=[-1, -2], index_mode='extent')
    with pytest.raises(IndexError, match=r'does not intersect the input\'s extent'):
        padded.slice_index(k=[-1, -3], index_mode='extent')
    with pytest.raises(IndexError, match=r'outside the input\'s extent'):
        padded.slice_index(k=[-1, -3], index_mode='extent', strict_index=True)

    if _is_deprecation_due((0, 53)):  # pragma: no cover
        msg = "Convert negative `index_mode='extent'` wrapping deprecation warning into an error."
        raise RuntimeError(msg)
    if _is_deprecation_due((0, 54)):  # pragma: no cover
        msg = "Remove deprecated negative `index_mode='extent'` wrapping."
        raise RuntimeError(msg)
    with pytest.raises(IndexError, match=r'\[-2, 5\]'):
        padded.slice_index(k=-11, index_mode='extent')
    with pytest.raises(IndexError, match=r'\[-2, 5\]'):
        padded.slice_index(k=6, index_mode='extent')

    # Positive-offset out-of-bounds integer and disjoint range raise IndexError
    shifted = pv.ImageData(dimensions=(5, 5, 5), offset=(10, 10, 10))
    with pytest.raises(IndexError, match=r'\[10, 14\]'):
        shifted.slice_index(k=0, index_mode='extent')
    with pytest.raises(IndexError, match=r'outside the input\'s extent'):
        shifted.slice_index(i=[9, 15], index_mode='extent', strict_index=True)
    with pytest.raises(IndexError, match=r'does not intersect the input\'s extent'):
        shifted.slice_index(k=[-3, -1], index_mode='extent')
    with pytest.raises(IndexError, match=r'outside the input\'s extent'):
        shifted.slice_index(k=[10, -1], index_mode='extent', strict_index=True)
    assert shifted.slice_index(i=[10, 15], index_mode='extent', strict_index=True) == shifted

    # Previously valid negative indexing on 0 <= offset < dims axes is deprecated, not broken
    zero = pv.ImageData(dimensions=(5, 5, 5))
    zero['data'] = np.arange(zero.n_points)
    with pytest.warns(pv.PyVistaDeprecationWarning, match="index_mode='extent'"):
        assert zero.slice_index(k=-1, index_mode='extent') == zero.slice_index(k=-1)
    with pytest.warns(pv.PyVistaDeprecationWarning, match="index_mode='extent'"):
        assert zero.slice_index(k=[-1, None], index_mode='extent') == zero.slice_index(
            k=[-1, None]
        )
    small_offset = pv.ImageData(dimensions=(5, 5, 5), offset=(2, 0, 1))
    small_offset['data'] = np.arange(small_offset.n_points)
    with pytest.warns(pv.PyVistaDeprecationWarning, match="index_mode='extent'"):
        assert small_offset.slice_index(k=-1, index_mode='extent') == small_offset.slice_index(
            k=4, index_mode='extent'
        )
    with pytest.warns(pv.PyVistaDeprecationWarning, match="index_mode='extent'"):
        assert small_offset.slice_index(
            k=[-3, 5], index_mode='extent'
        ) == small_offset.slice_index(k=[2, 5], index_mode='extent')
    with pytest.raises(IndexError, match=r'\[2, 6\]'):
        small_offset.slice_index(i=0, index_mode='extent')

    # Empty in-bounds and out-of-bounds ranges raise IndexError instead of crashing VTK
    with pytest.raises(IndexError, match=r'does not intersect the input\'s extent'):
        zero.slice_index(k=[6, 8], index_mode='extent')
    with pytest.raises(IndexError, match=r'does not intersect the input\'s extent'):
        _ = zero[2:2, :, :]
    with pytest.raises(IndexError, match=r'does not intersect the input\'s extent'):
        _ = zero[3:1, :, :]
    with pytest.raises(IndexError, match=r'does not intersect the input\'s extent'):
        zero.slice_index(k=[2, 2])


def test_imagedata_getitem_raises(uniform):
    match = 'Exactly 3 slices must be specified, one for each IJK-coordinate axis.'
    with pytest.raises(IndexError, match=re.escape(match)):
        uniform[0]

    with pytest.raises(IndexError, match=re.escape(match)):
        uniform[:]

    match = (
        "index must be an instance of any type (<class 'int'>, <class 'tuple'>, "
        "<class 'list'>, <class 'slice'>). Got <class 'dict'> instead."
    )
    with pytest.raises(TypeError, match=re.escape(match)):
        uniform[{}, str, set()]

    match = 'Only contiguous slices with step=1 are supported.'
    with pytest.raises(ValueError, match=re.escape(match)):
        uniform[2::2, 0, 0]

    match = (
        'index 10 is out of bounds for axis 0 with size 10.\n'
        'Valid range of valid index values (inclusive) is [-10, 9].'
    )
    with pytest.raises(IndexError, match=re.escape(match)):
        uniform[uniform.dimensions[0], 0, 0]

    uniform.offset = [1, 1, 1]
    sliced = uniform.slice_index(uniform.dimensions[0], index_mode='extent')
    assert sliced.dimensions == (1, *uniform.dimensions[1:])
    match = (
        'index 11 is out of bounds for axis 0 with size 10.\n'
        'Valid range of valid index values (inclusive) is [1, 10].'
    )
    with pytest.raises(IndexError, match=re.escape(match)):
        uniform.slice_index(uniform.dimensions[0] + uniform.offset[0], 0, 0, index_mode='extent')


def test_structured_dataset_alias_matches_mixin():
    def subclasses(cls):
        own = [sub for sub in cls.__subclasses__() if sub.__module__.startswith('pyvista.')]
        return {cls.__name__} if not own else set().union(*map(subclasses, own))

    alias = {arg.__forward_arg__ for arg in get_args(_StructuredDataSet)}
    assert alias == subclasses(_StructuredDataMixin)


@pytest.mark.parametrize('grid_type', [pv.ImageData, pv.RectilinearGrid])
@pytest.mark.parametrize(
    ('dimensions', 'cell_type'),
    [
        ((2, 3, 4), pv.CellType.HEXAHEDRON),
        ((2, 3, 1), pv.CellType.QUAD),
        ((1, 3, 4), pv.CellType.QUAD),
    ],
)
def test_convert_axis_aligned_cells(grid_type, dimensions, cell_type):
    grid = pv.ImageData(dimensions=dimensions, spacing=(1, 2, 3))
    if grid_type is pv.RectilinearGrid:
        grid = grid.cast_to_rectilinear_grid()
    grid.cell_data['ids'] = np.arange(grid.n_cells)
    converted = grid.convert_axis_aligned_cells()
    assert converted.distinct_cell_types == {cell_type}
    converted.validate_mesh(action='error')
    assert np.array_equal(converted.points, grid.points)
    assert np.array_equal(converted.cell_data['ids'], grid.cell_data['ids'])
    assert np.allclose(converted.cell_centers().points, grid.cell_centers().points)
    cell_size = np.prod([step for step, n in zip((1, 2, 3), dimensions, strict=True) if n > 1])
    size = 'Volume' if cell_type is pv.CellType.HEXAHEDRON else 'Area'
    assert np.allclose(converted.compute_cell_sizes()[size], cell_size)


@pytest.mark.parametrize('dimensions', [(2, 3, 4), (2, 3, 1)])
@pytest.mark.parametrize('mirror', [1, -1])
def test_convert_axis_aligned_cells_off_axis_image(dimensions, mirror):
    image = pv.ImageData(dimensions=dimensions, spacing=(1, 2, 3))
    size = 'volume' if image.dimensionality == 3 else 'area'
    expected = getattr(image, size)
    image.direction_matrix = pv.Transform().rotate_z(30).matrix[:3, :3] @ np.diag([1, mirror, 1])
    converted = image.convert_axis_aligned_cells()
    converted.validate_mesh(action='error')
    assert np.isclose(getattr(converted, size), expected)
    assert np.allclose(converted.points, image.points)
    assert np.allclose(converted.cell_centers().points, image.cell_centers().points)


@pytest.mark.parametrize('grid_type', [pv.ImageData, pv.RectilinearGrid])
@pytest.mark.parametrize('dimensions', [(2, 3, 4), (2, 3, 1)])
def test_convert_axis_aligned_cells_keeps_order_of_mirrored_grid(grid_type, dimensions):
    if grid_type is pv.ImageData:
        grid = pv.ImageData(dimensions=dimensions, spacing=(1, 2, 3))
        grid.direction_matrix = np.diag([-1, 1, 1])
    else:
        grid = pv.RectilinearGrid(*[np.arange(n, dtype=float) for n in dimensions])
        grid.x = grid.x[::-1]
    grid.point_data['point_ids'] = np.arange(grid.n_points)
    grid.cell_data['cell_ids'] = np.arange(grid.n_cells)

    converted = grid.convert_axis_aligned_cells()

    converted.validate_mesh(action='error')
    assert np.allclose(converted.points, grid.points)
    assert np.array_equal(converted['point_ids'], grid['point_ids'])
    assert np.array_equal(converted['cell_ids'], grid['cell_ids'])
    assert np.allclose(converted.cell_centers().points, grid.cell_centers().points)


@pytest.mark.parametrize('reverse', list(itertools.product([False, True], repeat=3)))
def test_convert_axis_aligned_cells_rectilinear_with_flat_first_cell(reverse):
    coords = [np.array([0.0, 0.0, 1.0, 2.0])[::-1] if flip else np.arange(3.0) for flip in reverse]
    grid = pv.RectilinearGrid(*coords)
    converted = grid.convert_axis_aligned_cells()
    assert np.array_equal(converted.points, grid.points)
    assert converted.compute_cell_sizes()['Volume'].min() >= 0
    assert np.isclose(converted.volume, 8.0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('reverse', [True, False])
@pytest.mark.parametrize('n_z', [1, 3])
def test_convert_axis_aligned_cells_rectilinear_keeps_point_precision(dtype, reverse, n_z):
    x = np.arange(3, dtype=dtype)
    grid = pv.RectilinearGrid(x[::-1] if reverse else x, x, x[:n_z])
    converted = grid.convert_axis_aligned_cells()
    assert converted.points.dtype == dtype
    assert np.array_equal(converted.points, grid.points)


_FLAT_DIRECTIONS = {
    'plain': np.eye(3),
    'mirrored_in_plane': np.diag([-1.0, 1.0, 1.0]),
    'mirrored_through_plane': np.diag([1.0, 1.0, -1.0]),
    'turned_over': np.diag([1.0, -1.0, -1.0]),
    'quarter_turn': pv.Transform().rotate_z(90).matrix[:3, :3],
    'off_axis': pv.Transform().rotate_vector((1, 2, 3), 40).matrix[:3, :3],
    'mirrored_off_axis': pv.Transform().rotate_vector((1, 2, 3), 40).matrix[:3, :3]
    @ np.diag([1.0, -1.0, 1.0]),
}


def _first_cell_normal(mesh):
    """Return the normal of the first cell of a flat mesh."""
    surface = mesh.extract_surface(algorithm=None)
    return surface.compute_normals(point_normals=False, auto_orient_normals=False)['Normals'][0]


@pytest.mark.parametrize('direction', list(_FLAT_DIRECTIONS))
@pytest.mark.parametrize('dimensions', [(3, 4, 1), (3, 1, 4), (1, 3, 4)])
def test_convert_axis_aligned_cells_flat_image_faces_its_third_axis(dimensions, direction):
    image = pv.ImageData(dimensions=dimensions)
    plain_normal = _first_cell_normal(image.convert_axis_aligned_cells())
    image.direction_matrix = _FLAT_DIRECTIONS[direction]

    quads = image.convert_axis_aligned_cells()
    assert quads.distinct_cell_types == {pv.CellType.QUAD}
    assert np.array_equal(quads.points, image.points)
    expected = image.direction_matrix @ plain_normal
    assert np.allclose(_first_cell_normal(quads), expected, atol=1e-6)


@pytest.mark.parametrize('reverse', list(itertools.product([False, True], repeat=2)))
def test_convert_axis_aligned_cells_flat_rectilinear_faces_its_third_axis(reverse):
    x, y = (np.arange(4.0)[::-1] if flip else np.arange(4.0) for flip in reverse)
    grid = pv.RectilinearGrid(x, y, [0.0])
    quads = grid.convert_axis_aligned_cells()
    assert np.array_equal(quads.points, grid.points)
    assert np.allclose(_first_cell_normal(quads), (0.0, 0.0, 1.0))


@pytest.mark.parametrize('grid_type', [pv.ImageData, pv.RectilinearGrid])
def test_convert_axis_aligned_cells_inplace_raises(grid_type):
    match = f'Cannot use inplace=True for {grid_type.__name__} input.'
    with pytest.raises(TypeError, match=match):
        grid_type().convert_axis_aligned_cells(inplace=True)
