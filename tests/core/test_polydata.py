from __future__ import annotations

import math
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
import pytest
import trimesh

import pyvista as pv
from pyvista import examples
from pyvista.core._vtk_utilities import _SUPPORTS_FIXED_SIZE_STORAGE
from pyvista.core.errors import CellSizeError
from pyvista.core.errors import NotAllTrianglesError
from pyvista.core.errors import PyVistaFutureWarning
from pyvista.core.utilities.reader import _CLASS_READERS
from tests.core.test_dataobject_filters import invalid_random_polydata  # noqa: F401

radius = 0.5


@pytest.fixture
def sphere():
    # this shadows the main sphere fixture from conftest!
    return pv.Sphere(radius=radius, theta_resolution=10, phi_resolution=10)


@pytest.fixture
def sphere_shifted():
    return pv.Sphere(center=[0.5, 0.5, 0.5], theta_resolution=10, phi_resolution=10)


@pytest.fixture
def sphere_dense():
    return pv.Sphere(radius=radius, theta_resolution=100, phi_resolution=100)


@pytest.fixture
def cube_dense():
    return pv.Cube()


test_path = str(Path(__file__).resolve().parent)


def is_binary(filename):
    """Return ``True`` when a file is binary."""
    textchars = bytearray({7, 8, 9, 10, 12, 13, 27} | set(range(0x20, 0x100)) - {0x7F})
    with Path(filename).open('rb') as f:
        data = f.read(1024)
    return bool(data.translate(None, textchars))


def test_init():
    mesh = pv.PolyData()
    assert not mesh.n_points
    assert not mesh.n_cells


def test_init_from_pdata(sphere):
    mesh = pv.PolyData(sphere, deep=True)
    assert mesh.n_points
    assert mesh.n_cells
    mesh.points[0] += 1
    assert not np.allclose(sphere.points[0], mesh.points[0])


@pytest.mark.parametrize('faces_is_cell_array', [False, True])
def test_init_from_arrays(faces_is_cell_array):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, -1]])

    # mesh faces
    faces = np.hstack([[4, 0, 1, 2, 3], [3, 0, 1, 4], [3, 1, 2, 4]]).astype(np.int8)

    mesh = pv.PolyData(vertices, pv.CellArray(faces) if faces_is_cell_array else faces)
    assert mesh.n_points == 5
    assert mesh.n_cells == 3

    mesh = pv.PolyData(vertices, pv.CellArray(faces) if faces_is_cell_array else faces, deep=True)
    vertices[0] += 1
    assert not np.allclose(vertices[0], mesh.points[0])

    # ensure that polydata raises a warning when inputting non-float dtype
    with pytest.warns(Warning, match=r'Points is not a float type\. This can cause issues'):
        mesh = pv.PolyData(vertices.astype(np.int32), faces)

    # array must be immutable
    with pytest.raises(ValueError):  # noqa: PT011
        mesh.faces[0] += 1

    # attribute is mutable
    faces = [4, 0, 1, 2, 3]
    mesh.faces = pv.CellArray(faces) if faces_is_cell_array else faces
    assert np.allclose(faces, mesh.faces)


@pytest.mark.parametrize('faces_is_cell_array', [False, True])
def test_init_from_arrays_with_vert(faces_is_cell_array):
    vertices = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0.5, 0.5, -1],
            [0, 1.5, 1.5],
        ]
    )

    # mesh faces
    faces = np.hstack(
        [
            [4, 0, 1, 2, 3],
            [3, 0, 1, 4],
            [3, 1, 2, 4],
            [1, 5],
        ],  # [quad, triangle, triangle, vertex]
    ).astype(np.int8)
    if faces_is_cell_array:
        faces = pv.CellArray(faces)

    mesh = pv.PolyData(vertices, faces)
    assert mesh.n_points == 6
    assert mesh.n_cells == 4


@pytest.mark.parametrize('faces_is_cell_array', [False, True])
def test_init_from_arrays_triangular(faces_is_cell_array):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, -1]])

    # mesh faces
    faces = np.vstack([[3, 0, 1, 2], [3, 0, 1, 4], [3, 1, 2, 4]])
    if faces_is_cell_array:
        faces = pv.CellArray(faces)

    mesh = pv.PolyData(vertices, faces)
    assert mesh.n_points == 5
    assert mesh.n_cells == 3

    mesh = pv.PolyData(vertices, faces, deep=True)
    assert mesh.n_points == 5
    assert mesh.n_cells == 3


def test_init_as_points():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, -1]])

    mesh = pv.PolyData(vertices)
    assert mesh.n_points == vertices.shape[0]
    assert mesh.n_cells == vertices.shape[0]
    assert len(mesh.verts) == vertices.shape[0] * 2

    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    cells = np.array([1, 0, 1, 1, 1, 2], np.int16)
    to_check = pv.PolyData._make_vertex_cells(len(vertices)).cells
    assert np.allclose(to_check, cells)

    # from list
    mesh.verts = [[1, 0], [1, 1], [1, 2]]
    to_check = pv.PolyData._make_vertex_cells(len(vertices)).cells
    assert np.allclose(to_check, cells)

    mesh = pv.PolyData()
    mesh.points = vertices
    mesh.verts = cells
    assert mesh.n_points == vertices.shape[0]
    assert mesh.n_cells == vertices.shape[0]
    assert np.allclose(mesh.verts, cells)


def test_init_as_points_from_list():
    points = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    mesh = pv.PolyData(points)
    assert np.allclose(mesh.points, points)


def test_init_as_points_uses_fixed_size_storage():
    mesh = pv.PolyData(np.zeros((3, 3)))
    if _SUPPORTS_FIXED_SIZE_STORAGE:
        assert mesh.GetVerts().IsStorageFixedSize()


def test_invalid_init():
    with pytest.raises(ValueError):  # noqa: PT011
        pv.PolyData(np.array([1.0]))

    with pytest.raises(TypeError):
        pv.PolyData([1.0, 2.0, 3.0], 'woa')

    with pytest.raises(ValueError):  # noqa: PT011
        pv.PolyData('woa', 'woa')

    poly = pv.PolyData()
    with pytest.raises(ValueError):  # noqa: PT011
        pv.PolyData(poly, 'woa')

    with pytest.raises(TypeError):
        pv.PolyData({'woa'})


def test_invalid_file():
    with pytest.raises(FileNotFoundError):
        pv.PolyData('file.bad')

    filename = str(Path(test_path) / 'test_polydata.py')
    with pytest.raises(IOError):  # noqa: PT011
        pv.PolyData(filename)


@pytest.mark.parametrize(
    ('arr', 'value', 'expected'),
    [
        ('faces', [3, 1, 2, 3, 3, 0, 1], 8),
        ('strips', np.array([5, 4, 3, 2, 0]), 6),
        ('lines', [4, 0, 1, 2, 2, 3, 4], 9),
        ('verts', [1, 0, 1], 4),
        ('faces', [[3, 0, 1], [3, 2, 1], [4, 0, 1]], 10),
        ('faces', [[2, 0, 1], [2, 2, 1], [1, 0, 1]], 10),
    ],
)
def test_invalid_connectivity_arrays(arr: str, value: list | np.ndarray, expected: int):
    generator = np.random.default_rng(seed=None)
    points = generator.random((10, 3))
    mesh = pv.PolyData(points)

    # np.ravel()
    match = re.escape(
        f'Cell array size is invalid. Size ({len(np.ravel(value))}) does not match expected size ({expected}).'  # noqa: E501
    )
    with pytest.raises(CellSizeError, match=match):
        setattr(mesh, arr, value)

    with pytest.raises(CellSizeError, match=f'`{arr}` cell array size is invalid'):
        _ = pv.PolyData(points, **{arr: value})


@pytest.mark.parametrize('arr', ['faces', 'strips', 'lines', 'verts'])
@pytest.mark.parametrize('value', [[-1, 2, 0], [0, -1, 3], [-2, 2, 0]])
def test_invalid_connectivity_arrays_negative_size(arr: str, value: list[int]):
    generator = np.random.default_rng(seed=None)
    points = generator.random((10, 3))
    mesh = pv.PolyData(points)

    match = re.escape('Cell array size is invalid. A cell has a negative number of points.')
    with pytest.raises(CellSizeError, match=match):
        setattr(mesh, arr, value)

    with pytest.raises(CellSizeError, match=f'`{arr}` cell array size is invalid'):
        _ = pv.PolyData(points, **{arr: value})


@pytest.mark.parametrize('lines_is_cell_array', [False, True])
def test_lines_on_init(lines_is_cell_array):
    points = np.random.default_rng().random((5, 3))
    lines = [2, 0, 1, 3, 2, 3, 4]
    pd = pv.PolyData(points, lines=pv.CellArray(lines) if lines_is_cell_array else lines)
    assert not pd.faces.size
    assert np.array_equal(pd.lines, lines)
    assert np.array_equal(pd.points, points)


def _assert_verts_equal(
    mesh: pv.PolyData,
    verts: list[int],
    n_verts: int,
    cell_types: dict[int, pv.CellType],
):
    assert np.array_equal(mesh.verts, verts)
    assert mesh.n_verts == n_verts
    for i, expected_typ in cell_types.items():
        assert mesh.get_cell(i).type == expected_typ


@pytest.mark.parametrize('verts_is_cell_array', [False, True])
def test_verts(verts_is_cell_array):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, -1]])
    verts = [1, 0, 1, 1, 1, 2, 1, 3, 1, 4]

    if not verts_is_cell_array:
        mesh = pv.PolyData(vertices)
        _assert_verts_equal(mesh, verts, n_verts=5, cell_types={0: pv.CellType.VERTEX})

    mesh = pv.PolyData(vertices, verts=pv.CellArray(verts) if verts_is_cell_array else verts)
    _assert_verts_equal(mesh, verts, n_verts=5, cell_types={0: pv.CellType.VERTEX})

    verts = [1, 0]
    mesh = pv.PolyData(vertices, verts=pv.CellArray(verts) if verts_is_cell_array else verts)
    _assert_verts_equal(mesh, verts, n_verts=1, cell_types={0: pv.CellType.VERTEX})

    verts = [2, 0, 1, 1, 2]
    mesh = pv.PolyData(vertices, verts=pv.CellArray(verts) if verts_is_cell_array else verts)
    _assert_verts_equal(
        mesh,
        verts,
        n_verts=2,
        cell_types={0: pv.CellType.POLY_VERTEX, 1: pv.CellType.VERTEX},
    )


@pytest.mark.parametrize('verts', [([1, 0]), (pv.CellArray([1, 0]))])
@pytest.mark.parametrize('lines', [([2, 1, 2]), (pv.CellArray([2, 1, 2]))])
@pytest.mark.parametrize('faces', [([3, 3, 4, 5]), (pv.CellArray([3, 3, 4, 5]))])
@pytest.mark.parametrize('strips', [([4, 6, 7, 8, 9]), (pv.CellArray([4, 6, 7, 8, 9]))])
def test_mixed_cell_polydata(verts, lines, faces, strips):
    points = np.zeros((10, 3))
    points[:, 0] = np.linspace(0, 9, 10)
    a = pv.PolyData(points, verts=verts, lines=lines, faces=faces, strips=strips)
    assert np.array_equal(a.verts, [1, 0])
    assert np.array_equal(a.lines, [2, 1, 2])
    assert np.array_equal(a.faces, [3, 3, 4, 5])
    assert np.array_equal(a.strips, [4, 6, 7, 8, 9])


def test_polydata_repr_str():
    pd = pv.PolyData()
    assert repr(pd) == str(pd)
    assert 'N Cells' in str(pd)
    assert 'N Points' in str(pd)
    assert 'X Bounds' in str(pd)
    assert 'N Arrays' in str(pd)


def test_geodesic(sphere):
    start, end = 0, sphere.n_points - 1
    geodesic = sphere.geodesic(start, end)
    assert isinstance(geodesic, pv.PolyData)
    assert 'vtkOriginalPointIds' in geodesic.array_names
    ids = geodesic.point_data['vtkOriginalPointIds']
    assert np.allclose(geodesic.points, sphere.points[ids])

    # check keep_order
    geodesic_legacy = sphere.geodesic(start, end, keep_order=False)
    assert geodesic_legacy['vtkOriginalPointIds'][0] == end
    geodesic_ordered = sphere.geodesic(start, end, keep_order=True)
    assert geodesic_ordered['vtkOriginalPointIds'][0] == start

    # finally, inplace
    geodesic_inplace = sphere.geodesic(start, end, inplace=True)
    assert geodesic_inplace is sphere
    assert np.allclose(geodesic.points, sphere.points)


def test_geodesic_fail(sphere, plane):
    with pytest.raises(IndexError):
        sphere.geodesic(-1, -1)
    with pytest.raises(IndexError):
        sphere.geodesic(sphere.n_points, 0)

    with pytest.raises(NotAllTrianglesError):
        plane.geodesic(0, 10)


def test_geodesic_distance(sphere):
    distance = sphere.geodesic_distance(0, sphere.n_points - 1)
    assert isinstance(distance, float)

    # Use scalar weights
    distance_use_scalar_weights = sphere.geodesic_distance(
        0,
        sphere.n_points - 1,
        use_scalar_weights=True,
    )
    assert isinstance(distance_use_scalar_weights, float)


def test_ray_trace(sphere):
    points, ind = sphere.ray_trace([0, 0, 0], [1, 1, 1])
    assert np.any(points)
    assert np.any(ind)


def test_ray_trace_origin():
    # https://github.com/pyvista/pyvista/issues/5372
    plane = pv.Plane(i_resolution=1, j_resolution=1)
    _pts, cells = plane.ray_trace([0, 0, 1], [0, 0, -1])
    assert len(cells) == 1
    assert cells[0] == 0


def test_vtk_obb_tree_raises():
    poly = pv.PolyData()
    match = 'Building vtkOBBTree requires a dataset with points and cells.'
    match_warn = (
        'The obbTree property is deprecated. This property is primarily for internal use only,'
        '\nand the vtkOBBTree locator does not reliably find intersections in some cases.'
    )
    with pytest.warns(pv.PyVistaDeprecationWarning, match=match_warn):
        with pytest.raises(ValueError, match=match):
            _ = poly.obbTree

    poly = pv.PolyData()
    poly.points = [[0.0, 0.0, 0.0]]
    assert poly.n_points == 1
    assert poly.n_cells == 0
    with pytest.warns(pv.PyVistaDeprecationWarning, match=match_warn):
        with pytest.raises(ValueError, match=match):
            _ = poly.obbTree

    poly = pv.PolyData()
    poly.faces = [3, 0, 0, 0]
    assert poly.n_points == 0
    assert poly.n_cells == 1
    with pytest.warns(pv.PyVistaDeprecationWarning, match=match_warn):
        with pytest.raises(ValueError, match=match):
            _ = poly.obbTree


def test_polydata_subclass_del():
    class PolyDataDerived(pv.PolyData):
        pass

    poly = PolyDataDerived()
    del poly


@pytest.mark.skip_python((3, 15), reason='no embreex wheel')
def test_multi_ray_trace(sphere):
    origins = [[1, 0, 1], [0.5, 0, 1], [0.25, 0, 1], [0, 0, 5]]
    directions = [[0, 0, -1]] * 4
    points, ind_r, ind_t = sphere.multi_ray_trace(origins, directions)
    assert np.any(points)
    assert np.any(ind_r)
    assert np.any(ind_t)

    # patch embree to test retry
    with patch.object(
        trimesh.ray.ray_pyembree.RayMeshIntersector,
        'intersects_location',
        return_value=[np.array([])] * 3,
    ):
        points, ind_r, ind_t = sphere.multi_ray_trace(origins, directions, retry=True)
        known_points = np.array(
            [[0.25, 0, 0.42424145], [0.25, 0, -0.42424145], [0, 0, 0.5], [0, 0, -0.5]],
        )
        known_ind_r = np.array([2, 2, 3, 3])
        np.testing.assert_allclose(points, known_points)
        np.testing.assert_allclose(ind_r, known_ind_r)
        assert len(ind_t) == 4

    # check non-triangulated
    mesh = pv.Cylinder()
    with pytest.raises(NotAllTrianglesError):
        mesh.multi_ray_trace(origins, directions)


def test_edge_mask(sphere):
    _ = sphere.edge_mask(10, progress_bar=True)


@pytest.mark.parametrize('dtype', [float, bool])
def test_edge_mask_does_not_modify_input(cube, dtype):
    mesh = cube.triangulate().subdivide(1)
    mesh.clear_data()
    mesh.point_data['point_ind'] = np.ones(mesh.n_points, dtype=dtype)
    mesh.set_active_scalars(None)
    expected = mesh.copy()

    mask = mesh.edge_mask(45)
    assert mesh == expected
    assert mesh.point_data['point_ind'].dtype == dtype
    assert mesh.active_scalars_name is None
    assert mask.sum() == 20


def test_boolean_union_intersection(sphere, sphere_shifted):
    union = sphere.boolean_union(sphere_shifted, progress_bar=True)
    intersection = sphere.boolean_intersection(sphere_shifted, progress_bar=True)

    # union is volume of sphere + sphere_shifted minus the part intersecting
    expected_volume = sphere.volume + sphere_shifted.volume - intersection.volume
    assert np.isclose(union.volume, expected_volume, atol=1e-3)

    # intersection volume is the volume of both isolated meshes minus the union
    expected_volume = sphere.volume + sphere_shifted.volume - union.volume
    assert np.isclose(intersection.volume, expected_volume, atol=1e-3)


def test_bitwise_and_or(sphere, sphere_shifted):
    union = sphere | sphere_shifted
    intersection = sphere & sphere_shifted

    # union is volume of sphere + sphere_shifted minus the part intersecting
    expected_volume = sphere.volume + sphere_shifted.volume - intersection.volume
    assert np.isclose(union.volume, expected_volume, atol=1e-3)

    # intersection volume is the volume of both isolated meshes minus the union
    expected_volume = sphere.volume + sphere_shifted.volume - union.volume
    assert np.isclose(intersection.volume, expected_volume, atol=1e-3)


def test_boolean_difference(sphere, sphere_shifted):
    difference = sphere.boolean_difference(sphere_shifted, progress_bar=True)
    intersection = sphere.boolean_intersection(sphere_shifted, progress_bar=True)

    expected_volume = sphere.volume - intersection.volume
    assert np.isclose(difference.volume, expected_volume, atol=1e-3)


def test_boolean_difference_fail(plane, sphere):
    with pytest.raises(NotAllTrianglesError):
        plane - sphere


def test_subtract(sphere, sphere_shifted):
    sub_mesh = sphere - sphere_shifted
    assert sub_mesh.n_points == sphere.boolean_difference(sphere_shifted).n_points


def test_isubtract(sphere, sphere_shifted):
    sub_mesh = sphere.copy()
    alias = sub_mesh
    sub_mesh -= sphere_shifted
    assert sub_mesh.n_points == sphere.boolean_difference(sphere_shifted).n_points
    assert sub_mesh is alias


def test_append(
    sphere: pv.PolyData,
    sphere_shifted: pv.PolyData,
    sphere_dense: pv.PolyData,
):
    # 1/ Single argument
    merged = sphere.append_polydata(sphere_shifted)
    assert merged.n_points == (sphere.n_points + sphere_shifted.n_points)
    assert isinstance(merged, pv.PolyData)
    # test point order is kept
    np.testing.assert_array_equal(merged.points[: sphere.n_points], sphere.points)
    np.testing.assert_array_equal(merged.points[sphere.n_points :], sphere_shifted.points)

    # 2/ Multiple arguments
    merged = sphere.append_polydata(sphere_shifted, sphere_dense)
    assert merged.n_points == (sphere.n_points + sphere_shifted.n_points + sphere_dense.n_points)
    assert isinstance(merged, pv.PolyData)
    # test point order is kept
    np.testing.assert_array_equal(merged.points[: sphere.n_points], sphere.points)
    mid = sphere.n_points + sphere_shifted.n_points
    np.testing.assert_array_equal(merged.points[sphere.n_points : mid], sphere_shifted.points)
    np.testing.assert_array_equal(merged.points[mid:], sphere_dense.points)

    # 3/ test in-place merge
    mesh = sphere.copy()
    merged = mesh.append_polydata(sphere_shifted, inplace=True)
    assert merged is mesh


def test_append_raises(sphere: pv.PolyData):
    with pytest.raises(TypeError, match='All meshes need to be of PolyData type'):
        sphere.append_polydata(sphere.cast_to_unstructured_grid())


def test_merge(sphere, sphere_shifted, hexbeam):
    merged = sphere.merge(hexbeam, merge_points=False, progress_bar=True)
    assert merged.n_points == (sphere.n_points + hexbeam.n_points)
    assert isinstance(merged, pv.UnstructuredGrid)
    assert merged.active_scalars_name is None

    # list with unstructuredgrid case
    merged = sphere.merge([hexbeam, hexbeam], merge_points=False, progress_bar=True)
    assert merged.n_points == (sphere.n_points + hexbeam.n_points * 2)
    assert isinstance(merged, pv.UnstructuredGrid)
    assert merged.active_scalars_name is None

    # with polydata
    merged = sphere.merge(sphere_shifted, progress_bar=True)
    assert isinstance(merged, pv.PolyData)
    assert merged.n_points == sphere.n_points + sphere_shifted.n_points
    assert merged.active_scalars_name is None

    # with polydata list (no merge)
    merged = sphere.merge([sphere_shifted, sphere_shifted], merge_points=False, progress_bar=True)
    assert isinstance(merged, pv.PolyData)
    assert merged.n_points == sphere.n_points + sphere_shifted.n_points * 2
    assert merged.active_scalars_name is None

    # with polydata list (merge)
    merged = sphere.merge([sphere_shifted, sphere_shifted], progress_bar=True)
    assert isinstance(merged, pv.PolyData)
    assert merged.n_points == sphere.n_points + sphere_shifted.n_points
    assert merged.active_scalars_name is None

    # test in-place merge
    mesh = sphere.copy()
    merged = mesh.merge(sphere_shifted, inplace=True)
    assert merged is mesh
    assert merged.active_scalars_name is None

    # test merge with lines
    arc_1 = pv.CircularArc(
        pointa=[0, 0, 0], pointb=[10, 10, 0], center=[10, 0, 0], negative=False, resolution=3
    )
    arc_2 = pv.CircularArc(
        pointa=[10, 10, 0], pointb=[20, 0, 0], center=[10, 0, 0], negative=False, resolution=3
    )
    merged = arc_1 + arc_2
    assert merged.n_lines == 2
    assert merged.active_scalars_name == 'Distance'

    # test merge with lines as iterable
    merged = arc_1.merge((arc_2, arc_2))
    assert merged.n_lines == 3
    assert merged.active_scalars_name == 'Distance'


@pytest.mark.parametrize('input_', [examples.load_hexbeam(), pv.Sphere()])
def test_merge_active_scalars(input_):
    mesh1 = input_.copy()
    mesh1['foo'] = np.arange(mesh1.n_points)
    mesh2 = mesh1.copy()

    a = mesh1.copy()
    b = mesh2.copy()
    a.active_scalars_name = None
    b.active_scalars_name = None
    merged = a.merge(b)
    assert merged.active_scalars_name is None
    merged = b.merge(a)
    assert merged.active_scalars_name is None

    a = mesh1.copy()
    b = mesh2.copy()
    a.active_scalars_name = 'foo'
    b.active_scalars_name = None
    merged = a.merge(b)
    assert merged.active_scalars_name is None
    merged = b.merge(a)
    assert merged.active_scalars_name is None

    a = mesh1.copy()
    b = mesh2.copy()
    a.active_scalars_name = None
    b.active_scalars_name = 'foo'
    merged = a.merge(b)
    assert merged.active_scalars_name is None
    merged = b.merge(a)
    assert merged.active_scalars_name is None

    a = mesh1.copy()
    b = mesh2.copy()
    a.active_scalars_name = 'foo'
    b.active_scalars_name = 'foo'
    merged = a.merge(b)
    assert merged.active_scalars_name == 'foo'
    merged = b.merge(a)
    assert merged.active_scalars_name == 'foo'


_MERGE_PRIORITY_INPUTS = [
    pytest.param(examples.load_hexbeam(), id='hexbeam'),
    pytest.param(pv.Plane(i_resolution=1, j_resolution=1), id='plane'),
]


def _conflicting_scalars(input_):
    """Return a mesh and a copy whose shared active scalars have the opposite sign."""
    mesh = input_.copy()
    data_main = np.arange(mesh.n_points, dtype=float)
    mesh.point_data['present_in_both'] = data_main
    mesh.set_active_scalars('present_in_both')

    other = mesh.copy()
    other.point_data['present_in_both'] = -data_main
    other.set_active_scalars('present_in_both')
    return mesh, other


def _matching_point_data(this, that, scalars_name):
    """Return True if scalars on two meshes only differ by point order."""
    # note: order of points can change after point merging
    return all(
        new_val == this.point_data[scalars_name][j]
        for point, new_val in zip(that.points, that.point_data[scalars_name], strict=True)
        for j in (this.points == point).all(-1).nonzero()
    )


@pytest.mark.parametrize('input_', _MERGE_PRIORITY_INPUTS)
def test_merge_main_has_priority_by_default(input_):
    mesh, other = _conflicting_scalars(input_)
    merged = mesh.merge(other)
    assert _matching_point_data(merged, mesh, 'present_in_both')
    assert merged.active_scalars_name == 'present_in_both'


@pytest.mark.needs_vtk_version(
    less_than=(9, 5, 0), reason='Main always has priority for vtk >= 9.5.'
)
@pytest.mark.parametrize('input_', _MERGE_PRIORITY_INPUTS)
@pytest.mark.parametrize('main_has_priority', [True, False])
def test_merge_main_has_priority(input_, main_has_priority):
    mesh, other = _conflicting_scalars(input_)
    if main_has_priority:
        with pytest.warns(pv.PyVistaDeprecationWarning, match='is deprecated'):
            merged = mesh.merge(other, main_has_priority=main_has_priority)
    else:
        merged = mesh.merge(other, main_has_priority=main_has_priority)
    expected_to_match = mesh if main_has_priority else other
    assert _matching_point_data(merged, expected_to_match, 'present_in_both')
    assert merged.active_scalars_name == 'present_in_both'


@pytest.mark.parametrize(
    'main_has_priority', [True, False, 0, pytest.param(np.False_, id='np_False')]
)
def test_merge_main_has_priority_deprecated(sphere, main_has_priority):
    if main_has_priority:
        match = "The keyword 'main_has_priority' is deprecated"
        with pytest.warns(pv.PyVistaDeprecationWarning, match=match):
            sphere.merge(sphere, main_has_priority=main_has_priority)
    elif pv.vtk_version_info >= (9, 5, 0):
        match = re.escape(f'main_has_priority={main_has_priority!r} is not supported')
        with pytest.raises(ValueError, match=match):
            sphere.merge(sphere, main_has_priority=main_has_priority)
    else:
        # The keyword still selects the winning mesh, so it is not deprecated yet.
        sphere.merge(sphere, main_has_priority=main_has_priority)


@pytest.mark.parametrize('main_has_priority', [True, False])
@pytest.mark.parametrize('mesh', [pv.UnstructuredGrid(), pv.PolyData()])
def test_merge_field_data(mesh, main_has_priority):
    key = 'data'
    data_main = [1, 2, 3]
    data_other = [4, 5, 6]
    mesh.field_data[key] = data_main
    other = mesh.copy()
    other.field_data[key] = data_other

    if main_has_priority:
        match = "The keyword 'main_has_priority' is deprecated"
        with pytest.warns(pv.PyVistaDeprecationWarning, match=match):
            merged = mesh.merge(other, main_has_priority=main_has_priority)
    elif pv.vtk_version_info >= (9, 5, 0):
        match = re.escape(f'main_has_priority={main_has_priority!r} is not supported')
        with pytest.raises(ValueError, match=match):
            mesh.merge(other, main_has_priority=main_has_priority)
        return
    else:
        merged = mesh.merge(other, main_has_priority=main_has_priority)

    actual = merged.field_data[key]
    expected = data_main if main_has_priority else data_other
    assert np.array_equal(actual, expected)


def test_add(sphere, sphere_shifted):
    merged = sphere + sphere_shifted
    assert isinstance(merged, pv.PolyData)
    assert merged.n_points == sphere.n_points + sphere_shifted.n_points
    assert merged.n_faces == sphere.n_faces + sphere_shifted.n_faces


def test_intersection(sphere, sphere_shifted):
    intersection, first, second = sphere.intersection(
        sphere_shifted,
        split_first=True,
        split_second=True,
        progress_bar=True,
    )

    assert intersection.n_points
    assert first.n_points > sphere.n_points
    assert second.n_points > sphere_shifted.n_points

    intersection, first, second = sphere.intersection(
        sphere_shifted,
        split_first=False,
        split_second=False,
        progress_bar=True,
    )
    assert intersection.n_points
    assert first.n_points == sphere.n_points
    assert second.n_points == sphere_shifted.n_points


@pytest.mark.parametrize('curv_type', ['mean', 'gaussian', 'maximum', 'minimum'])
def test_curvature(sphere, curv_type):
    with pv.VtkErrorCatcher() as catcher:
        curv = sphere.curvature(curv_type)
    assert catcher.warning_events == []
    assert np.any(curv)
    assert curv.size == sphere.n_points


def test_invalid_curvature(sphere):
    with pytest.raises(ValueError):  # noqa: PT011
        sphere.curvature('not valid')


def test_volume_empty():
    with pv.VtkErrorCatcher() as catcher:
        assert pv.PolyData().volume == 0.0
    assert catcher.error_events == []


@pytest.mark.parametrize(
    'extension', [ext for ext in pv.PolyData._WRITERS if ext in _CLASS_READERS]
)
def test_save_uppercase_extension(sphere, extension, tmp_path):
    """Each format saves to, and reads from, a name with an uppercase extension."""
    filename = tmp_path / f'tmp{extension.upper()}'
    sphere.save(filename)

    assert filename.name in [path.name for path in tmp_path.iterdir()]
    assert pv.read(filename).bounds == pytest.approx(sphere.bounds, abs=1e-5)


@pytest.mark.parametrize('name', ['tmp.ply', 'tmp.PLY'])
def test_ply_writer_failed_write(sphere, tmp_path, name):
    """VTK reports a failed write the same way in either case."""
    writer = pv.PLYWriter(tmp_path / 'missing' / name, sphere)
    with pv.VtkErrorCatcher() as catcher:
        writer.write()

    assert catcher.error_events
    assert not writer.written_path.exists()


@pytest.mark.parametrize('binary', [True, False])
@pytest.mark.parametrize('extension', pv.core.pointset.PolyData._WRITERS)
def test_save(sphere, extension, binary, tmpdir):
    filename = str(tmpdir.mkdir('tmpdir').join(f'tmp{extension}'))

    if extension in pv.HDFWriter.extensions and not binary:
        with pytest.raises(
            ValueError, match=rf'\{extension} files can only be written in binary format'
        ):
            sphere.save(filename, binary=binary)
        return

    sphere.save(filename, binary=binary)
    if binary:
        if extension == '.vtp':
            with Path(filename).open() as f:
                assert 'binary' in f.read(1000)
        elif extension in ('.geo', '.obj', '.iv'):
            # Binary is not supported
            assert not is_binary(filename)
        else:
            assert is_binary(filename)
    else:
        assert not is_binary(filename)
        with Path(filename).open() as f:
            fst = f.read(100).lower()
            assert (
                'ascii' in fst
                or 'xml' in fst
                or 'solid' in fst
                or 'pgeometry' in fst
                or '# generated' in fst
                or '#inventor' in fst
            )

    if extension not in ('.geo', '.iv'):
        mesh = pv.PolyData(filename)
        assert mesh.faces.shape == sphere.faces.shape
        assert mesh.points.shape == sphere.points.shape


def test_pathlib_read_write(tmpdir, sphere):
    path = Path(str(tmpdir.mkdir('tmpdir').join('tmp.vtk')))
    sphere.save(path)
    assert path.is_file()

    mesh = pv.PolyData(path)
    assert mesh.faces.shape == sphere.faces.shape
    assert mesh.points.shape == sphere.points.shape

    mesh = pv.read(path)
    assert isinstance(mesh, pv.PolyData)
    assert mesh.faces.shape == sphere.faces.shape
    assert mesh.points.shape == sphere.points.shape


def test_invalid_save(sphere):
    with pytest.raises(ValueError):  # noqa: PT011
        sphere.save('file.abc')


def test_triangulate_filter(plane):
    assert not plane.is_all_triangles
    plane.triangulate(inplace=True)
    assert plane.is_all_triangles
    # Make a point cloud and assert false
    assert not pv.PolyData(plane.points).is_all_triangles
    # Extract lines and make sure false
    assert not plane.extract_all_edges().is_all_triangles


@pytest.mark.parametrize('pass_lines', [True, False])
def test_triangulate_filter_pass_lines(sphere: pv.PolyData, plane: pv.PolyData, pass_lines: bool):
    merge: pv.PolyData = plane + (lines := sphere.extract_all_edges())
    tri: pv.PolyData = merge.triangulate(pass_lines=pass_lines, inplace=False)

    assert tri.n_lines == (lines.n_cells if pass_lines else 0)
    assert tri.is_all_triangles if not pass_lines else (not tri.is_all_triangles)


_VERT = {'verts': [1, 6]}
_POLYVERT = {'verts': [2, 7, 8]}
_LINE = {'lines': [2, 4, 5]}
_POLYLINE = {'lines': [3, 4, 5, 6]}
_TRI = {'faces': [3, 0, 1, 2]}
_QUAD = {'faces': [4, 0, 1, 2, 3]}
_STRIP = {'strips': [4, 0, 1, 3, 2]}


@pytest.mark.parametrize(
    ('cells', 'pass_verts', 'pass_lines', 'expected'),
    [
        # https://github.com/pyvista/pyvista/issues/8897
        ({**_VERT, **_LINE, **_QUAD}, True, True, [10, 20, 30, 30]),
        ({**_VERT, **_LINE, **_QUAD}, True, False, [10, 30, 30]),
        ({**_VERT, **_LINE, **_QUAD}, False, True, [20, 30, 30]),
        ({**_VERT, **_LINE, **_QUAD}, False, False, [30, 30]),
        ({**_VERT, **_LINE}, False, False, []),
        ({**_POLYVERT, **_POLYLINE, **_QUAD}, True, True, [10, 10, 20, 20, 30, 30]),
        ({**_QUAD, **_STRIP}, False, False, [10, 10, 20, 20]),
        ({**_TRI, **_STRIP}, False, False, [10, 20, 20]),
        ({**_POLYLINE, **_TRI}, False, False, [20]),
        ({**_POLYLINE, **_TRI}, False, True, [10, 10, 20]),
    ],
)
@pytest.mark.parametrize('legacy_vtk', [False, True])
def test_triangulate_mixed_cell_kinds(
    cells, pass_verts, pass_lines, expected, legacy_vtk, monkeypatch
):
    if legacy_vtk:
        monkeypatch.setattr(pv, 'vtk_version_info', (9, 6, 0))
    points = np.arange(27, dtype=float).reshape(9, 3)
    points[:4] = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    mesh = pv.PolyData(points, **cells)
    # Cells are ordered verts, lines, polys, strips
    mesh.cell_data['data'] = np.arange(1, mesh.n_cells + 1) * 10

    tri = mesh.triangulate(pass_verts=pass_verts, pass_lines=pass_lines)

    assert tri.n_cells == len(expected)
    assert tri.cell_data['data'].tolist() == expected
    alone = [
        pv.PolyData(points, **{kind: conn}).triangulate(
            pass_verts=pass_verts, pass_lines=pass_lines
        )
        for kind, conn in cells.items()
    ]
    for kind in ('verts', 'lines', 'faces'):
        expected_cells = np.concatenate([getattr(part, kind) for part in alone])
        assert np.array_equal(getattr(tri, kind), expected_cells)
    assert tri.n_strips == 0


@pytest.mark.parametrize('legacy_vtk', [False, True])
def test_triangulate_mixed_cell_kinds_active_attributes(legacy_vtk, monkeypatch):
    if legacy_vtk:
        monkeypatch.setattr(pv, 'vtk_version_info', (9, 6, 0))
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    mesh = pv.PolyData(points, faces=[4, 0, 1, 2, 3], lines=[2, 0, 2], verts=[1, 3])
    mesh.cell_data['first'] = [1, 2, 3]
    mesh.cell_data['second'] = [4, 5, 6]
    mesh.cell_data['vectors'] = np.eye(3)
    mesh.cell_data['tensors'] = np.arange(27, dtype=float).reshape(3, 9)
    mesh.cell_data.active_scalars_name = 'second'
    mesh.cell_data.active_vectors_name = 'vectors'
    mesh.cell_data.SetActiveTensors('tensors')

    tri = mesh.triangulate(pass_verts=True, pass_lines=True)

    assert tri.cell_data.active_scalars_name == 'second'
    assert tri.cell_data.active_vectors_name == 'vectors'
    assert tri.cell_data.GetTensors().GetName() == 'tensors'
    assert tri.cell_data['vectors'].tolist() == np.eye(3)[[0, 1, 2, 2]].tolist()
    assert (
        tri.cell_data['tensors'].tolist()
        == np.arange(27, dtype=float).reshape(3, 9)[[0, 1, 2, 2]].tolist()
    )

    mesh.triangulate(pass_verts=True, pass_lines=True, inplace=True)
    assert mesh.n_cells == 4
    assert mesh.cell_data.active_scalars_name == 'second'
    assert mesh.cell_data.GetTensors().GetName() == 'tensors'


@pytest.mark.parametrize('pass_verts', [True, False])
def test_triangulate_filter_pass_verts(plane: pv.PolyData, pass_verts: bool):
    merge: pv.PolyData = plane + (verts := pv.PolyData([0.0, 1.0, 2.0]))
    tri: pv.PolyData = merge.triangulate(pass_verts=pass_verts, inplace=False)

    assert tri.n_verts == (verts.n_cells if pass_verts else 0)
    assert tri.is_all_triangles if not pass_verts else (not tri.is_all_triangles)


@pytest.mark.parametrize('subfilter', ['butterfly', 'loop', 'linear'])
def test_subdivision(sphere, subfilter):
    mesh = sphere.subdivide(1, subfilter, progress_bar=True)
    assert mesh.n_points > sphere.n_points
    assert mesh.n_faces > sphere.n_faces

    mesh = sphere.copy()
    mesh.subdivide(1, subfilter, inplace=True)
    assert mesh.n_points > sphere.n_points
    assert mesh.n_faces > sphere.n_faces


@pytest.mark.parametrize('subfilter', ['butterfly', 'loop', 'linear'])
def test_subdivision_32bit_faces(sphere, subfilter):
    sphere.GetPolys().ConvertTo32BitStorage()
    faces = sphere.regular_faces.copy()

    mesh = sphere.subdivide(1, subfilter)

    assert mesh.n_faces == 4 * sphere.n_faces
    # The input keeps its own faces and their storage
    assert np.array_equal(sphere.regular_faces, faces)
    assert not sphere.GetPolys().IsStorage64Bit()


def test_invalid_subdivision(sphere):
    with pytest.raises(ValueError, match="subfilter 'not valid' is not valid"):
        sphere.subdivide(1, 'not valid')

    # check non-triangulated
    mesh = pv.Cylinder()
    with pytest.raises(NotAllTrianglesError):
        mesh.subdivide(1)


def test_extract_feature_edges(sphere):
    # Test extraction of NO edges
    edges = sphere.extract_feature_edges(90)
    assert not edges.n_points

    mesh = pv.Cube()  # use a mesh that actually has strongly defined edges
    more_edges = mesh.extract_feature_edges(10)
    assert more_edges.n_points


def test_extract_feature_edges_no_data():
    mesh = pv.Wavelet()
    edges = mesh.extract_feature_edges(90, clear_data=True)
    assert edges is not None
    assert isinstance(edges, pv.PolyData)
    assert edges.n_arrays == 0


def test_decimate_attribute_error_raises(sphere):
    with pytest.raises(
        pv.core.errors.DeprecationError, match='`attribute_error=True` is deprecated'
    ):
        sphere.decimate(0.5, attribute_error=True)


def test_decimate(sphere):
    mesh = sphere.decimate(0.5, progress_bar=True)
    assert mesh.n_points < sphere.n_points
    assert mesh.n_faces < sphere.n_faces

    mesh.decimate(0.5, inplace=True, progress_bar=True)
    assert mesh.n_points < sphere.n_points
    assert mesh.n_faces < sphere.n_faces

    # check non-triangulated
    mesh = pv.Cylinder()
    with pytest.raises(NotAllTrianglesError):
        mesh.decimate(0.5)


def test_decimate_pro(sphere):
    mesh = sphere.decimate_pro(0.5, progress_bar=True, max_degree=10)
    assert mesh.n_points < sphere.n_points
    assert mesh.n_faces < sphere.n_faces

    mesh.decimate_pro(0.5, inplace=True, progress_bar=True)
    assert mesh.n_points < sphere.n_points
    assert mesh.n_faces < sphere.n_faces

    # check non-triangulated
    mesh = pv.Cylinder()
    with pytest.raises(NotAllTrianglesError):
        mesh.decimate_pro(0.5)


@pytest.fixture
def fine_sphere():
    mesh = pv.Sphere(theta_resolution=200, phi_resolution=200, center=(1.0, 2.0, 3.0))
    mesh.point_data['point_ids'] = np.arange(mesh.n_points)
    mesh.cell_data['cell_ids'] = np.arange(mesh.n_cells)
    return mesh


@pytest.mark.parametrize(('target', 'rtol'), [(500, 0.2), (2000, 0.05), (20000, 0.05)])
def test_decimate_binned_target_points(fine_sphere, target, rtol):
    mesh = fine_sphere.decimate_binned(target_points=target)
    assert mesh.n_points == pytest.approx(target, rel=rtol)
    assert mesh.is_all_triangles
    assert mesh.n_points == np.unique(mesh.faces.reshape(-1, 4)[:, 1:]).size


def _binned_test_shape(name):
    if name == 'tube':
        grid = pv.CylinderStructured(
            radius=0.5, height=60.0, theta_resolution=40, z_resolution=2500
        )
        return grid.extract_surface(algorithm='dataset_surface').triangulate()
    if name == 'sheet':
        return pv.Plane(i_resolution=300, j_resolution=300).triangulate()
    spheres = [pv.Sphere(radius=r, theta_resolution=60, phi_resolution=60) for r in range(1, 21)]
    return pv.merge(spheres)


@pytest.mark.parametrize('shape', ['tube', 'sheet', 'shells'])
def test_decimate_binned_target_points_shapes(shape):
    mesh = _binned_test_shape(shape)
    decimated = mesh.decimate_binned(target_points=10_000)
    assert decimated.n_points == pytest.approx(10_000, rel=0.1)


def test_decimate_binned_empty_probe():
    small = pv.Sphere(radius=0.05, theta_resolution=100, phi_resolution=100)
    mesh = small + small.translate((10.0, 10.0, 10.0))
    assert mesh.decimate_binned(divisions=50).n_points == 0
    decimated = mesh.decimate_binned(target_points=300)
    assert decimated.n_points == pytest.approx(300, rel=0.1)


def test_decimate_binned_bin_limit(fine_sphere, monkeypatch):
    monkeypatch.setattr('pyvista.core.filters.poly_data._MAX_BINS', 1000)
    divisions = []
    update_alg = pv.core.filters.poly_data._update_alg

    def spy(alg, **kwargs):
        divisions.append(alg.GetNumberOfDivisions())
        update_alg(alg, **kwargs)

    monkeypatch.setattr('pyvista.core.filters.poly_data._update_alg', spy)
    with pytest.warns(UserWarning, match='of the 20000 target points'):
        mesh = fine_sphere.decimate_binned(target_points=20_000)
    assert all(np.prod(divs) <= 1000 for divs in divisions)
    assert 0 < mesh.n_points < 1000


def test_decimate_binned_keeps_data(fine_sphere):
    fine_sphere.points = fine_sphere.points.astype(np.float64)
    mesh = fine_sphere.decimate_binned(target_points=2000)
    point_ids = mesh.point_data['point_ids']
    cell_ids = mesh.cell_data['cell_ids']
    assert point_ids.dtype == cell_ids.dtype == np.int_
    assert np.unique(point_ids).size == mesh.n_points
    assert np.unique(cell_ids).size == mesh.n_cells
    assert mesh.points.dtype == np.float64
    assert np.array_equal(mesh.points, fine_sphere.points[point_ids])
    shift = mesh.cell_centers().points - fine_sphere.cell_centers().points[cell_ids]
    bin_size = mesh.length / np.sqrt(mesh.n_points)
    assert np.linalg.norm(shift, axis=1).max() < 2 * bin_size
    assert np.array_equal(mesh['Normals'], fine_sphere['Normals'][point_ids])


@pytest.mark.parametrize('point_generation', ['bin_points', 'bin_centers', 'bin_averages'])
def test_decimate_binned_array_types(fine_sphere, point_generation):
    fine_sphere.point_data['labels'] = np.arange(fine_sphere.n_points).astype(str)
    fine_sphere.point_data['mask'] = np.arange(fine_sphere.n_points) % 2 == 0
    fine_sphere.cell_data['labels'] = np.arange(fine_sphere.n_cells).astype(str)
    fine_sphere.cell_data['mask'] = np.arange(fine_sphere.n_cells) % 2 == 0
    fine_sphere.field_data['note'] = ['kept']
    fine_sphere.point_data.active_scalars_name = 'point_ids'
    fine_sphere.cell_data.active_scalars_name = 'cell_ids'

    mesh = fine_sphere.decimate_binned(divisions=20, point_generation=point_generation)
    cell_ids = mesh.cell_data['cell_ids']
    assert np.array_equal(mesh.cell_data['labels'], cell_ids.astype(str))
    assert np.array_equal(mesh.cell_data['mask'], cell_ids % 2 == 0)
    assert mesh.cell_data.active_scalars_name == 'cell_ids'
    assert mesh.point_data.active_scalars_name == 'point_ids'
    assert mesh.point_data.active_normals_name == 'Normals'
    assert mesh.field_data['note'] == ['kept']
    assert fine_sphere.point_data['mask'].dtype == np.bool_

    if point_generation == 'bin_averages':
        assert 'labels' not in mesh.point_data
        assert 'mask' not in mesh.point_data
        assert mesh.point_data['point_ids'].dtype == np.float64
    else:
        point_ids = mesh.point_data['point_ids']
        assert np.array_equal(mesh.point_data['labels'], point_ids.astype(str))
        assert np.array_equal(mesh.point_data['mask'], point_ids % 2 == 0)


def test_decimate_binned_point_generation(fine_sphere):
    divisions = 10
    centers = fine_sphere.decimate_binned(divisions=divisions, point_generation='bin_centers')
    lower = np.array(fine_sphere.bounds)[::2]
    spacing = np.ptp(np.reshape(fine_sphere.bounds, (3, 2)), axis=1) / divisions
    offsets = (centers.points - lower) / spacing - 0.5
    assert np.allclose(offsets, np.round(offsets), atol=1e-4)

    averages = fine_sphere.decimate_binned(divisions=divisions, point_generation='bin_averages')
    assert averages.n_points == centers.n_points
    assert not np.isin(averages.points, fine_sphere.points).all(axis=1).any()
    ids = averages.point_data['point_ids']
    assert not np.array_equal(ids, np.round(ids))


def test_decimate_binned_divisions(fine_sphere):
    ellipsoid = fine_sphere.scale((4.0, 2.0, 1.0))
    scalar = ellipsoid.decimate_binned(divisions=20)
    assert scalar == ellipsoid.decimate_binned(divisions=(20, 10, 5))
    assert scalar != ellipsoid.decimate_binned(divisions=(20, 20, 20))
    assert scalar.n_points < ellipsoid.n_points

    single_bin = fine_sphere.decimate_binned(divisions=1)
    assert single_bin.n_cells == 0


def test_decimate_binned_flat():
    plane = pv.Plane(i_resolution=300, j_resolution=300).triangulate()
    mesh = plane.decimate_binned(target_points=5000)
    assert mesh.n_points == pytest.approx(5000, rel=0.05)
    assert np.allclose(mesh.points[:, 2], 0.0)

    mesh = plane.decimate_binned(divisions=10)
    assert mesh.n_points == 10 * 10


def test_decimate_binned_coincident_points():
    points = np.zeros((3, 3))
    with pytest.warns(UserWarning, match='kept 0 of the 100 target points'):
        mesh = pv.PolyData(points, faces=[3, 0, 1, 2]).decimate_binned(target_points=100)
    assert mesh.n_cells == 0


def test_decimate_binned_unused_points(fine_sphere):
    points = np.vstack([fine_sphere.points, [[100.0, 100.0, 100.0]]])
    mesh = pv.PolyData(points, faces=fine_sphere.faces)
    mesh.point_data['point_ids'] = np.arange(mesh.n_points)
    decimated = mesh.decimate_binned(target_points=2000)
    assert decimated.n_points == pytest.approx(2000, rel=0.1)
    assert np.array_equal(decimated.points, mesh.points[decimated['point_ids']])


def test_decimate_binned_warns_out_of_reach():
    small = pv.Sphere(radius=0.05, theta_resolution=100, phi_resolution=100)
    mesh = small + small.translate((100.0, 100.0, 100.0))
    with pytest.warns(UserWarning, match=r'kept \d+ of the 2000 target points'):
        mesh.decimate_binned(target_points=2000)


@pytest.mark.parametrize(
    ('target_reduction', 'rtol'), [(0.0, 0.1), (0.5, 0.05), (0.9, 0.05), (0.99, 0.2)]
)
def test_decimate_binned_target_reduction(fine_sphere, target_reduction, rtol):
    target = round(fine_sphere.n_points * (1 - target_reduction))
    mesh = fine_sphere.decimate_binned(target_reduction)
    assert mesh.n_points == pytest.approx(target, rel=rtol)
    assert mesh == fine_sphere.decimate_binned(target_points=target)


@pytest.mark.parametrize('kwargs', [{'target_points': 2000}, {'divisions': 30}])
def test_decimate_binned_inplace(fine_sphere, kwargs):
    expected = fine_sphere.decimate_binned(**kwargs)
    output = fine_sphere.decimate_binned(**kwargs, inplace=True)
    assert output is fine_sphere
    assert fine_sphere == expected


@pytest.mark.parametrize('kwargs', [{'target_points': 2000}, {'divisions': 30}])
def test_decimate_binned_progress_bar(fine_sphere, kwargs):
    with patch('pyvista.core.filters.poly_data._update_alg') as update_alg:
        update_alg.side_effect = lambda alg, **_: alg.Update()
        fine_sphere.decimate_binned(**kwargs, progress_bar=True)
    assert update_alg.call_count >= 1
    assert all(call.kwargs['progress_bar'] for call in update_alg.call_args_list)


def test_decimate_binned_unset_active_scalars(fine_sphere):
    fine_sphere.point_data.active_scalars_name = None
    fine_sphere.cell_data.active_scalars_name = None
    for point_generation in ('bin_points', 'bin_averages'):
        mesh = fine_sphere.decimate_binned(divisions=20, point_generation=point_generation)
        assert mesh.point_data.active_scalars_name is None
        assert mesh.cell_data.active_scalars_name is None


@pytest.mark.parametrize(
    ('kwargs', 'error', 'match'),
    [
        ({}, ValueError, 'exactly one'),
        ({'target_points': 100, 'divisions': 10}, ValueError, 'exactly one'),
        ({'target_reduction': 0.5, 'target_points': 100}, ValueError, 'exactly one'),
        ({'target_reduction': 0.5, 'divisions': 10}, ValueError, 'exactly one'),
        ({'target_reduction': 1.0}, ValueError, 'target_reduction'),
        ({'target_reduction': -0.1}, ValueError, 'target_reduction'),
        ({'target_points': 0}, ValueError, 'target_points'),
        ({'target_points': 10.5}, TypeError, 'target_points'),
        ({'divisions': 0}, ValueError, 'divisions'),
        ({'divisions': (10, 0, 10)}, ValueError, 'divisions'),
        ({'divisions': (10, 10)}, ValueError, 'divisions'),
        ({'divisions': 2.5}, TypeError, 'divisions'),
        ({'divisions': 10, 'point_generation': 'input_points'}, ValueError, 'point_generation'),
    ],
)
def test_decimate_binned_raises(fine_sphere, kwargs, error, match):
    with pytest.raises(error, match=match):
        fine_sphere.decimate_binned(**kwargs)


def _with_strip(mesh):
    mesh.strips = [5, 0, 1, 2, 3, 4]
    return mesh


@pytest.mark.parametrize(
    'make_mesh',
    [
        pv.Plane,
        pv.Cylinder,
        lambda: pv.Sphere() + pv.Plane(center=(3.0, 0.0, 0.0)),
        lambda: pv.Line(resolution=10),
        lambda: pv.PolyData(np.eye(3)),
        lambda: pv.Sphere() + pv.Line(),
        lambda: pv.Sphere().strip(),
        lambda: _with_strip(pv.Sphere()),
    ],
    ids=[
        'quads',
        'polygons',
        'triangles_and_quads',
        'lines',
        'vertices',
        'triangles_and_lines',
        'strips',
        'triangles_and_strips',
    ],
)
def test_decimate_binned_not_all_triangles(make_mesh):
    with pytest.raises(NotAllTrianglesError, match='triangulate'):
        make_mesh().decimate_binned(target_points=100)


def test_compute_normals(sphere):
    sphere_normals = sphere
    sphere_normals.compute_normals(inplace=True)

    point_normals = sphere_normals.point_data['Normals']
    cell_normals = sphere_normals.cell_data['Normals']
    assert point_normals.shape[0] == sphere.n_points
    assert cell_normals.shape[0] == sphere.n_cells


def test_compute_normals_raises(sphere):
    msg = (
        'Normals cannot be computed for PolyData containing only vertex cells (e.g. point clouds)'
        '\nand/or line cells. The PolyData cells must be polygons (e.g. triangle cells).'
    )

    point_cloud = pv.PolyData(sphere.points)
    assert point_cloud.n_verts == point_cloud.n_cells
    with pytest.raises(TypeError, match=re.escape(msg)):
        point_cloud.compute_normals()

    lines = pv.MultipleLines()
    assert lines.n_lines == lines.n_cells
    with pytest.raises(TypeError, match=re.escape(msg)):
        lines.compute_normals()


@pytest.fixture
def sphere_stale_normals():
    sphere = pv.Sphere().compute_normals()
    sphere.point_data['Normals'][:] = (1.0, 0.0, 0.0)
    sphere.cell_data['Normals'][:] = (1.0, 0.0, 0.0)
    return sphere


@pytest.mark.parametrize('flip_normals', [True, False])
@pytest.mark.parametrize('inplace', [True, False])
def test_compute_normals_recompute(sphere_stale_normals, flip_normals, inplace):
    expected = pv.Sphere()
    expected.clear_data()
    expected = expected.compute_normals(flip_normals=flip_normals)

    stale_point_normals = sphere_stale_normals.point_data['Normals'].copy()
    mesh = sphere_stale_normals.compute_normals(flip_normals=flip_normals, inplace=inplace)

    assert (mesh is sphere_stale_normals) == inplace
    assert mesh.point_data.active_normals_name == 'Normals'
    assert mesh.cell_data.active_normals_name == 'Normals'
    assert np.allclose(mesh.point_data['Normals'], expected.point_data['Normals'])
    assert np.allclose(mesh.cell_data['Normals'], expected.cell_data['Normals'])
    if not inplace:
        assert sphere_stale_normals.point_data.active_normals_name == 'Normals'
        assert sphere_stale_normals.cell_data.active_normals_name == 'Normals'
        assert np.array_equal(sphere_stale_normals.point_data['Normals'], stale_point_normals)


def _clean_sphere_normals(**kwargs):
    sphere = pv.Sphere()
    sphere.clear_data()
    return sphere.compute_normals(**kwargs)


def test_compute_normals_recompute_skipped_normals_untouched(sphere_stale_normals):
    expected = _clean_sphere_normals(point_normals=False)
    mesh = sphere_stale_normals.compute_normals(point_normals=False)
    assert mesh.point_data.active_normals_name == 'Normals'
    assert np.allclose(mesh.point_data['Normals'], (1.0, 0.0, 0.0))
    assert np.allclose(mesh.cell_data['Normals'], expected.cell_data['Normals'])


def test_compute_normals_recompute_neither_requested(sphere_stale_normals):
    mesh = sphere_stale_normals.compute_normals(point_normals=False, cell_normals=False)
    for data in (mesh.point_data, mesh.cell_data):
        assert data.active_normals_name == 'Normals'
        assert np.allclose(data['Normals'], (1.0, 0.0, 0.0))


def test_compute_normals_recompute_stale_cell_normals_not_reused(sphere_stale_normals):
    expected = pv.Sphere()
    expected.clear_data()
    expected = expected.compute_normals(cell_normals=False)

    mesh = sphere_stale_normals.compute_normals(cell_normals=False)
    assert np.allclose(mesh.point_data['Normals'], expected.point_data['Normals'])
    assert mesh.cell_data.active_normals_name == 'Normals'
    assert np.allclose(mesh.cell_data['Normals'], (1.0, 0.0, 0.0))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_compute_normals_recompute_keeps_custom_name_inactive(sphere_stale_normals, dtype):
    unflipped = _clean_sphere_normals()
    mesh = sphere_stale_normals
    for data in (mesh.point_data, mesh.cell_data):
        data['CustomNormals'] = data.pop('Normals').astype(dtype)
        data.active_normals_name = 'CustomNormals'

    result = mesh.compute_normals(flip_normals=True)
    for data, unflipped_data in (
        (result.point_data, unflipped.point_data),
        (result.cell_data, unflipped.cell_data),
    ):
        assert data.active_normals_name == 'Normals'
        assert np.allclose(data['Normals'], -unflipped_data['Normals'])
        assert data['CustomNormals'].dtype == dtype
        assert np.allclose(data['CustomNormals'], (1.0, 0.0, 0.0))


def _sphere_custom_normals(dtype, *, point=True, cell=True):
    sphere = pv.Sphere()
    sphere.clear_data()
    for data, n, add in (
        (sphere.point_data, sphere.n_points, point),
        (sphere.cell_data, sphere.n_cells, cell),
    ):
        if add:
            data['CustomNormals'] = np.tile((1.0, 0.0, 0.0), (n, 1)).astype(dtype)
            data.active_normals_name = 'CustomNormals'
    return sphere


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('inplace', [True, False])
@pytest.mark.parametrize('plain_normals', [True, False])
def test_compute_normals_recompute_false_keeps_existing(dtype, inplace, plain_normals):
    sphere = _sphere_custom_normals(dtype)
    if plain_normals:
        sphere.point_data['Normals'] = np.zeros((sphere.n_points, 3), dtype=np.float32)
    mesh = sphere.compute_normals(
        recompute=False, flip_normals=True, split_vertices=True, inplace=inplace
    )
    assert (mesh is sphere) == inplace
    assert mesh.n_points == sphere.n_points
    assert 'pyvistaOriginalPointIds' not in mesh.point_data
    for data in (mesh.point_data, mesh.cell_data):
        assert data.active_normals_name == 'CustomNormals'
        assert data['CustomNormals'].dtype == dtype
        assert np.allclose(data['CustomNormals'], (1.0, 0.0, 0.0))


def test_compute_normals_recompute_false_checks_requested_only():
    sphere = _sphere_custom_normals(np.float32, cell=False)
    mesh = sphere.compute_normals(recompute=False, cell_normals=False, flip_normals=True)
    assert mesh.point_data.active_normals_name == 'CustomNormals'
    assert np.allclose(mesh.point_data['CustomNormals'], (1.0, 0.0, 0.0))
    assert mesh.cell_data.keys() == []


@pytest.mark.parametrize(('point', 'cell'), [(True, False), (False, True), (False, False)])
def test_compute_normals_recompute_false_otherwise_recomputes_all(point, cell):
    unflipped = _clean_sphere_normals()
    sphere = _sphere_custom_normals(np.float32, point=point, cell=cell)
    mesh = sphere.compute_normals(recompute=False, flip_normals=True)
    for data, unflipped_data, had_custom in (
        (mesh.point_data, unflipped.point_data, point),
        (mesh.cell_data, unflipped.cell_data, cell),
    ):
        assert data.active_normals_name == 'Normals'
        assert np.allclose(data['Normals'], -unflipped_data['Normals'])
        assert ('CustomNormals' in data) == had_custom


@pytest.mark.parametrize('recompute', [True, False])
@pytest.mark.parametrize('inplace', [True, False])
def test_compute_normals_no_polygons_keeps_existing(recompute, inplace):
    cloud = pv.PolyData(pv.Sphere().points)
    cloud.point_data['CustomNormals'] = np.tile((1.0, 0.0, 0.0), (cloud.n_points, 1))
    cloud.point_data.active_normals_name = 'CustomNormals'
    mesh = cloud.compute_normals(recompute=recompute, inplace=inplace)
    assert (mesh is cloud) == inplace
    assert mesh.point_data.keys() == ['CustomNormals']
    assert mesh.point_data.active_normals_name == 'CustomNormals'
    assert mesh.cell_data.keys() == []


def test_compute_normals_inplace(sphere):
    sphere.point_data['numbers'] = np.arange(sphere.n_points)
    sphere2 = sphere.copy(deep=False)

    sphere['numbers'] *= -1  # sphere2 'numbers' are also modified

    assert np.array_equal(sphere['numbers'], sphere2['numbers'])
    assert np.shares_memory(sphere['numbers'], sphere2['numbers'])

    sphere.compute_normals(inplace=True)

    sphere[
        'numbers'
    ] *= -1  # sphere2 'numbers' are also modified after adding to Plotter.  (See  issue #2461)

    assert np.array_equal(sphere['numbers'], sphere2['numbers'])
    assert np.shares_memory(sphere['numbers'], sphere2['numbers'])


@pytest.mark.parametrize('dtype', [float, bool])
def test_compute_normals_split_vertices_does_not_modify_input(cube, dtype):
    cube.clear_data()
    cube.point_data['pyvistaOriginalPointIds'] = np.ones(cube.n_points, dtype=dtype)
    cube.set_active_scalars(None)
    expected = cube.copy()

    output = cube.compute_normals(split_vertices=True)
    assert cube == expected
    assert cube.point_data['pyvistaOriginalPointIds'].dtype == dtype
    assert cube.active_scalars_name is None
    assert set(output.point_data['pyvistaOriginalPointIds']) == set(range(cube.n_points))

    cube.compute_normals(split_vertices=True, inplace=True)
    assert np.array_equal(
        cube.point_data['pyvistaOriginalPointIds'], output.point_data['pyvistaOriginalPointIds']
    )


def test_compute_normals_split_vertices(cube):
    # verify edge splitting occurs and point IDs are tracked
    cube_split_norm = cube.compute_normals(split_vertices=True)
    assert cube_split_norm.n_points == 24
    assert 'pyvistaOriginalPointIds' in cube_split_norm.point_data
    assert len(set(cube_split_norm.point_data['pyvistaOriginalPointIds'])) == 8


@pytest.fixture
def ant_with_normals(ant):
    ant['Scalars'] = range(ant.n_points)
    point_normals = [[0, 0, 1]] * ant.n_points
    ant.point_data['PointNormals'] = point_normals
    ant.point_data.active_normals_name = 'PointNormals'

    cell_normals = [[1, 0, 0]] * ant.n_cells
    ant.cell_data['CellNormals'] = cell_normals
    ant.cell_data.active_normals_name = 'CellNormals'
    return ant


def test_point_normals_returns_active_normals(ant_with_normals):
    ant = ant_with_normals
    expected_point_normals = ant['PointNormals']

    actual_point_normals = ant.point_normals
    assert actual_point_normals.shape[0] == ant.n_points
    assert np.array_equal(actual_point_normals, ant.point_data.active_normals)
    assert np.shares_memory(actual_point_normals, ant.point_data.active_normals)
    assert np.array_equal(actual_point_normals, expected_point_normals)


def test_point_normals_computes_new_normals(ant):
    expected_point_normals = ant.copy().compute_normals().point_data['Normals']
    ant.point_data.clear()
    assert ant.array_names == []
    assert ant.point_data.active_normals is None

    actual_point_normals = ant.point_normals
    assert actual_point_normals.shape[0] == ant.n_points
    assert np.array_equal(actual_point_normals, expected_point_normals)


def test_cell_normals_returns_active_normals(ant_with_normals):
    ant = ant_with_normals
    expected_cell_normals = ant['CellNormals']

    actual_cell_normals = ant.cell_normals
    assert actual_cell_normals.shape[0] == ant.n_cells
    assert np.array_equal(actual_cell_normals, ant.cell_data.active_normals)
    assert np.shares_memory(actual_cell_normals, ant.cell_data.active_normals)
    assert np.array_equal(actual_cell_normals, expected_cell_normals)


def test_cell_normals_computes_new_normals(ant):
    expected_cell_normals = ant.copy().compute_normals().cell_data['Normals']
    ant.cell_data.clear()
    assert ant.array_names == []
    assert ant.cell_data.active_normals is None

    actual_cell_normals = ant.cell_normals
    assert actual_cell_normals.shape[0] == ant.n_cells
    assert np.array_equal(actual_cell_normals, expected_cell_normals)


def test_face_normals(sphere):
    assert sphere.face_normals.shape[0] == sphere.n_faces


def test_clip_plane(sphere):
    clipped_sphere = sphere.clip(
        origin=[0, 0, 0],
        normal=[0, 0, -1],
        invert=False,
        progress_bar=True,
    )
    assert np.all(clipped_sphere.points[:, 2] <= 0)

    sphere.clip(
        origin=[0, 0, 0],
        normal=[0, 0, -1],
        inplace=True,
        invert=False,
        progress_bar=True,
    )
    assert np.all(clipped_sphere.points[:, 2] <= 0)


def test_extract_largest(sphere):
    mesh = sphere + pv.Sphere(radius=0.1, theta_resolution=5, phi_resolution=5)
    largest = mesh.extract_largest()
    assert largest.n_faces == sphere.n_faces

    mesh.extract_largest(inplace=True)
    assert mesh.n_faces == sphere.n_faces


def test_clean(sphere):
    mesh = sphere.merge(sphere, merge_points=False).extract_surface(algorithm=None)
    assert mesh.n_points > sphere.n_points
    cleaned = mesh.clean(merge_tol=1e-5)
    assert cleaned.n_points == sphere.n_points

    mesh.clean(merge_tol=1e-5, inplace=True)
    assert mesh.n_points == sphere.n_points

    cleaned = mesh.clean(point_merging=False)
    assert cleaned.n_points == mesh.n_points

    # test with points but no cells
    mesh = pv.PolyData()
    mesh.points = (0, 0, 0)
    cleaned = mesh.clean()
    assert cleaned.n_points == 0


def test_area(sphere_dense, cube_dense):
    radius = 0.5
    ideal_area = 4 * math.pi * radius**2
    assert np.isclose(sphere_dense.area, ideal_area, rtol=1e-3)

    ideal_area = 6 * np.cbrt(cube_dense.volume) ** 2
    assert np.isclose(cube_dense.area, ideal_area, rtol=1e-3)


def test_volume(sphere_dense):
    ideal_volume = (4 / 3.0) * math.pi * radius**3
    assert np.isclose(sphere_dense.volume, ideal_volume, rtol=1e-3)


REMOVE_POINTS_DEPRECATED = pytest.mark.filterwarnings(
    'ignore:`remove_points` will return only:pyvista.core.errors.PyVistaDeprecationWarning'
)


@REMOVE_POINTS_DEPRECATED
def test_remove_points_any(sphere):
    remove_mask = np.zeros(sphere.n_points, np.bool_)
    remove_mask[:3] = True
    sphere_mod, ind = sphere.remove_points(remove_mask, inplace=False, mode='any')
    assert (sphere_mod.n_points + remove_mask.sum()) == sphere.n_points
    assert np.allclose(sphere_mod.points, sphere.points[ind])


@REMOVE_POINTS_DEPRECATED
def test_remove_points_uses_fixed_size_storage(sphere):
    remove_mask = np.zeros(sphere.n_points, np.bool_)
    remove_mask[:3] = True
    sphere_mod, _ = sphere.remove_points(remove_mask, inplace=False, mode='any')
    assert sphere_mod.is_all_triangles
    if _SUPPORTS_FIXED_SIZE_STORAGE:
        assert sphere_mod.GetPolys().IsStorageFixedSize()


@REMOVE_POINTS_DEPRECATED
def test_remove_points_all(sphere):
    sphere_copy = sphere.copy()
    sphere_copy.cell_data['ind'] = np.arange(sphere_copy.n_faces)
    remove = sphere.faces[1:4]
    sphere_copy.remove_points(remove, inplace=True, mode='all')
    assert sphere_copy.n_points == sphere.n_points
    assert sphere_copy.n_faces == sphere.n_faces - 1


@REMOVE_POINTS_DEPRECATED
def test_remove_points_fail(sphere, plane):
    # not triangles:
    with pytest.raises(NotAllTrianglesError):
        plane.remove_points([0])

    # invalid bool mask size
    with pytest.raises(ValueError):  # noqa: PT011
        sphere.remove_points(np.ones(10, np.bool_))

    # invalid mask type
    with pytest.raises(TypeError):
        sphere.remove_points([0.0])


def test_remove_points_deprecated(sphere):
    match = '`remove_points` will return only the mesh in a future version'
    with pytest.warns(pv.PyVistaDeprecationWarning, match=match):
        reduced, ridx = sphere.remove_points([0])
    assert reduced.n_points == sphere.n_points - 1
    assert len(ridx) == reduced.n_points

    with pytest.raises(TypeError, match="missing required argument 'ind'"):
        sphere.remove_points()
    # The new keywords select the mesh return, so the index can stay positional
    for kwargs in [dict(invert=True), dict(pass_point_ids=True), dict(progress_bar=False)]:
        assert isinstance(sphere.remove_points([0], **kwargs), pv.PolyData)

    if pv.version_info >= (0, 52):  # pragma: no cover -- fires at the version bump
        pytest.fail('Convert the `remove_points` tuple return into an error.')


def test_remove_points_ind(sphere, plane):
    remove_mask = np.zeros(sphere.n_points, np.bool_)
    remove_mask[:3] = True
    with pytest.warns(pv.PyVistaDeprecationWarning):
        expected, ridx = sphere.remove_points(remove_mask)

    reduced = sphere.remove_points(ind=remove_mask)
    assert isinstance(reduced, pv.PolyData)
    assert np.array_equal(reduced.points, expected.points)
    assert np.array_equal(reduced.faces, expected.faces)
    assert np.array_equal(reduced['vtkOriginalPointIds'], ridx)

    # Any mesh is supported
    reduced = plane.remove_points(ind=[0])
    assert reduced.n_cells == plane.n_cells - 1

    match = 'Pass the points to remove with `ind` or `remove`, not both.'
    with pytest.raises(TypeError, match=re.escape(match)):
        sphere.remove_points([0], ind=[0])

    match = '`keep_scalars` cannot be used with the mesh return. Use `clear_data`.'
    with pytest.raises(TypeError, match=re.escape(match)):
        sphere.remove_points(ind=[0], keep_scalars=False)


def test_vertice_cells_on_read(tmpdir):
    point_cloud = pv.PolyData(np.random.default_rng().random((100, 3)))
    filename = str(tmpdir.mkdir('tmpdir').join('foo.ply'))
    point_cloud.save(filename)
    recovered = pv.read(filename)
    assert recovered.n_cells == 100
    recovered = pv.PolyData(filename)
    assert recovered.n_cells == 100


def test_center_of_mass(sphere):
    assert np.allclose(sphere.center_of_mass(), [0, 0, 0])
    cloud = pv.PolyData(np.random.default_rng().random((100, 3)))
    assert len(cloud.center_of_mass()) == 3
    cloud['weights'] = np.random.default_rng().random(cloud.n_points)
    center = cloud.center_of_mass(scalars_weight=True)
    assert len(center) == 3


def test_project_points_to_plane():
    # Define a simple Gaussian surface
    n = 20
    x = np.linspace(-200, 200, num=n) + np.random.default_rng().uniform(-5, 5, size=n)
    y = np.linspace(-200, 200, num=n) + np.random.default_rng().uniform(-5, 5, size=n)
    xx, yy = np.meshgrid(x, y)
    A, b = 100, 100
    zz = A * np.exp(-0.5 * ((xx / b) ** 2.0 + (yy / b) ** 2.0))
    poly = pv.StructuredGrid(xx, yy, zz).extract_surface(algorithm=None, progress_bar=True)
    poly['elev'] = zz.ravel(order='f')

    # Wrong normal length
    match = 'normal has shape (4,) which is not allowed.'
    with pytest.raises(ValueError, match=re.escape(match)):
        poly.project_points_to_plane(normal=(0, 0, 1, 1))
    # allow Sequence but not Iterable
    with pytest.raises(TypeError):
        poly.project_points_to_plane(normal={0, 1, 2})

    # Test the filter
    projected = poly.project_points_to_plane(origin=poly.center, normal=(0, 0, 1))
    assert np.allclose(projected.points[:, -1], poly.center[-1])
    projected = poly.project_points_to_plane(normal=(0, 1, 1))
    assert projected.n_points

    # finally, test inplace
    poly.project_points_to_plane(normal=(0, 1, 1), inplace=True)
    assert np.allclose(poly.points, projected.points)


def test_tube(spline):
    # Simple
    line = pv.Line()
    tube = line.tube(n_sides=2, progress_bar=True)
    assert tube.n_points
    assert tube.n_cells

    # inplace
    line.tube(n_sides=2, inplace=True, progress_bar=True)
    assert np.allclose(line.points, tube.points)

    # Complicated
    tube = spline.tube(radius=0.5, scalars='arc_length', progress_bar=True)
    assert tube.n_points
    assert tube.n_cells

    # Complicated with absolute radius
    tube = spline.tube(radius=0.5, scalars='arc_length', absolute=True, progress_bar=True)
    assert tube.n_points
    assert tube.n_cells

    with pytest.raises(TypeError):
        spline.tube(scalars=range(10))


def test_smooth_inplace(sphere):
    orig_pts = sphere.points.copy()
    sphere.smooth(inplace=True, progress_bar=True)
    assert not np.allclose(orig_pts, sphere.points)


def test_delaunay_2d():
    n = 20
    x = np.linspace(-200, 200, num=n) + np.random.default_rng().uniform(-5, 5, size=n)
    y = np.linspace(-200, 200, num=n) + np.random.default_rng().uniform(-5, 5, size=n)
    xx, yy = np.meshgrid(x, y)
    A, b = 100, 100
    zz = A * np.exp(-0.5 * ((xx / b) ** 2.0 + (yy / b) ** 2.0))
    # Get the points as a 2D NumPy array (N by 3)
    points = np.c_[xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)]
    pdata = pv.PolyData(points)
    surf = pdata.delaunay_2d(progress_bar=True)
    # Make sure we have an all triangle mesh now
    assert np.all(surf.faces.reshape((-1, 4))[:, 0] == 3)

    # test inplace
    pdata.delaunay_2d(inplace=True, progress_bar=True)
    assert np.allclose(pdata.points, surf.points)


def test_lines():
    theta = np.linspace(-4 * np.pi, 4 * np.pi, 100)
    z = np.linspace(-2, 2, 100)
    r = z**2 + 1
    x = r * np.sin(theta)
    y = r * np.cos(theta)
    points = np.column_stack((x, y, z))
    # Create line segments
    poly = pv.PolyData()
    poly.points = points
    cells = np.full((len(points) - 1, 3), 2, dtype=np.int_)
    cells[:, 1] = np.arange(0, len(points) - 1, dtype=np.int_)
    cells[:, 2] = np.arange(1, len(points), dtype=np.int_)
    poly.lines = cells
    assert poly.n_points == len(points)
    assert poly.n_cells == len(points) - 1
    # Create a poly line
    poly = pv.PolyData()
    poly.points = points
    the_cell = np.arange(0, len(points), dtype=np.int_)
    the_cell = np.insert(the_cell, 0, len(points))
    poly.lines = the_cell
    assert poly.n_points == len(points)
    assert poly.n_cells == 1


def test_strips():
    # init with strips test
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 0.5, 0], [0, 0.5, 0]])
    strips = np.array([4, 0, 1, 3, 2])
    strips_init = pv.PolyData(vertices, strips=strips)
    assert len(strips_init.strips) == len(strips)

    # add strips using the setter
    strips_setter = pv.PolyData(vertices)
    strips_setter.strips = strips
    assert len(strips_setter.strips) == len(strips)

    # test n_strips function
    strips = np.array([[4, 0, 1, 3, 2], [4, 1, 2, 3, 0]])
    strips_stack = np.hstack(strips)
    n_strips_test = pv.PolyData(vertices, strips=strips_stack)
    assert n_strips_test.n_strips == len(strips)


def test_ribbon_filter():
    line = examples.load_spline().compute_arc_length(progress_bar=True)
    ribbon = line.ribbon(width=0.5, scalars='arc_length')
    assert ribbon.n_points

    for tcoords in [True, 'lower', 'normalized', False]:
        ribbon = line.ribbon(width=0.5, tcoords=tcoords)
        assert ribbon.n_points


def test_is_all_triangles():
    # mesh points
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, -1]])

    # mesh faces
    faces = np.hstack(
        [
            [4, 0, 1, 2, 3],
            [3, 0, 1, 4],
            [3, 1, 2, 4],
        ]
    )  # [square, triangle, triangle]

    mesh = pv.PolyData(vertices, faces)
    assert not mesh.is_all_triangles
    mesh = mesh.triangulate()
    assert mesh.is_all_triangles

    mesh.strips = [4, 0, 1, 2, 3]
    assert not mesh.is_all_triangles
    assert mesh.triangulate().is_all_triangles


@pytest.mark.parametrize(
    'run',
    [
        lambda mesh: mesh.decimate(0.5),
        lambda mesh: mesh.decimate_pro(0.5),
        lambda mesh: mesh.decimate_binned(target_points=100),
        lambda mesh: mesh.subdivide(1),
        lambda mesh: mesh.subdivide_adaptive(),
        lambda mesh: mesh.geodesic(0, 10),
        lambda mesh: mesh.multi_ray_trace([[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]),
        lambda mesh: mesh.boolean_union(pv.Sphere(center=(0.3, 0.0, 0.0))),
    ],
    ids=[
        'decimate',
        'decimate_pro',
        'decimate_binned',
        'subdivide',
        'subdivide_adaptive',
        'geodesic',
        'multi_ray_trace',
        'boolean_union',
    ],
)
def test_triangle_filters_reject_strips(run):
    mesh = _with_strip(pv.Sphere())
    with pytest.raises(NotAllTrianglesError, match='must be all triangles'):
        run(mesh)


def test_remove_points_tuple_rejects_strips():
    mesh = _with_strip(pv.Sphere())
    with (
        pytest.warns(pv.PyVistaDeprecationWarning),
        pytest.raises(NotAllTrianglesError, match='must be all triangles'),
    ):
        mesh.remove_points([0])


def test_extrude():
    arc = pv.CircularArc(pointa=[-1, 0, 0], pointb=[1, 0, 0], center=[0, 0, 0])
    poly = arc.extrude([0, 0, 1], progress_bar=True, capping=True)
    assert poly.n_points
    assert poly.n_cells
    assert np.any(poly.strips)

    n_points_old = arc.n_points
    arc.extrude([0, 0, 1], inplace=True, capping=True)
    assert arc.n_points != n_points_old


def test_extrude_capping_warnings():
    arc = pv.CircularArc(pointa=[-1, 0, 0], pointb=[1, 0, 0], center=[0, 0, 0])
    with pytest.warns(PyVistaFutureWarning, match='default value of the ``capping`` keyword'):
        arc.extrude([0, 0, 1])
    with pytest.warns(PyVistaFutureWarning, match='default value of the ``capping`` keyword'):
        arc.extrude_rotate()


@pytest.mark.parametrize('mesh', [pv.Sphere(), pv.Plane()])
def test_flip_normal_vectors(mesh):
    mesh = mesh.compute_normals()
    flipped = mesh.flip_normal_vectors(inplace=True, progress_bar=True)
    assert flipped is mesh

    flipped = mesh.flip_normal_vectors()
    assert flipped is not mesh

    assert np.allclose(flipped.point_data['Normals'], -mesh.point_data['Normals'])
    assert np.allclose(flipped.cell_data['Normals'], -mesh.cell_data['Normals'])

    # Test ordering is unaffected
    assert np.allclose(flipped.faces, mesh.faces)


@pytest.mark.parametrize('mesh', [pv.Sphere(), pv.Plane()])
def test_flip_faces(mesh):
    flipped = mesh.flip_faces(inplace=True, progress_bar=True)
    assert flipped is mesh

    flipped = mesh.flip_faces()
    assert flipped is not mesh

    assert np.allclose(flipped.regular_faces[0], mesh.regular_faces[0][::-1])

    # Test normals are unaffected
    assert np.allclose(flipped.point_data['Normals'], mesh.point_data['Normals'])


def test_flip_faces_strips_warns():
    mesh = pv.Sphere().strip()
    with pytest.warns(RuntimeWarning, match='does not flip every TRIANGLE_STRIP cell'):
        mesh.flip_faces()


def test_flip_faces_without_even_strips_does_not_warn():
    pv.Sphere().flip_faces()
    pv.Sphere().strip().flip_normal_vectors()
    odd_strip = pv.PolyData(np.random.default_rng(0).random((5, 3)), strips=[5, 0, 1, 2, 3, 4])
    odd_strip.flip_faces()


def test_n_verts():
    mesh = pv.PolyData([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    assert mesh.n_verts == 2


def test_n_lines():
    mesh = pv.Line()
    assert mesh.n_lines == 1


def test_n_faces():
    # Mesh with one face and one line
    mesh = pv.PolyData(
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        faces=[3, 0, 1, 2],
        lines=[2, 0, 1],
    )
    assert mesh.n_cells == 2  # n_faces + n_lines
    assert mesh.n_faces == 1


def test_n_faces_strict_deprecated():
    mesh = pv.PolyData(
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        faces=[3, 0, 1, 2],
        lines=[2, 0, 1],
    )
    with pytest.warns(pv.PyVistaDeprecationWarning, match='`n_faces_strict` is deprecated'):
        assert mesh.n_faces_strict == mesh.n_faces


def test_use_strict_n_faces_removed():
    assert not hasattr(pv.PolyData, 'use_strict_n_faces')
    assert not hasattr(pv.PolyData, '_USE_STRICT_N_FACES')


def test_geodesic_disconnected(sphere, sphere_shifted):
    # the sphere and sphere_shifted are disconnected - no path between them
    combined = sphere + sphere_shifted
    start_vertex = 0
    end_vertex = combined.n_points - 1
    match = f'There is no path between vertices {start_vertex} and {end_vertex}.'

    with pytest.raises(ValueError, match=match):
        combined.geodesic(start_vertex, end_vertex)

    with pytest.raises(ValueError, match=match):
        combined.geodesic_distance(start_vertex, end_vertex)


def test_tetrahedron_regular_faces():
    tetra = pv.Tetrahedron()
    assert np.array_equal(tetra.faces.reshape(-1, 4)[:, 1:], tetra.regular_faces)


@pytest.mark.parametrize('deep', [False, True])
def test_regular_faces(deep):
    points = np.array([[1, 1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, 1]], dtype=float)
    faces = np.array([[0, 1, 2], [1, 3, 2], [0, 2, 3], [0, 3, 1]])
    mesh = pv.PolyData.from_regular_faces(points, faces, deep=deep)
    expected_faces = np.hstack([np.full((len(faces), 1), 3), faces]).astype(pv.ID_TYPE).flatten()
    assert np.array_equal(mesh.faces, expected_faces)
    assert np.array_equal(mesh.regular_faces, faces)
    if _SUPPORTS_FIXED_SIZE_STORAGE:
        assert mesh.GetPolys().IsStorageFixedSize()


def test_set_regular_faces():
    mesh = pv.Tetrahedron()
    flipped_faces = mesh.regular_faces[:, ::-1]
    mesh.regular_faces = flipped_faces
    assert np.array_equal(mesh.regular_faces, flipped_faces)


def test_empty_regular_faces():
    mesh = pv.PolyData()
    assert np.array_equal(mesh.regular_faces, np.array([], dtype=pv.ID_TYPE))


def test_regular_faces_mutable():
    points = [[1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, 1.0]]
    faces = [[0, 1, 2]]
    mesh = pv.PolyData.from_regular_faces(points, faces)
    mesh.regular_faces[0, 2] = 3
    assert np.array_equal(mesh.faces, [3, 0, 1, 3])


@pytest.mark.needs_vtk_version((9, 5, 0), reason='Merge order changed')
def test_regular_faces_raises():
    tri = pv.examples.cells.Triangle().extract_surface(algorithm=None)
    quad = pv.examples.cells.Quadrilateral().extract_surface(algorithm=None)

    mesh = tri + quad
    match = (
        'Cell array does not have regular cells. '
        'Multiple cell sizes detected with different number of points: [3, 4]'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        _ = mesh.regular_faces

    mesh = tri + quad + quad + quad
    match = (
        'Mesh does not have regular faces. '
        'Multiple face sizes detected with different number of points: [3, 4]'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        _ = mesh.regular_faces


def _assert_irregular_faces_equal(faces, expected):
    assert len(faces) == len(expected)
    assert all(map(np.array_equal, faces, expected))


def test_irregular_faces():
    points = [(1, 1, 0), (-1, 1, 0), (-1, -1, 0), (1, -1, 0), (0, 0, 1.61)]
    faces = [(0, 1, 2, 3), (0, 3, 4), (0, 4, 1), (3, 2, 4), (2, 1, 4)]
    expected_faces = [4, 0, 1, 2, 3, 3, 0, 3, 4, 3, 0, 4, 1, 3, 3, 2, 4, 3, 2, 1, 4]
    mesh = pv.PolyData.from_irregular_faces(points, faces)
    assert np.array_equal(mesh.faces, expected_faces)
    _assert_irregular_faces_equal(mesh.irregular_faces, expected=faces)


def test_set_irregular_faces():
    mesh = pv.Pyramid().extract_surface(algorithm=None)
    flipped_faces = tuple(f[::-1] for f in mesh.irregular_faces)
    mesh.irregular_faces = flipped_faces
    _assert_irregular_faces_equal(mesh.irregular_faces, flipped_faces)


def test_empty_irregular_faces():
    mesh = pv.PolyData()
    assert mesh.irregular_faces == ()


def test_irregular_faces_mutable():
    points = [(1, 1, 0), (-1, 1, 0), (-1, -1, 0), (1, -1, 0), (0, 0, 1.61)]
    faces = [(0, 1, 2, 3), (0, 3, 4), (0, 4, 1), (3, 2, 4), (2, 1, 4)]
    mesh = pv.PolyData.from_irregular_faces(points, faces)
    mesh.irregular_faces[0][0] = 4
    expected = [(4, 1, 2, 3), *faces[1:]]
    _assert_irregular_faces_equal(mesh.irregular_faces, expected)


@pytest.mark.parametrize('inplace', [True, False])
def test_merge_points(inplace):
    mesh = pv.Cylinder(resolution=4)
    assert mesh.n_points == 8 * 2
    output = mesh.merge_points(inplace=inplace)
    assert output.n_points == 8
    assert isinstance(mesh, pv.PolyData)
    assert (mesh is output) == inplace


def test_offset_array():
    # Private, but geovista reads it, so removing it breaks the integration tests.
    # It still works while deprecated in favour of `face_offsets`.
    mesh = pv.PolyData.from_regular_faces(np.zeros((4, 3)), [[0, 1, 2], [1, 2, 3]])
    with pytest.warns(pv.PyVistaDeprecationWarning, match='`PolyData.face_offsets`'):
        assert np.array_equal(mesh._offset_array, [0, 3, 6])
