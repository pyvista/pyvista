from __future__ import annotations

import itertools
import re
from typing import TYPE_CHECKING
import warnings

from hypothesis import given
from hypothesis import strategies as st
import numpy as np
import pytest

import pyvista as pv
from tests.conftest import _get_module_functions

if TYPE_CHECKING:
    from collections.abc import ItemsView
    from types import FunctionType


def pytest_generate_tests(metafunc):
    """Generate parametrized tests."""
    if 'geometric_obj_test_case' in metafunc.fixturenames:
        functions = _generate_geometric_object_functions()
        ids = [name for name, _ in functions]
        metafunc.parametrize('geometric_obj_test_case', functions, ids=ids)


def _generate_geometric_object_functions() -> ItemsView[str, FunctionType]:
    """Generate a list of geometric or parametric object functions which have a direction."""
    geo_functions = _get_module_functions(pv.core.geometric_objects)
    para_functions = _get_module_functions(pv.core.parametric_objects)
    functions: dict[str, FunctionType] = {**geo_functions, **para_functions}
    return {name: func for name, func in functions.items() if name[0].isupper()}.items()


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_geometric_objects_points_dtype(geometric_obj_test_case, dtype):
    """Every geometric and parametric object honors the global points dtype."""
    name, func = geometric_obj_test_case

    # Add required args if needed
    kwargs = {}
    if name == 'CircularArc':
        kwargs['center'] = (0, 0, 0)
        kwargs['pointa'] = (1, 0, 0)
        kwargs['pointb'] = (0, 1, 0)
    elif name == 'CircularArcFromNormal':
        kwargs['center'] = (0, 0, 0)
    elif name in ['KochanekSpline', 'Spline']:
        kwargs['points'] = np.eye(3)
    elif name == 'Text3D':
        kwargs['string'] = 'Text3D'

    pv.global_config.points_dtype = dtype
    with warnings.catch_warnings():
        # A few of these are built from VTK algorithms that only generate single
        # precision; they warn under 'float64' but still come back float64
        warnings.simplefilter('ignore', pv.PrecisionWarning)
        obj = func(**kwargs)
    assert obj.points.dtype == np.dtype(dtype)


@given(points=st.lists(elements=st.integers(-100, 100)))
def test_pyramid_raises(points):
    shape = r'has shape \(\d+,\) which is not allowed\. Shape must be one of \[3, \(-1, 3\)\]\.'
    length = r'must have a length equal to any of: 5\. Got length 1 instead\.'
    match = rf'^points ({shape}|{length})$'
    with pytest.raises(ValueError, match=match):
        pv.Pyramid(points=points)


def test_pyramid_raises_length():
    match = re.escape('points must have a length equal to any of: 5. Got length 4 instead.')
    with pytest.raises(ValueError, match=match):
        pv.Pyramid(points=[[0.0, 0.0, 0.0]] * 4)


@given(points=st.lists(elements=st.integers(-100, 100)))
def test_triangle_raises(points):
    shape = r'has shape \(\d+,\) which is not allowed\. Shape must be one of \[3, \(-1, 3\)\]\.'
    length = r'must have a length equal to any of: 3\. Got length 1 instead\.'
    match = rf'^points ({shape}|{length})$'
    with pytest.raises(ValueError, match=match):
        pv.Triangle(points=points)


def test_triangle_raises_length():
    match = re.escape('points must have a length equal to any of: 3. Got length 4 instead.')
    with pytest.raises(ValueError, match=match):
        pv.Triangle(points=[[0.0, 0.0, 0.0]] * 4)


@given(points=st.lists(elements=st.integers(-100, 100)))
def test_quadrilateral_raises(points):
    shape = r'has shape \(\d+,\) which is not allowed\. Shape must be one of \[3, \(-1, 3\)\]\.'
    length = r'must have a length equal to any of: 4\. Got length 1 instead\.'
    match = rf'^points ({shape}|{length})$'
    with pytest.raises(ValueError, match=match):
        pv.Quadrilateral(points=points)


def test_quadrilateral_raises_length():
    match = re.escape('points must have a length equal to any of: 4. Got length 3 instead.')
    with pytest.raises(ValueError, match=match):
        pv.Quadrilateral(points=[[0.0, 0.0, 0.0]] * 3)


def test_cylinder():
    surf = pv.Cylinder(center=[0, 10, 0], direction=[1, 1, 1], radius=1, height=5)
    assert np.any(surf.points)
    assert np.any(surf.faces)


def test_cylinder_structured():
    cyl = pv.CylinderStructured()
    assert np.any(cyl.points)
    assert np.any(cyl.n_cells)

    match = 'must all be greater than 0.0'
    with pytest.raises(ValueError, match=match):
        _ = pv.CylinderStructured(radius=[0.0, 1.0])
    match = 'must be sorted in strict ascending order'
    with pytest.raises(ValueError, match=match):
        _ = pv.CylinderStructured(radius=[1.0, 0.5])


@pytest.mark.parametrize('scale', [None, 2.0, 4, 'auto'])
def test_arrow(scale):
    surf = pv.Arrow(start=[0, 0, 0], direction=[1, 1, 1], scale=scale)
    assert np.any(surf.points)
    assert np.any(surf.faces)


@pytest.mark.parametrize('scale', [np.float32(2.0), np.int64(2), [2.0]])
def test_arrow_scale_array_like(scale):
    surf = pv.Arrow(scale=scale)
    assert np.allclose(surf.points, pv.Arrow(scale=2.0).points)


@pytest.mark.parametrize(
    ('scale', 'error_type', 'match'),
    [
        ('badarg', TypeError, 'scale must have real numbers.'),
        (True, TypeError, 'scale must have real numbers.'),
        (np.nan, ValueError, 'scale must have finite values.'),
    ],
)
def test_arrow_raises_error(scale, error_type, match):
    with pytest.raises(error_type, match=re.escape(match)):
        pv.Arrow(start=[0, 0, 0], direction=[1, 1, 1], scale=scale)


def test_sphere():
    surf = pv.Sphere()
    assert np.any(surf.points)
    assert np.any(surf.faces)


@pytest.mark.parametrize(
    'expected',
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]],
)
def test_sphere_direction_points(expected):
    # from south pole to north pole
    north_pole = pv.Sphere(direction=expected, start_phi=0, end_phi=0).points[0]
    south_pole = pv.Sphere(direction=expected, start_phi=180, end_phi=180).points[0]
    actual = north_pole - south_pole
    assert np.array_equal(expected, actual)


# test_sphere_phi and test_sphere_theta are similar to ones for SolidSphere
def test_sphere_phi():
    atol = 1e-16
    north_hemisphere = pv.Sphere(start_phi=0, end_phi=90)
    assert np.all(north_hemisphere.points[:, 2] >= -atol)  # north is above XY plane
    south_hemisphere = pv.Sphere(start_phi=90, end_phi=180)
    assert np.all(south_hemisphere.points[:, 2] <= atol)  # south is below XY plane


def test_sphere_theta():
    atol = 1e-16

    quadrant1 = pv.Sphere(start_theta=0, end_theta=90)
    assert np.all(quadrant1.points[:, 0] >= -atol)  # +X
    assert np.all(quadrant1.points[:, 1] >= -atol)  # +Y

    quadrant2 = pv.Sphere(start_theta=90, end_theta=180)
    assert np.all(quadrant2.points[:, 0] <= atol)  # -X
    assert np.all(quadrant2.points[:, 1] >= -atol)  # +Y

    quadrant3 = pv.Sphere(start_theta=180, end_theta=270)
    assert np.all(quadrant3.points[:, 0] <= atol)  # -X
    assert np.all(quadrant3.points[:, 1] <= atol)  # -Y

    quadrant4 = pv.Sphere(start_theta=270, end_theta=360)
    assert np.all(quadrant4.points[:, 0] >= -atol)  # +X
    assert np.all(quadrant4.points[:, 1] <= atol)  # -Y


def test_sphere_texture_coordinates():
    sphere = pv.Sphere(texture_coordinates=False)
    assert sphere.active_texture_coordinates is None
    assert sphere.n_open_edges == 0

    phi_resolution = 30
    sphere = pv.Sphere(
        texture_coordinates=True, tessellation='phi_theta', phi_resolution=phi_resolution
    )
    assert sphere.point_data.active_texture_coordinates_name == 'Texture Coordinates'
    assert sphere.n_open_edges == (phi_resolution - 1) * 2

    phi_resolution = 50
    sphere = pv.Sphere(
        texture_coordinates=True, tessellation='phi_theta', phi_resolution=phi_resolution
    )
    assert sphere.n_open_edges == (phi_resolution - 1) * 2

    match = 'Texture coordinates are not supported for partial spheres'
    with pytest.raises(ValueError, match=match):
        _ = pv.Sphere(texture_coordinates=True, start_phi=1)
    with pytest.raises(ValueError, match=match):
        _ = pv.Sphere(texture_coordinates=True, start_theta=1)


def test_sphere_tessellation():
    sphere = pv.Sphere(tessellation='triangle')
    assert sphere.distinct_cell_types == {pv.CellType.TRIANGLE}
    assert sphere.n_cells == 1680
    assert sphere.n_open_edges == 0

    sphere = pv.Sphere(tessellation='phi_theta')
    assert sphere.distinct_cell_types == {pv.CellType.TRIANGLE, pv.CellType.QUAD}
    assert sphere.n_cells == 870
    assert sphere.n_open_edges == 0


def test_solid_sphere():
    sphere = pv.SolidSphere()
    assert isinstance(sphere, pv.UnstructuredGrid)
    assert np.any(sphere.points)

    # make sure cell creation gives positive volume.
    volumes = sphere.compute_cell_sizes(length=False, area=False)['Volume']
    assert np.all(volumes > 0)
    sphere = pv.SolidSphere(radius_resolution=5, theta_resolution=100, phi_resolution=100)
    assert sphere.volume == pytest.approx(4.0 / 3.0 * np.pi * 0.5**3, rel=1e-3)


def test_structured_sphere():
    sphere = pv.StructuredSphere()
    assert isinstance(sphere, pv.StructuredGrid)
    assert sphere.dimensions == (1, 30, 31)
    assert sphere.points.dtype == np.float64
    assert sphere.n_cells == 870
    assert sphere.distinct_cell_types == {pv.CellType.QUAD}
    assert np.allclose(np.linalg.norm(sphere.points, axis=1), 0.5)

    assert sphere.point_data.keys() == []
    assert sphere.cell_data.keys() == []


def test_structured_sphere_resolution():
    sphere = pv.StructuredSphere(theta_resolution=20, phi_resolution=10)
    # The theta dimension has an extra point for the seam
    assert sphere.dimensions == (1, 10, 21)


def test_structured_sphere_radius_sequence():
    radius = np.linspace(1.0, 2.0, 5)
    sphere = pv.StructuredSphere(radius=radius, theta_resolution=100, phi_resolution=100)
    assert sphere.dimensions == (5, 100, 101)
    assert sphere.distinct_cell_types == {pv.CellType.HEXAHEDRON}

    # Cells must not be inverted
    expected = 4.0 / 3.0 * np.pi * (radius[-1] ** 3 - radius[0] ** 3)
    assert sphere.volume == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize(
    ('start_phi', 'end_phi', 'start_theta', 'end_theta'), [(0, 180, 0, 360), (30, 150, 90, 270)]
)
def test_structured_sphere_matches_solid_sphere(start_phi, end_phi, start_theta, end_theta):
    # The docstring claims the two tessellate identically at the same resolutions
    kwargs = dict(
        theta_resolution=8,
        phi_resolution=5,
        start_phi=start_phi,
        end_phi=end_phi,
        start_theta=start_theta,
        end_theta=end_theta,
    )
    structured = pv.StructuredSphere(radius=np.linspace(0.25, 0.5, 3), **kwargs)
    solid = pv.SolidSphere(inner_radius=0.25, outer_radius=0.5, radius_resolution=3, **kwargs)
    assert structured.n_cells == solid.n_cells
    assert structured.volume == pytest.approx(solid.volume)


def test_structured_sphere_angles():
    sphere = pv.StructuredSphere(start_theta=90, end_theta=270, start_phi=30, end_phi=150)
    assert sphere.dimensions == (1, 30, 31)
    assert sphere.bounds.x_max == pytest.approx(0.0, abs=1e-8)
    assert sphere.bounds.z_max == pytest.approx(0.5 * np.cos(np.deg2rad(30)))

    # Shifting theta by a full turn rotates the sphere
    shifted = pv.StructuredSphere(start_theta=180, end_theta=540)
    expected = pv.StructuredSphere().rotate_z(180)
    assert np.allclose(shifted.points, expected.points)


def test_structured_sphere_center_direction():
    center = (1.0, 2.0, 3.0)
    sphere = pv.StructuredSphere(center=center, direction=(0.0, 1.0, 0.0))
    assert np.allclose(sphere.center, center)
    # North pole is along `direction`
    assert np.allclose(sphere.points[0], np.array(center) + np.array([0.0, 0.5, 0.0]))


def test_structured_sphere_seam():
    sphere = pv.StructuredSphere()
    seam = sphere.extract_feature_edges(
        boundary_edges=True, non_manifold_edges=False, feature_edges=False, manifold_edges=False
    )
    # Seam is on the +x axis
    expected = pv.BoundsTuple(x_min=0.0, x_max=0.5, y_min=0.0, y_max=0.0, z_min=-0.5, z_max=0.5)
    assert np.allclose(seam.bounds, expected, atol=1e-3)


def test_structured_sphere_raises():
    with pytest.raises(ValueError, match=re.escape('radius values must all be greater than 0.0')):
        pv.StructuredSphere(radius=0.0)
    with pytest.raises(ValueError, match='must be sorted in strict ascending order'):
        pv.StructuredSphere(radius=[2.0, 1.0])
    with pytest.raises(ValueError, match='start_phi values must all be greater than'):
        pv.StructuredSphere(start_phi=-1)
    with pytest.raises(ValueError, match='end_phi values must all be less than'):
        pv.StructuredSphere(end_phi=181)
    with pytest.raises(ValueError, match=r'end_phi \(0\) must be greater than start_phi \(0\)'):
        pv.StructuredSphere(start_phi=0, end_phi=0)
    match = r'end_theta \(400\) must be greater than start_theta \(0\) and within 360 degrees'
    with pytest.raises(ValueError, match=match):
        pv.StructuredSphere(start_theta=0, end_theta=400)
    with pytest.raises(ValueError, match='theta_resolution values must all be greater than'):
        pv.StructuredSphere(theta_resolution=0)
    with pytest.raises(ValueError, match='phi_resolution values must all be greater than'):
        pv.StructuredSphere(phi_resolution=1)
    with pytest.raises(ValueError, match='theta_resolution must have integer-like values'):
        pv.StructuredSphere(theta_resolution=2.5)
    with pytest.raises(TypeError, match='start_theta must have real numbers'):
        pv.StructuredSphere(start_theta='a')


def test_solid_sphere_hollow():
    sphere = pv.SolidSphere(
        outer_radius=1.0,
        inner_radius=0.5,
        radius_resolution=5,
        theta_resolution=100,
        phi_resolution=100,
    )
    assert sphere.volume == pytest.approx(4.0 / 3.0 * np.pi * (1.0**3 - 0.5**3), rel=1e-3)


def test_solid_sphere_generic():
    radius_resolution = 5
    theta_resolution = 11
    phi_resolution = 13
    sphere = pv.SolidSphere(
        radius_resolution=radius_resolution,
        theta_resolution=theta_resolution,
        phi_resolution=phi_resolution,
    )
    sphere_seq = pv.SolidSphereGeneric(
        radius=np.linspace(0, 0.5, radius_resolution),
        theta=np.linspace(0, 360, theta_resolution + 1),
        phi=np.linspace(0, 180, phi_resolution),
    )
    assert sphere == sphere_seq


@pytest.mark.parametrize(
    ('kwargs', 'n_points', 'cells', 'celltypes'),
    [
        (
            dict(radius=[0.25, 0.5], theta=[0, 180, 360], phi=[45, 135]),
            8,
            [8, 0, 2, 3, 1, 4, 6, 7, 5, 8, 1, 3, 2, 0, 5, 7, 6, 4],
            [pv.CellType.HEXAHEDRON] * 2,
        ),
        (
            dict(radius=[0, 0.5], theta=[0, 180, 360], phi=[0, 60, 120, 180]),
            7,
            [
                4,
                0,
                1,
                3,
                4,
                4,
                0,
                1,
                4,
                3,
                4,
                0,
                2,
                6,
                5,
                4,
                0,
                2,
                5,
                6,
                5,
                3,
                4,
                6,
                5,
                0,
                5,
                4,
                3,
                5,
                6,
                0,
            ],
            [pv.CellType.TETRA] * 4 + [pv.CellType.PYRAMID] * 2,
        ),
        (
            dict(radius=[0.25, 0.5], theta=[0, 120, 240, 360], phi=[0, 90]),
            8,
            [6, 0, 2, 3, 1, 5, 6, 6, 0, 3, 4, 1, 6, 7, 6, 0, 4, 2, 1, 7, 5],
            [pv.CellType.WEDGE] * 3,
        ),
    ],
)
def test_solid_sphere_generic_cell_order(kwargs, n_points, cells, celltypes):
    # Pin the exact point and cell ordering of the generic solid sphere
    sphere = pv.SolidSphereGeneric(**kwargs)
    if pv.vtk_version_info < (9, 7) and celltypes[0] == pv.CellType.WEDGE:
        # Wedge points 1,2 and 4,5 are swapped for older VTK
        cells = np.array(cells).reshape(-1, 7)[:, [0, 1, 3, 2, 4, 6, 5]].ravel().tolist()
    assert sphere.n_points == n_points
    assert sphere.cells.tolist() == cells
    assert sphere.celltypes.tolist() == celltypes


def test_solid_sphere_theta_start_end():
    sphere = pv.SolidSphere(
        start_theta=0,
        end_theta=180,
        radius_resolution=5,
        theta_resolution=100,
        phi_resolution=100,
    )
    assert sphere.volume == pytest.approx(4.0 / 3.0 * np.pi * 0.5**3 / 2, rel=1e-3)

    sphere = pv.SolidSphere(
        start_theta=180,
        end_theta=360,
        radius_resolution=5,
        theta_resolution=100,
        phi_resolution=100,
    )
    assert sphere.volume == pytest.approx(4.0 / 3.0 * np.pi * 0.5**3 / 2, rel=1e-3)

    sphere = pv.SolidSphere(
        start_theta=90,
        end_theta=120,
        radius_resolution=5,
        theta_resolution=100,
        phi_resolution=100,
    )
    assert sphere.volume == pytest.approx(4.0 / 3.0 * np.pi * 0.5**3 / 12, rel=1e-3)


def test_solid_sphere_phi_start_end():
    exp_sphere_volume = 4.0 / 3.0 * np.pi * 0.5**3

    sphere = pv.SolidSphere(
        start_phi=0,
        end_phi=90,
        radius_resolution=5,
        theta_resolution=100,
        phi_resolution=100,
    )
    assert sphere.volume == pytest.approx(exp_sphere_volume / 2, rel=1e-3)

    sphere = pv.SolidSphere(
        start_phi=90,
        end_phi=180,
        radius_resolution=5,
        theta_resolution=100,
        phi_resolution=100,
    )
    assert sphere.volume == pytest.approx(exp_sphere_volume / 2, rel=1e-3)

    sphere = pv.SolidSphere(
        start_phi=45,
        end_phi=135,
        radius_resolution=5,
        theta_resolution=100,
        phi_resolution=100,
    )

    hcone = 0.5 * np.sin(np.pi / 4)
    vcone = np.pi / 3 * hcone**3
    hcap = 0.5 - hcone
    vcap = np.pi / 3 * hcap**2 * (3 * 0.5 - hcap)

    assert sphere.volume == pytest.approx(exp_sphere_volume - 2 * (vcone + vcap), rel=1e-3)


def test_solid_sphere_resolution_edge_cases():
    sphere = pv.SolidSphere(radius_resolution=2)
    assert sphere.volume > 0

    sphere = pv.SolidSphere(radius_resolution=2, inner_radius=0.1)
    assert sphere.volume > 0

    sphere = pv.SolidSphere(theta_resolution=2, start_theta=45, end_theta=90)
    assert sphere.volume > 0

    sphere = pv.SolidSphere(phi_resolution=2, start_phi=45, end_phi=90)
    assert sphere.volume > 0


def test_solid_sphere_resolution_errors():
    with pytest.raises(ValueError, match='minimum radius cannot be negative'):
        pv.SolidSphere(inner_radius=-1)
    with pytest.raises(ValueError, match='max theta and min theta must be within 360 degrees'):
        pv.SolidSphere(start_theta=-1)
    with pytest.raises(ValueError, match='minimum phi cannot be negative'):
        pv.SolidSphere(start_phi=-1)
    with pytest.raises(ValueError, match='max theta and min theta must be within 360 degrees'):
        pv.SolidSphere(end_theta=370)
    with pytest.raises(ValueError, match='maximum phi cannot be > 180'):
        pv.SolidSphere(end_phi=190)
    with pytest.raises(
        ValueError,
        match=re.escape('max theta and min theta must be within 2 * np.pi'),
    ):
        pv.SolidSphere(end_theta=2.1 * np.pi, radians=True)
    with pytest.raises(ValueError, match=r'maximum phi cannot be > np.pi'):
        pv.SolidSphere(end_phi=1.1 * np.pi, radians=True)

    match = (
        'radius with 3 elements must be sorted in strict ascending order. '
        'Got:\n    array([ 0, 10,  1])'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.SolidSphereGeneric(radius=(0, 10, 1))
    match = (
        'theta with 3 elements must be sorted in strict ascending order. '
        'Got:\n    array([  0, 180,  90])'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.SolidSphereGeneric(theta=(0, 180, 90))
    match = (
        'phi with 3 elements must be sorted in strict ascending order. '
        'Got:\n    array([  0, 180,  90])'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.SolidSphereGeneric(phi=(0, 180, 90))

    match = 'radius_resolution values must all be greater than or equal to 2.0.'
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.SolidSphere(radius_resolution=1)
    match = 'theta_resolution values must all be greater than or equal to 1.0.'
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.SolidSphere(theta_resolution=0)
    match = 'phi_resolution values must all be greater than or equal to 2.0.'
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.SolidSphere(phi_resolution=1)
    match = 'theta_resolution must have real numbers.'
    with pytest.raises(TypeError, match=re.escape(match)):
        pv.SolidSphere(theta_resolution=True)

    match = 'radius must have a minimum length of 2. Got length 1 instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.SolidSphereGeneric(radius=[1])
    match = 'theta must have a minimum length of 2. Got length 1 instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.SolidSphereGeneric(theta=[1])
    match = 'phi must have a minimum length of 2. Got length 1 instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.SolidSphereGeneric(phi=[1])
    match = 'radius must have real numbers.'
    with pytest.raises(TypeError, match=re.escape(match)):
        pv.SolidSphereGeneric(radius=[False, True])


def test_solid_sphere_float_resolution():
    expected = pv.SolidSphere(radius_resolution=3, theta_resolution=4, phi_resolution=5)
    actual = pv.SolidSphere(radius_resolution=3.0, theta_resolution=4.0, phi_resolution=5.0)
    assert actual == expected


# test_solid_sphere_phi and test_solid_sphere_theta are similar to ones for Sphere
def test_solid_sphere_phi():
    atol = 1e-16
    north_hemisphere = pv.SolidSphere(start_phi=0, end_phi=90)
    assert np.all(north_hemisphere.points[:, 2] >= -atol)  # north is above XY plane
    south_hemisphere = pv.SolidSphere(start_phi=90, end_phi=180)
    assert np.all(south_hemisphere.points[:, 2] <= atol)  # south is below XY plane


def test_solid_sphere_theta():
    atol = 1e-16

    quadrant1 = pv.SolidSphere(start_theta=0, end_theta=90)
    assert np.all(quadrant1.points[:, 0] >= -atol)  # +X
    assert np.all(quadrant1.points[:, 1] >= -atol)  # +Y

    quadrant2 = pv.SolidSphere(start_theta=90, end_theta=180)
    assert np.all(quadrant2.points[:, 0] <= atol)  # -X
    assert np.all(quadrant2.points[:, 1] >= -atol)  # +Y

    quadrant3 = pv.SolidSphere(start_theta=180, end_theta=270)
    assert np.all(quadrant3.points[:, 0] <= atol)  # -X
    assert np.all(quadrant3.points[:, 1] <= atol)  # -Y

    quadrant4 = pv.SolidSphere(start_theta=270, end_theta=360)
    assert np.all(quadrant4.points[:, 0] >= -atol)  # +X
    assert np.all(quadrant4.points[:, 1] <= atol)  # -Y


def test_solid_sphere_radians():
    deg = pv.SolidSphere()
    rad = pv.SolidSphere(radians=True)
    assert np.allclose(deg.points, rad.points)

    deg = pv.SolidSphere(start_theta=15, end_theta=180, start_phi=30, end_phi=90)
    rad = pv.SolidSphere(
        start_theta=np.deg2rad(15),
        end_theta=np.deg2rad(180),
        start_phi=np.deg2rad(30),
        end_phi=np.deg2rad(90),
        radians=True,
    )
    assert np.allclose(deg.points, rad.points)

    deg = pv.SolidSphereGeneric()
    rad = pv.SolidSphereGeneric(radians=True)
    assert np.allclose(deg.points, rad.points)

    theta = np.linspace(15, 180, 30)
    phi = np.linspace(30, 90, 30)
    deg = pv.SolidSphereGeneric(theta=theta, phi=phi)
    rad = pv.SolidSphereGeneric(theta=np.deg2rad(theta), phi=np.deg2rad(phi), radians=True)
    assert np.allclose(deg.points, rad.points)


def test_solid_sphere_theta_range():
    reference = pv.SolidSphere(start_theta=15, end_theta=105)
    pos = pv.SolidSphere(start_theta=15 + 720, end_theta=105 + 720)
    assert np.allclose(reference.points, pos.points)

    both_sides = pv.SolidSphere(start_theta=-45, end_theta=45)
    assert np.isclose(reference.volume, both_sides.volume)


def test_solid_sphere_tol_radius():
    solid_sphere = pv.SolidSphere(inner_radius=1e-5)
    assert np.array_equal(solid_sphere.points[0, :], [0.0, 0.0, 1.0e-5])

    solid_sphere = pv.SolidSphere(inner_radius=1e-10)
    assert np.array_equal(solid_sphere.points[0, :], [0.0, 0.0, 0.0])

    solid_sphere = pv.SolidSphere(inner_radius=1e-10, tol_radius=1e-11)
    assert np.array_equal(solid_sphere.points[0, :], [0.0, 0.0, 1.0e-10])


@pytest.mark.parametrize('radians', [True, False])
def test_solid_sphere_tol_angle(radians):
    max_phi = np.pi if radians else 180.0

    # when phi point not on axis, it is skipped in point ordering
    # When radius_resolution=2, there are a maximum of two axis points
    solid_sphere = pv.SolidSphere(start_phi=1e-3, radius_resolution=2, radians=radians)
    # start_phi is greater than tol, so the positive axis point is skipped
    assert np.allclose(solid_sphere.points[1, :], [0.0, 0.0, -0.5])
    # when end_phi is greater than tol, the negative axis point is skipped
    # that next points is above the z axis
    solid_sphere = pv.SolidSphere(end_phi=max_phi - 1e-3, radius_resolution=2, radians=radians)
    assert solid_sphere.points[2, 2] > 0.0

    solid_sphere = pv.SolidSphere(
        start_phi=1e-3,
        radius_resolution=2,
        radians=radians,
        tol_angle=1e-2,
    )
    # Positive axis point is there, but it is now slightly offset.
    assert np.allclose(solid_sphere.points[1, :], [0.0, 0.0, 0.5], atol=1e-3)
    # Negative axis point is there
    solid_sphere = pv.SolidSphere(
        end_phi=max_phi - 1e-3,
        radius_resolution=2,
        radians=radians,
        tol_angle=1e-2,
    )
    assert np.allclose(solid_sphere.points[2, :], [0.0, 0.0, -0.5], atol=1e-3)

    # When theta is not detected to overlap it will result in more points
    reference = pv.SolidSphere(radians=radians)
    solid_sphere = pv.SolidSphere(start_theta=1e-3, radians=radians)
    assert solid_sphere.n_points > reference.n_points
    solid_sphere = pv.SolidSphere(start_theta=1e-3, radians=radians, tol_angle=1e-1)
    assert solid_sphere.n_points == reference.n_points


def test_plane():
    surf = pv.Plane()
    assert np.any(surf.points)
    assert np.any(surf.faces)
    assert np.array_equal(surf.center, (0, 0, 0))


@pytest.mark.parametrize(
    'expected',
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]],
)
def test_plane_direction(expected):
    surf = pv.Plane(direction=expected)
    actual = surf.point_normals[0]
    assert np.array_equal(actual, expected)


def test_plane_size():
    i_sz = 2
    j_sz = 3
    surf = pv.Plane(i_size=i_sz, j_size=j_sz)
    assert np.array_equal(surf.bounds, (-i_sz / 2, i_sz / 2, -j_sz / 2, j_sz / 2, 0.0, 0.0))


def test_line():
    pointa = (0, 0, 0)
    pointb = (10, 1.0, 3)

    line = pv.Line(pointa, pointb)
    assert line.n_points == 2
    assert line.n_cells == 1
    line = pv.Line(pointa, pointb, resolution=10)
    assert line.n_points == 11
    assert line.n_cells == 1
    assert pv.Line(pointa, pointb, resolution=10.0).n_points == 11

    line = pv.Line(np.array([[1.0], [0.0], [0.0]]), (1.0, 0.0, 3.0), resolution=3)
    assert np.allclose(line['Distance'], [0.0, 1.0, 2.0, 3.0])

    with pytest.raises(ValueError):  # noqa: PT011
        pv.Line(pointa, pointb, resolution=-1)

    with pytest.raises(ValueError, match='resolution must have integer-like values'):
        pv.Line(pointa, pointb, resolution=0.1)

    match = (
        'pointa has shape (2,) which is not allowed. Shape must be one of [(3,), (1, 3), (3, 1)].'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.Line((0, 0), pointb)

    match = (
        'pointb has shape (2,) which is not allowed. Shape must be one of [(3,), (1, 3), (3, 1)].'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.Line(pointa, (10, 1.0))


def test_multiple_lines():
    points = np.array([[0, 0, 0], [1, 1, 0], [2, 2, 2], [3, 3, 0]])
    multiple_lines = pv.MultipleLines(points=points)
    assert multiple_lines.n_points == 4
    assert multiple_lines.n_cells == 1

    points = np.array([[0, 0, 0], [1, 1 * np.sqrt(3), 0], [2, 0, 0], [3, 3 * np.sqrt(3), 0]])
    multiple_lines = pv.MultipleLines(points=points)

    with pytest.raises(ValueError):  # noqa: PT011
        pv.MultipleLines(points[:, :1])

    with pytest.raises(ValueError):  # noqa: PT011
        pv.MultipleLines(points[0, :])


def test_tube():
    pointa = (0, 0, 0)
    pointb = (10, 1.0, 3)

    tube = pv.Tube(n_sides=3)
    assert tube.n_points == 6
    assert tube.n_cells == 3
    tube = pv.Tube(pointa=pointa, pointb=pointb, resolution=10)
    assert tube.n_points == 165
    assert tube.n_cells == 15

    with pytest.raises(ValueError):  # noqa: PT011
        pv.Tube(pointa=pointa, pointb=pointb, resolution=-1)

    with pytest.raises(ValueError, match='resolution must have integer-like values'):
        pv.Tube(pointa=pointa, pointb=pointb, resolution=0.1)

    match = (
        'pointa has shape (2,) which is not allowed. Shape must be one of [(3,), (1, 3), (3, 1)].'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.Tube(pointa=(0, 0), pointb=pointb)

    match = (
        'pointb has shape (2,) which is not allowed. Shape must be one of [(3,), (1, 3), (3, 1)].'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.Tube(pointa=pointa, pointb=(10, 1.0))


@pytest.mark.parametrize('capping', [True, False])
def test_tube_capping(capping: bool):
    # Clean due to duplicated points at the cylinder end borders.
    tube: pv.PolyData = pv.Tube(capping=capping).clean().triangulate()
    assert tube.is_manifold is capping


def test_capsule():
    capsule = pv.Capsule()
    assert np.any(capsule.points)
    assert np.any(capsule.faces)


# https://github.com/pyvista/pyvista/pull/6119
@pytest.mark.parametrize('center', [(4, 5, 6), (1, 1, 1)])
@pytest.mark.parametrize('direction', [(0, 1, -1), (1, 1, 0)])
def test_capsule_center(center, direction):
    capsule = pv.Capsule(center=center, direction=direction)
    cylinder = pv.Cylinder(center=center, direction=direction)
    assert np.allclose(capsule.center, cylinder.center)


def test_cube():
    cube = pv.Cube()
    assert np.any(cube.points)
    assert np.any(cube.faces)
    bounds = (1.0, 3.0, 5.0, 6.0, 7.0, 8.0)
    cube = pv.Cube(bounds=bounds)
    assert np.any(cube.points)
    assert np.any(cube.faces)
    assert np.allclose(cube.bounds, bounds)

    assert 'Normals' in cube.point_data.keys()
    normals = cube.point_data['Normals']
    expected = 0.57735026
    assert np.allclose(np.abs(normals), expected)


@pytest.mark.parametrize(('points_dtype'), (['float32', 'float64', 'invalid']))
def test_cube_points_dtype(points_dtype):
    if points_dtype in ['float32', 'float64']:
        cube = pv.Cube(points_dtype=points_dtype)
        assert cube.points.dtype == points_dtype
    else:
        with pytest.raises(ValueError, match="points_dtype 'invalid' is not valid"):
            _ = pv.Cube(points_dtype=points_dtype)


@pytest.mark.parametrize('source', [pv.Cube, pv.CubeSource, pv.CubeFacesSource])
def test_point_dtype_deprecated(source):
    match = r'`point_dtype` is deprecated\. Use `points_dtype` instead'
    with pytest.warns(pv.PyVistaDeprecationWarning, match=match):
        source(point_dtype='float64')

    # the message points at the global as well as the new name
    with pytest.warns(pv.PyVistaDeprecationWarning, match='pyvista.global_config.points_dtype'):
        source(point_dtype='float64')

    with pytest.raises(TypeError, match='not both'):
        source(point_dtype='float64', points_dtype='float64')


def test_point_dtype_deprecated_property():
    src = pv.CubeSource(points_dtype='float64')
    match = r'`point_dtype` is deprecated'
    with pytest.warns(pv.PyVistaDeprecationWarning, match=match):
        assert src.point_dtype == 'float64'
    with pytest.warns(pv.PyVistaDeprecationWarning, match=match):
        src.point_dtype = 'float32'
    assert src.points_dtype == 'float32'


def test_point_dtype_deprecation_expires():
    # Deprecated v0.49, convert to error in v0.52, remove v0.53
    assert pv.version_info < (0, 52), 'Convert the `point_dtype` deprecation into an error.'


def test_cone():
    cone = pv.Cone()
    assert np.any(cone.points)
    assert np.any(cone.faces)


@pytest.mark.parametrize('level', [3, (3, 3, 3)])
def test_box(level):
    level_int = 3 if isinstance(level, int) else level[0]
    bounds = [-10.0, 10.0, 10.0, 20.0, -5.0, 5.0]
    quads = True
    mesh1 = pv.Box(bounds, level=level, quads=quads)
    assert mesh1.n_cells == (level_int + 1) * (level_int + 1) * 6
    assert np.allclose(mesh1.bounds, bounds)

    quads = False
    mesh2 = pv.Box(bounds, level=level, quads=quads)
    assert mesh2.n_cells == mesh1.n_cells * 2


def test_box_multi_level_equal():
    box1 = pv.Box(level=5)
    box2 = pv.Box(level=[5, 5, 5])
    assert box1 == box2


@pytest.mark.parametrize('level', [[3, 4, 5], (3, 3, 3)])
@pytest.mark.parametrize(
    ('quads', 'celltype'), [(True, pv.CellType.QUAD), (False, pv.CellType.TRIANGLE)]
)
def test_box_multi_level_cell_type(level, quads, celltype):
    box = pv.Box(level=level, quads=quads)
    celltypes = set(box.cast_to_unstructured_grid().celltypes)
    assert celltypes == {celltype}


def test_polygon():
    geom = pv.Polygon()
    assert np.any(geom.points)

    geom1 = pv.Polygon(fill=True)
    assert geom1.n_cells == 2
    geom2 = pv.Polygon(fill=False)
    assert geom2.n_cells == 1


def test_disc():
    geom = pv.Disc()
    assert np.any(geom.points)

    normal = np.array([1.2, 3.4, 5.6])
    unit_normal = normal / np.linalg.norm(normal)
    geom = pv.Disc(normal=unit_normal)

    normals = geom.compute_normals()['Normals']
    assert np.allclose(np.dot(normals, unit_normal), 1)

    center = (1.2, 3.4, 5.6)
    geom = pv.Disc(center=center)

    assert np.allclose(geom.bounds, pv.Disc().bounds + np.array([1.2, 1.2, 3.4, 3.4, 5.6, 5.6]))


def test_superquadric():
    geom = pv.Superquadric()
    assert np.any(geom.points)


# def test_supertoroid():
#     geom = pv.SuperToroid()
#     assert np.any(geom.points)


# def test_ellipsoid():
#     geom = pv.Ellipsoid()
#     assert np.any(geom.points)


def test_text_3d():
    mesh = pv.Text3D('foo', depth=0.5, width=2, height=3, normal=(0, 0, 1), center=(1, 2, 3))
    assert mesh.n_points
    assert mesh.n_cells

    actual_width, actual_height, actual_depth = mesh.bounds_size
    assert np.isclose(actual_width, 2.0)
    assert np.isclose(actual_height, 3.0)
    assert np.isclose(actual_depth, 0.5)
    assert np.allclose(mesh.center, [1.0, 2.0, 3.0])

    # Test setting empty string returns empty mesh with zeros as bounds
    mesh = pv.Text3D(string='')
    assert mesh.n_points == 1
    assert mesh.bounds == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_wavelet():
    mesh = pv.Wavelet()
    assert mesh.n_points
    assert mesh.n_cells


def test_circular_arc():
    pointa = [-1, 0, 0]
    pointb = [0, 1, 0]
    center = [0, 0, 0]
    resolution = 100

    mesh = pv.CircularArc(pointa=pointa, pointb=pointb, center=center, resolution=resolution)
    assert mesh.n_points == resolution + 1
    assert mesh.n_cells == 1
    distance = np.arange(0.0, 1.0 + 0.01, 0.01) * np.pi / 2.0
    assert np.allclose(mesh['Distance'], distance)

    # pointa and pointb are not equidistant from center
    with pytest.raises(ValueError):  # noqa: PT011
        mesh = pv.CircularArc(
            pointa=[-1, 0, 0], pointb=[-0.99, 0.001, 0], center=[0, 0, 0], resolution=100
        )


def test_circular_arc_from_normal():
    center = [0, 0, 0]
    normal = [0, 0, 1]
    polar = [-2.0, 0, 0]
    angle = 90
    resolution = 100

    mesh = pv.CircularArcFromNormal(
        center=center, resolution=resolution, normal=normal, polar=polar, angle=angle
    )
    assert mesh.n_points == resolution + 1
    assert mesh.n_cells == 1
    distance = np.arange(0.0, 1.0 + 0.01, 0.01) * np.pi
    assert np.allclose(mesh['Distance'], distance)


def test_pyramid_copies_points():
    points = np.array(
        [[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [0.0, 0.0, 0.0]]
    )
    mesh = pv.Pyramid(points)
    assert not np.shares_memory(mesh.points, points)


def test_circular_arc_nested_points():
    expected = pv.CircularArc(pointa=[-1, 0, 0], pointb=[0, 1, 0], center=[0, 0, 0])
    actual = pv.CircularArc(pointa=[[-1, 0, 0]], pointb=[[0, 1, 0]], center=[[0, 0, 0]])
    assert actual == expected
    expected = pv.CircularArcFromNormal(center=[1, 2, 3], normal=[0, 0, 1], polar=[1, 0, 0])
    actual = pv.CircularArcFromNormal(center=[[1, 2, 3]], normal=[[0, 0, 1]], polar=[[1, 0, 0]])
    assert actual == expected
    actual = pv.CircularArcFromNormal(center=[[1], [2], [3]], normal=[0, 0, 1], polar=[1, 0, 0])
    assert actual == expected
    assert pv.PlatonicSolid('cube', center=[[1], [2], [3]]) == pv.PlatonicSolid(
        'cube', center=[1, 2, 3]
    )


def test_bool_vector_raises():
    with pytest.raises(TypeError, match='center must have real numbers'):
        pv.CircularArcFromNormal(center=[True, False, True])
    with pytest.raises(TypeError, match='center must have real numbers'):
        pv.PlatonicSolid('cube', center=[True, False, True])


def test_triangle_tuple_of_tuples():
    points = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    assert pv.Triangle(points) == pv.Triangle(np.array(points))


def test_pyramid():
    pointa = [1.0, 1.0, 1.0]
    pointb = [-1.0, 1.0, 1.0]
    pointc = [-1.0, -1.0, 1.0]
    pointd = [1.0, -1.0, 1.0]
    pointe = [0.0, 0.0, 0.0]
    points = np.array([pointa, pointb, pointc, pointd, pointe])

    mesh = pv.Pyramid(points)
    assert mesh.n_points
    assert mesh.n_cells
    assert np.allclose(mesh.points, points)

    # test pyramid with default points
    mesh = pv.Pyramid()
    assert isinstance(mesh, pv.UnstructuredGrid)


def test_triangle():
    pointa = [1.0, 1.0, 1.0]
    pointb = [-1.0, 1.0, 1.0]
    pointc = [-1.0, -1.0, 1.0]
    points = np.array([pointa, pointb, pointc])

    mesh = pv.Triangle(points)
    assert mesh.n_points
    assert mesh.n_cells
    assert np.allclose(mesh.points, points)


def test_quadrilateral():
    pointa = [1.0, 1.0, 1.0]
    pointb = [-1.0, 1.0, 1.0]
    pointc = [-1.0, -1.0, 1.0]
    pointd = [1.0, -1.0, 1.0]
    points = np.array([pointa, pointb, pointc, pointd])

    mesh = pv.Quadrilateral(points)
    assert mesh.n_points
    assert mesh.n_cells
    assert np.allclose(mesh.points, points)


@pytest.mark.parametrize(
    'points',
    [
        ([3.0, 1.0, 1.0], [3.0, 2.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 1.0]),
        (
            [0.043, 0.0359, 0.0001],
            [0.044, 0.0359, 0.0001],
            [0.043, 0.036, 0.0001],
            [0.044, 0.036, 0.0001],
        ),
    ],
)
def test_rectangle(points):
    pointa, pointb, pointc, pointd = points

    # Do a rotation to be in full 3D space with floating point coordinates
    trans = pv.core.utilities.transformations.axis_angle_rotation([1, 1, 1], 30)
    rotated = pv.core.utilities.transformations.apply_transformation_to_points(
        trans,
        np.array([pointa, pointb, pointc, pointd]),
    )

    # Test all possible orders of the points
    for pt_tuples in itertools.permutations(rotated, 4):
        mesh = pv.Rectangle(list(pt_tuples[0:3]))
        assert mesh.n_points
        assert mesh.n_cells
        assert np.allclose(mesh.points, pt_tuples)


@pytest.mark.parametrize(
    ('pointc', 'match'),
    [
        pytest.param(
            [1.0, 1.0, 1.0],
            'The three points should defined orthogonal vectors',
            id='not_orthogonal',
        ),
        pytest.param(
            [3.0, 1.0, 1.0],
            'Unable to build a rectangle with less than three different points',
            id='two_identical',
        ),
    ],
)
def test_rectangle_invalid_points(pointc, match):
    """Points that do not describe a rectangle are rejected with a specific message."""
    pointa = [3.0, 1.0, 1.0]
    pointb = [4.0, 3.0, 1.0]

    # Do a rotation to be in full 3D space with floating point coordinates
    trans = pv.core.utilities.transformations.axis_angle_rotation([1, 1, 1], 30)
    rotated = pv.core.utilities.transformations.apply_transformation_to_points(
        trans,
        np.array([pointa, pointb, pointc]),
    )

    with pytest.raises(ValueError, match=match):
        pv.Rectangle(rotated)


def test_rectangle_not_enough_points():
    pointa = [3.0, 1.0, 1.0]
    pointb = [4.0, 3.0, 1.0]

    match = re.escape('points must have a length equal to any of: 3. Got length 2 instead.')
    with pytest.raises(ValueError, match=match):
        pv.Rectangle([pointa, pointb])


def test_circle():
    radius = 1.0

    mesh = pv.Circle(radius=radius)
    assert mesh.n_points
    assert mesh.n_cells
    diameter = np.max(mesh.points[:, 0]) - np.min(mesh.points[:, 0])
    assert np.isclose(diameter, radius * 2.0, rtol=1e-3)
    line_lengths = np.linalg.norm(
        np.roll(mesh.points, shift=1, axis=0) - mesh.points,
        axis=1,
    )
    assert np.allclose(line_lengths[0], line_lengths)


def test_ellipse():
    semi_major_axis = 8.0
    semi_minor_axis = 4.0

    mesh = pv.Ellipse(semi_major_axis, semi_minor_axis)
    assert mesh.n_points
    assert mesh.n_cells
    major_axis_diameter = np.max(mesh.points[:, 0]) - np.min(mesh.points[:, 0])
    minor_axis_diameter = np.max(mesh.points[:, 1]) - np.min(mesh.points[:, 1])
    assert np.isclose(major_axis_diameter, semi_major_axis * 2.0, rtol=1e-3)
    assert np.isclose(minor_axis_diameter, semi_minor_axis * 2.0, rtol=1e-3)


@pytest.mark.parametrize(
    ('kind_str', 'kind_int', 'n_vertices', 'n_faces'),
    zip(
        ['tetrahedron', 'cube', 'octahedron', 'icosahedron', 'dodecahedron'],
        range(5),
        [4, 8, 6, 12, 20],
        [4, 6, 8, 20, 12],
        strict=True,
    ),
)
def test_platonic_solids(kind_str, kind_int, n_vertices, n_faces):
    # verify integer mapping
    solid_from_str = pv.PlatonicSolid(kind_str)
    solid_from_int = pv.PlatonicSolid(kind_int)
    assert solid_from_str == solid_from_int

    # verify type of solid
    assert solid_from_str.n_points == n_vertices
    assert solid_from_str.n_faces == n_faces


def test_platonic_invalids():
    match = (
        "kind 'invalid' is not valid. kind must be one of: \n"
        "\t['tetrahedron', 'cube', 'octahedron', 'icosahedron', 'dodecahedron']"
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.PlatonicSolid(kind='invalid')
    match = 'kind values must all be less than or equal to 4.'
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.PlatonicSolid(kind=42)
    match = 'kind must have real numbers.'
    with pytest.raises(TypeError, match=re.escape(match)):
        pv.PlatonicSolid(kind=True)
    match = 'Object arrays are not supported. Got None when casting to a NumPy array.'
    with pytest.raises(TypeError, match=re.escape(match)):
        pv.PlatonicSolid(kind=None)


@pytest.mark.parametrize('kind', [np.int64(1), 1.0])
def test_platonic_integer_like_kind(kind):
    assert pv.PlatonicSolid(kind=kind) == pv.PlatonicSolid(kind='cube')


def test_tetrahedron():
    radius = 1.7
    center = (1, -2, 3)
    solid = pv.Tetrahedron(radius=radius, center=center)
    assert solid.n_points == 4
    assert solid.n_faces == 4
    assert np.allclose(solid.center, center)

    doubled_solid = pv.Tetrahedron(radius=2 * radius, center=center)
    assert np.isclose(doubled_solid.length, 2 * solid.length)


def test_octahedron():
    radius = 1.7
    center = (1, -2, 3)
    solid = pv.Octahedron(radius=radius, center=center)
    assert solid.n_points == 6
    assert solid.n_faces == 8
    assert np.allclose(solid.center, center)

    doubled_solid = pv.Octahedron(radius=2 * radius, center=center)
    assert np.isclose(doubled_solid.length, 2 * solid.length)


def test_dodecahedron():
    radius = 1.7
    center = (1, -2, 3)
    solid = pv.Dodecahedron(radius=radius, center=center)
    assert solid.n_points == 20
    assert solid.n_faces == 12
    assert np.allclose(solid.center, center)

    doubled_solid = pv.Dodecahedron(radius=2 * radius, center=center)
    assert np.isclose(doubled_solid.length, 2 * solid.length)


def test_icosahedron():
    radius = 1.7
    center = (1, -2, 3)
    solid = pv.Icosahedron(radius=radius, center=center)
    assert solid.n_points == 12
    assert solid.n_faces == 20
    assert np.allclose(solid.center, center)

    doubled_solid = pv.Icosahedron(radius=2 * radius, center=center)
    assert np.isclose(doubled_solid.length, 2 * solid.length)


def test_icosphere():
    center = (1.0, 2.0, 3.0)
    radius = 2.4
    nsub = 2
    icosphere = pv.Icosphere(radius=radius, center=center, nsub=nsub)
    assert np.allclose(icosphere.center, center)
    assert np.allclose(np.linalg.norm(icosphere.points - icosphere.center, axis=1), radius)

    icosahedron = pv.Icosahedron()
    assert icosahedron.n_faces * 4**nsub == icosphere.n_faces


_SHAPE3 = 'Shape must be one of [(3,), (1, 3), (3, 1)].'


@pytest.mark.parametrize(
    ('func', 'kwargs', 'match'),
    [
        (pv.Disc, {'normal': [1, 2]}, f'normal has shape (2,) which is not allowed. {_SHAPE3}'),
        (pv.Disc, {'center': [1, 2]}, f'center has shape (2,) which is not allowed. {_SHAPE3}'),
        (pv.Sphere, {'center': 2.0}, f'center has shape () which is not allowed. {_SHAPE3}'),
        (
            pv.ParametricTorus,
            {'direction': [1, 2]},
            f'direction has shape (2,) which is not allowed. {_SHAPE3}',
        ),
    ],
)
def test_center_and_direction_shape_raises(func, kwargs, match):
    with pytest.raises(ValueError, match=re.escape(match)):
        func(**kwargs)


@pytest.mark.parametrize('func', [pv.Disc, pv.ParametricTorus])
def test_center_and_direction_type_raises(func):
    with pytest.raises(TypeError, match='center must have real numbers'):
        func(center='abc')


def test_center_and_direction_nested():
    mesh = pv.ParametricTorus(center=[[1, 2, 3]], direction=np.array([[0], [0], [1]]))
    expected = pv.ParametricTorus(center=(1, 2, 3), direction=(0, 0, 1))
    assert np.array_equal(mesh.points, expected.points)


def test_arrow_start_raises():
    match = (
        'start has shape (2,) which is not allowed. Shape must be one of [(3,), (1, 3), (3, 1)].'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.Arrow(start=[1, 2])
