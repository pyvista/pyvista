"""Benchmarks for reflecting each mesh type."""

from __future__ import annotations

import numpy as np
import pytest

import pyvista as pv


def _with_arrays(mesh):
    """Return a mesh carrying point and cell scalars and point vectors."""
    mesh.point_data['data'] = np.arange(mesh.n_points, dtype=float)
    mesh.point_data['vec'] = np.arange(mesh.n_points * 3, dtype=float).reshape(-1, 3)
    mesh.cell_data['data'] = np.arange(mesh.n_cells, dtype=float)
    return mesh


def _image():
    """Return an image of 8000 voxels."""
    return pv.ImageData(dimensions=(21, 21, 21))


def _hexahedra():
    """Return an unstructured grid of 8000 hexahedra."""
    return _image().cast_to_structured_grid().cast_to_unstructured_grid()


def _warped_quads():
    """Return an unstructured grid of 8100 quads whose cells each face another way."""
    mesh = pv.Plane(i_resolution=90, j_resolution=90).cast_to_unstructured_grid()
    x, y = mesh.points[:, 0], mesh.points[:, 1]
    mesh.points[:, 2] = 0.1 * np.sin(5 * x) * np.cos(5 * y)
    return mesh


def _mixed():
    """Return an unstructured grid of hexahedra, tetrahedra, triangles and triangle strips."""
    image = pv.ImageData(dimensions=(11, 11, 11))
    hexahedra = image.cast_to_structured_grid().cast_to_unstructured_grid()
    sphere = pv.Sphere(theta_resolution=40, phi_resolution=40)
    return pv.merge(
        [
            hexahedra,
            hexahedra.triangulate().translate((20, 0, 0)),
            sphere.cast_to_unstructured_grid().translate((0, 20, 0)),
            sphere.strip().cast_to_unstructured_grid().translate((0, 0, 20)),
        ],
        merge_points=False,
    )


MESHES = {
    'image': lambda: _with_arrays(_image()),
    'rectilinear': lambda: _image().cast_to_rectilinear_grid(),
    'structured': lambda: _with_arrays(_image().cast_to_structured_grid()),
    'explicit': lambda: _image().cast_to_structured_grid().cast_to_explicit_structured_grid(),
    'voxels': lambda: _image().cast_to_unstructured_grid(),
    'hexahedra': _hexahedra,
    'quads': lambda: pv.Plane(i_resolution=90, j_resolution=90).cast_to_unstructured_grid(),
    'warped_quads': _warped_quads,
    'lines': lambda: pv.ImageData(dimensions=(8001, 1, 1)).cast_to_unstructured_grid(),
    'tetrahedra': lambda: _hexahedra().triangulate(),
    'mixed': _mixed,
    'polydata': lambda: pv.Sphere(theta_resolution=90, phi_resolution=90),
}

# Meshes whose reordering depends on the plane of reflection
OBLIQUE_MESHES = ['image', 'structured', 'explicit', 'hexahedra', 'warped_quads', 'mixed']


@pytest.mark.filterwarnings('ignore:The reflection reverses the orientation of TRIANGLE_STRIP')
@pytest.mark.parametrize('name', list(MESHES))
def test_reflect_axis(name, benchmark):
    """Reflect a mesh across a plane normal to an axis."""
    mesh = MESHES[name]()
    # Reflect once first, so the benchmarks' random order cannot move first-call costs
    mesh.reflect((1, 0, 0))
    assert benchmark(mesh.reflect, (1, 0, 0)).n_cells == mesh.n_cells


@pytest.mark.filterwarnings('ignore:The reflection reverses the orientation of TRIANGLE_STRIP')
@pytest.mark.parametrize('name', OBLIQUE_MESHES)
def test_reflect_oblique(name, benchmark):
    """Reflect a mesh across a plane that is not normal to an axis."""
    mesh = MESHES[name]()
    # Reflect once first, so the benchmarks' random order cannot move first-call costs
    mesh.reflect((1, 2, 3))
    assert benchmark(mesh.reflect, (1, 2, 3)).n_cells == mesh.n_cells


def test_rotate_voxels_quarter_turn(benchmark):
    """Rotate voxels a quarter turn."""
    mesh = MESHES['voxels']()
    # Rotate once first, so the benchmarks' random order cannot move first-call costs
    mesh.rotate_z(90)
    assert benchmark(mesh.rotate_z, 90).n_cells == mesh.n_cells
