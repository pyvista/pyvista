"""Benchmarks for converting voxels to hexahedra."""

from __future__ import annotations

import numpy as np
import pytest

import pyvista as pv


def _image():
    """Return an image of 8000 voxels with point and cell scalars."""
    mesh = pv.ImageData(dimensions=(21, 21, 21))
    mesh.point_data['data'] = np.arange(mesh.n_points, dtype=float)
    mesh.cell_data['data'] = np.arange(mesh.n_cells, dtype=float)
    return mesh


def _mirrored_image():
    """Return an image of 8000 voxels whose x-axis is reversed."""
    mesh = _image()
    mesh.direction_matrix = np.diag([-1.0, 1.0, 1.0])
    return mesh


MESHES = {
    'image': _image,
    'mirrored_image': _mirrored_image,
    'voxels': lambda: _image().cast_to_unstructured_grid(),
}


@pytest.mark.parametrize('name', list(MESHES))
def test_convert_axis_aligned_cells(name, benchmark):
    """Convert the voxels of an image, a mirrored image and an unstructured grid."""
    mesh = MESHES[name]()
    # Convert once first, so the benchmarks' random order cannot move first-call costs
    mesh.convert_axis_aligned_cells()
    assert benchmark(mesh.convert_axis_aligned_cells).n_cells == mesh.n_cells
