"""Benchmarks for converting voxels to hexahedra."""

from __future__ import annotations

import numpy as np
import pytest

import pyvista as pv


def _image():
    """Return an image of 8000 voxels whose cell scalars count the cells."""
    mesh = pv.ImageData(dimensions=(21, 21, 21))
    mesh.cell_data['data'] = np.arange(mesh.n_cells, dtype=float)
    return mesh


def _mirrored_image():
    """Return an image of 8000 voxels whose x-axis is reversed."""
    mesh = _image()
    mesh.direction_matrix = np.diag([-1.0, 1.0, 1.0])
    return mesh


@pytest.mark.parametrize('image', [_image, _mirrored_image])
def test_convert_image(image, benchmark):
    """Convert the voxels of an image and of a mirrored image."""
    mesh = image()
    # Convert once first, so the benchmarks' random order cannot move first-call costs
    mesh.convert_axis_aligned_cells()
    assert benchmark(mesh.convert_axis_aligned_cells).n_cells == mesh.n_cells


def _threshold_then_convert(mesh):
    """Keep half of the voxels of an image, then convert them."""
    return mesh.threshold(mesh.n_cells // 2).convert_axis_aligned_cells()


def _convert_then_threshold(mesh):
    """Convert the voxels of an image, then keep half of them."""
    return mesh.convert_axis_aligned_cells().threshold(mesh.n_cells // 2)


@pytest.mark.parametrize('pipeline', [_threshold_then_convert, _convert_then_threshold])
def test_convert_thresholded_image(pipeline, benchmark):
    """Convert half of the voxels of an image, before and after extracting them."""
    mesh = _image()
    # Run once first, so the benchmarks' random order cannot move first-call costs
    pipeline(mesh)
    assert benchmark(pipeline, mesh).n_cells == mesh.n_cells // 2
