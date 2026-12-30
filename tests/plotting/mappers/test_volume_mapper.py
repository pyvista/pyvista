from __future__ import annotations

import pytest

import pyvista as pv
from pyvista import _vtk


@pytest.fixture
def volume_mapper():
    vol = pv.ImageData(dimensions=(10, 10, 10))
    vol['scalars'] = 255 - vol.z * 25
    pl = pv.Plotter()
    actor = pl.add_volume(vol)
    return actor.mapper


def test_volume_mapper_dataset(volume_mapper):
    assert isinstance(volume_mapper.dataset, pv.ImageData)


@pytest.mark.parametrize(
    ('blend_mode', 'expected'),
    [
        ('composite', 'composite'),
        ('comp', 'composite'),
        ('maximum', 'maximum'),
        ('max', 'maximum'),
        ('maximum_intensity', 'maximum'),
        ('minimum', 'minimum'),
        ('min', 'minimum'),
        ('minimum_intensity', 'minimum'),
        ('average', 'average'),
        ('avg', 'average'),
        ('average_intensity', 'average'),
        ('additive', 'additive'),
        ('add', 'additive'),
        ('sum', 'additive'),
        ('ADDITIVE', 'additive'),
    ],
)
def test_volume_mapper_blend_mode_names(volume_mapper, blend_mode, expected):
    volume_mapper.blend_mode = blend_mode
    assert volume_mapper.blend_mode == expected


def test_volume_mapper_blend_mode(volume_mapper):
    assert isinstance(volume_mapper.blend_mode, str)

    volume_mapper.blend_mode = _vtk.vtkVolumeMapper.COMPOSITE_BLEND
    assert volume_mapper.blend_mode == 'composite'

    with pytest.raises(ValueError, match="blend_mode 'not a mode' is not valid"):
        volume_mapper.blend_mode = 'not a mode'

    with pytest.raises(TypeError, match='blend_mode must be an instance of'):
        volume_mapper.blend_mode = 0.5
