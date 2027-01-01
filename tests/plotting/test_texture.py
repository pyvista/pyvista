from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pytest

import pyvista as pv
from pyvista import _vtk
from pyvista import examples
from pyvista.plotting.texture import numpy_to_texture


def test_texture():
    with pytest.raises(TypeError, match=r'Cannot create a pyvista.Texture from'):
        texture = pv.Texture(range(10))

    texture = pv.Texture(examples.mapfile)
    assert texture is not None

    image = texture.to_image()
    assert isinstance(image, pv.ImageData)

    arr = texture.to_array()
    assert isinstance(arr, np.ndarray)
    assert arr.shape[0] * arr.shape[1] == image.n_points

    # test texture from array

    texture = pv.Texture(examples.load_globe_texture())
    assert texture is not None


def test_texture_empty_init():
    texture = pv.Texture()
    assert texture.dimensions == (0, 0)
    assert texture.n_components == 0


def test_texture_not_abstract():
    # Regression test: `Texture` must actually implement every `DataObject`
    # abstractmethod, or type checkers correctly flag `pv.Texture()` as
    # instantiating an abstract class even though it works at runtime.
    assert not pv.Texture.__abstractmethods__


def test_texture_is_empty():
    assert pv.Texture().is_empty
    assert not pv.Texture(examples.mapfile).is_empty


def test_texture_empty_has_no_image():
    with pytest.raises(ValueError, match='The texture is empty and has no image'):
        pv.Texture().to_array()


def test_texture_image_without_scalars():
    texture = pv.Texture(pv.ImageData(dimensions=(2, 2, 1)))
    with pytest.raises(ValueError, match='The texture image has no scalars'):
        texture.to_array()


def test_texture_copy_empty():
    assert pv.Texture().copy().is_empty


def test_texture_copy_shallow():
    texture = pv.Texture(examples.mapfile)
    shallow = texture.copy(deep=False)
    assert shallow.dimensions == texture.dimensions


def test_texture_get_data_range():
    assert np.isnan(pv.Texture().get_data_range()).all()

    texture = pv.Texture(np.zeros((2, 2, 1), dtype=np.uint8))
    texture.to_image().point_data['Image'][0] = 255
    assert texture.get_data_range() == (0, 255)
    assert texture.get_data_range('Image') == (0, 255)


def test_image_to_texture():
    image = pv.ImageData(dimensions=(2, 2, 1))
    texture = pv.image_to_texture(image)
    assert isinstance(texture, pv.Texture)


def test_texture_grayscale_init():
    # verify a grayscale image can be created on init
    texture = pv.Texture(np.zeros((10, 10, 1), dtype=np.uint8))
    assert texture.dimensions == (10, 10)
    assert texture.n_components == 1


@pytest.mark.parametrize('n_components', [1, 3, 4])
def test_texture_color_mode(n_components):
    im = pv.ImageData(dimensions=(2, 3, 4))
    im['data'] = np.zeros((im.n_points, n_components))
    texture = pv.Texture(im)
    assert texture.n_components == n_components
    assert texture.color_mode == 'direct'

    texture.color_mode = 'direct'
    assert texture.color_mode == 'direct'
    texture.color_mode = 'map'
    assert texture.color_mode == 'map'

    # Test that VTK's default mode gets converted properly
    texture.SetColorMode(0)
    assert texture.color_mode == 'direct'


def test_from_array():
    texture = pv.Texture()
    allowed = '[(-1, -1), (-1, -1, 1), (-1, -1, 3), (-1, -1, 4)]'
    match = f'uinput has shape (10, 10, 2) which is not allowed. Shape must be one of {allowed}.'
    with pytest.raises(ValueError, match=re.escape(match)):
        texture._from_array(np.zeros((10, 10, 2)))

    match = f'uinput has shape (10,) which is not allowed. Shape must be one of {allowed}.'
    with pytest.raises(ValueError, match=re.escape(match)):
        texture._from_array(np.zeros(10))


def test_texture_rotate_cw(texture):
    orig_dim = texture.dimensions
    orig_data = texture.to_array()

    texture_rot = texture.rotate_cw()
    assert texture_rot.dimensions == orig_dim[::-1]
    assert np.allclose(np.rot90(orig_data), texture_rot.to_array())


def test_texture_rotate_ccw(texture):
    orig_dim = texture.dimensions
    orig_data = texture.to_array()

    texture_rot = texture.rotate_ccw()
    assert texture_rot.dimensions == orig_dim[::-1]
    assert np.allclose(np.rot90(orig_data, k=3), texture_rot.to_array())


def test_texture_from_images(image):
    texture = pv.Texture([image] * 6)
    assert texture.cube_map
    with pytest.raises(TypeError, match=r'pyvista.ImageData'):
        pv.Texture(['foo'] * 6)


def test_skybox_example():
    texture = examples.load_globe_texture()
    skybox = texture.to_skybox()
    assert isinstance(skybox, _vtk.vtkOpenGLSkybox)
    assert skybox.GetProjection() == 1

    texture.cube_map = True
    assert texture.cube_map is True

    skybox = texture.to_skybox()
    assert isinstance(skybox, _vtk.vtkOpenGLSkybox)
    assert skybox.GetProjection() == 0


def test_to_skybox_orients_floor():
    texture = examples.load_globe_texture()
    skybox = texture.to_skybox(
        floor_plane=(0.0, 0.0, 1.0, 0.0),
        floor_right=(1.0, 0.0, 0.0),
    )
    assert skybox.GetFloorPlane() == (0.0, 0.0, 1.0, 0.0)
    assert skybox.GetFloorRight() == (1.0, 0.0, 0.0)


def test_to_skybox_cube_projection_requires_cubemap():
    texture = examples.load_globe_texture()
    with pytest.raises(ValueError, match='Cube projection requires a cubemap texture'):
        texture.to_skybox(projection='cube')


def test_flip_x(texture):
    flipped = texture.flip_x()
    assert flipped.dimensions == texture.dimensions
    assert not np.allclose(flipped.to_array(), texture.to_array())


def test_flip_y(texture):
    flipped = texture.flip_y()
    assert flipped.dimensions == texture.dimensions
    assert not np.allclose(flipped.to_array(), texture.to_array())


def test_texture_repr(texture):
    tex_repr = repr(texture)
    assert 'Components:   3' in tex_repr
    assert 'Cube Map:     False' in tex_repr
    assert 'Dimensions:   300, 200' in tex_repr


def test_texture_repr_html(texture):
    html = texture._repr_html_()
    assert "<span class='pv-header-badge'>300 x 200</span>" in html
    assert "<span class='pv-header-badge'>3 components</span>" in html
    assert 'cube map</span>' not in html
    assert "<span class='pv-kv-key'>Wrap</span>" in html
    assert f"<span class='pv-kv-value'>{texture.wrap.name}</span>" in html
    assert 'id="pv-tx-sky"' in html


def test_texture_repr_html_badges(image):
    html = pv.Texture([image] * 6)._repr_html_()
    assert "<span class='pv-header-badge'>cube map</span>" in html
    html = pv.Texture(np.zeros((4, 5), dtype=np.uint8))._repr_html_()
    assert "<span class='pv-header-badge'>1 component</span>" in html


def test_interpolate(texture):
    assert isinstance(texture.interpolate, bool)
    for value in [True, False]:
        texture.interpolate = value
        assert texture.interpolate is value
        assert bool(texture.GetInterpolate()) is value


def test_mipmap(texture):
    assert isinstance(texture.mipmap, bool)
    for value in [True, False]:
        texture.mipmap = value
        assert texture.mipmap is value
        assert bool(texture.GetMipmap()) is value


def test_repeat(texture):
    assert isinstance(texture.repeat, bool)
    for value in [True, False]:
        texture.repeat = value
        assert texture.repeat is value
        assert bool(texture.GetRepeat()) is value


def test_wrap(texture):
    assert isinstance(texture.wrap, texture.WrapType)
    texture.wrap = texture.WrapType.CLAMP_TO_EDGE
    assert texture.wrap == texture.WrapType.CLAMP_TO_EDGE


def test_grayscale(texture):
    assert texture.color_mode == 'direct'
    grayscale = texture.to_grayscale()
    assert grayscale.n_components == 1
    assert grayscale.dimensions == texture.dimensions
    assert grayscale.color_mode == 'direct'

    gray_again = grayscale.to_grayscale()
    assert gray_again == grayscale
    assert gray_again is not grayscale  # equal and copy
    assert grayscale.color_mode == 'direct'


def test_numpy_to_texture():
    tex_im = np.ones((1024, 1024, 3), dtype=np.float64) * 255
    with pytest.warns(UserWarning, match='np.uint8'):
        tex = numpy_to_texture(tex_im)
    assert isinstance(tex, pv.Texture)
    assert tex.to_array().dtype == np.uint8


@pytest.mark.parametrize('as_str', [True, False])
@pytest.mark.parametrize('ndim', [3, 4])
def test_save_ply_texture_array(sphere, ndim, as_str, tmpdir):
    filename = str(tmpdir.mkdir('tmpdir').join('tmp.ply'))

    texture = np.ones((sphere.n_points, ndim), np.uint8)
    texture[:, 2] = np.arange(sphere.n_points)[::-1]
    if as_str:
        sphere.point_data['texture'] = texture
        sphere.save(filename, texture='texture')
    else:
        sphere.save(filename, texture=texture)

    mesh = pv.PolyData(filename)
    color_array_name = 'RGB' if ndim == 3 else 'RGBA'
    assert np.allclose(mesh[color_array_name], texture)


@pytest.mark.parametrize('as_str', [True, False])
def test_save_ply_texture_array_catch(sphere, as_str, tmpdir):
    filename = str(tmpdir.mkdir('tmpdir').join('tmp.ply'))

    texture = np.ones((sphere.n_points, 3), np.float32)
    if as_str:
        sphere.point_data['texture'] = texture
        with pytest.raises(TypeError, match='incorrect dtype'):
            sphere.save(filename, texture='texture')
    else:
        with pytest.raises(TypeError, match='incorrect dtype'):
            sphere.save(filename, texture=texture)

    with pytest.raises(TypeError):
        sphere.save(filename, texture=[1, 2, 3])


def test_texture_coordinates():
    """Test adding texture coordinates"""
    # create a rectangle vertices
    vertices = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 0.5, 0],
            [0, 0.5, 0],
        ],
    )

    # mesh faces
    faces = np.hstack([[3, 0, 1, 2], [3, 0, 3, 2]]).astype(np.int8)

    # Create simple texture coordinates
    texture_coordinates = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    # Create the poly data
    mesh = pv.PolyData(vertices, faces)
    # Attempt setting the texture coordinates
    mesh.active_texture_coordinates = texture_coordinates
    # now grab the texture coordinates
    foo = mesh.active_texture_coordinates
    assert np.allclose(foo, texture_coordinates)


def test_multiple_texture_coordinates():
    mesh = examples.load_airplane()
    mesh.texture_map_to_plane(inplace=True, name='tex_a', use_bounds=False)
    mesh.texture_map_to_plane(inplace=True, name='tex_b', use_bounds=True)
    assert not np.allclose(mesh['tex_a'], mesh['tex_b'])


def test_inplace_no_overwrite_texture_coordinates():
    mesh = pv.Box()
    truth = mesh.texture_map_to_plane(inplace=False)
    mesh.texture_map_to_sphere(inplace=True)
    test = mesh.texture_map_to_plane(inplace=True)
    assert np.allclose(truth.active_texture_coordinates, test.active_texture_coordinates)


def test_texture_from_path():
    texture = pv.Texture(Path(examples.mapfile))
    assert np.array_equal(texture.to_array(), pv.Texture(examples.mapfile).to_array())


def test_brush_texture_from_path():
    brush = pv.charts.Brush(texture=Path(examples.mapfile))
    assert np.array_equal(brush.texture.to_array(), pv.Texture(examples.mapfile).to_array())


@pytest.mark.parametrize('func', [pv.Texture, pv.read_texture])
@pytest.mark.parametrize('path_type', [str, Path])
def test_texture_from_directory_raises(tmp_path, monkeypatch, func, path_type):
    tmp_path = tmp_path.resolve()
    (tmp_path / 'slice.dcm').touch()  # pv.read accepts a DICOM directory
    match = re.escape(
        f"Unable to read a texture from directory: '{tmp_path}'. Provide a file path instead, "
        f'or use `pyvista.cubemap` to read a cubemap from a directory of six images.'
    )
    with pytest.raises(IsADirectoryError, match=match):
        func(path_type(tmp_path))

    monkeypatch.chdir(tmp_path)
    with pytest.raises(IsADirectoryError, match=match):
        func(path_type(''))
