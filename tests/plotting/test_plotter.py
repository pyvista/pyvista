"""Test any plotting that does not require rendering.

All other tests requiring rendering should to in
./plotting/test_plotting.py

"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import os
from pathlib import Path
import re
import sys
import threading
from typing import TYPE_CHECKING
from unittest.mock import MagicMock
from unittest.mock import patch
import weakref

import numpy as np
import pytest

import pyvista as pv
from pyvista import _vtk
from pyvista.core.errors import MissingDataError
from pyvista.core.errors import VTKVersionError
from pyvista.plotting.errors import RenderWindowUnavailable
import pyvista.plotting.tools as tools_mod
from pyvista.plotting.tools import supports_open_gl
from pyvista.plotting.utilities.gl_checks import check_depth_peeling

if TYPE_CHECKING:
    from collections.abc import Callable

    from pytest_mock import MockerFixture


@pytest.mark.skip_egl('OSMesa/EGL builds will not fail.')
def test_plotter_image_before_show():
    pl = pv.Plotter()
    with pytest.raises(RuntimeError, match='not yet been set up'):
        _ = pl.image


@pytest.mark.skip_egl('OSMesa/EGL builds will not fail.')
def test_plotter_image_before_show_subclass_getattr():
    """A subclass ``__getattr__`` must not mask what the property raises."""

    class _SubPlotter(pv.Plotter):
        """Plotter that reports every unresolved attribute as missing."""

        def __getattr__(self, name):
            """Raise for an attribute found neither on the instance nor the class."""
            msg = f'{type(self).__name__} has no attribute {name!r}'
            raise AttributeError(msg)

    pl = _SubPlotter()
    with pytest.raises(AttributeError, match='has no attribute'):
        _ = pl.not_an_attribute
    with pytest.raises(RuntimeError, match='not yet been set up'):
        _ = pl.image
    with pytest.raises(RuntimeError, match='not yet been set up'):
        _ = pl.image_depth


def test_has_render_window_fail():
    pl = pv.Plotter()
    pl.close()
    with pytest.raises(RenderWindowUnavailable, match=r'^This plotter has been closed\.$'):
        pl._check_has_ren_win()
    with pytest.raises(RenderWindowUnavailable, match=r'^This plotter has been closed\.$'):
        pl._make_render_window_current()


def test_render_window_unavailable_not_closed():
    pl = pv.Plotter()
    render_window, pl._render_window = pl._render_window, None
    try:
        with pytest.raises(
            RenderWindowUnavailable,
            match=r'^Render window is not available\. Unable to export the scene\.$',
        ):
            pl._get_render_window_not_none('Unable to export the scene.')
    finally:
        pl._render_window = render_window


@pytest.mark.parametrize(
    'use_render_window',
    [
        lambda pl: pl.window_size,
        lambda pl: setattr(pl, 'window_size', (200, 200)),
        lambda pl: pl.enable_anti_aliasing('fxaa'),
        lambda pl: pl.enable_anti_aliasing('msaa'),
        lambda pl: pl.disable_anti_aliasing(),
        lambda pl: pl.add_background_image(pv.examples.mapfile),
        lambda pl: pl.add_scalar_bar(mapper=pv.DataSetMapper(pv.Sphere())),
        lambda pl: pl.add_scalar_bar(mapper=pv.DataSetMapper(pv.Sphere()), interactive=True),
    ],
    ids=[
        'get_size',
        'set_size',
        'enable_fxaa',
        'enable_msaa',
        'disable_aa',
        'background_image',
        'scalar_bar',
        'interactive_scalar_bar',
    ],
)
def test_closed_plotter_render_window_unavailable(use_render_window):
    pl = pv.Plotter()
    pl.close()
    with pytest.raises(RenderWindowUnavailable, match=r'^This plotter has been closed\.$'):
        use_render_window(pl)


@pytest.mark.parametrize('scene_format', ['gltf', 'vrml', '3ds', 'obj'])
def test_closed_plotter_import_raises(scene_format, tmp_path):
    filename = tmp_path / 'scene'
    filename.touch()
    pl = pv.Plotter()
    pl.close()
    with pytest.raises(
        RenderWindowUnavailable,
        match=r'^This plotter has been closed\. Unable to import the scene\.$',
    ):
        getattr(pl, f'import_{scene_format}')(filename)


def test_ren_win_deprecated():
    pl = pv.Plotter()
    render_window = pl.render_window
    match = '`ren_win` is deprecated. Use `render_window` instead.'
    with pytest.warns(pv.PyVistaDeprecationWarning, match=re.escape(match)):
        assert pl.ren_win is render_window

    new_render_window = _vtk.vtkRenderWindow()
    with pytest.warns(pv.PyVistaDeprecationWarning, match=re.escape(match)):
        pl.ren_win = new_render_window
    assert pl.render_window is new_render_window

    pl.render_window = render_window
    pl.close()
    assert pl.render_window is None

    assert pv.version_info < (0, 56), 'Convert `ren_win` to raise `DeprecationError`.'
    assert pv.version_info < (0, 57), 'Remove `ren_win`.'


def test_image_with_overridden_check_has_ren_win(sphere):
    """A subclass may override the check, so its return value must not be used."""

    class _SubPlotter(pv.Plotter):
        """Plotter whose render window check returns ``None``."""

        def _check_has_ren_win(self) -> None:
            """Check the render window with the base class implementation."""
            pv.Plotter._check_has_ren_win(self)

    pl = _SubPlotter()
    pl.add_mesh(sphere)
    pl.show(auto_close=False)
    assert pl.image.ndim == 3
    assert pl.image_depth.ndim == 2
    pl.close()


def test_render_lines_as_tubes_show_edges_warning(sphere):
    pl = pv.Plotter()
    with pytest.warns(UserWarning, match='not supported'):
        actor = pl.add_mesh(sphere, render_lines_as_tubes=True, show_edges=True)
    assert not actor.prop.show_edges
    assert actor.prop.render_lines_as_tubes


@pytest.mark.parametrize('static', [False, True])
@pytest.mark.parametrize('style', ['surface', 'points_gaussian'])
def test_plotter_add_mesh_static(sphere, static, style):
    pl = pv.Plotter()
    actor = pl.add_mesh(sphere, style=style, static=static, render=False)
    assert actor.mapper.static == static


@pytest.mark.parametrize('style', ['surface', 'points_gaussian'])
def test_plotter_add_mesh_static_initializes_scalars(sphere, style):
    scalars = sphere.points[:, 2]
    pl = pv.Plotter()
    actor = pl.add_mesh(sphere, scalars=scalars, style=style, static=True, render=False)

    mapper_input = pv.wrap(actor.mapper.GetInputDataObject(0, 0))
    assert mapper_input.n_points == sphere.n_points
    if style == 'points_gaussian':
        assert mapper_input.active_scalars.shape == (sphere.n_points, 4)
    else:
        assert np.array_equal(mapper_input.active_scalars, scalars)


def test_plotter_add_mesh_static_dataset_swap(sphere):
    replacement = sphere.copy(deep=False)
    replacement.points = replacement.points + np.array([1, 0, 0])

    pl = pv.Plotter()
    actor = pl.add_mesh(sphere, static=True, render=False)
    actor.mapper.dataset = replacement

    assert actor.mapper.static
    assert actor.mapper.dataset is replacement
    assert actor.mapper.GetInputDataObject(0, 0) is replacement


def test_plotter_add_mesh_static_dataset_swap_with_scalars(sphere):
    sphere['values'] = sphere.points[:, 2]
    replacement = sphere.copy(deep=False)
    replacement.points = replacement.points + np.array([1, 0, 0])
    replacement['values'] = replacement.points[:, 2]

    pl = pv.Plotter()
    actor = pl.add_mesh(sphere, scalars='values', static=True, render=False)
    actor.mapper.dataset = replacement

    mapper_input = pv.wrap(actor.mapper.GetInputDataObject(0, 0))
    assert actor.mapper.static
    assert mapper_input.n_points == replacement.n_points
    assert np.array_equal(mapper_input.points, replacement.points)
    assert np.array_equal(mapper_input.active_scalars, replacement['values'])


def test_plotter_add_mesh_static_silhouette_remains_dynamic(sphere):
    pl = pv.Plotter()
    actor = pl.add_mesh(sphere, color='white', static=True, silhouette=True, render=False)

    assert actor.mapper.static
    static_states = sorted(item.mapper.static for item in pl.renderer.actors.values())
    assert static_states == [False, True]


def test_plotter_add_mesh_static_show_vertices(sphere):
    pl = pv.Plotter()
    actor = pl.add_mesh(sphere, color='white', static=True, show_vertices=True, render=False)

    assert actor.mapper.static
    assert all(item.mapper.static for item in pl.renderer.actors.values())


@pytest.mark.parametrize('static', [False, True])
def test_plotter_add_composite_static(static):
    pl = pv.Plotter()
    actor, mapper = pl.add_composite(
        pv.MultiBlock([pv.Cube(), pv.Sphere()]),
        static=static,
        render=False,
    )
    assert actor.mapper is mapper
    assert mapper.static == static


def test_plotter_add_mesh_multiblock_static():
    pl = pv.Plotter()
    actor = pl.add_mesh(pv.MultiBlock([pv.Cube(), pv.Sphere()]), static=True, render=False)
    assert actor.mapper.static


@pytest.mark.skip_egl('OSMesa/EGL builds will not fail.')
def test_screenshot_fail_suppressed_rendering():
    pl = pv.Plotter()
    pl.suppress_rendering = True
    with pytest.warns(UserWarning, match='screenshot is unable to be taken'):
        pl.show(screenshot='tmp.png')


def test_plotter_theme_raises():
    with pytest.raises(
        TypeError,
        match=re.escape(
            'Expected a ``pyvista.plotting.themes.Theme`` or ``str``, not int',
        ),
    ):
        pv.Plotter(theme=1)

    with pytest.raises(ValueError, match='Theme "not-a-real-theme" not found'):
        pv.Plotter(theme='not-a-real-theme')


@pytest.mark.parametrize('theme', pv.plotting.themes._NATIVE_THEMES)
def test_plotter_theme_by_name(theme):
    pl = pv.Plotter(theme=theme.name)
    assert pl.theme == theme.value()


def test_plotter_theme_by_dotted_path():
    pl = pv.Plotter(theme='pyvista.plotting.themes:DarkTheme')
    assert pl.theme == pv.themes.DarkTheme()


def test_plotter_anti_aliasing_raises():
    pl = pv.Plotter()
    pl.close()
    with pytest.raises(
        ValueError,
        match="aa_type 'foo' is not valid",
    ):
        pl.enable_anti_aliasing(aa_type='foo')


def test_plotter_store_mouse_position_raises():
    pl = pv.Plotter()
    pl.iren = None
    with pytest.raises(
        RuntimeError,
        match=r'This plotting window is not interactive.',
    ):
        pl.store_mouse_position()

    with pytest.raises(
        RuntimeError,
        match=r'This plotting window is not interactive.',
    ):
        pl.store_click_position()


def test_plotter_add_mesh_multiblock_algo_raises(mocker: MockerFixture):
    from pyvista.plotting import plotter

    m = mocker.patch.object(plotter, 'algorithm_to_mesh_handler')
    m.return_value = pv.MultiBlock(), {}

    pl = pv.Plotter()
    match = re.escape(
        'Algorithms with `MultiBlock` output type are not supported by `add_mesh` at this time.'
    )
    with pytest.raises(TypeError, match=match):
        pl.add_mesh({})


def test_plotter_add_mesh_scalars_rgb_raises():
    pl = pv.Plotter()
    sp = pv.Sphere()
    with pytest.raises(
        ValueError,
        match=re.escape('RGB array must be n_points/n_cells by 3/4 in shape.'),
    ):
        pl.add_mesh(sp, scalars=np.zeros((sp.n_points, 5)), rgb=True)


@pytest.mark.parametrize('kwargs', [{}, {'color': 'red'}])
def test_plotter_add_mesh_rgb_without_scalars_raises(kwargs):
    pl = pv.Plotter()
    with pytest.raises(
        ValueError,
        match=re.escape('The rgb keyword requires RGB(A) scalars'),
    ):
        pl.add_mesh(pv.Sphere().outline(), rgb=True, **kwargs)


@pytest.mark.parametrize('wrap', [list, tuple])
def test_plotter_add_mesh_rgb_accepts_a_sequence(wrap):
    # A sequence of colors is stamped on the mesh like the equivalent array
    colors = [(1.0, 0.0, 0.0)] * pv.Sphere().n_points

    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere(), scalars=wrap(colors), rgb=True)
    assert np.array_equal(pl.mesh.point_data[pv.DEFAULT_SCALARS_NAME], np.array(colors))


def test_plotter_add_mesh_rgb_uses_the_mesh_colors_over_color():
    # The mesh's own colors win over the fallback color when rgb is enabled
    sp = pv.Sphere()
    sp['colors'] = np.tile(np.array([0, 255, 0], dtype=np.uint8), (sp.n_points, 1))

    pl = pv.Plotter()
    pl.add_mesh(sp, rgb=True, color='red')
    assert np.array_equal(pl.mesh.active_scalars, sp['colors'])


def test_plotter_add_mesh_texture_raises(mocker: MockerFixture):
    from pyvista.plotting import plotter

    pl = pv.Plotter()
    with pytest.raises(
        TypeError,
        match=re.escape("Invalid texture type (<class 'str'>)"),
    ):
        pl.add_mesh(pv.Sphere(), texture='foo')

    m = mocker.patch.object(plotter, 'numpy_to_texture')
    m.return_value = _vtk.vtkTexture()
    with pytest.raises(
        ValueError,
        match=re.escape('Input mesh does not have texture coordinates to support the texture.'),
    ):
        pl.add_mesh(pv.Sphere(), texture=np.array([]))


def test_plotter_add_volume_scalar_raises():
    pl = pv.Plotter()
    match = re.escape(
        '`scalar` is an invalid keyword argument for `add_mesh`. '
        'Perhaps you mean `scalars` with an s?'
    )
    with pytest.raises(TypeError, match=match):
        pl.add_volume(pv.Sphere(), scalar='foo')


def test_plotter_add_volume_resolution_raises(mocker: MockerFixture):
    from pyvista.plotting import plotter

    pl = pv.Plotter()
    mocker.patch.object(plotter, 'wrap')

    for resolution in ([1, 2], np.ones((3, 3))):
        match = (
            f'resolution has shape {np.shape(resolution)} which is not allowed. '
            'Shape must be one of [(3,), (1, 3), (3, 1)].'
        )
        with pytest.raises(ValueError, match=re.escape(match)):
            pl.add_volume(np.zeros(4), resolution=resolution)


def test_plotter_add_volume_resolution_nested():
    pl = pv.Plotter()
    actor = pl.add_volume(np.arange(8.0).reshape(2, 2, 2), resolution=[[1, 2, 3]])
    assert actor.mapper.dataset.spacing == (1.0, 2.0, 3.0)


def test_plotter_add_volume_mapper_raises():
    pl = pv.Plotter()
    im = pv.ImageData(dimensions=(10, 10, 10))
    im.point_data['foo'] = np.ones(im.n_points)
    match = re.escape(
        'Mapper (foo) unknown. Available volume mappers include: '
        'fixed_point, gpu, open_gl, smart, ugrid'
    )
    with pytest.raises(TypeError, match=match):
        pl.add_volume(im, mapper='foo')


def test_unlink_views_raises():
    pl = pv.Plotter()
    with pytest.raises(
        TypeError,
        match=re.escape("Expected type is None, int, list or tuple: <class 'object'> is given"),
    ):
        pl.unlink_views(object())


def test_add_scalar_bar_raises():
    pl = pv.Plotter(shape='1|2')
    pl.add_mesh(pv.Sphere())
    with pytest.raises(
        ValueError,
        match=re.escape('Interactive scalar bars disabled for multi-renderer plots'),
    ):
        pl.add_scalar_bar(interactive=True)


def test_write_frame_raises():
    pl = pv.Plotter()

    with pytest.raises(
        RuntimeError,
        match=re.escape('This plotter has not opened a movie or GIF file.'),
    ):
        pl.write_frame()


def test_add_lines_raises():
    pl = pv.Plotter()
    with pytest.raises(TypeError, match='Label must be a string'):
        pl.add_lines(
            np.array([[0, 1, 0], [1, 0, 0], [1, 1, 0], [2, 0, 0]]),
            label=1,
        )


@pytest.mark.parametrize('points', [1, None, 'foo'])
def test_add_point_labels_raises(points):
    pl = pv.Plotter()
    with pytest.raises(
        TypeError,
        match=re.escape(f'Points type not usable: {type(points)}'),
    ):
        pl.add_point_labels(points=points, labels='foo')


def test_add_point_labels_algo_raises(mocker: MockerFixture):
    from pyvista.plotting import plotter

    m = mocker.patch.object(plotter, 'algorithm_to_mesh_handler')
    m.return_value = pv.PolyData(), _vtk.vtkSphereSource()

    pl = pv.Plotter()
    match = re.escape(
        'If using a vtkAlgorithm input, the labels must be a named array on the dataset.'
    )
    with pytest.raises(TypeError, match=match):
        pl.add_point_labels(points=np.array([0.0, 0.0, 0.0]), labels=['foo'])


def test_add_point_labels_label_not_found_raises():
    pl = pv.Plotter()
    with pytest.raises(
        ValueError,
        match=re.escape("Array 'foo' not found in point data."),
    ):
        pl.add_point_labels(points=pv.Sphere().points, labels='foo')


def test_add_point_labels_shape_raises():
    pl = pv.Plotter()
    with pytest.raises(
        ValueError,
        match=re.escape('Shape (foo) not understood'),
    ):
        pl.add_point_labels(
            points=pv.Sphere().points,
            labels=[f'{i}' for i in pv.Sphere().points],
            shape='foo',
        )


def test_save_image_raises(mocker: MockerFixture):
    pl = pv.Plotter()
    im = mocker.MagicMock()
    im.size = False
    with pytest.raises(
        ValueError,
        match=re.escape('Empty image. Have you run plot() first?'),
    ):
        pl._save_image(im, filename='foo', return_img=True)


def test_add_volume_scalar_raises(mocker: MockerFixture):
    from pyvista.plotting import plotter

    m = mocker.patch.object(plotter, 'get_array')
    m().ndim = 1
    m2 = mocker.patch.object(plotter, 'np')
    m2.issubdtype.return_value = False

    pl = pv.Plotter()
    with pytest.raises(
        TypeError,
        match=r'Non-numeric scalars are currently not supported for volume rendering.',
    ):
        pl.add_volume(pv.ImageData(), scalars='foo')

    mocker.resetall()

    m = mocker.patch.object(plotter, 'get_array')
    m().ndim = 0
    m2.issubdtype.return_value = True

    with pytest.raises(
        ValueError,
        match='`add_volume` only supports scalars with 1 or 2 dimensions',
    ):
        pl.add_volume(pv.ImageData(), scalars='foo')


@pytest.mark.parametrize(
    ('clim', 'match'),
    [
        ([2, 1], 'clim with 2 elements must be sorted'),
        ([1, 2, 3], 'clim has shape'),
        ([np.nan, 1], 'clim must have finite values'),
        ([0, np.inf], 'clim must have finite values'),
        ([-np.inf, 0], 'clim must have finite values'),
        (np.nan, 'clim values must all be greater than or equal to 0'),
        (np.inf, 'clim must have finite values'),
        (-1, 'clim values must all be greater than or equal to 0'),
    ],
)
def test_clim_raises(clim, match):
    mesh = pv.Sphere()
    mesh['z'] = mesh.points[:, 2]
    volume = pv.ImageData(dimensions=(3, 3, 3))
    volume['values'] = np.arange(27.0)
    pl = pv.Plotter()
    with pytest.raises(ValueError, match=match):
        pl.add_mesh(mesh, scalars='z', clim=clim)
    with pytest.raises(ValueError, match=match):
        pl.add_composite(pv.MultiBlock([mesh]), scalars='z', clim=clim)
    with pytest.raises(ValueError, match=match):
        pl.add_volume(volume, clim=clim)
    with pytest.raises(ValueError, match=match):
        pl.add_scalar_bar(cmap='viridis', clim=clim)
    actor = pl.add_mesh(mesh, scalars='z', style='points')
    with pytest.raises(ValueError, match=match):
        actor.enable_maximum_intensity_projection(clim=clim)


@pytest.mark.parametrize('clim', [2, np.float32(2), np.array(2)])
def test_clim_single_value(clim):
    mesh = pv.Sphere()
    mesh['z'] = mesh.points[:, 2]
    volume = pv.ImageData(dimensions=(3, 3, 3))
    volume['values'] = np.arange(27.0)
    pl = pv.Plotter()
    assert pl.add_mesh(mesh, scalars='z', clim=clim).mapper.scalar_range == (-2.0, 2.0)
    _, mapper = pl.add_composite(pv.MultiBlock([mesh]), scalars='z', clim=clim)
    assert mapper.scalar_range == (-2.0, 2.0)
    assert pl.add_volume(volume, clim=clim).mapper.scalar_range == (-2.0, 2.0)
    actor = pl.add_mesh(mesh, scalars='z', style='points')
    actor.enable_maximum_intensity_projection(clim=clim)
    pl.update_scalar_bar_range(clim)
    assert actor.mapper.scalar_range == (-2.0, 2.0)
    bar = pv.Plotter().add_scalar_bar(cmap='viridis', clim=clim)
    assert bar.GetLookupTable().GetRange() == (-2.0, 2.0)


def test_clim_bool_raises():
    mesh = pv.Sphere()
    mesh['z'] = mesh.points[:, 2]
    pl = pv.Plotter()
    for clim in (True, [False, True]):
        with pytest.raises(TypeError, match='clim must have real numbers'):
            pl.add_mesh(mesh, scalars='z', clim=clim)


_FLOAT_MAX = float(np.finfo(float).max)


def _nonfinite_data(value, *, fill=False):
    """Return 64 values that are all ``value`` or have ``value`` first."""
    data = np.full(64, value) if fill else np.arange(64.0)
    data[0] = value
    return data


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
@pytest.mark.parametrize(
    'widget',
    [
        'add_mesh_clip_box',
        'add_mesh_clip_plane',
        'add_mesh_slice',
        'add_mesh_threshold',
        'add_mesh_isovalue',
        'add_mesh_slice_spline',
    ],
)
@pytest.mark.parametrize(
    ('data', 'expected'),
    [
        (_nonfinite_data(np.inf), (1.0, _FLOAT_MAX)),
        (_nonfinite_data(-np.inf), (-_FLOAT_MAX, 63.0)),
        (_nonfinite_data(np.nan), (1.0, 63.0)),
        (_nonfinite_data(np.nan, fill=True), (0.0, 1.0)),
    ],
    ids=['inf', '-inf', 'nan', 'all-nan'],
)
def test_widget_default_clim_with_nonfinite_data(widget, data, expected):
    mesh = pv.ImageData(dimensions=(4, 4, 4))
    mesh['data'] = data
    kwargs = {'scalars': 'data'} if widget in ('add_mesh_threshold', 'add_mesh_isovalue') else {}
    actor = getattr(pv.Plotter(), widget)(mesh, **kwargs)
    assert actor.mapper.scalar_range == expected


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
@pytest.mark.parametrize(
    ('value', 'expected'),
    [(np.inf, (0.5, np.inf)), (-np.inf, (-np.inf, 63.5)), (np.nan, (0.5, 63.5))],
)
def test_categories_default_clim_with_nonfinite_data(value, expected):
    mesh = pv.ImageData(dimensions=(4, 4, 4))
    mesh['data'] = _nonfinite_data(value)
    pl = pv.Plotter()
    assert pl.add_mesh(mesh, scalars='data', categories=True).mapper.scalar_range == expected
    assert pl.add_volume(mesh, categories=True).mapper.scalar_range == expected


def test_widget_default_clim():
    mesh = pv.ImageData(dimensions=(4, 4, 4))
    mesh['data'] = np.arange(64.0)
    assert pv.Plotter().add_mesh_clip_plane(mesh).mapper.scalar_range == (0.0, 63.0)
    actor = pv.Plotter().add_mesh_clip_plane(mesh, rng=[1, 2])
    assert actor.mapper.scalar_range == (1.0, 2.0)
    expected = pv.Plotter().add_mesh_clip_plane(mesh, clim=None).mapper.scalar_range
    assert expected != (0.0, 63.0)
    assert pv.Plotter().add_mesh_clip_plane(mesh, rng=None).mapper.scalar_range == expected

    mesh['data'] = np.arange(64) > 31
    for name in ('add_mesh_slice', 'add_mesh_threshold', 'add_mesh_isovalue'):
        actor = getattr(pv.Plotter(), name)(mesh, scalars='data')
        assert actor.mapper.scalar_range == (0.0, 1.0)


def test_update_scalar_bar_range_raises():
    pl = pv.Plotter()
    for clim in (None, (None, None)):
        with pytest.raises(TypeError, match='Object arrays are not supported'):
            pl.update_scalar_bar_range(clim=clim)

    for clim in ([1, 2, 3], np.zeros((2, 2))):
        with pytest.raises(ValueError, match='clim has shape'):
            pl.update_scalar_bar_range(clim=clim)

    with pytest.raises(ValueError, match='clim with 2 elements must be sorted'):
        pl.update_scalar_bar_range(clim=[2, 1])

    for clim in ([np.nan, 1], [0, np.inf], [-np.inf, 0]):
        with pytest.raises(ValueError, match='clim must have finite values'):
            pl.update_scalar_bar_range(clim=clim)

    with pytest.raises(AttributeError, match=r'This plotter does not have an active mapper.'):
        pl.update_scalar_bar_range(clim=[1, 2], name=None)


def test_save_graphic_raises():
    pl = pv.Plotter()
    pl.close()

    with pytest.raises(
        RenderWindowUnavailable,
        match=r'^This plotter has been closed\. Unable to save the graphic\.$',
    ):
        pl.save_graphic(filename='foo.svg')

    pl = pv.Plotter()
    match = re.escape(
        'Extension (.not_supported) is an invalid choice.\n\nValid options include: '
        '.svg, .eps, .ps, .pdf, .tex'
    )
    with pytest.raises(ValueError, match=match):
        pl.save_graphic(filename='foo.not_supported')


def test_add_background_image_raises():
    pl = pv.Plotter()
    pl.add_background_image(pv.examples.mapfile)

    match = re.escape(
        'A background image already exists.  Remove it with ``remove_background_image`` '
        'before adding one'
    )
    with pytest.raises(RuntimeError, match=match):
        pl.add_background_image(pv.examples.mapfile)


@pytest.mark.parametrize('event', [_vtk.vtkCommand.StartEvent, _vtk.vtkCommand.RenderEvent])
def test_close_releases_render_window_observers(event):
    """Closing releases callbacks even while the caller retains the native window."""
    pl = pv.Plotter()
    window = pl.render_window
    assert window is not None

    def observe(*_args):
        """Observe the retained window without owning the plotter."""

    reference = weakref.ref(observe)
    window.AddObserver(event, observe)
    del observe
    assert reference() is not None
    pl.close()
    gc.collect()
    assert reference() is None


def test_render_respects_interactor_enable_render(sphere):
    pl = pv.Plotter()
    pl.add_mesh(sphere)
    pl.show(auto_close=False)
    renders = []
    pl.render_window.AddObserver(_vtk.vtkCommand.StartEvent, lambda *_: renders.append(1))
    interactor = pl.render_window.GetInteractor()
    interactor.EnableRenderOff()

    pl.render()
    assert not renders

    pl.screenshot(return_img=True)
    assert renders
    assert not interactor.GetEnableRender()

    interactor.EnableRenderOn()
    renders.clear()
    pl.render()
    assert renders
    pl.close()


def test_key_press_respects_interactor_enable_render(sphere):
    pl = pv.Plotter()
    pl.add_mesh(sphere)
    pl.show(auto_close=False)
    renders = []
    pl.render_window.AddObserver(_vtk.vtkCommand.StartEvent, lambda *_: renders.append(1))
    callbacks = []
    pl.add_on_render_callback(callbacks.append)
    interactor = pl.render_window.GetInteractor()
    interactor.EnableRenderOff()
    view_angle = pl.camera.view_angle

    interactor.SetKeySym('Up')
    interactor.SetKeyCode('\0')
    interactor.KeyPressEvent()
    assert pl.camera.view_angle < view_angle
    assert not renders
    assert callbacks == [pl]
    pl.close()


def test_render_updates_charts_while_interactor_render_disabled():
    pl = pv.Plotter()
    chart = pv.Chart2D()
    plot = chart.line([0, 1], [0, 1])
    pl.add_chart(chart)
    pl.show(auto_close=False)
    pl.render_window.GetInteractor().EnableRenderOff()

    plot.update([0, 10], [0, 10])
    pl.render()
    # The caller that disabled rendering draws the window itself
    pl.render_window.Render()
    assert chart.x_range == [0, 10]
    pl.close()


def test_write_frame_renders_while_interactor_render_disabled(mocker: MockerFixture):
    writer = mocker.Mock()
    mocker.patch.object(pv.Plotter, '_get_mwriter_not_none', return_value=writer)
    pl = pv.Plotter(window_size=(50, 50))
    pl.background_color = 'black'
    pl.show(auto_close=False)
    interactor = pl.render_window.GetInteractor()
    interactor.EnableRenderOff()

    pl.background_color = 'white'
    pl.write_frame()
    frame = writer.append_data.call_args.args[0]
    assert (frame[..., :3] == 255).all()
    assert not interactor.GetEnableRender()
    pl.close()


def test_show_after_closed_raises():
    pl = pv.Plotter()
    pl.close()

    with pytest.raises(
        RuntimeError,
        match=re.escape('This plotter has been closed and cannot be shown'),
    ):
        pl.show()


def test_plotter_line_point_smoothing():
    pl = pv.Plotter()
    assert bool(pl.render_window.GetLineSmoothing()) is False
    assert bool(pl.render_window.GetPointSmoothing()) is False
    assert bool(pl.render_window.GetPolygonSmoothing()) is False

    pl = pv.Plotter(line_smoothing=True, point_smoothing=True, polygon_smoothing=True)
    assert bool(pl.render_window.GetLineSmoothing()) is True
    assert bool(pl.render_window.GetPointSmoothing()) is True
    assert bool(pl.render_window.GetPolygonSmoothing()) is True


def test_enable_hidden_line_removal():
    pl = pv.Plotter(shape=(1, 2))
    pl.enable_hidden_line_removal(all_renderers=False)
    assert pl.renderers[0].GetUseHiddenLineRemoval()
    assert not pl.renderers[1].GetUseHiddenLineRemoval()

    pl.enable_hidden_line_removal(all_renderers=True)
    assert pl.renderers[1].GetUseHiddenLineRemoval()


def test_disable_hidden_line_removal():
    pl = pv.Plotter(shape=(1, 2))
    pl.enable_hidden_line_removal(all_renderers=True)

    pl.disable_hidden_line_removal(all_renderers=False)
    assert not pl.renderers[0].GetUseHiddenLineRemoval()
    assert pl.renderers[1].GetUseHiddenLineRemoval()

    pl.disable_hidden_line_removal(all_renderers=True)
    assert not pl.renderers[1].GetUseHiddenLineRemoval()


def test_pickable_actors():
    pl = pv.Plotter()
    sphere = pl.add_mesh(pv.Sphere(), pickable=True)
    cube = pl.add_mesh(pv.Cube(), pickable=False)

    pickable = pl.pickable_actors
    assert sphere in pickable
    assert cube not in pickable

    pl.pickable_actors = cube
    pickable = pl.pickable_actors
    assert sphere not in pickable
    assert cube in pickable

    pl.pickable_actors = [sphere, cube]
    pickable = pl.pickable_actors
    assert sphere in pickable
    assert cube in pickable

    pl.pickable_actors = None
    pickable = pl.pickable_actors
    assert sphere not in pickable
    assert cube not in pickable

    with pytest.raises(TypeError, match='Expected a vtkActor instance or '):
        pl.pickable_actors = [0, 10]


def test_plotter_image_scale():
    pl = pv.Plotter()
    assert isinstance(pl.image_scale, int)
    with pytest.raises(
        ValueError, match='image_scale values must all be greater than or equal to 1'
    ):
        pl.image_scale = 0

    pl.image_scale = 2
    assert pl.image_scale == 2

    pl.image_scale = np.int64(3)
    assert pl.image_scale == 3
    assert isinstance(pl.image_scale, int)

    with pytest.raises(ValueError, match='image_scale must have integer-like values'):
        pl.image_scale = 1.5


def test_smooth_shading_shallow_copy(sphere):
    """See also ``test_compute_normals_inplace``."""
    sphere.point_data['numbers'] = np.arange(sphere.n_points)
    sphere2 = sphere.copy(deep=False)

    sphere['numbers'] *= -1  # sphere2 'numbers' are also modified
    assert np.array_equal(sphere['numbers'], sphere2['numbers'])
    assert np.shares_memory(sphere['numbers'], sphere2['numbers'])

    pl = pv.Plotter()
    pl.add_mesh(sphere, scalars=None, smooth_shading=True)
    # Modify after adding and using compute_normals via smooth_shading
    sphere['numbers'] *= -1
    assert np.array_equal(sphere['numbers'], sphere2['numbers'])
    assert np.shares_memory(sphere['numbers'], sphere2['numbers'])
    pl.close()


def test_get_datasets(sphere, hexbeam):
    """Test pv.Plotter._datasets."""
    pl = pv.Plotter()
    pl.add_mesh(sphere)
    pl.add_mesh(hexbeam)
    datasets = pl._datasets
    assert len(datasets) == 2
    assert sphere in datasets
    assert hexbeam in datasets


def test_remove_scalars_single(sphere, hexbeam):
    """Ensure no scalars are added when plotting datasets if copy_mesh=True."""
    # test single component scalars
    sphere.clear_data()
    hexbeam.clear_data()
    pl = pv.Plotter()
    pl.add_mesh(sphere, scalars=range(sphere.n_points), copy_mesh=True)
    pl.add_mesh(hexbeam, scalars=range(hexbeam.n_cells), copy_mesh=True)

    # arrays will be added to the mesh
    assert pl.mesh.n_arrays == 1

    # but not the original data
    assert sphere.n_arrays == 0
    assert hexbeam.n_arrays == 0

    pl.close()


def test_active_scalars_remain(sphere, hexbeam):
    # Ensure active scalars remain active despite plotting different scalars when copy_mesh=True.
    sphere.clear_data()
    hexbeam.clear_data()
    point_data_name = 'point_data'
    cell_data_name = 'cell_data'
    sphere[point_data_name] = np.random.default_rng().random(sphere.n_points)
    hexbeam[cell_data_name] = np.random.default_rng().random(hexbeam.n_cells)
    assert sphere.point_data.active_scalars_name == point_data_name
    assert hexbeam.cell_data.active_scalars_name == cell_data_name

    pl = pv.Plotter()
    pl.add_mesh(sphere, scalars=range(sphere.n_points), copy_mesh=True)
    pl.add_mesh(hexbeam, scalars=range(hexbeam.n_cells), copy_mesh=True)
    pl.close()

    assert sphere.point_data.active_scalars_name == point_data_name
    assert hexbeam.cell_data.active_scalars_name == cell_data_name


def test_no_added_with_scalar_bar(sphere):
    point_data_name = 'data'
    sphere[point_data_name] = np.random.default_rng().random(sphere.n_points)
    pl = pv.Plotter()
    pl.add_mesh(sphere, scalar_bar_args={'title': 'some_title'})
    assert sphere.n_arrays == 1


def test_plotter_remains_shallow():
    sphere = pv.Sphere()
    sphere.point_data['numbers'] = np.arange(sphere.n_points)
    sphere2 = sphere.copy(deep=False)

    sphere['numbers'] *= -1  # sphere2 'numbers' are also modified

    assert np.array_equal(sphere['numbers'], sphere2['numbers'])
    assert np.shares_memory(sphere['numbers'], sphere2['numbers'])

    pl = pv.Plotter()
    pl.add_mesh(sphere, scalars=None)

    sphere[
        'numbers'
    ] *= -1  # sphere2 'numbers' are also modified after adding to Plotter.  (See  issue #2461)

    assert np.array_equal(sphere['numbers'], sphere2['numbers'])
    assert np.shares_memory(sphere['numbers'], sphere2['numbers'])


def test_add_multiple(sphere):
    point_data_name = 'data'
    sphere[point_data_name] = np.random.default_rng().random(sphere.n_points)
    pl = pv.Plotter()
    pl.add_mesh(sphere, copy_mesh=True)
    pl.add_mesh(sphere, scalars=np.arange(sphere.n_points), copy_mesh=True)
    pl.add_mesh(sphere, scalars=np.arange(sphere.n_cells), copy_mesh=True)
    pl.add_mesh(sphere, scalars='data', copy_mesh=True)
    pl.show()
    assert sphere.n_arrays == 1


@pytest.mark.parametrize('input_type', [str, Path])
def test_add_mesh_from_file(input_type):
    file = input_type(pv.examples.antfile)
    pl1 = pv.Plotter()
    pl1.add_mesh(file)
    screenshot1 = pl1.screenshot(return_img=True)

    pl2 = pv.Plotter()
    pl2.add_mesh(pv.read(file))
    screenshot2 = pl2.screenshot(return_img=True)

    assert pv.compare_images(screenshot1, screenshot2) < 1.0


def test_deep_clean(cube):
    pl = pv.Plotter()
    cube_orig = cube.copy()
    pl.add_mesh(cube)
    pl.deep_clean()
    assert pl.mesh is None
    assert pl.mapper is None
    assert pl.volume is None
    assert pl.text is None
    assert cube == cube_orig


def test_disable_depth_of_field():
    pl = pv.Plotter()
    pl.enable_depth_of_field()
    assert pl.renderer.GetPass() is not None
    pl.disable_depth_of_field()
    assert pl.renderer.GetPass() is None


def test_remove_blurring():
    pl = pv.Plotter()
    pl.add_blurring()
    assert pl.renderer.GetPass() is not None
    pl.remove_blurring()
    assert pl.renderer.GetPass() is None


def test_add_points_invalid_style(sphere):
    pl = pv.Plotter()
    with pytest.raises(ValueError, match="style 'wireframe' is not valid"):
        pl.add_points(sphere, style='wireframe')


@pytest.mark.parametrize('points', [[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], (1.0, 2.0, 3.0)])
def test_add_points_sequence(points):
    """Plot points given as a plain sequence."""
    pl = pv.Plotter()
    actor = pl.add_points(points)
    assert np.array_equal(actor.mapper.dataset.points, np.atleast_2d(points))


@pytest.mark.parametrize(('connected', 'n_lines'), [(False, 2), (True, 3)])
def test_add_lines(connected, n_lines):
    pl = pv.Plotter()
    points = np.array([[0, 1, 0], [1, 0, 0], [1, 1, 0], [2, 0, 0]])
    actor = pl.add_lines(points, connected=connected)
    dataset = actor.mapper.dataset
    assert dataset.n_cells == n_lines


def test_add_lines_scalar_visibility():
    """Lines are drawn in a solid color, so the mapper must not color by scalars."""
    pl = pv.Plotter()
    points = np.array([[0, 1, 0], [1, 0, 0], [1, 1, 0], [2, 0, 0]])
    actor = pl.add_lines(points)
    assert actor.mapper.scalar_visibility is False

    # match a solid-color ``add_mesh`` actor
    mesh_actor = pl.add_mesh(pv.Sphere(), color='r')
    assert actor.mapper.scalar_visibility is mesh_actor.mapper.scalar_visibility


def test_clear_actors(cube, sphere):
    pl = pv.Plotter()
    pl.add_mesh(cube)
    pl.add_mesh(sphere)
    assert len(pl.renderer.actors) == 2
    pl.clear_actors()
    assert len(pl.renderer.actors) == 0


def test_anti_aliasing_multiplot():
    pl = pv.Plotter(shape=(1, 2))
    pl.enable_anti_aliasing('ssaa', all_renderers=False)
    assert 'vtkSSAAPass' in pl.renderers[0]._render_passes._passes
    assert 'vtkSSAAPass' not in pl.renderers[1]._render_passes._passes

    pl.enable_anti_aliasing('ssaa', all_renderers=True)
    assert 'vtkSSAAPass' in pl.renderers[1]._render_passes._passes

    pl.disable_anti_aliasing(all_renderers=False)
    assert 'vtkSSAAPass' not in pl.renderers[0]._render_passes._passes
    assert 'vtkSSAAPass' in pl.renderers[1]._render_passes._passes

    pl.disable_anti_aliasing(all_renderers=True)
    assert 'vtkSSAAPass' not in pl.renderers[0]._render_passes._passes
    assert 'vtkSSAAPass' not in pl.renderers[1]._render_passes._passes


@pytest.mark.parametrize('aa_type', ['invalid', 'msaa'])
def test_anti_aliasing_invalid(aa_type):
    pl = pv.Plotter()
    with pytest.raises(ValueError, match=f"aa_type '{aa_type}' is not valid"):
        pl.renderer.enable_anti_aliasing(aa_type)


def test_plot_return_img_without_cpos(sphere: pv.PolyData):
    img = sphere.plot(return_cpos=False, return_img=True, screenshot=True)
    assert isinstance(img, np.ndarray)


def test_plot_return_img_with_cpos(sphere: pv.PolyData):
    cpos, img = sphere.plot(return_cpos=True, return_img=True, screenshot=True)
    assert isinstance(cpos, pv.CameraPosition)
    assert isinstance(img, np.ndarray)


def test_plotter_actors(sphere, cube):
    pl = pv.Plotter()
    actor_a = pl.add_mesh(sphere)
    actor_b = pl.add_mesh(cube)
    assert len(pl.actors) == 2
    assert actor_a in pl.actors.values()
    assert actor_b in pl.actors.values()


def test_plotter_suppress_rendering():
    pl = pv.Plotter()
    assert isinstance(pl.suppress_rendering, bool)
    pl.suppress_rendering = True
    assert pl.suppress_rendering is True
    pl.suppress_rendering = False
    assert pl.suppress_rendering is False


def test_plotter_add_volume_raises(uniform: pv.ImageData, sphere: pv.PolyData):
    """Test edge case where add_volume has no scalars."""
    uniform.clear_data()
    pl = pv.Plotter()
    with pytest.raises(MissingDataError):
        pl.add_volume(uniform, cmap='coolwarm', opacity='linear')

    with pytest.raises(TypeError, match='not supported for volume rendering'):
        pl.add_volume(sphere)

    with pytest.raises(TypeError, match='volume must be an instance of any type'):
        pl.add_volume(pv.Table())


def test_plotter_add_volume_clim(uniform: pv.ImageData):
    """Verify clim is set correctly for volume."""
    arr = uniform.x.astype(np.uint8)
    pl = pv.Plotter()
    vol = pl.add_volume(uniform, scalars=arr)
    assert vol.mapper.scalar_range == (arr.min(), arr.max())

    clim = [-10, 20]
    pl = pv.Plotter()
    vol = pl.add_volume(uniform, clim=clim)
    assert vol.mapper.scalar_range == tuple(clim)

    clim_val = 2.0
    pl = pv.Plotter()
    vol = pl.add_volume(uniform, clim=clim_val)
    assert vol.mapper.scalar_range == (-clim_val, clim_val)


def _rounding_noise(value, dtype, n, ulps=2):
    """Return ``n`` values within ``ulps`` units of rounding of ``value``."""
    value = dtype(value)
    steps = np.resize(np.arange(-ulps, ulps + 1), n)
    return (value + steps * np.spacing(value)).astype(dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('value', [3.0, -3.0e5])
def test_add_mesh_near_constant_scalars_range(dtype, value):
    mesh = pv.ImageData(dimensions=(5, 5, 1))
    mesh['data'] = _rounding_noise(value, dtype, mesh.n_points)
    assert np.ptp(mesh['data']) > 0
    actor = pv.Plotter().add_mesh(mesh, scalars='data')
    expected = float(mesh['data'].max())
    assert actor.mapper.scalar_range == (expected, expected)
    assert actor.mapper.lookup_table.scalar_range == (expected, expected)

    clim = (float(mesh['data'].min()), float(mesh['data'].max()))
    actor = pv.Plotter().add_mesh(mesh, scalars='data', clim=clim)
    assert actor.mapper.scalar_range == clim


def test_mapper_array_name_near_constant_scalars_range():
    mesh = pv.ImageData(dimensions=(5, 5, 1))
    mesh['data'] = _rounding_noise(3.0, np.float32, mesh.n_points)
    mapper = pv.DataSetMapper(mesh)
    mapper.array_name = 'data'
    expected = float(mesh['data'].max())
    assert mapper.scalar_range == (expected, expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_add_mesh_rounding_spread_above_threshold_range(dtype):
    mesh = pv.ImageData(dimensions=(5, 5, 1))
    mesh['data'] = _rounding_noise(3.0, dtype, mesh.n_points, ulps=3)
    actor = pv.Plotter().add_mesh(mesh, scalars='data')
    assert actor.mapper.scalar_range == (float(mesh['data'].min()), float(mesh['data'].max()))


def test_add_composite_near_constant_scalars_range():
    angles = np.linspace(0, 2 * np.pi, 50)
    vectors = np.column_stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)])
    mesh = pv.ImageData(dimensions=(5, 5, 1))
    mesh['vectors'] = vectors[:25].astype(np.float32)
    other = mesh.copy()
    other['vectors'] = vectors[25:].astype(np.float32)
    blocks = pv.MultiBlock([mesh, other])
    magnitudes = np.linalg.norm(np.vstack([mesh['vectors'], other['vectors']]), axis=1)
    assert np.ptp(magnitudes) > 0

    actor, _ = pv.Plotter().add_composite(blocks, scalars='vectors')
    assert actor.mapper.scalar_range == (float(magnitudes.max()),) * 2

    actor, _ = pv.Plotter().add_composite(blocks, scalars='vectors', below_color='red')
    assert actor.mapper.scalar_range == (float(magnitudes.min()), float(magnitudes.max()))


@pytest.mark.parametrize('reverse', [False, True])
def test_add_composite_mixed_dtype_scalars_range(reverse):
    mesh = pv.ImageData(dimensions=(5, 5, 1))
    mesh['data'] = np.ones(mesh.n_points, dtype=np.float32)
    other = mesh.copy()
    other['data'] = 1.0 + np.linspace(0, 2e-7, other.n_points)
    blocks = [mesh, other][::-1] if reverse else [mesh, other]
    actor, _ = pv.Plotter().add_composite(pv.MultiBlock(blocks), scalars='data')
    assert actor.mapper.scalar_range == (1.0, float(other['data'].max()))


def test_add_mesh_near_constant_scalars_below_color():
    mesh = pv.ImageData(dimensions=(5, 5, 1))
    mesh.cell_data['data'] = _rounding_noise(3.0, np.float32, mesh.n_cells)
    actor = pv.Plotter().add_mesh(mesh, scalars='data', below_color='red')
    expected = (float(mesh['data'].min()), float(mesh['data'].max()))
    assert actor.mapper.scalar_range == expected
    assert actor.mapper.lookup_table.map_value(expected[0]) != pv.Color('red').float_rgba

    mapper = pv.DataSetMapper(mesh)
    mapper.lookup_table.below_range_color = 'red'
    mapper.array_name = 'data'
    assert mapper.scalar_range == expected


@pytest.mark.parametrize('ulps', [0, 2])
def test_add_mesh_near_constant_scalars_custom_opacity(ulps):
    mesh = pv.ImageData(dimensions=(5, 5, 1))
    mesh['data'] = _rounding_noise(3.0, np.float32, mesh.n_points, ulps=ulps)
    opacity = np.linspace(0.2, 1.0, mesh.n_points)
    actor = pv.Plotter().add_mesh(mesh, scalars='data', opacity=opacity)
    rgba = actor.mapper.dataset.point_data['__custom_rgba']
    assert np.unique(rgba[:, :3], axis=0).shape[0] == 1
    assert np.array_equal(rgba[:, 3], (opacity * 255).astype(np.uint8))


def test_add_volume_near_constant_scalars_range(uniform: pv.ImageData):
    scalars = _rounding_noise(2.0, np.float32, uniform.n_points)
    vol = pv.Plotter().add_volume(uniform, scalars=scalars)
    assert vol.mapper.scalar_range == (float(scalars.max()),) * 2

    clim = (float(scalars.min()), float(scalars.max()))
    vol = pv.Plotter().add_volume(uniform, scalars=scalars, clim=clim)
    assert vol.mapper.scalar_range == clim


def test_plotter_meshes(sphere, cube):
    pl = pv.Plotter()
    pl.add_mesh(sphere)
    pl.add_mesh(cube)

    assert sphere in pl.meshes
    assert cube in pl.meshes
    assert len(pl.meshes) == 2


def test_plotter_meshes_mapper_without_dataset_input():
    mapper = _vtk.vtkPolyDataMapper()
    assert mapper.GetInput() is None

    actor = _vtk.vtkActor()
    actor.SetMapper(mapper)

    pl = pv.Plotter()
    pl.renderer.AddActor(actor)

    result = pl.meshes
    assert result == []


def test_plotter_meshes_actor_without_mapper():
    prop = _vtk.vtkPropAssembly()
    assert not hasattr(prop, 'GetMapper')

    pl = pv.Plotter()
    pl.renderer.AddActor(prop)

    result = pl.meshes
    assert result == []


def test_plotter_meshes_from_assembly():
    assembly = pv.AxesAssembly()
    n_3d_actors = 6
    n_2d_actors = 3
    assert len(assembly.parts) == n_2d_actors + n_3d_actors

    pl = pv.Plotter()
    pl.renderer.AddActor(assembly)

    result = pl.meshes
    assert len(result) == n_3d_actors

    # Ensure all actors with meshes are included in result
    for part in assembly.parts:
        if isinstance(part, pv.Actor):
            assert part.mapper.dataset in result
        else:
            assert part not in result


def test_plotter_meshes_from_nested_assembly():
    assembly = pv.AxesAssembly()
    subassembly = pv.AxesAssembly()
    assembly.AddPart(subassembly)
    n_3d_actors = 6
    n_2d_actors = 3
    n_nested = 1
    assert len(assembly.parts) == n_2d_actors + n_3d_actors + n_nested

    pl = pv.Plotter()
    pl.renderer.AddActor(assembly)

    result = pl.meshes
    assert len(result) == n_3d_actors * 2

    # Ensure all actors with meshes are included in result
    for part in [*assembly.parts, *subassembly.parts]:
        if isinstance(part, pv.Actor):
            assert part.mapper.dataset in result
        else:
            assert part not in result


def test_multi_block_color_cycler():
    """Test passing a custom color cycler"""
    pl = pv.Plotter()
    data = {
        'sphere1': pv.Sphere(center=(1, 0, 0)),
        'sphere2': pv.Sphere(center=(2, 0, 0)),
        'sphere3': pv.Sphere(center=(3, 0, 0)),
        'sphere4': pv.Sphere(center=(4, 0, 0)),
    }
    spheres = pv.MultiBlock(data)
    _actor, mapper = pl.add_composite(spheres)

    # pass custom cycler
    mapper.set_unique_colors(['red', 'green', 'blue'])

    assert mapper.block_attr[0].color.name == 'red'
    assert mapper.block_attr[1].color.name == 'green'
    assert mapper.block_attr[2].color.name == 'blue'
    assert mapper.block_attr[3].color.name == 'red'

    # test wrong args
    with pytest.raises(ValueError):  # noqa: PT011
        mapper.set_unique_colors('foo')

    with pytest.raises(TypeError):
        mapper.set_unique_colors(5)


@pytest.mark.parametrize(
    ('face', 'normal'),
    [
        ('-Z', (0, 0, 1)),
        ('-Y', (0, 1, 0)),
        ('-X', (1, 0, 0)),
        ('+Z', (0, 0, -1)),
        ('+Y', (0, -1, 0)),
        ('+X', (-1, 0, 0)),
    ],
)
def test_plotter_add_floor(face, normal):
    pl = pv.Plotter()
    pl.add_floor(face=face)
    assert np.allclose(pl.renderer._floor.face_normals[0], normal)


def test_plotter_add_floor_raise_error():
    pl = pv.Plotter()
    with pytest.raises(NotImplementedError, match='not implemented'):
        pl.add_floor(face='invalid')


def test_plotter_zoom_camera():
    pl = pv.Plotter()
    pl.zoom_camera(1.05)


def test_plotter_reset_key_events():
    pl = pv.Plotter()
    pl.reset_key_events()


@pytest.mark.usefixtures('global_variables_reset')
def test_only_screenshots_flag(sphere, tmpdir):
    pv.FIGURE_PATH = str(tmpdir)
    pv.ON_SCREENSHOT = True

    entries = os.listdir(pv.FIGURE_PATH)  # noqa: PTH208
    pl = pv.Plotter()
    pl.add_mesh(sphere)
    pl.show()
    entries_after = os.listdir(pv.FIGURE_PATH)  # noqa: PTH208
    assert len(entries) + 1 == len(entries_after)

    res_file = next(iter(set(entries_after) - set(entries)))
    pv.ON_SCREENSHOT = False
    sphere_screenshot = 'sphere_screenshot.png'
    pl = pv.Plotter()
    pl.add_mesh(sphere)
    pl.show(screenshot=sphere_screenshot)
    sphere_path = str(Path(pv.FIGURE_PATH) / sphere_screenshot)
    res_path = str(Path(pv.FIGURE_PATH) / res_file)
    error = pv.compare_images(sphere_path, res_path)
    assert error < 100


def test_legend_font(sphere):
    pl = pv.Plotter()
    pl.add_mesh(sphere)
    legend_labels = [['sphere', 'r']]
    legend = pl.add_legend(
        labels=legend_labels,
        border=True,
        bcolor=None,
        size=[0.1, 0.1],
        font_family='times',
    )
    assert legend.GetEntryTextProperty().GetFontFamily() == _vtk.VTK_TIMES


def test_edge_opacity(sphere):
    edge_opacity = np.random.default_rng().random()
    pl = pv.Plotter()
    actor = pl.add_mesh(sphere, edge_opacity=edge_opacity)
    assert actor.prop.edge_opacity == edge_opacity


def test_add_ruler_scale():
    pl = pv.Plotter()
    ruler = pl.add_ruler([-0.6, 0.0, 0], [0.6, 0.0, 0], scale=0.5)
    min_, max_ = ruler.GetRange()
    assert min_ == 0.0
    assert max_ == 0.6

    ruler = pl.add_ruler([-0.6, 0.0, 0], [0.6, 0.0, 0], scale=0.5, flip_range=True)
    min_, max_ = ruler.GetRange()
    assert min_ == 0.6
    assert max_ == 0.0


@pytest.mark.parametrize(('label_color', 'tick_color'), [('red', 'gray'), ('teal', 'white')])
def test_add_ruler_color(label_color, tick_color):
    pl = pv.Plotter()
    ruler = pl.add_ruler(
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], label_color=label_color, tick_color=tick_color
    )
    assert ruler.GetProperty().GetColor() == pv.Color(tick_color).float_rgb
    assert ruler.GetLabelTextProperty().GetColor() == pv.Color(label_color).float_rgb
    assert ruler.GetTitleTextProperty().GetColor() == pv.Color(label_color).float_rgb


@pytest.mark.parametrize('color', ['red', 'gray', 'teal', 'white'])
def test_add_legend_scale_color(color):
    pl = pv.Plotter()
    legend_scale, _ = pl.add_legend_scale(color=color)
    expected = pv.Color(color).float_rgb
    for text in ['Label', 'Title']:
        assert getattr(legend_scale, f'GetLegend{text}Property')().GetColor() == expected
    for ax in ['Bottom', 'Left', 'Right', 'Top']:
        axis = getattr(legend_scale, f'Get{ax}Axis')()
        assert axis.GetProperty().GetColor() == expected
        assert axis.GetLabelTextProperty().GetColor() == expected


@pytest.mark.parametrize('scale_first', [True, False])
def test_add_ruler_renderer_scale(scale_first):
    pl = pv.Plotter()
    if scale_first:
        pl.set_scale(xscale=2, yscale=3, zscale=4)
    ruler = pl.add_ruler([-1.0, -0.5, 0.25], [1.0, -0.5, 0.25])
    if not scale_first:
        pl.set_scale(xscale=2, yscale=3, zscale=4)

    assert ruler.GetPositionCoordinate().GetValue() == (-2.0, -1.5, 1.0)
    assert ruler.GetPosition2Coordinate().GetValue() == (2.0, -1.5, 1.0)
    # the ruler reports the distance it was given, not the scaled one
    assert ruler.GetRange() == (0.0, 2.0)


def _ruler_label_values(ruler):
    """Return the label values a ruler places inside its range."""
    adjusted = [0.0, 0.0]
    ruler.GetAdjustedRange(adjusted)
    count = ruler.GetAdjustedNumberOfLabels()
    step = (adjusted[1] - adjusted[0]) / (count - 1)
    values = [adjusted[0] + i * step for i in range(count)]
    low, high = sorted(ruler.GetRange())
    return [value for value in values if low <= value <= high]


def test_add_ruler_flip_side():
    pl = pv.Plotter()
    plain = pl.add_ruler([0.0, 0.0, 0.0], [1.4, 0.0, 0.0])
    flipped = pl.add_ruler([0.0, 0.0, 0.0], [1.4, 0.0, 0.0], flip_side=True)

    assert flipped.GetPositionCoordinate().GetValue() == plain.GetPosition2Coordinate().GetValue()
    assert flipped.GetPosition2Coordinate().GetValue() == plain.GetPositionCoordinate().GetValue()
    assert flipped.GetRange() == plain.GetRange()[::-1]
    assert _ruler_label_values(flipped) == pytest.approx(_ruler_label_values(plain)[::-1])


@pytest.mark.parametrize('flip_range', [False, True])
def test_add_ruler_flip_side_matches_swapped_points(flip_range):
    point_a, point_b = [0.0, 0.0, 0.0], [-1.4, 0.0, 0.0]
    pl = pv.Plotter()
    flipped = pl.add_ruler(point_a, point_b, flip_range=flip_range, flip_side=True)
    swapped = pl.add_ruler(point_b, point_a, flip_range=not flip_range)

    assert flipped.GetPositionCoordinate().GetValue() == (
        swapped.GetPositionCoordinate().GetValue()
    )
    assert flipped.GetPosition2Coordinate().GetValue() == (
        swapped.GetPosition2Coordinate().GetValue()
    )
    assert flipped.GetRange() == swapped.GetRange()


def test_add_ruler_flip_side_renderer_scale():
    pl = pv.Plotter()
    ruler = pl.add_ruler([-1.0, -0.5, 0.0], [1.0, -0.5, 0.0], flip_side=True)
    pl.set_scale(xscale=2, yscale=3)

    assert ruler.GetPositionCoordinate().GetValue() == (2.0, -1.5, 0.0)
    assert ruler.GetPosition2Coordinate().GetValue() == (-2.0, -1.5, 0.0)


@pytest.mark.parametrize('number_labels', [2, 5, 6, 15])
def test_add_ruler_number_labels(number_labels):
    pl = pv.Plotter()
    ruler = pl.add_ruler([0.0, 0.0, 0.0], [2.8, 0.0, 0.0], number_labels=number_labels)
    step = 2.8 / (number_labels - 1)
    values = _ruler_label_values(ruler)
    assert values == pytest.approx([step * i for i in range(number_labels)])
    assert values[0] == pytest.approx(0.0)
    assert values[-1] == pytest.approx(2.8)


def test_add_ruler_labels_without_count():
    pl = pv.Plotter()
    ruler = pl.add_ruler([0.0, 0.0, 0.0], [2.8, 0.0, 0.0])
    assert _ruler_label_values(ruler) == pytest.approx([0.5 * i for i in range(6)])


@pytest.mark.needs_vtk_version(9, 4, 0, reason='SnapLabelsToGrid was added in VTK 9.4.0')
@pytest.mark.parametrize(
    ('number_labels', 'expected'),
    [
        (2, [0.0, 1.5]),
        (3, [0.0, 1.0, 2.0]),
        (6, [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]),
        (15, [0.18 * i for i in range(16)]),
    ],
)
def test_add_ruler_snap_labels(number_labels, expected):
    pl = pv.Plotter()
    ruler = pl.add_ruler(
        [0.0, 0.0, 0.0], [2.8, 0.0, 0.0], number_labels=number_labels, snap_labels=True
    )
    assert _ruler_label_values(ruler) == pytest.approx(expected)


@pytest.mark.needs_vtk_version(9, 4, 0, reason='SnapLabelsToGrid was added in VTK 9.4.0')
def test_add_ruler_snap_labels_without_count():
    pl = pv.Plotter()
    ruler = pl.add_ruler([0.0, 0.0, 0.0], [2.8, 0.0, 0.0], snap_labels=True)
    assert _ruler_label_values(ruler) == pytest.approx([0.6 * i for i in range(5)])


@pytest.mark.needs_vtk_version(9, 4, 0, reason='SnapLabelsToGrid was added in VTK 9.4.0')
def test_add_ruler_snap_labels_flip_range():
    pl = pv.Plotter()
    ruler = pl.add_ruler(
        [0.0, 0.0, 0.0], [2.8, 0.0, 0.0], number_labels=6, snap_labels=True, flip_range=True
    )
    assert _ruler_label_values(ruler) == pytest.approx([2.5, 2.0, 1.5, 1.0, 0.5, 0.0])


@pytest.mark.needs_vtk_version(
    less_than=(9, 4, 0), reason='SnapLabelsToGrid was added in VTK 9.4.0'
)
def test_add_ruler_snap_labels_raises():
    pl = pv.Plotter()
    with pytest.raises(VTKVersionError, match=re.escape('`snap_labels` requires VTK >= 9.4')):
        pl.add_ruler([0.0, 0.0, 0.0], [2.8, 0.0, 0.0], snap_labels=True)


@pytest.mark.parametrize(
    ('number_labels', 'error', 'match'),
    [
        (1, ValueError, 'greater than or equal to 2'),
        (0, ValueError, 'greater than or equal to 2'),
        (2.5, ValueError, 'integer-like'),
        ('two', TypeError, 'real numbers'),
    ],
)
def test_add_ruler_number_labels_raises(number_labels, error, match):
    pl = pv.Plotter()
    with pytest.raises(error, match=match):
        pl.add_ruler([0.0, 0.0, 0.0], [2.8, 0.0, 0.0], number_labels=number_labels)


@pytest.mark.needs_vtk_version(
    less_than=(9, 6, 0), reason='VTK places at most 25 labels below 9.6'
)
def test_add_ruler_number_labels_maximum_raises():
    pl = pv.Plotter()
    with pytest.raises(ValueError, match='less than or equal to 25'):
        pl.add_ruler([0.0, 0.0, 0.0], [2.8, 0.0, 0.0], number_labels=30)


@pytest.mark.needs_vtk_version(9, 6, 0, reason='VTK places at most 25 labels below 9.6')
def test_add_ruler_number_labels_above_vtk_maximum():
    pl = pv.Plotter()
    ruler = pl.add_ruler([0.0, 0.0, 0.0], [2.8, 0.0, 0.0], number_labels=30)
    assert len(_ruler_label_values(ruler)) == 30


def test_plotter_shape():
    pl = pv.Plotter()
    assert isinstance(pl.shape, tuple)
    assert pl.shape == (1, 1)
    assert isinstance(pl.shape[0], int)

    pl = pv.Plotter(shape=(1, 2))
    assert isinstance(pl.shape, tuple)
    assert pl.shape == (1, 2)
    assert isinstance(pl.shape[0], int)


def test_import_obj_with_filename_mtl():
    filename = Path(pv.examples.download_doorman(load=False))

    # test with and without setting filename_mtl
    pl = pv.Plotter()
    pl.import_obj(filename, filename_mtl=None)
    assert pl.actors

    pl = pv.Plotter()
    pl.import_obj(filename, filename_mtl=filename.with_suffix('.mtl'))
    assert pl.actors


def test_off_screen_background_thread_rendering():
    """Off-screen plotters must work on background threads.

    On macOS, vtkCocoaRenderWindow creates an NSWindow by default which
    requires the main thread. ``SetConnectContextToNSView(False)`` creates
    a standalone CGL context instead. On Linux (EGL), background thread
    rendering works out of the box.
    """
    errors = []

    def render_on_thread():
        try:
            pl = pv.Plotter(off_screen=True, window_size=(200, 200))
            pl.add_mesh(pv.Sphere(), color='red')
            img = pl.screenshot()
            assert img is not None
            assert img.shape[0] > 0
            pl.close()
        except Exception as e:  # noqa: BLE001 - reported by the assertion below  # pragma: no cover
            errors.append(e)

    t = threading.Thread(target=render_on_thread, daemon=True)
    t.start()
    t.join(timeout=10)

    assert not t.is_alive(), 'Background thread rendering did not finish'
    assert not errors, f'Background thread rendering failed: {errors[0]}'


def test_supports_open_gl():
    assert supports_open_gl()


def _make_fake_render_window():
    """MagicMock whose Get/Set for NSView context stay in sync."""
    fake = MagicMock()
    fake.GetConnectContextToNSView.return_value = True  # VTK's real default

    def _set_connect(value):
        fake.GetConnectContextToNSView.return_value = value

    fake.SetConnectContextToNSView.side_effect = _set_connect
    return fake


def _invoke_check_depth_peeling():
    fake_render_window = _make_fake_render_window()
    # cleared on both sides: a warm cache would skip the call entirely, and the
    # result computed from the fake window must not outlive this invocation
    check_depth_peeling.cache_clear()
    with patch(
        'pyvista.plotting.utilities.gl_checks._vtk.vtkRenderWindow',
        return_value=fake_render_window,
    ):
        check_depth_peeling()
    check_depth_peeling.cache_clear()
    return fake_render_window


def _invoke_supports_open_gl():
    fake_render_window = _make_fake_render_window()
    tools_mod.SUPPORTS_OPENGL = None  # bypass the module-level cache
    with patch(
        'pyvista.plotting.tools._vtk.vtkRenderWindow',
        return_value=fake_render_window,
    ):
        supports_open_gl()
    return fake_render_window


def _invoke_plotter_offscreen():  # pragma: no cover -- macOS only
    pl = pv.Plotter(off_screen=True)
    ren_win = pl.render_window
    pl.close()
    return ren_win


@dataclass
class _MacOSFixCase:
    id: str
    invoke: Callable[[], MagicMock]


# Test cases for functions that create off-screen render windows.
# These functions all call `_prepare_offscreen_macos_render_window` internally.
# NOTE: report.py has a script that creates an off-screen renderer but is not covered here
_MACOS_FIX_CASES = [
    _MacOSFixCase('check_depth_peeling', _invoke_check_depth_peeling),
    _MacOSFixCase('supports_open_gl', _invoke_supports_open_gl),
    _MacOSFixCase('plotter_off_screen', _invoke_plotter_offscreen),
]


@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS-specific test')
@pytest.mark.parametrize('case', _MACOS_FIX_CASES, ids=lambda c: c.id)
def test_macos_offscreen_render_window_configured(case):  # pragma: no cover -- macOS only
    """Test no macOS phantom window is generated for off-screen plotting."""
    appkit_mock = MagicMock()
    appkit_mock.NSApp.return_value = None  # no application running
    with patch('sys.platform', 'darwin'), patch.dict(sys.modules, {'AppKit': appkit_mock}):
        render_window = case.invoke()

    assert render_window.GetConnectContextToNSView() is False
    # ``Accessory``, not ``Prohibited``: the latter hides the Dock icon but also forbids
    # activation, stranding a later on-screen window behind other applications (#8934).
    appkit_mock.NSApplication.sharedApplication().setActivationPolicy_.assert_called_once_with(
        appkit_mock.NSApplicationActivationPolicyAccessory,
    )


@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS-specific test')
@pytest.mark.parametrize('case', _MACOS_FIX_CASES, ids=lambda c: c.id)
def test_macos_offscreen_keeps_visible_application_in_dock(case):  # pragma: no cover -- macOS only
    """Test a host GUI application keeps its Dock icon and menu bar.

    The activation policy is process-global, so demoting it for an off-screen
    render window would strip both from a Qt application embedding a plotter.
    """
    appkit_mock = MagicMock()
    appkit_mock.NSApp.return_value.activationPolicy.return_value = (
        appkit_mock.NSApplicationActivationPolicyRegular
    )
    with patch('sys.platform', 'darwin'), patch.dict(sys.modules, {'AppKit': appkit_mock}):
        render_window = case.invoke()

    assert render_window.GetConnectContextToNSView() is False
    appkit_mock.NSApplication.sharedApplication().setActivationPolicy_.assert_not_called()


@pytest.mark.parametrize(
    ('value', 'expected'),
    [('backface', 'back'), ('f', 'front'), (True, 'back'), (False, 'none')],
)
def test_backface_params_culling(sphere, value, expected):
    pl = pv.Plotter()
    actor = pl.add_mesh(sphere, backface_params={'culling': value})
    assert actor.backface_prop.culling == expected
    pl.close()


def test_close_warns_when_movie_writer_fails():
    pl = pv.Plotter()
    pl.mwriter = MagicMock()
    pl.mwriter.close.side_effect = OSError('disk full')
    with pytest.warns(UserWarning, match='disk full'):
        pl.close()
    assert pl.mwriter is None


def test_close_propagates_keyboard_interrupt_from_movie_writer():
    pl = pv.Plotter()
    pl.mwriter = MagicMock()
    pl.mwriter.close.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        pl.close()
    assert pl.mwriter is None
    pl.close()


def test_generate_orbital_path_viewup_raises():
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere())
    match = (
        'viewup has shape (2,) which is not allowed. Shape must be one of [(3,), (1, 3), (3, 1)].'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        pl.generate_orbital_path(viewup=[0, 1], shift=1.0)


def test_generate_orbital_path_viewup_column():
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere())
    path = pl.generate_orbital_path(viewup=np.array([[0.0], [0.0], [1.0]]), shift=1.0)
    expected = pl.generate_orbital_path(viewup=(0.0, 0.0, 1.0), shift=1.0)
    assert np.array_equal(path.points, expected.points)
