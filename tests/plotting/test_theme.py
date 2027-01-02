from __future__ import annotations

import json
import os
import re
from typing import get_args

from hypothesis import HealthCheck
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st
import matplotlib as mpl
import numpy as np
import pytest

import pyvista as pv
from pyvista import _vtk
from pyvista import colors
from pyvista.examples.downloads import download_file
import pyvista.plotting
from pyvista.plotting._typing import ThemeOptions
from pyvista.plotting.themes import DarkTheme
from pyvista.plotting.themes import Theme
from pyvista.plotting.themes import _ColorbarConfig
from pyvista.plotting.themes import _set_plot_theme_from_env
from pyvista.plotting.themes import _SliderStyleConfig
from pyvista.plotting.themes import _VerticalColorbarConfig

# Theme attributes which supply the default of a Property attribute.
THEME_PROPERTY_DEFAULTS = {
    'edge_opacity': 'edge_opacity',
    'lighting_params.ambient': 'ambient',
    'lighting_params.diffuse': 'diffuse',
    'lighting_params.interpolation': 'interpolation',
    'lighting_params.metallic': 'metallic',
    'lighting_params.roughness': 'roughness',
    'lighting_params.specular': 'specular',
    'lighting_params.specular_power': 'specular_power',
    'line_width': 'line_width',
    'opacity': 'opacity',
    'point_size': 'point_size',
}

# Theme attributes with no Property counterpart, which document their own range.
THEME_OWN_RANGES = {
    'silhouette.decimate': (0.0, 1.0),
    'silhouette.opacity': (0.0, 1.0),
    'slider_styles.modern.cap_opacity': (0.0, 1.0),
}

# Valid range of every theme attribute with a two-sided range check.
THEME_RANGES = {
    'edge_opacity': (0.0, 1.0),
    'lighting_params.ambient': (0.0, 1.0),
    'lighting_params.diffuse': (0.0, 1.0),
    'lighting_params.metallic': (0.0, 1.0),
    'lighting_params.roughness': (0.0, 1.0),
    'lighting_params.specular': (0.0, 1.0),
    'lighting_params.specular_power': (0.0, 128.0),
    'line_width': (0.0, np.inf),
    'opacity': (0.0, 1.0),
    'point_size': (0.0, np.inf),
    'silhouette.decimate': (0.0, 1.0),
    'silhouette.opacity': (0.0, 1.0),
    'slider_styles.modern.cap_opacity': (0.0, 1.0),
}


@pytest.fixture
def default_theme():
    return pv.plotting.themes.Theme()


def _owner_of(theme, path):
    """Return the object holding the last name of a dotted attribute path."""
    *parents, _ = path.split('.')
    for parent in parents:
        theme = getattr(theme, parent)
    return theme


@pytest.mark.parametrize(('path', 'rng'), THEME_RANGES.items(), ids=THEME_RANGES)
def test_theme_range_is_validated(default_theme, path, rng):
    name = path.rsplit('.', maxsplit=1)[-1]
    owner = _owner_of(default_theme, path)
    lower, upper = rng

    setattr(owner, name, lower)
    assert getattr(owner, name) == lower
    with pytest.raises(ValueError, match=f'{name} values must all be greater than or equal'):
        setattr(owner, name, lower - 1.0)

    if np.isfinite(upper):
        setattr(owner, name, upper)
        assert getattr(owner, name) == upper
        with pytest.raises(ValueError, match=f'{name} values must all be less than or equal'):
            setattr(owner, name, upper + 1.0)

    else:
        setattr(owner, name, 1e6)
        assert getattr(owner, name) == 1e6
        with pytest.raises(ValueError, match=f'{name} values must all be less than inf'):
            setattr(owner, name, np.inf)


@pytest.mark.parametrize(
    ('path', 'prop_name'), THEME_PROPERTY_DEFAULTS.items(), ids=THEME_PROPERTY_DEFAULTS
)
def test_theme_default_cross_references_property(default_theme, path, prop_name):
    name = path.rsplit('.', maxsplit=1)[-1]
    owner = _owner_of(default_theme, path)
    theme_doc = getattr(type(owner), name).__doc__
    property_doc = getattr(pv.Property, prop_name).__doc__

    assert f':attr:`pyvista.Property.{prop_name}`' in theme_doc
    assert f':attr:`pyvista.plotting.themes.{type(owner).__name__}.{name}`' in property_doc
    assert 'Must be in the range' not in theme_doc


@pytest.mark.parametrize(('path', 'rng'), THEME_OWN_RANGES.items(), ids=THEME_OWN_RANGES)
def test_theme_own_range_is_documented(default_theme, path, rng):
    name = path.rsplit('.', maxsplit=1)[-1]
    owner = _owner_of(default_theme, path)
    lower, upper = rng
    assert f'Must be in the range ``[{lower}, {upper}]``.' in getattr(type(owner), name).__doc__


@pytest.mark.parametrize('trame', [1, None, object(), True, pv.Sphere()])
def test_theme_trame_raises(default_theme: pv.themes.Theme, trame):
    match = f'trame must be an instance of {pv.themes._TrameConfig}. Got {type(trame)} instead.'
    with pytest.raises(TypeError, match=re.escape(match)):
        default_theme.trame = trame


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(image_scale=st.integers().filter(lambda x: x < 1))
def test_theme_image_scale_raises(default_theme: pv.themes.Theme, image_scale):
    with pytest.raises(
        ValueError, match='image_scale values must all be greater than or equal to 1'
    ):
        default_theme.image_scale = image_scale


@pytest.mark.parametrize('lighting_params', [1, None, object(), True, pv.Sphere()])
def test_theme_lightning_params_raises(default_theme: pv.themes.Theme, lighting_params):
    match = (
        f'lighting_params must be an instance of {pv.themes._LightingConfig}. '
        f'Got {type(lighting_params)} instead.'
    )
    with pytest.raises(TypeError, match=re.escape(match)):
        default_theme.lighting_params = lighting_params


@pytest.mark.parametrize(
    'parm',
    [('enabled', True), ('occlusion_ratio', 0.5), ('number_of_peels', 2)],
)
def test_depth_peeling_config(default_theme, parm):
    attr, value = parm
    assert hasattr(default_theme.depth_peeling, attr)
    setattr(default_theme.depth_peeling, attr, value)
    assert getattr(default_theme.depth_peeling, attr) == value


def test_depth_peeling_eq(default_theme):
    my_theme = pv.plotting.themes.Theme()
    my_theme.depth_peeling.enabled = not my_theme.depth_peeling.enabled
    assert my_theme.depth_peeling != default_theme.depth_peeling
    assert my_theme.depth_peeling != 1


@pytest.mark.parametrize(
    'parm',
    [
        ('color', (0.1, 0.1, 0.1)),
        ('line_width', 1),
        ('opacity', 1.0),
        ('feature_angle', 20),
        ('decimate', 0.5),
    ],
)
def test_silhouette_config(default_theme, parm):
    attr, value = parm
    assert hasattr(default_theme.silhouette, attr)
    setattr(default_theme.silhouette, attr, value)
    assert getattr(default_theme.silhouette, attr) == value


def test_depth_silhouette_eq(default_theme):
    my_theme = pv.plotting.themes.Theme()
    my_theme.silhouette.opacity = 0.11111
    assert my_theme.silhouette != default_theme.silhouette
    assert my_theme.silhouette != 1


def test_depth_silhouette_opacity_outside_clamp():
    my_theme = pv.plotting.themes.Theme()
    with pytest.raises(ValueError):  # noqa: PT011
        my_theme.silhouette.opacity = 10
    with pytest.raises(ValueError):  # noqa: PT011
        my_theme.silhouette.opacity = -1
    with pytest.raises(TypeError, match='opacity must have real numbers'):
        my_theme.silhouette.opacity = True


@pytest.mark.parametrize(
    'parm',
    [
        ('slider_length', 0.03),
        ('slider_width', 0.02),
        ('slider_color', (0.5, 0.5, 0.3)),
        ('tube_width', 0.02),
        ('tube_color', (0.5, 0.5, 0.5)),
        ('cap_opacity', 0.5),
        ('cap_length', 0.02),
        ('cap_width', 0.04),
    ],
)
@pytest.mark.parametrize('style', [('modern'), ('classic')])
def test_slider_style_config(default_theme, parm, style):
    attr, value = parm

    slider_style = getattr(default_theme.slider_styles, style)
    assert hasattr(slider_style, attr)
    setattr(slider_style, attr, value)
    assert getattr(slider_style, attr) == value


def test_slider_style_config_eq(default_theme):
    assert default_theme.slider_styles.modern != default_theme.slider_styles.classic
    assert default_theme.slider_styles.modern != 1


def test_slider_style_eq(default_theme):
    my_theme = pv.plotting.themes.Theme()
    my_theme.slider_styles.modern.slider_length *= 2
    assert default_theme.slider_styles != my_theme.slider_styles


def test_invalid_color_str_single_char():
    with pytest.raises(ValueError):  # noqa: PT011
        colors.Color('x')


def test_color_str():
    clr = colors.Color('k')
    assert clr == (0.0, 0.0, 0.0)
    clr = colors.Color('black')
    assert clr == (0.0, 0.0, 0.0)
    clr = colors.Color('white')
    assert clr == (1.0, 1.0, 1.0)
    with pytest.raises(ValueError):  # noqa: PT011
        colors.Color('not a color')


def test_font():
    font = pv.parse_font_family('times')
    assert font == _vtk.VTK_TIMES
    match = (
        "font_family 'not a font' is not valid. font_family must be one of: \n"
        "\t['arial', 'courier', 'times']"
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.parse_font_family('not a font')


def test_font_eq(default_theme):
    defa_theme = pv.plotting.themes.Theme()
    assert defa_theme.font == default_theme.font

    paraview_theme = pv.plotting.themes.ParaViewTheme()
    assert paraview_theme.font != default_theme.font
    assert paraview_theme.font != 1


def test_font_family(default_theme):
    font = 'courier'
    default_theme.font.family = font
    assert default_theme.font.family == font

    with pytest.raises(ValueError):  # noqa: PT011
        default_theme.font.family = 'bla'


def test_font_title_size(default_theme):
    default_theme.font.title_size = None
    assert default_theme.font.title_size is None


def test_font_label_size(default_theme):
    default_theme.font.label_size = None
    assert default_theme.font.label_size is None


def test_font_fmt(default_theme):
    fmt = '{:.6e}'
    default_theme.font.fmt = fmt
    assert default_theme.font.fmt == fmt


def test_axes_eq(default_theme):
    assert default_theme.axes == pv.plotting.themes.Theme().axes

    theme = pv.plotting.themes.Theme()
    theme.axes.box = not default_theme.axes.box
    assert default_theme.axes != theme.axes
    assert default_theme.axes != 1


def test_theme_wrong_type(default_theme):
    with pytest.raises(TypeError):
        default_theme.font = None
    with pytest.raises(TypeError):
        default_theme.colorbar_horizontal = None
    with pytest.raises(TypeError):
        default_theme.colorbar_vertical = None
    with pytest.raises(TypeError):
        default_theme.depth_peeling = None
    with pytest.raises(TypeError):
        default_theme.silhouette = None
    with pytest.raises(TypeError):
        default_theme.slider_styles = None
    with pytest.raises(TypeError):
        default_theme.slider_styles.classic = None
    with pytest.raises(TypeError):
        default_theme.slider_styles.modern = None
    with pytest.raises(TypeError):
        default_theme.axes = None


def test_axes_box(default_theme):
    new_value = not default_theme.axes.box
    default_theme.axes.box = new_value
    assert default_theme.axes.box == new_value


def test_axes_color(default_theme):
    new_value = pyvista.plotting.Color('black')
    assert default_theme.axes.x_color != new_value
    default_theme.axes.x_color = new_value
    assert default_theme.axes.x_color == new_value

    assert default_theme.axes.y_color != new_value
    default_theme.axes.y_color = new_value
    assert default_theme.axes.y_color == new_value

    new_value = pyvista.plotting.Color('black')
    assert default_theme.axes.z_color != new_value
    default_theme.axes.z_color = new_value
    assert default_theme.axes.z_color == new_value


def test_axes_show(default_theme):
    new_value = not default_theme.axes.show
    default_theme.axes.show = new_value
    assert default_theme.axes.show == new_value


def test_colorbar_eq(default_theme):
    theme = pv.plotting.themes.Theme()
    assert default_theme.colorbar_horizontal == theme.colorbar_horizontal

    assert default_theme.colorbar_horizontal != 1
    assert default_theme.colorbar_horizontal != theme.colorbar_vertical


def test_colorbar_height(default_theme):
    height = 0.3
    default_theme.colorbar_horizontal.height = height
    assert default_theme.colorbar_horizontal.height == height


def test_colorbar_width(default_theme):
    width = 0.3
    default_theme.colorbar_horizontal.width = width
    assert default_theme.colorbar_horizontal.width == width


def test_colorbar_position_x(default_theme):
    position_x = 0.3
    default_theme.colorbar_horizontal.position_x = position_x
    assert default_theme.colorbar_horizontal.position_x == position_x


def test_colorbar_position_y(default_theme):
    position_y = 0.3
    default_theme.colorbar_horizontal.position_y = position_y
    assert default_theme.colorbar_horizontal.position_y == position_y


def test_colorbar_title_pad(default_theme):
    title_pad = 0.3
    default_theme.colorbar_horizontal.title_pad = title_pad
    assert default_theme.colorbar_horizontal.title_pad == title_pad


@pytest.mark.parametrize('theme', pv.plotting.themes._NATIVE_THEMES)
def test_themes(theme):
    try:
        pv.set_plot_theme(theme.name)
        assert pv.global_theme == theme.value()
    finally:
        # always return to testing theme
        pv.set_plot_theme('testing')


def test_theme_options_literal_matches_native_themes():
    # ``ThemeOptions`` is a hand-written ``Literal`` covering only the distinct,
    # user-facing built-in themes; it must stay in sync with ``_NATIVE_THEMES``
    # minus the names deliberately left out (see ``ThemeOptions``'s comment).
    # Use ``__members__`` since plain iteration skips value-aliases like ``default``.
    excluded = {'default', 'vtk', 'testing', 'document_build'}
    literal_names = set(get_args(ThemeOptions))
    native_names = set(pv.plotting.themes._NATIVE_THEMES.__members__)
    assert literal_names == native_names - excluded


def test_invalid_theme():
    with pytest.raises(ValueError):  # noqa: PT011
        pv.set_plot_theme('this is not a valid theme')


def test_invalid_theme_type_error():
    with pytest.raises(TypeError):
        pv.set_plot_theme(1)


def test_set_theme():
    theme = pv.plotting.themes.DarkTheme()
    try:
        pv.set_plot_theme(theme)
        assert pv.global_theme == theme
    finally:
        # always return to testing theme
        pv.set_plot_theme('testing')


def test_invalid_load_theme(default_theme):
    with pytest.raises(TypeError):
        default_theme.load_theme(123)


def test_window_size(default_theme):
    with pytest.raises(
        ValueError,
        match=re.escape('window_size has shape (3,) which is not allowed. Shape must be 2.'),
    ):
        default_theme.window_size = [1, 2, 3]

    with pytest.raises(
        ValueError,
        match=re.escape('window_size has shape (2, 2) which is not allowed. Shape must be 2.'),
    ):
        default_theme.window_size = [[1, 2], [3, 4]]

    with pytest.raises(
        ValueError, match='window_size values must all be greater than or equal to 0'
    ):
        default_theme.window_size = [-1, -2]

    with pytest.raises(
        ValueError, match='window_size values must all be greater than or equal to 0'
    ):
        default_theme.window_size = [np.nan, 1]

    with pytest.raises(TypeError, match='window_size must have real numbers'):
        default_theme.window_size = [True, False]

    window_size = [1, 1]
    default_theme.window_size = window_size
    assert default_theme.window_size == window_size


def test_camera(default_theme):
    match = (
        f'camera must be an instance of any type ({dict}, {pv.plotting.themes._CameraConfig}). '
        f'Got {list} instead.'
    )
    with pytest.raises(TypeError, match=re.escape(match)):
        default_theme.camera = [1, 0, 0]
    with pytest.raises(ValueError, match='Camera up vector cannot be zero'):
        default_theme.camera = {'viewup': [0, 0, 0]}

    # test _CameraConfig usage
    default_theme.camera = {'position': [1, 0, 0]}
    default_theme.camera = {'viewup': [1, 0, 0]}

    # test dict style usage
    camera = {'position': [1, 0, 1], 'viewup': [1, 0, 1]}
    default_theme.camera = camera

    assert default_theme.camera.position == tuple(camera['position'])
    assert default_theme.camera.viewup == tuple(camera['viewup'])


def test_camera_vectors_are_validated(default_theme):
    default_theme.camera.position = np.array([1, 2, 3])

    assert default_theme.camera.position == (1.0, 2.0, 3.0)

    with pytest.raises(ValueError, match='which is not allowed'):
        default_theme.camera.position = [1, 2]

    with pytest.raises(ValueError, match=re.escape('Camera up vector cannot be zero.')):
        default_theme.camera.viewup = [0, 0, 0]


def test_camera_parallel_projection(default_theme):
    assert not default_theme.camera.parallel_projection
    pl = pv.Plotter(theme=default_theme)
    assert not pl.parallel_projection

    default_theme.camera.parallel_projection = True
    assert default_theme.camera.parallel_projection
    pl2 = pv.Plotter(theme=default_theme)
    assert pl2.parallel_projection


def test_camera_parallel_scale(default_theme):
    assert default_theme.camera.parallel_scale == 1.0
    pl = pv.Plotter(theme=default_theme)
    assert pl.parallel_scale == 1.0

    default_theme.camera.parallel_scale = 2.0
    assert default_theme.camera.parallel_scale == 2.0
    pl2 = pv.Plotter(theme=default_theme)
    assert pl2.parallel_scale == 2.0


@pytest.mark.parametrize('cmap', ['jet', mpl.colormaps['jet'], ['red', 'green', 'blue']])
def test_cmap(default_theme, cmap):
    default_theme.cmap = cmap
    assert default_theme.cmap == cmap


def test_cmap_raises(default_theme):
    match = "Invalid colormap 'not a color map'"
    with pytest.raises(ValueError, match=match):
        default_theme.cmap = 'not a color map'

    match = (
        "cmap must be an instance of any type (<class 'str'>, <class 'list'>, "
        "<class 'matplotlib.colors.Colormap'>). Got <class 'NoneType'> instead."
    )
    with pytest.raises(TypeError, match=re.escape(match)):
        default_theme.cmap = None


def test_volume_mapper(default_theme):
    assert hasattr(default_theme, 'volume_mapper')
    volume_mapper = 'gpu'
    default_theme.volume_mapper = volume_mapper
    assert default_theme.volume_mapper == volume_mapper

    with pytest.raises(ValueError, match="volume_mapper 'invalid' is not valid"):
        default_theme.volume_mapper = 'invalid'


def test_interactor_style(default_theme):
    default_theme.interactor_style = 'terrain_style'

    assert default_theme.interactor_style == 'terrain_style'


def test_interactor_style_raises(default_theme):
    with pytest.raises(TypeError, match='Interactor style must be a string'):
        default_theme.interactor_style = 1

    with pytest.raises(ValueError, match='Invalid interactor style'):
        default_theme.interactor_style = 'not_a_style'


def test_set_hidden_line_removal(default_theme):
    default_theme.hidden_line_removal = True
    assert default_theme.hidden_line_removal is True
    default_theme.hidden_line_removal = False
    assert default_theme.hidden_line_removal is False


@pytest.mark.parametrize(
    'parm',
    [
        ('background', (0.1, 0.2, 0.3)),
        ('auto_close', False),
        ('notebook', False),
        ('full_screen', True),
        ('nan_color', (0.5, 0.5, 0.5)),
        ('edge_color', (1.0, 0.0, 0.0)),
        ('border_color', (0.25, 0.5, 0.75)),
        ('border_width', 2.5),
        ('outline_color', (1.0, 0.0, 0.0)),
        ('floor_color', (1.0, 0.0, 0.0)),
        ('show_scalar_bar', False),
        ('lighting', False),
        ('interactive', False),
        ('render_points_as_spheres', True),
        ('transparent_background', True),
        ('transparent_background', 'straight'),
        ('title', 'test_title'),
        ('multi_samples', 10),
        ('multi_rendering_splitting_position', 0.1),
        ('smooth_shading', True),
        ('name', 'test_theme'),
        ('split_sharp_edges', True),
        ('sharp_edges_feature_angle', 45.0),
    ],
)
def test_theme_parm(default_theme, parm):
    attr, value = parm
    assert hasattr(default_theme, attr)
    setattr(default_theme, attr, value)
    assert getattr(default_theme, attr) == value


def test_theme_colorbar_orientation(default_theme):
    orient = 'vertical'
    default_theme.colorbar_orientation = orient
    assert default_theme.colorbar_orientation == orient

    with pytest.raises(ValueError, match="colorbar_orientation 'invalid' is not valid"):
        default_theme.colorbar_orientation = 'invalid'


def test_restore_defaults(default_theme):
    orig_value = default_theme.show_edges
    default_theme.show_edges = not orig_value
    default_theme.restore_defaults()
    assert default_theme.show_edges == orig_value


def test_repr(default_theme):
    rep = str(default_theme)
    assert 'Background' in rep
    assert default_theme.cmap in rep
    assert str(default_theme.colorbar_orientation) in rep
    assert default_theme._name.capitalize() in rep

    # verify that the key for each line in the repr is less than the minimum
    # key size. This makes sure that any new keys are either less than the size
    # of the key in the repr or the key length is increased
    for line in rep.splitlines():
        if ':' in line:
            pref, *_rest = line.split(':', 1)
            assert pref.endswith(' '), f'Key str too long or need to raise key length:\n{pref!r}'


def test_theme_slots(default_theme):
    # verify we can't create an arbitrary attribute
    with pytest.raises(AttributeError, match='has no attribute'):
        default_theme.new_attr = 1

    # verify we can't create an arbitrary attribute on an attribute
    assert default_theme.lighting_params
    with pytest.raises(AttributeError, match='has no attribute'):
        default_theme.lighting_params.new_attr = 1

    # subclasses should also prevent arbitrary attributes
    theme = DarkTheme()
    with pytest.raises(AttributeError, match='has no attribute'):
        theme.new_attr = 1

    assert theme.lighting_params
    with pytest.raises(AttributeError, match='has no attribute'):
        theme.lighting_params.new_attr = 1


def test_theme_eq():
    defa_theme0 = pv.plotting.themes.Theme()
    defa_theme1 = pv.plotting.themes.Theme()
    assert defa_theme0 == defa_theme1
    dark_theme = pv.plotting.themes.DarkTheme()
    assert defa_theme0 != dark_theme

    # for coverage
    assert defa_theme0 != 'apple'


def test_plotter_set_theme():
    """Test that the plotter theme is set to the new theme"""

    my_theme = pv.plotting.themes.Theme()
    my_theme.color = [1.0, 0.0, 0.0]
    pl = pv.Plotter(theme=my_theme)
    assert pl.theme.color == my_theme.color
    assert pv.global_theme.color != pl.theme.color


def test_load_theme(tmpdir, default_theme):
    filename = str(tmpdir.mkdir('tmpdir').join('tmp.json'))
    pv.plotting.themes.DarkTheme().save(filename)
    loaded_theme = pv.load_theme(filename)
    assert loaded_theme == pv.plotting.themes.DarkTheme()

    default_theme.load_theme(filename)
    assert default_theme == pv.plotting.themes.DarkTheme()


def test_load_theme_skips_jupyter_extension_available(tmp_path, default_theme):
    assert 'jupyter_extension_available' not in default_theme.to_dict()['trame']

    dict_ = pv.plotting.themes.DarkTheme().to_dict()
    del dict_['before_close_callback']
    dict_['trame']['jupyter_extension_available'] = True
    filename = tmp_path / 'theme.json'
    filename.write_text(json.dumps(dict_))

    loaded_theme = pv.load_theme(filename)
    assert loaded_theme == pv.plotting.themes.DarkTheme()


def test_colorbar_and_slider_style_defaults(default_theme):
    horizontal = {
        'width': 0.6,
        'height': 0.08,
        'position_x': 0.35,
        'position_y': 0.05,
        'title_pad': 0.5,
        'stacking_gap': None,
    }
    vertical = {
        'width': 0.08,
        'height': 0.45,
        'position_x': 0.9,
        'position_y': 0.02,
        'title_pad': 0.5,
        'stacking_gap': None,
        'rotate_title': False,
    }
    classic = {
        'name': 'classic',
        'slider_length': 0.02,
        'slider_width': 0.04,
        'slider_color': pv.Color('gray').to_dict(),
        'tube_width': 0.005,
        'tube_color': pv.Color('white').to_dict(),
        'cap_opacity': 1.0,
        'cap_length': 0.01,
        'cap_width': 0.02,
    }
    modern = classic | {
        'name': 'modern',
        'slider_color': pv.Color((110, 113, 117)).to_dict(),
        'tube_width': 0.04,
        'tube_color': pv.Color((178, 179, 181)).to_dict(),
        'cap_opacity': 0.0,
    }
    assert _ColorbarConfig().to_dict() == horizontal
    assert _VerticalColorbarConfig().to_dict() == vertical
    assert _SliderStyleConfig().to_dict() == classic
    assert default_theme.colorbar_horizontal.to_dict() == horizontal
    assert default_theme.colorbar_vertical.to_dict() == vertical
    assert default_theme.slider_styles.to_dict() == {'classic': classic, 'modern': modern}


def test_load_theme_unknown_key(default_theme):
    dict_ = default_theme.to_dict()
    dict_['a_stale_removed_property'] = True
    with pytest.warns(UserWarning, match="'Theme' has no attribute 'a_stale_removed_property'"):
        loaded_theme = Theme.from_dict(dict_)
    assert loaded_theme == default_theme


@pytest.mark.parametrize(
    ('keys', 'value', 'match'),
    [
        (('trame', 'jupyter_extension_enabled'), True, 'pip install trame_jupyter_extension'),
        (('logo_file',), 'missing_logo.png', r'Logo file \(missing_logo.png\) not found'),
    ],
    ids=['trame-extension', 'logo-file'],
)
def test_load_theme_rejected_value(monkeypatch, default_theme, keys, value, match):
    monkeypatch.delenv('TRAME_JUPYTER_WWW', raising=False)
    dict_ = default_theme.to_dict()
    *parents, key = keys
    target = dict_
    for parent in parents:
        target = target[parent]
    target[key] = value

    with pytest.warns(UserWarning, match=match) as record:
        loaded_theme = Theme.from_dict(dict_)
    assert len(record) == 1
    assert f'cannot set {key!r} to {value!r}. Ignoring it.' in str(record[0].message)
    assert loaded_theme == default_theme


@pytest.mark.parametrize('name', ['colorbar_horizontal', 'colorbar_vertical'])
def test_load_theme_partial_colorbar(default_theme, name):
    loaded_theme = Theme.from_dict({name: {'width': 0.3}})
    getattr(default_theme, name).width = 0.3
    assert loaded_theme == default_theme


@pytest.mark.parametrize('style', ['classic', 'modern'])
def test_load_theme_partial_slider_style(default_theme, style):
    loaded_theme = Theme.from_dict({'slider_styles': {style: {'cap_length': 0.05}}})
    getattr(default_theme.slider_styles, style).cap_length = 0.05
    assert loaded_theme == default_theme


def test_load_theme_partial_keeps_subclass_values():
    class CustomTheme(Theme):
        def __init__(self):
            super().__init__()
            self.colorbar_vertical.width = 0.2

    loaded_theme = CustomTheme.from_dict({'colorbar_vertical': {'height': 0.3}})
    assert loaded_theme.colorbar_vertical.width == 0.2
    assert loaded_theme.colorbar_vertical.height == 0.3


def test_load_theme_partial_does_not_modify_shared_config(default_theme):
    class CustomTheme(Theme):
        def __init__(self):
            super().__init__()
            self.load_theme(default_theme)

    dict_ = {'font': {'size': 77}, 'slider_styles': {'modern': {'cap_length': 0.05}}}
    loaded_theme = CustomTheme.from_dict(dict_)
    assert loaded_theme.font.size == 77
    assert loaded_theme.slider_styles.modern.cap_length == 0.05
    assert default_theme == Theme()


def test_save_interactor_style(tmpdir, default_theme):
    filename = str(tmpdir.mkdir('tmpdir').join('tmp.json'))
    default_theme.interactor_style = 'terrain_style'

    default_theme.save(filename)
    loaded_theme = pv.load_theme(filename)

    assert loaded_theme.interactor_style == 'terrain_style'
    assert loaded_theme == default_theme


def test_save_before_close_callback(tmpdir, default_theme):
    filename = str(tmpdir.mkdir('tmpdir').join('tmp.json'))
    dark_theme = pv.plotting.themes.DarkTheme()

    def fun(plotter):
        """Assigned to the theme, never called: the theme is saved, not used."""

    dark_theme.before_close_callback = fun
    assert dark_theme != pv.plotting.themes.DarkTheme()
    dark_theme.save(filename)

    # fun is stripped from the theme
    loaded_theme = pv.load_theme(filename)
    assert loaded_theme == pv.plotting.themes.DarkTheme()

    default_theme.load_theme(filename)
    assert default_theme == pv.plotting.themes.DarkTheme()


def test_anti_aliasing(default_theme):
    with pytest.raises(ValueError, match="anti_aliasing 'invalid value' is not valid"):
        default_theme.anti_aliasing = 'invalid value'

    match = "anti_aliasing must be an instance of <class 'str'>. Got <class 'int'> instead."
    with pytest.raises(TypeError, match=re.escape(match)):
        default_theme.anti_aliasing = 42


@pytest.mark.skip_egl('Requires non-OSMesa/EGL VTK build.')
def test_anti_aliasing_fxaa(default_theme):
    default_theme.anti_aliasing = 'fxaa'
    assert default_theme.anti_aliasing == 'fxaa'
    pl = pv.Plotter(theme=default_theme)
    assert pl.renderer.GetUseFXAA()


def test_anti_aliasing_ssaa(default_theme):
    # default should is not enabled
    if default_theme.anti_aliasing != 'ssaa':
        pl = pv.Plotter(theme=default_theme)
        assert 'vtkSSAAPass' not in pl.renderer._render_passes._passes

    default_theme.anti_aliasing = 'ssaa'
    assert default_theme.anti_aliasing == 'ssaa'
    pl = pv.Plotter(theme=default_theme)
    assert 'vtkSSAAPass' in pl.renderer._render_passes._passes


def test_anti_aliasing_msaa(default_theme):
    if default_theme.anti_aliasing != 'msaa':
        pl = pv.Plotter(theme=default_theme)
        assert pl.render_window.GetMultiSamples() == 0

    default_theme.anti_aliasing = 'msaa'
    default_theme.multi_samples = 4
    assert default_theme.anti_aliasing == 'msaa'
    pl = pv.Plotter(theme=default_theme)
    assert pl.render_window.GetMultiSamples() == default_theme.multi_samples


def test_above_range_color(default_theme):
    default_theme.above_range_color = 'r'
    assert isinstance(default_theme.above_range_color, pv.Color)


def test_below_range_color(default_theme):
    default_theme.below_range_color = 'b'
    assert isinstance(default_theme.below_range_color, pv.Color)


@pytest.mark.usefixtures('verify_image_cache')
def test_user_logo(default_theme):
    default_theme.logo_file = download_file('vtk.png')
    pl = pv.Plotter()
    pl.add_logo_widget()
    pl.show()

    with pytest.raises(FileNotFoundError):
        default_theme.logo_file = 'not a file'


def test_allow_empty_mesh(default_theme):
    default_theme.allow_empty_mesh = True
    pl = pv.Plotter(theme=default_theme)
    pl.add_mesh(pv.PolyData())


def test_user_theme():
    class MyTheme(Theme):
        def __init__(self):
            """Initialize the theme."""
            super().__init__()
            self.background = 'lightgrey'
            self.color = '#1f77b4'

            self.lighting_params.interpolation = 'Phong'
            self.lighting_params.ambient = 0.15
            self.lighting_params.diffuse = 0.45
            self.lighting_params.specular = 0.85
            self.lighting_params.roughness = 0.25  # PBR
            self.lighting_params.metallic = 0.35  # PBR

            self.smooth_shading = True
            self.render_lines_as_tubes = True
            self.line_width = 8
            self.point_size = 9

    theme = MyTheme()
    sphere = pv.Sphere()
    lines = sphere.extract_all_edges()
    points = pv.PolyData(sphere.points)
    try:
        pv.set_plot_theme(theme)

        pl = pv.Plotter()
        assert pl.background_color == theme.background
        sactor = pl.add_mesh(sphere)
        assert sactor.prop.color == theme.color
        assert sactor.prop.interpolation.value == theme.lighting_params.interpolation
        assert sactor.prop.ambient == theme.lighting_params.ambient
        assert sactor.prop.diffuse == theme.lighting_params.diffuse
        assert sactor.prop.specular == theme.lighting_params.specular

        lactor = pl.add_mesh(lines)
        assert lactor.prop.render_lines_as_tubes == theme.render_lines_as_tubes
        assert lactor.prop.line_width == theme.line_width

        pactor = pl.add_mesh(points)
        assert pactor.prop.point_size == theme.point_size

        pl = pv.Plotter()
        sactor = pl.add_mesh(sphere, pbr=True)
        assert sactor.prop.roughness == theme.lighting_params.roughness
        assert sactor.prop.metallic == theme.lighting_params.metallic

    finally:
        # always return to testing theme
        pv.set_plot_theme('testing')


def test_set_plot_theme_from_env():
    os.environ['PYVISTA_PLOT_THEME'] = 'not a valid theme'
    try:
        with pytest.warns(UserWarning, match='Invalid'):
            _set_plot_theme_from_env()
    finally:
        os.environ.pop('PYVISTA_PLOT_THEME', None)


def test_trame_config():
    trame_config = pv.plotting.themes._TrameConfig()

    # Enabling extension when extension is not available should raise exception
    assert not trame_config.jupyter_extension_available
    with pytest.raises(ValueError, match='pip install trame_jupyter_extension'):
        trame_config.jupyter_extension_enabled = True

    # Pretend the extension is available
    trame_config._jupyter_extension_available = True
    assert trame_config.jupyter_extension_available

    # Enabling server proxy should disable extension and vice-versa
    assert not trame_config.jupyter_extension_enabled
    assert not trame_config.server_proxy_enabled

    trame_config.jupyter_extension_enabled = True
    assert trame_config.jupyter_extension_enabled
    assert not trame_config.server_proxy_enabled

    with pytest.warns(UserWarning, match='Enabling server_proxy will disable jupyter_extension'):
        trame_config.server_proxy_enabled = True
    assert not trame_config.jupyter_extension_enabled
    assert trame_config.server_proxy_enabled

    with pytest.warns(UserWarning, match='Enabling jupyter_extension will disable server_proxy'):
        trame_config.jupyter_extension_enabled = True
    assert trame_config.jupyter_extension_enabled
    assert not trame_config.server_proxy_enabled

    trame_config.jupyter_extension_enabled = False
    assert not trame_config.jupyter_extension_enabled
    assert not trame_config.server_proxy_enabled


@pytest.mark.parametrize(
    ('service', 'prefix', 'expected'),
    [
        ('/user/afie/', '/proxy/', '/user/afie/proxy/'),
        ('/user/afie/', 'proxy/', '/user/afie/proxy/'),
        ('/user/afie', '/proxy', '/user/afie/proxy/'),
        ('/user/afie/', '/proxy/port/', '/user/afie/proxy/port/'),
    ],
)
def test_trame_config_server_proxy_prefix_jupyterhub(monkeypatch, service, prefix, expected):
    # Regression test for #7595: when running under JupyterHub, the trame
    # server proxy prefix must be joined with JUPYTERHUB_SERVICE_PREFIX and
    # end with a trailing slash. See PR #7390 for the regression that #7595
    # hotfixed.
    monkeypatch.setenv('JUPYTERHUB_SERVICE_PREFIX', service)
    monkeypatch.setenv('PYVISTA_TRAME_SERVER_PROXY_PREFIX', prefix)

    trame_config = pv.plotting.themes._TrameConfig()
    assert trame_config.server_proxy_enabled
    assert trame_config.server_proxy_prefix == expected


def test_trame_config_server_proxy_prefix_absolute_url(monkeypatch):
    # When PYVISTA_TRAME_SERVER_PROXY_PREFIX is an absolute http(s) URL,
    # JUPYTERHUB_SERVICE_PREFIX must not be prepended.
    monkeypatch.setenv('JUPYTERHUB_SERVICE_PREFIX', '/user/afie/')
    monkeypatch.setenv('PYVISTA_TRAME_SERVER_PROXY_PREFIX', 'https://example.com/proxy/')

    trame_config = pv.plotting.themes._TrameConfig()
    assert trame_config.server_proxy_enabled
    assert trame_config.server_proxy_prefix == 'https://example.com/proxy/'


def test_box_axes(default_theme):
    default_theme.axes.box = True
    _ = pv.Sphere().plot(theme=default_theme)


def test_testing_theme_pins_notebook_off():
    """Detected notebook mode would route a plotting test through the trame backend.

    That launches the process-lifetime ``pyvista-jupyter`` server, and whichever test
    creates it first is blamed for the ``vtkWebApplication`` it leaves behind
    (pyvista/pyvista#8929).
    """
    assert pv.plotting.themes._TestingTheme().notebook is False


def test_theme_image_scale_integer_like(default_theme: pv.themes.Theme):
    default_theme.image_scale = np.int64(3)
    assert default_theme.image_scale == 3
    assert isinstance(default_theme.image_scale, int)
    with pytest.raises(ValueError, match='image_scale must have integer-like values'):
        default_theme.image_scale = 1.5
