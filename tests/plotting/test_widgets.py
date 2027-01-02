from __future__ import annotations

import re
from typing import TYPE_CHECKING
from typing import Literal
from unittest.mock import ANY
import warnings

import numpy as np
import pytest

import pyvista as pv
from pyvista import _vtk
from pyvista import examples
from pyvista.core.errors import PyVistaDeprecationWarning
from pyvista.plotting import widgets
from pyvista.plotting.affine_widget import DARK_YELLOW
from pyvista.plotting.affine_widget import get_angle
from pyvista.plotting.affine_widget import ray_plane_intersection
from tests.conftest import flaky_test

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

# skip all tests if unable to render
pytestmark = pytest.mark.skip_plotting


def r_mat_to_euler_angles(r):
    """Extract Euler angles from a 3x3 rotation matrix using the ZYX sequence.

    Returns the angles in radians.
    """
    # Check for gimbal lock: singular cases
    if abs(r[2, 0]) == 1:
        # Gimbal lock exists
        yaw = 0  # Set yaw to 0 and compute the others
        if r[2, 0] == -1:  # Directly looking up
            pitch = np.pi / 2
            roll = yaw + np.arctan2(r[0, 1], r[0, 2])
        else:  # Directly looking down
            pitch = -np.pi / 2
            roll = -yaw + np.arctan2(-r[0, 1], -r[0, 2])
    else:
        # Not at the singularities
        pitch = -np.arcsin(r[2, 0])
        roll = np.arctan2(r[2, 1] / np.cos(pitch), r[2, 2] / np.cos(pitch))
        yaw = np.arctan2(r[1, 0] / np.cos(pitch), r[0, 0] / np.cos(pitch))

    if np.isclose(roll, np.pi):
        roll = 0
    if np.isclose(pitch, np.pi):
        pitch = 0
    if np.isclose(yaw, np.pi):
        yaw = 0

    return roll, pitch, yaw


def test_add_plane_widget_raises():
    pl = pv.Plotter()
    with pytest.raises(RuntimeError, match='assign_to_axis not understood'):
        pl.add_plane_widget(lambda *x: True, assign_to_axis='foo')  # noqa: ARG005


def test_add_slider_widget_raises():
    pl = pv.Plotter()
    pl.close()
    with pytest.raises(RuntimeError, match=r'Cannot add a widget to a closed plotter.'):
        pl.add_slider_widget(lambda *x: True, rng=[0, 1])  # noqa: ARG005


def test_add_mesh_threshold_raises():
    pl = pv.Plotter()
    with pytest.raises(
        TypeError, match=r'MultiBlock datasets are not supported for threshold widget.'
    ):
        pl.add_mesh_threshold(mesh=pv.MultiBlock())

    pl = pv.Plotter()
    with pytest.raises(ValueError, match=r'No arrays present to threshold.'):
        pl.add_mesh_threshold(mesh=pv.PolyData())


def test_add_mesh_isovalue_raises():
    pl = pv.Plotter()
    with pytest.raises(TypeError, match=r'MultiBlock datasets are not supported for this widget.'):
        pl.add_mesh_isovalue(mesh=pv.MultiBlock())

    pl = pv.Plotter()
    with pytest.raises(
        ValueError, match=r'Input dataset for the contour filter must have data arrays.'
    ):
        pl.add_mesh_isovalue(mesh=pv.PolyData())

    pl = pv.Plotter()
    sp = pv.Sphere()
    sp.cell_data['foo'] = np.ones(sp.n_cells)
    match = re.escape('Contour filter only works on Point data. Array (foo) is in the Cell data.')
    with pytest.raises(TypeError, match=match):
        pl.add_mesh_isovalue(mesh=sp, scalars='foo')


def test_add_mesh_isovalue_without_active_scalars_raises():
    mesh = pv.Sphere()
    mesh.point_data['foo'] = np.ones(mesh.n_points)
    mesh.set_active_scalars(None)
    assert mesh.n_arrays > 0
    assert mesh.active_scalars_info.name is None

    pl = pv.Plotter()
    match = re.escape('No active scalars to contour. Set `scalars` explicitly.')
    with pytest.raises(ValueError, match=match):
        pl.add_mesh_isovalue(mesh=mesh)
    pl.close()


def test_add_mesh_isovalue_pointset_raises():
    pl = pv.Plotter()
    with pytest.raises(
        TypeError, match=r'PointSets are 0-dimensional and thus cannot produce contours.'
    ):
        pl.add_mesh_isovalue(mesh=pv.PointSet())


def test_add_measurement_widget_raises():
    pl = pv.Plotter()
    pl.close()
    with pytest.raises(RuntimeError, match=r'Cannot add a widget to a closed plotter.'):
        pl.add_measurement_widget()


def test_widget_box(uniform):
    pl = pv.Plotter()
    func = lambda box: box  # Does nothing
    pl.add_mesh(uniform)
    pl.add_box_widget(callback=func)
    pl.close()

    pl = pv.Plotter()
    func = lambda box, widget: box  # Does nothing  # noqa: ARG005
    pl.add_mesh(uniform)
    pl.add_box_widget(callback=func, pass_widget=True)
    pl.close()

    # clip box with and without crinkle
    pl = pv.Plotter()
    pl.add_mesh_clip_box(uniform)
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_clip_box(uniform, crinkle=True)
    pl.close()

    pl = pv.Plotter()
    # merge_points=True is the default and is tested above
    pl.add_mesh_clip_box(uniform, merge_points=False)
    pl.close()


def test_widget_plane(uniform):
    pl = pv.Plotter()
    func = lambda normal, origin: normal  # Does nothing  # noqa: ARG005
    pl.add_mesh(uniform)
    pl.add_plane_widget(callback=func, implicit=True)
    pl.close()

    pl = pv.Plotter()
    func = lambda normal, origin, widget: normal  # Does nothing  # noqa: ARG005
    pl.add_mesh(uniform)
    pl.add_plane_widget(callback=func, pass_widget=True, implicit=True)
    pl.close()

    pl = pv.Plotter()
    func = lambda normal, origin: normal  # Does nothing  # noqa: ARG005
    pl.add_mesh(uniform)
    pl.add_plane_widget(callback=func, implicit=False)
    pl.close()

    pl = pv.Plotter()
    func = lambda normal, origin, widget: normal  # Does nothing  # noqa: ARG005
    pl.add_mesh(uniform)
    pl.add_plane_widget(callback=func, pass_widget=True, implicit=False)
    pl.close()

    pl = pv.Plotter()
    func = lambda normal, origin: normal  # Does nothing  # noqa: ARG005
    pl.add_mesh(uniform)
    pl.add_plane_widget(callback=func, assign_to_axis='z', implicit=True)
    pl.close()

    pl = pv.Plotter()
    func = lambda normal, origin: normal  # Does nothing  # noqa: ARG005
    pl.add_mesh(uniform)
    pl.add_plane_widget(callback=func, normal_rotation=False, implicit=False)
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_clip_plane(uniform)
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_clip_plane(uniform, crinkle=True)
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_slice(uniform)
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_slice_orthogonal(uniform)
    pl.close()


def test_widget_line(uniform):
    pl = pv.Plotter()
    func = lambda line: line  # Does nothing
    pl.add_mesh(uniform)
    pl.add_line_widget(callback=func)
    pl.close()

    pl = pv.Plotter()
    func = lambda line, widget: line  # Does nothing  # noqa: ARG005
    pl.add_mesh(uniform)
    pl.add_line_widget(callback=func, pass_widget=True)
    pl.close()

    pl = pv.Plotter()
    func = lambda a, b: (a, b)  # Does nothing
    pl.add_mesh(uniform)
    pl.add_line_widget(callback=func, use_vertices=True)
    pl.close()


def test_widget_text_slider(uniform):
    pl = pv.Plotter()
    func = lambda value: value  # Does nothing
    pl.add_mesh(uniform)
    with pytest.raises(TypeError, match='must be a list'):
        pl.add_text_slider_widget(callback=func, data='foo')
    with pytest.raises(ValueError, match='list of values is empty'):
        pl.add_text_slider_widget(callback=func, data=[])
    for style in pv.global_theme.slider_styles:
        pl.add_text_slider_widget(callback=func, data=['foo', 'bar'], style=style)
    pl.close()


def test_widget_slider(uniform):
    pl = pv.Plotter()
    func = lambda value: value  # Does nothing
    pl.add_mesh(uniform)
    pl.add_slider_widget(callback=func, rng=[0, 10], style='classic')
    pl.close()

    pl = pv.Plotter()
    for interaction_event in ['start', 'end', 'always']:
        pl.add_slider_widget(callback=func, rng=[0, 10], interaction_event=interaction_event)
    with pytest.raises(TypeError, match='type for ``style``'):
        pl.add_slider_widget(callback=func, rng=[0, 10], style=0)
    with pytest.raises(AttributeError):
        pl.add_slider_widget(callback=func, rng=[0, 10], style='foo')
    with pytest.raises(TypeError, match='Expected type for `interaction_event`'):
        pl.add_slider_widget(callback=func, rng=[0, 10], interaction_event=0)
    with pytest.raises(ValueError, match='Expected value for `interaction_event`'):
        pl.add_slider_widget(callback=func, rng=[0, 10], interaction_event='foo')
    pl.close()

    pl = pv.Plotter()
    func = lambda value, widget: value  # Does nothing  # noqa: ARG005
    pl.add_mesh(uniform)
    pl.add_slider_widget(callback=func, rng=[0, 10], style='modern', pass_widget=True)
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_threshold(uniform, invert=True)
    pl.add_mesh(uniform.outline())
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_threshold(uniform, invert=False)
    pl.add_mesh(uniform.outline())
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_isovalue(uniform)
    pl.close()

    func = lambda value: value  # Does nothing
    pl = pv.Plotter()
    title_height = np.random.default_rng().random()
    s = pl.add_slider_widget(
        callback=func, rng=[0, 10], style='classic', title_height=title_height
    )
    assert s.GetRepresentation().GetTitleHeight() == title_height
    pl.close()

    pl = pv.Plotter()
    title_opacity = np.random.default_rng().random()
    s = pl.add_slider_widget(
        callback=func,
        rng=[0, 10],
        style='classic',
        title_opacity=title_opacity,
    )
    assert s.GetRepresentation().GetTitleProperty().GetOpacity() == title_opacity
    pl.close()

    pl = pv.Plotter()
    title_color = 'red'
    s = pl.add_slider_widget(callback=func, rng=[0, 10], style='classic', title_color=title_color)
    assert s.GetRepresentation().GetTitleProperty().GetColor() == pv.Color(title_color)
    pl.close()

    pl = pv.Plotter()
    fmt = '%0.9f'
    s = pl.add_slider_widget(callback=func, rng=[0, 10], style='classic', fmt=fmt)
    assert s.GetRepresentation().GetLabelFormat() == fmt
    pl.close()

    # custom width
    pl = pv.Plotter()
    slider = pl.add_slider_widget(
        callback=func,
        rng=[0, 10],
        fmt=fmt,
        tube_width=0.1,
        slider_width=0.2,
    )
    assert slider.GetRepresentation().GetSliderWidth() == 0.2
    assert slider.GetRepresentation().GetTubeWidth() == 0.1
    pl.close()


def test_widget_spline(uniform):
    pl = pv.Plotter()
    func = lambda spline: spline  # Does nothing
    pl.add_mesh(uniform)
    pl.add_spline_widget(callback=func)
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh(uniform)
    pts = np.array([[1, 5, 4], [2, 4, 9], [3, 6, 2]])
    with pytest.raises(ValueError, match='`initial_points` must be length `n_handles`'):
        pl.add_spline_widget(callback=func, n_handles=4, initial_points=pts)
    pl.add_spline_widget(callback=func, n_handles=3, initial_points=pts)
    pl.close()

    pl = pv.Plotter()
    func = lambda spline, widget: spline  # Does nothing  # noqa: ARG005
    pl.add_mesh(uniform)
    pl.add_spline_widget(callback=func, pass_widget=True, color=None, show_ribbon=True)
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_slice_spline(uniform)
    pl.close()


def test_measurement_widget(random_hills):
    class DistanceCallback:
        def __init__(self):
            self.called = False
            self.args = None
            self.count = 0

        def __call__(self, *args, **kwargs):
            self.called = True
            self.args = args
            self.kwargs = kwargs
            self.count += 1

    pl = pv.Plotter(window_size=[1000, 1000])
    pl.add_mesh(random_hills)
    distance_callback = DistanceCallback()
    pl.add_measurement_widget(callback=distance_callback)
    pl.view_xy()
    pl.show(auto_close=False)
    _width, _height = pl.window_size

    pl.iren._mouse_left_button_click(300, 300)
    pl.iren._mouse_left_button_click(700, 700)

    assert distance_callback.called
    assert pytest.approx(distance_callback.args[2], 1.0) == 17.4

    pl.close()


def test_widget_sphere():
    pl = pv.Plotter()
    func = lambda center: center  # Does nothing
    pl.add_sphere_widget(callback=func, center=(0, 0, 0))
    pl.close()

    # pass multiple centers
    nodes = np.array([[-1, -1, -1], [1, 1, 1]])
    pl = pv.Plotter()
    func = lambda center, index: center  # Does nothing  # noqa: ARG005
    pl.add_sphere_widget(callback=func, center=nodes)
    pl.close()


def test_sphere_widget_returns_only_the_new_widgets():
    pl = pv.Plotter()
    nodes = np.array([[-1, -1, -1], [1, 1, 1]])
    first = pl.add_sphere_widget(None, center=nodes)
    second = pl.add_sphere_widget(None, center=nodes)

    assert len(first) == 2
    assert len(second) == 2
    assert not set(map(id, first)) & set(map(id, second))
    pl.close()


def test_volume_clip_plane_adds_one_widget(uniform):
    pl = pv.Plotter()
    pl.add_volume_clip_plane(uniform)

    assert len(pl.widgets.plane_widgets) == 1
    pl.close()


def test_sphere_widget_style_is_matched_exactly():
    pl = pv.Plotter()
    surface = pl.add_sphere_widget(None, style='surface')
    wireframe = pl.add_sphere_widget(None, style='wireframe')

    assert surface.GetSphereProperty().GetRepresentationAsString() == 'Surface'
    assert wireframe.GetSphereProperty().GetRepresentationAsString() == 'Wireframe'

    for style in ['wire', '']:
        match = re.escape(f'style {style!r} is not valid.')
        with pytest.raises(ValueError, match=match):
            pl.add_sphere_widget(None, style=style)
    pl.close()


def test_sphere_widget_color_sequence_is_applied_per_widget():
    nodes = np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])
    pl = pv.Plotter()
    sphere_widgets = pl.add_sphere_widget(None, center=nodes, color=['red', 'blue'])

    colors = [widget.GetSphereProperty().GetColor() for widget in sphere_widgets]
    assert colors == [pv.Color('red').float_rgb, pv.Color('blue').float_rgb]
    pl.close()


def test_sphere_widget_single_color_is_shared_by_every_widget():
    nodes = np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])
    yellow = pv.Color('yellow').float_rgb
    pl = pv.Plotter()
    sphere_widgets = pl.add_sphere_widget(None, center=nodes, color='yellow')
    single = pl.add_sphere_widget(None, color='yellow')

    colors = [widget.GetSphereProperty().GetColor() for widget in sphere_widgets]
    assert colors == [yellow, yellow]
    assert single.GetSphereProperty().GetColor() == yellow
    pl.close()


@pytest.mark.parametrize('color', [[255, 0, 0], [1.0, 0.0, 0.0], 'red'])
def test_sphere_widget_single_color_is_not_split_across_widgets(color):
    nodes = np.array([[-1.0, -1.0, -1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    red = pv.Color('red').float_rgb
    pl = pv.Plotter()

    sphere_widgets = pl.add_sphere_widget(None, center=nodes, color=color)

    assert [widget.GetSphereProperty().GetColor() for widget in sphere_widgets] == [red] * 3
    pl.close()


def test_sphere_widget_color_sequence_length_must_match():
    nodes = np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])
    pl = pv.Plotter()

    with pytest.raises(ValueError, match='Invalid color'):
        pl.add_sphere_widget(None, center=nodes, color=['red', 'green', 'blue'])
    pl.close()


def test_widget_checkbox_button(uniform):
    pl = pv.Plotter()
    func = lambda value: value  # Does nothing
    pl.add_mesh(uniform)
    pl.add_checkbox_button_widget(callback=func)
    pl.close()


def test_widget_checkbox_button_click_passes_the_new_state(uniform):
    states = []
    pl = pv.Plotter()
    pl.add_mesh(uniform)
    size = 50
    position = (10.0, 10.0)
    button = pl.add_checkbox_button_widget(
        callback=states.append, value=False, size=size, position=position
    )
    pl.show(auto_close=False)

    center = (int(position[0] + size / 2), int(position[1] + size / 2))
    pl.iren._mouse_left_button_click(*center)
    assert button.GetRepresentation().GetState() == 1
    pl.iren._mouse_left_button_click(*center)
    assert button.GetRepresentation().GetState() == 0

    assert states == [True, False]
    pl.close()


def test_widget_checkbox_button_click_without_callback(uniform):
    pl = pv.Plotter()
    pl.add_mesh(uniform)
    size = 50
    position = (10.0, 10.0)
    button = pl.add_checkbox_button_widget(None, value=False, size=size, position=position)
    pl.show(auto_close=False)

    center = (int(position[0] + size / 2), int(position[1] + size / 2))
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter('always')
        pl.iren._mouse_left_button_click(*center)

    assert not [w for w in log if 'Encountered issue in callback' in str(w.message)]
    assert button.GetRepresentation().GetState() == 1
    pl.close()


def test_widget_closed(uniform):
    pl = pv.Plotter()
    pl.add_mesh(uniform)
    pl.close()
    with pytest.raises(RuntimeError, match='closed plotter'):
        pl.add_checkbox_button_widget(callback=lambda value: value)


def test_close_with_widgets_does_not_render(uniform):
    """Widget teardown during ``close`` must not trigger renders."""
    pl = pv.Plotter()
    pl.add_mesh(uniform)
    pl.add_plane_widget(callback=lambda normal, origin: None)  # noqa: ARG005
    pl.add_checkbox_button_widget(callback=lambda _value: None)
    pl.add_radio_button_widget(callback=lambda: None, radio_button_group='group')
    pl.show(auto_close=False)
    render_starts = []
    on_render = []
    pl.render_window.AddObserver('StartEvent', lambda *_: render_starts.append(1))
    pl.add_on_render_callback(lambda _pl: on_render.append(1), render_event=False)
    pl.close()
    assert not render_starts
    assert not on_render


def test_clear_box_widgets_during_mouse_drag():
    """Let the plotter own the only reference to the box during the drag."""
    pl = pv.Plotter(window_size=(400, 400))
    pl.add_mesh(pv.Sphere())
    calls = []

    def on_change(box):
        calls.append(box)
        if len(calls) > 1:  # The first call runs during setup.
            pl.clear_box_widgets()

    pl.add_box_widget(on_change)
    pl.show(auto_close=False)
    pl.iren._mouse_move(200, 200)
    pl.iren._mouse_left_button_press(200, 200)
    pl.iren._mouse_move(230, 220)
    pl.iren._mouse_left_button_release(230, 220)

    assert len(calls) == 2
    assert not pl.widgets.box_widgets
    assert pl.render_window.GetCurrentCursor() == 0
    pl.close()
    assert not pl.widgets._retired_widgets


@pytest.mark.parametrize(
    ('name', 'kwargs'),
    [
        ('box', {}),
        ('plane', {}),
        ('plane', {'implicit': False, 'pass_widget': True}),
        ('line', {'use_vertices': True, 'pass_widget': True}),
        ('slider', {'rng': [0, 1]}),
        ('text_slider', {'data': ['a', 'b']}),
        ('spline', {'pass_widget': True}),
        ('sphere', {}),
    ],
)
def test_clear_widgets_in_own_callback(name, kwargs):
    """Keep the disabled widget alive until VTK finishes dispatching the event."""
    pl = pv.Plotter()
    group = name.removeprefix('text_')
    active = getattr(pl.widgets, f'{group}_widgets')
    clear = getattr(pl, f'clear_{group}_widgets')
    calls = []

    def on_change(*args):
        calls.append(args)
        if len(calls) > 1:
            clear()

    widget = getattr(pl, f'add_{name}_widget')(on_change, **kwargs)
    widget.InvokeEvent(_vtk.vtkCommand.EndInteractionEvent)

    assert len(calls) == 2
    assert not active
    assert not widget.GetEnabled()
    assert pl.widgets._retired_widgets == [widget]
    pl.add_box_widget(None)
    assert not pl.widgets._retired_widgets
    pl.close()


def test_clear_measure_widgets_in_callback():
    """Clearing a completed measurement releases the handle cursor."""
    pl = pv.Plotter(window_size=(400, 400))
    pl.add_mesh(pv.Sphere())
    distances = []

    def on_measure(_start, _end, distance):
        assert pl.render_window.GetCurrentCursor() != 0
        distances.append(distance)
        pl.clear_measure_widgets()

    pl.add_measurement_widget(on_measure)
    pl.show(auto_close=False)
    pl.iren._mouse_left_button_click(150, 150)
    pl.iren._mouse_move(220, 220)
    pl.iren._mouse_left_button_click(220, 220)

    assert len(distances) == 1
    assert distances[0] > 0
    assert not pl.widgets.distance_widgets
    assert pl.render_window.GetCurrentCursor() == 0
    assert len(pl.widgets._retired_widgets) == 1
    pl.close()


def test_clear_measure_widgets_preserves_button_cursor():
    """An idle measurement widget does not own the hovered button's cursor."""
    pl = pv.Plotter(window_size=(400, 400))
    pl.add_measurement_widget()
    pl.add_checkbox_button_widget(None)
    pl.show(auto_close=False)
    pl.iren._mouse_move(35, 35)
    cursor = pl.render_window.GetCurrentCursor()
    assert cursor != 0

    pl.clear_measure_widgets()
    assert pl.render_window.GetCurrentCursor() == cursor
    pl.close()


def test_clear_disabled_widgets_preserves_other_cursor_and_missing_rep():
    """Disabled widgets and missing representations do not crash or reset another cursor."""
    pl = pv.Plotter(window_size=(400, 400))
    pl.add_mesh(pv.Sphere())
    dw = pl.add_measurement_widget()
    checkbox = pl.add_checkbox_button_widget(None, position=(10, 10))
    pl.add_radio_button_widget(None, 'group', position=(10, 100))
    pl.show(auto_close=False)

    pl.iren._mouse_left_button_click(150, 150)
    pl.iren._mouse_move(220, 220)
    pl.iren._mouse_left_button_click(220, 220)
    dw.Off()

    pl.iren._mouse_move(35, 35)
    cursor = pl.render_window.GetCurrentCursor()
    assert cursor != 0
    pl.clear_measure_widgets()
    assert pl.render_window.GetCurrentCursor() == cursor

    checkbox.Off()
    pl.iren._mouse_move(35, 125)
    radio_cursor = pl.render_window.GetCurrentCursor()
    assert radio_cursor != 0
    pl.clear_button_widgets()
    assert pl.render_window.GetCurrentCursor() == radio_cursor

    dw_missing = pl.add_measurement_widget()
    dw_missing.Off()
    dw_missing.SetRepresentation(None)
    pl.clear_measure_widgets()
    assert not pl.widgets.distance_widgets
    pl.close()


def test_clear_non_callback_widgets_retired_during_callback():
    """Clearing camera, logo, and camera3d widgets inside a callback defers release."""
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere())
    camera = pl.add_camera_orientation_widget()
    logo = pl.add_logo_widget()
    camera3d = pl.add_camera3d_widget()
    retired_in_callback = []

    def on_box(_box):
        if len(retired_in_callback) == 0 and pl.widgets.box_widgets:
            pl.clear_box_widgets()
            pl.clear_camera_widgets()
            pl.clear_logo_widgets()
            pl.clear_camera3d_widgets()
            retired_in_callback.extend(pl.widgets._retired_widgets)

    box = pl.add_box_widget(on_box)
    box.InvokeEvent(_vtk.vtkCommand.EndInteractionEvent)

    assert retired_in_callback == [box, camera, logo, camera3d]
    assert pl.widgets._retired_widgets == [box, camera, logo, camera3d]
    pl.close()
    assert not pl.widgets._retired_widgets


def test_clear_button_widgets_in_callback_resets_cursor(uniform):
    """Clearing button widgets inside a click callback resets the hand cursor."""
    pl = pv.Plotter()
    pl.add_mesh(uniform)
    size = 50
    position = (10.0, 10.0)
    button = pl.add_checkbox_button_widget(
        callback=lambda _value: pl.clear_button_widgets(),
        value=True,
        size=size,
        position=position,
    )
    pl.show(auto_close=False)

    center = (int(position[0] + size / 2), int(position[1] + size / 2))
    pl.iren._mouse_move(*center)
    assert pl.render_window.GetCurrentCursor() != 0
    assert pl.renderer.GetViewProps().IsItemPresent(button.GetRepresentation())
    pl.iren._mouse_left_button_click(*center)

    assert pl.widgets.button_widgets == []
    assert not pl.renderer.GetViewProps().IsItemPresent(button.GetRepresentation())
    assert pl.render_window.GetCurrentCursor() == 0
    pl.close()


def test_close_plotter_in_button_callback(uniform):
    """Closing the plotter inside a button click callback completes without crashing."""
    pl = pv.Plotter()
    pl.add_mesh(uniform)
    size = 50
    position = (10.0, 10.0)
    pl.add_checkbox_button_widget(
        callback=lambda _value: pl.close(),
        value=True,
        size=size,
        position=position,
    )
    pl.show(auto_close=False)

    center = (int(position[0] + size / 2), int(position[1] + size / 2))
    pl.iren._mouse_move(*center)
    pl.iren._mouse_left_button_click(*center)
    assert pl._closed


def test_clear_and_readd_button_widgets_in_callback_bounds_retention(uniform):
    """Replacing button widgets across repeated clicks does not accumulate retired widgets."""
    pl = pv.Plotter()
    pl.add_mesh(uniform)
    size = 50
    position = (10.0, 10.0)
    clicks = []

    def replace(_value):
        clicks.append(1)
        pl.clear_button_widgets()
        pl.add_checkbox_button_widget(callback=replace, value=True, size=size, position=position)

    pl.add_checkbox_button_widget(callback=replace, value=True, size=size, position=position)
    pl.show(auto_close=False)

    center = (int(position[0] + size / 2), int(position[1] + size / 2))
    for _ in range(4):
        pl.iren._mouse_move(*center)
        pl.iren._mouse_left_button_click(*center)

    assert len(clicks) == 4
    assert len(pl.widgets._retired_widgets) == 1
    pl.close()


def test_clear_button_widgets_in_nested_callbacks():
    """Retain both buttons until VTK finishes dispatching the outer event."""
    pl = pv.Plotter()

    def replace_buttons(_value):
        pl.clear_button_widgets()
        radio.InvokeEvent(_vtk.vtkCommand.StateChangedEvent)
        pl.add_radio_button_widget(None, 'group')

    checkbox = pl.add_checkbox_button_widget(replace_buttons)
    radio = pl.add_radio_button_widget(pl.clear_radio_button_widgets, 'group')
    checkbox.InvokeEvent(_vtk.vtkCommand.StateChangedEvent)

    assert pl.widgets._retired_widgets == [checkbox, radio]
    assert len(pl.widgets.radio_button_widget_dict['group']) == 1
    pl.clear_button_widgets()
    assert not pl.widgets._retired_widgets
    pl.close()


def test_clear_button_widgets_renders_when_shown(uniform):
    """Programmatic clear renders an already-shown plotter and resets hover cursor."""
    pl = pv.Plotter()
    pl.add_mesh(uniform)
    size = 50
    position = (10.0, 10.0)
    button = pl.add_checkbox_button_widget(callback=None, value=True, size=size, position=position)
    pl.show(auto_close=False)

    center = (int(position[0] + size / 2), int(position[1] + size / 2))
    pl.iren._mouse_move(*center)
    assert pl.render_window.GetCurrentCursor() != 0

    rep = button.GetRepresentation()
    render_starts = []
    pl.render_window.AddObserver(
        'StartEvent',
        lambda *_: render_starts.append(bool(pl.renderer.GetViewProps().IsItemPresent(rep))),
    )
    pl.clear_button_widgets()

    assert pl.widgets.button_widgets == []
    assert not pl.renderer.GetViewProps().IsItemPresent(rep)
    assert pl.render_window.GetCurrentCursor() == 0
    assert render_starts == [False]

    # Calling again with no widgets does not trigger another render.
    pl.clear_button_widgets()
    assert render_starts == [False]
    pl.close()


def test_clear_button_widgets_preserves_unrelated_cursor(uniform):
    """Clearing unhovered buttons leaves a custom window cursor intact."""
    pl = pv.Plotter()
    pl.add_mesh(uniform)
    pl.add_checkbox_button_widget(callback=None, value=True, size=50, position=(10.0, 10.0))
    pl.show(auto_close=False)

    custom_cursor = 3
    pl.render_window.SetCurrentCursor(custom_cursor)
    pl.clear_button_widgets()

    assert pl.render_window.GetCurrentCursor() == custom_cursor
    pl.close()


def test_clear_radio_button_widgets_in_callback_resets_cursor(uniform):
    """Clearing radio button widgets inside a click callback resets the cursor."""
    pl = pv.Plotter()
    pl.add_mesh(uniform)
    size = 50
    position = (10.0, 10.0)
    radio = pl.add_radio_button_widget(
        callback=pl.clear_radio_button_widgets,
        radio_button_group='group',
        value=False,
        title='opt',
        size=size,
        position=position,
    )
    pl.show(auto_close=False)

    center = (int(position[0] + size / 2), int(position[1] + size / 2))
    pl.iren._mouse_move(*center)
    assert pl.render_window.GetCurrentCursor() != 0
    assert pl.renderer.GetViewProps().IsItemPresent(radio.GetRepresentation())
    pl.iren._mouse_left_button_click(*center)

    assert pl.widgets.radio_button_widget_dict == {}
    assert pl.widgets.radio_button_title_dict == {}
    assert not pl.renderer.GetViewProps().IsItemPresent(radio.GetRepresentation())
    assert pl.render_window.GetCurrentCursor() == 0
    pl.close()


def test_clear_radio_button_widgets_renders_when_shown(uniform):
    """Programmatic radio clear renders once when widgets exist and no-ops when empty."""
    pl = pv.Plotter()
    pl.add_mesh(uniform)
    radio = pl.add_radio_button_widget(
        callback=None,
        radio_button_group='group',
        value=True,
        title='opt',
        size=50,
        position=(10.0, 10.0),
    )
    pl.show(auto_close=False)

    rep = radio.GetRepresentation()
    render_starts = []
    pl.render_window.AddObserver(
        'StartEvent',
        lambda *_: render_starts.append(bool(pl.renderer.GetViewProps().IsItemPresent(rep))),
    )
    pl.clear_radio_button_widgets()

    assert pl.widgets.radio_button_widget_dict == {}
    assert pl.widgets.radio_button_title_dict == {}
    assert not pl.renderer.GetViewProps().IsItemPresent(rep)
    assert render_starts == [False]

    pl.clear_radio_button_widgets()
    assert render_starts == [False]
    pl.close()


def test_widget_radio_button(uniform):
    pl = pv.Plotter()
    func = lambda: None  # Does nothing
    pl.add_mesh(uniform)
    b = pl.add_radio_button_widget(callback=func, radio_button_group='group')
    assert pl.widgets.radio_button_widget_dict['group'][0] == b
    pl.close()
    assert 'group' not in pl.widgets.radio_button_widget_dict


@pytest.mark.parametrize('callback', [None, lambda: None])
def test_widget_radio_button_click(uniform, callback):
    pl = pv.Plotter()
    pl.add_mesh(uniform)
    size = 50
    position = (10.0, 10.0)
    b = pl.add_radio_button_widget(
        callback=callback,
        radio_button_group='group',
        value=False,
        size=size,
        position=position,
    )
    pl.show(auto_close=False)
    # Test switching logic
    b_center = (int(position[0] + size / 2), int(position[1] + size / 2))
    assert b.GetRepresentation().GetState() == 0
    pl.iren._mouse_left_button_click(*b_center)
    assert b.GetRepresentation().GetState() == 1
    pl.iren._mouse_left_button_click(*b_center)
    assert b.GetRepresentation().GetState() == 1
    pl.close()


def test_widget_radio_button_with_title(uniform):
    pl = pv.Plotter()
    func = lambda: None  # Does nothing
    pl.add_mesh(uniform)
    pl.add_radio_button_widget(callback=func, radio_button_group='group', title='my_button')
    assert len(pl.widgets.radio_button_title_dict['group']) == 1
    pl.close()
    assert 'group' not in pl.widgets.radio_button_title_dict


def test_widget_radio_button_multiple_on(uniform):
    pl = pv.Plotter()
    func = lambda: None  # Does nothing
    pl.add_mesh(uniform)
    b1 = pl.add_radio_button_widget(callback=func, radio_button_group='group', value=True)
    b2 = pl.add_radio_button_widget(callback=func, radio_button_group='group', value=True)
    assert len(pl.widgets.radio_button_widget_dict['group']) == 2
    assert b1.GetRepresentation().GetState() == 0
    assert b2.GetRepresentation().GetState() == 1
    pl.close()


def test_widget_radio_button_multiple_switch(uniform):
    pl = pv.Plotter()
    func = lambda: None  # Does nothing
    pl.add_mesh(uniform)
    size = 50
    b1_position = (10.0, 10.0)
    b2_position = (10.0, 70.0)
    b1 = pl.add_radio_button_widget(
        callback=func,
        radio_button_group='group',
        value=True,
        size=size,
        position=b1_position,
    )
    b2 = pl.add_radio_button_widget(
        callback=func, radio_button_group='group', size=size, position=b2_position
    )
    pl.show(auto_close=False)
    # Click b2 and switch active radio button
    b2_center = (int(b2_position[0] + size / 2), int(b2_position[1] + size / 2))
    pl.iren._mouse_left_button_click(*b2_center)
    assert b1.GetRepresentation().GetState() == 0
    assert b2.GetRepresentation().GetState() == 1
    pl.close()


def test_widget_radio_button_plotter_closed(uniform):
    pl = pv.Plotter()
    func = lambda: None  # Does nothing
    pl.add_mesh(uniform)
    pl.close()
    with pytest.raises(RuntimeError, match='closed plotter'):
        pl.add_radio_button_widget(callback=func, radio_button_group='group')


def test_add_camera_orientation_widget():
    pl = pv.Plotter()
    pl.add_camera_orientation_widget()
    assert pl.widgets.camera_widgets
    pl.close()
    assert not pl.widgets.camera_widgets


def _assert_camera_widget_viewport(widget, anchor):
    """Check the widget's pixel size and padding within its parent viewport."""
    renderer = widget.GetParentRenderer()
    window_size = np.array(renderer.GetRenderWindow().GetActualSize())
    parent = np.array(renderer.GetViewport()) * np.tile(window_size, 2)
    representation = widget.GetRepresentation()
    size = max(representation.GetSize())
    pad_x, pad_y = representation.GetPadding()
    x = parent[0] + pad_x if anchor.endswith('Left') else parent[2] - pad_x - size
    y = parent[1] + pad_y if anchor.startswith('Lower') else parent[3] - pad_y - size
    actual = np.array(widget.GetCurrentRenderer().GetViewport()) * np.tile(window_size, 2)
    assert np.allclose(actual, (x, y, x + size, y + size))


@pytest.mark.parametrize('shape', [(1, 1), (1, 2), (2, 1), (2, 2)])
@pytest.mark.parametrize('anchor', ['LowerLeft', 'LowerRight', 'UpperLeft', 'UpperRight'])
def test_camera_orientation_widget_subplots(shape, anchor):
    """Keep each widget in its own subplot during native renders and resizes."""
    pl = pv.Plotter(shape=shape, window_size=(800, 600))
    camera_widgets = []
    for index in np.ndindex(shape):
        pl.subplot(*index)
        pl.add_mesh(pv.Cone())
        widget = pl.add_camera_orientation_widget()
        representation = widget.GetRepresentation()
        getattr(representation, f'AnchorTo{anchor}')()
        representation.SetSize(90, 60)
        representation.SetPadding(7, 11)
        camera_widgets.append(widget)
    pl.show(auto_close=False, interactive=False)
    for size in [(800, 600), (600, 800), (1000, 800)]:
        pl.window_size = size
        for _ in range(2):
            pl.render()
            for widget in camera_widgets:
                _assert_camera_widget_viewport(widget, anchor)
    pl.close()


def test_camera_orientation_widget_viewport_changes():
    """Honor changes to the parent viewport and the representation anchor."""
    pl = pv.Plotter(window_size=(800, 600))
    widget = pl.add_camera_orientation_widget()
    pl.show(auto_close=False, interactive=False)
    pl.renderer.viewport = (0.1, 0.2, 0.6, 0.8)
    pl.render()
    _assert_camera_widget_viewport(widget, 'UpperRight')
    widget.GetRepresentation().AnchorToLowerLeft()
    pl.render()
    _assert_camera_widget_viewport(widget, 'LowerLeft')
    pl.close()


@pytest.mark.parametrize('window_size', [(0, 0), (0, 600), (800, 0)])
def test_camera_orientation_widget_zero_window_size(window_size, capsys):
    """Keep the viewport until the render window has a nonzero size."""
    pl = pv.Plotter(window_size=(800, 600))
    widget = pl.add_camera_orientation_widget()
    renderer = widget.GetCurrentRenderer()
    viewport = renderer.GetViewport()
    pl.render_window.SetSize(*window_size)
    renderer.InvokeEvent(_vtk.vtkCommand.StartEvent)
    assert not capsys.readouterr().err
    assert renderer.GetViewport() == viewport
    pl.render_window.SetSize(800, 600)
    renderer.InvokeEvent(_vtk.vtkCommand.StartEvent)
    _assert_camera_widget_viewport(widget, 'UpperRight')
    pl.close()


def test_camera_orientation_widget_clear():
    """Stop updating a retained widget after clearing camera widgets."""
    pl = pv.Plotter(shape=(1, 2))
    widget = pl.add_camera_orientation_widget()
    renderer = widget.GetCurrentRenderer()
    pl.clear_camera_widgets()
    renderer.SetViewport(0, 0, 1, 1)
    renderer.InvokeEvent(_vtk.vtkCommand.StartEvent)
    assert renderer.GetViewport() == (0, 0, 1, 1)
    assert not widget.GetEnabled()
    pl.close()


def test_camera_orientation_widget_detached():
    """Leave the viewport alone after detaching the parent renderer."""
    pl = pv.Plotter()
    widget = pl.add_camera_orientation_widget()
    renderer = widget.GetCurrentRenderer()
    widget.SetParentRenderer(None)
    renderer.SetViewport(0, 0, 1, 1)
    renderer.InvokeEvent(_vtk.vtkCommand.StartEvent)
    assert renderer.GetViewport() == (0, 0, 1, 1)
    pl.close()


def test_camera_orientation_widget_closed_plotter():
    pl = pv.Plotter()
    pl.close()
    with pytest.raises(RuntimeError, match=r'Cannot add a widget to a closed plotter.'):
        pl.add_camera_orientation_widget()


@pytest.mark.usefixtures('verify_image_cache')
def test_camera_orientation_widget_subplots_image():
    """Render independently placed camera widgets over distinct subplot scenes."""
    pl = pv.Plotter(shape=(1, 2), window_size=(400, 400))
    pl.add_mesh(pv.Cone(direction=(1, 2, 1)), color='tomato', show_edges=True)
    left_widget = pl.add_camera_orientation_widget()
    pl.camera_position = 'iso'
    pl.reset_camera()
    pl.subplot(0, 1)
    pl.add_mesh(pv.Arrow(direction=(0.5, 1, 2)), color='royalblue', show_edges=True)
    right_widget = pl.add_camera_orientation_widget()
    pl.camera_position = 'xy'
    pl.reset_camera()
    pl.render_window.Render()
    _assert_camera_widget_viewport(left_widget, 'UpperRight')
    _assert_camera_widget_viewport(right_widget, 'UpperRight')
    pl.show()


def test_plot_algorithm_widgets():
    algo = _vtk.vtkRTAnalyticSource()

    pl = pv.Plotter()
    pl.add_mesh_clip_box(algo, crinkle=True)
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_clip_plane(algo, crinkle=True)
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_slice(algo)
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_threshold(algo)
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_isovalue(algo)
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_slice_spline(algo)
    pl.close()


def test_add_volume_clip_plane(uniform):
    pl = pv.Plotter()
    with pytest.raises(TypeError, match='The `volume` parameter type must'):
        pl.add_volume_clip_plane(pv.Sphere())

    widget = pl.add_volume_clip_plane(uniform)
    assert isinstance(widget, _vtk.vtkImplicitPlaneWidget)
    assert pl.volume.mapper.GetClippingPlanes().GetNumberOfItems() == 1
    pl.close()

    pl = pv.Plotter()
    vol = pl.add_volume(uniform)
    assert vol.mapper.GetClippingPlanes() is None
    pl.add_volume_clip_plane(vol)
    assert vol.mapper.GetClippingPlanes().GetNumberOfItems() == 1
    pl.close()


def test_plot_pointset_widgets(pointset):
    pointset = pointset.elevation()

    assert isinstance(pointset, pv.PointSet)

    pl = pv.Plotter()
    pl.add_mesh_clip_box(pointset, crinkle=True)
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_clip_plane(pointset, crinkle=True)
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_slice(pointset)
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_threshold(pointset)
    pl.close()

    pl = pv.Plotter()
    pl.add_mesh_slice_spline(pointset)
    pl.close()


def test_ray_plane_intersection():
    # Test data
    start_point = np.array([0, 0, 0])
    direction = np.array([0, 0, 1])
    plane_point = np.array([0, 0, 5])
    normal = np.array([0, 0, 1])

    # Expected result
    expected_result = np.array([0, 0, 5])
    result = ray_plane_intersection(
        start_point=start_point, direction=direction, plane_point=plane_point, normal=normal
    )
    np.testing.assert_array_almost_equal(result, expected_result)


def test_get_angle():
    v1 = np.array([1, 0, 0])
    v2 = np.array([0, 1, 0])

    # Expect 90 degrees between these two orthogonal vectors
    expected_angle = 90.0
    result_angle = get_angle(v1, v2)

    assert np.isclose(result_angle, expected_angle, atol=1e-8)

    # Test with parallel vectors
    v1 = np.array([1, 2, 3])
    v2 = np.array([1, 2, 3])
    expected_angle = 0.0  # angle between two identical vectors should be 0
    result_angle = get_angle(v1, v2)

    assert np.isclose(result_angle, expected_angle, atol=1e-8)

    # Test with opposite vectors
    v1 = np.array([1, 0, 0])
    v2 = np.array([-1, 0, 0])
    expected_angle = 180.0  # angle between two opposite vectors should be 180
    result_angle = get_angle(v1, v2)

    assert np.isclose(result_angle, expected_angle, atol=1e-8)


@pytest.fixture
def affine_widget():
    """Create an affine widget for behavioral interaction tests."""
    pl = pv.Plotter(window_size=(400, 400))
    actor = pl.add_mesh(pv.Cube())
    return pl, pl.add_affine_transform_widget(actor)


@pytest.mark.parametrize('style', ['zoom_style', 'terrain_style', 'trackball_style', None])
@pytest.mark.parametrize('finish', ['release', 'disable', 'remove'])
def test_affine_widget_restores_interactor_style(affine_widget, style, finish):
    """Ending a drag restores the style selected after the widget was created."""
    pl, widget = affine_widget
    pl.iren.style = style
    original_style = pl.iren.get_interactor_style()
    widget._selected_actor = widget._arrows[0]
    widget._press_callback(pl.iren.interactor, 'LeftButtonPressEvent')
    assert pl.iren.get_interactor_style() is not original_style
    transform = np.eye(4)
    transform[0, 3] = 2
    widget._main_actor.user_matrix = transform
    actions = {
        'release': lambda: widget._release_callback(pl.iren.interactor, 'LeftButtonReleaseEvent'),
        'disable': widget.disable,
        'remove': widget.remove,
    }

    actions[finish]()

    assert pl.iren.get_interactor_style() is original_style
    assert not widget._pressing_down
    assert np.array_equal(widget._cached_matrix, transform)


@pytest.mark.parametrize('hovered', [False, True])
def test_affine_widget_release_without_drag_preserves_style(affine_widget, hovered):
    """A release without a widget drag leaves the interactor style untouched."""
    pl, widget = affine_widget
    pl.enable_zoom_style()
    original_style = pl.iren.get_interactor_style()
    widget._selected_actor = widget._arrows[0] if hovered else None

    widget._release_callback(pl.iren.interactor, 'LeftButtonReleaseEvent')

    assert pl.iren.get_interactor_style() is original_style


def test_affine_widget_repeated_drags_preserve_current_style(affine_widget):
    """Each drag captures the current style, even with repeated press events."""
    pl, widget = affine_widget
    widget._selected_actor = widget._arrows[0]
    for style in ['zoom_style', 'terrain_style']:
        pl.iren.style = style
        original_style = pl.iren.get_interactor_style()

        widget._press_callback(pl.iren.interactor, 'LeftButtonPressEvent')
        widget._press_callback(pl.iren.interactor, 'LeftButtonPressEvent')
        widget._release_callback(pl.iren.interactor, 'LeftButtonReleaseEvent')

        assert pl.iren.get_interactor_style() is original_style


def test_affine_widget_restores_custom_style_observers(affine_widget):
    """Restoring a custom style retains its instance and registered observers."""
    pl, widget = affine_widget
    style = _vtk.vtkInteractorStyleJoystickCamera()
    calls = []
    style.AddObserver('UserEvent', lambda *_: calls.append('called'))
    pl.iren.style = style
    widget._selected_actor = widget._arrows[0]

    widget._press_callback(pl.iren.interactor, 'LeftButtonPressEvent')
    widget._release_callback(pl.iren.interactor, 'LeftButtonReleaseEvent')

    assert pl.iren.get_interactor_style() is style
    style.InvokeEvent('UserEvent')
    assert calls == ['called']


@pytest.mark.parametrize(
    'axes',
    [
        np.eye(3),
        np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]),
        np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([[-1.0, 2.0, 2.0], [2.0, -1.0, 2.0], [2.0, 2.0, -1.0]]) / 3.0,
    ],
    ids=['identity', 'negated_xz', 'rotated_90', 'oblique'],
)
def test_affine_widget_rotation_direction(monkeypatch, axes):
    """Dragging a rotation arc rotates in the drag direction for any axes orientation."""
    origin = (1.0, -2.0, 0.5)
    origin_arr = np.array(origin)
    pl = pv.Plotter(window_size=(400, 400))
    actor = pl.add_mesh(pv.Cube())
    widget = pl.add_affine_transform_widget(actor, origin=origin, axes=axes)
    pl.show(auto_close=False)

    for axis_index in range(3):
        normal = widget.axes[axis_index]
        u = widget.axes[(axis_index + 1) % 3]
        v = np.cross(normal, u)
        basis = np.column_stack((u, v, normal))
        init_pos = origin_arr + u

        for signed_deg in (35.0, -35.0, 135.0, -135.0):
            theta = np.deg2rad(signed_deg)
            target_pos = origin_arr + np.cos(theta) * u + np.sin(theta) * v

            widget._selected_actor = widget._circles[axis_index]
            widget._pressing_down = True
            widget._init_position = init_pos
            monkeypatch.setattr(widget, '_get_world_coord_rot', lambda _iren, p=target_pos: p)

            widget._move_callback(pl.iren.interactor, 'MouseMoveEvent')

            rot_z = np.array(
                [
                    [np.cos(theta), -np.sin(theta), 0.0],
                    [np.sin(theta), np.cos(theta), 0.0],
                    [0.0, 0.0, 1.0],
                ],
            )
            expected = np.eye(4)
            expected[:3, :3] = basis @ rot_z @ basis.T
            expected[:3, 3] = origin_arr - expected[:3, :3] @ origin_arr
            assert np.allclose(actor.user_matrix, expected, atol=1e-6)
            widget._reset()

    pl.close()


@flaky_test
@pytest.mark.parametrize('style', ['trackball_style', 'zoom_style', 'terrain_style'])
def test_affine_widget(sphere, style):
    interact_calls = []
    release_calls = []

    def interact_callback(transform):
        interact_calls.append(transform)

    def release_callback(transform):
        release_calls.append(transform)

    pl = pv.Plotter(window_size=(400, 400))
    actor = pl.add_mesh(sphere)

    with pytest.raises(TypeError, match='callable'):
        pl.add_affine_transform_widget(actor, interact_callback='foo')

    with pytest.raises(ValueError, match=r'(3, 3)'):
        pl.add_affine_transform_widget(actor, axes=np.eye(5))

    axes = [[1, 0, 0], [0, 1, 0], [0, 0, -1]]
    with pytest.raises(ValueError, match='right-handed'):
        pl.add_affine_transform_widget(actor, axes=axes)

    with pytest.raises(ValueError, match='axes are not orthogonal'):
        pl.add_affine_transform_widget(actor, axes=[[1, 0, 0], [1e-3, 1, 0], [0, 0, 1]])

    with pytest.raises(ValueError, match='axes cannot be zeros'):
        pl.add_affine_transform_widget(actor, axes=np.zeros((3, 3)))

    n_actors = len(pl.actors)
    with pytest.raises(TypeError, match='axes must have real numbers'):
        pl.add_affine_transform_widget(actor, axes='abc')
    assert len(pl.actors) == n_actors

    widget = pl.add_affine_transform_widget(
        actor,
        interact_callback=interact_callback,
        release_callback=release_callback,
    )
    pl.iren.style = style
    original_style = pl.iren.get_interactor_style()
    pl.show(auto_close=False)

    assert not widget._selected_actor

    # move in the center and ensure that an actor is selected
    width, height = pl.window_size
    pl.iren._mouse_move(width // 2, height // 2)
    assert widget._selected_actor in widget._arrows + widget._circles
    assert widget._selected_actor.prop.color == pv.Color(DARK_YELLOW)

    # ensure that the actor gets deselected
    pl.iren._mouse_move(0, 0)
    assert not widget._selected_actor

    def test_translation(
        press_pos: tuple[float, float],
        move_pos: tuple[float, float],
        idx: int,
        direction: Literal['neg', 'pos'],
    ):
        pl.iren._mouse_left_button_press(*press_pos)
        assert widget._selected_actor is widget._arrows[idx]
        assert widget._pressing_down

        pl.iren._mouse_move(*move_pos)
        trans_val = actor.user_matrix[idx, 3]
        assert (trans_val < 0) if direction == 'neg' else (trans_val > 0)

        pl.iren._mouse_left_button_release(*move_pos)
        trans_val = actor.user_matrix[idx, 3]
        assert (trans_val < 0) if direction == 'neg' else (trans_val > 0)
        assert not widget._pressing_down
        assert pl.iren.get_interactor_style() is original_style
        widget._reset()
        assert np.allclose(widget._cached_matrix, np.eye(4))

    # test X axis translation
    test_translation(
        press_pos=(width // 2 - 4, height // 2 - 4),
        move_pos=(width, height // 2),
        idx=0,
        direction='neg',
    )

    # test callback called
    assert len(interact_calls) == 2
    assert interact_calls[0].shape == (4, 4)
    assert len(release_calls) == 1
    assert release_calls[0].shape == (4, 4)

    # test Y axis translation
    test_translation(
        press_pos=(width // 2 + 2, height // 2 - 3),
        move_pos=(width, height // 2),
        idx=1,
        direction='pos',
    )

    # test Z axis translation
    test_translation(
        press_pos=(width // 2, height // 2 + 5),
        move_pos=(width // 2, 0),
        idx=2,
        direction='neg',
    )

    def test_rotation(
        press_pos: tuple[float, float],
        move_pos: tuple[float, float],
        idx: int,
        rotation: Literal['ccw', 'cw'],
    ):
        pl.iren._mouse_left_button_press(*press_pos)
        assert widget._selected_actor is widget._circles[idx]
        assert widget._pressing_down
        pl.iren._mouse_move(*move_pos)
        euler_angles = r_mat_to_euler_angles(actor.user_matrix)
        assert euler_angles[idx] > 0 if rotation == 'ccw' else euler_angles[idx] < 0
        assert np.count_nonzero(np.isclose(euler_angles, 0)) == len(euler_angles) - 1
        pl.iren._mouse_left_button_release()
        assert not widget._pressing_down
        assert pl.iren.get_interactor_style() is original_style
        widget._reset()
        assert np.allclose(widget._cached_matrix, np.eye(4))

    # test X axis rotation, counterclockwise
    test_rotation(
        press_pos=(width // 2 + 30, height // 2),
        move_pos=(width // 2 + 21, height // 2 + 17),
        idx=0,
        rotation='ccw',
    )

    # test Y axis rotation, counterclockwise
    test_rotation(
        press_pos=(width // 2 - 20, height // 2 + 20),
        move_pos=(width // 2 - 30, height // 2 + 4),
        idx=1,
        rotation='ccw',
    )

    # test Z axis rotation, clockwise
    test_rotation(
        press_pos=(width // 2, height // 2 - 29),
        move_pos=(width // 2 - 12, height // 2 - 23),
        idx=2,
        rotation='cw',
    )

    # test change axes
    axes = np.array(
        [
            [0.70710678, 0.70710678, 0.0],
            [-0.70710678, 0.70710678, 0.0],
            [0.0, 0.0, 1.0],
        ],
    )
    widget.axes = axes
    assert np.allclose(widget.axes, axes)

    # test X axis translation with new axes
    test_translation(
        press_pos=(width // 2, height // 2 - 38),
        move_pos=(width // 2, height // 2 - 50),
        idx=0,
        direction='pos',
    )

    # test origin
    origin = np.random.default_rng().random(3)
    widget.origin = origin
    assert np.allclose(widget.origin, origin)

    # test disable
    assert pl.picking._picker_in_use
    widget.disable()
    assert not pl.picking._picker_in_use

    widget.remove()
    assert not widget._circles
    assert not widget._arrows


@pytest.mark.usefixtures('verify_image_cache')
def test_logo_widget():
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere())
    pl.add_logo_widget()
    pl.show()

    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere())
    pl.add_logo_widget(position=(0.01, 0.01), size=(0.8, 0.8))
    pl.show()

    pl = pv.Plotter()
    # has a 2 x 1 aspect ratio
    pl.add_logo_widget(examples.mapfile, position=(0.0, 0.0), size=(0.99, 0.495))
    pl.show()

    pl = pv.Plotter()
    pl.add_logo_widget(
        examples.download_vtk_logo().to_image(),
        position=(0.0, 0.0),
        size=(0.8, 0.8),
    )
    pl.show()

    pl = pv.Plotter()
    with pytest.raises(TypeError, match=r'must be a pyvista.ImageData or a file path'):
        pl.add_logo_widget(logo=0)


@pytest.mark.usefixtures('verify_image_cache')
def test_camera3d_widget():
    sphere = pv.Sphere()
    pl = pv.Plotter(window_size=[400, 200], shape=(1, 2))
    pl.add_mesh(sphere)
    pl.subplot(0, 1)
    pl.add_mesh(sphere)
    pl.add_camera3d_widget()
    pl.show(cpos=pl.camera_position)


@pytest.mark.parametrize('outline_opacity', [True, False, np.random.default_rng(0).random()])
def test_outline_opacity(uniform, outline_opacity):
    pl = pv.Plotter()
    func = lambda normal, origin: normal  # Does nothing  # noqa: ARG005
    pl.add_mesh(uniform)
    plane_widget = pl.add_plane_widget(
        callback=func, implicit=True, outline_opacity=outline_opacity
    )
    assert plane_widget.GetOutlineProperty().GetOpacity() == float(outline_opacity)
    pl.close()


@pytest.mark.usefixtures('verify_image_cache')
def test_clear_box_widget():
    mesh = pv.Cube()
    pl = pv.Plotter()
    pl.add_mesh(mesh)
    pl.add_box_widget(None)
    pl.clear_box_widgets()
    pl.show(cpos='xy')


@pytest.mark.usefixtures('verify_image_cache')
def test_clear_plane_widget():
    mesh = pv.Cube()
    pl = pv.Plotter()
    pl.add_mesh(mesh)
    pl.add_plane_widget(None)
    pl.clear_plane_widgets()
    pl.show(cpos='xy')


@pytest.mark.usefixtures('verify_image_cache')
def test_clear_line_widget():
    mesh = pv.Cube()
    pl = pv.Plotter()
    pl.add_mesh(mesh)
    pl.add_line_widget(None)
    pl.clear_line_widgets()
    pl.show(cpos='xy')


@pytest.mark.usefixtures('verify_image_cache')
def test_clear_slider_widget():
    mesh = pv.Cube()
    pl = pv.Plotter()
    pl.add_mesh(mesh)
    pl.add_slider_widget(None, [0, 1])
    pl.clear_slider_widgets()
    pl.show(cpos='xy')


@pytest.mark.usefixtures('verify_image_cache')
def test_clear_spline_widget():
    mesh = pv.Cube()
    pl = pv.Plotter()
    pl.add_mesh(mesh)
    pl.add_spline_widget(None)
    pl.clear_spline_widgets()
    pl.show(cpos='xy')


@pytest.mark.usefixtures('verify_image_cache')
def test_clear_measure_widget():
    mesh = pv.Cube()
    pl = pv.Plotter()
    pl.add_mesh(mesh)
    pl.add_measurement_widget(None)
    pl.clear_measure_widgets()
    pl.show(cpos='xy')


@pytest.mark.usefixtures('verify_image_cache')
def test_clear_sphere_widget():
    mesh = pv.Cube()
    pl = pv.Plotter()
    pl.add_mesh(mesh)
    pl.add_sphere_widget(None)
    pl.clear_sphere_widgets()
    pl.show(cpos='xy')


@pytest.mark.usefixtures('verify_image_cache')
def test_clear_camera_widget():
    mesh = pv.Cube()
    pl = pv.Plotter()
    pl.add_mesh(mesh)
    pl.add_camera_orientation_widget()
    pl.clear_camera_widgets()
    pl.show(cpos='xy')


@pytest.mark.usefixtures('verify_image_cache')
def test_clear_button_widget():
    mesh = pv.Cube()
    pl = pv.Plotter()
    pl.add_mesh(mesh)
    pl.add_checkbox_button_widget(None)
    pl.clear_button_widgets()
    pl.show(cpos='xy')


@pytest.mark.usefixtures('verify_image_cache')
def test_clear_logo_widget():
    mesh = pv.Cube()
    pl = pv.Plotter()
    pl.add_mesh(mesh)
    pl.add_logo_widget(None)
    pl.clear_logo_widgets()
    pl.show(cpos='xy')


@pytest.mark.usefixtures('verify_image_cache')
def test_clear_camera3d_widget():
    mesh = pv.Cube()
    pl = pv.Plotter()
    pl.add_mesh(mesh)
    pl.add_camera3d_widget()
    pl.clear_camera3d_widgets()
    pl.show(cpos='xy')


class TestEventParser:
    """Class to regroup tests for widgets that use the  ``_parse_interaction_event()`` function"""

    @pytest.fixture
    def plotter(self):
        yield (pl := pv.Plotter())
        pl.close()

    @pytest.mark.parametrize(
        ('method', 'widget'),
        [
            ('add_box_widget', 'vtkBoxWidget'),
            ('add_plane_widget', 'vtkImplicitPlaneWidget'),
            ('add_line_widget', 'vtkLineWidget'),
            ('add_text_slider_widget', 'vtkSliderWidget'),
            ('add_slider_widget', 'vtkSliderWidget'),
            ('add_sphere_widget', 'vtkSphereWidget'),
            ('add_spline_widget', 'vtkSplineWidget'),
        ],
    )
    def test_add_widget(
        self,
        plotter: pv.Plotter,
        method: str,
        widget: str,
        mocker: MockerFixture,
    ):
        # Arrange
        mock = mocker.patch.object(widgets, '_parse_interaction_event')
        mock_vtk = mocker.patch.object(widgets, '_vtk')

        if widget == 'vtkSplineWidget':
            mocker.patch.object(widgets.pv, 'wrap').return_value = pv.PolyData()

        kwargs = dict(callback=lambda *b: b, interaction_event=(e := 'foo'))
        if widget == 'vtkLineWidget':
            mock_vtk.vtkLineWidget().GetPoint1.return_value = (0,) * 3
            mock_vtk.vtkLineWidget().GetPoint2.return_value = (0,) * 3

        elif widget == 'vtkSliderWidget':
            k = 'data' if method == 'add_text_slider_widget' else 'rng'
            kwargs[k] = [0, 1]

        # Act
        method = getattr(plotter, method)
        method(**kwargs)

        # Assert
        mock.assert_called_with(e)
        getattr(mock_vtk, widget)().AddObserver.assert_called_with(mock(e), ANY)


@pytest.mark.parametrize(
    'attr',
    [
        'camera_widgets',
        'box_widgets',
        'box_clipped_meshes',
        'plane_widgets',
        'plane_clipped_meshes',
        'plane_sliced_meshes',
        'line_widgets',
        'slider_widgets',
        'threshold_meshes',
        'isovalue_meshes',
        'spline_widgets',
        'spline_sliced_meshes',
        'sphere_widgets',
        'button_widgets',
        'radio_button_widget_dict',
        'radio_button_title_dict',
        'distance_widgets',
        'logo_widgets',
        'camera3d_widgets',
    ],
)
def test_deprecated_widget_state_forward(attr):
    """Each deprecated state collection forwards to ``Plotter.widgets`` with a warning."""
    pl = pv.Plotter()
    with pytest.warns(PyVistaDeprecationWarning, match=attr):
        value = getattr(pl, attr)
    assert value is getattr(pl.widgets, attr)
    pl.close()


def test_clear_radio_button_widgets_forward(uniform):
    """``Plotter.clear_radio_button_widgets`` forwards to the widgets component."""
    pl = pv.Plotter()
    pl.add_mesh(uniform)
    pl.add_radio_button_widget(callback=lambda: None, radio_button_group='group')
    assert pl.widgets.radio_button_widget_dict['group']
    pl.clear_radio_button_widgets()
    assert pl.widgets.radio_button_widget_dict == {}
    pl.close()


def test_affine_widget_origin_array():
    pl = pv.Plotter()
    actor = pl.add_mesh(pv.Sphere())
    origin = np.array([1.0, 2.0, 3.0])
    widget = pl.add_affine_transform_widget(actor, origin=origin)
    origin += 1.0
    assert np.array_equal(widget.origin, (1.0, 2.0, 3.0))
    widget.origin = [[4, 5, 6]]
    assert np.array_equal(widget.origin, (4.0, 5.0, 6.0))
    assert np.array_equal(widget._arrows[0].user_matrix[:3, -1], (4.0, 5.0, 6.0))

    origin = np.array([4.0, 5.0, 6.0])
    widget.origin = origin
    origin += 1.0
    assert np.array_equal(widget.origin, (4.0, 5.0, 6.0))
    widget.origin = origin
    assert np.array_equal(widget._arrows[0].user_matrix[:3, -1], (5.0, 6.0, 7.0))
    match = (
        'origin has shape (2,) which is not allowed. Shape must be one of [(3,), (1, 3), (3, 1)].'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        widget.origin = (0, 0)
