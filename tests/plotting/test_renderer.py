from __future__ import annotations

import ast
import re

from hypothesis import given
from hypothesis import strategies as st
import numpy as np
import pytest

import pyvista as pv
from pyvista import _vtk
from pyvista import examples
from pyvista.plotting.errors import InvalidCameraError
from pyvista.plotting.prop_collection import _PropCollection
from pyvista.plotting.renderer import ACTOR_LOC_MAP


@pytest.fixture
def plane2x2():
    return pv.Plane(i_resolution=2, j_resolution=2)


def test_show_bounds_axes_ranges():
    pl = pv.Plotter()

    # test empty call
    pl.show_bounds()
    cube_axes_actor = pl.renderer.cube_axes_actor
    assert cube_axes_actor.GetBounds() == tuple(pl.bounds)

    # send bounds but no axes ranges
    bounds = (0, 1, 0, 1, 0, 1)
    pl.show_bounds(bounds=bounds)
    cube_axes_actor = pl.renderer.cube_axes_actor
    assert cube_axes_actor.bounds == bounds

    # send bounds and axes ranges
    axes_ranges = [0, 1, 0, 2, 0, 3]
    pl.show_bounds(bounds=bounds, axes_ranges=axes_ranges)
    cube_axes_actor = pl.renderer.cube_axes_actor
    assert cube_axes_actor.GetBounds() == bounds
    test_ranges = [
        *cube_axes_actor.GetXAxisRange(),
        *cube_axes_actor.GetYAxisRange(),
        *cube_axes_actor.GetZAxisRange(),
    ]
    assert test_ranges == axes_ranges

    # make sure that the axes labels match the axes ranges
    labels_ranges = []
    for axis in range(3):
        axis_labels = pl.renderer.cube_axes_actor.GetAxisLabels(axis)
        labels_ranges.append(float(axis_labels.GetValue(0)))
        labels_ranges.append(float(axis_labels.GetValue(axis_labels.GetNumberOfValues() - 1)))
    assert labels_ranges == axes_ranges


def test_show_grid_axes_ranges_with_all_edges():
    pl = pv.Plotter()

    axes_ranges = [5, 10, 5, 10, 5, 10]
    pl.show_grid(axes_ranges=axes_ranges, all_edges=True)
    labels_ranges = []
    for axis in range(3):
        axis_labels = pl.renderer.cube_axes_actor.GetAxisLabels(axis)
        labels_ranges.append(float(axis_labels.GetValue(0)))
        labels_ranges.append(float(axis_labels.GetValue(axis_labels.GetNumberOfValues() - 1)))
    assert labels_ranges == axes_ranges


def test_show_bounds_keeps_explicit_bounds():
    """Regression test for https://github.com/pyvista/pyvista/issues/8231."""
    bounds = (1.0, 7.0, 2.0, 5.0, -2.0, 2.0)
    pl = pv.Plotter()
    actor = pl.show_bounds(bounds=bounds)
    pl.add_mesh(pv.Sphere(radius=5))
    assert actor.bounds == bounds


def test_show_bounds_keeps_mesh_bounds():
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere(radius=5))
    actor = pl.show_bounds(mesh=pv.Cube())
    pl.add_mesh(pv.Sphere(radius=9))
    assert actor.bounds == pv.Cube().bounds


def test_show_bounds_keeps_axes_ranges():
    ranges = (0.0, 100.0)
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere())
    actor = pl.show_bounds(axes_ranges=[*ranges, *ranges, *ranges])
    pl.add_mesh(pv.Cube())
    assert actor.x_axis_range == ranges
    assert actor.y_axis_range == ranges
    assert actor.z_axis_range == ranges


def test_show_bounds_keeps_padding():
    padded = pytest.approx((-0.6, 0.6, -0.6, 0.6, -0.6, 0.6))
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere())
    actor = pl.show_bounds(padding=0.1)
    pl.add_mesh(pv.Cube())
    assert actor.bounds == padded
    # padding must not compound as more actors are added
    pl.add_mesh(pv.Cube())
    assert actor.bounds == padded


def test_show_bounds_follows_scene():
    cube = pv.Cube()
    pl = pv.Plotter()
    actor = pl.show_bounds()
    pl.add_mesh(cube)
    assert actor.bounds == cube.bounds


def test_show_bounds_scaled_keeps_zaxis():
    """Regression test for https://github.com/pyvista/pyvista/issues/8687."""
    pl = pv.Plotter()
    pl.set_scale(zscale=2)
    pl.add_mesh(pv.Sphere())
    actor = pl.show_bounds(location='outer', grid='back')
    assert not actor.use_2d_mode
    assert actor.z_axis_visibility
    assert len(actor.z_labels) == 5


def test_show_bounds_scaled_after_show_keeps_zaxis():
    """Scaling after the axes exist must not switch them to 2D either.

    Regression test for https://github.com/pyvista/pyvista/issues/4768.
    """
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere())
    actor = pl.show_bounds(font_size=24)
    pl.set_scale(1, 1, 2)
    assert not actor.use_2d_mode
    assert actor.z_axis_visibility
    assert not actor.GetUseTextActor3D()


def test_show_bounds_keeps_use_2d():
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere())
    actor = pl.show_bounds(use_2d=True)
    assert actor.use_2d_mode
    pl.add_mesh(pv.Cube())
    assert actor.use_2d_mode


def test_show_bounds_scaled_drops_3d_text():
    """3D text is not placed correctly on a scaled renderer, whichever order it is set in."""
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere())
    actor = pl.show_bounds(use_3d_text=True)
    assert actor.GetUseTextActor3D()
    pl.set_scale(zscale=2)
    assert not actor.GetUseTextActor3D()


def test_show_bounds_scaled_keeps_text_changes():
    """Dropping 3D text happens once, not on every actor added afterwards."""
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere())
    actor = pl.show_bounds()
    pl.set_scale(zscale=2)
    actor.GetLabelTextProperty(0).SetFontSize(37)
    pl.add_mesh(pv.Cube())
    assert actor.GetLabelTextProperty(0).GetFontSize() == 37


SCALE = (1.0, 15.0, 5.0)


@pytest.mark.parametrize('scale_first', [True, False])
def test_add_bounding_box_scaled(scale_first):
    """The box sits on the scene whichever order the scale is set in.

    Regression test for https://github.com/pyvista/pyvista/issues/4695.
    """
    pl = pv.Plotter()
    mesh_actor = pl.add_mesh(pv.Sphere())
    if scale_first:
        pl.set_scale(*SCALE)
    pl.add_bounding_box()
    if not scale_first:
        pl.set_scale(*SCALE)
    assert np.allclose(pl.renderer.bounding_box_actor.GetBounds(), mesh_actor.GetBounds())


def test_add_bounding_box_rescaled_keeps_actor():
    """A scale change moves the box with the scene; only a bigger scene rebuilds it."""
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere())
    box = pl.add_bounding_box()
    pl.set_scale(*SCALE)
    assert pl.renderer.bounding_box_actor is box
    pl.add_mesh(pv.Cube(x_length=3.0))
    new_box = pl.renderer.bounding_box_actor
    assert new_box is not box
    expected = pl.renderer.compute_bounds(ignore_actors=[new_box])
    assert np.allclose(new_box.GetBounds(), expected)


@pytest.mark.parametrize('scale_first', [True, False])
def test_add_floor_scaled(scale_first):
    """The floor scales with the scene, padding and offset included.

    Regression test for https://github.com/pyvista/pyvista/issues/4695.
    """

    def floor_bounds(scale):
        pl = pv.Plotter()
        pl.add_mesh(pv.Sphere())
        if scale_first:
            pl.set_scale(*scale)
        floor = pl.add_floor('-z', pad=0.5, offset=0.5)
        if not scale_first:
            pl.set_scale(*scale)
        return np.array(floor.GetBounds())

    unscaled = floor_bounds((1.0, 1.0, 1.0))
    assert np.allclose(floor_bounds(SCALE), unscaled * np.repeat(SCALE, 2))


def test_link_views_moves_bounds_axes_camera():
    """Axes built before the views were linked follow the shared camera.

    Regression test for https://github.com/pyvista/pyvista/issues/3082.
    """
    pl = pv.Plotter(shape=(1, 2))
    for index in range(2):
        pl.subplot(0, index)
        pl.add_mesh(pv.Sphere())
        pl.show_bounds()
    pl.link_views()
    assert pl.renderers[1].camera is pl.renderers[0].camera
    assert all(r.cube_axes_actor.camera is r.camera for r in pl.renderers)
    pl.unlink_views()
    assert pl.renderers[1].camera is not pl.renderers[0].camera
    assert all(r.cube_axes_actor.camera is r.camera for r in pl.renderers)


def test_remove_bounds_axes_forgets_pinned_bounds():
    """Pinned bounds do not outlive the actor they were pinned for."""
    cube = pv.Cube()
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere())
    pl.show_bounds(bounds=(0, 1, 0, 1, 0, 1))
    pl.remove_bounds_axes()
    pl.renderer.cube_axes_actor = pv.CubeAxesActor(pl.camera, bounds=(0, 1, 0, 1, 0, 1))
    pl.add_mesh(cube)
    assert pl.renderer.cube_axes_actor.bounds == cube.bounds


def test_show_bounds_actor_assigned_directly_follows_scene():
    """An actor put on the renderer by hand still tracks the scene."""
    cube = pv.Cube()
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere())
    pl.renderer.cube_axes_actor = pv.CubeAxesActor(pl.camera, bounds=(0, 1, 0, 1, 0, 1))
    pl.add_mesh(cube)
    assert pl.renderer.cube_axes_actor.bounds == cube.bounds


def test_update_bounds_reapplies_padding_and_ranges():
    """The actor keeps what it was built with when its bounds are updated."""
    ranges = (0.0, 100.0)
    actor = pv.CubeAxesActor(
        pv.Plotter().camera,
        bounds=(0, 1, 0, 1, 0, 1),
        padding=0.1,
        axes_ranges=[*ranges, *ranges, *ranges],
    )
    actor.update_bounds((-1, 1, -1, 1, -1, 1))
    assert actor.bounds == pytest.approx((-1.2, 1.2, -1.2, 1.2, -1.2, 1.2))
    assert actor.x_axis_range == ranges
    assert actor.z_axis_range == ranges


def test_show_bounds_with_scaling(sphere):
    pl = pv.Plotter()
    pl.add_mesh(sphere)
    actor0 = pl.show_bounds()
    expected_default = pv.vtk_version_info < (9, 6, 0)
    assert actor0.GetUseTextActor3D() == expected_default
    pl.set_scale(0.5, 0.5, 2)
    actor1 = pl.show_bounds()
    assert not actor1.GetUseTextActor3D()


def test_show_bounds_invalid_axes_ranges():
    pl = pv.Plotter()

    # send incorrect axes_ranges types
    axes_ranges = 1
    with pytest.raises(
        ValueError,
        match=r'axes_ranges has shape \(\) which is not allowed\. Shape must be \(6,\)\.',
    ):
        pl.show_bounds(axes_ranges=axes_ranges)

    axes_ranges = [0, 1, 'a', 'b', 2, 3]
    with pytest.raises(TypeError, match='axes_ranges must have real numbers'):
        pl.show_bounds(axes_ranges=axes_ranges)

    axes_ranges = [0, 1, 2, 3, 4]
    with pytest.raises(
        ValueError,
        match=r'axes_ranges has shape \(5,\) which is not allowed\. Shape must be \(6,\)\.',
    ):
        pl.show_bounds(axes_ranges=axes_ranges)

    axes_ranges = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12]]
    with pytest.raises(
        ValueError,
        match=r'axes_ranges has shape \(6, 2\) which is not allowed\. Shape must be \(6,\)\.',
    ):
        pl.show_bounds(axes_ranges=axes_ranges)


@pytest.mark.skip_plotting
def test_camera_position():
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere())
    pl.show()
    cpos = pl.camera_position
    assert isinstance(cpos, pv.CameraPosition)

    # Test str format is a list
    assert ast.literal_eval(str(cpos)) == cpos.to_list()

    # Test repr format is a CameraPosition call with literal arguments
    call = ast.parse(repr(cpos), mode='eval').body
    assert isinstance(call, ast.Call)
    assert call.func.id == pv.CameraPosition.__name__
    cpos2 = pv.CameraPosition(**{kw.arg: ast.literal_eval(kw.value) for kw in call.keywords})
    assert cpos2 == cpos


def test_camera_position_holds_tuples_of_floats():
    cpos = pv.CameraPosition([1, 2, 3], np.array([4.0, 5.0, 6.0]), (0, 0, 1))
    assert cpos.position == (1.0, 2.0, 3.0)
    assert cpos.focal_point == (4.0, 5.0, 6.0)
    assert cpos.viewup == (0.0, 0.0, 1.0)
    assert cpos.to_list() == [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0), (0.0, 0.0, 1.0)]
    assert cpos[0] == (1.0, 2.0, 3.0)

    cpos.position = np.array([7, 8, 9])
    cpos.focal_point = [0, 0, 0]
    cpos.viewup = (0, 1, 0)
    assert cpos.position == (7.0, 8.0, 9.0)
    assert cpos.focal_point == (0.0, 0.0, 0.0)
    assert cpos.viewup == (0.0, 1.0, 0.0)


@pytest.mark.parametrize('vector', [[1, 2], 'not a vector'])
def test_camera_position_raises(vector):
    match = 'position'
    with pytest.raises((TypeError, ValueError), match=match):
        pv.CameraPosition(vector, (0, 0, 0), (0, 0, 1))


@pytest.mark.parametrize('viewup', [(0, 0, 0), [0.0, 0.0, 0.0]])
def test_camera_position_viewup_cannot_be_zero(viewup):
    match = 'Camera up vector cannot be zero.'
    with pytest.raises(ValueError, match=match):
        pv.CameraPosition((1, 0, 0), (0, 0, 0), viewup)

    cpos = pv.CameraPosition((1, 0, 0), (0, 0, 0), (0, 0, 1))
    with pytest.raises(ValueError, match=match):
        cpos.viewup = viewup


@pytest.mark.parametrize('other', [5, 'xy', None, [1, 2], [(1, 2), (3, 4), (5, 6)]])
def test_camera_position_eq_other_types(other):
    assert pv.CameraPosition((1, 0, 0), (0, 0, 0), (0, 0, 1)) != other


def test_camera_position_eq_sequence():
    cpos = pv.CameraPosition((1, 0, 0), (0, 0, 0), (0, 0, 1))
    assert cpos == [[1, 0, 0], [0, 0, 0], [0, 0, 1]]
    assert cpos == np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert cpos != [[9, 0, 0], [0, 0, 0], [0, 0, 1]]


@pytest.mark.parametrize('location', [[[1, 2], [3, 4], [5, 6]], [1, 2, 3, 4]])
def test_camera_position_setter_raises(location):
    pl = pv.Plotter()
    with pytest.raises(InvalidCameraError, match='camera position'):
        pl.camera_position = location


@pytest.mark.skip_plotting
def test_plotter_camera_position():
    pl = pv.Plotter()
    pl.set_position([1, 1, 1], render=True)


def test_renderer_set_viewup():
    pl = pv.Plotter()
    pl.renderer.set_viewup([1, 1, 1])


def test_reset_camera():
    pl = pv.Plotter()
    pl.reset_camera(bounds=(-1, 1, -1, 1, -1, 1))


def test_view_isometric():
    pl = pv.Plotter()
    pl.view_isometric(bounds=(-1, 1, -1, 1, -1, 1))


def test_view_xy():
    pl = pv.Plotter()
    pl.view_xy(bounds=(-1, 1, -1, 1, -1, 1))


def test_view_yx():
    pl = pv.Plotter()
    pl.view_yx(bounds=(-1, 1, -1, 1, -1, 1))


def test_view_xz():
    pl = pv.Plotter()
    pl.view_xz(bounds=(-1, 1, -1, 1, -1, 1))


def test_view_zx():
    pl = pv.Plotter()
    pl.view_zx(bounds=(-1, 1, -1, 1, -1, 1))


def test_view_yz():
    pl = pv.Plotter()
    pl.view_yz(bounds=(-1, 1, -1, 1, -1, 1))


def test_view_zy():
    pl = pv.Plotter()
    pl.view_zy(bounds=(-1, 1, -1, 1, -1, 1))


def test_camera_is_set():
    pl = pv.Plotter()
    assert not pl.camera_set
    assert not pl.renderer.camera_set

    renderer = pv.Renderer(pl)
    assert not renderer.camera_set


def test_layer():
    pl = pv.Plotter()
    pl.renderer.layer = 1
    assert pl.renderer.layer == 1
    pl.renderer.layer = 0
    assert pl.renderer.layer == 0


@pytest.mark.parametrize('has_border', [True, False])
def test_border(has_border):
    border_color = (1.0, 1.0, 1.0)
    border_width = 1
    pl = pv.Plotter(border=has_border, border_color=border_color, border_width=border_width)
    assert pl.renderer.has_border is has_border

    if has_border:
        assert pl.renderer.border_color == border_color
    else:
        assert pl.renderer.border_color is None

    if has_border:
        assert pl.renderer.border_width == border_width
    else:
        assert pl.renderer.border_width == 0


def test_border_defaults_from_theme():
    """Plotter should pick up border color/width from the theme when unset."""
    pl = pv.Plotter(shape=(1, 2))
    try:
        expected_color = pv.global_theme.border_color
        expected_width = pv.global_theme.border_width
        overlay = pl.renderers.border_overlay_renderer
        assert overlay is not None
        assert overlay.border_color == expected_color
        assert overlay.border_width == expected_width
    finally:
        pl.close()


def test_border_explicit_overrides_theme():
    pl = pv.Plotter(shape=(1, 2), border_color='red', border_width=3)
    try:
        overlay = pl.renderers.border_overlay_renderer
        assert overlay is not None
        assert overlay.border_color == pv.Color('red')
        assert overlay.border_width == 3
    finally:
        pl.close()


@pytest.mark.parametrize('side', ['top', 'left', 'bottom', 'right'])
def test_add_border_edges_single_side(side):
    """add_border should honor the ``edges`` kwarg and draw only the requested line."""
    pl = pv.Plotter()
    try:
        # Remove the default (full) border actor before adding a single-side one.
        if pl.renderer.has_border:
            pl.renderer.RemoveViewProp(pl.renderer._border_actor)
            pl.renderer._border_actor = None
        actor = pl.renderer.add_border(edges=[side])
        poly = actor.GetMapper().GetInput()
        assert poly.GetNumberOfLines() == 1
    finally:
        pl.close()


def _overlay_seam_count(pl):
    overlay = pl.renderers.border_overlay_renderer
    if overlay is None:
        return 0
    count = 0
    for actor in (overlay._border_actor, overlay._border_actor_secondary):
        if actor is not None:
            count += actor.GetMapper().GetInput().GetNumberOfLines()
    return count


def _per_renderer_has_border(pl):
    return [renderer.has_border for renderer in pl.renderers]


def test_interior_border_overlay_1x2():
    """A 1x2 plotter gets one interior seam, drawn from the overlay renderer."""
    pl = pv.Plotter(shape=(1, 2))
    try:
        # Per-subplot borders are dropped in favor of the shared overlay.
        assert _per_renderer_has_border(pl) == [False, False]
        # One vertical seam between the two subplots.
        assert _overlay_seam_count(pl) == 1
    finally:
        pl.close()


def test_interior_border_overlay_2x2():
    """A 2x2 plotter produces exactly two interior seams (one H, one V)."""
    pl = pv.Plotter(shape=(2, 2))
    try:
        assert _per_renderer_has_border(pl) == [False] * 4
        # Two seams total: one horizontal and one vertical.
        assert _overlay_seam_count(pl) == 2
    finally:
        pl.close()


def test_interior_border_overlay_3x1():
    """A 3x1 plotter produces two horizontal seams from the overlay."""
    pl = pv.Plotter(shape=(3, 1))
    try:
        assert _per_renderer_has_border(pl) == [False] * 3
        # Two horizontal seams between the three stacked rows.
        assert _overlay_seam_count(pl) == 2
    finally:
        pl.close()


def test_interior_border_overlay_string_shape():
    """String-shape layouts also route seams through the overlay renderer."""
    pl = pv.Plotter(shape='1|3')
    try:
        assert all(h is False for h in _per_renderer_has_border(pl))
        # "1|3" has one vertical seam separating the big left panel from
        # the right column, plus two horizontal seams inside the right
        # column — 3 segments total.
        assert _overlay_seam_count(pl) == 3
    finally:
        pl.close()


def test_interior_border_disabled_single_plotter():
    """A 1x1 plotter should not grow an interior border (there are no neighbors)."""
    pl = pv.Plotter()
    try:
        assert not pl.renderer.has_border
        assert pl.renderers.border_overlay_renderer is None
    finally:
        pl.close()


def test_interior_border_preserves_full_border_on_explicit_single():
    """Explicit border=True on a 1x1 plotter keeps the full rectangle.

    The interior-only refactor is gated on multi-subplot layouts so that
    users who opt in on a single plotter still see all four edges.
    """
    pl = pv.Plotter(border=True)
    try:
        assert pl.renderer.has_border
        # The lone renderer keeps all four edges of its own border actor.
        assert pl.renderer._border_actor.GetMapper().GetInput().GetNumberOfLines() == 4
        assert pl.renderers.border_overlay_renderer is None
    finally:
        pl.close()


def test_border_exterior_same_as_true_for_single_subplot():
    """``border='exterior'`` and ``border=True`` are equivalent on a single subplot."""
    pl_true = pv.Plotter(border=True)
    pl_exterior = pv.Plotter(border='exterior')
    try:
        lines_true = pl_true.renderer._border_actor.GetMapper().GetInput().GetNumberOfLines()
        lines_exterior = (
            pl_exterior.renderer._border_actor.GetMapper().GetInput().GetNumberOfLines()
        )
        assert lines_true == lines_exterior == 4
    finally:
        pl_true.close()
        pl_exterior.close()


def test_border_interior_has_no_effect_for_single_subplot():
    """``border='interior'`` draws nothing on a single subplot."""
    pl = pv.Plotter(border='interior')
    try:
        assert not pl.renderer.has_border
        assert pl.renderers.border_overlay_renderer is None
    finally:
        pl.close()


@pytest.mark.parametrize(
    ('border', 'expected_lines'),
    [
        (None, 2),  # default: interior seams only
        (False, 0),  # nothing at all
        (True, 6),  # outer frame (4) + interior seams (2)
        ('interior', 2),  # interior seams only, same as the default
        ('exterior', 4),  # outer frame only
        (np.bool_(True), 6),  # a numpy bool is not `True` by identity, only by value
        (np.bool_(False), 0),
    ],
)
def test_border_literal_modes(border, expected_lines):
    """Each of ``border``'s bool, ``numpy.bool_``, and string-literal values resolves correctly."""
    pl = pv.Plotter(shape=(2, 2), border=border)
    try:
        assert _per_renderer_has_border(pl) == [False] * 4
        assert _overlay_seam_count(pl) == expected_lines
    finally:
        pl.close()


def test_border_invalid_value_raises():
    """An unrecognized ``border`` value raises, rather than silently drawing nothing."""
    with pytest.raises(ValueError, match='interior'):
        pv.Plotter(shape=(2, 2), border='sideways')


def test_drop_border_actor_removes_both_primary_and_secondary_actor():
    """``_drop_border_actor`` removes the secondary actor too, when one exists.

    A secondary actor only ever exists on the shared overlay renderer,
    and only when both interior seams and the exterior frame are drawn
    together (they need different line widths, so they can't share one
    actor -- see ``Renderers._build_border_overlay_renderer``). No
    other renderer ever has one, so exercising this on the overlay is
    the only way to cover the branch that removes it.
    """
    pl = pv.Plotter(shape=(2, 2), border=True)  # both interior and exterior
    try:
        overlay = pl.renderers.border_overlay_renderer
        assert overlay is not None
        assert overlay._border_actor is not None
        assert overlay._border_actor_secondary is not None

        overlay._drop_border_actor()

        assert overlay._border_actor is None
        assert overlay._border_actor_secondary is None
    finally:
        pl.close()


@pytest.mark.parametrize(
    ('shape', 'expects_overlay'),
    [
        ((1, 1), False),
        ([1, 1], False),
        (np.array([1, 1]), False),
        ((2, 2), True),
        (np.array([2, 2]), True),
        ('3|1', True),
    ],
)
def test_border_default_handles_non_tuple_shape(shape, expects_overlay):
    """``border``'s default resolution doesn't choke on a list/array ``shape``."""
    pl = pv.Plotter(shape=shape)
    try:
        assert (pl.renderers.border_overlay_renderer is not None) is expects_overlay
    finally:
        pl.close()


def test_bad_legend_origin_and_size(sphere):
    """Ensure bad parameters to origin/size raise."""
    pl = pv.Plotter()
    pl.add_mesh(sphere)
    legend_labels = [['sphere', 'r']]
    with pytest.raises(ValueError, match="loc 'bar' is not valid"):
        pl.add_legend(labels=legend_labels, loc='bar')
    with pytest.raises(
        ValueError,
        match=re.escape('`size` must have a length equal to any of: 2. Got length 0 instead.'),
    ):
        pl.add_legend(labels=legend_labels, size=[])
    # test non-sequences also raise
    with pytest.raises(TypeError, match='`size` must be an instance of'):
        pl.add_legend(labels=legend_labels, size=type)


@pytest.mark.parametrize('loc', ACTOR_LOC_MAP)
def test_add_legend_loc(loc):
    pl = pv.Plotter()
    pl.add_mesh(pv.PolyData([0.0, 0.0, 0.0]), label='foo')
    legend = pl.add_legend(loc=loc)

    # note: this is only valid with the defaults:
    # border=0.05 and size=(0.2, 0.2)
    positions = {
        'upper right': (0.75, 0.75),
        'upper left': (0.05, 0.75),
        'lower left': (0.05, 0.05),
        'lower right': (0.75, 0.05),
        'center left': (0.05, 0.4),
        'center right': (0.75, 0.4),
        'lower center': (0.4, 0.05),
        'upper center': (0.4, 0.75),
        'center': (0.4, 0.4),
    }
    assert legend.GetPosition() == positions[loc]


def test_add_legend_no_face(sphere):
    pl = pv.Plotter()
    sphere.point_data['Z'] = sphere.points[:, 2]
    pl.add_mesh(sphere, scalars='Z', label='sphere')
    pl.add_legend(face=None)

    pl = pv.Plotter()
    pl.add_mesh(sphere)
    pl.add_legend(labels=[['sphere', 'k']], face=None)


def test_add_remove_legend(sphere):
    pl = pv.Plotter()
    pl.add_mesh(sphere, label='sphere')
    pl.add_legend()
    pl.remove_legend()


LEGEND_FACES = {
    '-': '-',
    '^': '^',
    'o': 'o',
    'r': 'r',
    'none_str': 'none',
    'None': None,
    'custom': pv.ParametricKlein(),
}


@pytest.mark.usefixtures('verify_image_cache')
@pytest.mark.parametrize('face', LEGEND_FACES.values(), ids=LEGEND_FACES.keys())
def test_legend_face(face):
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere(center=(0.5, -0.5, 1)), color='r', label='Sphere')
    pl.add_mesh(pv.Cube(), color='w', label='Cube')
    # add a large legend to ensure test fails if face is not configured right
    pl.add_legend(face=face, bcolor='k', size=(0.6, 0.6))
    pl.show()


def test_legend_from_glyph(sphere, verify_image_cache):
    verify_image_cache.high_variance_test = True
    pl = pv.Plotter()
    x = sphere.face_normals[:, 0] ** 2
    y = sphere.face_normals[:, 1] ** 2
    z = sphere.face_normals[:, 2] ** 2

    sphere['scale'] = (x**2 + y**2 + z**2) ** (1 / 2)
    sphere['normals'] = sphere.face_normals * 0.1

    arrows = sphere.glyph(scale='scale', orient='normals', tolerance=0.05)
    pl.add_mesh(arrows, color='red', label='Magnitude')
    pl.add_mesh(sphere)
    pl.add_legend(size=(0.5, 0.5))
    pl.show()


@pytest.mark.usefixtures('verify_image_cache')
def test_legend_from_multiple_glyph(plane2x2):
    pl = pv.Plotter()
    plane2x2['Normals2'] = -1 * plane2x2['Normals'].copy()

    arrows = plane2x2.glyph(scale='Normals', orient='Normals', tolerance=0.05)
    pl.add_mesh(arrows, color='black', label='label 1')

    arrows2 = plane2x2.glyph(scale='Normals', orient='Normals2', tolerance=0.05)
    pl.add_mesh(arrows2, color='red', label='label 2')

    pl.add_mesh(plane2x2, color='white')

    pl.add_legend(size=(0.5, 0.5), bcolor='gray')
    pl.show()


@pytest.mark.usefixtures('verify_image_cache')
def test_legend_using_add_legend(plane2x2):
    pl = pv.Plotter()

    arrows = plane2x2.glyph(scale='Normals', orient='Normals', tolerance=0.05)
    pl.add_mesh(arrows, color='black', label='label 1')

    pl.add_mesh(plane2x2, color='white')

    legend_entries = []
    legend_entries.append(['my label 1', 'g'])
    legend_entries.append(['my label 2', 'blue'])
    pl.add_legend(legend_entries, size=(0.5, 0.5), bcolor='gray')
    pl.show()


@pytest.mark.usefixtures('verify_image_cache')
def test_legend_using_add_legend_with_glyph(plane2x2):
    pl = pv.Plotter()

    arrows = plane2x2.glyph(scale='Normals', orient='Normals', tolerance=0.05)
    pl.add_mesh(arrows, color='black', label='label 1')

    pl.add_mesh(plane2x2, color='white')

    legend_entries = []
    legend_entries.append(['my label 1', 'g'])
    legend_entries.append(['my label 2', 'blue', pv.Circle()])
    legend_entries.append({'label': 'my label 3', 'color': (0.0, 1.0, 1.0), 'face': pv.Arrow()})
    legend_entries.append({'label': 'my label 3', 'color': (0.0, 1.0, 1.0), 'face': 'circle'})
    legend_entries.append({'label': 'my label 3', 'color': (0.0, 1.0, 1.0), 'face': None})

    pl.add_legend(legend_entries, size=(0.5, 0.5), bcolor='gray')
    pl.show()


@pytest.mark.usefixtures('verify_image_cache')
def test_legend_using_add_legend_only_labels(plane2x2):
    pl = pv.Plotter()

    arrows = plane2x2.glyph(scale='Normals', orient='Normals', tolerance=0.05)
    pl.add_mesh(arrows, color='black', label='label 1')

    pl.add_mesh(plane2x2, color='white')

    legend_entries = ['label 1', 'label 2']

    pl.add_legend(legend_entries, size=(0.5, 0.5), bcolor='gray')
    pl.show()


@pytest.mark.usefixtures('verify_image_cache')
@pytest.mark.parametrize('use_dict_labels', [True, False], ids=['dict', 'no_dict'])
def test_legend_using_add_legend_dict(use_dict_labels):
    sphere_label = 'sphere'
    sphere_color = 'r'
    sphere_kwargs = dict(color=sphere_color)

    cube_label = 'cube'
    cube_color = 'w'
    cube_kwargs = dict(color=cube_color)

    legend_kwargs = dict(bcolor='k', size=(0.6, 0.6))
    if use_dict_labels:
        legend_kwargs['labels'] = {
            sphere_label: sphere_color,
            cube_label: cube_color,
        }
    else:
        sphere_kwargs['label'] = sphere_label
        cube_kwargs['label'] = cube_label

    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere(center=(0.5, -0.5, 1)), **sphere_kwargs)
    pl.add_mesh(pv.Cube(), **cube_kwargs)
    pl.add_legend(**legend_kwargs)
    pl.show()


@pytest.mark.usefixtures('verify_image_cache')
def test_legend_add_entry_warning():
    pl = pv.Plotter()
    legend_entries = [{'label': 'my label 3', 'color': (0.0, 1.0, 1.0), 'non_used_arg': 'asdf'}]

    with pytest.warns(UserWarning, match='Some of the arguments given to legend are not used'):
        pl.add_legend(legend_entries, size=(0.5, 0.5))
    pl.show()


def test_legend_add_entry_exception():
    pl = pv.Plotter()
    legend_entries = np.array([1, 2])  # Not allowed type

    with pytest.raises(TypeError, match='The object passed to the legend'):
        pl.add_legend(legend_entries)
    pl.show()


def test_add_legend_background_opacity(sphere):
    background_opacity = 0.4
    pl = pv.Plotter()
    pl.add_mesh(sphere, label='sphere')
    actor = pl.add_legend(background_opacity=background_opacity)
    assert actor.GetBackgroundOpacity() == background_opacity


def test_viewport():
    pl = pv.Plotter(shape=(1, 2))
    assert pl.renderers[0].viewport == (0.0, 0.0, 0.5, 1.0)
    pl.renderers[0].viewport = (0.125, 0.25, 0.375, 0.75)
    assert pl.renderers[0].viewport == (0.125, 0.25, 0.375, 0.75)


def test_actors_prop_collection_init():
    pl = pv.Plotter()
    prop_collection = pl.renderer._actors
    assert isinstance(prop_collection, _PropCollection)
    assert prop_collection._prop_collection is pl.renderer.GetViewProps()
    assert len(prop_collection) == 0

    pl.add_mesh(pv.Sphere())

    assert len(prop_collection) == 1
    keys = list(pl.renderer.actors.keys())
    assert len(keys) == 1
    assert keys[0].startswith('PolyData(Addr=0')
    assert pl.renderer._actors is prop_collection


def test_actors_after_close():
    # Regression test for #8419: closing a plotter must not leave the renderer's
    # `_actors` attribute deleted (which `_NoNewAttributesMixin` could never restore,
    # raising "'Renderer' object has no attribute '_actors'" on any later access).
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere(), name='sph')
    assert len(pl.renderer.actors) == 1

    pl.close()

    # `_actors` is reset to None instead of being deleted, so accessing it no longer raises.
    assert pl.renderer._actors is None
    # and the public `actors` property keeps working, reporting no actors.
    assert pl.renderer.actors == {}
    # methods that read `_actors` must tolerate the closed (None) state, not raise.
    assert pl.renderer.compute_bounds() is not None
    assert pl.renderer.remove_actor('nonexistent') is False
    # Plotter-level methods that scan renderer actors must tolerate the closed state too.
    assert pl.where_is('sph') == []
    pl.increment_point_size_and_line_width(1)


def _add_self_referencing_observer(pl, vtk_obj):
    """Add an observer whose callback closes over ``pl``.

    VTK's observer/command storage holds the callback (and anything it closes
    over) in a way that isn't visible to Python's cyclic garbage collector.
    Without that, plain refcounting already collects an unreferenced ``pl`` --
    an observer like this is what makes a *missing* ``close()`` cleanup step
    actually manifest as a real, unreachable leak instead of getting silently
    swept up anyway.
    """

    def _cb(*_args):
        return pl

    vtk_obj.AddObserver('ModifiedEvent', _cb)


def test_border_actor_gc_after_close():
    # Regression test: `Renderer.close()` must clear `_border_actor` (in addition
    # to `_bounding_box`/`_box_object`/`_marker_actor`, which it already cleared)
    # so the border actor can be garbage-collected instead of lingering after close.
    pl = pv.Plotter(border=True)
    _add_self_referencing_observer(pl, pl.renderer._border_actor)
    pl.close()


def test_render_passes_gc_after_close():
    # Regression test: `Renderer.close()` must clean up render passes (e.g. the
    # EDL pass enabled below) the same way `deep_clean()` already does, so their
    # VTK objects don't linger after close.
    pl = pv.Plotter()
    pl.enable_eye_dome_lighting()
    _add_self_referencing_observer(pl, pl.renderer._render_passes._edl_pass)
    pl.close()


def test_actors_removed_from_scene_on_close():
    # Regression test: `Renderer.close()` must detach all props from the
    # underlying vtkRenderer's actual scene graph (e.g. via `RemoveAllViewProps()`),
    # not just drop pyvista's own Python-side references to them. VTK's own C++
    # reference counting otherwise keeps a still-attached prop -- and everything
    # it owns, like the cube axes actor's axis label arrays below -- alive
    # regardless of whether pyvista still holds a Python attribute pointing to it.
    pl = pv.Plotter()
    pl.add_mesh(pv.Sphere())
    cube_axes_actor = pl.show_bounds()
    _add_self_referencing_observer(pl, cube_axes_actor)

    assert pl.renderer.GetViewProps().GetNumberOfItems() > 0
    pl.close()
    assert pl.renderer.GetViewProps().GetNumberOfItems() == 0


def test_background_renderer_resize_after_close():
    # Regression test for #8419: a background renderer can be closed (its `_actors`
    # reset to None) while the parent plotter and its render window are still alive,
    # e.g. when the background image is cleared and the window is later resized. The
    # resize handler must not subscript the now-``None`` ``_actors`` collection.
    pl = pv.Plotter()
    pl.add_background_image(examples.mapfile)
    background_renderer = pl.renderers._background_renderers[pl.renderers.active_index]
    assert background_renderer is not None

    background_renderer.close()

    # The renderer is closed but the plotter/render window remain valid, so `resize`
    # gets past its `parent`/`render_window` guards and would previously raise
    # `TypeError: 'NoneType' object is not subscriptable` on `self._actors['background']`.
    assert background_renderer._actors is None
    assert background_renderer.parent is not None
    assert background_renderer.parent.render_window is not None
    background_renderer.resize()  # must return early via the closed-renderer guard

    pl.close()


@pytest.fixture
def prop_collection():
    vtk_collection = _vtk.vtkPropCollection()
    coll = _PropCollection(vtk_collection)
    yield coll
    del vtk_collection
    del coll._prop_collection


def test_actors_prop_collection():
    pl = pv.Plotter()
    collection = pl.renderer._actors
    assert isinstance(collection, _PropCollection)
    sphere = pv.Sphere()
    pl.add_mesh(sphere, name='sphere')

    # Test items
    items = list(collection.items())
    assert len(items) == 1
    name, actor = items[0]
    assert name == 'sphere'
    assert isinstance(actor, pv.Actor)
    assert actor.mapper.dataset is sphere


def test_prop_collection_append(prop_collection):
    a = pv.Actor(name='a')
    b = pv.Actor(name='b')

    prop_collection.append(a)
    assert prop_collection.keys() == ['a']
    assert prop_collection[0] is a

    prop_collection.append(b)
    assert prop_collection.keys() == ['a', 'b']
    assert prop_collection[1] is b


def test_prop_collection_insert(prop_collection):
    axes = pv.AxesAssembly(name='axes')
    prop_collection.insert(0, axes)
    assert prop_collection.keys() == ['axes']

    # Test negative index
    cube = pv.Actor(name='cube')
    prop_collection.insert(-1, cube)
    assert prop_collection.keys() == ['axes', 'cube']

    # Test large index
    label = pv.Label(name='label')
    prop_collection.insert(42, label)
    assert prop_collection.keys() == ['axes', 'cube', 'label']


def test_prop_collection_delitem(prop_collection):
    prop_collection.append(pv.Actor(name='a'))
    prop_collection.append(pv.Actor(name='b'))
    prop_collection.append(pv.Actor(name='c'))
    prop_collection.append(pv.Actor(name='d'))
    assert prop_collection.keys() == ['a', 'b', 'c', 'd']

    # Test delitem index
    del prop_collection[0]
    assert prop_collection.keys() == ['b', 'c', 'd']

    # Test delitem negative index
    del prop_collection[-1]
    assert prop_collection.keys() == ['b', 'c']

    # Test delitem index out of range
    with pytest.raises(IndexError):
        del prop_collection[2]
    del prop_collection[1]
    assert prop_collection.keys() == ['b']

    # Test delitem name
    del prop_collection['b']
    assert prop_collection.keys() == []

    with pytest.raises(KeyError, match=r'No item found with name \'b\'.'):
        del prop_collection['b']


def test_prop_collection_setitem(prop_collection):
    a = pv.Actor(name='a')
    b = pv.Actor(name='b')
    c = pv.Actor(name='c')
    prop_collection.append(a)
    prop_collection.append(b)
    prop_collection.append(c)
    assert prop_collection.keys() == ['a', 'b', 'c']

    # Test setitem index
    prop_collection[0] = b
    assert prop_collection.keys() == ['b', 'b', 'c']

    # Test setitem negative index
    prop_collection[-1] = a
    assert prop_collection.keys() == ['b', 'b', 'a']

    # Test setitem index error
    with pytest.raises(IndexError, match=r'Index out of range.'):
        prop_collection[-4] = c

    # Test setitem name
    a2 = pv.Actor(name='a2', mapper=pv.DataSetMapper(pv.Sphere()))
    match = "Name of the new actor 'a2' must match the key name 'a'."
    with pytest.raises(ValueError, match=match):
        prop_collection['a'] = a2
    a2.name = 'a'
    prop_collection['a'] = a2
    assert prop_collection.keys() == ['b', 'b', 'a']
    assert prop_collection['a'] is a2


def test_prop_collection_raises(prop_collection):
    # Test invalid types
    match = re.escape(
        "key must be an instance of any type (<class 'int'>, <class 'numpy.integer'>, "
        "<class 'str'>). Got <class 'dict'> instead."
    )
    with pytest.raises(TypeError, match=match):
        del prop_collection[{}]
    with pytest.raises(TypeError, match=match):
        _ = prop_collection[{}]
    with pytest.raises(TypeError, match=match):
        prop_collection[{}] = pv.Actor()


def test_compute_bounds(airplane):
    DEFAULT_BOUNDS = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)

    def assert_default_bounds(plot_):
        assert plot_.bounds == plot_.compute_bounds() == DEFAULT_BOUNDS

    def assert_actor_bounds(plot_, actor_, mesh_):
        assert plot_.bounds == plot_.compute_bounds() == actor_.bounds == mesh_.bounds

    # Test default bounds
    pl = pv.Plotter()
    assert_default_bounds(pl)
    actor = pl.add_mesh(airplane)
    assert_actor_bounds(pl, actor, airplane)

    # Test visibility
    actor.visibility = False
    assert_default_bounds(pl)
    assert pl.compute_bounds(force_visibility=True) == actor.bounds
    actor.visibility = True
    assert_actor_bounds(pl, actor, airplane)

    # Test use bounds
    actor.use_bounds = False
    assert_default_bounds(pl)
    assert pl.compute_bounds(force_use_bounds=True) == actor.bounds
    actor.use_bounds = True
    assert_actor_bounds(pl, actor, airplane)

    # Test ignore actors
    assert pl.compute_bounds(ignore_actors=[actor]) == DEFAULT_BOUNDS
    assert pl.compute_bounds(ignore_actors=[type(actor)]) == DEFAULT_BOUNDS
    assert pl.compute_bounds(ignore_actors=[actor.name]) == DEFAULT_BOUNDS


@pytest.mark.parametrize('aa_type', [None, 1.0, 1, object()])
def test_enable_antialising_raises(aa_type):
    pl = pv.Plotter()
    with pytest.raises(TypeError, match='`aa_type` must be an instance of'):
        pl.renderer.enable_anti_aliasing(aa_type=aa_type)


def test_add_actor_raises():
    pl = pv.Plotter()
    with pytest.raises(ValueError, match="culling 'foo' is not valid"):
        pl.renderer.add_actor(_vtk.vtkActor(), culling='foo')


@pytest.mark.parametrize(
    ('culling', 'expected'),
    [
        ('none', (False, False)),
        (False, (False, False)),
        ('back', (True, False)),
        ('backface', (True, False)),
        ('b', (True, False)),
        (True, (True, False)),
        ('front', (False, True)),
        ('frontface', (False, True)),
        ('f', (False, True)),
        ('NoNe', (False, False)),
    ],
)
def test_add_actor_culling(culling, expected):
    pl = pv.Plotter()
    _, prop = pl.renderer.add_actor(_vtk.vtkActor(), culling=culling)
    assert (bool(prop.GetBackfaceCulling()), bool(prop.GetFrontfaceCulling())) == expected
    pl.close()


def test_add_actor_culling_accepts_property_getter(sphere):
    # `Property.culling` reports 'none' when disabled, so it must round trip
    pl = pv.Plotter()
    actor = pl.add_mesh(sphere)
    assert actor.prop.culling == 'none'
    pl.renderer.add_actor(_vtk.vtkActor(), culling=actor.prop.culling)
    pl.close()


def test_add_bounding_box_culling_none(sphere):
    pl = pv.Plotter()
    pl.add_mesh(sphere)
    pl.add_bounding_box(culling='none')
    pl.close()


@pytest.mark.parametrize('grid', [1.0, 1, object()])
def test_show_bounds_grid_raises(grid):
    pl = pv.Plotter()
    match = f"grid must be an instance of <class 'str'>. Got {type(grid)} instead."
    with pytest.raises(TypeError, match=re.escape(match)):
        pl.renderer.show_bounds(grid=grid)


def test_show_bounds_grid_value_raises():
    pl = pv.Plotter()
    with pytest.raises(ValueError, match="grid 'foo' is not valid"):
        pl.renderer.show_bounds(grid='foo')


@given(padding=st.floats().filter(lambda x: (x > 1.0) | (x < 0)))
def test_show_bounds_padding_raises(padding):
    pl = pv.Plotter()
    with pytest.raises(ValueError, match='padding values must all be'):
        pl.renderer.show_bounds(padding=padding)


@pytest.mark.parametrize('groups', [1, object(), True])
def test_init_renderers_groups_raises(groups):
    match = f'"groups" must be an instance of .*Got {type(groups)} instead.'
    with pytest.raises(TypeError, match=re.escape(match).replace('\\.\\*', '.*')):
        pv.Plotter(groups=groups)


@pytest.mark.parametrize('group', [1, object(), True])
def test_init_renderers_groups_item_raises(group):
    match = f'Each group entry must be an instance of .*Got {type(group)} instead.'
    with pytest.raises(TypeError, match=re.escape(match).replace('\\.\\*', '.*')):
        pv.Plotter(groups=[group])


@given(groups=st.lists(st.integers()).filter(lambda x: len(x) != 2))
def test_init_renderers_groups_item_len_raises(groups):
    match = (
        'Each group entry must have a length equal to any of: 2. '
        f'Got length {len(groups)} instead.'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.Plotter(groups=[groups])


@pytest.mark.parametrize(
    ('shape', 'error', 'match'),
    [
        ((1, 2, 3), ValueError, 'shape has shape (3,) which is not allowed. Shape must be 2.'),
        (2, ValueError, 'shape has shape () which is not allowed. Shape must be 2.'),
        ((0, 2), ValueError, 'shape values must all be greater than or equal to 1.0.'),
        ((1.5, 2), ValueError, 'shape must have integer-like values.'),
        ((True, True), TypeError, 'shape must have real numbers.'),
    ],
)
def test_init_renderers_shape_raises(shape, error, match):
    with pytest.raises(error, match=re.escape(match)):
        pv.Plotter(shape=shape)


def test_init_renderers_shape_integer_like():
    pl = pv.Plotter(shape=(2.0, 1.0))
    assert pl.renderers.shape == (2, 1)
    assert all(isinstance(n, int) for n in pl.renderers.shape)


@pytest.mark.parametrize(
    ('kwargs', 'error', 'match'),
    [
        (
            {'row_weights': [1, 2, 3]},
            ValueError,
            'row_weights must have a length equal to any of: 2. Got length 3 instead.',
        ),
        (
            {'col_weights': [1]},
            ValueError,
            'col_weights must have a length equal to any of: 3. Got length 1 instead.',
        ),
        ({'row_weights': [True, False]}, TypeError, 'row_weights must have real numbers.'),
    ],
)
def test_init_renderers_weights_raises(kwargs, error, match):
    with pytest.raises(error, match=re.escape(match)):
        pv.Plotter(shape=(2, 3), **kwargs)


def test_init_renderers_weights_are_flattened():
    pl = pv.Plotter(shape=(2, 1), row_weights=[[1], [3]], col_weights=2)
    assert pl.renderers[0].viewport == (0.0, 0.75, 1.0, 1.0)


@pytest.mark.parametrize(('shape', 'n_renderers'), [('3|1', 4), ('4/2', 6), ('1|1', 2)])
def test_init_renderers_shape_descriptor(shape, n_renderers):
    pl = pv.Plotter(shape=shape)
    assert len(pl.renderers) == n_renderers
    assert pl.renderers.shape == (n_renderers,)


@pytest.mark.parametrize('shape', ['abc', '1|2|3', '1|2/3', '3|', '', ' 3|1'])
def test_init_renderers_shape_descriptor_raises(shape):
    match = (
        '"shape" string descriptor must be two integers separated by "|" or "/", '
        f'for example "3|1" or "4/2". Got {shape!r}.'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.Plotter(shape=shape)


@pytest.mark.parametrize('shape', ['0|2', '3|0', '0/2'])
def test_init_renderers_shape_descriptor_positive_raises(shape):
    match = f'"shape" must contain only positive integers. Got {shape!r}.'
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.Plotter(shape=shape)


def test_renderer_width_height():
    pl = pv.Plotter(window_size=(400, 300))
    assert pl.renderer.width == pytest.approx(400)
    assert pl.renderer.height == pytest.approx(300)


def test_renderer_raises_once_closed():
    pl = pv.Plotter()
    renderer = pl.renderer
    renderer.deep_clean()
    with pytest.raises(RuntimeError, match='no longer has a camera'):
        _ = renderer.camera
    with pytest.raises(RuntimeError, match='no longer has a plotter'):
        _ = renderer.width


def test_remove_actor_none():
    pl = pv.Plotter()
    assert pl.renderer.remove_actor(None) is False


def test_add_actor_culling_prop_without_property():
    pl = pv.Plotter()
    _, prop = pl.renderer.add_actor(_vtk.vtkLegendScaleActor(), culling='back')
    assert prop is None


def test_set_active_renderer_requires_column():
    pl = pv.Plotter(shape=(2, 2))
    with pytest.raises(TypeError, match='"index_column" is required'):
        pl.renderers.set_active_renderer(0)


def test_shadow_renderer_raises_once_released():
    pl = pv.Plotter()
    renderers = pl.renderers
    renderers.__del__()  # releases the shadow renderer, as garbage collection would
    with pytest.raises(RuntimeError, match='no longer have a shadow renderer'):
        _ = renderers.shadow_renderer


@pytest.mark.parametrize('image_path', [examples.mapfile, examples.logofile])
@pytest.mark.parametrize('scale', [0.5, 1.0, 2.0])
def test_background_image_height_scales_with_window(image_path, scale):
    pl = pv.Plotter(window_size=(400, 400))
    pl.add_background_image(image_path, scale=scale)
    background_renderer = pl.renderers._background_renderers[pl.renderers.active_index]

    for window_size in [(400, 400), (800, 200), (200, 800)]:
        pl.window_size = list(window_size)
        background_renderer.resize()

        image_data = background_renderer.actors['background'].GetInput()
        image_height = image_data.dimensions[1] * image_data.spacing[1]
        # `parallel_scale` is half the world-space height of the viewport
        viewport_height = 2 * background_renderer.camera.parallel_scale
        assert image_height / viewport_height == pytest.approx(scale)

    pl.close()


def test_show_bounds_bounds_raises():
    pl = pv.Plotter()
    match = 'bounds has shape (4,) which is not allowed. Shape must be 6.'
    with pytest.raises(ValueError, match=re.escape(match)):
        pl.show_bounds(bounds=[0, 1, 0, 1])
