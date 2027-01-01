from __future__ import annotations

import re
from typing import TYPE_CHECKING
import warnings

import numpy as np
import pytest
import trimesh

import pyvista as pv
from pyvista import _vtk
from pyvista.core import filters
from pyvista.core._vtk_utilities import _SUPPORTS_FIXED_SIZE_STORAGE
from pyvista.core.errors import AmbiguousDataError
from pyvista.core.errors import MissingDataError
from pyvista.core.utilities import reader as reader_module
from pyvista.core.utilities.arrays import _default_active_scalars_info
from pyvista.core.utilities.arrays import set_default_active_scalars
from pyvista.core.utilities.points import make_tri_mesh
from pyvista.examples import cells
from tests.core.test_dataobject_filters import grid_with_invalid_arrays  # noqa: F401
from tests.core.test_dataobject_filters import sphere_with_invalid_arrays  # noqa: F401
from tests.vtk_backend_divergence import INT32_CELL_STORAGE

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


def test_wrap_none():
    # check against the "None" edge case
    assert pv.wrap(None) is None


def test_wrap_pyvista_ndarray(sphere):
    pd = pv.wrap(sphere.points)
    assert isinstance(pd, pv.PolyData)


@pytest.mark.parametrize('points', [[[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], (1, 2, 3)])
def test_wrap_sequence(points):
    """Wrap a sequence of points as PolyData."""
    mesh = pv.wrap(points)
    assert isinstance(mesh, pv.PolyData)
    assert np.array_equal(mesh.points, np.atleast_2d(points))


@pytest.mark.parametrize(
    ('points', 'error', 'match'),
    [
        ([[0.0, 0.0], [1.0, 1.0]], ValueError, 'Sequence of points has shape (2, 2)'),
        (['a', 'b', 'c'], TypeError, 'Sequence of points must have real numbers'),
    ],
)
def test_wrap_sequence_raises(points, error, match):
    """Reject a sequence that is not points."""
    with pytest.raises(error, match=re.escape(match)):
        pv.wrap(points)


def test_wrap_raises():
    with pytest.raises(
        NotImplementedError,
        match=r'NumPy array could not be wrapped.',
    ):
        pv.wrap(np.zeros((42, 42, 42, 42)))


@pytest.fixture
def meshio_grid_with_invalid_arrays(grid_with_invalid_arrays):  # noqa: F811
    grid = grid_with_invalid_arrays
    assert len(grid['foo']) == 10
    # Meshio does internal checks so we can't convert directly:
    match = 'len(points) = 99, but len(point_data["foo"]) = 10'
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.to_meshio(grid)
    # Clear data and add it back after init
    point_data = grid.point_data.items()
    grid.clear_data()
    meshio_grid = pv.to_meshio(grid)
    meshio_grid.point_data.update(point_data)
    assert len(meshio_grid.point_data['foo']) == 10
    return meshio_grid


@pytest.fixture
def trimesh_mesh_with_invalid_arrays(sphere_with_invalid_arrays):  # noqa: F811
    poly = sphere_with_invalid_arrays
    assert len(poly['foo']) == 10
    # Trimesh doesn't do internal checks so we can convert without error
    trimesh_poly = pv.to_trimesh(poly)
    assert len(trimesh_poly.vertex_attributes['foo']) == 10
    return trimesh_poly


def test_wrap_invalid_vtk_mesh_warns(sphere_with_invalid_arrays):  # noqa: F811
    vtk_poly = _vtk.vtkPolyData()
    vtk_poly.ShallowCopy(sphere_with_invalid_arrays)
    with pytest.warns(pv.InvalidMeshWarning, match='Invalid array'):
        pv.wrap(vtk_poly)


@pytest.fixture
def vtk_poly_with_invalid_arrays(sphere_with_invalid_arrays):  # noqa: F811
    # sphere_with_invalid_arrays is a pv.PolyData, we need a vtkPolyData
    # to validate pv.wrap()'s validation behavior.
    vtk_poly = _vtk.vtkPolyData()
    vtk_poly.ShallowCopy(sphere_with_invalid_arrays)
    return vtk_poly


def test_wrap_validate_false_suppresses_warning(vtk_poly_with_invalid_arrays):
    with warnings.catch_warnings():
        warnings.simplefilter('error', pv.InvalidMeshWarning)
        pv.wrap(vtk_poly_with_invalid_arrays, validate=False)


def test_wrap_validate_true_still_warns(vtk_poly_with_invalid_arrays):
    with pytest.warns(pv.InvalidMeshWarning, match='Invalid array'):
        pv.wrap(vtk_poly_with_invalid_arrays, validate=True)


def test_wrap_honors_global_config(vtk_poly_with_invalid_arrays, monkeypatch):
    # validate=None (default) defers to pv.global_config.validate_on_wrap.
    assert pv.global_config.validate_on_wrap is True
    monkeypatch.setattr(pv.global_config, 'validate_on_wrap', False)
    with warnings.catch_warnings():
        warnings.simplefilter('error', pv.InvalidMeshWarning)
        pv.wrap(vtk_poly_with_invalid_arrays)
    monkeypatch.setattr(pv.global_config, 'validate_on_wrap', True)
    with pytest.warns(pv.InvalidMeshWarning, match='Invalid array'):
        pv.wrap(vtk_poly_with_invalid_arrays)


@pytest.mark.parametrize(
    ('vtk_composite_cls', 'set_block'),
    [
        (_vtk.vtkMultiBlockDataSet, _vtk.vtkMultiBlockDataSet.SetBlock),
        (_vtk.vtkPartitionedDataSet, _vtk.vtkPartitionedDataSet.SetPartition),
    ],
)
def test_wrap_composite_valid_data_does_not_warn(sphere, vtk_composite_cls, set_block):
    # No explicit warnings.catch_warnings needed: the project's pytest config
    # already turns any unexpected warning into a test failure.
    vtk_poly = _vtk.vtkPolyData()
    vtk_poly.ShallowCopy(sphere)
    vtk_composite = vtk_composite_cls()
    set_block(vtk_composite, 0, vtk_poly)
    pv.wrap(vtk_composite)


def test_wrap_nested_multiblock_valid_data_does_not_warn(sphere):
    vtk_poly = _vtk.vtkPolyData()
    vtk_poly.ShallowCopy(sphere)
    nested = _vtk.vtkMultiBlockDataSet()
    nested.SetBlock(0, vtk_poly)
    outer = _vtk.vtkMultiBlockDataSet()
    outer.SetBlock(0, nested)
    pv.wrap(outer)


@pytest.mark.parametrize(
    ('vtk_composite_cls', 'set_block'),
    [
        (_vtk.vtkMultiBlockDataSet, _vtk.vtkMultiBlockDataSet.SetBlock),
        (_vtk.vtkPartitionedDataSet, _vtk.vtkPartitionedDataSet.SetPartition),
    ],
)
def test_wrap_composite_with_invalid_dataset_warns(
    vtk_poly_with_invalid_arrays,
    vtk_composite_cls,
    set_block,
):
    # The invalid DataSet is a block directly inside the composite.
    vtk_composite = vtk_composite_cls()
    set_block(vtk_composite, 0, vtk_poly_with_invalid_arrays)
    with pytest.warns(pv.InvalidMeshWarning, match='Invalid array'):
        pv.wrap(vtk_composite)


def test_wrap_nested_multiblock_with_invalid_dataset_warns(vtk_poly_with_invalid_arrays):
    # The invalid DataSet is inside a nested MultiBlock (PartitionedDataSet can't nest).
    nested = _vtk.vtkMultiBlockDataSet()
    nested.SetBlock(0, vtk_poly_with_invalid_arrays)
    outer = _vtk.vtkMultiBlockDataSet()
    outer.SetBlock(0, nested)
    with pytest.warns(pv.InvalidMeshWarning, match='Invalid array'):
        pv.wrap(outer)


def test_wrap_auto_names_unnamed_arrays():
    # The pre-optimization wrap() path validated via keys(), which has the
    # side effect of renaming unnamed arrays to ``Unnamed_<i>``. Filters
    # like ``contour`` rely on that rename to remap filter output back to
    # the caller's requested scalar name. The fast path must preserve it.
    sphere = pv.Sphere()
    sphere.clear_data()
    vtk_poly = _vtk.vtkPolyData()
    vtk_poly.ShallowCopy(sphere)
    arr = _vtk.vtkFloatArray()
    arr.SetNumberOfTuples(vtk_poly.GetNumberOfPoints())
    vtk_poly.GetPointData().AddArray(arr)
    assert not arr.GetName()
    pv.wrap(vtk_poly)
    assert arr.GetName() == 'Unnamed_0'


def test_global_config_to_dict():
    assert pv.global_config.to_dict() == {
        'points_dtype': None,
        'show_vtk_api': False,
        'validate_on_wrap': True,
    }


def test_global_config_repr():
    text = repr(pv.global_config)
    assert text.startswith('PyVista Config')
    assert 'validate_on_wrap' in text
    assert 'True' in text


def test_global_config_from_dict_round_trip(monkeypatch):
    monkeypatch.setattr(pv.global_config, 'validate_on_wrap', False)
    snapshot = pv.global_config.to_dict()
    restored = type(pv.global_config).from_dict(snapshot)
    assert restored.validate_on_wrap is False
    assert restored == pv.global_config


def test_global_config_item_access(monkeypatch):
    monkeypatch.setattr(pv.global_config, 'validate_on_wrap', False)
    assert pv.global_config['validate_on_wrap'] is False
    pv.global_config['validate_on_wrap'] = True
    assert pv.global_config.validate_on_wrap is True


@pytest.mark.parametrize('value', [1, 'True', None, 0])
def test_global_config_validate_on_wrap_rejects_non_bool(value, monkeypatch):
    # Constrain the parameter space — silent ``bool(value)`` coercion would
    # let typos like ``validate_on_wrap = 'false'`` (truthy) silently misbehave.
    monkeypatch.setattr(pv.global_config, 'validate_on_wrap', True)
    match = f"validate_on_wrap must be an instance of <class 'bool'>. Got {type(value)} instead."
    with pytest.raises(TypeError, match=re.escape(match)):
        pv.global_config.validate_on_wrap = value


@pytest.mark.parametrize('value', [1, 'True', None, 0])
def test_global_config_show_vtk_api_rejects_non_bool(value, monkeypatch):
    monkeypatch.setattr(pv.global_config, 'show_vtk_api', False)
    match = f"show_vtk_api must be an instance of <class 'bool'>. Got {type(value)} instead."
    with pytest.raises(TypeError, match=re.escape(match)):
        pv.global_config.show_vtk_api = value


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        (None, None),
        ('preserve', 'preserve'),
        ('float32', 'float32'),
        ('float64', 'float64'),
        ('single', 'float32'),
        ('double', 'float64'),
        (np.float32, 'float32'),
        (np.float64, 'float64'),
        (float, 'float64'),
        (np.dtype('f4'), 'float32'),
    ],
)
def test_global_config_points_dtype_normalizes(value, expected, monkeypatch):
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'preserve')
    pv.global_config.points_dtype = value
    assert pv.global_config.points_dtype == expected


@pytest.mark.parametrize('value', ['float16', int, np.int32])
def test_global_config_points_dtype_rejects_other_dtypes(value, monkeypatch):
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'preserve')
    with pytest.raises(ValueError, match="must be None, 'preserve', 'float32', or 'float64'"):
        pv.global_config.points_dtype = value
    assert pv.global_config.points_dtype == 'preserve'


@pytest.mark.parametrize('value', ['nope', 3, object()])
def test_global_config_points_dtype_rejects_non_dtypes(value, monkeypatch):
    # ``np.dtype(None)`` is float64, so a non-dtype must not slip through as one
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'preserve')
    with pytest.raises(TypeError, match="must be None, 'preserve', 'float32', or 'float64'"):
        pv.global_config.points_dtype = value
    assert pv.global_config.points_dtype == 'preserve'


@pytest.mark.parametrize('input_dtype', [np.float32, np.float64])
def test_points_dtype_preserve_keeps_filter_input_dtype(input_dtype, monkeypatch):
    # https://github.com/pyvista/pyvista/issues/8166
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'preserve')
    mesh = pv.Sphere()
    mesh.points = mesh.points.astype(input_dtype)

    with warnings.catch_warnings():
        # a widening cast warns; this test is about the dtype it produces
        warnings.simplefilter('ignore', pv.PrecisionWarning)
        assert mesh.shrink().points.dtype == input_dtype  # no SetOutputPointsPrecision
        assert mesh.decimate(0.5).points.dtype == input_dtype
        assert mesh.triangulate().points.dtype == input_dtype
        assert mesh.clip().points.dtype == input_dtype


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_points_dtype_applies_to_filters_and_sources(dtype, monkeypatch):
    monkeypatch.setattr(pv.global_config, 'points_dtype', dtype)
    expected = np.dtype(dtype)

    assert pv.Sphere().points.dtype == expected  # source with output precision support
    assert pv.ImageData(dimensions=(2, 2, 2)).points.dtype == expected  # generated points

    # Sources and filters without output precision support are cast to match
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', pv.PrecisionWarning)
        assert pv.Arrow().points.dtype == expected
        assert pv.Sphere().shrink().points.dtype == expected


@pytest.mark.parametrize('grid', [pv.ImageData(dimensions=(3, 3, 3)), pv.RectilinearGrid()])
def test_points_dtype_preserve_ignores_generated_points(grid, monkeypatch, mocker):
    # Reading `.points` on these materializes the lazy structured array VTK 9.4+
    # returns, so 'preserve' must not touch it just to learn a dtype
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'preserve')
    spy = mocker.patch.object(type(grid), 'points', new_callable=mocker.PropertyMock)

    spy.assert_not_called()
    assert filters._points_dtype(grid) is None
    spy.assert_not_called()


def test_points_dtype_preserve_leaves_image_filters_to_vtk(monkeypatch):
    # These dtypes are VTK's own, unchanged by the setting; the test guards them
    # against a VTK release moving them, not the enforcement path.
    # ImageData generates its points from its always-double origin and spacing, so
    # treating that as a request would double the output of every image pipeline
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'preserve')
    image = pv.ImageData(dimensions=(5, 5, 5))
    image['d'] = np.arange(image.n_points, dtype=float)

    assert image.points.dtype == np.float64
    assert image.contour().points.dtype == np.float32
    # ... but casting the coordinates themselves must keep them (#7931)
    assert image.cast_to_unstructured_grid().points.dtype == np.float64


def test_points_dtype_preserve_takes_the_grid_intermediate_dtype(monkeypatch):
    # `voxelize` builds an ImageData on the way and takes the dtype from it rather than
    # from the input, so 'preserve' does not reach it. VTK decides this either way, so
    # this guards the documented exclusion rather than the enforcement.
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'preserve')
    mesh = pv.Sphere().points_to_double()
    assert mesh.points.dtype == np.float64
    assert mesh.voxelize(spacing=0.1).points.dtype == np.float32


def test_points_dtype_preserve_ignores_integer_points(monkeypatch):
    # Points can be stored as integers, and a filter's interpolated output would be
    # truncated onto them if 'preserve' took that dtype as the target
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'preserve')
    mesh = pv.PolyData(
        [[0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 1, 1]],
        lines=[[2, 0, 1], [2, 2, 3]],
        force_float=False,
    )

    assert mesh.points.dtype == np.int64
    assert filters._points_dtype(mesh) is None

    # ... so the filter's output is whatever it would be with the setting off
    monkeypatch.setattr(pv.global_config, 'points_dtype', None)
    untouched = mesh.ruled_surface(resolution=(21, 21)).points.dtype
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'preserve')
    assert mesh.ruled_surface(resolution=(21, 21)).points.dtype == untouched


def test_points_dtype_preserve_ignores_a_mesh_without_points(monkeypatch):
    # `DataSet.points` installs an empty float64 array when there is no `vtkPoints`,
    # so reading it would both report a dtype nobody chose and modify the input
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'preserve')
    empty = pv.PolyData()

    assert filters._points_dtype(empty) is None
    assert empty.GetPoints() is None

    # Accumulating into an empty mesh is a common idiom. Were the empty mesh's phantom
    # float64 taken as the target, the float32 input would be cast up, and say so.
    with warnings.catch_warnings():
        warnings.simplefilter('error', pv.PrecisionWarning)
        assert (pv.PolyData() + pv.Sphere()).points.dtype == np.float32
        assert pv.PolyData().merge(pv.Sphere()).points.dtype == np.float32


def test_points_dtype_float64_does_not_warn_for_integer_points(monkeypatch):
    # Widening integers to float64 is exact, so there is no precision to report losing
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'float64')
    mesh = pv.PolyData(
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.int32),
        faces=[3, 0, 1, 2],
        force_float=False,
    )

    with warnings.catch_warnings():
        warnings.simplefilter('error', pv.PrecisionWarning)
        out = mesh.triangulate()
    assert out.points.dtype == np.float64


@pytest.mark.parametrize(
    'filter_name', ['outline_corners', 'extrude_rotate', 'reconstruct_surface', 'convex_hull']
)
@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_points_dtype_applies_to_filters_wrapping_their_own_output(
    filter_name, dtype, monkeypatch
):
    # These wrap the algorithm output themselves rather than going through
    # `_get_output`, which is where the setting is enforced. Each starts from the dtype
    # the filter is not being asked for, so the setting has to do the work. The three
    # that generate single precision anyway cannot be distinguished from VTK for
    # ``'float32'``; those cases guard against a regression rather than prove the cast.
    monkeypatch.setattr(pv.global_config, 'points_dtype', dtype)
    mesh = pv.Line().compute_arc_length() if filter_name == 'extrude_rotate' else pv.Sphere()
    # The sources above already follow the setting, so force the other dtype in
    mesh = mesh.points_to_double() if dtype == 'float32' else mesh.points_to_single()
    kwargs = {'resolution': 4, 'capping': False} if filter_name == 'extrude_rotate' else {}

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', pv.PrecisionWarning)
        out = getattr(mesh, filter_name)(**kwargs)
    assert out.points.dtype == np.dtype(dtype)


def test_points_dtype_float64_names_the_algorithm(monkeypatch):
    # Casting up fixes the dtype but not the values, so say which algorithm did it
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'float64')
    mesh = pv.Sphere()
    mesh.points = mesh.points.astype(np.float32)  # a source would follow the setting

    match = 'vtkShrinkFilter generated float32 points'
    with pytest.warns(pv.PrecisionWarning, match=match):
        filters._enforce_points_dtype(mesh, np.dtype(np.float64), algorithm=_vtk.vtkShrinkFilter())


def test_points_dtype_float64_silent_when_vtk_delivers(monkeypatch):
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'float64')
    with warnings.catch_warnings():
        warnings.simplefilter('error', pv.PrecisionWarning)
        assert pv.Sphere().points.dtype == np.float64
        assert cells.Hexahedron().triangulate().points.dtype == np.float64


@pytest.mark.parametrize('setting', ['preserve', 'float64'])
def test_points_dtype_warns_on_every_widening_cast(setting, monkeypatch):
    # Widening fabricates precision the algorithm discarded, whichever setting asked.
    # Driven directly: which filters degrade is VTK's business and varies by backend.
    monkeypatch.setattr(pv.global_config, 'points_dtype', setting)
    mesh = pv.Sphere()
    mesh.points = mesh.points.astype(np.float32)  # a source would follow the setting
    assert mesh.points.dtype == np.float32

    with pytest.warns(pv.PrecisionWarning, match='vtkSphereSource'):
        filters._enforce_points_dtype(mesh, np.dtype(np.float64), algorithm=_vtk.vtkSphereSource())
    assert mesh.points.dtype == np.float64


def test_points_dtype_does_not_warn_on_narrowing(monkeypatch):
    # Discarding digits below the input's own representation error loses nothing
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'float32')
    with warnings.catch_warnings():
        warnings.simplefilter('error', pv.PrecisionWarning)
        assert cells.Hexahedron().shrink().points.dtype == np.float32
        assert pv.Sphere().cell_centers().points.dtype == np.float32


def test_points_dtype_none_never_intervenes(monkeypatch):
    # The default is the status quo: no checks, no casts, no warnings. Which dtype VTK
    # then produces is VTK's business and varies by backend, so assert only that
    # PyVista leaves it alone.
    monkeypatch.setattr(pv.global_config, 'points_dtype', None)
    mesh = cells.Hexahedron()

    assert filters._points_dtype(mesh) is None
    assert filters._points_dtype() is None
    with warnings.catch_warnings():
        warnings.simplefilter('error', pv.PrecisionWarning)
        mesh.shrink()
        pv.Sphere().cell_centers()
        pv.Arrow()


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_points_dtype_leaves_user_arrays_alone(dtype, monkeypatch):
    # The setting governs what PyVista generates, not what the caller hands it
    monkeypatch.setattr(pv.global_config, 'points_dtype', dtype)
    other = np.float64 if dtype == 'float32' else np.float32

    mesh = pv.PolyData(np.zeros((3, 3), dtype=other))
    assert mesh.points.dtype == other

    mesh = pv.Sphere()
    mesh.points = np.zeros((mesh.n_points, 3), dtype=other)
    assert mesh.points.dtype == other

    # ... but the geometry factories are sources, and do follow the setting
    assert pv.Triangle(np.eye(3, dtype=other)).points.dtype == np.dtype(dtype)


def test_points_dtype_applies_to_multiblock(monkeypatch):
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'float64')
    multi = pv.MultiBlock([pv.Sphere(), pv.Cube()])
    assert all(block.points.dtype == np.float64 for block in multi.clip())


def test_points_dtype_preserve_pairs_multiblock_blocks(monkeypatch):
    # A block keeps its own dtype, the same as it would outside the composite
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'preserve')
    double, single = pv.Sphere().points_to_double(), pv.Sphere()

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', pv.PrecisionWarning)
        assert double.clip_box().points.dtype == np.float64
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', pv.PrecisionWarning)
        blocks = pv.MultiBlock([double, single]).clip_box()
        nested = pv.MultiBlock([pv.MultiBlock([double]), single]).clip_box()
    assert [block.points.dtype for block in blocks] == [np.float64, np.float32]
    assert [b.points.dtype for b in nested.recursive_iterator()] == [np.float64, np.float32]


def test_points_dtype_preserve_casts_both_directions(monkeypatch):
    # vtkCellCenters computes in double whatever it is given; 'preserve' brings that
    # back to the input's dtype rather than letting the dtype change
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'preserve')
    mesh = pv.Sphere()

    assert mesh.points.dtype == np.float32
    assert mesh.cell_centers().points.dtype == np.float32
    assert mesh.points_to_double().cell_centers().points.dtype == np.float64


def test_points_dtype_restores_an_explicitly_configured_source(monkeypatch):
    # A temporary global must not outlive itself on a source the caller configured
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'preserve')
    source = pv.CubeSource(points_dtype='float64')
    assert source.output.points.dtype == np.float64

    pv.global_config.points_dtype = 'float32'
    assert source.output.points.dtype == np.float32

    pv.global_config.points_dtype = 'preserve'
    assert source.points_dtype == 'float64'
    assert source.output.points.dtype == np.float64


def test_points_dtype_float64_does_not_warn_for_an_internal_template(monkeypatch):
    # `glyph` builds its own arrow, which is scaled and copied onto the user's points;
    # the template's precision is not something the caller can act on
    monkeypatch.setattr(pv.global_config, 'points_dtype', 'float64')
    mesh = pv.Sphere().points_to_double()
    mesh['vectors'] = np.ones((mesh.n_points, 3))

    with warnings.catch_warnings():
        warnings.simplefilter('error', pv.PrecisionWarning)
        glyphed = mesh.glyph(orient='vectors', scale=False)
    assert glyphed.points.dtype == np.float64


def test_reader_forwards_validate_kwarg(mocker: MockerFixture):
    # BaseReader.read(validate=...) must forward the kwarg through to wrap().
    spy = mocker.spy(reader_module, 'wrap')
    reader = pv.get_reader(pv.examples.hexbeamfile)

    reader.read(validate=False)
    _, kwargs = spy.call_args
    assert kwargs.get('validate') is False

    spy.reset_mock()
    reader.read(validate=True)
    _, kwargs = spy.call_args
    assert kwargs.get('validate') is True


def test_wrap_fast_path_skips_validate_mesh(sphere, mocker: MockerFixture):
    # When the cheap array-length check passes, ``wrap`` must not call
    # ``validate_mesh`` — that's the whole point of the fast path. See #8473.
    vtk_poly = _vtk.vtkPolyData()
    vtk_poly.ShallowCopy(sphere)
    spy = mocker.spy(pv.PolyData, 'validate_mesh')
    pv.wrap(vtk_poly)
    assert spy.call_count == 0


def test_wrap_invalid_trimesh_raises(trimesh_mesh_with_invalid_arrays):
    with pytest.raises(ValueError, match='Invalid array'):
        pv.wrap(trimesh_mesh_with_invalid_arrays)


def test_wrap_invalid_meshio_raises(meshio_grid_with_invalid_arrays):
    with pytest.raises(ValueError, match='Invalid array'):
        pv.wrap(meshio_grid_with_invalid_arrays)


def test_wrap_vtk_not_supported_raises(mocker: MockerFixture):
    m = mocker.patch.object(pv, '_wrappers')
    m.__getitem__.side_effect = KeyError
    m2 = mocker.MagicMock()
    m2.GetClassName.return_value = (f := 'foo')

    with pytest.raises(
        TypeError,
        match=re.escape(f'VTK data type ({f}) is not currently supported by pyvista.'),
    ):
        pv.wrap(m2)


def test_wrap_raises_unable():
    with pytest.raises(
        NotImplementedError, match=re.escape("Unable to wrap (<class 'int'>) into a pyvista type.")
    ):
        pv.wrap(1)


# NOTE: It's not necessary to test all data types here, several of the
# most used ones.  We're just checking that we can wrap VTK data types.
@pytest.mark.parametrize(
    'dtypes',
    [
        (np.float64, _vtk.vtkDoubleArray),
        (np.float32, _vtk.vtkFloatArray),
        # Pair with ``np.longlong``, not ``np.int64``: since VTK 9.7 the numpy-to-VTK
        # mapping follows the underlying C type, so ``vtkTypeInt64Array`` (C ``long
        # long``) corresponds to ``np.longlong`` on every platform, whereas ``np.int64``
        # is C ``long`` on LP64 and maps to ``vtkLongArray`` there.
        (np.longlong, _vtk.vtkTypeInt64Array),
        (np.int32, _vtk.vtkTypeInt32Array),
        (np.int8, _vtk.vtkSignedCharArray),
        (np.uint8, _vtk.vtkUnsignedCharArray),
    ],
)
def test_wrap_pyvista_ndarray_vtk(dtypes):
    np_dtype, vtk_class = dtypes
    np_array = np.array([[0, 10, 20], [-10, -200, 0], [0.5, 0.667, 0]]).astype(np_dtype)

    vtk_array = vtk_class()
    vtk_array.SetNumberOfComponents(3)
    vtk_array.SetNumberOfValues(9)
    for i in range(9):
        vtk_array.SetValue(i, np_array.flat[i])

    wrapped = pv.wrap(vtk_array)
    assert np.allclose(wrapped, np_array)
    assert wrapped.dtype == np_array.dtype


def test_wrap_trimesh():
    points = [[0, 0, 0], [0, 0, 1], [0, 1, 0]]
    faces = [[0, 1, 2]]
    tmesh = trimesh.Trimesh(points, faces=faces, process=False)
    mesh = pv.wrap(tmesh)
    assert isinstance(mesh, pv.PolyData)

    assert np.allclose(tmesh.vertices, mesh.points)
    assert np.allclose(tmesh.faces, mesh.faces[1:])

    assert mesh.active_texture_coordinates is None

    uvs = [[0, 0], [0, 1], [1, 0]]
    tmesh.visual = trimesh.visual.TextureVisuals(uv=uvs)
    mesh_with_uv = pv.wrap(tmesh)

    assert mesh_with_uv.active_texture_coordinates is not None
    assert np.allclose(mesh_with_uv.active_texture_coordinates, uvs)


def test_wrap_meshio(hexbeam):
    meshio_grid = pv.to_meshio(hexbeam)
    assert pv.is_meshio_mesh(meshio_grid)
    grid = pv.wrap(meshio_grid)
    assert isinstance(grid, pv.UnstructuredGrid)
    assert set(grid.array_names) == set(hexbeam.array_names)
    assert grid.n_points == hexbeam.n_points
    assert grid.n_cells == hexbeam.n_cells


def test_to_trimesh_triangulate():
    match = (
        'Mesh must be all triangles to convert to Trimesh object.\n'
        'Use `triangulate=True` to automatically convert to a triangle surface mesh.'
    )

    uniform = pv.Wavelet()
    assert isinstance(uniform, pv.ImageData)
    with pytest.raises(pv.NotAllTrianglesError, match=match):
        pv.to_trimesh(uniform)
    out = pv.to_trimesh(uniform, triangulate=True)
    assert isinstance(out, trimesh.Trimesh)

    quad_poly = cells.Quadrilateral().extract_surface(algorithm=None)
    assert isinstance(quad_poly, pv.PolyData)
    with pytest.raises(pv.NotAllTrianglesError, match=match):
        pv.to_trimesh(quad_poly)
    out = pv.to_trimesh(quad_poly, triangulate=True)
    assert isinstance(out, trimesh.Trimesh)

    grid_tetra = cells.Tetrahedron()
    assert isinstance(grid_tetra, pv.UnstructuredGrid)
    with pytest.raises(pv.NotAllTrianglesError, match=match):
        pv.to_trimesh(grid_tetra)
    out = pv.to_trimesh(grid_tetra, triangulate=True)
    assert isinstance(out, trimesh.Trimesh)

    poly_tetra = grid_tetra.extract_surface(algorithm=None)
    assert isinstance(poly_tetra, pv.PolyData)
    out = pv.to_trimesh(poly_tetra)
    assert isinstance(out, trimesh.Trimesh)

    grid_tri = cells.Triangle()
    assert isinstance(grid_tri, pv.UnstructuredGrid)
    pv.to_trimesh(grid_tri)
    assert isinstance(out, trimesh.Trimesh)

    poly_tri = grid_tri.extract_surface(algorithm=None)
    assert isinstance(poly_tri, pv.PolyData)
    pv.to_trimesh(poly_tri)
    assert isinstance(out, trimesh.Trimesh)


def test_to_trimesh_raises(sphere):
    match = "pass_data must be one of: \n\t[True, False, 'point', 'cell', 'field']"
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.to_trimesh(sphere, pass_data='foo')

    tmesh = pv.to_trimesh(sphere)
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.from_trimesh(tmesh, pass_data=dict)

    match = (
        "mesh must be an instance of <class 'pyvista.core.dataset.DataSet'>. "
        "Got <class 'trimesh.base.Trimesh'> instead."
    )
    with pytest.raises(TypeError, match=re.escape(match)):
        pv.to_trimesh(tmesh)

    match = (
        "mesh must be an instance of <class 'trimesh.base.Trimesh'>. "
        "Got <class 'pyvista.core.pointset.PolyData'> instead."
    )
    with pytest.raises(TypeError, match=re.escape(match)):
        pv.from_trimesh(sphere)


def test_to_from_trimesh_empty_mesh():
    mesh = pv.ImageData()
    tmesh = pv.to_trimesh(mesh)
    assert isinstance(tmesh, trimesh.Trimesh)

    pvmesh = pv.from_trimesh(tmesh)
    assert isinstance(pvmesh, pv.PolyData)


@pytest.mark.skip_vtk_backend('cvista', reason=INT32_CELL_STORAGE)
def test_to_from_trimesh_points_faces(ant):
    # Zero-copy sharing requires int64 connectivity, which a reader is free not
    # to produce, so build it rather than inheriting it from the example file.
    ant = pv.PolyData(ant.points, faces=ant.faces.astype(np.int64))
    ant.points_to_double()
    tmesh = pv.to_trimesh(ant)
    assert np.shares_memory(tmesh.vertices, ant.points)
    assert np.shares_memory(tmesh.faces, ant.regular_faces)

    pvmesh = pv.from_trimesh(tmesh)
    assert np.shares_memory(pvmesh.points, ant.points)
    assert np.shares_memory(pvmesh.regular_faces, ant.regular_faces)


def test_to_from_trimesh_texture_coordinates(ant):
    texture_coordinates_name = 'uv coordinates'
    texture_coordinates_array = np.random.default_rng().random((ant.n_points, 2))
    ant.point_data[texture_coordinates_name] = texture_coordinates_array
    ant.point_data.active_texture_coordinates_name = texture_coordinates_name

    tmesh = pv.to_trimesh(ant, pass_data=False)
    assert not isinstance(tmesh.visual, trimesh.visual.TextureVisuals)

    tmesh = pv.to_trimesh(ant, pass_data='cell')
    assert not isinstance(tmesh.visual, trimesh.visual.TextureVisuals)

    tmesh = pv.to_trimesh(ant)

    actual_array = tmesh.visual.uv
    assert np.allclose(actual_array, texture_coordinates_array)
    assert np.shares_memory(actual_array, texture_coordinates_array)
    assert texture_coordinates_name not in tmesh.vertex_attributes

    # Test we have the same array round-trip
    pvmesh = pv.from_trimesh(tmesh)
    actual_array = pvmesh.active_texture_coordinates
    assert np.allclose(actual_array, texture_coordinates_array)
    assert np.shares_memory(actual_array, texture_coordinates_array)
    assert 'uv' not in pvmesh.point_data

    pvmesh = pv.from_trimesh(tmesh, pass_data=False)
    assert pvmesh.active_texture_coordinates is None

    pvmesh = pv.from_trimesh(tmesh, pass_data='cell')
    assert pvmesh.active_texture_coordinates is None


def test_to_from_trimesh_point_normals(ant):
    point_normals_name = 'point normals'
    point_normals_array = np.random.default_rng().random((ant.n_points, 3))
    ant.point_data[point_normals_name] = point_normals_array
    ant.point_data.active_normals_name = point_normals_name

    tmesh = pv.to_trimesh(ant)

    actual_array = tmesh.vertex_normals
    assert np.allclose(actual_array, point_normals_array)
    assert np.shares_memory(actual_array, point_normals_array)
    assert point_normals_name not in tmesh.vertex_attributes

    # Trimesh uses a cache or re-computes normals on-the-fly, so we don't store them when
    # converting back
    pvmesh = pv.from_trimesh(tmesh)
    assert pvmesh.array_names == []


def test_to_from_trimesh_cell_normals(ant):
    cell_normals_name = 'cells normals'
    cell_normals_array = ant.copy().compute_normals().cell_data['Normals'].astype(float)
    ant.cell_data[cell_normals_name] = cell_normals_array
    ant.cell_data.active_normals_name = cell_normals_name

    tmesh = pv.to_trimesh(ant)

    actual_array = tmesh.face_normals
    assert np.allclose(actual_array, cell_normals_array)
    assert np.shares_memory(actual_array, cell_normals_array)
    assert cell_normals_name not in tmesh.face_attributes

    # Trimesh uses a cache or re-computes normals on-the-fly, so we don't store them when
    # converting back
    pvmesh = pv.from_trimesh(tmesh)
    assert pvmesh.array_names == []


def test_to_from_trimesh_point_data(ant):
    point_data_name = 'point data'
    point_data_array = np.arange(ant.n_points)
    ant.point_data[point_data_name] = point_data_array

    tmesh = pv.to_trimesh(ant, pass_data=False)
    assert tmesh.vertex_attributes == {}

    tmesh = pv.to_trimesh(ant, pass_data='cell')
    assert tmesh.vertex_attributes == {}

    tmesh = pv.to_trimesh(ant)

    actual_attributes = tmesh.vertex_attributes
    assert ant.point_data.keys() == list(actual_attributes.keys())
    actual_array = actual_attributes[point_data_name]
    assert np.allclose(actual_array, point_data_array)
    assert np.shares_memory(actual_array, point_data_array)

    # Test we have the same array round-trip
    for pass_data in [True, 'point', ['point']]:
        pvmesh = pv.from_trimesh(tmesh, pass_data=pass_data)
        actual_array = pvmesh.point_data[point_data_name]
        assert np.allclose(actual_array, point_data_array)
        assert np.shares_memory(actual_array, point_data_array)

    pvmesh = pv.from_trimesh(tmesh, pass_data=False)
    assert pvmesh.point_data.items() == []

    pvmesh = pv.from_trimesh(tmesh, pass_data='cell')
    assert pvmesh.point_data.items() == []


def test_to_from_trimesh_cell_data(ant):
    cell_data_name = 'cell data'
    cell_data_array = np.arange(ant.n_cells)
    ant.cell_data[cell_data_name] = cell_data_array

    tmesh = pv.to_trimesh(ant, pass_data=False)
    assert tmesh.face_attributes == {}

    tmesh = pv.to_trimesh(ant, pass_data='point')
    assert tmesh.face_attributes == {}

    tmesh = pv.to_trimesh(ant)

    actual_attributes = tmesh.face_attributes
    assert ant.cell_data.keys() == list(actual_attributes.keys())
    actual_array = actual_attributes[cell_data_name]
    assert np.allclose(actual_array, cell_data_array)
    assert np.shares_memory(actual_array, cell_data_array)

    # Test we have the same array round-trip
    for pass_data in [True, 'cell', ['cell']]:
        pvmesh = pv.from_trimesh(tmesh, pass_data=pass_data)
        actual_array = pvmesh.cell_data[cell_data_name]
        assert np.allclose(actual_array, cell_data_array)
        assert np.shares_memory(actual_array, cell_data_array)

    pvmesh = pv.from_trimesh(tmesh, pass_data=False)
    assert pvmesh.cell_data.items() == []

    pvmesh = pv.from_trimesh(tmesh, pass_data='point')
    assert pvmesh.cell_data.items() == []


def test_to_from_trimesh_field_data(ant):
    field_data_name = 'field data'
    field_data_array = np.array([42, 67])
    ant.field_data[field_data_name] = field_data_array

    tmesh = pv.to_trimesh(ant, pass_data=False)
    assert tmesh.metadata == {}

    tmesh = pv.to_trimesh(ant, pass_data=['point', 'cell'])
    assert tmesh.metadata == {}

    tmesh = pv.to_trimesh(ant)

    metadata = tmesh.metadata
    assert ant.field_data.keys() == list(metadata.keys())
    actual_array = metadata[field_data_name]
    assert np.array_equal(actual_array, field_data_array)
    assert np.shares_memory(actual_array, field_data_array)

    # Test we have the same array round-trip
    for pass_data in [True, 'field', ['field']]:
        pvmesh = pv.from_trimesh(tmesh, pass_data=pass_data)
        actual_array = pvmesh.field_data[field_data_name]
        assert np.allclose(actual_array, field_data_array)
        assert np.shares_memory(actual_array, field_data_array)

    pvmesh = pv.from_trimesh(tmesh, pass_data=False)
    assert pvmesh.field_data.items() == []

    pvmesh = pv.from_trimesh(tmesh, pass_data=['point', 'cell'])
    assert pvmesh.field_data.items() == []


def test_to_from_trimesh_user_dict(ant):
    user_dict = {'ham': 'eggs'}
    ant.user_dict = user_dict

    tmesh = pv.to_trimesh(ant, pass_data=False)
    assert tmesh.metadata == {}

    tmesh = pv.to_trimesh(ant, pass_data=['point', 'cell'])
    assert tmesh.metadata == {}

    tmesh = pv.to_trimesh(ant)

    metadata = tmesh.metadata
    assert metadata == user_dict

    # Test we have the same array round-trip
    pvmesh = pv.from_trimesh(tmesh)
    round_trip_dict = pvmesh.user_dict
    assert round_trip_dict == user_dict

    pvmesh = pv.from_trimesh(tmesh, pass_data=False)
    assert pvmesh.field_data.items() == []

    pvmesh = pv.from_trimesh(tmesh, pass_data=['point', 'cell'])
    assert pvmesh.field_data.items() == []

    tmesh.metadata['bad_value'] = object
    match = (
        "Unable to store metadata key 'bad_value' with value type <class 'type'>.\n"
        'Only NumPy arrays or JSON-serializable values are supported.'
    )
    with pytest.warns(UserWarning, match=match):
        pv.from_trimesh(tmesh)


def test_make_tri_mesh(sphere):
    with pytest.raises(
        ValueError,
        match=re.escape(
            'faces has shape (3360,) which is not allowed. Shape must be one of [3, (-1, 3)].'
        ),
    ):
        make_tri_mesh(sphere.points, sphere.faces)

    faces = sphere.faces.reshape(-1, 4)[:, 1:]
    with pytest.raises(
        ValueError,
        match=re.escape(
            'points has shape (422, 1) which is not allowed. Shape must be one of [3, (-1, 3)].'
        ),
    ):
        make_tri_mesh(sphere.points[:, :1], faces)

    mesh = make_tri_mesh(sphere.points, faces)

    assert np.allclose(sphere.points, mesh.points)
    assert np.allclose(sphere.faces, mesh.faces)

    single = make_tri_mesh(sphere.points, [0, 1, 2])
    assert np.array_equal(single.regular_faces, [[0, 1, 2]])
    if _SUPPORTS_FIXED_SIZE_STORAGE:
        assert mesh.GetPolys().IsStorageFixedSize()

    from_lists = make_tri_mesh(sphere.points.tolist(), faces.tolist())
    assert np.allclose(from_lists.points, mesh.points)
    assert np.array_equal(from_lists.faces, mesh.faces)


def test_wrappers():
    vtk_data = _vtk.vtkPolyData()
    pv_data = pv.wrap(vtk_data)
    assert isinstance(pv_data, pv.PolyData)

    class Foo(pv.PolyData):
        """A user defined subclass of pv.PolyData."""

    default_wrappers = pv._wrappers.copy()
    # Use try...finally to set and reset _wrappers
    try:
        pv._wrappers['vtkPolyData'] = Foo

        pv_data = pv.wrap(vtk_data)
        assert isinstance(pv_data, Foo)

        tri_data = pv_data.delaunay_2d()

        assert isinstance(tri_data, Foo)

        image = pv.ImageData()
        surface = image.extract_surface(algorithm=None)

        assert isinstance(surface, Foo)

        surface.delaunay_2d(inplace=True)
        assert isinstance(surface, Foo)

        sphere = pv.Sphere()
        assert isinstance(sphere, Foo)

        circle = pv.Circle()
        assert isinstance(circle, Foo)

    finally:
        pv._wrappers = default_wrappers  # always reset back to default


def test_wrap_no_copy():
    # makes sure that wrapping an already wrapped object returns source
    mesh = pv.Wavelet()
    wrapped = pv.wrap(mesh)
    assert mesh == wrapped
    assert wrapped is mesh

    mesh = _vtk.vtkPolyData()
    wrapped = pv.wrap(mesh)
    assert wrapped == pv.wrap(wrapped)
    assert wrapped is pv.wrap(wrapped)


def test_inheritance_no_wrappers():
    class Foo(pv.PolyData):
        pass

    # inplace operations do not change type
    mesh = Foo(pv.Sphere())
    mesh.decimate(0.5, inplace=True)
    assert isinstance(mesh, Foo)

    # without using _wrappers, we need to explicitly handle inheritance
    mesh = Foo(pv.Sphere())
    new_mesh = mesh.decimate(0.5)
    assert isinstance(new_mesh, pv.PolyData)
    foo_new_mesh = Foo(new_mesh)
    assert isinstance(foo_new_mesh, Foo)


def test_array_association():
    # TODO: cover vtkTable/ROW association case
    mesh = pv.PolyData()
    FieldAssociation = pv.FieldAssociation

    # single match cases
    mesh.point_data['p'] = []
    mesh.cell_data['c'] = []
    mesh.field_data['f'] = ['foo']
    for preference in 'point', 'cell', 'field':
        assoc = mesh.get_array_association('p', preference=preference)
        assert assoc == FieldAssociation.POINT
        assoc = mesh.get_array_association('c', preference=preference)
        assert assoc == FieldAssociation.CELL
        assoc = mesh.get_array_association('f', preference=preference)
        assert assoc == FieldAssociation.NONE

    # multiple match case
    mesh.point_data['common'] = []
    mesh.cell_data['common'] = []
    mesh.field_data['common'] = ['foo']
    assoc = mesh.get_array_association('common', preference='point')
    assert assoc == FieldAssociation.POINT
    assoc = mesh.get_array_association('common', preference='cell')
    assert assoc == FieldAssociation.CELL
    assoc = mesh.get_array_association('common', preference='field')
    assert assoc == FieldAssociation.NONE

    # regression test against overly suggestive preference
    mesh.clear_cell_data()  # point and field left
    assoc = mesh.get_array_association('common', 'cell')
    assert assoc != FieldAssociation.CELL

    # missing cases
    mesh.clear_data()
    with pytest.raises(KeyError, match=r'not present in this dataset.'):
        assoc = mesh.get_array_association('missing')
    assoc = pv.get_array_association(mesh, 'missing', err=False)
    assert assoc == FieldAssociation.NONE

    match = (
        "preference 'FieldAssociation.ROW' is not valid. preference must be one of: \n"
        '\t[<FieldAssociation.POINT: 0>, <FieldAssociation.CELL: 1>, <FieldAssociation.NONE: 2>]'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        mesh.get_array_association('name', preference='row')


def test_set_default_active_vectors():
    mesh = pv.Sphere()
    mesh.clear_data()  # make sure we have a clean mesh with no arrays to start

    assert mesh.active_vectors_name is None

    # Point data vectors
    mesh['vec_point'] = np.ones((mesh.n_points, 3))
    pv.set_default_active_vectors(mesh)
    assert mesh.active_vectors_name == 'vec_point'
    mesh.clear_data()

    # Cell data vectors
    mesh['vec_cell'] = np.ones((mesh.n_cells, 3))
    pv.set_default_active_vectors(mesh)
    assert mesh.active_vectors_name == 'vec_cell'
    mesh.clear_data()

    # Raises if no data is present
    with pytest.raises(MissingDataError):
        pv.set_default_active_vectors(mesh)
    assert mesh.active_vectors_name is None

    # Raises if no vector-like data is present
    mesh['scalar_data'] = np.ones((mesh.n_points, 1))
    with pytest.raises(MissingDataError):
        pv.set_default_active_vectors(mesh)
    assert mesh.active_vectors_name is None
    mesh.clear_data()

    # Raises if multiple vector-like data is present
    mesh['vec_data1'] = np.ones((mesh.n_points, 3))
    mesh['vec_data2'] = np.ones((mesh.n_points, 3))
    with pytest.raises(AmbiguousDataError):
        pv.set_default_active_vectors(mesh)
    assert mesh.active_vectors_name is None
    mesh.clear_data()

    # Raises if multiple vector-like data in cell and point
    mesh['vec_data1'] = np.ones((mesh.n_points, 3))
    mesh['vec_data2'] = np.ones((mesh.n_cells, 3))
    with pytest.raises(AmbiguousDataError):
        pv.set_default_active_vectors(mesh)
    assert mesh.active_vectors_name is None

    # Raises if multiple vector-like data with same name
    mesh['vec_data'] = np.ones((mesh.n_points, 3))
    mesh['vec_data'] = np.ones((mesh.n_cells, 3))
    with pytest.raises(AmbiguousDataError):
        pv.set_default_active_vectors(mesh)
    assert mesh.active_vectors_name is None


@pytest.mark.parametrize('association', ['point', 'cell'])
def test_default_active_scalars_info(sphere, association):
    sphere.clear_data()
    n_values = sphere.n_points if association == 'point' else sphere.n_cells
    getattr(sphere, f'{association}_data')['data'] = np.arange(n_values, dtype=float)
    sphere.set_active_scalars(None)

    expected = (pv.FieldAssociation[association.upper()], 'data')
    assert _default_active_scalars_info(sphere) == expected
    assert sphere.active_scalars_name is None
    assert set_default_active_scalars(sphere) == expected
    assert sphere.active_scalars_name == 'data'


def test_set_default_active_scalarrs():
    mesh = pv.Sphere()
    mesh.clear_data()  # make sure we have a clean mesh with no arrays to start

    assert mesh.active_scalars_name is None

    # Point data scalars
    mesh['scalar_point'] = np.ones(mesh.n_points)
    mesh.set_active_scalars(None)
    set_default_active_scalars(mesh)
    assert mesh.active_scalars_name == 'scalar_point'
    mesh.clear_data()

    # Cell data scalars
    mesh['scalar_cell'] = np.ones(mesh.n_cells)
    mesh.set_active_scalars(None)
    set_default_active_scalars(mesh)
    assert mesh.active_scalars_name == 'scalar_cell'
    mesh.clear_data()

    # Point data scalars multidimensional
    mesh['scalar_point'] = np.ones((mesh.n_points, 3))
    mesh.set_active_scalars(None)
    set_default_active_scalars(mesh)
    assert mesh.active_scalars_name == 'scalar_point'
    mesh.clear_data()

    # Cell data scalars multidimensional
    mesh['scalar_cell'] = np.ones((mesh.n_cells, 3))
    mesh.set_active_scalars(None)
    set_default_active_scalars(mesh)
    assert mesh.active_scalars_name == 'scalar_cell'
    mesh.clear_data()

    # Raises if no data is present
    with pytest.raises(MissingDataError):
        set_default_active_scalars(mesh)
    assert mesh.active_scalars_name is None

    # Raises if multiple scalar-like data is present
    mesh['scalar_data1'] = np.ones(mesh.n_points)
    mesh['scalar_data2'] = np.ones(mesh.n_points)
    mesh.set_active_scalars(None)
    with pytest.raises(AmbiguousDataError):
        set_default_active_scalars(mesh)
    assert mesh.active_scalars_name is None
    mesh.clear_data()

    # Raises if multiple scalar-like data in cell and point
    mesh['scalar_data1'] = np.ones(mesh.n_points)
    mesh['scalar_data2'] = np.ones(mesh.n_cells)
    mesh.set_active_scalars(None)
    with pytest.raises(AmbiguousDataError):
        set_default_active_scalars(mesh)
    assert mesh.active_scalars_name is None

    # Raises if multiple scalar-like data with same name
    mesh['scalar_data'] = np.ones(mesh.n_points)
    mesh['scalar_data'] = np.ones(mesh.n_cells)
    mesh.set_active_scalars(None)
    with pytest.raises(AmbiguousDataError):
        set_default_active_scalars(mesh)
    assert mesh.active_scalars_name is None


def test_vtk_points_deep_shallow():
    points = np.array([[0.0, 0.0, 0.0]])
    vtk_points = pv.vtk_points(points, deep=False)

    assert vtk_points.GetNumberOfPoints() == 1
    assert np.array_equal(vtk_points.GetPoint(0), points[0])

    # test shallow copy
    vtk_points.SetPoint(0, [1.0, 1.0, 1.0])

    assert np.array_equal(vtk_points.GetPoint(0), points[0])
    assert np.array_equal(vtk_points.GetPoint(0), [1.0, 1.0, 1.0])

    # test deep copy

    points = np.array([[0.0, 0.0, 0.0]])
    vtk_points = pv.vtk_points(points, deep=True)

    vtk_points.SetPoint(0, [1.0, 1.0, 1.0])

    assert not np.array_equal(vtk_points.GetPoint(0), points[0])
    assert np.array_equal(points[0], [0.0, 0.0, 0.0])


@pytest.mark.parametrize(
    ('force_float', 'expected_data_type'),
    [(False, np.int64), (True, np.float32)],
)
def test_vtk_points_force_float(force_float, expected_data_type):
    np_points = np.array([[1, 2, 3]], dtype=np.int64)
    if force_float:
        with pytest.warns(UserWarning, match='Points is not a float type'):
            vtk_points = pv.vtk_points(np_points, force_float=force_float)
    else:
        vtk_points = pv.vtk_points(np_points, force_float=force_float)
    as_numpy = _vtk.vtk_to_numpy(vtk_points.GetData())

    assert as_numpy.dtype == expected_data_type


def test_vtk_points_allow_empty():
    pv.vtk_points([], allow_empty=True)
    match = 'points has shape (0,) which is not allowed. Shape must be one of [3, (-1, 3)].'
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.vtk_points([], allow_empty=False)
