from __future__ import annotations

import contextlib
import functools
import itertools
from pathlib import Path
import re
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple
from unittest.mock import Mock
from unittest.mock import patch

from hypothesis import given
from hypothesis import strategies as st
from hypothesis.strategies import composite
from hypothesis.strategies import floats
from hypothesis.strategies import integers
from hypothesis.strategies import one_of
from matplotlib.colors import ListedColormap
import numpy as np
import pytest

import pyvista as pv
from pyvista import _vtk
from pyvista import examples
from pyvista.core.celltype import CellType
from pyvista.core.errors import DeprecationError
from pyvista.core.errors import MissingDataError
from pyvista.core.errors import NotAllTrianglesError
from pyvista.core.filters import _get_output
from pyvista.core.filters.data_set import _CONNECTIVITY_SCALARS
from pyvista.core.filters.data_set import _rebuild_point_region_ids
from pyvista.core.filters.data_set import _swap_axes
from pyvista.core.utilities._cell_lengths import _cell_length_percentile
from pyvista.core.utilities.arrays import convert_array

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

    from pyvista.core.pointset import PolyData

normals = ['x', 'y', '-z', (1, 1, 1), (3.3, 5.4, 0.8)]


HYPOTHESIS_MAX_EXAMPLES = 20


@composite
def n_numbers(draw, n):
    numbers = []
    for _ in range(n):
        number = draw(
            one_of(
                floats(),
                integers(max_value=np.iinfo(int).max, min_value=np.iinfo(int).min),
            )
        )
        numbers.append(number)
    return numbers


def aprox_le(a, b, rtol=1e-5, atol=1e-8):
    """Return if that ``a <= b`` within a tolerance.

    See numpy.isclose for the description of ``rtol`` and ``atol``.

    """
    if a < b:
        return True
    else:
        return np.isclose(a, b, rtol, atol)


class GetOutput:
    # Helper class to patch ``pv.core.filters._get_output`` which captures the raw
    # VTK algorithm objects at the time ``_get_output`` is invoked.

    def __init__(self):
        self._mock = Mock()

    def __call__(self, algorithm, *args, **kwargs):
        self._mock(algorithm, *args, **kwargs)
        return _get_output(algorithm, *args, **kwargs)

    def reset(self, *args, **kwargs):
        self._mock.reset_mock(*args, **kwargs)

    @property
    def latest_algorithm(self):
        return self._mock.call_args_list[-1][0][0]


@pytest.fixture(scope='module')
def uniform_vec():
    nx, ny, nz = 20, 15, 5
    origin = (-(nx - 1) * 0.1 / 2, -(ny - 1) * 0.1 / 2, -(nz - 1) * 0.1 / 2)
    mesh = pv.ImageData(dimensions=(nx, ny, nz), spacing=(0.1, 0.1, 0.1), origin=origin)
    mesh['vectors'] = mesh.points
    return mesh


def test_threshold_raises(mocker: MockerFixture):
    from pyvista.core.filters import data_set

    m = mocker.patch.object(data_set, 'get_array')
    m.return_value = None
    with pytest.raises(ValueError, match=r'No arrays present to threshold.'):
        pv.Sphere().threshold(1.0)


def test_contour_raises():
    with pytest.raises(
        ValueError, match=r'Input dataset for the contour filter must have scalar.'
    ):
        pv.PolyData().contour(scalars='foo')


def test_wrap_by_vector_raises(mocker: MockerFixture):
    from pyvista.core.filters import data_set

    m = mocker.patch.object(data_set, 'get_array')
    m.return_value = None
    with pytest.raises(ValueError, match=r'No vectors present to warp by vector.'):
        pv.Sphere().warp_by_vector()


@given(
    strategy=st.text().filter(lambda x: x not in ['null_value', 'mask_points', 'closest_point'])
)
def test_interpolate_raises(strategy):
    with pytest.raises(ValueError, match=re.escape(f"strategy '{strategy}' is not valid")):
        pv.Sphere().interpolate(pv.Sphere(), strategy=strategy)


def test_get_output_restores_field_data(sphere):
    sphere.field_data['data'] = np.arange(3)
    alg = _vtk.vtkTriangleFilter()
    alg.SetInputDataObject(sphere)
    alg.Update()
    vtk_output = alg.GetOutputDataObject(0)
    vtk_output.GetFieldData().Initialize()
    assert 'data' in sphere.field_data
    assert vtk_output.GetFieldData().GetNumberOfArrays() == 0
    output = _get_output(alg, output_type=pv.PolyData)
    assert np.array_equal(output.field_data['data'], np.arange(3))


def test_get_output_checks_output_type(sphere):
    alg = _vtk.vtkTriangleFilter()
    alg.SetInputDataObject(sphere)
    alg.Update()
    match = 'vtkTriangleFilter output is PolyData, not UnstructuredGrid | ImageData.'
    with pytest.raises(TypeError, match=re.escape(match)):
        _get_output(alg, output_type=(pv.UnstructuredGrid, pv.ImageData))


def test_get_output_accepts_subclass(sphere):
    class Foo(pv.PolyData):
        """A user defined subclass of pv.PolyData."""

    alg = _vtk.vtkTriangleFilter()
    alg.SetInputDataObject(Foo(sphere))
    alg.Update()
    assert type(_get_output(alg, output_type=Foo)) is pv.PolyData


def test_datasetfilters_init():
    with pytest.raises(TypeError):
        pv.core.filters.DataSetFilters()


@pytest.mark.skip_mac('Flaky Mac test')
@pytest.mark.parametrize('both', [False, True])
@pytest.mark.parametrize('invert', [False, True])
def test_clip_scalar_filter(datasets, both, invert):
    """This tests the clip filter on all datatypes available filters"""
    for dataset_in in datasets:
        dataset = dataset_in.copy()  # don't modify in-place
        dataset.point_data['to_clip'] = np.arange(dataset.n_points)

        clip_value = dataset.n_points / 2

        if both:
            clps = dataset.clip_scalar(
                scalars='to_clip',
                value=clip_value,
                both=True,
                invert=invert,
            )
            assert len(clps) == 2
            expect_les = (invert, not invert)
        else:
            clps = (
                dataset.clip_scalar(
                    scalars='to_clip', value=clip_value, both=False, invert=invert
                ),
            )
            assert len(clps) == 1
            expect_les = (invert,)

        for clp, expect_le in zip(clps, expect_les, strict=True):
            assert clp is not None
            if isinstance(dataset, pv.PointSet):
                # PointSet has no cells, so clipping produces another PointSet
                assert isinstance(clp, pv.PointSet)
                if pv.vtk_version_info >= (9, 4) and pv.vtk_version_info < (9, 5):
                    # Same underlying vtkTableBasedClipDataSet bug as clip():
                    # the PointSet result comes back empty on VTK 9.4.
                    pytest.xfail("VTK 9.4 bug where clipping PointSet doesn't work")
            elif isinstance(dataset, pv.PolyData):
                assert isinstance(clp, pv.PolyData)
            else:
                assert isinstance(clp, pv.UnstructuredGrid)

            if expect_le:
                # VTK clip filter appears to not clip exactly to the clip value.
                # here we allow for a wider range of acceptable values
                assert aprox_le(clp.point_data['to_clip'].max(), clip_value, rtol=1e-1)
            else:
                assert clp.point_data['to_clip'].max() >= clip_value


def test_clip_scalar_no_active(sphere):
    # test no active scalars case
    sphere.point_data.set_array(sphere.points[:, 2], 'data')
    assert sphere.active_scalars_name is None
    clp = sphere.clip_scalar()
    assert clp.n_points < sphere.n_points


@pytest.mark.parametrize('active', [True, False])
@pytest.mark.parametrize('strips', [True, False])
def test_clip_scalar_cell_scalars_raises(active, strips):
    mesh = pv.Sphere().strip() if strips else pv.ImageData(dimensions=(5, 5, 5))
    mesh.point_data['point'] = mesh.points[:, 2]
    mesh.cell_data['cell'] = mesh.cell_centers().points[:, 0]
    mesh.set_active_scalars('cell' if active else 'point')

    match = 'Dataset can only be clipped by a point data array'
    with pytest.raises(TypeError, match=match):
        mesh.clip_scalar(scalars=None if active else 'cell', value=0.0)


def test_clip_scalar_same_name_point_and_cell():
    mesh = pv.ImageData(dimensions=(5, 5, 5))
    mesh.point_data['other'] = mesh.points[:, 2]
    mesh.point_data['data'] = mesh.points[:, 0]
    mesh.cell_data['data'] = mesh.cell_centers().points[:, 1]
    mesh.set_active_scalars('other')

    clipped = mesh.clip_scalar(scalars='data', value=2.0)
    assert clipped.bounds == (0.0, 2.0, 0.0, 4.0, 0.0, 4.0)
    assert mesh.active_scalars_name == 'other'


def test_clip_scalar_ranges_imagedata():
    mesh = pv.Wavelet()
    vol = mesh.clip_scalar(
        value=(200, 300),
    )
    assert vol.n_points < mesh.n_points
    vol2 = mesh.clip_scalar(
        value=200,
    )
    assert vol.n_points < vol2.n_points


def test_clip_scalar_does_not_change_active_scalars(uniform):
    uniform.point_data['other'] = np.arange(uniform.n_points)
    uniform.set_active_scalars('Spatial Point Data')
    clipped = uniform.clip_scalar(scalars='other', value=uniform.n_points / 2)
    assert clipped.n_cells
    assert uniform.active_scalars_name == 'Spatial Point Data'


def _clip_surface_exact(mesh, surface, **kwargs):
    # The distance-everywhere clip the fast path must reproduce
    from pyvista.core.filters.data_object import _cast_output_to_match_input_type

    function = _vtk.vtkImplicitPolyDataDistance()
    function.SetInput(surface)
    clipped = pv.DataSetFilters._clip_with_function(mesh, function, **kwargs)
    return _cast_output_to_match_input_type(clipped, mesh)


def _clip_surface_case(kind):
    # Built per test so the cell locator cached on the mesh does not outlive it
    if kind == 'image':
        mesh = pv.ImageData(dimensions=(12, 11, 10), spacing=(1.0, 1.5, 2.0), offset=(2, 3, 4))
        mesh['data'] = np.arange(mesh.n_points, dtype=float)
        return mesh, pv.Sphere(radius=6, center=mesh.center)
    if kind == 'rotated_image':
        mesh = pv.ImageData(dimensions=(12, 11, 10), spacing=(1.0, 1.5, 2.0))
        mesh['data'] = np.arange(mesh.n_points, dtype=float)
        mesh.direction_matrix = pv.Transform().rotate_z(30).matrix[:3, :3]
        return mesh, pv.Sphere(radius=6, center=mesh.center)
    if kind == 'unstructured':
        mesh, surface = _clip_surface_case('image')
        return mesh.cast_to_unstructured_grid(), surface
    if kind == 'polydata':
        mesh = pv.Sphere(theta_resolution=40, phi_resolution=40)
        mesh['z'] = mesh.points[:, 2]
        return mesh, pv.Cube(x_length=1.2, y_length=0.8, z_length=0.8).triangulate()
    mesh = pv.PointSet(np.random.default_rng(0).uniform(-1, 1, (500, 3)))
    mesh['v'] = mesh.points[:, 0]
    return mesh, pv.Sphere(radius=0.7)


def _expect_off_axis_warning(*, expected):
    """Return a context that expects the off-axis voxel warning only when it is expected."""
    if expected:
        return pytest.warns(pv.InvalidMeshWarning, match='convert_axis_aligned_cells')
    return contextlib.nullcontext()


@pytest.mark.parametrize(
    'kind',
    [
        'image',
        pytest.param(
            'rotated_image',
            marks=pytest.mark.skipif(
                pv.vtk_version_info < (9, 4),
                reason='The implicit function clip ignores the image direction matrix',
            ),
        ),
        'unstructured',
        'polydata',
        'pointset',
    ],
)
@pytest.mark.parametrize('kwargs', [dict(invert=True), dict(invert=False), dict(crinkle=True)])
def test_clip_surface_closed_surface_matches_exact_clip(kind, kwargs):
    mesh, surface = _clip_surface_case(kind)
    assert surface.n_open_edges == 0
    # A crinkle clip returns the voxels of the image, which are invalid off the axes
    keeps_off_axis_voxels = kind == 'rotated_image' and kwargs.get('crinkle')
    with _expect_off_axis_warning(expected=keeps_off_axis_voxels):
        clipped = mesh.clip_surface(surface, **kwargs)
    with _expect_off_axis_warning(expected=keeps_off_axis_voxels):
        expected = _clip_surface_exact(mesh, surface, **kwargs)
    assert type(clipped) is type(expected)
    assert clipped.n_points == expected.n_points
    assert clipped.n_cells == expected.n_cells
    assert clipped.array_names == expected.array_names
    assert clipped.active_scalars_name == expected.active_scalars_name
    assert set(map(tuple, np.round(clipped.points, 6))) == set(
        map(tuple, np.round(expected.points, 6))
    )


def _wrong_classifier(kind, original):
    # Corrupt the inside/outside classification the fast path starts from
    def classify(dataset, surface):
        inside = original(dataset, surface)
        if kind == 'inverted':
            return ~inside
        if kind == 'all_outside':
            return np.zeros_like(inside)
        dims = dataset.dimensions
        grid = inside.reshape(dims[2], dims[1], dims[0]).copy()
        if kind == 'streak':
            grid[2, 3, :] = ~grid[2, 3, :]  # a ray-shaped run of wrong points
        else:
            grid[1:5, 1:5, 1:5] = True  # a solid wrong region away from the surface
        return grid.ravel()

    return classify


@pytest.mark.parametrize('kind', ['streak', 'blob', 'inverted', 'all_outside'])
@pytest.mark.parametrize('invert', [True, False])
def test_clip_surface_wrong_classification_still_exact(monkeypatch, kind, invert):
    from pyvista.core.filters import data_set

    image = pv.ImageData(dimensions=(12, 11, 10), spacing=(1.0, 1.5, 2.0))
    image['data'] = np.arange(image.n_points, dtype=float)
    surface = pv.Sphere(radius=6, center=(9.0, 12.0, 14.0))
    original = data_set._points_inside_surface
    monkeypatch.setattr(data_set, '_points_inside_surface', _wrong_classifier(kind, original))

    clipped = image.clip_surface(surface, invert=invert)
    expected = _clip_surface_exact(image, surface, invert=invert)
    assert clipped.n_cells == expected.n_cells
    assert set(map(tuple, np.round(clipped.points, 6))) == set(
        map(tuple, np.round(expected.points, 6))
    )


@pytest.mark.parametrize(
    ('kind', 'verified'), [('streak', True), ('blob', False), ('inverted', False)]
)
def test_signed_distance_near_surface_heals_or_gives_up(monkeypatch, kind, verified):
    from pyvista.core.filters import data_set

    image = pv.ImageData(dimensions=(12, 11, 10), spacing=(1.0, 1.5, 2.0))
    surface = pv.Sphere(radius=6, center=(9.0, 12.0, 14.0))
    original = data_set._points_inside_surface
    monkeypatch.setattr(data_set, '_points_inside_surface', _wrong_classifier(kind, original))
    function = _vtk.vtkImplicitPolyDataDistance()
    function.SetInput(surface)

    distance = data_set._signed_distance_near_surface(image, surface, function)
    assert (distance is not None) == verified


@pytest.mark.parametrize(
    'kwargs', [dict(value=1.0), dict(compute_distance=True), dict(surface=pv.Sphere().clip())]
)
def test_clip_surface_falls_back_to_exact_clip(uniform, kwargs):
    surface = kwargs.pop('surface', pv.Sphere(radius=4, center=uniform.center))
    clipped = uniform.clip_surface(surface, **kwargs)
    expected = _clip_surface_exact(uniform, surface, value=kwargs.get('value', 0.0))
    assert clipped.n_cells == expected.n_cells
    assert set(map(tuple, np.round(clipped.points, 6))) == set(
        map(tuple, np.round(expected.points, 6))
    )


def test_clip_surface_compute_distance_does_not_modify_input(uniform):
    surface = pv.Sphere(radius=3, center=uniform.center)
    clipped = uniform.clip_surface(surface, compute_distance=True)
    assert 'implicit_distance' in clipped.point_data
    assert 'implicit_distance' not in uniform.point_data


def test_clip_scalar_errors():
    mesh = pv.Wavelet()
    with pytest.raises(TypeError, match='Cannot use inplace=True for ImageData input'):
        mesh.clip_scalar(value=(200, 300), inplace=True)
    with pytest.raises(ValueError, match='Cannot have invert=False for a range clip'):
        mesh.clip_scalar(value=(200, 300), invert=False)
    with pytest.raises(ValueError, match='Cannot have both=True for a range clip'):
        mesh.clip_scalar(value=(200, 300), both=True)


def test_clip_scalar_multiple():
    mesh = pv.Plane()
    mesh['x'] = mesh.points[:, 0].copy()
    mesh['y'] = mesh.points[:, 1].copy()
    mesh['z'] = mesh.points[:, 2].copy()

    mesh_clip_x = mesh.clip_scalar(scalars='x', value=0.0)
    assert np.isclose(mesh_clip_x['x'].max(), 0.0)
    mesh_clip_y = mesh.clip_scalar(scalars='y', value=0.0)
    assert np.isclose(mesh_clip_y['y'].max(), 0.0)
    mesh_clip_z = mesh.clip_scalar(scalars='z', value=0.0)
    # A scalar at the value itself is not below it
    assert mesh_clip_z['z'].size == 0


def test_clip_surface():
    surface = pv.Cone(
        direction=(0, 0, -1),
        height=3.0,
        radius=1,
        resolution=50,
    )
    xx = yy = zz = 1 - np.linspace(0, 51, 11) * 2 / 50
    dataset = pv.RectilinearGrid(xx, yy, zz)
    clipped = dataset.clip_surface(surface, invert=False, progress_bar=True)
    assert isinstance(clipped, pv.UnstructuredGrid)
    clipped = dataset.clip_surface(surface, invert=False, compute_distance=True, progress_bar=True)
    assert isinstance(clipped, pv.UnstructuredGrid)
    assert 'implicit_distance' in clipped.array_names
    clipped = dataset.clip_surface(surface.cast_to_unstructured_grid(), progress_bar=True)
    assert isinstance(clipped, pv.UnstructuredGrid)
    assert 'implicit_distance' not in clipped.array_names
    # Test crinkle
    clipped = dataset.clip_surface(surface, invert=False, progress_bar=True, crinkle=True)
    assert isinstance(clipped, pv.UnstructuredGrid)


@pytest.mark.parametrize('crinkle', [True, False])
def test_clip_surface_output_type(datasets, crinkle):
    for dataset in datasets:
        # PointSet has no cells so it cannot generate its own surface; clip
        # against an enclosing sphere instead, which works for all dataset types.
        surface = pv.Sphere(radius=dataset.length, center=dataset.center)
        clp = dataset.clip_surface(surface, crinkle=crinkle)
        assert clp is not None
        if isinstance(dataset, (pv.PointSet, pv.PolyData)):
            assert type(clp) is type(dataset)
        else:
            assert type(clp) is pv.UnstructuredGrid


@pytest.mark.parametrize('name', ['clip_scalar', 'clip_surface', 'clip_closed_surface'])
def test_clip_dataset_only_filters_are_not_composite(name):
    """These clips take a dataset, not a composite."""
    assert hasattr(pv.Sphere(), name)
    with pytest.raises(AttributeError, match=f"'MultiBlock' object has no attribute '{name}'"):
        getattr(pv.MultiBlock([pv.Sphere()]), name)()


def test_clip_closed_surface():
    closed_surface = pv.Sphere()
    clipped = closed_surface.clip_closed_surface(progress_bar=True)
    assert clipped.n_open_edges == 0
    open_surface = closed_surface.clip(progress_bar=True)
    with pytest.raises(ValueError):  # noqa: PT011
        _ = open_surface.clip_closed_surface()


def test_implicit_distance():
    surface = pv.Cone(
        direction=(0, 0, -1),
        height=3.0,
        radius=1,
        resolution=50,
    )
    xx = yy = zz = 1 - np.linspace(0, 51, 11) * 2 / 50
    dataset = pv.RectilinearGrid(xx, yy, zz)
    res = dataset.compute_implicit_distance(surface)
    assert 'implicit_distance' in res.point_data
    dataset.compute_implicit_distance(surface, inplace=True)
    assert 'implicit_distance' in dataset.point_data


def test_threshold(datasets):
    for dataset in datasets[0:3]:
        thresh = dataset.threshold(progress_bar=True)
        assert thresh is not None
        assert isinstance(thresh, pv.UnstructuredGrid)
    # Test value ranges
    dataset = examples.load_uniform()  # ImageData
    thresh = dataset.threshold(100, invert=False, progress_bar=True)
    assert thresh is not None
    assert isinstance(thresh, pv.UnstructuredGrid)
    thresh = dataset.threshold([100, 500], invert=False, progress_bar=True)
    assert thresh is not None
    assert isinstance(thresh, pv.UnstructuredGrid)
    thresh = dataset.threshold([100, 500], invert=True, progress_bar=True)
    assert thresh is not None
    assert isinstance(thresh, pv.UnstructuredGrid)
    # allow Sequence but not Iterable
    with pytest.raises(TypeError):
        dataset.threshold({100, 500}, progress_bar=True)

    # Now test DataSet without arrays
    dataset = datasets[3]  # polydata with no arrays
    with pytest.raises(ValueError):  # noqa: PT011
        thresh = dataset.threshold()

    dataset = examples.load_uniform()
    with pytest.raises(ValueError):  # noqa: PT011
        dataset.threshold([10, 100, 300], progress_bar=True)

    with pytest.raises(ValueError, match="method 'between' is not valid"):
        dataset.threshold(100, method='between')

    with pytest.raises(ValueError):  # noqa: PT011
        dataset.threshold((2, 1))


def test_threshold_all_scalars():
    mesh = pv.Sphere()
    mesh.clear_data()

    mesh['scalar0'] = np.zeros(mesh.n_points)
    mesh['scalar1'] = np.ones(mesh.n_points)
    mesh.set_active_scalars('scalar1')
    thresh_all = mesh.threshold(value=0.5, all_scalars=True)  # only uses scalar1
    assert thresh_all.n_points == mesh.n_points
    assert thresh_all.n_cells == mesh.n_cells

    mesh['scalar1'][0 : int(mesh.n_points / 2)] = 0.0
    thresh = mesh.threshold(value=0.5, all_scalars=False)
    thresh_all = mesh.threshold(value=0.5, all_scalars=True)
    assert thresh_all.n_points < mesh.n_points
    # removes additional cells/points due to all_scalars
    assert thresh_all.n_points < thresh.n_points
    assert thresh_all.n_cells < mesh.n_cells
    assert thresh_all.n_cells < thresh.n_cells

    mesh.clear_data()
    mesh['scalar0'] = np.zeros(mesh.n_cells)
    mesh['scalar1'] = np.ones(mesh.n_cells)
    mesh['scalar1'][0 : int(mesh.n_cells / 2)] = 0.0
    mesh.set_active_scalars('scalar1')
    thresh = mesh.threshold(value=0.5, all_scalars=False)
    thresh_all = mesh.threshold(value=0.5, all_scalars=True)
    # when thresholding by cell data, all_scalars has no effect since it has 1 value per cell
    assert thresh_all.n_points < mesh.n_points
    assert thresh_all.n_points == thresh.n_points
    assert thresh_all.n_cells < mesh.n_cells
    assert thresh_all.n_cells == thresh.n_cells


def test_threshold_multicomponent():
    mesh = pv.Plane()
    data = np.zeros((mesh.n_cells, 3))
    data[0:3, 0] = 1
    data[2:4, 1] = 2
    data[2, 2] = 3
    mesh['data'] = data

    thresh = mesh.threshold(value=0.5, scalars='data', component_mode='component', component=0)
    assert thresh.n_cells == 3
    thresh = mesh.threshold(value=0.5, scalars='data', component_mode='component', component=1)
    assert thresh.n_cells == 2
    thresh = mesh.threshold(value=0.5, scalars='data', component_mode='all')
    assert thresh.n_cells == 1
    thresh = mesh.threshold(value=0.5, scalars='data', component_mode='any')
    assert thresh.n_cells == 4

    with pytest.raises(ValueError, match="component_mode 'not a mode' is not valid"):
        mesh.threshold(value=0.5, scalars='data', component_mode='not a mode')

    with pytest.raises(ValueError):  # noqa: PT011
        mesh.threshold(value=0.5, scalars='data', component_mode='component', component=-1)

    with pytest.raises(ValueError):  # noqa: PT011
        mesh.threshold(value=0.5, scalars='data', component_mode='component', component=3)

    with pytest.raises(TypeError):
        mesh.threshold(value=0.5, scalars='data', component_mode='component', component=0.5)


@pytest.fixture
def same_name_point_and_cell_scalars():
    """Return a grid with point and cell arrays of one name that differ in range and NaN cells."""
    grid = pv.ImageData(dimensions=(4, 4, 4))
    point_values = np.arange(grid.n_points, dtype=float) + 1000
    point_values[[0, -1]] = np.nan
    cell_values = np.arange(grid.n_cells, dtype=float)
    cell_values[-1] = np.nan
    grid.point_data['data'] = np.column_stack((point_values, point_values + 0.5))
    grid.cell_data['data'] = np.column_stack((cell_values, cell_values + 0.5))
    grid.cell_data['ids'] = np.arange(grid.n_cells)
    return grid


@pytest.mark.parametrize(('preference', 'expected_ids'), [('point', (1, 26)), ('cell', (0, 26))])
@pytest.mark.parametrize('component_mode', ['component', 'all', 'any'])
@pytest.mark.parametrize('filter_', ['threshold', 'remove_nan_cells'])
def test_threshold_no_value_uses_preferred_array(
    same_name_point_and_cell_scalars, filter_, component_mode, preference, expected_ids
):
    grid = same_name_point_and_cell_scalars
    kwargs = dict(scalars='data', preference=preference, component_mode=component_mode)
    if filter_ == 'threshold':
        kwargs['all_scalars'] = True

    output = getattr(grid, filter_)(**kwargs)
    assert np.array_equal(output.cell_data['ids'], np.arange(*expected_ids))


@pytest.mark.parametrize(('preference', 'expected_ids'), [('point', [0, 26]), ('cell', [26])])
def test_threshold_no_value_invert_uses_preferred_array(
    same_name_point_and_cell_scalars, preference, expected_ids
):
    grid = same_name_point_and_cell_scalars
    output = grid.threshold(scalars='data', preference=preference, all_scalars=True, invert=True)
    assert np.array_equal(output.cell_data['ids'], expected_ids)


def test_remove_nan_cells_point_data():
    grid = pv.ImageData(dimensions=(7, 7, 7))
    values = np.arange(grid.n_points, dtype=float)
    # Sparse, explicit NaN points so that some cells survive.
    nan_point_mask = np.zeros(grid.n_points, dtype=bool)
    nan_point_mask[[0, 50, 100, 200, 300]] = True
    values[nan_point_mask] = np.nan
    grid.point_data['values'] = values

    cleaned = grid.remove_nan_cells(scalars='values')
    assert isinstance(cleaned, pv.UnstructuredGrid)
    assert 0 < cleaned.n_cells < grid.n_cells
    assert not np.any(np.isnan(cleaned.point_data['values']))

    # The surviving cells should be exactly the cells with no NaN point.
    expected_cells = []
    for cid in range(grid.n_cells):
        point_ids = grid.get_cell(cid).point_ids
        if not np.any(nan_point_mask[point_ids]):
            expected_cells.append(cid)
    assert cleaned.n_cells == len(expected_cells)


def test_remove_nan_cells_cell_data():
    grid = pv.ImageData(dimensions=(5, 5, 5))
    cvals = np.arange(grid.n_cells, dtype=float)
    cvals[::3] = np.nan
    grid.cell_data['cvals'] = cvals

    cleaned = grid.remove_nan_cells(scalars='cvals', preference='cell')
    assert isinstance(cleaned, pv.UnstructuredGrid)
    expected_n = int(np.sum(~np.isnan(cvals)))
    assert cleaned.n_cells == expected_n
    assert not np.any(np.isnan(cleaned.cell_data['cvals']))


def test_remove_nan_cells_active_scalars_default():
    grid = pv.ImageData(dimensions=(4, 4, 4))
    values = np.arange(grid.n_points, dtype=float)
    values[::5] = np.nan
    grid.point_data['values'] = values
    grid.set_active_scalars('values')

    explicit = grid.remove_nan_cells(scalars='values')
    implicit = grid.remove_nan_cells()
    assert explicit.n_cells == implicit.n_cells


def test_remove_nan_cells_multicomponent():
    mesh = pv.Plane()
    data = np.zeros((mesh.n_cells, 3))
    data[0, 0] = np.nan
    data[1, :] = np.nan
    mesh['data'] = data

    # component_mode='all' drops any cell with any NaN component.
    cleaned_all = mesh.remove_nan_cells(scalars='data', preference='cell', component_mode='all')
    assert cleaned_all.n_cells == mesh.n_cells - 2

    # component_mode='component' only checks the specified component.
    cleaned_c0 = mesh.remove_nan_cells(
        scalars='data', preference='cell', component_mode='component', component=0
    )
    assert cleaned_c0.n_cells == mesh.n_cells - 2

    cleaned_c2 = mesh.remove_nan_cells(
        scalars='data', preference='cell', component_mode='component', component=2
    )
    assert cleaned_c2.n_cells == mesh.n_cells - 1


def test_remove_nan_cells_all_nan():
    grid = pv.ImageData(dimensions=(3, 3, 3))
    grid.point_data['values'] = np.full(grid.n_points, np.nan)
    cleaned = grid.remove_nan_cells(scalars='values')
    assert isinstance(cleaned, pv.UnstructuredGrid)
    assert cleaned.n_cells == 0


def test_remove_nan_cells_integer_array():
    grid = pv.ImageData(dimensions=(3, 3, 3))
    grid.point_data['ints'] = np.arange(grid.n_points, dtype=np.int32)
    cleaned = grid.remove_nan_cells(scalars='ints')
    assert isinstance(cleaned, pv.UnstructuredGrid)
    assert cleaned.n_cells == grid.n_cells


def test_remove_nan_cells_missing_scalar():
    grid = pv.ImageData(dimensions=(3, 3, 3))
    grid.point_data['values'] = np.arange(grid.n_points, dtype=float)
    with pytest.raises(ValueError, match='No array'):
        grid.remove_nan_cells(scalars='does_not_exist')


def test_remove_nan_cells_only_checks_selected_array():
    """Only the selected scalar array should drive NaN removal.

    A NaN in a different point-data array must not cause a cell to be dropped,
    and the untouched array must still carry its NaNs in the output. This is
    the property the user was worried ``all_scalars=True`` might break —
    ``all_scalars`` refers to "all points of a cell for the one selected
    input array", not "all arrays in the dataset".
    """
    grid = pv.ImageData(dimensions=(7, 7, 7))

    # 'target' has NaNs that we DO want to drive cell removal.
    target = np.arange(grid.n_points, dtype=float)
    target_nan_mask = np.zeros(grid.n_points, dtype=bool)
    target_nan_mask[[0, 50, 100]] = True
    target[target_nan_mask] = np.nan
    grid.point_data['target'] = target

    # 'other' has NaNs at entirely different points and must be ignored.
    other = np.arange(grid.n_points, dtype=float) * 10.0
    other_nan_mask = np.zeros(grid.n_points, dtype=bool)
    other_nan_mask[[200, 250, 300]] = True
    assert not np.any(target_nan_mask & other_nan_mask)
    other[other_nan_mask] = np.nan
    grid.point_data['other'] = other

    cleaned = grid.remove_nan_cells(scalars='target')

    # Some cells must survive or the test is vacuous.
    assert cleaned.n_cells > 0

    # No surviving cell should touch a 'target' NaN point.
    assert not np.any(np.isnan(cleaned.point_data['target']))

    # 'other' must be carried through with its NaNs intact — remove_nan_cells
    # must not scrub unrelated arrays.
    assert 'other' in cleaned.point_data
    assert np.any(np.isnan(cleaned.point_data['other']))

    # Cell count must match what you would get by checking only 'target'.
    expected_kept = 0
    for cid in range(grid.n_cells):
        point_ids = grid.get_cell(cid).point_ids
        if not np.any(target_nan_mask[point_ids]):
            expected_kept += 1
    assert cleaned.n_cells == expected_kept

    # And the surviving set must be strictly larger than what you'd get if
    # 'other' also gated removal — proving the two arrays are independent.
    combined_mask = target_nan_mask | other_nan_mask
    stricter_kept = 0
    for cid in range(grid.n_cells):
        point_ids = grid.get_cell(cid).point_ids
        if not np.any(combined_mask[point_ids]):
            stricter_kept += 1
    assert cleaned.n_cells > stricter_kept


def test_remove_nan_cells_matches_ptc_threshold_helper():
    """The new filter should match the user's existing ptc-then-threshold recipe."""
    grid = pv.ImageData(dimensions=(6, 6, 6))
    values = np.arange(grid.n_points, dtype=float)
    values[::11] = np.nan
    grid.point_data['values'] = values
    # Tag cells so we can compare surviving cell identities, not just counts.
    grid.cell_data['cell_ids'] = np.arange(grid.n_cells, dtype=int)

    cleaned = grid.remove_nan_cells(scalars='values')

    # Reference implementation: ptc-then-threshold with the same cell tags.
    threshed = grid.point_data_to_cell_data().threshold(scalars='values')
    expected_ids = np.sort(threshed.cell_data['cell_ids'])
    actual_ids = np.sort(cleaned.cell_data['cell_ids'])

    np.testing.assert_array_equal(actual_ids, expected_ids)


def test_threshold_percent(datasets):
    percents = [25, 50, [18.0, 85.0], [19.0, 80.0], 0.70]
    inverts = [False, True, False, True, False]
    # Only test data sets that have arrays
    for i, dataset in enumerate(datasets[0:3]):
        thresh = dataset.threshold_percent(
            percent=percents[i],
            invert=inverts[i],
            progress_bar=True,
        )
        assert thresh is not None
        assert isinstance(thresh, pv.UnstructuredGrid)
    dataset = examples.load_uniform()
    _ = dataset.threshold_percent(0.75, scalars='Spatial Cell Data', progress_bar=True)
    with pytest.raises(ValueError):  # noqa: PT011
        dataset.threshold_percent(20000)
    with pytest.raises(ValueError):  # noqa: PT011
        dataset.threshold_percent(0.0)
    # allow Sequence but not Iterable
    with pytest.raises(TypeError):
        dataset.threshold_percent({18.0, 85.0})


@pytest.mark.parametrize('association', ['point', 'cell'])
@pytest.mark.parametrize(
    'filter_', [pv.DataSet.threshold, pv.DataSet.threshold_percent], ids=lambda f: f.__name__
)
def test_threshold_does_not_modify_input_active_scalars(sphere, association, filter_):
    sphere.clear_data()
    n_values = sphere.n_points if association == 'point' else sphere.n_cells
    getattr(sphere, f'{association}_data')['data'] = np.arange(n_values, dtype=float)
    sphere.set_active_scalars(None)

    output = filter_(sphere, 50)
    assert sphere.active_scalars_name is None
    assert output.active_scalars_name == 'data'
    assert output.n_cells < sphere.n_cells


def test_threshold_no_value_does_not_modify_input_active_scalars(sphere):
    sphere.clear_data()
    data = np.arange(sphere.n_cells, dtype=float)
    data[:10] = np.nan
    sphere.cell_data['data'] = data
    sphere.set_active_scalars(None)

    output = sphere.threshold()
    assert sphere.active_scalars_name is None
    assert output.n_cells == sphere.n_cells - 10


def test_threshold_paraview_consistency():
    """Validate expected results that match ParaView."""
    x = np.arange(5, dtype=float)
    y = np.arange(6, dtype=float)
    z = np.arange(2, dtype=float)
    xx, yy, zz = np.meshgrid(x, y, z)
    mesh = pv.StructuredGrid(xx, yy, zz)
    mesh.cell_data.set_scalars(np.repeat(range(5), 4))

    # Input mesh
    #   [[0, 0, 0, 0, 1],
    #    [1, 1, 1, 2, 2],
    #    [2, 2, 3, 3, 3],
    #    [3, 4, 4, 4, 4]]

    # upper(0): extract all
    thresh = mesh.threshold(0, invert=False, method='upper')
    assert thresh.n_cells == mesh.n_cells
    assert np.allclose(thresh.active_scalars, mesh.active_scalars)
    # upper(0),invert: extract none
    thresh = mesh.threshold(0, invert=True, method='upper')
    assert thresh.n_cells == 0

    # lower(0)
    #   [[0, 0, 0, 0   ]]
    thresh = mesh.threshold(0, invert=False, method='lower')
    assert thresh.n_cells == 4
    assert np.allclose(thresh.active_scalars, np.array([0, 0, 0, 0]))
    # lower(0),invert
    #   [[            1],
    #    [1, 1, 1, 2, 2],
    #    [2, 2, 3, 3, 3],
    #    [3, 4, 4, 4, 4]]
    thresh = mesh.threshold(0, invert=True, method='lower')
    assert thresh.n_cells == 16
    assert thresh.get_data_range() == (1, 4)

    # upper(2)
    #   [[         2, 2],
    #    [2, 2, 3, 3, 3],
    #    [3, 4, 4, 4, 4]]
    thresh = mesh.threshold(2, invert=False, method='upper')
    assert thresh.n_cells == 12
    assert thresh.get_data_range() == (2, 4)
    # upper(2),invert
    #   [[0, 0, 0, 0, 1],
    #    [1, 1, 1,     ]]
    thresh = mesh.threshold(2, invert=True, method='upper')
    assert thresh.n_cells == 8
    assert thresh.get_data_range() == (0, 1)

    # lower(2)
    #   [[0, 0, 0, 0, 1],
    #    [1, 1, 1, 2, 2],
    #    [2, 2,        ]]
    thresh = mesh.threshold(2, invert=False, method='lower')
    assert thresh.n_cells == 12
    assert thresh.get_data_range() == (0, 2)
    # lower(2),invert
    #   [[      3, 3, 3],
    #    [3, 4, 4, 4, 4]]
    thresh = mesh.threshold(2, invert=True, method='lower')
    assert thresh.n_cells == 8
    assert thresh.get_data_range() == (3, 4)

    # between(0, 0)
    #   [[0, 0, 0, 0   ]]
    thresh = mesh.threshold((0, 0), invert=False)
    assert thresh.n_cells == 4
    assert np.allclose(thresh.active_scalars, np.array([0, 0, 0, 0]))
    # between(0,0),invert
    #   [[            1],
    #    [1, 1, 1, 2, 2],
    #    [2, 2, 3, 3, 3],
    #    [3, 4, 4, 4, 4]]
    thresh = mesh.threshold((0, 0), invert=True)
    assert thresh.n_cells == 16
    assert thresh.get_data_range() == (1, 4)

    # between(2,3)
    #   [[         2, 2],
    #    [2, 2, 3, 3, 3],
    #    [3,           ]]
    thresh = mesh.threshold((2, 3), invert=False)
    assert thresh.n_cells == 8
    assert thresh.get_data_range() == (2, 3)
    # between(2,3),invert
    #   [[0, 0, 0, 0, 1],
    #    [1, 1, 1,     ],
    #    [             ],
    #    [   4, 4, 4, 4]]
    thresh = mesh.threshold((2, 3), invert=True)
    assert thresh.n_cells == 12
    assert thresh.get_data_range() == (0, 4)


def test_outline(datasets):
    for dataset in datasets:
        outline = dataset.outline(progress_bar=True)
        assert outline is not None
        assert isinstance(outline, pv.PolyData)


def test_outline_composite(multiblock_all):
    # Now test composite data structures
    output = multiblock_all.outline(progress_bar=True)
    assert isinstance(output, pv.PolyData)
    output = multiblock_all.outline(nested=True, progress_bar=True)

    # vtk 9.0.0 returns polydata
    assert isinstance(output, (pv.MultiBlock, pv.PolyData))
    if isinstance(output, pv.MultiBlock):
        assert output.n_blocks == multiblock_all.n_blocks


def test_outline_corners(datasets):
    for dataset in datasets:
        outline = dataset.outline_corners(progress_bar=True)
        assert outline is not None
        assert isinstance(outline, pv.PolyData)


def test_outline_corners_composite(multiblock_all):
    # Now test composite data structures
    output = multiblock_all.outline_corners(progress_bar=True)
    assert isinstance(output, pv.PolyData)
    output = multiblock_all.outline_corners(nested=True)
    assert output.n_blocks == multiblock_all.n_blocks


def test_gaussian_splatting(sphere: PolyData):
    output = sphere.gaussian_splatting(progress_bar=True)
    assert output is not None
    assert isinstance(output, pv.ImageData)
    assert output.dimensions == (50, 50, 50)

    dimensions = (10, 11, 12)
    output = sphere.gaussian_splatting(dimensions=dimensions)
    assert output.dimensions == dimensions


def test_gaussian_splatting_pointset(pointset):
    output = pointset.gaussian_splatting(dimensions=(8, 8, 8))
    assert isinstance(output, pv.ImageData)
    assert output.n_cells > 0
    assert 'SplatterValues' in output.array_names


def test_extract_geometry(datasets, multiblock_all):
    for dataset in datasets:
        if isinstance(dataset, pv.PointSet):
            # PointSet has no cells, so it has no geometry to extract
            with (
                pytest.warns(pv.PyVistaDeprecationWarning),
                pytest.raises(pv.PointSetCellOperationError),
            ):
                dataset.extract_geometry(progress_bar=True)
            continue
        with pytest.warns(pv.PyVistaDeprecationWarning):
            geom = dataset.extract_geometry(progress_bar=True)
        assert geom is not None
        assert isinstance(geom, pv.PolyData)
    # Now test composite data structures
    with pytest.warns(pv.PyVistaDeprecationWarning):
        output = multiblock_all.extract_geometry()
    assert isinstance(output, pv.PolyData)


def test_extract_geometry_extent(uniform):
    match = '`extract_geometry` is deprecated. Use `extract_surface(algorithm=None)` instead.'
    with pytest.warns(pv.PyVistaDeprecationWarning, match=re.escape(match)):
        geom = uniform.extract_geometry(extent=(0, 5, 0, 100, 0, 100))
    assert isinstance(geom, pv.PolyData)
    assert geom.bounds == (0.0, 5.0, 0.0, 9.0, 0.0, 9.0)


def test_delaunay_2d_unstructured():
    mesh = examples.load_hexbeam().delaunay_2d(progress_bar=True)  # UnstructuredGrid
    assert isinstance(mesh, pv.PolyData)
    assert mesh.n_points
    assert len(mesh.point_data.keys()) > 0


@pytest.mark.parametrize(
    'method',
    [
        'contour',
        pytest.param(
            'marching_cubes',
            marks=pytest.mark.needs_vtk_version(
                (9, 4),
                reason='vtkMarchingCubes does not preserve the input scalar name on vtk<9.4',
            ),
        ),
        'flying_edges',
    ],
)
def test_contour(uniform, method):
    iso = uniform.contour(method=method, progress_bar=True)
    assert iso is not None
    iso = uniform.contour(isosurfaces=[100, 300, 500], method=method, progress_bar=True)
    assert iso is not None

    # ensure filter can work with non-string inputs
    iso_new_scalars = uniform.contour(
        isosurfaces=[100, 300, 500],
        scalars=range(uniform.n_points),
        method=method,
    )

    assert 'Contour Data' in iso_new_scalars.point_data


def test_contour_does_not_modify_input_active_scalars(uniform):
    uniform.clear_data()
    uniform.point_data['data'] = np.arange(uniform.n_points, dtype=float)
    uniform.set_active_scalars(None)

    output = uniform.contour()
    assert uniform.active_scalars_name is None
    assert output.n_points > 0


@pytest.mark.parametrize('dtype', [float, bool])
def test_contour_does_not_add_scalars_to_input(uniform, dtype):
    array_names = uniform.array_names
    active_scalars_name = uniform.active_scalars_name
    scalars = (np.arange(uniform.n_points) % 2).astype(dtype)

    output = uniform.contour([0.5], scalars=scalars)
    assert 'Contour Data' in output.point_data
    assert uniform.array_names == array_names
    assert uniform.active_scalars_name == active_scalars_name
    assert not uniform._association_bitarray_names['POINT']
    assert not uniform._association_complex_names['POINT']


def test_contour_keeps_existing_input_arrays(uniform):
    contour_data = np.full(uniform.n_points, 7.0)
    uniform.point_data['Contour Data'] = contour_data
    uniform.point_data['flag'] = np.arange(uniform.n_points) % 2 == 0

    output = uniform.contour([0.5], scalars=np.arange(uniform.n_points) % 2)
    assert np.array_equal(uniform.point_data['Contour Data'], contour_data)
    assert output.point_data['flag'].dtype == bool


def test_contour_errors(uniform, airplane):
    with pytest.raises(TypeError):
        uniform.contour(scalars='Spatial Cell Data')
    with pytest.raises(TypeError):
        uniform.contour(isosurfaces=pv.PolyData())
    with pytest.raises(TypeError):
        uniform.contour(isosurfaces={100, 300, 500})
    with pytest.raises(TypeError):
        uniform.contour(rng={})
    match = 'rng has shape (1,) which is not allowed. Shape must be 2.'
    with pytest.raises(ValueError, match=re.escape(match)):
        uniform.contour(rng=[1])
    match = 'rng with 2 elements must be sorted in ascending order. Got:\n    array([2, 1])'
    with pytest.raises(ValueError, match=re.escape(match)):
        uniform.contour(rng=[2, 1])

    with pytest.raises(ValueError):  # noqa: PT011
        airplane.contour()
    with pytest.raises(ValueError, match="method 'invalid method' is not valid"):
        airplane.contour(method='invalid method')
    with pytest.raises(TypeError, match='Invalid type for `scalars`'):
        airplane.contour(scalars=1)
    match = 'No data available.'
    with pytest.raises(ValueError, match=match):
        airplane.contour(rng={})


@pytest.mark.parametrize('scalars', ['vectors', None])
@pytest.mark.parametrize(
    ('cast', 'method'),
    [
        (None, 'contour'),
        (None, 'marching_cubes'),
        (None, 'flying_edges'),
        ('cast_to_rectilinear_grid', 'contour'),
        ('cast_to_structured_grid', 'contour'),
        ('cast_to_unstructured_grid', 'contour'),
        ('extract_surface', 'contour'),
    ],
)
def test_contour_multi_component(cast, method, scalars):
    mesh = pv.ImageData(dimensions=(6, 7, 8))
    if cast == 'extract_surface':
        mesh = mesh.extract_surface(algorithm=None).triangulate()
    elif cast:
        mesh = getattr(mesh, cast)()
    mesh.clear_data()
    rng = np.random.default_rng(0)
    vectors = rng.random((mesh.n_points, 3))
    vectors[:, 0] = np.linalg.norm(mesh.points - mesh.center, axis=1)
    mesh.point_data['vectors'] = vectors

    single = mesh.copy()
    single.clear_data()
    single.point_data['vectors_0'] = vectors[:, 0]
    isosurfaces = [1.5, 2.5, 3.5]
    expected = single.contour(isosurfaces, method=method)

    contours = mesh.contour(isosurfaces, scalars=scalars, method=method)
    assert contours.n_points > 0
    assert np.allclose(contours.points, expected.points)
    assert np.array_equal(contours.faces, expected.faces)
    assert np.array_equal(contours.lines, expected.lines)
    assert np.allclose(contours['vectors_0'], expected['vectors_0'])
    expected_names = ['vectors', 'vectors_0'] if method == 'contour' else ['vectors_0']
    assert sorted(set(contours.array_names) - {'Normals'}) == expected_names
    assert mesh.array_names == ['vectors']


@pytest.mark.parametrize('method', ['contour', 'marching_cubes', 'flying_edges'])
def test_contour_multi_component_default_rng(method):
    mesh = pv.ImageData(dimensions=(6, 7, 8))
    vectors = np.empty((mesh.n_points, 3))
    vectors[:, 0] = np.linalg.norm(mesh.points - mesh.center, axis=1)
    vectors[:, 1] = np.linspace(100.0, 200.0, mesh.n_points)
    vectors[:, 2] = -50.0
    mesh.point_data['vectors'] = vectors
    mesh.cell_data['vectors_0'] = np.full(mesh.n_cells, 1000.0)

    single = pv.ImageData(dimensions=(6, 7, 8))
    single.point_data['vectors_0'] = vectors[:, 0]
    expected = single.contour(5, method=method)

    contours = mesh.contour(5, scalars='vectors', method=method)
    assert contours.n_points > 0
    assert np.allclose(contours.points, expected.points)
    assert np.array_equal(contours.faces, expected.faces)
    assert np.allclose(contours.point_data['vectors_0'], expected.point_data['vectors_0'])


@pytest.mark.parametrize('method', ['contour', 'marching_cubes', 'flying_edges'])
def test_contour_multi_component_bool(method):
    mesh = pv.ImageData(dimensions=(6, 7, 8))
    mask = mesh.points[:, 0] > 2
    mesh.point_data['mask'] = np.column_stack([mask, ~mask, mask])

    contours = mesh.contour([0.5], scalars='mask', method=method)
    assert contours.n_points > 0
    assert contours['mask_0'].shape == (contours.n_points,)
    assert mesh.point_data['mask'].dtype == bool


def test_texture_map_to_plane(airplane):
    dataset = airplane
    # Automatically decide plane
    out = dataset.texture_map_to_plane(inplace=False, progress_bar=True)
    assert isinstance(out, type(dataset))
    # Define the plane explicitly
    bnds = dataset.bounds
    origin = bnds[0::2]
    point_u = (bnds.x_max, bnds.y_max, bnds.z_min)
    point_v = (bnds.x_min, bnds.y_min, bnds.z_min)
    with pytest.raises(ValueError, match='Bad plane definition'):
        dataset.texture_map_to_plane(
            origin=origin,
            point_u=point_u,
            point_v=point_v,
            progress_bar=True,
        )
    point_u = (bnds.x_max, bnds.y_min, bnds.z_min)
    point_v = (bnds.x_min, bnds.y_max, bnds.z_min)
    out = dataset.texture_map_to_plane(
        origin=origin,
        point_u=point_u,
        point_v=point_v,
        progress_bar=True,
    )
    assert isinstance(out, type(dataset))
    assert 'Texture Coordinates' in out.array_names
    # FINAL: Test in place modifiacation
    dataset.texture_map_to_plane(inplace=True)
    assert 'Texture Coordinates' in dataset.array_names


def test_texture_map_to_sphere():
    dataset = pv.Sphere(radius=1.0)
    # Automatically decide plane
    out = dataset.texture_map_to_sphere(inplace=False, prevent_seam=False, progress_bar=True)
    assert isinstance(out, type(dataset))
    # Define the center explicitly
    out = dataset.texture_map_to_sphere(
        center=(0.1, 0.0, 0.0),
        prevent_seam=True,
        progress_bar=True,
    )
    assert isinstance(out, type(dataset))
    assert 'Texture Coordinates' in out.array_names
    # FINAL: Test in place modifiacation
    dataset.texture_map_to_sphere(inplace=True, progress_bar=True)
    assert 'Texture Coordinates' in dataset.array_names


@pytest.mark.expect_vtk_output(
    'Turning indexing off: no data to index with',
    reason='there is no array to index the glyph geometry with, so VTK turns indexing off',
)
def test_glyph(datasets, sphere):
    for dataset in datasets:
        dataset['vectors'] = np.ones_like(dataset.points)
        result = dataset.glyph(progress_bar=True)
        assert result is not None
        assert isinstance(result, pv.PolyData)
    # Test different options for glyph filter
    sphere_sans_arrays = sphere.copy()
    sphere.compute_normals(inplace=True)
    sphere['vectors'] = np.ones([sphere.n_points, 3])
    sphere.set_active_vectors('vectors')
    sphere.point_data['arr'] = np.ones(sphere.n_points)

    assert sphere.glyph(scale=False, progress_bar=True)
    assert sphere.glyph(scale='arr', progress_bar=True)
    assert sphere.glyph(scale='arr', orient='Normals', factor=0.1, progress_bar=True)
    assert sphere.glyph(
        scale='arr', orient='Normals', factor=0.1, tolerance=0.1, progress_bar=True
    )
    assert sphere.glyph(
        scale='arr',
        orient='Normals',
        factor=0.1,
        tolerance=0.1,
        clamping=False,
        rng=[1, 1],
        progress_bar=True,
    )
    # passing one or more custom glyphs; many cases for full coverage
    geoms = [
        pv.Sphere(theta_resolution=5, phi_resolution=5),
        pv.Arrow(tip_resolution=5, shaft_resolution=5),
        pv.ParametricSuperToroid(u_res=10, v_res=10, w_res=10),
    ]
    indices = range(len(geoms))
    assert sphere.glyph(geom=geoms[0], progress_bar=True)
    assert sphere.glyph(geom=geoms, indices=indices, rng=(0, len(geoms)), progress_bar=True)
    assert sphere.glyph(geom=geoms, progress_bar=True)
    assert sphere.glyph(
        geom=geoms,
        scale='arr',
        orient='Normals',
        factor=0.1,
        tolerance=0.1,
        progress_bar=True,
    )
    assert sphere.glyph(geom=geoms[:1], indices=[None], progress_bar=True)

    # tries to orient but no orientation vector available
    with pytest.warns(UserWarning, match=r'No vector-like data to use for orient'):
        assert sphere_sans_arrays.glyph(geom=geoms, scale=False, progress_bar=True)

    sphere_sans_arrays['vec1'] = np.ones((sphere_sans_arrays.n_points, 3))
    sphere_sans_arrays['vec2'] = np.ones((sphere_sans_arrays.n_points, 3))
    # tries to orient but multiple orientation vectors are possible
    with pytest.warns(
        UserWarning, match=r'It is unclear which one to use. orient will be set to False'
    ):
        assert sphere_sans_arrays.glyph(geom=geoms, scale=False, progress_bar=True)

    with pytest.raises(TypeError):
        # wrong type for the glyph
        sphere.glyph(geom=pv.StructuredGrid())
    with pytest.raises(TypeError):
        # wrong type for the indices
        sphere.glyph(geom=geoms, indices=set(indices))
    with pytest.raises(ValueError):  # noqa: PT011
        # wrong length for the indices
        sphere.glyph(geom=geoms, indices=indices[:-1])


def test_glyph_warns_ambiguous_data(sphere):
    sphere.compute_normals(inplace=True)
    with pytest.warns(UserWarning, match='It is unclear which one to use') as warning_info:
        sphere.glyph(scale=True)
    # Check that at least one of the expected warnings is raised
    warning_messages = [str(w.message) for w in warning_info]
    assert any(
        'It is unclear which one to use. scale will be set to False' in msg
        for msg in warning_messages
    )


def test_glyph_cell_point_data(sphere):
    sphere['vectors_cell'] = np.ones([sphere.n_cells, 3])
    sphere['vectors_points'] = np.ones([sphere.n_points, 3])
    sphere['arr_cell'] = np.ones(sphere.n_cells)
    sphere['arr_points'] = np.ones(sphere.n_points)

    assert sphere.glyph(orient='vectors_cell', scale='arr_cell', progress_bar=True)
    assert sphere.glyph(orient='vectors_points', scale='arr_points', progress_bar=True)
    with pytest.raises(ValueError):  # noqa: PT011
        sphere.glyph(orient='vectors_cell', scale='arr_points', progress_bar=True)
    with pytest.raises(ValueError):  # noqa: PT011
        sphere.glyph(orient='vectors_points', scale='arr_cell', progress_bar=True)


class InterrogateVTKGlyph3D:
    def __init__(self, alg: _vtk.vtkGlyph3D):
        self.alg = alg

    @property
    def input_data_object(self):
        return pv.wrap(self.alg.GetInputDataObject(0, 0))

    @property
    def input_active_scalars_info(self):
        return self.input_data_object.active_scalars_info

    @property
    def input_active_vectors_info(self):
        return self.input_data_object.active_vectors_info

    @property
    def scale_mode(self):
        return self.alg.GetScaleModeAsString()

    @property
    def scale_factor(self):
        return self.alg.GetScaleFactor()


def test_glyph_settings(sphere):
    sphere['vectors_cell'] = np.ones([sphere.n_cells, 3])
    sphere['vectors_points'] = np.ones([sphere.n_points, 3])
    sphere['arr_cell'] = np.ones(sphere.n_cells)
    sphere['arr_points'] = np.ones(sphere.n_points)

    sphere['arr_both'] = np.ones(sphere.n_points)
    sphere['arr_both'] = np.ones(sphere.n_cells)
    sphere['vectors_both'] = np.ones([sphere.n_points, 3])
    sphere['vectors_both'] = np.ones([sphere.n_cells, 3])

    sphere['active_arr_points'] = np.ones(sphere.n_points)
    sphere['active_vectors_points'] = np.ones([sphere.n_points, 3])

    with patch('pyvista.core.filters.data_set._get_output', GetOutput()) as go:
        # no orient with cell scale
        sphere.glyph(scale='arr_cell', orient=False)
        alg = InterrogateVTKGlyph3D(go.latest_algorithm)
        assert alg.input_active_scalars_info.name == 'arr_cell'
        assert alg.scale_mode == 'ScaleByScalar'
        go.reset()

        # cell orient with no scale
        sphere.glyph(scale=False, orient='vectors_cell')
        alg = InterrogateVTKGlyph3D(go.latest_algorithm)
        assert alg.input_active_vectors_info.name == 'vectors_cell'
        assert alg.scale_mode == 'DataScalingOff'
        go.reset()

        # cell orient with cell scale
        sphere.glyph(scale='arr_cell', orient='vectors_cell')
        alg = InterrogateVTKGlyph3D(go.latest_algorithm)
        assert alg.input_active_scalars_info.name == 'arr_cell'
        assert alg.input_active_vectors_info.name == 'vectors_cell'
        assert alg.scale_mode == 'ScaleByScalar'
        go.reset()

        # cell orient with cell scale and tolerance
        sphere.glyph(scale='arr_cell', orient='vectors_cell', tolerance=0.05)
        alg = InterrogateVTKGlyph3D(go.latest_algorithm)
        assert alg.input_active_scalars_info.name == 'arr_cell'
        assert alg.input_active_vectors_info.name == 'vectors_cell'
        assert alg.scale_mode == 'ScaleByScalar'
        go.reset()

        # no orient with point scale
        sphere.glyph(scale='arr_points', orient=False)
        alg = InterrogateVTKGlyph3D(go.latest_algorithm)
        assert alg.input_active_scalars_info.name == 'arr_points'
        assert alg.scale_mode == 'ScaleByScalar'
        go.reset()

        # point orient with no scale
        sphere.glyph(scale=False, orient='vectors_points')
        alg = InterrogateVTKGlyph3D(go.latest_algorithm)
        assert alg.input_active_vectors_info.name == 'vectors_points'
        assert alg.scale_mode == 'DataScalingOff'
        go.reset()

        # point orient with point scale
        sphere.glyph(scale='arr_points', orient='vectors_points')
        alg = InterrogateVTKGlyph3D(go.latest_algorithm)
        assert alg.input_active_scalars_info.name == 'arr_points'
        assert alg.input_active_vectors_info.name == 'vectors_points'
        assert alg.scale_mode == 'ScaleByScalar'
        go.reset()

        # point orient with point scale and tolerance
        sphere.glyph(scale='arr_points', orient='vectors_points', tolerance=0.05)
        alg = InterrogateVTKGlyph3D(go.latest_algorithm)
        assert alg.input_active_scalars_info.name == 'arr_points'
        assert alg.input_active_vectors_info.name == 'vectors_points'
        assert alg.scale_mode == 'ScaleByScalar'
        go.reset()

        # point orient with point scale + factor
        sphere.glyph(scale='arr_points', orient='vectors_points', factor=5)
        alg = InterrogateVTKGlyph3D(go.latest_algorithm)
        assert alg.input_active_scalars_info.name == 'arr_points'
        assert alg.input_active_vectors_info.name == 'vectors_points'
        assert alg.scale_factor == 5

        # ambiguous point/cell prefers points
        sphere.glyph(scale='arr_both', orient='vectors_both')
        alg = InterrogateVTKGlyph3D(go.latest_algorithm)
        assert alg.input_active_scalars_info.name == 'arr_both'
        assert alg.input_active_vectors_info.name == 'vectors_both'
        # Test the length of the field and not the FieldAssociation
        # because the vtkGlyph3D filter takes POINT data
        assert len(alg.input_data_object.active_scalars) == sphere.n_cells
        assert len(alg.input_data_object.active_scalars) == sphere.n_cells

        # no fields selected uses active
        sphere.set_active_scalars('active_arr_points')
        sphere.set_active_vectors('active_vectors_points')
        sphere.glyph(scale=True, orient=True)
        alg = InterrogateVTKGlyph3D(go.latest_algorithm)
        assert alg.input_active_scalars_info.name == 'active_arr_points'
        assert alg.input_active_vectors_info.name == 'active_vectors_points'


def test_glyph_orient_and_scale():
    grid = pv.ImageData(dimensions=(1, 1, 1))
    geom = pv.Line()
    scale = 10.0
    orient = np.array([[0.0, 0.0, 1.0]])
    grid['z_axis'] = orient * scale
    glyph1 = grid.glyph(geom=geom, orient='z_axis', scale='z_axis')
    glyph2 = grid.glyph(geom=geom, orient=False, scale='z_axis')
    glyph3 = grid.glyph(geom=geom, orient='z_axis', scale=False)
    glyph4 = grid.glyph(geom=geom, orient=False, scale=False)
    assert glyph1.bounds.z_min == geom.bounds.x_min * scale
    assert glyph1.bounds.z_max == geom.bounds.x_max * scale
    assert glyph2.bounds.x_min == geom.bounds.x_min * scale
    assert glyph2.bounds.x_max == geom.bounds.x_max * scale
    assert glyph3.bounds.z_min == geom.bounds.x_min
    assert glyph3.bounds.z_max == geom.bounds.x_max
    assert glyph4.bounds.x_min == geom.bounds.x_min
    assert glyph4.bounds.x_max == geom.bounds.x_max


@pytest.mark.parametrize('tolerance', [None, 0.0])
@pytest.mark.parametrize('orient', [False, True])
@pytest.mark.parametrize('association', ['point', 'cell'])
def test_glyph_scale_by_vector_without_orient(association, orient, tolerance):
    grid = pv.ImageData(dimensions=(2, 2, 2))
    geom = pv.Line()
    n_values = grid.n_points if association == 'point' else grid.n_cells
    data = getattr(grid, f'{association}_data')
    data['z_axis'] = np.tile([0.0, 0.0, 10.0], (n_values, 1))
    if orient:
        # A second vector array makes the default orient ambiguous and unused
        data['y_axis'] = np.tile([0.0, 3.0, 0.0], (n_values, 1))
    grid.set_active_vectors(None)

    if orient:
        with pytest.warns(UserWarning, match='Multiple vector-like'):
            glyph = grid.glyph(geom=geom, orient=True, scale='z_axis', tolerance=tolerance)
    else:
        glyph = grid.glyph(geom=geom, orient=False, scale='z_axis', tolerance=tolerance)
    centers = grid.points if association == 'point' else grid.cell_centers().points
    assert np.isclose(glyph.bounds.x_min, centers[:, 0].min() + geom.bounds.x_min * 10.0)
    assert np.isclose(glyph.bounds.x_max, centers[:, 0].max() + geom.bounds.x_max * 10.0)


@pytest.mark.parametrize('n_components', [2, 4])
def test_glyph_scale_ignores_non_vector_array(n_components):
    grid = pv.ImageData(dimensions=(2, 2, 2))
    geom = pv.Line()
    grid.point_data['data'] = np.full((grid.n_points, n_components), 10.0)

    glyph = grid.glyph(geom=geom, orient=False, scale='data')
    assert glyph.bounds == grid.glyph(geom=geom, orient=False, scale=False).bounds


@pytest.mark.parametrize('association', ['point', 'cell'])
def test_glyph_does_not_modify_input_active_arrays(association):
    grid = pv.ImageData(dimensions=(3, 3, 3))
    n_values = grid.n_points if association == 'point' else grid.n_cells
    data = getattr(grid, f'{association}_data')
    data['scale'] = np.arange(n_values, dtype=float)
    data['orient'] = np.ones((n_values, 3))
    grid.set_active_scalars(None)
    grid.set_active_vectors(None)

    by_name = grid.glyph(scale='scale', orient='orient')
    assert grid.active_scalars_name is None
    assert grid.active_vectors_name is None
    assert by_name.active_scalars_name == 'scale'

    del data['scale']
    grid.set_active_vectors(None)
    grid.glyph()
    assert grid.active_scalars_name is None
    assert grid.active_vectors_name is None


@pytest.mark.parametrize('color_mode', ['scale', 'scalar', 'vector'])
def test_glyph_color_mode(sphere, color_mode):
    # define vector data
    sphere.point_data['velocity'] = sphere.points[:, [1, 0, 2]] * [-1, 1, 0]
    sphere.glyph(color_mode=color_mode)


def test_glyph_raises(sphere):
    with pytest.raises(ValueError, match="color_mode 'foo' is not valid"):
        sphere.glyph(color_mode='foo', scale=False, orient=False)


@pytest.fixture
def connected_datasets():
    # This is similar to the datasets fixture, but the PolyData is fully connected
    return [
        examples.load_uniform(),  # ImageData
        examples.load_rectilinear(),  # RectilinearGrid
        examples.load_hexbeam(),  # UnstructuredGrid
        pv.Sphere(),  # PolyData
        examples.load_structured(),  # StructuredGrid
    ]


@pytest.fixture
def foot_bones() -> pv.PolyData:
    return examples.download_foot_bones()


@pytest.fixture
def connected_datasets_single_disconnected_cell(connected_datasets):
    # Create datasets of MultiBlocks with either 'point' or 'cell' scalar
    # data, where a single cell (or its points) has a completely different
    # scalar value to all other cells in the dataset
    for i, dataset in enumerate(connected_datasets):
        dataset.clear_data()
        dataset_composite = pv.MultiBlock()
        single_cell_id = dataset.n_cells - 1
        single_cell_point_ids = dataset.get_cell(single_cell_id).point_ids
        for association in ['point', 'cell']:
            # Add copy as block
            dataset_copy = dataset.copy()
            dataset_composite[association] = dataset_copy

            # Make scalar data such that values for a single cell or its points
            # fall outside of the extraction range

            if association == 'point':
                num_scalars = dataset_copy.n_points
                node_dataset = dataset_copy.point_data
                ids = single_cell_point_ids
            else:
                num_scalars = dataset_copy.n_cells
                node_dataset = dataset_copy.cell_data
                ids = single_cell_id

            # Assign non-zero floating point scalar data with range [-10, 10]
            # which is intended to be extracted later
            scalar_data = np.linspace(-10, 10, num=num_scalars)
            node_dataset['data'] = scalar_data

            # Assign a totally different scalar value to the single node
            node_dataset['data'][ids] = -1000.0

        connected_datasets[i] = dataset_composite
    return connected_datasets


@pytest.mark.parametrize('dataset_index', list(range(5)))
@pytest.mark.parametrize(
    'extraction_mode',
    ['all', 'largest', 'specified', 'cell_seed', 'point_seed', 'closest'],
)
@pytest.mark.parametrize('label_regions', [True, False])
@pytest.mark.parametrize('scalar_range', [True, False])
def test_connectivity_inplace_and_output_type(
    datasets,
    dataset_index,
    extraction_mode,
    label_regions,
    scalar_range,
):
    # parameterize with label_regions and scalar_range as these parameters
    # have branches which may modify input/input type
    dataset = datasets[dataset_index]

    # ensure we have scalars and set a restricted range
    if scalar_range:
        if len(dataset.array_names) == 0:
            dataset.point_data['data'] = np.arange(0, dataset.n_points)
        pv.set_default_active_scalars(dataset)
        scalar_range = [np.mean(dataset.active_scalars), np.max(dataset.active_scalars)]
    else:
        scalar_range = None

    common_args = dict(
        extraction_mode=extraction_mode,
        point_ids=0,
        cell_ids=0,
        region_ids=0,
        closest_point=(0, 0, 0),
        label_regions=label_regions,
        scalar_range=scalar_range,
    )
    conn = dataset.connectivity(inplace=False, **common_args)
    assert conn is not dataset

    # test correct output type
    if isinstance(dataset, pv.PolyData):
        assert isinstance(conn, pv.PolyData)
    else:
        assert isinstance(conn, pv.UnstructuredGrid)

    if isinstance(dataset, (pv.UnstructuredGrid, pv.PolyData)):
        assert dataset.connectivity(inplace=True, **common_args) is dataset
    else:
        match = f'Cannot update {type(dataset).__name__} in-place'
        with pytest.raises(TypeError, match=match):
            dataset.connectivity(inplace=True, **common_args)


@pytest.mark.parametrize('method', ['connectivity', 'extract_largest'])
@pytest.mark.parametrize(
    'load',
    [
        examples.load_uniform,
        examples.load_rectilinear,
        examples.load_structured,
        examples.load_explicit_structured,
    ],
)
def test_connectivity_inplace_structured_raises(load, method):
    mesh = load()
    expected = mesh.copy()
    match = f'Cannot update {type(mesh).__name__} in-place, the output is UnstructuredGrid.'
    with pytest.raises(TypeError, match=match):
        getattr(mesh, method)(inplace=True)
    assert mesh == expected


@pytest.mark.parametrize('method', ['connectivity', 'extract_largest'])
@pytest.mark.parametrize('load', [examples.load_airplane, examples.load_hexbeam])
def test_connectivity_inplace_returns_self(load, method):
    mesh = load()
    expected = getattr(mesh, method)()
    assert getattr(mesh, method)(inplace=True) is mesh
    assert mesh == expected


@pytest.mark.parametrize('dataset_index', list(range(5)))
@pytest.mark.parametrize(
    'extraction_mode',
    ['all', 'largest', 'specified', 'cell_seed', 'point_seed', 'closest'],
)
def test_connectivity_label_regions(datasets, dataset_index, extraction_mode):
    # the connectivity filter is known to output incorrectly sized scalars
    # test all modes and datasets for correct scalar size
    dataset = datasets[dataset_index]
    common_args = dict(
        extraction_mode=extraction_mode,
        point_ids=0,
        cell_ids=0,
        region_ids=0,
        closest_point=(0, 0, 0),
    )
    conn = dataset.connectivity(**common_args, label_regions=True)
    assert 'RegionId' in conn.point_data.keys()
    assert 'RegionId' in conn.cell_data.keys()

    expected_cell_scalars_size = conn.n_cells
    actual_cell_scalars_size = conn.cell_data['RegionId'].size
    assert expected_cell_scalars_size == actual_cell_scalars_size

    expected_point_scalars_size = conn.n_points
    actual_point_scalars_size = conn.point_data['RegionId'].size
    assert expected_point_scalars_size == actual_point_scalars_size

    # test again but without labels
    active_scalars_info = dataset.active_scalars_info
    conn = dataset.connectivity(**common_args, label_regions=False)
    assert 'RegionId' not in conn.point_data.keys()
    assert 'RegionId' not in conn.cell_data.keys()

    assert conn.n_cells == expected_cell_scalars_size
    assert conn.n_points == expected_point_scalars_size

    # test previously active scalars are restored
    assert conn.active_scalars_info[0] == active_scalars_info[0]
    assert conn.active_scalars_info[1] == active_scalars_info[1]


def test_connectivity_raises(
    connected_datasets_single_disconnected_cell,
):
    dataset: pv.DataSet = connected_datasets_single_disconnected_cell[0]['point']

    with pytest.raises(TypeError, match='Object arrays are not supported'):
        dataset.connectivity(scalar_range=dataset)

    with pytest.raises(ValueError, match='Scalar range has shape'):
        dataset.connectivity(scalar_range=[1, 2, 3])

    with pytest.raises(ValueError, match='Scalar range has shape'):
        dataset.connectivity(scalar_range=np.array([[1, 2], [3, 4]]))

    with pytest.raises(ValueError, match='must be sorted in ascending order'):
        dataset.connectivity(scalar_range=[1, 0])

    with pytest.raises(ValueError, match='`scalars` is only used when `scalar_range`'):
        dataset.connectivity(scalars='data')

    with pytest.raises(ValueError, match="extraction_mode 'foo' is not valid"):
        dataset.connectivity(extraction_mode='foo')

    with pytest.raises(ValueError, match='`closest_point` must be specified'):
        dataset.connectivity(extraction_mode='closest')

    with pytest.raises(ValueError, match='`point_ids` must be specified'):
        dataset.connectivity(extraction_mode='point_seed')

    with pytest.raises(ValueError, match='`cell_ids` must be specified'):
        dataset.connectivity(extraction_mode='cell_seed')

    with pytest.raises(ValueError, match='`region_ids` must be specified'):
        dataset.connectivity(extraction_mode='specified')

    with pytest.raises(IndexError, match='Index -1 is out of bounds'):
        dataset.connectivity(extraction_mode='cell_seed', cell_ids=[-1, 2])

    with pytest.raises(IndexError, match=f'out of bounds for a mesh with {dataset.n_cells} cells'):
        dataset.connectivity(extraction_mode='cell_seed', cell_ids=dataset.n_cells)

    with pytest.raises(
        IndexError, match=f'out of bounds for a mesh with {dataset.n_points} points'
    ):
        dataset.connectivity(extraction_mode='point_seed', point_ids=dataset.n_points)

    with pytest.raises(ValueError, match='region_ids values must all be greater than'):
        dataset.connectivity(extraction_mode='specified', region_ids=[-1, 2])

    with pytest.raises(ValueError, match='closest_point has shape'):
        dataset.connectivity(extraction_mode='closest', closest_point=(0, 0))

    with pytest.raises(ValueError, match='cell_ids has shape'):
        dataset.connectivity(extraction_mode='cell_seed', cell_ids=[[0, 1], [2, 3]])

    with pytest.raises(ValueError, match='point_ids has shape'):
        dataset.connectivity(extraction_mode='point_seed', point_ids=[[0, 1], [2, 3]])

    with pytest.raises(ValueError, match="region_assignment_mode 'bar' is not valid"):
        dataset.connectivity(extraction_mode='all', region_assignment_mode='bar')


@pytest.mark.parametrize('extraction_mode', ['all', 'specified'])
def test_connectivity_polydata_output_type_full_selection(extraction_mode):
    # Selecting every cell must still return PolyData
    mesh = pv.Sphere(center=(-4, 0, 0), phi_resolution=8, theta_resolution=8) + pv.Sphere(
        phi_resolution=6, theta_resolution=6
    )
    mesh['data'] = mesh.points[:, 1]

    kwargs = (
        dict(scalar_range=mesh.get_data_range('data'))
        if extraction_mode == 'all'
        else dict(region_ids=[0, 1])
    )
    conn = mesh.connectivity(extraction_mode, **kwargs)
    assert isinstance(conn, pv.PolyData)
    assert conn.n_cells == mesh.n_cells
    assert mesh.connectivity(extraction_mode, inplace=True, **kwargs) is mesh


def _assert_region_ids(conn, *, label_regions):
    """Assert the region id arrays fit the mesh, or are absent when not requested."""
    if label_regions:
        assert conn.point_data['RegionId'].size == conn.n_points
        assert conn.cell_data['RegionId'].size == conn.n_cells
        assert conn.active_scalars_name == 'RegionId'
        assert conn.active_scalars_info.association == pv.FieldAssociation.POINT
    else:
        assert 'RegionId' not in conn.point_data
        assert 'RegionId' not in conn.cell_data


@pytest.mark.parametrize('cast_to_ugrid', [True, False])
def test_rebuild_point_region_ids(cast_to_ugrid):
    mesh = pv.Sphere(center=(-4, 0, 0), phi_resolution=10, theta_resolution=10) + pv.Sphere(
        phi_resolution=8, theta_resolution=8
    )
    conn = (
        mesh.cast_to_unstructured_grid().connectivity() if cast_to_ugrid else mesh.connectivity()
    )
    expected = np.array(conn.point_data['RegionId'])
    assert len(np.unique(expected)) == 2

    conn.point_data.pop('RegionId')
    _rebuild_point_region_ids(conn)
    assert np.array_equal(conn.point_data['RegionId'], expected)
    assert conn.point_data['RegionId'].dtype == conn.cell_data['RegionId'].dtype


def test_rebuild_point_region_ids_keeps_unusable_cell_ids():
    mesh = pv.Sphere(phi_resolution=6, theta_resolution=6).connectivity()
    mesh.point_data.pop('RegionId')

    oversized = convert_array(np.zeros(mesh.n_cells + 1, dtype=int), name='RegionId')
    mesh.GetCellData().AddArray(oversized)
    _rebuild_point_region_ids(mesh)
    assert 'RegionId' not in mesh.point_data

    mesh.GetCellData().RemoveArray('RegionId')
    _rebuild_point_region_ids(mesh)
    assert 'RegionId' not in mesh.point_data


@pytest.mark.parametrize(
    ('extraction_mode', 'kwargs'),
    [
        ('all', {}),
        ('largest', {}),
        ('specified', dict(region_ids=[0, 1])),
        ('cell_seed', dict(cell_ids=[0])),
        ('point_seed', dict(point_ids=[0])),
        ('closest', dict(closest_point=(0.0, 0.0, 0.0))),
    ],
)
@pytest.mark.parametrize('label_regions', [True, False])
def test_connectivity_cell_scalars(extraction_mode, kwargs, label_regions):
    mesh = pv.Sphere(center=(-4, 0, 0), phi_resolution=8, theta_resolution=8) + pv.Sphere(
        phi_resolution=6, theta_resolution=6
    )
    mesh.cell_data['cdata'] = mesh.cell_centers().points[:, 1]
    mesh.set_active_scalars('cdata')
    before = sorted(mesh.array_names)

    conn = mesh.connectivity(
        extraction_mode, scalar_range=[-0.2, 0.2], label_regions=label_regions, **kwargs
    )

    assert _CONNECTIVITY_SCALARS not in conn.array_names
    assert 'cdata' in conn.cell_data
    assert sorted(mesh.array_names) == before


def test_connectivity_scalars():
    mesh = pv.Sphere(phi_resolution=8, theta_resolution=8)
    mesh.point_data['low'] = mesh.points[:, 1]
    mesh.point_data['high'] = mesh.points[:, 1] + 10
    mesh.set_active_scalars('low')

    named = mesh.connectivity('all', scalar_range=[9.0, 11.0], scalars='high')
    active = mesh.connectivity('all', scalar_range=[9.0, 11.0])

    assert named.n_cells == mesh.n_cells
    assert active.n_cells == 0


@pytest.mark.parametrize('extraction_mode', ['cell_seed', 'point_seed'])
def test_connectivity_seed_bool_mask(extraction_mode):
    mesh = pv.Sphere(center=(-4, 0, 0), phi_resolution=8, theta_resolution=8) + pv.Sphere(
        phi_resolution=6, theta_resolution=6
    )
    n_items = mesh.n_cells if extraction_mode == 'cell_seed' else mesh.n_points
    mask = np.zeros(n_items, dtype=bool)
    mask[-1] = True
    key = 'cell_ids' if extraction_mode == 'cell_seed' else 'point_ids'

    from_mask = mesh.connectivity(extraction_mode, **{key: mask})
    from_ids = mesh.connectivity(extraction_mode, **{key: [n_items - 1]})
    assert from_mask.n_cells == from_ids.n_cells
    assert from_mask.n_cells < mesh.n_cells


@pytest.mark.parametrize('extraction_mode', ['specified', 'cell_seed', 'point_seed'])
@pytest.mark.parametrize('label_regions', [True, False])
def test_connectivity_empty_output(extraction_mode, label_regions):
    mesh = pv.Sphere(phi_resolution=6, theta_resolution=6)
    kwargs = {
        'specified': dict(region_ids=[99]),
        'cell_seed': dict(cell_ids=[]),
        'point_seed': dict(point_ids=[]),
    }[extraction_mode]

    conn = mesh.connectivity(extraction_mode, label_regions=label_regions, **kwargs)
    assert conn.n_cells == 0
    assert conn.n_points == 0
    _assert_region_ids(conn, label_regions=label_regions)


@pytest.mark.parametrize(
    ('extraction_mode', 'keeps_seed_cells'),
    [
        ('all', False),
        ('largest', True),
        ('specified', False),
        ('cell_seed', True),
        ('point_seed', True),
        ('closest', False),
    ],
)
@pytest.mark.parametrize('label_regions', [True, False])
def test_connectivity_empty_scalar_range(extraction_mode, keeps_seed_cells, label_regions):
    # Modes which are not filtered beforehand keep cells with no point in the range
    mesh = pv.Sphere(phi_resolution=8, theta_resolution=8)
    mesh.point_data['data'] = mesh.points[:, 1]
    kwargs = {
        'all': {},
        'largest': {},
        'specified': dict(region_ids=[0]),
        'cell_seed': dict(cell_ids=[0]),
        'point_seed': dict(point_ids=[0]),
        'closest': dict(closest_point=(0, 0, 0)),
    }[extraction_mode]

    conn = mesh.connectivity(
        extraction_mode,
        scalar_range=[10.0, 20.0],
        label_regions=label_regions,
        **kwargs,
    )
    if keeps_seed_cells:
        assert conn.n_cells > 0
    else:
        assert conn.n_cells == 0
    _assert_region_ids(conn, label_regions=label_regions)


@pytest.mark.parametrize('dataset_index', list(range(5)))
@pytest.mark.parametrize(
    'extraction_mode',
    ['all', 'largest', 'specified', 'cell_seed', 'point_seed', 'closest'],
)
@pytest.mark.parametrize('association', ['cell', 'point'])
def test_connectivity_scalar_range(
    connected_datasets_single_disconnected_cell,
    dataset_index,
    extraction_mode,
    association,
):
    dataset = connected_datasets_single_disconnected_cell[dataset_index][association]

    common_args = dict(
        extraction_mode=extraction_mode,
        point_ids=dataset.get_cell(0).point_ids[0],
        cell_ids=0,
        region_ids=0,
        closest_point=dataset.get_cell(0).points[0],
        label_regions=True,
    )

    # test a single cell is removed
    conn_no_range = dataset.connectivity(**common_args)
    conn_with_range = dataset.connectivity(**common_args, scalar_range=[-10, 10])
    assert conn_with_range.n_cells == conn_no_range.n_cells - 1

    # test no cells are removed
    conn_with_full_range = dataset.connectivity(
        **common_args,
        scalar_range=dataset.get_data_range(),
    )
    assert conn_with_full_range.n_cells == dataset.n_cells

    # test input scalars are passed to output
    assert len(conn_no_range.array_names) == 3  # ['data', 'RegionId', 'RegionId']
    assert len(conn_with_range.array_names) == 3
    assert len(conn_with_full_range.array_names) == 3


@pytest.mark.parametrize('region_assignment_mode', ['ascending', 'descending', 'unspecified'])
def test_connectivity_all(foot_bones: pv.PolyData, region_assignment_mode: str):
    conn = foot_bones.connectivity('all')
    assert conn.n_cells == foot_bones.n_cells

    # test correct labels
    conn = foot_bones.connectivity(
        'all',
        label_regions=True,
        region_assignment_mode=region_assignment_mode,
    )
    region_ids, counts = np.unique(conn.cell_data['RegionId'], return_counts=True)
    assert np.array_equal(region_ids, list(range(26)))

    n_cells = [
        598,
        586,
        392,
        360,
        228,
        212,
        154,
        146,
        146,
        146,
        134,
        134,
        134,
        126,
        124,
        74,
        66,
        60,
        60,
        60,
        48,
        46,
        46,
        46,
        46,
        32,
    ]

    if region_assignment_mode != 'unspecified':
        assert counts.tolist() == (
            n_cells[::-1] if region_assignment_mode == 'ascending' else n_cells
        )


def test_connectivity_largest(foot_bones):
    conn = foot_bones.connectivity('largest')
    assert conn.n_cells == 598

    # test correct labels
    conn = foot_bones.connectivity('largest', label_regions=True)
    region_ids, counts = np.unique(conn.cell_data['RegionId'], return_counts=True)
    assert region_ids == [0]
    assert counts == [598]


@pytest.mark.parametrize('region_assignment_mode', ['ascending', 'descending'])
def test_connectivity_specified(foot_bones: pv.PolyData, region_assignment_mode: str):
    # test all regions
    all_regions = list(range(26))
    conn = foot_bones.connectivity(
        'specified',
        region_ids=all_regions,
        region_assignment_mode=region_assignment_mode,
    )
    assert conn.n_cells == foot_bones.n_cells

    # test irrelevant region IDs
    test_regions = [*all_regions, 77, 99]
    conn = foot_bones.connectivity(
        'specified',
        test_regions,
        region_assignment_mode=region_assignment_mode,
    )
    assert conn.n_cells == foot_bones.n_cells

    # test some regions
    some_regions = [1, 2, 4, 5] if region_assignment_mode == 'descending' else [1, 5, 6, 10]
    expected_n_cells = (
        (586 + 392 + 228 + 212) if region_assignment_mode == 'descending' else (46 + 48 + 60 + 74)
    )
    conn = foot_bones.connectivity(
        'specified',
        some_regions,
        region_assignment_mode=region_assignment_mode,
    )
    assert conn.n_cells == expected_n_cells

    # test correct labels
    conn = foot_bones.connectivity(
        'specified',
        some_regions,
        label_regions=True,
        region_assignment_mode=region_assignment_mode,
    )
    region_ids = np.unique(conn.cell_data['RegionId'])
    assert np.array_equal(region_ids, [0, 1, 2, 3])

    n_cells = [
        conn.threshold([i] * 2, scalars='RegionId', preference='cell').n_cells for i in region_ids
    ]
    assert n_cells == (
        [586, 392, 228, 212] if region_assignment_mode == 'descending' else [46, 48, 60, 74]
    )


def test_connectivity_specified_warning(foot_bones: pv.PolyData):
    match = re.escape(
        'Using the `unspecified` region assignment mode with the `specified` extraction mode can be unintuitive. Ignore this warning if this was intentional'  # noqa: E501
    )
    with pytest.warns(UserWarning, match=match):
        foot_bones.connectivity('specified', region_assignment_mode='unspecified', region_ids=[0])


@pytest.mark.parametrize('dataset_index', list(range(5)))
def test_connectivity_specified_returns_empty(connected_datasets, dataset_index):
    dataset = connected_datasets[dataset_index]
    unused_region_id = 1
    conn = dataset.connectivity('specified', unused_region_id)
    assert conn.n_cells == 0
    assert conn.n_points == 0


def test_connectivity_point_seed(foot_bones):
    conn = foot_bones.connectivity('point_seed', point_ids=1598)
    assert conn.n_cells == 598
    conn = foot_bones.connectivity('point_seed', [1326, 1598])
    assert conn.n_cells == 598 + 360
    assert conn.n_points == 301 + 182

    # test correct labels
    conn = foot_bones.connectivity('point_seed', [1326, 1598], label_regions=True)
    region_ids, counts = np.unique(conn.cell_data['RegionId'], return_counts=True)
    assert np.array_equal(region_ids, [0, 1])
    assert np.array_equal(counts, [598, 360])


def test_connectivity_cell_seed(foot_bones):
    conn = foot_bones.connectivity('cell_seed', cell_ids=3122)
    assert conn.n_cells == 598
    assert conn.n_points == 301
    conn = foot_bones.connectivity('cell_seed', [2588, 3122])
    assert conn.n_cells == 598 + 360
    assert conn.n_points == 301 + 182

    # test correct labels
    conn = foot_bones.connectivity('point_seed', [1326, 1598], label_regions=True)
    region_ids, counts = np.unique(conn.cell_data['RegionId'], return_counts=True)
    assert np.array_equal(region_ids, [0, 1])
    assert np.array_equal(counts, [598, 360])


def test_connectivity_closest_point(foot_bones):
    conn = foot_bones.connectivity('closest', closest_point=(-3.5, -0.5, -0.5))
    assert conn.n_cells == 598
    assert conn.n_points == 301
    conn = foot_bones.connectivity('closest', (-1.5, -0.5, 0.05))
    assert conn.n_cells == 360
    assert conn.n_points == 182

    # test correct labels
    conn = foot_bones.connectivity('closest', (-3.5, -0.5, -0.5), label_regions=True)
    region_ids, counts = np.unique(conn.cell_data['RegionId'], return_counts=True)
    assert region_ids == [0]
    assert counts == [598]


@pytest.mark.parametrize('name', ['connectivity', 'extract_largest', 'split_bodies'])
def test_connectivity_pointset_raises(pointset, name):
    expected = pointset.copy()
    with pytest.raises(pv.PointSetCellOperationError, match='PointSets contain no cells'):
        getattr(pointset, name)()
    assert pointset == expected
    # The same points with vertex cells are supported
    assert not getattr(pointset.cast_to_poly_points(), name)().is_empty


def test_split_bodies():
    # Load a simple example mesh
    dataset = examples.load_uniform()
    dataset.set_active_scalars('Spatial Cell Data')
    threshed = dataset.threshold_percent([0.15, 0.50], invert=True, progress_bar=True)

    bodies = threshed.split_bodies(progress_bar=True)

    volumes = [518.0, 35.0]
    assert len(volumes) == bodies.n_blocks
    for i, body in enumerate(bodies):
        assert np.allclose(body.volume, volumes[i], rtol=0.1)


def test_warp_by_scalar():
    data = examples.load_uniform()
    warped = data.warp_by_scalar(progress_bar=True)
    assert data.n_points == warped.n_points
    warped = data.warp_by_scalar(scale_factor=3, progress_bar=True)
    assert data.n_points == warped.n_points
    warped = data.warp_by_scalar(normal=[1, 1, 3], progress_bar=True)
    assert data.n_points == warped.n_points
    # Test in place!
    foo = examples.load_hexbeam()
    foo.point_data.active_scalars_name = 'sample_point_scalars'
    warped = foo.warp_by_scalar(progress_bar=True)
    foo.warp_by_scalar(inplace=True, progress_bar=True)
    assert np.allclose(foo.points, warped.points)


def test_warp_by_vector():
    # Test when inplace=False (default)
    data = examples.load_sphere_vectors()
    warped = data.warp_by_vector(progress_bar=True)
    assert data.n_points == warped.n_points
    assert not np.allclose(data.points, warped.points)
    warped = data.warp_by_vector(factor=3, progress_bar=True)
    assert data.n_points == warped.n_points
    assert not np.allclose(data.points, warped.points)
    # Test when inplace=True
    foo = examples.load_sphere_vectors()
    warped = foo.warp_by_vector(progress_bar=True)
    foo.warp_by_vector(inplace=True, progress_bar=True)
    assert np.allclose(foo.points, warped.points)


def test_warp_by_scalar_does_not_modify_input_active_scalars(sphere):
    sphere.clear_data()
    sphere.point_data['data'] = np.arange(sphere.n_points, dtype=float)
    sphere.set_active_scalars(None)

    warped = sphere.warp_by_scalar()
    assert sphere.active_scalars_name is None
    assert warped.active_scalars_name == 'data'
    assert not np.allclose(warped.points, sphere.points)

    sphere.warp_by_scalar(inplace=True)
    assert sphere.active_scalars_name == 'data'
    assert np.allclose(sphere.points, warped.points)


def test_warp_by_vector_does_not_modify_input_active_vectors(sphere):
    sphere.clear_data()
    sphere.point_data['data'] = np.ones((sphere.n_points, 3))
    sphere.set_active_scalars(None)
    sphere.set_active_vectors(None)

    warped = sphere.warp_by_vector()
    assert sphere.active_vectors_name is None
    assert warped.active_vectors_name == 'data'
    assert np.allclose(warped.points, sphere.points + 1.0)

    sphere.warp_by_vector(inplace=True)
    assert sphere.active_vectors_name == 'data'
    assert np.allclose(sphere.points, warped.points)


def test_invalid_warp_scalar(sphere):
    sphere['cellscalars'] = np.random.default_rng().random(sphere.n_cells)
    sphere.point_data.clear()
    sphere.set_active_scalars(None)
    with pytest.raises(TypeError):
        sphere.warp_by_scalar()
    assert sphere.active_scalars_name is None


def test_invalid_warp_scalar_inplace(uniform):
    with pytest.raises(TypeError):
        uniform.warp_by_scalar(inplace=True, progress_bar=True)


def test_invalid_warp_vector(sphere):
    # bad vectors
    sphere.point_data['Normals'] = np.empty((sphere.n_points, 2))
    with pytest.raises(ValueError):  # noqa: PT011
        sphere.warp_by_vector('Normals')

    # no vectors
    sphere.point_data.clear()
    with pytest.raises(ValueError):  # noqa: PT011
        sphere.warp_by_vector()


def test_delaunay_3d():
    data = examples.load_uniform().threshold_percent(30, progress_bar=True)
    result = data.delaunay_3d()
    assert np.any(result.points)


@pytest.mark.parametrize(
    'grid',
    [
        pv.ImageData(dimensions=(3, 3, 3)),
        pv.RectilinearGrid(np.arange(3.0), np.arange(3.0), np.arange(3.0)),
    ],
    ids=['ImageData', 'RectilinearGrid'],
)
def test_delaunay_3d_grid(grid):
    result = grid.delaunay_3d()
    assert isinstance(result, pv.UnstructuredGrid)
    assert result.n_cells > 0


def test_smooth(uniform):
    surf = uniform.extract_surface(algorithm=None).clean()
    smoothed = surf.smooth()

    # expect mesh is smoothed, raising mean curvature since it is more "spherelike"
    assert smoothed.triangulate().curvature().mean() > surf.triangulate().curvature().mean()

    smooth_inplace = surf.smooth(inplace=True)
    assert np.allclose(surf.points, smoothed.points)
    assert np.allclose(smooth_inplace.points, smoothed.points)


def test_smooth_taubin(uniform):
    surf = uniform.extract_surface(algorithm=None).clean()
    smoothed = surf.smooth_taubin()

    # expect mesh is smoothed, raising mean curvature since it is more "spherelike"
    assert smoothed.triangulate().curvature().mean() > surf.triangulate().curvature().mean()

    # while volume is maintained
    assert np.isclose(smoothed.volume, surf.volume, rtol=0.01)

    smooth_inplace = surf.smooth_taubin(inplace=True)
    assert np.allclose(surf.points, smoothed.points)
    assert np.allclose(smooth_inplace.points, smoothed.points)


@pytest.mark.needs_vtk_version(9, 4)
@pytest.mark.parametrize('window_function', ['blackman', 'hamming', 'hanning', 'nuttall'])
def test_smooth_taubin_window_function(ant, window_function):
    smoothed = ant.smooth_taubin(window_function=window_function)

    assert smoothed.n_points == ant.n_points
    assert smoothed.n_cells == ant.n_cells


@pytest.mark.needs_vtk_version(9, 4)
def test_smooth_taubin_window_function_default(ant):
    smoothed_default = ant.smooth_taubin()
    smoothed_nuttall = ant.smooth_taubin(window_function='nuttall')

    assert np.allclose(smoothed_default.points, smoothed_nuttall.points)


@pytest.mark.needs_vtk_version(9, 4)
def test_smooth_taubin_invalid_window_function(ant):
    match = re.escape(
        "Invalid window_function 'invalid'. Expected one of: blackman, hamming, hanning, nuttall."
    )
    with pytest.raises(ValueError, match=match):
        ant.smooth_taubin(window_function='invalid')


@pytest.mark.needs_vtk_version(less_than=(9, 4))
def test_smooth_taubin_window_function_vtk_version(ant):
    match = '`window_function` requires VTK 9.4.0 or later.'
    with pytest.raises(pv.VTKVersionError, match=match):
        ant.smooth_taubin(window_function='nuttall')


@pytest.mark.parametrize('integration_direction', ['forward', 'backward', 'both'])
def test_streamlines_dir(uniform_vec, integration_direction):
    stream = uniform_vec.streamlines(
        'vectors',
        integration_direction=integration_direction,
        progress_bar=True,
    )
    assert all([stream.n_points, stream.n_cells])


@pytest.mark.parametrize(
    ('integration_direction', 'expected'),
    [('FORWARD', 'forward'), ('BACK', 'backward'), (' Both ', 'both')],
)
def test_streamlines_dir_normalized(integration_direction, expected):
    mesh = pv.ImageData(dimensions=(10, 10, 10))
    vectors = np.zeros((mesh.n_points, 3))
    vectors[:, 0] = 1
    mesh['vectors'] = vectors
    source = pv.PolyData([[4.5, 4.5, 4.5]])

    def x_bounds(direction):
        stream = mesh.streamlines_from_source(source, 'vectors', integration_direction=direction)
        return stream.bounds.x_min, stream.bounds.x_max

    forward, backward, both = x_bounds('forward'), x_bounds('backward'), x_bounds('both')
    assert len({forward, backward, both}) == 3
    expected_bounds = {'forward': forward, 'backward': backward, 'both': both}[expected]
    assert x_bounds(integration_direction) == expected_bounds


@pytest.mark.parametrize('integrator_type', [2, 4, 45])
def test_streamlines_type(uniform_vec, integrator_type):
    stream = uniform_vec.streamlines('vectors', integrator_type=integrator_type, progress_bar=True)
    assert all([stream.n_points, stream.n_cells])


@pytest.mark.parametrize('interpolator_type', ['point', 'cell'])
def test_streamlines_cell_point(uniform_vec, interpolator_type):
    stream = uniform_vec.streamlines(
        'vectors',
        interpolator_type=interpolator_type,
        progress_bar=True,
    )
    assert all([stream.n_points, stream.n_cells])


def test_streamlines_return_source(uniform_vec):
    stream, src = uniform_vec.streamlines(
        'vectors',
        return_source=True,
        pointa=(0.0, 0.0, 0.0),
        pointb=(1.1, 1.1, 0.1),
        progress_bar=True,
    )
    assert isinstance(src, pv.DataSet)
    assert all([stream.n_points, stream.n_cells, src.n_points])


def test_streamlines_start_position(uniform_vec):
    stream = uniform_vec.streamlines('vectors', start_position=(0.5, 0.0, 0.0), progress_bar=True)

    assert all([stream.n_points, stream.n_cells])


def test_streamlines_max_length():
    # mesh that is 50x50x50 length units in size
    mesh = pv.ImageData(dimensions=(6, 6, 6), spacing=(10, 10, 10))

    vel = np.zeros((mesh.n_points, 3))
    vel[:, 0] = 1
    mesh['vel'] = vel

    for step_unit in ('cl', 'l'):
        # First show that the default integrates to near the end of the domain.
        # Use max_step_length to limit error near end of domain.
        stream = mesh.streamlines(
            vectors='vel',
            start_position=(0, 0, 0),
            integration_direction='forward',
            step_unit=step_unit,
            max_step_length=0.1,
        )
        # It doesn't identify edge of domain, and just stops at last point inside domain.
        # Check that is ended reasonably close to edge of domain.
        assert stream.length > 45

        # Next show that the max_length is satisfied
        stream = mesh.streamlines(
            vectors='vel',
            start_position=(0, 0, 0),
            integration_direction='forward',
            max_length=1,
            step_unit=step_unit,
        )
        assert np.isclose(stream.length, 1)


def test_streamlines_errors(uniform_vec):
    with pytest.raises(ValueError, match="integration_direction 'not valid' is not valid"):
        uniform_vec.streamlines('vectors', integration_direction='not valid')

    with pytest.raises(ValueError, match="integrator_type '42' is not valid"):
        uniform_vec.streamlines('vectors', integrator_type=42)

    with pytest.raises(ValueError, match="interpolator_type 'not valid' is not valid"):
        uniform_vec.streamlines('vectors', interpolator_type='not valid')

    with pytest.raises(ValueError, match="step_unit 'not valid' is not valid"):
        uniform_vec.streamlines('vectors', step_unit='not valid')

    with pytest.raises(ValueError):  # noqa: PT011
        uniform_vec.streamlines('vectors', pointa=(0, 0, 0))
    with pytest.raises(ValueError):  # noqa: PT011
        uniform_vec.streamlines('vectors', pointb=(0, 0, 0))


@pytest.mark.expect_vtk_output(
    'The update extent specified in the information',
    reason='the seed source requests an extent the input producer does not provide',
)
def test_streamlines_from_source(uniform_vec):
    vertices = np.array([[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0], [0, 0.5, 0]])
    source = pv.PolyData(vertices)
    stream = uniform_vec.streamlines_from_source(source, 'vectors', progress_bar=True)
    assert all([stream.n_points, stream.n_cells])

    source = pv.ImageData(dimensions=[5, 5, 5], spacing=[0.1, 0.1, 0.1], origin=[0, 0, 0])
    stream = uniform_vec.streamlines_from_source(source, 'vectors', progress_bar=True)
    assert all([stream.n_points, stream.n_cells])


@pytest.mark.parametrize(
    ('vectors', 'active'), [('vectors', None), ('vectors', 'other'), (None, None)]
)
def test_streamlines_from_source_does_not_modify_input_active_arrays(vectors, active):
    mesh = pv.ImageData(dimensions=(5, 5, 5))
    mesh['vectors'] = np.ones((mesh.n_points, 3))
    if active:
        mesh[active] = np.ones((mesh.n_points, 3))
    mesh.set_active_scalars(active)
    mesh.set_active_vectors(active)

    stream = mesh.streamlines_from_source(pv.PolyData([[1.0, 1.0, 1.0]]), vectors)
    assert mesh.active_scalars_name == active
    assert mesh.active_vectors_name == active
    assert stream.n_points


def test_streamlines_from_source_structured_grids():
    x, y, z = np.meshgrid(
        np.arange(-10, 10, 0.5), np.arange(-10, 10, 0.5), np.arange(-10, 10, 0.5)
    )
    mesh = pv.StructuredGrid(x, y, z)
    x2, y2, z2 = np.meshgrid(np.arange(-1, 1, 0.5), np.arange(-1, 1, 0.5), np.arange(-1, 1, 0.5))
    mesh2 = pv.StructuredGrid(x2, y2, z2)
    mesh['vectors'] = np.ones([mesh.n_points, 3])
    mesh.set_active_vectors('vectors')

    with pv.VtkErrorCatcher(raise_errors=True):
        stream = mesh.streamlines_from_source(mesh2)
    assert all([stream.n_points, stream.n_cells])


def mesh_2d_velocity():
    mesh = pv.Plane(i_resolution=100, j_resolution=100)
    velocity = np.zeros([mesh.n_points, 3])
    velocity[:, 0] = 1
    mesh['velocity'] = velocity
    mesh.set_active_vectors('velocity')
    return mesh


def test_streamlines_evenly_spaced_2d():
    mesh = mesh_2d_velocity()
    streams = mesh.streamlines_evenly_spaced_2D(progress_bar=True)
    assert all([streams.n_points, streams.n_cells])


def test_streamlines_evenly_spaced_2d_sep_dist_ratio():
    mesh = mesh_2d_velocity()
    streams = mesh.streamlines_evenly_spaced_2D(separating_distance_ratio=0.1, progress_bar=True)
    assert all([streams.n_points, streams.n_cells])


def test_streamlines_evenly_spaced_2d_start_position():
    mesh = mesh_2d_velocity()
    streams = mesh.streamlines_evenly_spaced_2D(start_position=(-0.1, 0.1, 0.0), progress_bar=True)
    assert all([streams.n_points, streams.n_cells])


def test_streamlines_evenly_spaced_2d_vectors():
    mesh = mesh_2d_velocity()
    mesh.set_active_vectors(None)
    streams = mesh.streamlines_evenly_spaced_2D(vectors='velocity', progress_bar=True)
    assert all([streams.n_points, streams.n_cells])


@pytest.mark.parametrize(
    ('vectors', 'active'), [('velocity', None), ('velocity', 'Normals'), (None, None)]
)
def test_streamlines_evenly_spaced_2d_does_not_modify_input_active_arrays(vectors, active):
    mesh = mesh_2d_velocity()
    if active is None:
        del mesh.point_data['Normals']
    mesh.set_active_scalars(active)
    mesh.set_active_vectors(active)

    streams = mesh.streamlines_evenly_spaced_2D(vectors=vectors)
    assert mesh.active_scalars_name == active
    assert mesh.active_vectors_name == active
    assert streams.n_points


def test_streamlines_evenly_spaced_2d_integrator_type():
    mesh = mesh_2d_velocity()
    streams = mesh.streamlines_evenly_spaced_2D(integrator_type=4, progress_bar=True)
    assert all([streams.n_points, streams.n_cells])


def test_streamlines_evenly_spaced_2d_interpolator_type():
    mesh = mesh_2d_velocity()
    streams = mesh.streamlines_evenly_spaced_2D(interpolator_type='cell', progress_bar=True)
    assert all([streams.n_points, streams.n_cells])


def test_streamlines_evenly_spaced_2d_errors():
    mesh = mesh_2d_velocity()

    with pytest.raises(ValueError, match="integrator_type '45' is not valid"):
        mesh.streamlines_evenly_spaced_2D(integrator_type=45)

    with pytest.raises(ValueError, match="interpolator_type 'not valid' is not valid"):
        mesh.streamlines_evenly_spaced_2D(interpolator_type='not valid')

    with pytest.raises(ValueError, match="step_unit 'not valid' is not valid"):
        mesh.streamlines_evenly_spaced_2D(step_unit='not valid')

    with pytest.raises(ValueError, match='requires a 2D dataset in the XY plane'):
        mesh.rotate_x(45).streamlines_evenly_spaced_2D()


@pytest.mark.parametrize('interpolator_type', ['point', 'cell'])
@pytest.mark.parametrize('vectors', ['vectors', None])
def test_streamlines_evenly_spaced_2d_cell_vectors(vectors, interpolator_type):
    direction = [1.0, 0.5, 0.0]
    mesh = pv.ImageData(dimensions=(11, 11, 1))
    mesh.cell_data['vectors'] = np.tile(direction, (mesh.n_cells, 1))

    streams = mesh.streamlines_evenly_spaced_2D(
        vectors, start_position=(5, 5, 0), interpolator_type=interpolator_type
    )
    assert streams.n_lines > 0
    assert np.allclose(streams.point_data['vectors'], direction)
    segments = np.diff(streams.get_cell(0).points, axis=0)
    assert np.allclose(np.cross(segments, direction), 0.0, atol=1e-6)
    assert mesh.active_vectors_name is None


def test_streamlines_evenly_spaced_2d_named_cell_vectors():
    mesh = mesh_2d_velocity()
    direction = [0.0, 1.0, 0.0]
    mesh.cell_data['cell_velocity'] = np.tile(direction, (mesh.n_cells, 1))

    streams = mesh.streamlines_evenly_spaced_2D('cell_velocity')
    assert streams.n_lines > 0
    assert np.allclose(streams.point_data['cell_velocity'], direction)
    assert mesh.active_vectors_name == 'velocity'


def test_streamlines_evenly_spaced_2d_prefers_point_vectors():
    mesh = mesh_2d_velocity()
    expected = mesh.streamlines_evenly_spaced_2D('velocity')
    mesh.cell_data['velocity'] = np.tile([0.0, 1.0, 0.0], (mesh.n_cells, 1))

    streams = mesh.streamlines_evenly_spaced_2D('velocity')
    assert streams.n_lines > 0
    assert np.allclose(streams.points, expected.points)


@pytest.mark.expect_vtk_output(
    'Algorithm vtkEvenlySpacedStreamlines2D',
    reason='the filter supports xy-plane input only and fails on this one',
)
@pytest.mark.xfail
def test_streamlines_nonxy_plane():
    # streamlines_evenly_spaced_2D only works for xy plane datasets
    # test here so that fixes in vtk can be caught
    mesh = mesh_2d_velocity()
    mesh.translate((0, 0, 1), inplace=True)  # move to z=1, xy plane
    streams = mesh.streamlines_evenly_spaced_2D(progress_bar=True)
    assert all([streams.n_points, streams.n_cells])


def test_sample_over_line():
    """Test that we get a sampled line."""
    name = 'values'

    line = pv.Line([0, 0, 0], [0, 0, 10], resolution=9)
    line[name] = np.linspace(0, 10, 10)

    sampled_line = line.sample_over_line([0, 0, 0.5], [0, 0, 1.5], resolution=2, progress_bar=True)

    expected_result = np.array([0.5, 1, 1.5])
    assert np.allclose(sampled_line[name], expected_result)
    assert name in sampled_line.array_names  # is name in sampled result

    # test no resolution
    sphere = pv.Sphere(center=(4.5, 4.5, 4.5), radius=4.5)
    sampled_from_sphere = sphere.sample_over_line([3, 1, 1], [-3, -1, -1], progress_bar=True)
    assert sampled_from_sphere.n_points == sphere.n_cells + 1
    # is sampled result a polydata object
    assert isinstance(sampled_from_sphere, pv.PolyData)


def test_plot_over_line(tmpdir):
    tmp_dir = tmpdir.mkdir('tmpdir')
    filename = str(tmp_dir.join('tmp.png'))
    mesh = examples.load_uniform()
    # Make two points to construct the line between
    a = [mesh.bounds.x_min, mesh.bounds.y_min, mesh.bounds.z_min]
    b = [mesh.bounds.x_max, mesh.bounds.y_max, mesh.bounds.z_max]
    mesh.plot_over_line(a, b, resolution=1000, show=False, progress_bar=True)
    # Test multicomponent
    mesh['foo'] = np.random.default_rng().random((mesh.n_cells, 3))
    mesh.plot_over_line(
        a,
        b,
        resolution=None,
        scalars='foo',
        title='My Stuff',
        ylabel='3 Values',
        show=False,
        fname=filename,
        progress_bar=True,
    )
    assert Path(filename).is_file()
    mesh.plot_over_line(
        a,
        b,
        resolution=None,
        scalars='foo',
        title='My Stuff',
        ylabel='Component 1',
        component=1,
        show=False,
        progress_bar=True,
    )
    # Test single-component scalars with a component selected
    mesh['bar'] = np.arange(mesh.n_cells)
    mesh.plot_over_line(
        a,
        b,
        resolution=None,
        scalars='bar',
        title='My Stuff',
        ylabel='Component 0',
        component=0,
        show=False,
        progress_bar=True,
    )
    # Should fail if scalar name does not exist
    with pytest.raises(KeyError):
        mesh.plot_over_line(
            a,
            b,
            resolution=None,
            scalars='invalid_array_name',
            title='My Stuff',
            ylabel='3 Values',
            show=False,
        )


def test_plot_over_line_component_errors():
    mesh = examples.load_uniform()
    mesh['foo'] = np.arange(mesh.n_cells * 3).reshape(mesh.n_cells, 3)
    a = [mesh.bounds.x_min, mesh.bounds.y_min, mesh.bounds.z_min]
    b = [mesh.bounds.x_max, mesh.bounds.y_max, mesh.bounds.z_max]

    with pytest.raises(TypeError, match='component must be None or an integer'):
        mesh.plot_over_line(a, b, scalars='foo', component=1.0, show=False)

    match = (
        'component must be nonnegative and less than the dimensionality of the scalars array: 3'
    )
    for component in [-1, 3]:
        with pytest.raises(ValueError, match=match):
            mesh.plot_over_line(a, b, scalars='foo', component=component, show=False)


def test_sample_over_multiple_lines():
    """Test that"""
    name = 'values'

    line = pv.Line([0, 0, 0], [0, 0, 10], resolution=9)
    line[name] = np.linspace(0, 10, 10)

    sampled_multiple_lines = line.sample_over_multiple_lines(
        [[0, 0, 0.5], [0, 0, 1], [0, 0, 1.5]],
        progress_bar=True,
    )

    expected_result = np.array([0.5, 1, 1.5])
    assert np.allclose(sampled_multiple_lines[name], expected_result)
    assert name in sampled_multiple_lines.array_names  # is name in sampled result


def test_sample_over_circular_arc():
    """Test that we get a circular arc."""
    name = 'values'

    uniform = examples.load_uniform()
    uniform[name] = uniform.points[:, 2]

    xmin = uniform.bounds.x_min
    xmax = uniform.bounds.x_max
    ymin = uniform.bounds.y_min
    zmin = uniform.bounds.z_min
    zmax = uniform.bounds.z_max
    pointa = [xmin, ymin, zmax]
    pointb = [xmax, ymin, zmin]
    center = [xmin, ymin, zmin]
    sampled_arc = uniform.sample_over_circular_arc(
        pointa=pointa, pointb=pointb, center=center, resolution=2, progress_bar=True
    )

    expected_result = zmin + (zmax - zmin) * np.sin([np.pi / 2.0, np.pi / 4.0, 0.0])
    assert np.allclose(sampled_arc[name], expected_result)
    assert name in sampled_arc.array_names  # is name in sampled result

    # test no resolution
    sphere = pv.Sphere(center=(4.5, 4.5, 4.5), radius=4.5)
    sampled_from_sphere = sphere.sample_over_circular_arc(
        pointa=[3, 1, 1],
        pointb=[-3, -1, -1],
        center=[0, 0, 0],
        progress_bar=True,
    )
    assert sampled_from_sphere.n_points == sphere.n_cells + 1

    # is sampled result a polydata object
    assert isinstance(sampled_from_sphere, pv.PolyData)


def test_sample_over_circular_arc_normal():
    """Test that we get a circular arc_normal."""
    name = 'values'

    uniform = examples.load_uniform()
    uniform[name] = uniform.points[:, 2]

    xmin = uniform.bounds.x_min
    ymin = uniform.bounds.y_min
    ymax = uniform.bounds.y_max
    zmin = uniform.bounds.z_min
    zmax = uniform.bounds.z_max
    normal = [xmin, ymax, zmin]
    polar = [xmin, ymin, zmax]
    angle = 90.0 * np.random.default_rng().random()
    resolution = np.random.default_rng().integers(10000)
    center = [xmin, ymin, zmin]
    sampled_arc_normal = uniform.sample_over_circular_arc_normal(
        center=center,
        resolution=resolution,
        normal=normal,
        polar=polar,
        angle=angle,
        progress_bar=True,
    )
    angles = np.linspace(np.pi / 2.0, np.pi / 2.0 - np.deg2rad(angle), resolution + 1)

    expected_result = zmin + (zmax - zmin) * np.sin(angles)
    assert np.allclose(sampled_arc_normal[name], expected_result)
    assert name in sampled_arc_normal.array_names  # is name in sampled result

    # test no resolution
    sphere = pv.Sphere(center=(4.5, 4.5, 4.5), radius=4.5)
    sampled_from_sphere = sphere.sample_over_circular_arc_normal(
        center=[0, 0, 0],
        polar=[3, 1, 1],
        angle=180,
        progress_bar=True,
    )
    assert sampled_from_sphere.n_points == sphere.n_cells + 1

    # is sampled result a polydata object
    assert isinstance(sampled_from_sphere, pv.PolyData)


@pytest.mark.parametrize(
    ('filter_name', 'kwargs'),
    [
        ('plot_over_line', dict(pointa=(0, 0, 0), pointb=(1, 1, 1))),
        ('plot_over_circular_arc', dict(pointa=(1, 0, 0), pointb=(0, 1, 0), center=(0, 0, 0))),
        ('plot_over_circular_arc_normal', dict(center=(0, 0, 0), polar=(1, 0, 0))),
    ],
)
def test_plot_over_filters_do_not_modify_input_active_scalars(filter_name, kwargs):
    mesh = pv.ImageData(dimensions=(3, 3, 3))
    mesh['data'] = np.arange(mesh.n_points, dtype=float)
    mesh.set_active_scalars(None)

    getattr(mesh, filter_name)(**kwargs, show=False)
    assert mesh.active_scalars_name is None


def test_plot_over_circular_arc(tmpdir):
    mesh = examples.load_uniform()
    tmp_dir = tmpdir.mkdir('tmpdir')
    filename = str(tmp_dir.join('tmp.png'))

    # Make two points and center to construct the circular arc between
    a = [mesh.bounds.x_min, mesh.bounds.y_min, mesh.bounds.z_max]
    b = [mesh.bounds.x_max, mesh.bounds.y_min, mesh.bounds.z_min]
    center = [mesh.bounds.x_min, mesh.bounds.y_min, mesh.bounds.z_min]
    mesh.plot_over_circular_arc(
        pointa=a,
        pointb=b,
        center=center,
        resolution=1000,
        show=False,
        fname=filename,
        progress_bar=True,
    )
    assert Path(filename).is_file()

    # Test multicomponent
    mesh['foo'] = np.random.default_rng().random((mesh.n_cells, 3))
    mesh.plot_over_circular_arc(
        pointa=a,
        pointb=b,
        center=center,
        resolution=None,
        scalars='foo',
        title='My Stuff',
        ylabel='3 Values',
        show=False,
        progress_bar=True,
    )

    # Should fail if scalar name does not exist
    with pytest.raises(KeyError):
        mesh.plot_over_circular_arc(
            pointa=a,
            pointb=b,
            center=center,
            resolution=None,
            scalars='invalid_array_name',
            title='My Stuff',
            ylabel='3 Values',
            show=False,
        )


def test_plot_over_circular_arc_normal(tmpdir):
    mesh = examples.load_uniform()
    tmp_dir = tmpdir.mkdir('tmpdir')
    filename = str(tmp_dir.join('tmp.png'))

    # Make center and normal/polar vector to construct the circular arc between
    # normal = [mesh.bounds.x_min, mesh.bounds.y_min, mesh.bounds.z_max]
    polar = [mesh.bounds.x_min, mesh.bounds.y_max, mesh.bounds.z_min]
    angle = 90
    center = [mesh.bounds.x_min, mesh.bounds.y_min, mesh.bounds.z_min]
    mesh.plot_over_circular_arc_normal(
        center=center,
        polar=polar,
        angle=angle,
        show=False,
        fname=filename,
        progress_bar=True,
    )
    assert Path(filename).is_file()

    # Test multicomponent
    mesh['foo'] = np.random.default_rng().random((mesh.n_cells, 3))
    mesh.plot_over_circular_arc_normal(
        center=center,
        polar=polar,
        angle=angle,
        resolution=None,
        scalars='foo',
        title='My Stuff',
        ylabel='3 Values',
        show=False,
        progress_bar=True,
    )

    # Should fail if scalar name does not exist
    with pytest.raises(KeyError):
        mesh.plot_over_circular_arc_normal(
            center=center,
            polar=polar,
            angle=angle,
            resolution=None,
            scalars='invalid_array_name',
            title='My Stuff',
            ylabel='3 Values',
            show=False,
        )


def extract_points_invalid(sphere):
    with pytest.raises(ValueError):  # noqa: PT011
        sphere.extract_points('invalid')

    with pytest.raises(TypeError):
        sphere.extract_points(object)


@pytest.fixture
def grid4x4():
    # mesh points (4x4 regular grid)
    vertices = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [2, 0, 0],
            [3, 0, 0],
            [0, 1, 0],
            [1, 1, 0],
            [2, 1, 0],
            [3, 1, 0],
            [0, 2, 0],
            [1, 2, 0],
            [2, 2, 0],
            [3, 2, 0],
            [0, 3, 0],
            [1, 3, 0],
            [2, 3, 0],
            [3, 3, 0],
        ],
        dtype=np.float32,
    )
    # corresponding mesh faces
    faces = np.hstack(
        [
            [4, 0, 1, 5, 4],  # square
            [4, 1, 2, 6, 5],  # square
            [4, 2, 3, 7, 6],  # square
            [4, 4, 5, 9, 8],  # square
            [4, 5, 6, 10, 9],  # square
            [4, 6, 7, 11, 10],  # square
            [4, 8, 9, 13, 12],  # square
            [4, 9, 10, 14, 13],  # square
            [4, 10, 11, 15, 14],  # square
        ],
    )
    surf = pv.PolyData(vertices, faces)
    surf.point_data['labels'] = range(surf.n_points)
    surf.cell_data['labels'] = range(surf.n_cells)
    return surf


@pytest.fixture
def extracted_with_adjacent_false(grid4x4):
    """Return expected output for adjacent_cells=False and include_cells=True"""
    input_point_ids = [0, 1, 4, 5]
    expected_cell_ids = [0]
    expected_point_ids = [0, 1, 4, 5]
    expected_verts = grid4x4.points[expected_point_ids, :]
    expected_faces = [4, 0, 1, 3, 2]
    celltypes = np.full(1, CellType.QUAD, dtype=np.uint8)
    expected_surf = pv.UnstructuredGrid(expected_faces, celltypes, expected_verts)
    expected_surf.point_data['labels'] = expected_point_ids
    expected_surf.cell_data['labels'] = expected_cell_ids
    return grid4x4, input_point_ids, expected_cell_ids, expected_surf


@pytest.fixture
def extracted_with_adjacent_true(grid4x4):
    """Return expected output for adjacent_cells=True and include_cells=True"""
    input_point_ids = [0, 1, 4, 5]
    expected_cell_ids = [0, 1, 3, 4]
    expected_point_ids = [0, 1, 2, 4, 5, 6, 8, 9, 10]
    expected_verts = grid4x4.points[expected_point_ids, :]
    expected_faces = [4, 0, 1, 4, 3, 4, 1, 2, 5, 4, 4, 3, 4, 7, 6, 4, 4, 5, 8, 7]
    celltypes = np.full(4, CellType.QUAD, dtype=np.uint8)
    expected_surf = pv.UnstructuredGrid(expected_faces, celltypes, expected_verts)
    expected_surf.point_data['labels'] = expected_point_ids
    expected_surf.cell_data['labels'] = expected_cell_ids
    return grid4x4, input_point_ids, expected_cell_ids, expected_surf


@pytest.fixture
def extracted_with_include_cells_false(grid4x4):
    """Return expected output for adjacent_cells=True and include_cells=False"""
    input_point_ids = [0, 1, 4, 5]
    expected_cell_ids = [0, 0, 0, 0]
    expected_point_ids = [0, 1, 4, 5]
    expected_verts = grid4x4.points[expected_point_ids, :]
    expected_faces = [1, 0, 1, 1, 1, 2, 1, 3]
    celltypes = np.full(4, CellType.VERTEX, dtype=np.uint8)
    expected_surf = pv.UnstructuredGrid(expected_faces, celltypes, expected_verts)
    expected_surf.point_data['labels'] = expected_point_ids
    expected_surf.cell_data['labels'] = expected_cell_ids
    return grid4x4, input_point_ids, expected_cell_ids, expected_surf


@pytest.mark.parametrize(
    'dataset_filter',
    [pv.DataSetFilters.extract_points, pv.DataSetFilters.extract_values],
)
def test_extract_points_adjacent_cells_true(dataset_filter, extracted_with_adjacent_true):
    input_surf, input_point_ids, _, expected_surf = extracted_with_adjacent_true

    # extract sub-surface with adjacent cells
    sub_surf_adj = dataset_filter(
        input_surf,
        input_point_ids,
        adjacent_cells=True,
        progress_bar=True,
    )

    assert sub_surf_adj.n_points == 9
    assert np.array_equal(sub_surf_adj.points, expected_surf.points)
    assert sub_surf_adj.n_cells == 4
    assert np.array_equal(sub_surf_adj.cells, expected_surf.cells)


@pytest.mark.parametrize(
    'dataset_filter',
    [pv.DataSetFilters.extract_points, pv.DataSetFilters.extract_values],
)
def test_extract_points_adjacent_cells_false(dataset_filter, extracted_with_adjacent_false):
    input_surf, input_point_ids, _, expected_surf = extracted_with_adjacent_false
    # extract sub-surface without adjacent cells
    sub_surf = dataset_filter(input_surf, input_point_ids, adjacent_cells=False, progress_bar=True)

    assert sub_surf.n_points == 4
    assert np.array_equal(sub_surf.points, expected_surf.points)
    assert sub_surf.n_cells == 1
    assert np.array_equal(sub_surf.cells, expected_surf.cells)


@pytest.mark.parametrize(
    'dataset_filter',
    [pv.DataSetFilters.extract_points, pv.DataSetFilters.extract_values],
)
def test_extract_points_include_cells_false(
    dataset_filter,
    extracted_with_include_cells_false,
):
    input_surf, input_point_ids, _, expected_surf = extracted_with_include_cells_false
    # extract sub-surface without cells
    sub_surf_nocells = dataset_filter(
        input_surf,
        input_point_ids,
        adjacent_cells=True,
        include_cells=False,
        progress_bar=True,
    )
    assert np.array_equal(sub_surf_nocells.points, expected_surf.points)
    assert np.array_equal(sub_surf_nocells.cells, expected_surf.cells)
    assert all(celltype == pv.CellType.VERTEX for celltype in sub_surf_nocells.celltypes)


def test_extract_points_default(extracted_with_adjacent_true):
    input_surf, input_point_ids, _, expected_surf = extracted_with_adjacent_true

    assert 'vtkOriginalPointIds' not in input_surf.point_data
    assert 'vtkOriginalCellIds' not in input_surf.cell_data

    # test adjacent_cells=True and include_cells=True by default
    sub_surf_adj = input_surf.extract_points(input_point_ids)

    # should be no side effects
    assert 'vtkOriginalPointIds' not in input_surf.point_data
    assert 'vtkOriginalCellIds' not in input_surf.cell_data

    assert np.array_equal(sub_surf_adj.points, expected_surf.points)
    assert np.array_equal(sub_surf_adj.cells, expected_surf.cells)


def test_extract_points_pointset(pointset):
    ind = [0, 1]
    extracted = pointset.extract_points(ind)
    assert isinstance(extracted, pv.PointSet)
    assert extracted.n_points == len(ind)
    assert np.array_equal(extracted.points, pointset.points[ind])
    assert extracted['vtkOriginalPointIds'].tolist() == ind

    # Cells can still be requested explicitly, but a point set has none
    assert pointset.extract_points(ind, include_cells=True).n_points == 0


def test_extract_cells(sphere):
    ind = 0
    n_cells = 1
    extracted = sphere.extract_cells(ind)
    assert extracted.n_cells == n_cells
    extracted = sphere.extract_cells(ind, invert=True)
    assert extracted.n_cells == sphere.n_cells - n_cells

    assert 'vtkOriginalPointIds' not in sphere.point_data
    assert 'vtkOriginalCellIds' not in sphere.cell_data
    assert 'vtkOriginalPointIds' in extracted.point_data
    assert 'vtkOriginalCellIds' in extracted.cell_data

    ind = [0]
    n_cells = len(ind)
    extracted = sphere.extract_cells(ind)
    assert extracted.n_cells == n_cells
    extracted = sphere.extract_cells(ind, invert=True, pass_point_ids=False, pass_cell_ids=False)
    assert extracted.n_cells == sphere.n_cells - n_cells

    assert 'vtkOriginalPointIds' not in sphere.point_data
    assert 'vtkOriginalCellIds' not in sphere.cell_data
    assert 'vtkOriginalPointIds' not in extracted.point_data
    assert 'vtkOriginalCellIds' not in extracted.cell_data

    ind = [4, 5]
    n_cells = len(ind)
    extracted = sphere.extract_cells(ind)
    assert extracted.n_cells == n_cells
    extracted = sphere.extract_cells(ind, invert=True)
    assert extracted.n_cells == sphere.n_cells - n_cells

    ind = np.zeros(shape=(sphere.n_cells,), dtype=bool)
    ind[[0, 1]] = True
    n_cells = 2
    extracted = sphere.extract_cells(ind)
    assert extracted.n_cells == n_cells
    extracted = sphere.extract_cells(ind, invert=True)
    assert extracted.n_cells == sphere.n_cells - n_cells

    match = 'Number of bool indices (2) must match the number of cells (840).'
    with pytest.raises(ValueError, match=re.escape(match)):
        _ = sphere.extract_cells([True, True])


@pytest.mark.parametrize('dataset_filter', ['extract_cells', 'extract_points'])
def test_remove_invert_matches_extract(datasets, dataset_filter):
    remove_filter = 'remove_cells' if dataset_filter == 'extract_cells' else 'remove_points'
    for dataset in datasets:
        if isinstance(dataset, pv.PointSet) and dataset_filter == 'extract_cells':
            continue
        n_items = dataset.n_cells if dataset_filter == 'extract_cells' else dataset.n_points
        ind = np.arange(n_items) < 4
        extract_kwargs = (
            {} if dataset_filter == 'extract_cells' else dict(include_cells=dataset.n_cells > 0)
        )
        remove_kwargs = {} if dataset_filter == 'extract_cells' else dict(mode='all')
        extracted = getattr(dataset, dataset_filter)(ind, **extract_kwargs)
        removed = getattr(dataset, remove_filter)(ind=ind, invert=True, **remove_kwargs)

        is_pointset = isinstance(dataset, pv.PointSet)
        assert type(extracted) is (pv.PointSet if is_pointset else pv.UnstructuredGrid)
        assert type(removed) is (
            type(dataset)
            if isinstance(dataset, (pv.PolyData, pv.PointSet))
            else pv.UnstructuredGrid
        )
        assert removed.n_points == extracted.n_points
        assert removed.n_cells == extracted.n_cells
        assert np.array_equal(removed.points, extracted.points)
        assert np.array_equal(removed['vtkOriginalPointIds'], extracted['vtkOriginalPointIds'])


def test_remove_cells_invert_polydata(sphere):
    sphere.point_data['scalars'] = np.arange(sphere.n_points)
    sphere.set_active_scalars('scalars')
    ind = [0, 5, 10]
    kept = sphere.remove_cells(ind, invert=True)
    assert isinstance(kept, pv.PolyData)
    assert kept.n_cells == len(ind)
    assert np.array_equal(kept['vtkOriginalCellIds'], ind)
    assert np.array_equal(kept.points, sphere.points[kept['vtkOriginalPointIds']])
    assert kept.active_scalars_name == 'scalars'
    assert 'vtkOriginalPointIds' not in sphere.point_data
    assert 'vtkOriginalCellIds' not in sphere.cell_data

    # An empty selection keeps the id arrays
    empty = sphere.remove_cells([], invert=True)
    assert isinstance(empty, pv.PolyData)
    assert empty.is_empty
    assert empty.point_data.keys() == ['vtkOriginalPointIds']
    assert empty.cell_data.keys() == ['vtkOriginalCellIds']
    empty = sphere.remove_cells([], invert=True, pass_point_ids=False, pass_cell_ids=False)
    assert empty.n_arrays == 0


def test_extract_cells_column_vector_ind(hexbeam):
    mask = np.arange(hexbeam.n_cells) < 3
    assert hexbeam.extract_cells(np.argwhere(mask)) == hexbeam.extract_cells(mask)
    assert hexbeam.remove_cells(np.argwhere(mask)) == hexbeam.remove_cells(mask)


def test_extract_points_invert(sphere):
    mask = sphere.points[:, 2] > 0
    kwargs = dict(adjacent_cells=False, pass_point_ids=False, pass_cell_ids=False)
    assert sphere.extract_points(mask, invert=True, **kwargs) == sphere.extract_points(
        ~mask, **kwargs
    )

    ind = [0, 1, 2]
    inverted = sphere.extract_points(ind, invert=True, include_cells=False)
    assert inverted.n_points == sphere.n_points - len(ind)
    assert not np.isin(ind, inverted['vtkOriginalPointIds']).any()


@pytest.mark.parametrize('dataset_filter', ['extract_cells', 'extract_points'])
def test_extract_cells_extract_points_invalid_ind(sphere, dataset_filter):
    dataset_filter = getattr(sphere, dataset_filter)
    name = 'cells' if dataset_filter.__name__ == 'extract_cells' else 'points'
    n_items = sphere.n_cells if name == 'cells' else sphere.n_points

    match = f'Number of bool indices (2) must match the number of {name} ({n_items}).'
    with pytest.raises(ValueError, match=re.escape(match)):
        dataset_filter([True, True])

    match = 'indices must be either a mask or an integer array-like'
    with pytest.raises(TypeError, match=match):
        dataset_filter([0.5])

    match = f'Index {n_items} is out of bounds for a mesh with {n_items} {name}.'
    with pytest.raises(IndexError, match=re.escape(match)):
        dataset_filter([0, n_items])

    match = f'Index -1 is out of bounds for a mesh with {n_items} {name}.'
    with pytest.raises(IndexError, match=re.escape(match)):
        dataset_filter(-1)

    # An empty selection is valid
    assert dataset_filter([]).n_points == 0


def test_remove_cells(datasets):
    ind = [0, 1, 2]
    for dataset in datasets:
        if isinstance(dataset, pv.PointSet):
            with pytest.raises(pv.PointSetCellOperationError):
                dataset.remove_cells(ind)
            continue

        removed = dataset.remove_cells(ind)
        assert type(removed) is (
            pv.PolyData if isinstance(dataset, pv.PolyData) else pv.UnstructuredGrid
        )
        assert removed.n_cells == dataset.n_cells - len(ind)
        assert not np.isin(ind, removed['vtkOriginalCellIds']).any()
        assert np.array_equal(removed.points, dataset.points[removed['vtkOriginalPointIds']])
        assert removed.n_points == removed.remove_unused_points().n_points

        # The id arrays are added by default
        assert 'vtkOriginalPointIds' in removed.point_data
        assert 'vtkOriginalCellIds' in removed.cell_data
        removed = dataset.remove_cells(ind, pass_point_ids=False, pass_cell_ids=False)
        assert removed.array_names == dataset.array_names


def test_remove_cells_invert(hexbeam):
    ind = [0, 1, 2]
    kept = hexbeam.remove_cells(ind, invert=True)
    assert kept.n_cells == len(ind)
    assert np.array_equal(kept['vtkOriginalCellIds'], ind)


def test_remove_cells_inplace(hexbeam, sphere, struct_grid):
    for mesh in (hexbeam, sphere):
        n_cells = mesh.n_cells
        assert mesh.remove_cells([0], inplace=True) is mesh
        assert mesh.n_cells == n_cells - 1

    # Cells cannot be removed from a structured grid in-place
    n_cells = struct_grid.n_cells
    assert isinstance(struct_grid.remove_cells([0]), pv.UnstructuredGrid)
    match = 'Cannot update StructuredGrid in-place, the output is UnstructuredGrid.'
    with pytest.raises(TypeError, match=match):
        struct_grid.remove_cells([0], inplace=True)
    assert struct_grid.n_cells == n_cells


@pytest.mark.parametrize('mode', ['any', 'all'])
def test_remove_points(datasets, mode):
    for dataset in datasets:
        ind = dataset.get_cell(0).point_ids if dataset.n_cells else [0, 1, 2]
        removed = dataset.remove_points(ind=ind, mode=mode)
        expected_type = (
            type(dataset)
            if isinstance(dataset, (pv.PolyData, pv.PointSet))
            else pv.UnstructuredGrid
        )
        assert type(removed) is expected_type
        assert np.array_equal(removed.points, dataset.points[removed['vtkOriginalPointIds']])
        if mode == 'any':
            assert not np.isin(ind, removed['vtkOriginalPointIds']).any()
        if dataset.n_cells:
            # Only cell 0 uses all of its points
            assert (
                removed.n_cells == dataset.n_cells - 1
                if mode == 'all'
                else removed.n_cells < dataset.n_cells - 1
            )
            assert removed.n_points == removed.remove_unused_points().n_points

        # The id arrays are added by default
        assert 'vtkOriginalPointIds' in removed.point_data
        assert ('vtkOriginalCellIds' in removed.cell_data) == bool(dataset.n_cells)
        removed = dataset.remove_points(ind=ind, pass_point_ids=False, pass_cell_ids=False)
        assert removed.array_names == dataset.array_names


@pytest.mark.parametrize('mode', ['any', 'all'])
def test_remove_points_matches_polydata_filter(sphere, mode):
    remove = np.zeros(sphere.n_points, dtype=bool)
    remove[sphere.regular_faces[0]] = True
    with pytest.warns(pv.PyVistaDeprecationWarning):
        expected, ridx = pv.PolyDataFilters.remove_points(sphere, remove, mode=mode)
    actual = pv.DataSetFilters.remove_points(sphere, remove, mode=mode)
    assert np.array_equal(actual.points, expected.points)
    assert np.array_equal(actual.faces, expected.faces)
    assert np.array_equal(actual['vtkOriginalPointIds'], ridx)


def test_remove_points_invert_inplace(hexbeam, struct_grid):
    ind = hexbeam.get_cell(0).point_ids
    kept = hexbeam.remove_points(ind, invert=True)
    assert kept.n_cells == 1
    assert np.array_equal(kept['vtkOriginalPointIds'], sorted(ind))

    n_points = hexbeam.n_points
    assert hexbeam.remove_points([0], inplace=True) is hexbeam
    assert hexbeam.n_points < n_points

    assert isinstance(struct_grid.remove_points([0]), pv.UnstructuredGrid)
    match = 'Cannot update StructuredGrid in-place, the output is UnstructuredGrid.'
    with pytest.raises(TypeError, match=match):
        struct_grid.remove_points([0], inplace=True)


@pytest.mark.parametrize('mode', ['any', 'all'])
def test_remove_points_unused_points(mode):
    points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [9.0, 9.0, 9.0]]
    lines = pv.PolyData(points, lines=[2, 0, 1, 2, 1, 2, 2, 2, 3])
    assert lines.n_points == 5

    # Point 4 is not used by any cell
    removed = lines.remove_points(ind=4, mode=mode)
    assert removed['vtkOriginalPointIds'].tolist() == [0, 1, 2, 3]
    # Point 3 is only removed when its cell is removed too
    removed = lines.remove_points(ind=[4, 3], mode=mode)
    expected = [0, 1, 2] if mode == 'any' else [0, 1, 2, 3]
    assert removed['vtkOriginalPointIds'].tolist() == expected


def test_remove_points_polydata_without_cells():
    points = np.random.default_rng(0).random((5, 3))
    mesh = pv.PolyData()
    mesh.points = points
    assert mesh.n_cells == 0

    removed = mesh.remove_points(ind=0)
    assert isinstance(removed, pv.PolyData)
    assert removed.n_points == 4
    assert removed.n_verts == 4
    assert np.array_equal(removed.points, points[1:])

    cloud = mesh.cast_to_pointset().remove_points(0)
    assert isinstance(cloud, pv.PointSet)
    assert cloud.n_cells == 0
    assert np.array_equal(cloud.points, points[1:])


def test_remove_points_invalid_mode(hexbeam):
    with pytest.raises(ValueError, match="mode 'foo' is not valid"):
        hexbeam.remove_points([0], mode='foo')


@pytest.mark.parametrize('preference', ['point', 'cell'])
@pytest.mark.parametrize('adjacent_fixture', [True, False])
def test_extract_values_preference(
    preference,
    adjacent_fixture,
    extracted_with_adjacent_true,
    extracted_with_adjacent_false,
):
    # test points are extracted with point data (with adjacent = False by default)
    # test cells are extracted with cell data
    fixture = extracted_with_adjacent_true if adjacent_fixture else extracted_with_adjacent_false
    input_surf, input_point_ids, input_cell_ids, expected_surf = fixture

    func = functools.partial(input_surf.extract_values, scalars='labels', preference=preference)
    if preference == 'point':
        sub_surf = func(input_point_ids)
        if not adjacent_fixture:
            pytest.xfail(
                'Will not match expected output since adjacent is True by default for point data ',
            )
    else:
        sub_surf = func(input_cell_ids)

    assert np.array_equal(sub_surf.points, expected_surf.points)
    assert np.array_equal(sub_surf.cells, expected_surf.cells)


def extract_values_values():
    # Define values to extract all 16 points or all 9 cells of the 4x4 grid
    point_values = [
        range(16),
        list(range(16)),
        np.array(range(16)),
    ]
    cell_values = [
        range(10),
        list(range(10)),
        np.array(range(10)),
    ]

    return list(zip(point_values, cell_values, strict=True))


@pytest.mark.parametrize('preference', ['point', 'cell'])
@pytest.mark.parametrize('invert', [True, False])
@pytest.mark.parametrize('values', extract_values_values())
def test_extract_values_input_values_and_invert(preference, values, invert, grid4x4):
    # test extracting all points or cells
    values = values[0] if preference == 'point' else values[1]
    extracted = grid4x4.extract_values(values, preference=preference, invert=invert)
    if invert:
        assert extracted.n_points == 0
        assert extracted.n_cells == 0
    else:
        assert np.array_equal(extracted.points, grid4x4.points)
        assert np.array_equal(extracted.cells, grid4x4.faces)
    assert 'vtkOriginalPointIds' in extracted.point_data
    assert 'vtkOriginalCellIds' in extracted.cell_data


def test_extract_values_open_intervals(grid4x4):
    extracted = grid4x4.extract_values(ranges=[float('-inf'), float('inf')])
    assert extracted.n_points == 16
    assert extracted.n_cells == 9

    extracted = grid4x4.extract_values(ranges=[0, np.inf])
    assert extracted.n_points == 16
    assert extracted.n_cells == 9

    extracted = grid4x4.extract_values(ranges=[-np.inf, 16])
    assert extracted.n_points == 16
    assert extracted.n_cells == 9


SMALL_VOLUME = 1**3
BIG_VOLUME = 2**3


@pytest.fixture
def labeled_data():
    def append(mesh1, mesh2):
        filter_ = _vtk.vtkAppendFilter()
        filter_.AddInputData(mesh1)
        filter_.AddInputData(mesh2)
        filter_.Update()
        return pv.wrap(filter_.GetOutput())

    bounds = np.array((-0.5, 0.5, -0.5, 0.5, -0.5, 0.5))
    small_box = pv.Box(bounds=bounds)
    big_box = pv.Box(bounds=bounds * 2)
    labeled = append(big_box, small_box).extract_surface(algorithm=None).connectivity()
    assert isinstance(labeled, pv.PolyData)
    assert labeled.array_names == ['RegionId', 'RegionId']
    assert np.allclose(small_box.volume, SMALL_VOLUME)
    assert np.allclose(big_box.volume, BIG_VOLUME)
    return small_box, big_box, labeled


def add_component_to_labeled_data(labeled_data, offset):
    """Add second component to scalars by duplicating first component and adding offset."""
    if offset is None:
        return labeled_data
    small_box, big_box, labeled_data = labeled_data

    point_data = labeled_data.point_data['RegionId']
    point_data = np.vstack([point_data, point_data + offset]).T
    labeled_data.point_data['RegionId'] = point_data

    cell_data = labeled_data.cell_data['RegionId']
    cell_data = np.vstack([cell_data, cell_data + offset]).T
    labeled_data.cell_data['RegionId'] = cell_data

    return small_box, big_box, labeled_data


class SplitComponentTestCase(NamedTuple):
    component_offset: Any
    component_mode: Any
    expected_n_blocks: Any
    expected_volume: Any


split_component_test_cases = [
    SplitComponentTestCase(
        component_offset=None,
        component_mode=0,
        expected_n_blocks=2,
        expected_volume=[SMALL_VOLUME, BIG_VOLUME],
    ),
    SplitComponentTestCase(
        component_offset=None,
        component_mode='any',
        expected_n_blocks=2,
        expected_volume=[SMALL_VOLUME, BIG_VOLUME],
    ),
    SplitComponentTestCase(
        component_offset=None,
        component_mode='all',
        expected_n_blocks=2,
        expected_volume=[SMALL_VOLUME, BIG_VOLUME],
    ),
    SplitComponentTestCase(
        component_offset=0,
        component_mode='0',
        expected_n_blocks=2,
        expected_volume=[SMALL_VOLUME, BIG_VOLUME],
    ),
    SplitComponentTestCase(
        component_offset=0,
        component_mode='1',
        expected_n_blocks=2,
        expected_volume=[SMALL_VOLUME, BIG_VOLUME],
    ),
    SplitComponentTestCase(
        component_offset=0,
        component_mode='any',
        expected_n_blocks=2,
        expected_volume=[SMALL_VOLUME, BIG_VOLUME],
    ),
    SplitComponentTestCase(
        component_offset=0,
        component_mode='all',
        expected_n_blocks=2,
        expected_volume=[SMALL_VOLUME, BIG_VOLUME],
    ),
    SplitComponentTestCase(
        component_offset=-0.5,
        component_mode=0,
        expected_n_blocks=2,
        expected_volume=[SMALL_VOLUME, BIG_VOLUME],
    ),
    SplitComponentTestCase(
        component_offset=-0.5,
        component_mode=1,
        expected_n_blocks=2,
        expected_volume=[SMALL_VOLUME, BIG_VOLUME],
    ),
    SplitComponentTestCase(
        component_offset=-0.5,
        component_mode='any',
        expected_n_blocks=4,
        expected_volume=[SMALL_VOLUME, SMALL_VOLUME, BIG_VOLUME, BIG_VOLUME],
    ),
    SplitComponentTestCase(
        component_offset=-0.5,
        component_mode='all',
        expected_n_blocks=4,
        expected_volume=[0, 0, 0, 0],
    ),
]


@pytest.mark.parametrize(
    ('component_offset', 'component_mode', 'expected_n_blocks', 'expected_volume'),
    split_component_test_cases,
)
@pytest.mark.parametrize(
    ('dataset_filter', 'kwargs'),
    [
        (pv.DataSetFilters.split_values, {}),
        (pv.DataSetFilters.extract_values, dict(values='_unique', split=True)),
    ],
)
def test_split_values_extract_values_component(
    dataset_filter,
    kwargs,
    labeled_data,
    component_offset,
    component_mode,
    expected_n_blocks,
    expected_volume,
):
    # Add second component to fixture for test as needed
    _small_box, _big_box, labeled_data = add_component_to_labeled_data(
        labeled_data,
        component_offset,
    )
    multiblock = dataset_filter(labeled_data, component_mode=component_mode, **kwargs)
    assert isinstance(multiblock, pv.MultiBlock)
    assert multiblock.n_blocks == expected_n_blocks
    assert all(isinstance(block, pv.UnstructuredGrid) for block in multiblock)

    # Convert to polydata to test volume
    multiblock = multiblock.as_polydata_blocks()
    assert expected_n_blocks == len(expected_volume)
    for block, volume in zip(multiblock, expected_volume, strict=True):
        assert np.isclose(block.volume, volume)


def test_extract_values_split_ranges_values(labeled_data):
    _, _, labeled_data = labeled_data
    extracted = labeled_data.extract_values(values=[0, 1], ranges=[[0, 0], [1, 1]], split=True)
    assert isinstance(extracted, pv.MultiBlock)
    assert extracted.n_blocks == 4
    extracted_value0 = extracted[0]
    extracted_value1 = extracted[1]
    extracted_range00 = extracted[2]
    extracted_range11 = extracted[3]
    assert extracted_value0 == extracted_range00
    assert extracted_value1 == extracted_range11


# Test cases with and/or without dict inputs
# Include swapped [name, value] or [value, name] inputs
values_nodict_ranges_dict = dict(values=0, ranges=dict(rng=[0, 0])), ['Block-00', 'rng']
values_dict_ranges_nodict = dict(values={0: 'val'}, ranges=[0, 0]), ['val', 'Block-01']
values_dict_ranges_dict = (
    dict(values=dict(val=0), ranges={(0, 0): 'rng'}),
    ['val', 'rng'],
)
values_component_dict = (
    dict(values=dict(val0=[0], val1=[1]), component_mode='multi'),
    [
        'val0',
        'val1',
    ],
)


@pytest.mark.parametrize(
    ('dict_inputs', 'block_names'),
    [
        values_nodict_ranges_dict,
        values_dict_ranges_nodict,
        values_dict_ranges_dict,
        values_component_dict,
    ],
)
def test_extract_values_dict_input(labeled_data, dict_inputs, block_names):
    _, _, labeled_data = labeled_data
    extracted = labeled_data.extract_values(**dict_inputs, split=True)
    assert isinstance(extracted, pv.MultiBlock)
    assert extracted.n_blocks == 2
    assert extracted.keys() == block_names


BLACK = [0.0, 0.0, 0.0]
WHITE = [1.0, 1.0, 1.0]
RED = [1.0, 0.0, 0.0]
GREEN = [0.0, 1.0, 0.0]
BLUE = [0.0, 0.0, 1.0]
COLORS_LIST = [BLACK, WHITE, RED, GREEN, BLUE]


@pytest.fixture
def point_cloud_colors():
    # Define point cloud where the points and rgb scalars are the same
    array = COLORS_LIST
    point_cloud = pv.PointSet(array)
    point_cloud['colors'] = array
    return point_cloud


@pytest.fixture
def point_cloud_colors_duplicates(point_cloud_colors):
    # Same fixture as point_cloud_colors but with double the points
    copied = point_cloud_colors.copy()
    copied.points += 0.5
    return point_cloud_colors + copied


class ComponentModeTestCase(NamedTuple):
    values: Any
    component_mode: Any
    expected: Any
    expected_invert: Any


component_mode_test_cases = [
    ComponentModeTestCase(
        values=0,
        component_mode=0,
        expected=[BLACK, GREEN, BLUE],
        expected_invert=[WHITE, RED],
    ),
    ComponentModeTestCase(
        values=0,
        component_mode=1,
        expected=[BLACK, RED, BLUE],
        expected_invert=[WHITE, GREEN],
    ),
    ComponentModeTestCase(
        values=0,
        component_mode=2,
        expected=[BLACK, RED, GREEN],
        expected_invert=[WHITE, BLUE],
    ),
    ComponentModeTestCase(
        values=0,
        component_mode='any',
        expected=[BLACK, RED, GREEN, BLUE],
        expected_invert=[WHITE],
    ),
    ComponentModeTestCase(
        values=1,
        component_mode='any',
        expected=[WHITE, RED, GREEN, BLUE],
        expected_invert=[BLACK],
    ),
    ComponentModeTestCase(
        values=0,
        component_mode='all',
        expected=[BLACK],
        expected_invert=[WHITE, RED, GREEN, BLUE],
    ),
    ComponentModeTestCase(
        values=1,
        component_mode='all',
        expected=[WHITE],
        expected_invert=[BLACK, RED, GREEN, BLUE],
    ),
    ComponentModeTestCase(
        values=BLACK,
        component_mode='multi',
        expected=[BLACK],
        expected_invert=[WHITE, RED, GREEN, BLUE],
    ),
    ComponentModeTestCase(
        values=[WHITE, RED],
        component_mode='multi',
        expected=[WHITE, RED],
        expected_invert=[BLACK, GREEN, BLUE],
    ),
]


@pytest.mark.parametrize('values_as_ranges', [True, False])
@pytest.mark.parametrize(('split', 'invert'), [(True, False), (False, True), (False, False)])
@pytest.mark.parametrize(
    ('values', 'component_mode', 'expected', 'expected_invert'),
    component_mode_test_cases,
)
def test_extract_values_component_mode(
    point_cloud_colors,
    values,
    component_mode,
    expected,
    expected_invert,
    invert,
    split,
    values_as_ranges,
):
    values_kwarg = dict(values=values)
    if values_as_ranges:
        # Get additional test coverage by converting single value inputs into a range
        if component_mode == 'multi':
            pytest.skip("Cannot use ranges with 'multi' mode.")
        values_kwarg = dict(ranges=[values - 0.5, values + 0.5])

    extracted = point_cloud_colors.extract_values(
        **values_kwarg,
        component_mode=component_mode,
        split=split,
        invert=invert,
    )
    single_mesh = extracted.combine() if split else extracted
    actual_points = single_mesh.points
    actual_colors = single_mesh['colors']
    assert np.array_equal(actual_points, expected_invert if invert else expected)
    assert np.array_equal(actual_colors, expected_invert if invert else expected)


@pytest.mark.parametrize(
    ('dataset_filter', 'kwargs'),
    [
        (pv.DataSetFilters.split_values, {}),
        (pv.DataSetFilters.extract_values, dict(values='_unique', split=True)),
    ],
)
def test_extract_values_component_values_split_unique(
    point_cloud_colors_duplicates,
    dataset_filter,
    kwargs,
):
    extracted = dataset_filter(point_cloud_colors_duplicates, component_mode='multi', **kwargs)
    assert isinstance(extracted, pv.MultiBlock)
    assert extracted.n_blocks == len(COLORS_LIST)
    assert (
        np.array_equal(block['colors'], [color, color])
        for block, color in zip(extracted, COLORS_LIST, strict=True)
    )


@pytest.mark.parametrize('pass_point_ids', [True, False])
@pytest.mark.parametrize('pass_cell_ids', [True, False])
def test_extract_values_pass_ids(grid4x4, pass_point_ids, pass_cell_ids):
    POINT_IDS = 'vtkOriginalPointIds'
    CELL_IDS = 'vtkOriginalCellIds'
    extracted = grid4x4.extract_values(ranges=grid4x4.get_data_range())
    assert extracted.point_data.keys() == ['labels', POINT_IDS]
    assert extracted.cell_data.keys() == ['labels', CELL_IDS]

    extracted = grid4x4.extract_values(
        ranges=grid4x4.get_data_range(),
        pass_point_ids=pass_point_ids,
        pass_cell_ids=pass_cell_ids,
    )
    if pass_cell_ids:
        assert CELL_IDS in extracted.cell_data
    if pass_point_ids:
        assert POINT_IDS in extracted.point_data

    extracted = grid4x4.extract_values(
        ranges=grid4x4.get_data_range(preference='point'),
        invert=True,
        pass_point_ids=pass_point_ids,
        pass_cell_ids=pass_cell_ids,
    )
    if pass_cell_ids:
        assert CELL_IDS in extracted.cell_data
    if pass_point_ids:
        assert POINT_IDS in extracted.point_data


def test_extract_values_empty():
    empty = pv.PolyData()
    output = pv.PolyData().extract_values()
    assert isinstance(output, pv.UnstructuredGrid)
    assert empty is not output

    output = empty.extract_values(split=True)
    assert isinstance(output, pv.MultiBlock)
    assert output.n_blocks == 0

    output = empty.extract_values([0, 1, 2], ranges=[1, 2], split=True)
    assert isinstance(output, pv.MultiBlock)
    assert output.n_blocks == 4


def test_extract_values_component_mode_digit_string(grid4x4):
    grid4x4['four'] = np.tile(np.arange(grid4x4.n_points)[:, None], (1, 4))
    grid4x4['four'][:, 3] += 100
    expected = grid4x4.extract_values([103], scalars='four', component_mode=3)
    assert expected.n_points > 0
    actual = grid4x4.extract_values([103], scalars='four', component_mode='3')
    assert actual == expected


def test_extract_values_raises(grid4x4):
    match = 'Values must be numeric.'
    with pytest.raises(TypeError, match=match):
        grid4x4.extract_values('abc')

    match = 'Values must be one-dimensional. Got 2d values.'
    with pytest.raises(ValueError, match=match):
        grid4x4.extract_values([[2, 3]])

    match = 'Ranges must be 2 dimensional. Got 3.'
    with pytest.raises(ValueError, match=match):
        grid4x4.extract_values(ranges=[[[0, 1]]])

    match = 'Ranges must be numeric.'
    with pytest.raises(TypeError, match=match):
        grid4x4.extract_values(ranges='abc')

    match = 'Invalid range [1 0] specified. Lower value cannot be greater than upper value.'
    with pytest.raises(ValueError, match=re.escape(match)):
        grid4x4.extract_values(ranges=[1, 0])

    match = 'Ranges must have two values per range. Got shape (1, 0).'
    with pytest.raises(ValueError, match=re.escape(match)):
        grid4x4.extract_values(ranges=[])

    match = 'Ranges must have two values per range. Got shape (1, 3).'
    with pytest.raises(ValueError, match=re.escape(match)):
        grid4x4.extract_values(ranges=[0, 1, 2])

    match = 'No ranges or values were specified. At least one must be specified.'
    with pytest.raises(TypeError, match=match):
        grid4x4.extract_values()

    match = "Invalid dict mapping. The dict's keys or values must contain strings."
    with pytest.raises(TypeError, match=match):
        grid4x4.extract_values({0: 1})

    match = (
        "Invalid component index '1' specified for scalars with 1 component(s). "
        'Value must be one of: (0,).'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        grid4x4.extract_values(component_mode=1)

    match = "Invalid component index '-1' specified"
    with pytest.raises(ValueError, match=match):
        grid4x4.extract_values(component_mode=-1)

    match = "Invalid component 'foo'. Must be an integer, 'any', 'all', or 'multi'."
    with pytest.raises(ValueError, match=match):
        grid4x4.extract_values(component_mode='foo')

    match = "Ranges cannot be extracted using component mode 'multi'. Expected None, got [0, 1]."
    with pytest.raises(TypeError, match=re.escape(match)):
        grid4x4.extract_values(ranges=[0, 1], component_mode='multi')

    match = 'Component values cannot be more than 2 dimensions. Got 3.'
    with pytest.raises(ValueError, match=match):
        grid4x4.extract_values(values=[[[0]]], component_mode='multi')

    match = (
        "Invalid component index '2' specified for scalars with 1 component(s). "
        'Value must be one of: (0,).'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        grid4x4.extract_values(component_mode=2)

    match = 'Num components in values array (2) must match num components in data array (1).'
    with pytest.raises(ValueError, match=re.escape(match)):
        grid4x4.extract_values(values=[0, 1], component_mode='multi')


def test_interpolate():
    pdata = pv.PolyData()
    pdata.points = np.random.default_rng().random((10, 3))
    pdata['scalars'] = np.random.default_rng().random(10)
    surf = pv.Sphere(theta_resolution=10, phi_resolution=10)
    interp = surf.interpolate(pdata, radius=0.01, progress_bar=True)
    assert interp.n_points
    assert interp.n_arrays


@pytest.mark.parametrize('cast', ['poly', 'unstructured', 'image', 'rectilinear', 'structured'])
def test_interpolate_target_types(cast):
    grid = pv.ImageData(dimensions=(5, 5, 5), spacing=(0.3, 0.3, 0.3), origin=(-0.6, -0.6, -0.6))
    target = {
        'poly': lambda: pv.PolyData(grid.points),
        'unstructured': grid.cast_to_unstructured_grid,
        'image': grid.copy,
        'rectilinear': grid.cast_to_rectilinear_grid,
        'structured': grid.cast_to_structured_grid,
    }[cast]()
    # A linear field interpolates to itself wherever the kernel finds neighbours
    target.point_data['x'] = target.points[:, 0]
    surf = pv.Sphere(theta_resolution=8, phi_resolution=8, radius=0.3)

    interp = surf.interpolate(target, radius=0.5)

    assert interp.n_points == surf.n_points
    assert np.allclose(interp['x'], surf.points[:, 0], atol=0.05)


def test_interpolate_point_array_target():
    # A point array is wrapped, the same as it is by `sample`
    points = np.random.default_rng(0).random((10, 3))
    surf = pv.Sphere(theta_resolution=10, phi_resolution=10)

    interp = surf.interpolate(points, radius=1.0)

    assert interp.n_points == surf.n_points


def test_interpolate_composite_target_raises():
    target = pv.MultiBlock([pv.Sphere()])

    match = 'Interpolation target must be a single dataset, got MultiBlock.'
    with pytest.raises(TypeError, match=re.escape(match)):
        pv.Sphere().interpolate(target)


@pytest.mark.parametrize(
    ('kwargs', 'match'),
    [
        ({'sharpness': 0.5}, 'sharpness values must all be greater than or equal to 1.'),
        ({'radius': -1.0}, 'radius values must all be greater than or equal to 0.'),
        ({'n_points': 0}, 'n_points values must all be greater than or equal to 1.'),
    ],
)
def test_interpolate_kernel_range_raises(kwargs, match):
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.Sphere().interpolate(pv.Sphere(), **kwargs)


def test_interpolate_empty_target_raises():
    match = 'Interpolation target has no points to interpolate from.'
    with pytest.raises(ValueError, match=match):
        pv.Sphere().interpolate(pv.PolyData())


def test_interpolate_excludes_string_arrays():
    target = pv.Sphere(theta_resolution=10, phi_resolution=10)
    target.point_data['values'] = np.arange(target.n_points, dtype=float)
    target.point_data['labels'] = np.array(['a'] * target.n_points)
    surf = pv.Sphere(theta_resolution=8, phi_resolution=8, radius=0.4)

    match = re.escape("excluded from the output: ['labels'].")
    with pytest.warns(UserWarning, match=match):
        interp = surf.interpolate(target, radius=1.0)

    assert 'values' in interp.point_data
    assert 'labels' not in interp.point_data


def test_interpolate_excludes_input_string_arrays():
    target = pv.Sphere(theta_resolution=10, phi_resolution=10)
    target.point_data['values'] = np.arange(target.n_points, dtype=float)
    surf = pv.Sphere(theta_resolution=8, phi_resolution=8, radius=0.4)
    surf.point_data['tag'] = np.array(['z'] * surf.n_points)

    match = re.escape("excluded from the output: ['tag'].")
    with pytest.warns(UserWarning, match=match):
        interp = surf.interpolate(target, radius=1.0)

    assert 'tag' not in interp.point_data


def test_interpolate_excludes_unnamed_arrays():
    target = pv.Sphere(theta_resolution=10, phi_resolution=10)
    target.point_data['values'] = np.arange(target.n_points, dtype=float)
    unnamed = _vtk.vtkStringArray()
    unnamed.SetNumberOfValues(target.n_points)
    target.point_data.VTKObject.AddArray(unnamed)
    surf = pv.Sphere(theta_resolution=8, phi_resolution=8, radius=0.4)

    match = re.escape("excluded from the output: ['<unnamed>'].")
    with pytest.warns(UserWarning, match=match):
        interp = surf.interpolate(target, radius=1.0)

    assert 'values' in interp.point_data
    assert target.point_data.VTKObject.GetNumberOfArrays() == 3


def test_select_enclosed_points(uniform, hexbeam):
    surf = pv.Sphere(center=uniform.center, radius=uniform.length / 2.0)
    with pytest.warns(pv.PyVistaDeprecationWarning):
        result = uniform.select_enclosed_points(surf, progress_bar=True)
    assert isinstance(result, type(uniform))
    assert 'SelectedPoints' in result.array_names
    assert result['SelectedPoints'].any()
    assert result.n_arrays == uniform.n_arrays + 1

    # Now check non-closed surface
    mesh = pv.Sphere(end_theta=270)
    surf = mesh.rotate_x(90, inplace=False)
    with pytest.warns(pv.PyVistaDeprecationWarning):
        result = mesh.select_enclosed_points(surf, check_surface=False, progress_bar=True)
    assert isinstance(result, type(mesh))
    assert 'SelectedPoints' in result.array_names
    assert result.n_arrays == mesh.n_arrays + 1
    with pytest.raises(RuntimeError):
        with pytest.warns(pv.PyVistaDeprecationWarning):
            result = mesh.select_enclosed_points(surf, check_surface=True, progress_bar=True)
    with pytest.raises(TypeError):
        with pytest.warns(pv.PyVistaDeprecationWarning):
            result = mesh.select_enclosed_points(hexbeam, check_surface=True, progress_bar=True)


def test_select_interior_points(uniform, hexbeam):
    surf = pv.Sphere(center=uniform.center, radius=uniform.length / 2.0)
    assert uniform.active_scalars_name is not None
    result = uniform.select_interior_points(surf)
    assert isinstance(result, type(uniform))
    assert 'selected_points' in result.array_names
    assert result['selected_points'].any()
    assert result.n_arrays == uniform.n_arrays + 1
    assert result.active_scalars_name == 'selected_points'

    # Now check non-closed surface
    mesh = pv.Sphere(end_theta=270)
    surf = mesh.rotate_x(90, inplace=False)
    result = mesh.select_interior_points(surf, check_surface=False)
    assert isinstance(result, type(mesh))
    assert 'selected_points' in result.array_names
    assert result.n_arrays == mesh.n_arrays + 1

    match = (
        'Surface is not closed. Please read the warning in the documentation for\n'
        'this function and either pass `check_surface=False` or repair the surface.'
    )
    with pytest.raises(RuntimeError, match=match):
        mesh.select_interior_points(surf, check_surface=True)
    with pytest.raises(TypeError):
        mesh.select_interior_points(hexbeam, check_surface=True)


@pytest.mark.parametrize('inside_out', [True, False])
def test_select_interior_points_method(sphere, plane, inside_out):
    def _extract_points(method):
        selected_locator = plane.select_interior_points(
            sphere, method=method, inside_out=inside_out
        )
        return plane.extract_points(selected_locator['selected_points'], include_cells=False)

    pts_locator = _extract_points('cell_locator')
    pts_distance = _extract_points('signed_distance')
    assert pts_locator == pts_distance


def test_select_interior_points_raises(sphere, plane):
    match = 'locator_tolerance cannot be used with the signed_distance method.'
    with pytest.raises(ValueError, match=match):
        plane.select_interior_points(sphere, locator_tolerance=0.1)

    plane.select_interior_points(sphere, method='cell_locator', locator_tolerance=0.1)


@pytest.mark.parametrize('method', ['cell_locator', 'signed_distance'])
def test_select_interior_points_empty_mesh(method):
    out = pv.PolyData().select_interior_points(pv.PolyData(), method=method)
    assert isinstance(out, pv.PolyData)
    assert out.array_names == ['selected_points']
    assert out['selected_points'].size == 0


@pytest.mark.parametrize('method', ['cell_locator', 'signed_distance'])
@pytest.mark.parametrize('inside_out', [True, False])
def test_select_interior_points_empty_surface(method, inside_out):
    mesh = pv.Sphere()
    with pv.VtkErrorCatcher() as catcher:
        out = mesh.select_interior_points(pv.PolyData(), method=method, inside_out=inside_out)
    assert catcher.error_events == []
    assert np.array_equal(out['selected_points'], np.full(mesh.n_points, inside_out))


def test_decimate_boundary():
    mesh = examples.load_uniform()
    boundary = mesh.decimate_boundary(progress_bar=True)
    assert boundary.n_points


def test_merge_general(uniform):
    thresh = uniform.threshold_percent([0.2, 0.5], progress_bar=True)  # unstructured grid
    con = uniform.contour()  # poly data
    merged = thresh + con
    assert isinstance(merged, pv.UnstructuredGrid)
    merged = con + thresh
    assert isinstance(merged, pv.UnstructuredGrid)
    # Pure PolyData inputs should yield poly data output
    merged = uniform.extract_surface(algorithm=None) + con
    assert isinstance(merged, pv.PolyData)


def test_merge_active_normals():
    plane = pv.Plane()

    # Check default normals
    default_normal = np.array([0, 0, 1])
    assert np.array_equal(plane['Normals'][0], default_normal)
    assert np.array_equal(plane.active_normals[0], default_normal)
    assert np.array_equal(plane.point_normals[0], default_normal)

    # Customize the normals
    plane['Normals'] *= -1
    negative_normal = -default_normal
    assert np.array_equal(plane['Normals'][0], negative_normal)
    assert np.array_equal(plane.active_normals[0], negative_normal)
    assert np.array_equal(plane.point_normals[0], negative_normal)

    # Now test merge
    merged = pv.merge([plane])
    assert np.array_equal(merged['Normals'][0], negative_normal)
    assert np.array_equal(merged.active_normals[0], negative_normal)
    assert np.array_equal(merged.point_normals[0], negative_normal)


def test_iadd_general(uniform, hexbeam, sphere):
    unstructured = hexbeam
    sphere_shifted = sphere.copy()
    sphere_shifted.points += [1, 1, 1]
    # successful case: poly += poly
    merged = sphere
    merged += sphere_shifted
    assert merged is sphere

    # successful case: unstructured += anything
    merged = unstructured
    merged += uniform
    assert merged is unstructured
    merged += unstructured
    assert merged is unstructured
    merged += sphere
    assert merged is unstructured

    # failing case: poly += non-poly
    merged = sphere
    with pytest.raises(TypeError):
        merged += uniform

    # failing case: uniform += anything
    merged = uniform
    with pytest.raises(TypeError):
        merged += uniform
    with pytest.raises(TypeError):
        merged += unstructured
    with pytest.raises(TypeError):
        merged += sphere


@pytest.mark.expect_vtk_output(
    'Could not locate key vtkExodusIIReader::GLOBAL_TEMPORAL_VARIABLE',
    reason='the downloaded file carries an Exodus key the reader cannot resolve',
)
def test_compute_boundary_mesh_quality():
    mesh = examples.download_can_crushed_vtu()
    qual = mesh.compute_boundary_mesh_quality()
    assert 'DistanceFromCellCenterToFaceCenter' in qual.array_names
    assert 'DistanceFromCellCenterToFacePlane' in qual.array_names
    assert 'AngleFaceNormalAndCellCenterToFaceCenterVector' in qual.array_names


@pytest.mark.parametrize(
    'mesh',
    [
        pv.Sphere(),
        pv.PolyData(),
        pv.Line(),
        pv.ImageData(dimensions=(4, 4, 1)),
        pv.RectilinearGrid(np.arange(4.0), np.arange(4.0), np.array([0.0])),
        pv.StructuredGrid(*np.meshgrid(np.arange(4.0), np.arange(4.0), [0.0], indexing='ij')),
    ],
    ids=['surface', 'empty', 'line', 'image_2d', 'rectilinear_2d', 'structured_2d'],
)
def test_compute_boundary_mesh_quality_without_3d_cells_raises(mesh):
    match = r'Boundary faces are only defined for 3D cells, but the input has none'
    with pytest.raises(ValueError, match=match):
        mesh.compute_boundary_mesh_quality()


def test_compute_derivatives(random_hills):
    mesh = random_hills
    vector = np.zeros((mesh.n_points, 3))
    vector[:, 1] = np.ones(mesh.n_points)
    mesh['vector'] = vector
    derv = mesh.compute_derivative(
        scalars='vector',
        gradient=True,
        divergence=True,
        vorticity=True,
        qcriterion=True,
        progress_bar=True,
    )
    assert 'gradient' in derv.array_names
    assert np.shape(derv['gradient'])[0] == mesh.n_points
    assert np.shape(derv['gradient'])[1] == 9

    assert 'divergence' in derv.array_names
    assert np.shape(derv['divergence'])[0] == mesh.n_points
    assert len(np.shape(derv['divergence'])) == 1

    assert 'vorticity' in derv.array_names
    assert np.shape(derv['vorticity'])[0] == mesh.n_points
    assert np.shape(derv['vorticity'])[1] == 3

    assert 'qcriterion' in derv.array_names
    assert np.shape(derv['qcriterion'])[0] == mesh.n_points
    assert len(np.shape(derv['qcriterion'])) == 1

    derv = mesh.compute_derivative(
        scalars='vector',
        gradient='gradienttest',
        divergence='divergencetest',
        vorticity='vorticitytest',
        qcriterion='qcriteriontest',
        progress_bar=True,
    )
    assert 'gradienttest' in derv.array_names
    assert np.shape(derv['gradienttest'])[0] == mesh.n_points
    assert np.shape(derv['gradienttest'])[1] == 9

    assert 'divergencetest' in derv.array_names
    assert np.shape(derv['divergencetest'])[0] == mesh.n_points
    assert len(np.shape(derv['divergencetest'])) == 1

    assert 'vorticitytest' in derv.array_names
    assert np.shape(derv['vorticitytest'])[0] == mesh.n_points
    assert np.shape(derv['vorticitytest'])[1] == 3

    assert 'qcriteriontest' in derv.array_names
    assert np.shape(derv['qcriteriontest'])[0] == mesh.n_points
    assert len(np.shape(derv['qcriteriontest'])) == 1

    grad = mesh.compute_derivative(scalars='Elevation', gradient=True, progress_bar=True)
    assert 'gradient' in grad.array_names
    assert np.shape(grad['gradient'])[0] == mesh.n_points
    assert np.shape(grad['gradient'])[1] == 3

    grad = mesh.compute_derivative(
        scalars='Elevation',
        gradient=True,
        faster=True,
        progress_bar=True,
    )
    assert 'gradient' in grad.array_names
    assert np.shape(grad['gradient'])[0] == mesh.n_points
    assert np.shape(grad['gradient'])[1] == 3

    grad = mesh.compute_derivative(scalars='vector', gradient=True, faster=True, progress_bar=True)
    assert 'gradient' in grad.array_names
    assert np.shape(grad['gradient'])[0] == mesh.n_points
    assert np.shape(grad['gradient'])[1] == 9

    with pytest.raises(ValueError):  # noqa: PT011
        grad = mesh.compute_derivative(scalars='Elevation', gradient=False, progress_bar=True)

    with pytest.raises(TypeError):
        derv = mesh.compute_derivative(object)

    mesh.point_data.clear()
    with pytest.raises(MissingDataError):
        derv = mesh.compute_derivative()


@pytest.mark.parametrize('rebase_coordinates', [True, False])
def test_extract_subset(uniform, rebase_coordinates):
    offset = (1, 2, 3)
    dict_ = {'foo': 'bar'}
    origin = (1.1, 2.2, 3.3)
    direction_matrix = pv.Transform().rotate_x(30.0, point=(3.0, 4.0, 5.0)).matrix[:3, :3]
    uniform.user_dict = dict_
    uniform.offset = offset
    uniform.origin = origin
    uniform.direction_matrix = direction_matrix

    new_offset = (2, 4, 6)
    new_dims = 4, 3, 2
    extent = pv.ImageData(dimensions=new_dims, offset=new_offset).extent
    voi = uniform.extract_subset(extent, progress_bar=True, rebase_coordinates=rebase_coordinates)
    assert isinstance(voi, pv.ImageData)
    assert voi is not uniform
    assert voi.spacing == uniform.spacing
    assert voi.dimensions == new_dims
    assert voi.array_names == uniform.array_names
    assert voi.user_dict == dict_

    if rebase_coordinates:
        # Test that we fix the confusing issue from extents in
        #   https://gitlab.kitware.com/vtk/vtk/-/issues/17938
        assert voi.origin != origin
        assert np.allclose(voi.origin, voi.points[0])
        relative_offset = tuple(new_offset[i] - offset[i] for i in range(3))
        dims = uniform.dimensions
        start_idx = np.arange(np.prod(dims)).reshape(dims, order='F')[relative_offset]
        assert np.allclose(voi.points[0], uniform.points[start_idx])
        assert voi.offset != new_offset
        assert voi.offset == (0, 0, 0)
    else:
        assert voi.origin == origin
        assert voi.offset == new_offset

    # Test same output as using slice_index
    cropped = uniform.slice_index(
        [extent[0], extent[1] + 1],
        [extent[2], extent[3] + 1],
        [extent[4], extent[5] + 1],
        index_mode='extent',
        rebase_coordinates=rebase_coordinates,
    )
    assert cropped == voi

    # Test same output as using crop
    cropped = uniform.crop(extent=extent, rebase_coordinates=rebase_coordinates)
    assert cropped == voi


@pytest.mark.parametrize('rebase_coordinates', [True, False])
def test_extract_subset_rate_nonzero_origin_and_rotation(rebase_coordinates):
    origin = (10.1, -20.2, 30.3)
    spacing = (2.0, 3.0, 4.0)
    direction_matrix = pv.Transform().rotate_x(30.0).rotate_y(21.0).matrix[:3, :3]
    grid = pv.ImageData(
        dimensions=(20, 20, 20),
        spacing=spacing,
        origin=origin,
        offset=(-6, -6, -6),
    )
    grid.direction_matrix = direction_matrix
    grid['id'] = np.arange(grid.n_points)

    voi = (-6, 6, -4, 8, 2, 10)
    rate = (3, 2, 2)
    subset = grid.extract_subset(voi, rate=rate, rebase_coordinates=rebase_coordinates)

    assert np.allclose(subset.spacing, np.multiply(spacing, rate))
    assert np.allclose(subset.direction_matrix, direction_matrix)
    assert np.allclose(subset.points, grid.points[subset['id']])

    if rebase_coordinates:
        assert subset.offset == (0, 0, 0)
        assert np.allclose(subset.origin, subset.points[0])
    else:
        assert np.allclose(subset.origin, origin)
        assert subset.offset == (-2, -2, 1)


@pytest.mark.parametrize(
    'voi',
    [(-5, 5, 0, 5, 0, 5), (0, 100, 0, 5, 0, 5), (0, 5, 0, 5, 0, 100)],
)
def test_extract_subset_voi_outside_extent_raises(uniform, voi):
    match = (
        f"The requested volume of interest {voi} is outside the input's extent {uniform.extent}."
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        uniform.extract_subset(voi)


@pytest.mark.parametrize(
    ('voi', 'rate'),
    [
        ((1, 9, 0, 9, 0, 9), (3, 1, 1)),
        ((0, 9, -5, 9, 0, 9), (1, 2, 1)),
        ((0, 9, 0, 9, 4, 9), (2, 2, 3)),
    ],
)
def test_extract_subset_rate_voi_not_multiple_raises(voi, rate):
    image = pv.ImageData(dimensions=(16, 16, 16), offset=(-6, -6, -6))
    match = (
        f'The minimum indices {voi[::2]} of the volume of interest must be multiples of the '
        f'sampling rate {rate} when `rebase_coordinates` is False.'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        image.extract_subset(voi, rate=np.array(rate), rebase_coordinates=False)

    image['id'] = np.arange(image.n_points)
    subset = image.extract_subset(voi, rate=rate)
    assert np.allclose(subset.points, image.points[subset['id']])


@pytest.mark.parametrize(
    ('rate', 'match'),
    [
        ((2, 1), 'rate has shape (2,) which is not allowed.'),
        (2, 'rate has shape () which is not allowed.'),
        ((2.5, 1, 1), 'rate must have integer-like values.'),
        ((0, 1, 1), 'rate values must all be greater than or equal to 1.0.'),
        ((1, -2, 1), 'rate values must all be greater than or equal to 1.0.'),
    ],
)
@pytest.mark.parametrize('rebase_coordinates', [True, False])
def test_extract_subset_rate_invalid_raises(uniform, rate, match, rebase_coordinates):
    with pytest.raises(ValueError, match=re.escape(match)):
        uniform.extract_subset(uniform.extent, rate=rate, rebase_coordinates=rebase_coordinates)


@pytest.mark.parametrize(
    ('voi', 'rate'),
    [((-6, 9, -4, 9, 3, 9), (3, 2, 1)), ((1, 9, -5, 9, 4, 9), (1, 1, 1))],
)
def test_extract_subset_rate_voi_multiple(voi, rate):
    image = pv.ImageData(dimensions=(16, 16, 16), offset=(-6, -6, -6))
    image['id'] = np.arange(image.n_points)
    subset = image.extract_subset(voi, rate=rate, rebase_coordinates=False)
    assert subset.origin == image.origin
    assert np.allclose(subset.points, image.points[subset['id']])


def test_gaussian_smooth_output_type():
    volume = examples.load_uniform()
    volume_smooth = volume.gaussian_smooth()
    assert isinstance(volume_smooth, pv.ImageData)
    volume_smooth = volume.gaussian_smooth(scalars='Spatial Point Data')
    assert isinstance(volume_smooth, pv.ImageData)


def test_gaussian_smooth_constant_data():
    point_data = np.ones((10, 10, 10))
    volume = pv.ImageData(dimensions=(10, 10, 10))
    volume.point_data['point_data'] = point_data.flatten(order='F')
    volume_smoothed = volume.gaussian_smooth()
    assert np.allclose(volume.point_data['point_data'], volume_smoothed.point_data['point_data'])


def test_gaussian_smooth_outlier():
    point_data = np.ones((10, 10, 10))
    point_data[4, 4, 4] = 100
    volume = pv.ImageData(dimensions=(10, 10, 10))
    volume.point_data['point_data'] = point_data.flatten(order='F')
    volume_smoothed = volume.gaussian_smooth()
    assert volume_smoothed.get_data_range()[1] < volume.get_data_range()[1]


def test_gaussian_smooth_cell_data_specified():
    point_data = np.zeros((10, 10, 10))
    cell_data = np.zeros((9, 9, 9))
    volume = pv.ImageData(dimensions=(10, 10, 10))
    volume.point_data['point_data'] = point_data.flatten(order='F')
    volume.cell_data['cell_data'] = cell_data.flatten(order='F')
    with pytest.raises(ValueError):  # noqa: PT011
        volume.gaussian_smooth(scalars='cell_data')


def test_gaussian_smooth_cell_data_active():
    point_data = np.zeros((10, 10, 10))
    cell_data = np.zeros((9, 9, 9))
    volume = pv.ImageData(dimensions=(10, 10, 10))
    volume.point_data['point_data'] = point_data.flatten(order='F')
    volume.cell_data['cell_data'] = cell_data.flatten(order='F')
    volume.set_active_scalars('cell_data')
    with pytest.raises(ValueError):  # noqa: PT011
        volume.gaussian_smooth()


def test_median_smooth_output_type():
    volume = examples.load_uniform()
    volume_smooth = volume.median_smooth()
    assert isinstance(volume_smooth, pv.ImageData)
    volume_smooth = volume.median_smooth(scalars='Spatial Point Data')
    assert isinstance(volume_smooth, pv.ImageData)


def test_median_smooth_constant_data():
    point_data = np.ones((10, 10, 10))
    volume = pv.ImageData(dimensions=(10, 10, 10))
    volume.point_data['point_data'] = point_data.flatten(order='F')
    volume_smoothed = volume.median_smooth()
    assert np.array_equal(
        volume.point_data['point_data'], volume_smoothed.point_data['point_data']
    )


def test_median_smooth_outlier():
    point_data = np.ones((10, 10, 10))
    point_data_outlier = point_data.copy()
    point_data_outlier[4, 4, 4] = 100
    volume = pv.ImageData(dimensions=(10, 10, 10))
    volume.point_data['point_data'] = point_data.flatten(order='F')
    volume_outlier = pv.ImageData(dimensions=(10, 10, 10))
    volume_outlier.point_data['point_data'] = point_data_outlier.flatten(order='F')
    volume_outlier_smoothed = volume_outlier.median_smooth()
    assert np.array_equal(
        volume.point_data['point_data'],
        volume_outlier_smoothed.point_data['point_data'],
    )


def test_image_dilate_erode_raises():
    volume = pv.ImageData(dimensions=(10, 10, 10))
    with pytest.raises(DeprecationError, match='image_dilate_erode is deprecated'):
        volume.image_dilate_erode()


def test_image_threshold_output_type(uniform):
    threshold = 10  # 'random' value
    volume_thresholded = uniform.image_threshold(threshold)
    assert isinstance(volume_thresholded, pv.ImageData)
    volume_thresholded = uniform.image_threshold(threshold, scalars='Spatial Point Data')
    assert isinstance(volume_thresholded, pv.ImageData)


def test_image_threshold_raises(uniform):
    match = 'Threshold must have one or two values, got 3.'
    with pytest.raises(ValueError, match=match):
        uniform.image_threshold([1, 2, 3])


@pytest.mark.parametrize('value_dtype', [float, int])
@pytest.mark.parametrize('array_dtype', [float, int, np.uint8])
def test_image_threshold_dtype(value_dtype, array_dtype):
    image = pv.ImageData(dimensions=(2, 2, 2))
    thresh_value = value_dtype(4)
    assert type(thresh_value) is value_dtype

    data_array = np.array(range(8), dtype=array_dtype)
    image['Data'] = data_array

    thresh = image.image_threshold(thresh_value)
    assert thresh['Data'].dtype == np.dtype(array_dtype)

    expected_array = [0, 0, 0, 0, 1, 1, 1, 1]
    actual_array = thresh['Data']
    assert np.array_equal(actual_array, expected_array)

    assert image['Data'].dtype == thresh['Data'].dtype


def test_image_threshold_cell_data():
    image = pv.ImageData(dimensions=(5, 4, 3))
    image.cell_data['cell'] = np.arange(image.n_cells, dtype=float)
    image.point_data['point'] = np.arange(image.n_points, dtype=float)

    thresh = image.image_threshold([10, 20], scalars='cell', preference='cell')

    assert thresh.dimensions == image.dimensions
    assert thresh.point_data.keys() == ['point']
    assert thresh.cell_data.keys() == ['cell']
    assert thresh.active_scalars_name == 'cell'
    expected = (np.arange(image.n_cells) >= 10) & (np.arange(image.n_cells) <= 20)
    assert np.array_equal(thresh.cell_data['cell'], expected.astype(float))
    assert np.array_equal(thresh.point_data['point'], image.point_data['point'])


def test_image_threshold_non_active_scalars():
    image = pv.ImageData(dimensions=(2, 2, 2))
    image['integers'] = np.arange(8, dtype=np.int64)
    image['floats'] = np.arange(8, dtype=float) + 0.5

    # The named array, not the active scalars, sets the output dtype and values
    image.set_active_scalars('integers')
    thresh = image.image_threshold(3, scalars='floats', in_value=None, out_value=None)
    assert thresh['floats'].dtype == float
    assert np.array_equal(thresh['floats'], image['floats'])
    assert thresh.active_scalars_name == 'floats'

    image.set_active_scalars('floats')
    thresh = image.image_threshold(3, scalars='integers')
    assert thresh['integers'].dtype == np.int64
    assert np.array_equal(thresh['integers'], [0, 0, 0, 1, 1, 1, 1, 1])


@pytest.mark.skipif(pv.vtk_version_info < (9, 7), reason='int64 is cast to float')
def test_image_threshold_int64_exact():
    image = pv.ImageData(dimensions=(2, 2, 2))
    values = np.array([2**53 + 1, 2**53 + 3, 0, 1, 2, 3, 4, 5], dtype=np.int64)
    image['data'] = values
    thresh = image.image_threshold(2**53, in_value=None, out_value=0)
    assert thresh['data'].dtype == np.int64
    assert np.array_equal(thresh['data'], [2**53 + 1, 2**53 + 3, 0, 0, 0, 0, 0, 0])


def test_image_threshold_wrong_threshold_length():
    threshold = (10, 10, 10)  # tuple with too many values
    volume = examples.load_uniform()
    with pytest.raises(ValueError):  # noqa: PT011
        volume.image_threshold(threshold)


def test_image_threshold_wrong_threshold_type():
    threshold = {'min': 0, 'max': 10}  # dict thresh
    volume = examples.load_uniform()
    with pytest.raises(TypeError):
        volume.image_threshold(threshold)


@pytest.mark.parametrize('in_value', [1, None])
@pytest.mark.parametrize('out_value', [0, None])
def test_image_threshold_upper(in_value, out_value):
    threshold = 0  # 'random' value
    array_shape = (3, 3, 3)
    in_value_location = (1, 1, 1)
    point_data = np.ones(array_shape)
    in_value_mask = np.zeros(array_shape, dtype=bool)
    in_value_mask[in_value_location] = True
    point_data[in_value_mask] = 100  # the only 'in' value
    point_data[~in_value_mask] = -100  # out values
    volume = pv.ImageData(dimensions=array_shape)
    volume.point_data['point_data'] = point_data.flatten(order='F')
    point_data_thresholded = point_data.copy()
    if in_value is not None:
        point_data_thresholded[in_value_mask] = in_value
    if out_value is not None:
        point_data_thresholded[~in_value_mask] = out_value
    volume_thresholded = volume.image_threshold(threshold, in_value=in_value, out_value=out_value)
    assert np.array_equal(
        volume_thresholded.point_data['point_data'],
        point_data_thresholded.flatten(order='F'),
    )


@pytest.mark.parametrize('in_value', [1, None])
@pytest.mark.parametrize('out_value', [0, None])
def test_image_threshold_between(in_value, out_value):
    threshold = [-10, 10]  # 'random' values
    array_shape = (3, 3, 3)
    in_value_location = (1, 1, 1)
    low_value_location = (1, 1, 2)
    point_data = np.ones(array_shape)
    in_value_mask = np.zeros(array_shape, dtype=bool)
    in_value_mask[in_value_location] = True
    point_data[in_value_mask] = 0  # the only 'in' value
    point_data[~in_value_mask] = 100  # out values
    point_data[low_value_location] = -100  # add a value below the threshold also
    volume = pv.ImageData(dimensions=array_shape)
    volume.point_data['point_data'] = point_data.flatten(order='F')
    point_data_thresholded = point_data.copy()
    if in_value is not None:
        point_data_thresholded[in_value_mask] = in_value
    if out_value is not None:
        point_data_thresholded[~in_value_mask] = out_value
    volume_thresholded = volume.image_threshold(threshold, in_value=in_value, out_value=out_value)
    assert np.array_equal(
        volume_thresholded.point_data['point_data'],
        point_data_thresholded.flatten(order='F'),
    )


def test_extract_subset_structured():
    structured = examples.load_structured()
    voi = structured.extract_subset([0, 3, 1, 4, 0, 1])
    assert isinstance(voi, pv.StructuredGrid)
    assert voi.dimensions == (4, 4, 1)


@pytest.fixture
def structured_grids_split_coincident():
    """Two structured grids which are coincident along second axis (axis=1), and
    the grid from which they were extracted.
    """
    structured = examples.load_structured()
    point_data = (np.ones((80, 80)) * np.arange(0, 80)).ravel(order='F')
    cell_data = (np.ones((79, 79)) * np.arange(0, 79)).T.ravel(order='F')
    structured.point_data['point_data'] = point_data
    structured.cell_data['cell_data'] = cell_data
    voi_1 = structured.extract_subset([0, 80, 0, 40, 0, 1])
    voi_2 = structured.extract_subset([0, 80, 40, 80, 0, 1])
    return voi_1, voi_2, structured


@pytest.fixture
def structured_grids_split_disconnected():
    """Two structured grids which are disconnected."""
    structured = examples.load_structured()
    point_data = (np.ones((80, 80)) * np.arange(0, 80)).ravel(order='F')
    cell_data = (np.ones((79, 79)) * np.arange(0, 79)).T.ravel(order='F')
    structured.point_data['point_data'] = point_data
    structured.cell_data['cell_data'] = cell_data
    voi_1 = structured.extract_subset([0, 80, 0, 40, 0, 1])
    voi_2 = structured.extract_subset([0, 80, 45, 80, 0, 1])
    return voi_1, voi_2


def test_concatenate_structured(structured_grids_split_coincident):
    voi_1, voi_2, structured = structured_grids_split_coincident
    joined = voi_1.concatenate(voi_2, axis=1)
    assert structured.points == pytest.approx(joined.points)
    assert structured.volume == pytest.approx(joined.volume)
    assert structured.point_data['point_data'] == pytest.approx(joined.point_data['point_data'])
    assert structured.cell_data['cell_data'] == pytest.approx(joined.cell_data['cell_data'])


def test_concatenate_structured_bad_dimensions(structured_grids_split_coincident):
    voi_1, voi_2, _structured = structured_grids_split_coincident

    # test invalid dimensions
    with pytest.raises(ValueError):  # noqa: PT011
        voi_1.concatenate(voi_2, axis=0)

    with pytest.raises(ValueError):  # noqa: PT011
        voi_1.concatenate(voi_2, axis=2)


def test_concatenate_structured_bad_inputs(structured_grids_split_coincident):
    voi_1, voi_2, _structured = structured_grids_split_coincident
    with pytest.raises(RuntimeError):
        voi_1.concatenate(voi_2, axis=3)


def test_concatenate_structured_bad_point_data(structured_grids_split_coincident):
    voi_1, voi_2, _structured = structured_grids_split_coincident
    voi_1['point_data'] = voi_1['point_data'] * 2.0
    with pytest.raises(RuntimeError, match='`point_data` is not identical'):
        voi_1.concatenate(voi_2, axis=1)


def test_concatenate_structured_disconnected(structured_grids_split_disconnected):
    voi_1, voi_2 = structured_grids_split_disconnected
    with pytest.raises(RuntimeError):
        voi_1.concatenate(voi_2, axis=1)


def test_concatenate_structured_different_arrays(structured_grids_split_coincident):
    voi_1, voi_2, _structured = structured_grids_split_coincident
    point_data = voi_1.point_data.pop('point_data')
    with pytest.raises(RuntimeError):
        voi_1.concatenate(voi_2, axis=1)

    voi_1.point_data['point_data'] = point_data
    voi_1.cell_data.remove('cell_data')
    with pytest.raises(RuntimeError):
        voi_1.concatenate(voi_2, axis=1)


def test_structured_add_non_grid():
    grid = examples.load_structured()
    merged = grid + examples.load_hexbeam()
    assert isinstance(merged, pv.UnstructuredGrid)


def test_poly_data_strip():
    mesh = examples.load_airplane()
    slc = mesh.slice(normal='z', origin=(0, 0, -10))
    stripped = slc.strip(progress_bar=True)
    assert stripped.n_cells == 1


def test_shrink():
    mesh = pv.Sphere()
    shrunk = mesh.shrink(shrink_factor=0.8, progress_bar=True)
    assert shrunk.n_cells == mesh.n_cells
    assert shrunk.area < mesh.area
    mesh = examples.load_uniform()
    shrunk = mesh.shrink(shrink_factor=0.8, progress_bar=True)
    assert shrunk.n_cells == mesh.n_cells
    assert shrunk.volume < mesh.volume


def test_tessellate():
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 2.0, 0.0],
            [1.0, 0.5, 0.0],
            [1.5, 1.5, 0.0],
            [0.5, 1.5, 0.0],
        ],
    )
    cells = np.array([6, 0, 1, 2, 3, 4, 5])
    cell_types = np.array([CellType.QUADRATIC_TRIANGLE])
    ugrid = pv.UnstructuredGrid(cells, cell_types, points)
    tessellated = ugrid.tessellate(progress_bar=True)
    assert tessellated.n_cells > ugrid.n_cells
    assert tessellated.n_points > ugrid.n_points
    assert ugrid.tessellate(max_n_subdivide=6).n_cells > tessellated.n_cells
    assert ugrid.tessellate(merge_points=False).n_points > tessellated.n_points
    pdata = pv.PolyData()
    with pytest.raises(TypeError):
        tessellated = pdata.tessellate(progress_bar=True)


# VTK master no longer repeats the first ring of points to close a full sweep.
# https://gitlab.kitware.com/vtk/vtk/-/issues/20231
# https://gitlab.kitware.com/vtk/vtk/-/merge_requests/13987
FULL_SWEEP_RINGS = 0 if pv.vtk_version_info >= (9, 7, 99) else 1  # >= (9, 8, 0)


def test_extrude_rotate():
    resolution = 4
    line = pv.Line(pointa=(0, 0, 0), pointb=(1, 0, 0))

    with pytest.raises(ValueError):  # noqa: PT011
        line.extrude_rotate(resolution=0, capping=True)

    poly = line.extrude_rotate(resolution=resolution, progress_bar=True, capping=True)
    assert poly.n_cells == line.n_points - 1
    assert poly.n_points == (resolution + FULL_SWEEP_RINGS) * line.n_points
    assert poly.strips[1:].max() < poly.n_points

    translation = 10.0
    dradius = 1.0
    poly = line.extrude_rotate(
        translation=translation,
        dradius=dradius,
        progress_bar=True,
        capping=True,
    )
    zmax = poly.bounds.z_max
    assert zmax == translation
    xmax = poly.bounds.x_max
    assert xmax == line.bounds.x_max + dradius

    poly = line.extrude_rotate(angle=90.0, progress_bar=True, capping=True)
    xmin = poly.bounds.x_min
    xmax = poly.bounds.x_max
    ymin = poly.bounds.y_min
    ymax = poly.bounds.y_max
    assert xmin == line.bounds.x_min
    assert xmax == line.bounds.x_max
    assert ymin == line.bounds.x_min
    assert ymax == line.bounds.x_max

    rotation_axis = (0, 1, 0)
    poly = line.extrude_rotate(
        rotation_axis=rotation_axis,
        resolution=resolution,
        progress_bar=True,
        capping=True,
    )
    assert poly.n_cells == line.n_points - 1
    assert poly.n_points == (resolution + FULL_SWEEP_RINGS) * line.n_points

    with pytest.raises(ValueError):  # noqa: PT011
        line.extrude_rotate(rotation_axis=[1, 2], capping=True)


def test_extrude_rotate_inplace():
    resolution = 4
    poly = pv.Line(pointa=(0, 0, 0), pointb=(1, 0, 0))
    old_line = poly.copy()
    poly.extrude_rotate(resolution=resolution, inplace=True, progress_bar=True, capping=True)
    assert poly.n_cells == old_line.n_points - 1
    assert poly.n_points == (resolution + FULL_SWEEP_RINGS) * old_line.n_points


def test_extrude_trim():
    direction = (0, 0, 1)
    mesh = pv.Plane(
        center=(0, 0, 0),
        direction=direction,
        i_size=1,
        j_size=1,
        i_resolution=10,
        j_resolution=10,
    )
    trim_surface = pv.Plane(
        center=(0, 0, 1),
        direction=direction,
        i_size=2,
        j_size=2,
        i_resolution=20,
        j_resolution=20,
    )
    poly = mesh.extrude_trim(direction, trim_surface)
    assert np.isclose(poly.volume, 1.0)


@pytest.mark.parametrize('extrusion', ['boundary_edges', 'all_edges'])
@pytest.mark.parametrize(
    'capping',
    ['intersection', 'minimum_distance', 'maximum_distance', 'average_distance'],
)
def test_extrude_trim_strategy(extrusion, capping):
    direction = (0, 0, 1)
    mesh = pv.Plane(
        center=(0, 0, 0),
        direction=direction,
        i_size=1,
        j_size=1,
        i_resolution=10,
        j_resolution=10,
    )
    trim_surface = pv.Plane(
        center=(0, 0, 1),
        direction=direction,
        i_size=2,
        j_size=2,
        i_resolution=20,
        j_resolution=20,
    )
    poly = mesh.extrude_trim(direction, trim_surface, extrusion=extrusion, capping=capping)
    assert isinstance(poly, pv.PolyData)
    assert poly.n_cells
    assert poly.n_points


def test_extrude_trim_catch():
    direction = (0, 0, 1)
    mesh = pv.Plane()
    trim_surface = pv.Plane()
    with pytest.raises(ValueError):  # noqa: PT011
        _ = mesh.extrude_trim(direction, trim_surface, extrusion='Invalid strategy')
    with pytest.raises(TypeError, match='extrusion must be an instance of'):
        _ = mesh.extrude_trim(direction, trim_surface, extrusion=0)
    with pytest.raises(ValueError):  # noqa: PT011
        _ = mesh.extrude_trim(direction, trim_surface, capping='Invalid strategy')
    with pytest.raises(TypeError, match='capping must be an instance of'):
        _ = mesh.extrude_trim(direction, trim_surface, capping=0)
    with pytest.raises(TypeError):
        _ = mesh.extrude_trim('foobar', trim_surface)
    with pytest.raises(ValueError, match='direction has shape'):
        _ = mesh.extrude_trim([1, 2], trim_surface)


def test_extrude_trim_inplace():
    direction = (0, 0, 1)
    mesh = pv.Plane(
        center=(0, 0, 0),
        direction=direction,
        i_size=1,
        j_size=1,
        i_resolution=10,
        j_resolution=10,
    )
    trim_surface = pv.Plane(
        center=(0, 0, 1),
        direction=direction,
        i_size=2,
        j_size=2,
        i_resolution=20,
        j_resolution=20,
    )
    mesh.extrude_trim(direction, trim_surface, inplace=True, progress_bar=True)
    assert np.isclose(mesh.volume, 1.0)


@pytest.mark.parametrize('inplace', [True, False])
def test_subdivide_adaptive(sphere, inplace):
    orig_n_faces = sphere.n_faces
    sub = sphere.subdivide_adaptive(
        max_edge_len=0.01,
        max_tri_area=0.001,
        max_n_tris=100000,
        max_n_passes=2,
        inplace=inplace,
        progress_bar=True,
    )
    assert sub.n_faces > orig_n_faces
    if inplace:
        assert sphere.n_faces == sub.n_faces


def test_invalid_subdivide_adaptive(cube):
    # check non-triangulated
    with pytest.raises(NotAllTrianglesError):
        cube.subdivide_adaptive()


def test_collision(sphere):
    moved_sphere = sphere.translate((0.5, 0, 0), inplace=False)
    output, n_collision = sphere.collision(moved_sphere)
    assert isinstance(output, pv.PolyData)
    assert n_collision > 40
    assert 'ContactCells' in output.field_data

    # test no collision
    moved_sphere.translate((1000, 0, 0), inplace=True)
    _, n_collision = sphere.collision(moved_sphere)
    assert not n_collision


def test_collision_solid_non_triangle(hexbeam):
    # test non-triangular mesh with a unstructured grid
    cube = pv.Cube()
    output, n_collision = cube.collision(hexbeam)
    assert isinstance(output, pv.PolyData)
    assert n_collision > 40
    assert 'ContactCells' in output.field_data
    assert output.is_all_triangles


def test_reconstruct_surface_poly(sphere):
    pc = pv.wrap(sphere.points)
    surf = pc.reconstruct_surface(nbr_sz=10, sample_spacing=50)
    assert surf.is_all_triangles


@pytest.mark.parametrize(
    ('points', 'estimate'),
    [
        (pv.Sphere().points, (np.prod(pv.Sphere().bounds_size) / pv.Sphere().n_points) ** (1 / 3)),
        (pv.Plane().points, (1 / 121) ** (1 / 2)),
        (pv.Plane().points + np.linspace([0, 0, 0], [0, 0, 1e-12], 121), (1 / 121) ** (1 / 2)),
        (pv.ImageData(dimensions=(5, 1, 5)).points, (4 * 4 / 25) ** (1 / 2)),
        ([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], 2 / 3),
    ],
    ids=['sphere', 'plane', 'thin_plane', 'image_2d', 'line'],
)
def test_reconstruct_surface_estimate_sample_spacing(points, estimate):
    mesh = pv.PolyData(points)
    surf = mesh.reconstruct_surface()
    expected = mesh.reconstruct_surface(sample_spacing=estimate)
    assert surf.n_cells
    assert surf.n_cells == expected.n_cells
    assert np.allclose(surf.points, expected.points)


@pytest.mark.parametrize('sample_spacing', [0, -1])
def test_reconstruct_surface_sample_spacing_raises(sphere, sample_spacing):
    match = 'sample_spacing values must all be greater than 0'
    with pytest.raises(ValueError, match=match):
        sphere.reconstruct_surface(sample_spacing=sample_spacing)


def test_reconstruct_surface_coincident_points():
    mesh = pv.PolyData([[1.0, 2.0, 3.0]] * 3)
    match = 'all points are coincident'
    with pytest.raises(ValueError, match=match):
        mesh.reconstruct_surface()
    assert mesh.reconstruct_surface(sample_spacing=0.05).n_cells


def test_is_manifold(sphere, plane):
    assert sphere.is_manifold
    assert not plane.is_manifold


def test_reconstruct_surface_unstructured():
    mesh = examples.load_hexbeam().reconstruct_surface()
    assert isinstance(mesh, pv.PolyData)
    assert mesh.n_points


def test_integrate_data_datasets(datasets):
    """Test multiple dataset types."""
    for dataset in datasets:
        integrated = dataset.integrate_data()
        if isinstance(dataset, pv.PointSet):
            # PointSet has no cells, so there is no area or volume to integrate
            assert integrated.array_names == []
        elif 'Area' in integrated.array_names:
            assert integrated['Area'] > 0
        elif 'Volume' in integrated.array_names:
            assert integrated['Volume'] > 0
        else:  # pragma: no cover -- parametrize covers every case
            msg = 'Unexpected integration'
            raise ValueError(msg)


def test_integrate_data_pointset(pointset):
    integrated = pointset.integrate_data()
    assert isinstance(integrated, pv.UnstructuredGrid)
    assert integrated.n_cells == 1


@pytest.mark.parametrize('name', ['streamlines', 'streamlines_from_source'])
def test_streamlines_pointset_raises(pointset, name):
    pointset['vectors'] = np.tile([1.0, 0.0, 0.0], (pointset.n_points, 1))
    kwargs = {
        'streamlines': dict(n_points=2),
        'streamlines_from_source': dict(source=pv.PolyData(pointset.points[:1])),
    }[name]
    with pytest.raises(pv.PointSetCellOperationError, match='PointSets contain no cells'):
        getattr(pointset, name)(vectors='vectors', **kwargs)


def test_integrate_data():
    """Test specific case."""
    # sphere with radius = 0.5, area = pi
    # increase resolution to increase precision
    sphere = pv.Sphere(theta_resolution=100, phi_resolution=100)
    sphere.cell_data['cdata'] = 2 * np.ones(sphere.n_cells)
    sphere.point_data['pdata'] = 3 * np.ones(sphere.n_points)

    integrated = sphere.integrate_data()
    assert np.isclose(integrated['Area'], np.pi, rtol=1e-3)
    assert np.isclose(integrated['cdata'], 2 * np.pi, rtol=1e-3)
    assert np.isclose(integrated['pdata'], 3 * np.pi, rtol=1e-3)


def test_align():
    # Create a simple mesh
    source = pv.Cylinder(resolution=30).triangulate().subdivide(1)
    transformed = source.rotate_y(20).rotate_z(25).translate([-0.75, -0.5, 0.5])

    # Perform ICP registration
    aligned = transformed.align(source)

    _, matrix = transformed.align(source, return_matrix=True)
    assert isinstance(matrix, np.ndarray)

    # Check if the number of points in the aligned mesh is the same as the original mesh
    assert source.n_points == aligned.n_points

    _, closest_points = aligned.find_closest_cell(source.points, return_closest_point=True)
    dist = np.linalg.norm(source.points - closest_points, axis=1)
    assert np.abs(dist).mean() < 1e-3


def test_align_xyz():
    mesh = examples.download_oblique_cone()
    aligned = mesh.align_xyz()
    assert np.allclose(aligned.center, (0, 0, 0))

    aligned = mesh.align_xyz(centered=False)
    assert np.allclose(aligned.center, mesh.center)


def test_align_xyz_rectilinear():
    grid = pv.RectilinearGrid([0, 1], [0, 2], [0, 0.5])
    aligned = grid.align_xyz(centered=False)
    assert isinstance(aligned, pv.RectilinearGrid)
    expected = np.array([-1, 1, -0.5, 0.5, -0.25, 0.25]) + np.repeat(grid.center, 2)
    assert np.allclose(aligned.bounds, expected)

    grid = examples.load_rectilinear()
    aligned = grid.align_xyz(centered=False)
    assert sorted(aligned.dimensions) == sorted(grid.dimensions)
    assert np.allclose(sorted(aligned['Random Data']), sorted(grid['Random Data']))

    box = grid.oriented_bounding_box()
    assert np.allclose(box.bounds, grid.bounds)


def test_align_xyz_merge_points():
    xyz_axes = np.eye(3)
    points = np.vstack([xyz_axes, -xyz_axes])
    # Add a bunch of duplicate points at +Z
    biased_axis = xyz_axes[2]
    points_with_duplicates = np.vstack([points, [biased_axis.tolist()] * 100])

    _, matrix_no_duplicates = pv.PolyData(points).align_xyz(return_matrix=True)
    _, matrix_with_duplicates_merged = pv.PolyData(points_with_duplicates).align_xyz(
        merge_points=True, return_matrix=True
    )
    _, matrix_with_duplicates_not_merged = pv.PolyData(points_with_duplicates).align_xyz(
        merge_points=False, return_matrix=True
    )

    axes_no_duplicates = matrix_no_duplicates[:3, :3]
    axes_with_duplicates_merged = matrix_with_duplicates_merged[:3, :3]
    axes_with_duplicates_not_merged = matrix_with_duplicates_not_merged[:3, :3]

    # Duplicates removed - expect same result
    assert np.array_equal(axes_no_duplicates, xyz_axes)
    assert np.array_equal(axes_with_duplicates_merged, xyz_axes)
    assert not np.array_equal(axes_with_duplicates_not_merged, xyz_axes)

    # Duplicates not removed - expect principal axis is the biased axis
    assert np.array_equal(axes_with_duplicates_not_merged[0], biased_axis)


def test_align_xyz_cell_centers():
    ellipse = pv.ParametricEllipsoid(1, 2, 3)
    _, matrix = ellipse.align_xyz(cell_centers=False, return_matrix=True)
    axes = matrix[:3, :3]
    expected_axes = pv.principal_axes(ellipse.points)
    assert np.array_equal(np.abs(axes), np.abs(expected_axes))

    _, matrix = ellipse.align_xyz(cell_centers=True, return_matrix=True)
    axes = matrix[:3, :3]
    expected_axes = pv.principal_axes(ellipse.cell_centers().points)
    assert np.array_equal(np.abs(axes), np.abs(expected_axes))


def test_align_xyz_cell_centers_and_merge_points():
    # Build an ellipsoid surface and duplicate every point so the raw point
    # cloud is biased, but the cell centers are not.
    ellipse = pv.ParametricEllipsoid(1, 2, 3)
    duplicated = ellipse + ellipse

    _, matrix = duplicated.align_xyz(cell_centers=True, merge_points=True, return_matrix=True)
    axes = matrix[:3, :3]
    expected_axes = pv.principal_axes(duplicated.cell_centers().merge_points().points)
    assert np.array_equal(np.abs(axes), np.abs(expected_axes))


def test_align_xyz_return_matrix():
    mesh = examples.download_oblique_cone()
    initial_bounds = mesh.bounds

    aligned, matrix = mesh.align_xyz(return_matrix=True)
    assert isinstance(matrix, np.ndarray)
    assert matrix.shape == (4, 4)

    inverse_matrix = pv.Transform(matrix).inverse_matrix
    inverted_mesh = aligned.transform(inverse_matrix, inplace=False)
    inverted_bounds = inverted_mesh.bounds

    assert np.allclose(inverted_bounds, initial_bounds)


@pytest.mark.parametrize(
    ('as_composite', 'mesh_type'), [(True, pv.MultiBlock), (False, pv.PolyData)]
)
def test_bounding_box_as_composite(sphere, as_composite, mesh_type):
    box = sphere.bounding_box(as_composite=as_composite)
    assert isinstance(box, mesh_type)
    assert box.bounds == sphere.bounds


def test_oriented_bounding_box():
    rotation = pv.transformations.axis_angle_rotation((1, 2, 3), 30)
    box_mesh = pv.Cube(x_length=1, y_length=2, z_length=3)
    box_mesh.transform(rotation, inplace=True)
    obb = box_mesh.oriented_bounding_box()
    np.testing.assert_allclose(obb.bounds, box_mesh.bounds)


@pytest.mark.parametrize('method', ['bounding_box', 'oriented_bounding_box'])
def test_bounding_box_invalid_box_style(sphere, method):
    with pytest.raises(ValueError, match="box_style 'invalid' is not valid"):
        getattr(sphere, method)('invalid')


@pytest.mark.parametrize('oriented', [True, False])
@pytest.mark.parametrize('as_composite', [True, False])
def test_bounding_box_return_meta(oriented, as_composite):
    # Generate a random rotation matrix
    vector = np.random.default_rng().random((3,))
    angle = np.random.default_rng().random((1,)) * 360
    rotation = pv.transformations.axis_angle_rotation(vector, angle)

    # Transform a box manually and get its OBB
    box_mesh = pv.Cube(x_length=1, y_length=2, z_length=3)
    box_mesh.transform(rotation, inplace=True)
    obb, point, axes = box_mesh.bounding_box(
        oriented=oriented, return_meta=True, as_composite=as_composite
    )
    ATOL = 1e-6  # Needed for numerical error from calculating the principal axes
    if oriented:
        # Test axes are equal (up to a difference in sign)
        expected_axes = pv.principal_axes(box_mesh.points)
        identity = np.abs(expected_axes @ axes.T)
        assert np.allclose(identity, np.eye(3), atol=ATOL)
    else:
        # Test identity always returned for non-oriented box
        assert np.array_equal(axes, np.eye(3))
        bnds = box_mesh.bounds
        assert np.array_equal(point, (bnds.x_min, bnds.y_min, bnds.z_min))

    # Test the returned point is one of the box's points
    if as_composite:
        assert any(point in face.points for face in obb)

        # Also test that box's normals are aligned with the axes directions
        assert np.allclose(axes[0], obb['+X'].cell_normals[0], atol=ATOL)
        assert np.allclose(axes[1], obb['+Y'].cell_normals[0], atol=ATOL)
        assert np.allclose(axes[2], obb['+Z'].cell_normals[0], atol=ATOL)
    else:
        assert point in obb.points


DELTA = 0.1


@pytest.fixture
def planar_mesh():
    # Define planar data with largest variation in x, then y
    # Use a delta to make data slightly asymmetric so the principal axes
    # are not computed as the identity matrix (we want some negative axes for the tests)
    points = np.array([[2 + DELTA, 1 + DELTA, 0], [2, -1, 0], [-2, 1, 0], [-2, -1, 0]])
    axes = pv.principal_axes(points)
    assert np.allclose(axes, [[-1, 0, 0], [0, -1, 0], [0, 0, 1]], atol=DELTA)
    return pv.PolyData(points)


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        ('axis_0_direction', [1, 0, 0]),
        ('axis_0_direction', [-1, 0, 0]),
        ('axis_1_direction', [0, 1, 0]),
        ('axis_1_direction', [0, -1, 0]),
        ('axis_2_direction', [0, 0, 1]),
        ('axis_2_direction', [0, 0, -1]),
    ],
)
def test_align_xyz_single_axis_direction(planar_mesh, name, value):
    _, matrix = planar_mesh.align_xyz(**{name: value}, return_matrix=True)
    axes = matrix[:3, :3]

    # Test that the axis has the right direction
    axis = np.flatnonzero(value)
    assert np.allclose(axes[axis], value, atol=DELTA)


def test_align_xyz_no_axis_direction(planar_mesh):
    # Test that axis-aligned principal axes with negative directions are "converted"
    # into the identity matrix (i.e. the negative directions are flipped to be positive)
    axes_in = pv.principal_axes(planar_mesh.points)
    _, matrix = planar_mesh.align_xyz(return_matrix=True)
    axes_out = matrix[:3, :3]

    identity = np.eye(3)
    assert not np.allclose(axes_in, identity, atol=DELTA)
    assert np.allclose(axes_out, identity, atol=DELTA)


def test_align_xyz_two_axis_directions(planar_mesh):
    axis_0_direction = [-1, 0, 0]
    axis_1_direction = [0, -1, 0]
    _, matrix = planar_mesh.align_xyz(
        axis_0_direction=axis_0_direction,
        axis_1_direction=axis_1_direction,
        return_matrix=True,
    )
    axes = matrix[:3, :3]
    assert np.allclose(axes, [axis_0_direction, axis_1_direction, [0, 0, 1]], atol=DELTA)

    axis_1_direction = [0, -1, 0]
    axis_2_direction = [0, 0, -1]
    _, matrix = planar_mesh.align_xyz(
        axis_1_direction=axis_1_direction,
        axis_2_direction=axis_2_direction,
        return_matrix=True,
    )
    axes = matrix[:3, :3]
    assert np.allclose(axes, [[1, 0, 0], axis_1_direction, axis_2_direction], atol=DELTA)


def test_align_xyz_three_axis_directions(planar_mesh):
    axis_2_direction = np.array((0.0, 0.0, -1.0))
    _, matrix = planar_mesh.align_xyz(
        axis_0_direction='x',
        axis_1_direction='-y',
        axis_2_direction=axis_2_direction,  # test has no effect
        return_matrix=True,
    )
    axes = matrix[:3, :3]
    assert np.allclose(axes, [[1, 0, 0], [0, -1, 0], [0, 0, -1]], atol=DELTA)

    match = (
        'Invalid `axis_2_direction` [-0. -0.  1.]. This direction results in a '
        'left-handed transformation.'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        _ = planar_mesh.align_xyz(
            axis_0_direction='x',
            axis_1_direction='-y',
            axis_2_direction=axis_2_direction * -1,
            return_matrix=True,
        )


@pytest.mark.filterwarnings('ignore:Points is not a float type.*:UserWarning')
def test_align_xyz_swap_axes():
    # create planar data with equal variance in x and z
    points = np.array([[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]])
    _, matrix = pv.PolyData(points).align_xyz(return_matrix=True)
    axes = matrix[:3, :3]
    assert np.array_equal(axes, [[1, 0, 0], [0, 0, 1], [0, -1, 0]])  # XZY (instead of ZXY)

    # create planar data with equal variance in x and y
    points = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
    _, matrix = pv.PolyData(points).align_xyz(return_matrix=True)
    axes = matrix[:3, :3]
    assert np.array_equal(axes, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])  # XYZ (instead of YXZ)


@pytest.mark.parametrize('x', [(1, 0, 0), (-1, 0, 0)])
@pytest.mark.parametrize('y', [(0, 1, 0), (0, -1, 0)])
@pytest.mark.parametrize('z', [(0, 0, 1), (0, 0, -1)])
@pytest.mark.parametrize('order', itertools.permutations([0, 1, 2]))
@pytest.mark.parametrize(
    ('test_case', 'values'),
    [
        ('swap_all', [1, 1, 1]),
        ('swap_none', [3, 2, 1]),
        ('swap_0_1', [2, 2, 1]),
        ('swap_1_2', [2, 1, 1]),
    ],
)
def test_swap_axes(x, y, z, order, test_case, values):
    axes = np.array((x, y, z))[list(order)]
    swapped = _swap_axes(axes, values)
    if test_case == 'swap_all':
        # All axes have the same weight, expect swap to have x-y-z order
        assert np.array_equal(np.abs(swapped), np.eye(3))
    elif test_case == 'swap_none':
        # Expect no swapping, output is input
        assert np.array_equal(axes, swapped)
    elif test_case == 'swap_0_1':
        first_index = np.flatnonzero(swapped[0])[0]
        second_index = np.flatnonzero(swapped[1])[0]
        assert first_index < second_index
    elif test_case == 'swap_1_2':
        first_index = np.flatnonzero(swapped[1])[0]
        second_index = np.flatnonzero(swapped[2])[0]
        assert first_index < second_index


def test_subdivide_tetra(tetbeam):
    grid = tetbeam.subdivide_tetra()
    assert grid.n_cells == tetbeam.n_cells * 12


def test_extract_cells_by_type(tetbeam, hexbeam):
    combined = tetbeam + hexbeam

    assert 'vtkOriginalPointIds' not in hexbeam.point_data
    assert 'vtkOriginalCellIds' not in hexbeam.cell_data

    hex_cells = combined.extract_cells_by_type(
        [
            pv.CellType.HEXAHEDRON,
            pv.CellType.BEZIER_PYRAMID,
        ]
    )
    assert np.all(hex_cells.celltypes == pv.CellType.HEXAHEDRON)

    # should be no side effects
    assert 'vtkOriginalPointIds' not in hexbeam.point_data
    assert 'vtkOriginalCellIds' not in hexbeam.cell_data

    tet_cells = combined.extract_cells_by_type(pv.CellType.TETRA)
    assert np.all(tet_cells.celltypes == pv.CellType.TETRA)

    int_array = np.array([int(pv.CellType.TETRA), int(pv.CellType.HEXAHEDRON)])
    tet_hex_cells = combined.extract_cells_by_type(int_array)
    assert pv.CellType.TETRA in tet_hex_cells.celltypes
    assert pv.CellType.HEXAHEDRON in tet_hex_cells.celltypes

    should_be_empty = combined.extract_cells_by_type(pv.CellType.BEZIER_CURVE)
    assert should_be_empty.n_cells == 0

    combined.extract_cells_by_type(1.0)
    match = 'cell_types must have integer-like values.'
    with pytest.raises(ValueError, match=re.escape(match)):
        combined.extract_cells_by_type(1.1)


def test_merge_points():
    cells = [2, 0, 1]
    celltypes = [pv.CellType.LINE]
    points = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    pdata = pv.UnstructuredGrid(cells, celltypes, points)
    assert pdata.merge(pdata, merge_points=True, tolerance=1.0).n_points == 1
    assert pdata.merge(pdata, merge_points=True, tolerance=0.1).n_points == 2


@pytest.mark.parametrize('inplace', [True, False])
def test_merge_points_filter(inplace):
    # Set up
    cells = [2, 0, 1]
    celltypes = [pv.CellType.LINE]
    points = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    mesh = pv.UnstructuredGrid(cells, celltypes, points)
    assert mesh.n_points == 2

    # Do test
    output = mesh.merge_points(inplace=inplace, tolerance=1.0)
    assert output.n_points == 1
    assert isinstance(mesh, pv.UnstructuredGrid)
    assert (mesh is output) == inplace


def test_merge_pointset(pointset, sphere):
    merged = pointset.merge(sphere)
    assert isinstance(merged, pv.UnstructuredGrid)
    assert merged.n_cells == sphere.n_cells
    assert merged.n_points == pointset.n_points + sphere.n_points

    # Only a merge of point clouds is still a point cloud
    clouds = pointset.merge([pointset.translate((10, 0, 0)), pointset.translate((20, 0, 0))])
    assert isinstance(clouds, pv.PointSet)
    assert clouds.n_points == 3 * pointset.n_points
    assert isinstance(pointset.merge(), pv.PointSet)


@pytest.mark.parametrize('inplace', [True, False])
def test_merge_points_pointset(inplace):
    cloud = pv.PointSet([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    output = cloud.merge_points(inplace=inplace)
    assert isinstance(output, pv.PointSet)
    assert output.n_points == 2
    assert (cloud is output) == inplace


@pytest.mark.parametrize(
    ('filter_name', 'kwargs'),
    [
        ('remove_nan_cells', {}),
        ('extract_values', dict(values=1.0)),
        ('split_values', {}),
        ('compute_derivative', {}),
        ('select_values', dict(values=1.0)),
    ],
)
@pytest.mark.parametrize('association', ['point', 'cell'])
def test_filters_do_not_modify_input_default_active_scalars(filter_name, kwargs, association):
    mesh = pv.ImageData(dimensions=(3, 3, 3))
    n_values = mesh.n_points if association == 'point' else mesh.n_cells
    data = getattr(mesh, f'{association}_data')
    data['data'] = np.arange(n_values, dtype=float) % 2
    mesh.set_active_scalars(None)

    output = getattr(mesh, filter_name)(**kwargs)
    assert mesh.active_scalars_name is None
    block = output[0] if isinstance(output, pv.MultiBlock) else output
    assert block.active_scalars_name == 'data'


@pytest.mark.parametrize('values', [[0, 1, 2], [np.nan, np.nan, np.nan]])
def test_remove_nan_cells_does_not_modify_input_default_active_scalars(values):
    mesh = pv.ImageData(dimensions=(3, 3, 3))
    mesh['data'] = np.tile(values, mesh.n_points // 3)
    mesh.set_active_scalars(None)

    output = mesh.remove_nan_cells()
    assert mesh.active_scalars_name is None
    assert output.active_scalars_name == 'data'


@pytest.fixture
def labeled_image():
    image = pv.ImageData(dimensions=(2, 2, 2))
    image['labels'] = [0, 3, 3, 3, 3, 0, 2, 2]
    return image


def test_sort_labels(labeled_image):
    sorted_ = labeled_image.sort_labels()
    assert np.array_equal(sorted_['packed_labels'], [2, 0, 0, 0, 0, 2, 1, 1])

    # test no data
    with pytest.raises(ValueError):  # noqa: PT011
        pv.ImageData(dimensions=(2, 2, 2)).sort_labels()

    # test single label
    labeled_image['labels'] = [0, 0, 0, 0, 0, 0, 0, 0]
    sorted_ = labeled_image.sort_labels(scalars='labels')
    assert np.array_equal(sorted_['packed_labels'], [0, 0, 0, 0, 0, 0, 0, 0])


def test_pack_labels(labeled_image):
    labeled_image['misc'] = [0, 0, 0, 0, 0, 0, 0, 0]
    packed = labeled_image.pack_labels(progress_bar=True)
    assert np.array_equal(packed['packed_labels'], [0, 2, 2, 2, 2, 0, 1, 1])
    assert 'labels' in packed.array_names
    assert 'packed_labels' in packed.array_names


def test_pack_labels_inplace(uniform):
    assert uniform.pack_labels() is not uniform  # default False
    assert uniform.pack_labels(inplace=False) is not uniform
    assert uniform.pack_labels(inplace=True) is uniform


@pytest.mark.parametrize(
    ('filter_name', 'active_name'),
    [
        ('pack_labels', 'packed_labels'),
        ('sort_labels', 'packed_labels'),
        ('color_labels', 'labels_rgb'),
    ],
)
def test_label_filters_do_not_modify_input_active_scalars(labeled_image, filter_name, active_name):
    labeled_image.set_active_scalars(None)

    output = getattr(labeled_image, filter_name)()
    assert labeled_image.active_scalars_name is None
    assert labeled_image.array_names == ['labels']
    assert output.active_scalars_name == active_name


def test_pack_labels_output_scalars(labeled_image):
    packed = labeled_image.pack_labels(output_scalars='foo')
    assert np.array_equal(packed['foo'], [0, 2, 2, 2, 2, 0, 1, 1])
    assert 'labels' in packed.array_names
    assert packed.active_scalars_name == 'foo'

    with pytest.raises(TypeError):
        labeled_image.pack_labels(output_scalars=1)


def test_pack_labels_preference(uniform):
    uniform.rename_array('Spatial Point Data', 'labels_in')
    uniform.rename_array('Spatial Cell Data', 'labels_in')

    mesh = uniform.copy()
    packed = mesh.pack_labels(preference='point')
    expected_shape = mesh.point_data['labels_in'].shape
    actual_shape = packed.point_data['packed_labels'].shape
    assert np.array_equal(actual_shape, expected_shape)

    mesh = uniform.copy()
    packed = mesh.pack_labels(preference='cell')
    expected_shape = mesh.cell_data['labels_in'].shape
    actual_shape = packed.cell_data['packed_labels'].shape
    assert np.array_equal(actual_shape, expected_shape)

    # test point preference without point data
    mesh = uniform.copy()
    mesh.point_data.remove('labels_in')
    packed = mesh.pack_labels(preference='point')
    expected_shape = mesh.cell_data['labels_in'].shape
    actual_shape = packed.cell_data['packed_labels'].shape
    assert np.array_equal(actual_shape, expected_shape)


@pytest.mark.parametrize('coloring_mode', ['index', 'cycle', None])
def test_color_labels(uniform, coloring_mode):
    default_cmap = pv.get_cmap_safe('glasbey_category10')
    original_scalars_name = uniform.active_scalars_name

    if coloring_mode == 'index':
        # Test invalid input
        match = (
            "Index coloring mode cannot be used with scalars 'Spatial Point Data'. "
            'Scalars must be positive integers \n'
            'and the max value (729.0) must be less than the number of colors (256).'
        )
        with pytest.raises(ValueError, match=re.escape(match)):
            uniform.color_labels(coloring_mode=coloring_mode)

        # Use pack labels so that index mapping can be used
        uniform = uniform.pack_labels(output_scalars=original_scalars_name)

    colored_mesh = uniform.color_labels(coloring_mode=coloring_mode)
    assert colored_mesh is not uniform
    assert uniform.active_scalars_name == original_scalars_name
    colors_name = original_scalars_name + '_rgb'
    assert [0, 0, 0] not in np.unique(colored_mesh[colors_name], axis=0).tolist()

    label_ids = np.unique(uniform.active_scalars)
    for i, label_id in enumerate(label_ids):
        data_ids = np.where(uniform[original_scalars_name] == label_id)[0]
        expected_color_rgb = pv.Color(default_cmap.colors[i]).int_rgb
        for data_id in data_ids:
            actual_rgba = colored_mesh[colors_name][data_id]
            assert np.allclose(actual_rgba, expected_color_rgb)

    # Test in place
    colored_mesh = uniform.color_labels(coloring_mode=coloring_mode, inplace=True)
    assert colored_mesh is uniform


VIRIDIS_RGB = [pv.Color(c).int_rgb for c in pv.get_cmap_safe('viridis').colors]
COLORS_DICT = {
    0: 'red',
    1: (0, 0, 0),
    2: 'blue',
    3: (1.0, 1.0, 1.0),
    4: 'orange',
    5: 'green',
}
COLORS_DICT_RGB = [pv.Color(c).int_rgb for c in COLORS_DICT.values()]
RED_RGB = pv.Color('red').int_rgb


@pytest.mark.parametrize(
    ('color_input', 'expected_rgb'),
    [
        ('viridis', VIRIDIS_RGB),
        (pv.get_cmap_safe('viridis'), VIRIDIS_RGB),
        (COLORS_DICT, COLORS_DICT_RGB),
        (COLORS_DICT_RGB, COLORS_DICT_RGB),
        ('red', [RED_RGB, RED_RGB, RED_RGB, RED_RGB]),
    ],
    ids=['cmap_str', 'cmap_instance', 'dict', 'sequence', 'named_color'],
)
def test_color_labels_inputs(labeled_image, color_input, expected_rgb):
    label_scalars = labeled_image.active_scalars
    colored = labeled_image.color_labels(color_input)
    color_scalars = colored.active_scalars
    for id_ in np.unique(label_scalars):
        assert np.allclose(color_scalars[label_scalars == id_], expected_rgb[id_])


def test_color_labels_string_keys(labeled_image):
    from_ints = labeled_image.color_labels({0: RED_RGB, 2: BLUE})
    from_strings = labeled_image.color_labels({'0': RED_RGB, '2': BLUE})
    assert np.array_equal(from_strings.active_scalars, from_ints.active_scalars)


@pytest.mark.parametrize('color_type', ['int_rgb', 'int_rgba', 'float_rgb', 'float_rgba'])
def test_color_labels_color_type_partial_dict(labeled_image, color_type):
    input_scalars_name = labeled_image.active_scalars_name
    colored = labeled_image.color_labels({0: RED_RGB}, color_type=color_type)
    color_scalars = colored.active_scalars
    color_scalars_name = colored.active_scalars_name
    unique = np.unique(color_scalars, axis=0)

    expected_color = getattr(pv.Color(RED_RGB), color_type)
    if 'float' in color_type:
        assert np.array_equal(expected_color, unique[0])
        assert np.array_equal([np.nan] * len(expected_color), unique[1], equal_nan=True)
        assert color_scalars.dtype == float
    else:
        assert np.array_equal(expected_color, unique[1])
        assert np.array_equal([0] * len(expected_color), unique[0])
        assert color_scalars.dtype == np.uint8
    if 'rgba' in color_type:
        assert color_scalars_name == input_scalars_name + '_rgba'
    else:
        assert color_scalars_name == input_scalars_name + '_rgb'


@pytest.mark.parametrize('color_type', ['float_rgb', 'float_rgba'])
def test_color_labels_color_type_cmap(color_type):
    labels = pv.ImageData(dimensions=(256, 1, 1))
    labels['256'] = range(256)
    colored = labels.color_labels('viridis', color_type=color_type)
    cmap_colors = pv.get_cmap_safe('viridis').colors
    for i, color in enumerate(colored.active_scalars):
        expected_color = cmap_colors[i]
        if 'rgba' in color_type:
            expected_color.append(1.0)
        assert np.array_equal(color, expected_color)


LABEL_DATA = [-1, -2, 1]


@pytest.mark.parametrize(
    ('negative_indexing', 'cmap_index'),
    [(True, LABEL_DATA), (False, np.argsort(LABEL_DATA))],
)
def test_color_labels_negative_index(negative_indexing, cmap_index):
    labels = pv.ImageData(dimensions=(3, 1, 1))
    labels['data'] = LABEL_DATA
    colored = labels.color_labels('viridis', negative_indexing=negative_indexing)
    color_array = colored.active_scalars

    assert np.array_equal(color_array[0], VIRIDIS_RGB[cmap_index[0]])
    assert np.array_equal(color_array[1], VIRIDIS_RGB[cmap_index[1]])
    assert np.array_equal(color_array[2], VIRIDIS_RGB[cmap_index[2]])


def test_color_labels_scalars(uniform):
    # Test active scalars
    active_before = uniform.active_scalars_name
    for name in uniform.array_names:
        colored = uniform.color_labels(scalars=name)
        assert name in colored.active_scalars_name
    assert uniform.active_scalars_name == active_before

    # Give cell data and point data the same name
    GENERIC = 'generic'
    for name in uniform.array_names:
        uniform.rename_array(name, GENERIC)
    assert all(name == GENERIC for name in uniform.array_names)

    # Test preference
    for name in uniform.array_names:
        colored = uniform.color_labels(scalars=name, preference='point')
        assert GENERIC + '_rgb' in colored.point_data

        colored = uniform.color_labels(scalars=name, preference='cell')
        assert GENERIC + '_rgb' in colored.cell_data

    # Test output scalars
    CUSTOM = 'custom'
    colored = uniform.color_labels(output_scalars=CUSTOM)
    assert CUSTOM in colored.array_names


def test_color_labels_invalid_input(uniform):
    match = 'Coloring mode cannot be set when a color dictionary is specified.'
    with pytest.raises(TypeError, match=match):
        uniform.color_labels({}, coloring_mode='index')

    match = "Colormap 'bwr' must be a ListedColormap, got LinearSegmentedColormap instead."
    with pytest.raises(TypeError, match=match):
        uniform.color_labels('bwr')

    match = 'color must be an instance of'
    with pytest.raises(TypeError, match=match):
        uniform.color_labels([[1]])
    match = (
        'Invalid colors. Colors must be one of:\n'
        '  - sequence of color-like values,\n'
        '  - dict with color-like values,\n'
        '  - named colormap string.'
    )
    with pytest.raises(ValueError, match=match):
        uniform.color_labels('fake')

    match = "Negative indexing is not supported with 'cycle' mode enabled."
    with pytest.raises(ValueError, match=match):
        uniform.color_labels(coloring_mode='cycle', negative_indexing=True)

    match = (
        'Multi-component scalars are not supported for coloring. '
        'Scalar array Normals must be one-dimensional.'
    )
    with pytest.raises(ValueError, match=match):
        pv.Sphere().color_labels(scalars='Normals')


@pytest.mark.parametrize('color_type', ['float_rgb', 'int_rgba'])
def test_color_labels_return_dict(labeled_image, color_type):
    expected_keys = np.unique(labeled_image.active_scalars)

    input_colors = pv.plotting.colors.matplotlib_default_colors
    input_keys = list(range(len(input_colors)))
    assert set(expected_keys) < set(input_keys)

    mapping_in = dict(zip(input_keys, input_colors, strict=True))
    colored_mesh, mapping_out = labeled_image.color_labels(
        mapping_in, return_dict=True, color_type=color_type
    )
    assert isinstance(colored_mesh, type(labeled_image))
    assert isinstance(mapping_out, dict)
    assert set(mapping_out.keys()) < set(mapping_in.keys())

    for key in expected_keys:
        expected_color = getattr(pv.Color(mapping_in[key]), color_type)
        actual_color = mapping_out[key]
        assert actual_color == expected_color


@pytest.mark.parametrize(
    ('negative_indexing', 'label_data', 'expected_keys'),
    [
        (True, [0, -1, 2, -6], [0, 2, -1, -6]),
        (False, [0, 2, 2, 5], [0, 2, 5]),
    ],
)
def test_color_labels_return_dict_index_mode(negative_indexing, label_data, expected_keys):
    colors = ['red', 'green', 'blue', 'white', 'black', 'cyan']
    labels = pv.ImageData(dimensions=(4, 1, 1))
    labels['data'] = label_data
    colored, mapping = labels.color_labels(
        colors, coloring_mode='index', negative_indexing=negative_indexing, return_dict=True
    )
    # Only labels present are mapped, positive keys first
    assert list(mapping.keys()) == expected_keys
    for key in expected_keys:
        assert mapping[key] == pv.Color(colors[key]).int_rgb
    expected_colors = [mapping[label] for label in label_data]
    assert np.array_equal(colored.active_scalars, expected_colors)


def test_color_labels_label_equal_to_number_of_colors():
    colors = ['red', 'green', 'blue']
    labels = pv.ImageData(dimensions=(4, 1, 1))
    labels['data'] = [0, 1, 2, 3]

    # A label equal to the number of colors cannot index the colors
    match = 'Index coloring mode cannot be used'
    with pytest.raises(ValueError, match=match):
        labels.color_labels(colors, coloring_mode='index')

    # Cycle mode is used by default instead, so every label is colored
    colored, mapping = labels.color_labels(colors, return_dict=True)
    assert list(mapping.keys()) == [0, 1, 2, 3]
    assert mapping[3] == pv.Color('red').int_rgb
    assert np.array_equal(colored.active_scalars, [mapping[label] for label in labels['data']])


def test_color_labels_does_not_modify_colormap():
    cmap = ListedColormap([(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
    labels = pv.ImageData(dimensions=(3, 1, 1))
    labels['data'] = [0, -1, 1]
    kwargs = dict(negative_indexing=True, color_type='float_rgb')
    first = labels.color_labels(cmap, **kwargs)
    second = labels.color_labels(cmap, **kwargs)
    assert len(cmap.colors) == 2
    assert np.array_equal(first.active_scalars, second.active_scalars)


@pytest.mark.parametrize('as_array', [True, False])
@pytest.mark.parametrize(
    ('color_type', 'red', 'green', 'opaque', 'quarter'),
    [
        ('float_rgb', (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), None, None),
        ('float_rgba', (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0, 0.25),
        ('int_rgb', (255, 0, 0), (0, 255, 0), None, None),
        ('int_rgba', (255, 0, 0), (0, 255, 0), 255, 64),
    ],
)
def test_color_labels_listed_colormap_colors(as_array, color_type, red, green, opaque, quarter):
    rgb = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
    rgba = [(*color, 0.25) for color in rgb]
    labels = pv.ImageData(dimensions=(3, 1, 1))
    labels['data'] = [0, 1, 0]

    def colors_of(colors):
        cmap = ListedColormap(np.array(colors) if as_array else colors)
        colored = labels.color_labels(cmap, coloring_mode='index', color_type=color_type)
        return np.asarray(colored.active_scalars)

    assert np.allclose(colors_of(rgb)[:, :3], [red, green, red])
    assert np.allclose(colors_of(rgba)[:, :3], [red, green, red])
    if opaque is not None:
        assert np.allclose(colors_of(rgb)[:, 3], opaque)
        # The colormap's own alpha is used when it has one
        assert np.allclose(colors_of(rgba)[:, 3], quarter)


@pytest.mark.parametrize('as_array', [True, False])
@pytest.mark.parametrize('color_type', ['float_rgb', 'float_rgba', 'int_rgb', 'int_rgba'])
def test_color_labels_return_dict_listed_colormap(as_array, color_type):
    colors = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
    cmap = ListedColormap(np.array(colors) if as_array else colors)
    labels = pv.ImageData(dimensions=(3, 1, 1))
    labels['data'] = [0, 1, 0]

    colored, mapping = labels.color_labels(
        cmap, coloring_mode='index', color_type=color_type, return_dict=True
    )

    assert list(mapping.keys()) == [0, 1]
    for label, color in mapping.items():
        assert pv.Color(color) == pv.Color(colors[label])
        assert np.array_equal(colored.active_scalars[label], color)


def test_color_labels_return_dict_cycle_mode():
    labels = pv.ImageData(dimensions=(4, 1, 1))
    labels['data'] = [3, 1, 3, 7]
    colored, mapping = labels.color_labels(
        ['red', 'green'], coloring_mode='cycle', return_dict=True
    )
    assert list(mapping.keys()) == [1, 3, 7]
    assert mapping[1] == mapping[7] == pv.Color('red').int_rgb
    assert mapping[3] == pv.Color('green').int_rgb
    expected_colors = [mapping[label] for label in labels['data']]
    assert np.array_equal(colored.active_scalars, expected_colors)


def test_color_labels_cycle_mode_nan_labels():
    labels = pv.ImageData(dimensions=(3, 1, 1))
    labels['data'] = [0.0, np.nan, 1.0]
    colored, mapping = labels.color_labels(
        ['red', 'green'], coloring_mode='cycle', color_type='float_rgb', return_dict=True
    )
    # NaN never matches a label, so it keeps the default color and is not mapped
    assert list(mapping.keys()) == [0.0, 1.0]
    assert np.isnan(colored.active_scalars[1]).all()
    assert np.array_equal(colored.active_scalars[[0, 2]], [mapping[0.0], mapping[1.0]])


@pytest.fixture
def frog_tissues_image():
    # subsample: contouring and voxelizing the full image takes seconds
    image = examples.load_frog_tissues()
    return image.extract_subset(image.extent, rate=(4, 4, 4))


@pytest.fixture
def frog_tissues_contour(frog_tissues_image):
    return frog_tissues_image.contour_labels(smoothing=False)


def test_voxelize_binary_mask(frog_tissues_image, frog_tissues_contour):
    mask = frog_tissues_contour.voxelize_binary_mask(
        reference_volume=frog_tissues_image, progress_bar=True
    )

    expected_voxels = frog_tissues_image.points_to_cells().threshold(0.5)
    actual_voxels = mask.points_to_cells().threshold(0.5)

    assert expected_voxels.bounds == actual_voxels.bounds
    assert expected_voxels.n_cells == actual_voxels.n_cells


def test_voxelize_binary_mask_no_reference(frog_tissues_contour):
    mask = frog_tissues_contour.voxelize_binary_mask()
    assert np.allclose(mask.points_to_cells().bounds, frog_tissues_contour.bounds)


@pytest.mark.parametrize('axis', [0, 1, 2])
@pytest.mark.parametrize(
    'kwargs',
    [
        {},
        {'spacing': 0.25},
        {'spacing': (0.1, 0.2, 0.3)},
        {'dimensions': (5, 6, 7)},
        {'dimensions': (1, 50, 50)},
    ],
    ids=['default', 'scalar_spacing', 'vector_spacing', 'dimensions', 'lopsided_dimensions'],
)
def test_voxelize_binary_mask_flat_input(axis, kwargs):
    # Only the geometry is tested, since a flat surface encloses nothing to label
    direction = np.zeros(3)
    direction[axis] = 1
    plane = pv.Plane(direction=direction, i_size=2, j_size=3)
    mask = plane.voxelize_binary_mask(**kwargs)

    # The flat axis has voxels with a real thickness, not a zero spacing
    assert mask.spacing[axis] > 0
    if 'spacing' in kwargs:
        expected = np.broadcast_to(kwargs['spacing'], (3,))[axis]
        assert mask.spacing[axis] == expected
    elif 'dimensions' in kwargs:
        # It takes the finest of the other axes, so one voxel elsewhere cannot inflate it
        assert mask.spacing[axis] == pytest.approx(min(np.delete(mask.spacing, axis)))
    else:
        # It takes the estimated spacing, like the other axes
        assert mask.spacing[axis] == pytest.approx(_cell_length_percentile(plane, 0.1, 100_000))

    cells = np.array(mask.points_to_cells(dimensionality='3D').bounds)

    # The other axes still fit the input bounds
    other = [i for i in range(3) if i != axis]
    assert np.allclose(cells[2 * np.array(other)], np.array(plane.bounds)[2 * np.array(other)])

    # The flat axis is centered on the input, so its cells contain every input point
    assert cells[2 * axis] < plane.bounds[2 * axis]
    assert cells[2 * axis + 1] > plane.bounds[2 * axis + 1]
    assert cells[2 * axis] == pytest.approx(-cells[2 * axis + 1])


@pytest.mark.parametrize('target', [1_000, 100_000, 1_000_000])
def test_voxelize_binary_mask_target_n_points(sphere, target):
    mask = sphere.voxelize_binary_mask(target_n_points=target)
    assert 0.8 <= mask.n_points / target <= 1.2
    assert mask.n_points == np.prod(mask.dimensions)

    # Dimensions follow the bounds, so the spacing is isotropic up to the rounding
    spacing = np.array(mask.spacing)
    assert spacing.max() / spacing.min() <= 1 + 1 / min(mask.dimensions)


def test_voxelize_binary_mask_target_n_points_flat_axis():
    plane = pv.Plane(i_size=2, j_size=3, i_resolution=20, j_resolution=20)
    mask = plane.voxelize_binary_mask(target_n_points=10_000)
    # The flat axis holds one point and takes no part in the count
    assert mask.dimensions[2] == 1
    assert 0.8 <= mask.n_points / 10_000 <= 1.2


def test_voxelize_max_n_points_clamps_the_defaults():
    mesh = pv.Sphere(theta_resolution=50, phi_resolution=50)

    # An estimated geometry is coarsened to fit, without raising
    assert mesh.voxelize_binary_mask().n_points > 1000
    for cap in [1000, 500, 100, 8, 1]:
        assert mesh.voxelize_binary_mask(max_n_points=cap).n_points <= cap

    # A limit the bounds divide evenly is met exactly, not undershot
    cube = pv.Cube().triangulate().subdivide(4)
    assert cube.voxelize_binary_mask(max_n_points=1000).n_points == 1000
    assert cube.voxelize_binary_mask(max_n_points=27).n_points == 27

    # The rectilinear grid counts its own points, one more than its cells along each axis
    rectilinear = mesh.voxelize_rectilinear(max_n_points=1000)
    assert rectilinear.n_points <= 1000
    assert rectilinear.n_cells > 500


@pytest.mark.parametrize('cap', range(1, 200, 7))
def test_voxelize_max_n_points_is_a_strict_bound(sphere, cap):
    assert sphere.voxelize_binary_mask(max_n_points=cap).n_points <= cap


def test_voxelize_max_n_points_clamps_a_flat_axis():
    plane = pv.Plane(i_size=2, j_size=3, i_resolution=50, j_resolution=50)
    mask = plane.voxelize_binary_mask(max_n_points=100)
    assert mask.dimensions[2] == 1
    assert mask.n_points <= 100


def test_voxelize_max_n_points_coarsens_a_rounded_up_estimate():
    # The grid sized for the limit rounds to 10 x 5 x 1, which is above it
    box = pv.Box(bounds=(0, 6.4059, 0, 2.7709, 0, 0.5056))
    mask = box.voxelize_binary_mask(max_n_points=39)
    assert mask.dimensions == (7, 5, 1)
    assert mask.n_points <= 39


def test_voxelize_max_n_points_raises_for_a_requested_geometry():
    mesh = pv.Sphere(theta_resolution=50, phi_resolution=50)
    match = 'points, which exceeds `max_n_points=1000`'
    for kwargs in [
        dict(dimensions=(40, 40, 40)),
        dict(spacing=0.02),
        dict(cell_length_percentile=0.01),
        dict(reference_volume=pv.ImageData(dimensions=(40, 40, 40), spacing=(0.03,) * 3)),
    ]:
        with pytest.raises(ValueError, match=re.escape(match)):
            mesh.voxelize_binary_mask(max_n_points=1000, **kwargs)

    # A requested geometry inside the limit is left alone
    assert mesh.voxelize_binary_mask(dimensions=(5, 5, 5), max_n_points=1000).n_points == 125


def test_voxelize_rectilinear_n_points(sphere):
    grid = sphere.voxelize_rectilinear(target_n_points=1000)
    assert grid.dimensions == (10, 10, 10)
    assert grid.n_points == 1000

    # A flat input has two point layers along its flat axis
    grid = pv.Plane().voxelize_rectilinear(max_n_points=100)
    assert grid.dimensions[2] == 2
    assert grid.n_points <= 100

    match = '`max_n_points=4` is below the 8 points of a grid with one cell along each axis.'
    with pytest.raises(ValueError, match=re.escape(match)):
        sphere.voxelize_rectilinear(max_n_points=4)

    # Only the foreground is returned, so a bound on it cannot be honoured
    with pytest.raises(TypeError, match='unexpected keyword'):
        sphere.voxelize(max_n_points=1000)


def test_voxelize_max_n_points_bounds_the_target(sphere):
    match = 'Target n points (2000) cannot exceed max n points (1000).'
    with pytest.raises(ValueError, match=re.escape(match)):
        sphere.voxelize_binary_mask(target_n_points=2000, max_n_points=1000)

    # The target is approached, the limit is not exceeded
    for target in [500, 999, 1000]:
        assert (
            sphere.voxelize_binary_mask(target_n_points=target, max_n_points=1000).n_points <= 1000
        )

    # A target which rounds above the limit is coarsened back under it
    box = pv.Box()
    assert box.voxelize_binary_mask(target_n_points=1300).n_points == 1331
    clamped = box.voxelize_binary_mask(target_n_points=1300, max_n_points=1300)
    assert 1000 < clamped.n_points <= 1300


def test_voxelize_max_n_points_raises(sphere):
    with pytest.raises(ValueError, match='greater than or equal to'):
        sphere.voxelize_binary_mask(max_n_points=0)

    with pytest.raises(ValueError, match='integer-like'):
        sphere.voxelize_binary_mask(max_n_points=2.5)


def test_voxelize_target_n_points_raises_for_an_input_with_no_extent():
    match = 'Spacing cannot be estimated for an input with no extent.'
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.Box(bounds=(1, 1, 1, 1, 1, 1)).voxelize_binary_mask(target_n_points=100)


def test_voxelize_target_n_points_raises(sphere):
    match = 'Target n points cannot be set with dimensions, spacing or cell length options'
    for kwargs in [
        dict(dimensions=(10, 10, 10)),
        dict(spacing=0.1),
        dict(cell_length_percentile=0.5),
        dict(cell_length_sample_size=100),
    ]:
        with pytest.raises(TypeError, match=match):
            sphere.voxelize_binary_mask(target_n_points=1000, **kwargs)

    with pytest.raises(TypeError, match='Cannot specify a reference volume'):
        sphere.voxelize_binary_mask(target_n_points=1000, reference_volume=pv.ImageData())

    with pytest.raises(ValueError, match='greater than or equal to'):
        sphere.voxelize_binary_mask(target_n_points=0)

    with pytest.raises(ValueError, match='integer-like'):
        sphere.voxelize_binary_mask(target_n_points=2.5)


def test_voxelize_binary_mask_dimensions(sphere):
    dims = (10, 11, 12)
    mask = sphere.voxelize_binary_mask(dimensions=dims)
    assert np.allclose(mask.points_to_cells().bounds, sphere.bounds)
    assert mask.dimensions == dims


def test_voxelize_binary_mask_spacing(ant):
    # Test default
    mask_no_input = ant.voxelize_binary_mask()
    expected_mask = ant.voxelize_binary_mask(cell_length_percentile=0.1)
    assert mask_no_input.spacing == expected_mask.spacing

    # Test cell length
    mask_percentile_20 = ant.voxelize_binary_mask(cell_length_percentile=0.2)
    mask_percentile_50 = ant.voxelize_binary_mask(cell_length_percentile=0.5)
    assert np.all(np.array(mask_percentile_20.spacing) < mask_percentile_50.spacing)

    # Test mesh length
    mask_fraction_200 = ant.voxelize_binary_mask(spacing=ant.length / 200)
    mask_fraction_500 = ant.voxelize_binary_mask(spacing=ant.length / 500)
    assert np.all(np.array(mask_fraction_200.spacing) > mask_fraction_500.spacing)
    # Check spacing matches mesh length. Use atol since spacing is approximate.
    assert np.allclose(mask_fraction_500.spacing, ant.length / 500, atol=1e-3)

    match = 'Spacing and cell length options cannot both be set. Set one or the other.'
    with pytest.raises(TypeError, match=match):
        ant.voxelize_binary_mask(spacing=0.1, cell_length_percentile=0.1)
    with pytest.raises(TypeError, match=match):
        ant.voxelize_binary_mask(spacing=0.1, cell_length_sample_size=ant.n_cells)


def test_voxelize_binary_mask_cell_length_sample_size(ant, mocker: MockerFixture):
    from pyvista.core.utilities import _cell_lengths

    sample_sizes = []
    cell_edge_lengths = _cell_lengths._cell_edge_lengths

    def _record_sample_size(mesh, cell_ids=None):
        sample_sizes.append(mesh.n_cells if cell_ids is None else len(cell_ids))
        return cell_edge_lengths(mesh, cell_ids)

    mocker.patch.object(_cell_lengths, '_cell_edge_lengths', _record_sample_size)

    # Sample size is used when sampling cell lengths
    ant.voxelize_binary_mask(cell_length_sample_size=100)
    assert sample_sizes == [100]

    # Default sample size covers all cells
    sample_sizes.clear()
    ant.voxelize_binary_mask()
    assert sample_sizes == [ant.n_cells]

    # Sampling is deterministic, so the spacing is reproducible
    mask_sampled = ant.voxelize_binary_mask(cell_length_sample_size=100)
    mask_sampled_again = ant.voxelize_binary_mask(cell_length_sample_size=100)
    assert mask_sampled.spacing == mask_sampled_again.spacing

    # Sample sizes larger than the number of cells are clamped
    mask_all_cells = ant.voxelize_binary_mask(cell_length_sample_size=ant.n_cells)
    mask_clamped = ant.voxelize_binary_mask(cell_length_sample_size=ant.n_cells * 10)
    assert mask_clamped.spacing == mask_all_cells.spacing

    # The spacing is not estimated when the dimensions are given
    sample_sizes.clear()
    ant.voxelize_binary_mask(dimensions=(10, 10, 10))
    assert sample_sizes == []

    match = 'cell_length_sample_size values must all be greater than or equal to 1'
    with pytest.raises(ValueError, match=match):
        ant.voxelize_binary_mask(cell_length_sample_size=0)
    match = 'cell_length_percentile values must all be less than or equal to 1.0'
    with pytest.raises(ValueError, match=match):
        ant.voxelize_binary_mask(cell_length_percentile=1.1)


def test_voxelize_binary_mask_cell_length_ignores_vertices(sphere):
    verts = np.column_stack([np.ones(sphere.n_points, dtype=int), np.arange(sphere.n_points)])
    with_verts = pv.PolyData(sphere.points, faces=sphere.faces, verts=verts.ravel())
    assert with_verts.n_verts
    assert with_verts.voxelize_binary_mask().spacing == sphere.voxelize_binary_mask().spacing


def test_voxelize_binary_mask_image_input():
    image = pv.ImageData(dimensions=(4, 5, 6), spacing=(2, 2, 2))
    mask = image.voxelize_binary_mask()
    assert np.allclose(mask.spacing, image.spacing)
    assert mask.points_to_cells().dimensions == image.dimensions
    assert np.allclose(mask.points_to_cells().bounds, image.bounds)


def test_voxelize_binary_mask_degenerate_cells(sphere):
    n_degenerate = 2 * sphere.n_cells
    degenerate = np.column_stack(
        [np.full(n_degenerate, 3), np.zeros((n_degenerate, 3), dtype=int)]
    )
    faces = np.concatenate([sphere.faces, degenerate.ravel()])
    mesh = pv.PolyData(sphere.points, faces=faces)

    # Zero-length edges are ignored
    assert mesh.voxelize_binary_mask().spacing == sphere.voxelize_binary_mask().spacing

    match = 'The sampled cells have no edges with nonzero length'
    mesh = pv.PolyData(sphere.points, faces=degenerate.ravel())
    with pytest.raises(ValueError, match=match):
        mesh.voxelize_binary_mask()


@pytest.mark.parametrize(
    'rounding_func',
    [
        np.round,
        np.ceil,
        np.floor,
        lambda x: [np.round(x[0]), np.ceil(x[1]), np.floor(x[2])],
    ],
)
def test_voxelize_binary_mask_rounding_func(sphere, rounding_func):
    spacing = np.array((1.1, 1.2, 1.3))
    mask = sphere.voxelize_binary_mask(spacing=spacing, rounding_func=rounding_func)
    assert np.allclose(mask.points_to_cells().bounds, sphere.bounds)
    if rounding_func == np.round:
        assert np.any(mask.spacing > spacing)
        assert np.any(mask.spacing < spacing)
    elif rounding_func == np.ceil:
        assert np.all(mask.spacing < spacing)
    elif rounding_func == np.floor:
        assert np.all(mask.spacing > spacing)
    else:  # rounding_func == lambda x: [np.round(x[0]), np.ceil(x[1]), np.floor(x[2])]]
        assert mask.spacing[1] < spacing[1]
        assert mask.spacing[2] > spacing[2]


@pytest.mark.parametrize('foreground', [1, 2.1])
@pytest.mark.parametrize('background', [-1, 0])
def test_voxelize_binary_mask_foreground_background(sphere, foreground, background):
    mask = sphere.voxelize_binary_mask(foreground_value=foreground, background_value=background)
    unique, counts = np.unique(mask['mask'], return_counts=True)
    assert np.array_equal(unique, [background, foreground])
    # Test we have more foreground than background (not always true, but is true for a sphere mesh)
    assert counts[1] > counts[0]

    # Test dtype
    if (
        isinstance(foreground, int)
        and isinstance(background, int)
        and foreground >= 0
        and background >= 0
    ):
        assert mask['mask'].dtype == np.uint8
    elif isinstance(foreground, int) and isinstance(background, int):
        assert mask['mask'].dtype == int
    else:
        assert mask['mask'].dtype == float


def test_voxelize_binary_mask_input(hexbeam):
    # Test unstructured grid works
    assert isinstance(hexbeam, pv.UnstructuredGrid)
    mask = hexbeam.voxelize_binary_mask()
    assert mask.n_points

    # Test point cloud does not
    mesh = pv.PolyData(hexbeam.points)
    with pytest.raises(ValueError, match='Input mesh must have faces for voxelization'):
        mesh.voxelize_binary_mask()


@pytest.fixture
def oriented_image():
    image = pv.ImageData()
    image.spacing = (1.1, 1.2, 1.3)
    image.dimensions = (10, 11, 12)
    image.offset = (4, 5, 6)
    image.origin = (3.1, 2.1, 1.1)
    image.direction_matrix = pv.Transform().rotate_vector((4, 5, 6), 30).matrix[:3, :3]
    image['scalars'] = np.ones((image.n_points,))
    return image


@pytest.fixture
def oriented_polydata(oriented_image):
    oriented_poly = oriented_image.pad_image().contour_labels(smoothing=False)
    assert np.allclose(oriented_poly.bounds, oriented_image.points_to_cells().bounds, atol=0.1)
    return oriented_poly


def test_voxelize_binary_mask_orientation(oriented_image, oriented_polydata):
    mask = oriented_polydata.voxelize_binary_mask(reference_volume=oriented_image)
    assert mask.bounds == oriented_image.bounds
    mask_as_surface = mask.pad_image().contour_labels(smoothing=False)
    assert mask_as_surface.bounds == oriented_polydata.bounds


def test_voxelize_binary_mask_raises(sphere):
    match = 'Spacing and dimensions cannot both be set. Set one or the other.'
    with pytest.raises(TypeError, match=match):
        sphere.voxelize_binary_mask(dimensions=(1, 2, 3), spacing=(4, 5, 6))

    match = 'Spacing and cell length options cannot both be set. Set one or the other.'
    with pytest.raises(TypeError, match=match):
        sphere.voxelize_binary_mask(spacing=(4, 5, 6), cell_length_percentile=0.2)
    with pytest.raises(TypeError, match=match):
        sphere.voxelize_binary_mask(spacing=0.1, cell_length_sample_size=sphere.n_cells)

    match = 'Rounding func cannot be set when dimensions is specified. Set one or the other.'
    with pytest.raises(TypeError, match=match):
        sphere.voxelize_binary_mask(dimensions=(1, 2, 3), rounding_func=np.round)

    for parameter in [
        'dimensions',
        'spacing',
        'rounding_func',
        'cell_length_percentile',
        'cell_length_sample_size',
    ]:
        kwargs = {parameter: 0}  # Give parameter any value for test
        match = (
            'Cannot specify a reference volume with other geometry parameters. '
            '`reference_volume` must define the geometry exclusively.'
        )
        with pytest.raises(TypeError, match=match):
            sphere.voxelize_binary_mask(reference_volume=pv.ImageData(), **kwargs)


def test_voxelize_binary_mask_numpy_values(sphere):
    mask = sphere.voxelize_binary_mask(foreground_value=np.uint8(2), background_value=np.int32(0))
    assert mask['mask'].dtype == np.uint8
    assert np.array_equal(np.unique(mask['mask']), [0, 2])


@pytest.mark.parametrize('slab_slices', [1, 3, 1000])
def test_voxelize_binary_mask_slabs(ant, monkeypatch, slab_slices):
    from pyvista.core.filters import data_set

    expected = ant.voxelize_binary_mask(dimensions=(20, 21, 22))
    monkeypatch.setattr(data_set, '_STENCIL_SLAB_SLICES', slab_slices)
    mask = ant.voxelize_binary_mask(dimensions=(20, 21, 22))
    assert np.array_equal(mask['mask'], expected['mask'])


def test_voxelize_binary_mask_sphere_values():
    sphere = pv.Sphere(radius=1.0, theta_resolution=200, phi_resolution=200)
    mask = sphere.voxelize_binary_mask(dimensions=(41, 43, 45))
    inside = mask['mask'].astype(bool)
    distance = np.linalg.norm(mask.points, axis=1)
    margin = max(mask.spacing)
    # Points well inside the sphere are foreground and points well outside are background
    assert np.all(inside[distance < 1 - margin])
    assert not np.any(inside[distance > 1 + margin])
    volume = inside.sum() * np.prod(mask.spacing)
    assert np.isclose(volume, 4 / 3 * np.pi, rtol=0.05)


def test_voxelize_binary_mask_reference_volume_beyond_mesh():
    # Slices of the reference volume beyond the mesh are background
    sphere = pv.Sphere()
    reference = pv.ImageData(
        dimensions=(12, 12, 40), spacing=(0.1, 0.1, 0.1), origin=(-0.55, -0.55, -2.0)
    )
    mask = sphere.voxelize_binary_mask(reference_volume=reference)
    z = mask.points[:, 2]
    assert not np.any(mask['mask'][np.abs(z) > 0.6])
    assert np.any(mask['mask'][np.abs(z) < 0.3])


def test_voxelize_rectilinear(ant):
    vox = ant.voxelize_rectilinear()
    assert isinstance(vox, pv.RectilinearGrid)

    # Test dimensions
    dims = np.array((10, 20, 30))
    vox = ant.voxelize_rectilinear(dimensions=dims)
    assert np.array_equal(vox.dimensions, dims)

    # Test spacing by voxelizing as a single cell
    bnds = ant.bounds
    size = bnds.x_max - bnds.x_min, bnds.y_max - bnds.y_min, bnds.z_max - bnds.z_min
    single_cell_dims = np.array((2, 2, 2))
    vox = ant.voxelize_rectilinear(spacing=size)
    assert np.allclose(vox.dimensions, single_cell_dims)
    assert np.allclose(vox.bounds, ant.bounds)

    # Test reference volume - specify both dimensions and spacing
    reference_volume = pv.ImageData(dimensions=single_cell_dims - 1, spacing=size)
    vox = ant.voxelize_rectilinear(reference_volume=reference_volume)
    assert np.allclose(vox.dimensions, single_cell_dims)
    assert np.allclose(vox.bounds, ant.bounds)

    # Test scalar values
    foreground = 2
    background = 3
    vox = ant.voxelize_rectilinear(foreground_value=foreground, background_value=background)
    assert 'mask' in vox.cell_data
    assert vox.array_names == ['mask']
    values = np.unique(vox['mask'])
    assert np.array_equal(values, [foreground, background])

    # Test other keywords
    vox = ant.voxelize(cell_length_percentile=0.5)
    assert vox.n_cells
    vox = ant.voxelize(cell_length_sample_size=ant.n_cells)
    assert vox.n_cells
    assert vox.n_cells
    vox = ant.voxelize_rectilinear(progress_bar=True)
    assert vox.n_cells
    vox = ant.voxelize_rectilinear(spacing=(0.1, 0.2, 0.3), rounding_func=np.ceil)
    assert vox.n_cells

    # Test invalid input
    with pytest.raises(TypeError, match='Object arrays are not supported'):
        ant.voxelize_rectilinear(spacing={0.5, 0.3})


def test_voxelize(ant):
    vox = ant.voxelize()
    assert isinstance(vox, pv.UnstructuredGrid)
    assert vox.array_names == []

    # Test dimensions
    dims = np.array((10, 20, 30))
    vox = pv.Cube().voxelize(dimensions=dims)
    assert np.array_equal(vox.n_points, np.prod(dims))

    # Test spacing by voxelizing as a single cell
    bnds = ant.bounds
    size = bnds.x_max - bnds.x_min, bnds.y_max - bnds.y_min, bnds.z_max - bnds.z_min
    vox = ant.voxelize(spacing=size)
    assert np.allclose(vox.n_cells, 1)
    assert np.allclose(vox.bounds, ant.bounds)

    # Test other keywords
    vox = ant.voxelize(cell_length_percentile=0.5)
    assert vox.n_cells
    vox = ant.voxelize(cell_length_sample_size=ant.n_cells)
    assert vox.n_cells
    vox = ant.voxelize(progress_bar=True)
    assert vox.n_cells
    vox = ant.voxelize(spacing=(0.1, 0.2, 0.3), rounding_func=np.ceil)
    assert vox.n_cells

    # Test invalid input
    with pytest.raises(TypeError, match='Object arrays are not supported'):
        ant.voxelize(spacing={0.5, 0.3})


def test_filters_keep_the_input_subclass():
    class _Grid(pv.UnstructuredGrid):
        pass

    mesh = _Grid(pv.Cube(clean=False).cast_to_unstructured_grid())
    mesh['vectors'] = np.zeros((mesh.n_points, 3))
    mesh['labels'] = np.arange(mesh.n_points) % 3
    mesh['scalars'] = np.zeros(mesh.n_points)
    source = pv.Cube().cast_to_unstructured_grid()
    source['data'] = np.arange(source.n_points, dtype=float)

    assert type(mesh.warp_by_vector('vectors')) is _Grid
    assert type(mesh.warp_by_scalar('scalars')) is _Grid
    assert type(mesh.texture_map_to_plane()) is _Grid
    assert type(mesh.texture_map_to_sphere()) is _Grid
    assert type(mesh.compute_derivative('vectors')) is _Grid
    assert type(mesh.extract_cells_by_type(pv.CellType.QUAD)) is _Grid
    assert type(mesh.pack_labels(scalars='labels')) is _Grid
    assert type(mesh.sort_labels(scalars='labels')) is _Grid
    assert type(mesh.interpolate(source)) is _Grid

    # A warp still changes the class where it is meant to
    image = pv.ImageData(dimensions=(3, 3, 3))
    image['scalars'] = np.zeros(image.n_points)
    assert type(image.warp_by_scalar('scalars')) is pv.StructuredGrid


@pytest.mark.parametrize('n_channels', [3, 4])
@pytest.mark.parametrize('color_type', ['int_rgb', 'int_rgba'])
def test_color_labels_int_colormap_matches_color(color_type, n_channels):
    values = np.array([0.0, 0.5, 1.5, 2.5, 127.5, 128.5, 254.5, 255.0]) / 255
    cmap_colors = np.column_stack([values, values[::-1], np.roll(values, 3), values])
    cmap_colors = cmap_colors[:, :n_channels]
    labels = pv.ImageData(dimensions=(len(values), 1, 1))
    labels['labels'] = np.arange(len(values))
    colored = labels.color_labels(ListedColormap(cmap_colors), color_type=color_type)
    expected = [getattr(pv.Color(c), color_type) for c in cmap_colors.tolist()]
    assert np.array_equal(colored['labels' + color_type.removeprefix('int')], expected)


def test_color_labels_int_colormap_named_colors():
    labels = pv.ImageData(dimensions=(2, 1, 1))
    labels['labels'] = [0, 1]
    colored = labels.color_labels(ListedColormap(['red', 'blue']))
    assert np.array_equal(colored['labels_rgb'], [[255, 0, 0], [0, 0, 255]])


_TURNED_IMAGE_FILTERS = {
    'threshold': lambda image: image.threshold(-np.inf, scalars='ids'),
    'extract_cells': lambda image: image.extract_cells(range(image.n_cells)),
    'extract_points': lambda image: image.extract_points(range(image.n_points)),
    'extract_values': lambda image: image.extract_values(ranges=[-np.inf, np.inf], scalars='ids'),
    'connectivity': lambda image: image.connectivity(),
    'shrink': lambda image: image.shrink(1.0),
    'separate_cells': lambda image: image.separate_cells(),
    'merge': lambda image: image.merge(pv.UnstructuredGrid()),
    'merge_other': lambda image: pv.UnstructuredGrid().merge(image),
    'merge_list': lambda image: pv.UnstructuredGrid().merge([image]),
    'combine': lambda image: pv.MultiBlock([image]).combine(),
}


def _image_with_cell_ids():
    """Return an image with a cell data array of its cell ids."""
    image = pv.ImageData(dimensions=(3, 4, 5), spacing=(1, 2, 3))
    image.cell_data['ids'] = np.arange(image.n_cells, dtype=float)
    return image


@pytest.fixture(params=['rotate_z', 'rotate_x'])
def turned_image(request):
    """Return an image turned by a quarter turn."""
    return getattr(_image_with_cell_ids(), request.param)(90)


@pytest.mark.needs_vtk_version((9, 7), reason='Older VTK flags every voxel as invalid')
@pytest.mark.parametrize('name', list(_TURNED_IMAGE_FILTERS))
def test_turned_image_filter_keeps_cells_valid(turned_image, name):
    expected_volume = np.prod(np.array(turned_image.dimensions) - 1) * np.prod(
        turned_image.spacing
    )

    output = _TURNED_IMAGE_FILTERS[name](turned_image)

    output.validate_mesh(action='error')
    assert output.n_cells == turned_image.n_cells
    assert np.isclose(output.volume, expected_volume)
    assert np.array_equal(output.cell_data['ids'], turned_image.cell_data['ids'])


@pytest.mark.parametrize('mirror', [np.eye(3), np.diag((-1.0, 1.0, 1.0))])
@pytest.mark.parametrize('name', list(_TURNED_IMAGE_FILTERS))
def test_off_axis_image_filter_warns_and_keeps_cells(name, mirror):
    image = _image_with_cell_ids()
    image.direction_matrix = pv.Transform().rotate_vector((1, 2, 3), 40).matrix[:3, :3] @ mirror

    with pytest.warns(pv.InvalidMeshWarning, match='convert_axis_aligned_cells'):
        output = _TURNED_IMAGE_FILTERS[name](image)

    assert output.distinct_cell_types == {pv.CellType.VOXEL}
    assert np.array_equal(output.cell_data['ids'], image.cell_data['ids'])
    assert np.allclose(output.cell_centers().points, image.cell_centers().points, atol=1e-5)


def _off_axis_image():
    """Return an image with cell ids that is turned off the coordinate axes."""
    return _image_with_cell_ids().rotate_vector((1, 2, 3), 40)


@pytest.mark.parametrize(
    'filter_without_voxels',
    [
        lambda image: image.extract_points(3, adjacent_cells=False, include_cells=False),
        lambda image: image.extract_cells([]),
        lambda image: image.threshold(np.inf, scalars='ids'),
    ],
)
def test_off_axis_image_filter_without_voxels_does_not_warn(filter_without_voxels):
    output = filter_without_voxels(_off_axis_image())

    assert pv.CellType.VOXEL not in output.distinct_cell_types


def test_off_axis_image_merge_warns_once():
    image = _off_axis_image()

    with pytest.warns(pv.InvalidMeshWarning) as record:
        image.merge(image)

    assert [warning.category for warning in record].count(pv.InvalidMeshWarning) == 1


def test_off_axis_image_integrate_data():
    image = _off_axis_image()

    integrated = image.integrate_data()

    assert np.isclose(integrated['Volume'][0], _image_with_cell_ids().volume)
    assert np.isclose(integrated['ids'][0], _image_with_cell_ids().integrate_data()['ids'][0])


def test_turned_image_integrate_data(turned_image):
    expected_volume = np.prod(np.array(turned_image.dimensions) - 1) * np.prod(
        turned_image.spacing
    )

    integrated = turned_image.integrate_data()

    assert np.isclose(integrated['Volume'][0], expected_volume)


@pytest.mark.parametrize('mesh_type', [pv.ImageData, pv.StructuredGrid])
@pytest.mark.parametrize('dimensions', [(4, 5, 1), (4, 1, 5), (1, 4, 5)])
@pytest.mark.parametrize(
    ('method', 'args'),
    [
        ('rotate_x', (90,)),
        ('rotate_y', (90,)),
        ('rotate_z', (30,)),
        ('rotate_vector', ((1, 2, 3), 40)),
    ],
)
def test_compute_derivative_tilted_flat_grid(method, args, dimensions, mesh_type):
    field_gradient = np.array((1.0, 10.0, 100.0))
    mesh = pv.ImageData(dimensions=dimensions, spacing=(1, 2, 3))
    if mesh_type is pv.StructuredGrid:
        mesh = mesh.cast_to_structured_grid()
    mesh = getattr(mesh, method)(*args)
    mesh.point_data['field'] = mesh.points @ field_gradient
    corner, first, *_, last = mesh.points
    normal = np.cross(first - corner, last - corner)
    normal /= np.linalg.norm(normal)
    in_plane_gradient = field_gradient - (field_gradient @ normal) * normal

    derivative = mesh.compute_derivative(scalars='field')

    assert type(derivative) is mesh_type
    assert np.allclose(derivative.points, mesh.points)
    assert np.allclose(derivative['gradient'], in_plane_gradient)
    assert 'gradient' not in mesh.point_data


def test_compute_derivative_tilted_flat_grid_default_scalars():
    mesh = pv.ImageData(dimensions=(4, 5, 1)).rotate_x(40)
    mesh.point_data['field'] = mesh.points[:, 0]
    mesh.set_active_scalars(None)
    plain = pv.ImageData(dimensions=(4, 5, 1))
    plain.point_data['field'] = plain.points[:, 0]
    plain.set_active_scalars(None)

    derivative = mesh.compute_derivative()

    assert derivative.active_scalars_name == plain.compute_derivative().active_scalars_name
    assert np.allclose(derivative['gradient'], (1.0, 0.0, 0.0))


@pytest.mark.needs_vtk_version((9, 7), reason='Older VTK flags every voxel as invalid')
@pytest.mark.parametrize('direction', [np.diag((-1.0, 1.0, 1.0)), -np.eye(3)])
def test_mirrored_image_extract_cells_keeps_ids(direction):
    image = pv.ImageData(dimensions=(3, 4, 5), spacing=(1, 2, 3))
    image.direction_matrix = direction
    image.cell_data['ids'] = np.arange(image.n_cells)
    ids = [0, 5]

    extracted = image.extract_cells(ids)

    extracted.validate_mesh(action='error')
    assert np.array_equal(extracted.cell_data['ids'], ids)
    assert np.allclose(extracted.cell_centers().points, image.cell_centers().points[ids])


@pytest.mark.parametrize(
    ('points_dtype', 'expected'), [(None, np.float32), ('float64', np.float64)]
)
def test_turned_image_filter_honors_points_dtype(
    turned_image, points_dtype, expected, monkeypatch
):
    monkeypatch.setattr(pv.global_config, 'points_dtype', points_dtype)
    plain_image = pv.ImageData(dimensions=turned_image.dimensions)
    plain_image.cell_data['ids'] = turned_image.cell_data['ids']

    output = turned_image.threshold(-np.inf, scalars='ids')

    assert output.points.dtype == expected
    assert plain_image.threshold(-np.inf, scalars='ids').points.dtype == expected
    if expected == np.float64:
        assert np.array_equal(output.bounds, turned_image.bounds)
