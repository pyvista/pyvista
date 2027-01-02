from __future__ import annotations

import re
import string
import sys

from hypothesis import HealthCheck
from hypothesis import given
from hypothesis import settings
from hypothesis.extra.numpy import arrays
from hypothesis.strategies import integers
from hypothesis.strategies import lists
from hypothesis.strategies import text
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import pyvista as pv
from pyvista import _vtk
from pyvista.core.errors import PyVistaDeprecationWarning
from pyvista.core.utilities.arrays import FieldAssociation
from pyvista.core.utilities.arrays import convert_array


@pytest.fixture
def hexbeam_point_attributes(hexbeam):
    return hexbeam.point_data


@pytest.fixture
def hexbeam_field_attributes(hexbeam):
    return hexbeam.field_data


@pytest.fixture
def insert_arange_narray(hexbeam_point_attributes):
    n_points = hexbeam_point_attributes.dataset.GetNumberOfPoints()
    sample_array = np.arange(n_points)
    hexbeam_point_attributes.set_array(sample_array, 'sample_array')
    return hexbeam_point_attributes, sample_array


@pytest.fixture
def insert_bool_array(hexbeam_point_attributes):
    n_points = hexbeam_point_attributes.dataset.GetNumberOfPoints()
    sample_array = np.ones(n_points, np.bool_)
    hexbeam_point_attributes.set_array(sample_array, 'sample_array')
    return hexbeam_point_attributes, sample_array


@pytest.fixture
def insert_string_array(hexbeam_point_attributes):
    n_points = hexbeam_point_attributes.dataset.GetNumberOfPoints()
    sample_array = np.repeat('A', n_points)
    hexbeam_point_attributes.set_array(sample_array, 'sample_array')
    return hexbeam_point_attributes, sample_array


@pytest.mark.parametrize('i', [1, None, object(), True])
def test_setitem_raises(i):
    with pytest.raises(TypeError, match=r'Only strings are valid keys for DataSetAttributes.'):
        pv.Sphere().point_data[i] = 1


def test_init(hexbeam):
    attributes = pv.DataSetAttributes(
        hexbeam.GetPointData(),
        dataset=hexbeam,
        association=FieldAssociation.POINT,
    )
    assert attributes.VTKObject == hexbeam.GetPointData()
    assert attributes.dataset == hexbeam
    assert attributes.association == FieldAssociation.POINT


def test_bool(hexbeam_point_attributes):
    assert bool(len(hexbeam_point_attributes)) is bool(hexbeam_point_attributes)
    hexbeam_point_attributes.clear()
    assert bool(len(hexbeam_point_attributes)) is bool(hexbeam_point_attributes)


def test_getitem(hexbeam_point_attributes):
    with pytest.raises(TypeError, match='Only strings'):
        hexbeam_point_attributes[0]


def test_setitem(hexbeam_point_attributes):
    with pytest.raises(TypeError, match='Only strings'):
        hexbeam_point_attributes[0]


def test_repr(hexbeam_point_attributes):
    repr_str = str(hexbeam_point_attributes)
    assert 'POINT' in repr_str
    assert 'DataSetAttributes' in repr_str
    assert 'Contains arrays' in repr_str
    assert '...' not in repr_str

    # ensure long names are abbreviated
    sz = hexbeam_point_attributes.values()[0].size
    data = np.zeros(sz)
    hexbeam_point_attributes['thisisaverylongnameover20char'] = data
    assert '...' in str(hexbeam_point_attributes)

    # ensure datatype str is in repr
    assert str(data.dtype) in str(hexbeam_point_attributes)

    # ensure VECTOR in repr
    vectors0 = np.random.default_rng().random((sz, 3))
    hexbeam_point_attributes.set_vectors(vectors0, 'vectors0')
    assert 'VECTOR' in str(hexbeam_point_attributes)


def test_repr_field_attributes_with_string(hexbeam_field_attributes):
    repr_str = str(hexbeam_field_attributes)
    assert 'DataSetAttributes' in repr_str
    assert 'Contains arrays : None' in repr_str

    hexbeam_field_attributes['string_data'] = ['hello', 'world']
    repr_str = str(hexbeam_field_attributes)
    assert 'string_data             <U5        (2,)' in repr_str


def test_empty_active_vectors(hexbeam):
    assert hexbeam.active_vectors is None


def test_valid_array_len_points(hexbeam):
    assert hexbeam.point_data.valid_array_len == hexbeam.n_points


def test_valid_array_len_cells(hexbeam):
    assert hexbeam.cell_data.valid_array_len == hexbeam.n_cells


def test_valid_array_len_field(hexbeam):
    assert hexbeam.field_data.valid_array_len is None


def test_get(sphere):
    point_data = np.arange(sphere.n_points)
    sphere.clear_data()
    key = 'my-data'
    sphere.point_data[key] = point_data
    assert np.array_equal(sphere.point_data.get(key), point_data)
    assert sphere.point_data.get('invalid-key') is None

    default = 'default'
    assert sphere.point_data.get('invalid-key', default) is default


def test_active_scalars_name(sphere):
    sphere.clear_data()
    assert sphere.point_data.active_scalars_name is None

    key = 'data0'
    sphere.point_data[key] = range(sphere.n_points)
    assert sphere.point_data.active_scalars_name == key

    sphere.point_data.active_scalars_name = None
    assert sphere.point_data.active_scalars_name is None


def test_active_scalars_name_unnamed_array(sphere):
    sphere.clear_data()
    scalars = pv.convert_array(np.arange(sphere.n_points, dtype=float))
    sphere.point_data.VTKObject.SetScalars(scalars)
    assert sphere.point_data.active_scalars_name == 'Unnamed_0'
    assert sphere.active_scalars_name == 'Unnamed_0'


@pytest.mark.parametrize('attr', ['active_scalars_name', 'active_texture_coordinates_name'])
def test_active_name_setter_missing_array_raises(sphere, attr):
    with pytest.raises(KeyError, match='missing'):
        setattr(sphere.point_data, attr, 'missing')


@pytest.mark.parametrize('attr', ['active_scalars_name', 'active_texture_coordinates_name'])
def test_active_name_setter_ignores_string_array(plane, attr):
    plane.point_data['strings'] = np.array(['a'] * plane.n_points)
    before = getattr(plane.point_data, attr)
    setattr(plane.point_data, attr, 'strings')
    assert getattr(plane.point_data, attr) == before
    assert before != 'strings'


def test_active_normals_name():
    # Load dataset known to have active normals by default
    sphere = pv.Sphere()
    assert sphere.point_data._active_normals_name == 'Normals'
    sphere.clear_data()
    assert sphere.point_data._active_normals_name is None

    # Set name of custom normals
    key = 'data0'
    normals = np.array([[0, 1, 0]] * sphere.n_points)
    sphere.point_data[key] = normals
    assert sphere.point_data._active_normals_name is None
    sphere.point_data._active_normals_name = key
    assert sphere.point_data._active_normals_name == 'data0'

    # Test raises
    sphere.point_data[key] = range(sphere.n_points)
    with pytest.raises(ValueError, match=re.escape('data0 needs 3 components, has (1)')):
        sphere.point_data._active_normals_name = key
    with pytest.raises(KeyError, match='DataSetAttribute does not contain "foobar"'):
        sphere.point_data._active_normals_name = 'foobar'


def test_set_scalars(sphere):
    scalars = np.arange(sphere.n_points)
    key = 'scalars'
    sphere.point_data.set_scalars(scalars, key)
    assert sphere.point_data.active_scalars_name == key


def test_eq(sphere):
    sphere = pv.Sphere()
    sphere.clear_data()

    # check wrong type
    assert sphere.point_data != [1, 2, 3]

    sphere.point_data['data0'] = np.zeros(sphere.n_points)
    sphere.point_data['data1'] = np.arange(sphere.n_points)
    deep_cp = sphere.copy(deep=True)
    shal_cp = sphere.copy(deep=False)
    assert sphere.point_data == deep_cp.point_data
    assert sphere.point_data == shal_cp.point_data

    # verify inplace change
    sphere.point_data['data0'] += 1
    assert sphere.point_data != deep_cp.point_data
    assert sphere.point_data == shal_cp.point_data

    # verify key removal
    deep_cp = sphere.copy(deep=True)
    del deep_cp.point_data['data0']
    assert sphere.point_data != deep_cp.point_data


def test_add_matrix(hexbeam):
    mat_shape = (hexbeam.n_points, 3, 2)
    mat = np.random.default_rng().random(mat_shape)
    hexbeam.point_data.set_array(mat, 'mat')
    matout = hexbeam.point_data['mat'].reshape(mat_shape)
    assert np.allclose(mat, matout)


def test_set_fails_with_wrong_shape(hexbeam):
    with pytest.raises(ValueError):  # noqa: PT011
        hexbeam['foo'] = [1, 2, 3]
    with pytest.raises(ValueError):  # noqa: PT011
        hexbeam.point_data['foo'] = [1, 2, 3]
    with pytest.raises(ValueError):  # noqa: PT011
        hexbeam.cell_data['foo'] = [1, 2, 3]

    # Use vtk methods directly to add bad data. This can simulate
    # cases where buggy vtk methods may set arrays with incorrect shape
    bad_data = convert_array([1, 2, 3], 'foo')
    hexbeam.cell_data.VTKObject.AddArray(bad_data)
    with pytest.raises(ValueError):  # noqa: PT011
        hexbeam.cell_data['foo'] = hexbeam.cell_data['foo']


def test_set_active_scalars_fail(hexbeam):
    with pytest.raises(ValueError, match="preference 'field' is not valid"):
        hexbeam.set_active_scalars('foo', preference='field')
    with pytest.raises(KeyError):
        hexbeam.set_active_scalars('foo')


def test_set_active_vectors(hexbeam):
    vectors = np.random.default_rng().random((hexbeam.n_points, 3))
    hexbeam['vectors'] = vectors
    hexbeam.set_active_vectors('vectors')
    assert np.allclose(hexbeam.active_vectors, vectors)


def test_set_vectors(hexbeam):
    assert hexbeam.point_data.active_vectors is None
    vectors = np.random.default_rng().random((hexbeam.n_points, 3))
    hexbeam.point_data.set_vectors(vectors, 'my-vectors')
    assert np.allclose(hexbeam.point_data.active_vectors, vectors)

    # check clearing
    hexbeam.point_data.active_vectors_name = None
    assert hexbeam.point_data.active_vectors_name is None


def test_set_invalid_vectors(hexbeam):
    # verify non-vector data does not become active vectors
    not_vectors = np.random.default_rng().random(hexbeam.n_points)
    with pytest.raises(ValueError):  # noqa: PT011
        hexbeam.point_data.set_vectors(not_vectors, 'my-vectors')


def test_set_texture_coordinates_name():
    mesh = pv.Cube()
    old_name = mesh.point_data.active_texture_coordinates_name
    assert mesh.point_data.active_texture_coordinates_name is not None
    mesh.point_data.active_texture_coordinates_name = None
    assert mesh.point_data.active_texture_coordinates_name is None

    mesh.point_data.active_texture_coordinates_name = old_name
    assert mesh.point_data.active_texture_coordinates_name == old_name


def test_set_bitarray(hexbeam):
    """Test bitarrays are properly loaded and represented in datasetattributes."""
    hexbeam.clear_data()
    assert 'bool' not in str(hexbeam.point_data)

    arr = np.zeros(hexbeam.n_points, dtype=bool)
    arr[::2] = 1
    hexbeam.point_data['bitarray'] = arr

    assert hexbeam.point_data['bitarray'].dtype == np.bool_
    assert 'bool' in str(hexbeam.point_data)
    assert np.allclose(hexbeam.point_data['bitarray'], arr)

    # ensure overwriting the type changes association
    hexbeam.point_data['bitarray'] = arr.astype(np.int32)
    assert hexbeam.point_data['bitarray'].dtype == np.int32


@pytest.mark.parametrize('array_key', ['invalid_array_name', -1])
def test_get_array_should_fail_if_does_not_exist(array_key, hexbeam_point_attributes):
    with pytest.raises(KeyError):
        hexbeam_point_attributes.get_array(array_key)


def test_get_array_should_return_bool_array(insert_bool_array):
    dsa, _ = insert_bool_array
    output_array = dsa.get_array('sample_array')
    assert output_array.dtype == np.bool_


def test_get_array_bool_array_should_be_identical(insert_bool_array):
    dsa, sample_array = insert_bool_array
    output_array = dsa.get_array('sample_array')
    assert np.array_equal(output_array, sample_array)


@pytest.mark.parametrize('method', ['contour', 'marching_cubes'])
def test_bool_array_contour_output(method):
    image = pv.ImageData(dimensions=(6, 6, 6))
    mask = np.zeros(image.dimensions, dtype=bool)
    mask[2:4, 2:4, 2:4] = True
    image.point_data['mask'] = mask.ravel(order='F')

    contours = image.contour([0.5], scalars='mask', method=method)

    assert contours.n_points
    array = contours.point_data['mask']
    assert array.dtype == np.float32
    assert np.array_equal(array, np.full(contours.n_points, 0.5))


def test_bool_array_integrate_data_output():
    mesh = pv.Plane(i_resolution=2, j_resolution=2)
    mesh.point_data['point_mask'] = np.ones(mesh.n_points, dtype=bool)
    mesh.cell_data['cell_mask'] = np.ones(mesh.n_cells, dtype=bool)

    integrated = mesh.integrate_data()

    for array in (integrated.point_data['point_mask'], integrated.cell_data['cell_mask']):
        assert array.dtype == np.float64
        assert np.allclose(array, [mesh.area])


def test_bool_array_name_reused_by_int8_array():
    mesh = pv.Plane(i_resolution=2, j_resolution=2)
    mesh.point_data['mask'] = np.ones(mesh.n_points, dtype=bool)
    replacement = pv.convert_array(np.arange(mesh.n_points, dtype=np.int8), name='mask')
    mesh.point_data.VTKObject.AddArray(replacement)

    array = mesh.point_data['mask']
    assert array.dtype == np.int8
    assert np.array_equal(array, np.arange(mesh.n_points))


def test_add_should_not_add_none_array(hexbeam_point_attributes):
    with pytest.raises(TypeError):
        hexbeam_point_attributes.set_array(None, 'sample_array')


def test_add_should_contain_array_name(insert_arange_narray):
    dsa, _ = insert_arange_narray
    assert 'sample_array' in dsa


def test_add_should_contain_exact_array(insert_arange_narray):
    dsa, sample_array = insert_arange_narray
    assert np.array_equal(sample_array, dsa['sample_array'])


def test_getters_should_return_same_result(insert_arange_narray):
    dsa, _sample_array = insert_arange_narray
    result_a = dsa.get_array('sample_array')
    result_b = dsa['sample_array']
    assert np.array_equal(result_a, result_b)


def test_contains_should_contain_when_added(insert_arange_narray):
    dsa, _sample_array = insert_arange_narray
    assert 'sample_array' in dsa


def test_contains_empty_string_preserves_keys_rename_side_effect(hexbeam):
    """Empty-name lookup must still trigger ``keys()``'s legacy rename so
    anonymous arrays injected by codepaths like ``set_custom_opacity`` get
    a unique ``Unnamed_<i>`` name. Regression for the GIF-writer fallout
    discovered while implementing the HasArray fast path.
    """
    pd = hexbeam.point_data
    # Inject an anonymous array directly via VTK so it has an empty name.
    arr = _vtk.vtkFloatArray()
    arr.SetNumberOfValues(hexbeam.n_points)
    pd.VTKObject.AddArray(arr)
    # Name is empty before the lookup.
    assert pd.VTKObject.GetAbstractArray(pd.VTKObject.GetNumberOfArrays() - 1).GetName() in (
        None,
        '',
    )
    # The ``''`` lookup must run keys() and rename the anonymous array.
    assert '' not in pd
    last = pd.VTKObject.GetAbstractArray(pd.VTKObject.GetNumberOfArrays() - 1)
    name = last.GetName()
    assert name
    assert name.startswith('Unnamed_')


def test_set_array_catch(hexbeam):
    data = np.zeros(hexbeam.n_points)
    with pytest.raises(TypeError, match='`name` must be a string'):
        hexbeam.point_data.set_array(data, name=['foo'])


@settings(max_examples=20, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(scalar=integers(min_value=-sys.maxsize - 1, max_value=sys.maxsize))
def test_set_array_should_accept_scalar_value(scalar, hexbeam_point_attributes):
    with pytest.warns(PyVistaDeprecationWarning, match='from a scalar is deprecated'):
        hexbeam_point_attributes.set_array(scalar, name='int_array')


@settings(max_examples=20, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(scalar=integers(min_value=-sys.maxsize - 1, max_value=sys.maxsize))
def test_set_array_scalar_value_should_give_array(scalar, hexbeam_point_attributes):
    with pytest.warns(PyVistaDeprecationWarning, match='from a scalar is deprecated'):
        hexbeam_point_attributes.set_array(scalar, name='int_array')
    expected = np.full(hexbeam_point_attributes.dataset.n_points, scalar)
    assert np.array_equal(expected, hexbeam_point_attributes['int_array'])


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    arr=lists(text(alphabet=string.ascii_letters + string.digits + string.whitespace), max_size=16)
)
def test_set_array_string_lists_should_equal(arr, hexbeam_field_attributes):
    hexbeam_field_attributes['string_arr'] = arr
    assert arr == hexbeam_field_attributes['string_arr'].tolist()


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(arr=arrays(dtype='U', shape=10))
def test_set_array_string_array_should_equal(arr, hexbeam_field_attributes):
    if not ''.join(arr).isascii():
        with pytest.raises(ValueError, match='non-ASCII'):
            hexbeam_field_attributes['string_arr'] = arr
        return

    hexbeam_field_attributes['string_arr'] = arr
    assert np.array_equiv(arr, hexbeam_field_attributes['string_arr'])


def test_hexbeam_field_attributes_active_scalars(hexbeam_field_attributes):
    with pytest.raises(TypeError):
        _ = hexbeam_field_attributes.active_scalars


def test_should_remove_array(insert_arange_narray):
    dsa, _sample_array = insert_arange_narray
    dsa.remove('sample_array')
    assert 'sample_array' not in dsa


def test_should_del_array(insert_arange_narray):
    dsa, _sample_array = insert_arange_narray
    del dsa['sample_array']
    assert 'sample_array' not in dsa


def test_should_pop_array(insert_arange_narray):
    dsa, _sample_array = insert_arange_narray
    dsa.pop('sample_array')
    assert 'sample_array' not in dsa


@pytest.mark.parametrize(
    'inserted',
    ['insert_arange_narray', 'insert_bool_array', 'insert_string_array'],
)
def test_pop_should_return_array(request, inserted):
    """`pop` returns the array that was inserted, whatever its dtype."""
    dsa, sample_array = request.getfixturevalue(inserted)
    other_array = dsa.pop('sample_array')
    assert np.array_equal(other_array, sample_array)


def test_should_pop_array_invalid(insert_arange_narray):
    dsa, _sample_array = insert_arange_narray
    key = 'invalid_key'
    assert key not in dsa
    default = 20
    assert dsa.pop(key, default) is default


@pytest.mark.parametrize('removed_key', [None, 'nonexistent_array_name', '', -1])
def test_remove_should_fail_on_bad_argument(removed_key, hexbeam_point_attributes):
    if removed_key in [None, -1]:
        with pytest.raises(TypeError):
            hexbeam_point_attributes.remove(removed_key)
    else:
        with pytest.raises(KeyError):
            hexbeam_point_attributes.remove(removed_key)


@pytest.mark.parametrize('removed_key', [None, 'nonexistent_array_name', '', -1])
def test_del_should_fail_bad_argument(removed_key, hexbeam_point_attributes):
    if removed_key in [None, -1]:
        with pytest.raises(TypeError):
            del hexbeam_point_attributes[removed_key]
    else:
        with pytest.raises(KeyError):
            del hexbeam_point_attributes[removed_key]


@pytest.mark.parametrize('removed_key', [None, 'nonexistent_array_name', '', -1])
def test_pop_should_fail_bad_argument(removed_key, hexbeam_point_attributes):
    if removed_key in [None, -1]:
        with pytest.raises(TypeError):
            hexbeam_point_attributes.pop(removed_key)
    else:
        with pytest.raises(KeyError):
            hexbeam_point_attributes.pop(removed_key)


def test_length_should_increment_on_set_array(hexbeam_point_attributes):
    initial_len = len(hexbeam_point_attributes)
    n_points = hexbeam_point_attributes.dataset.GetNumberOfPoints()
    sample_array = np.arange(n_points)
    hexbeam_point_attributes.set_array(sample_array, 'sample_array')
    assert len(hexbeam_point_attributes) == initial_len + 1


def test_length_should_decrement_on_remove(insert_arange_narray):
    dsa, _sample_array = insert_arange_narray
    initial_len = len(dsa)
    dsa.remove('sample_array')
    assert len(dsa) == initial_len - 1


def test_length_should_decrement_on_pop(insert_arange_narray):
    dsa, _sample_array = insert_arange_narray
    initial_len = len(dsa)
    dsa.pop('sample_array')
    assert len(dsa) == initial_len - 1


def test_length_should_be_0_on_clear(insert_arange_narray):
    dsa, _sample_array = insert_arange_narray
    assert len(dsa) != 0
    dsa.clear()
    assert len(dsa) == 0


def test_keys_should_be_strings(insert_arange_narray):
    dsa, _sample_array = insert_arange_narray
    for name in dsa.keys():
        assert isinstance(name, str)


def test_key_should_exist(insert_arange_narray):
    dsa, _sample_array = insert_arange_narray
    assert 'sample_array' in dsa.keys()


def test_values_should_be_pyvista_ndarrays(insert_arange_narray):
    dsa, _sample_array = insert_arange_narray
    for arr in dsa.values():
        assert type(arr) is pv.pyvista_ndarray


@pytest.mark.parametrize('method', ['values', 'items'])
def test_values_items_look_up_arrays_by_index(monkeypatch, method):
    mesh = pv.PolyData()
    for i in range(5):
        mesh.field_data[f'arr{i}'] = [i]
    dsa = mesh.field_data
    expected = [(f'arr{i}', [i]) for i in range(5)]
    keys = []
    get_array = pv.DataSetAttributes.get_array

    def spy(self, key):
        """Record the key before delegating."""
        keys.append(key)
        return get_array(self, key)

    monkeypatch.setattr(pv.DataSetAttributes, 'get_array', spy)
    result = getattr(dsa, method)()
    assert keys == list(range(5))
    if method == 'values':
        result = list(zip(dsa.keys(), result, strict=True))
    assert [(name, arr.tolist()) for name, arr in result] == expected


def test_value_should_exist(insert_arange_narray):
    dsa, sample_array = insert_arange_narray
    assert any(np.array_equal(sample_array, arr) for arr in dsa.values()), 'Array not in values.'


def test_active_scalars_setter(hexbeam_point_attributes):
    dsa = hexbeam_point_attributes
    assert dsa.active_scalars is None

    dsa.active_scalars_name = 'sample_point_scalars'
    assert dsa.active_scalars is not None
    assert dsa.GetScalars().GetName() == 'sample_point_scalars'


def test_active_scalars_setter_no_override(hexbeam):
    # Test that adding new array does not override
    assert hexbeam.active_scalars_name == 'sample_cell_scalars'
    hexbeam.cell_data['test'] = np.arange(0, hexbeam.n_cells, dtype=int)
    assert hexbeam.active_scalars_name == 'sample_cell_scalars'


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(arr=arrays(dtype='U', shape=10))
def test_preserve_field_data_after_extract_cells(hexbeam, arr):
    if not ''.join(arr).isascii():
        with pytest.raises(ValueError, match='non-ASCII'):
            hexbeam.field_data['foo'] = arr
        return

    # https://github.com/pyvista/pyvista/pull/934
    hexbeam.field_data['foo'] = arr
    extracted = hexbeam.extract_cells([0, 1, 2, 3])

    assert 'foo' in extracted.field_data


def test_assign_labels_to_points(hexbeam):
    hexbeam.point_data.clear()
    labels = [f'Label {i}' for i in range(hexbeam.n_points)]
    hexbeam['labels'] = labels
    assert (hexbeam['labels'] == labels).all()


def test_normals_get(plane):
    plane.clear_data()
    assert plane.point_data.active_normals is None

    plane_w_normals = plane.compute_normals()
    assert np.array_equal(plane_w_normals.point_data.active_normals, plane_w_normals.point_normals)

    plane.point_data.active_normals_name = None
    assert plane.point_data.active_normals_name is None


def test_normals_set():
    plane = pv.Plane(i_resolution=1, j_resolution=1)
    plane.clear_data()
    assert plane.active_normals is None
    new_normals = np.zeros((plane.n_points, 3))
    plane.point_data.active_normals = new_normals
    assert np.array_equal(plane.point_data.active_normals, new_normals)

    with pytest.raises(ValueError, match='must be a 2-dim'):
        plane.point_data.active_normals = [1]
    with pytest.raises(ValueError, match='must match number of points'):
        plane.point_data.active_normals = [[1, 1, 1], [0, 0, 0]]
    with pytest.raises(ValueError, match='Normals must have exactly 3 components'):
        plane.point_data.active_normals = [[1, 1], [0, 0], [0, 0], [0, 0]]


def test_normals_name(plane):
    plane.clear_data()
    assert plane.point_data.active_normals_name is None

    key = 'data'
    plane.point_data.set_array(plane.point_normals, key)
    plane.point_data.active_normals_name = key
    assert plane.point_data.active_normals_name == key


def test_normals_raise_field(plane):
    with pytest.raises(AttributeError):
        _ = plane.field_data.active_normals


def test_add_two_vectors():
    """Ensure we can add two vectors"""
    mesh = pv.Plane(i_resolution=1, j_resolution=1)
    mesh.point_data.set_array(range(4), 'my-scalars')
    mesh.point_data.set_array(range(5, 9), 'my-other-scalars')
    vectors0 = np.random.default_rng().random((4, 3))
    mesh.point_data.set_vectors(vectors0, 'vectors0')
    vectors1 = np.random.default_rng().random((4, 3))
    mesh.point_data.set_vectors(vectors1, 'vectors1')

    assert 'vectors0' in mesh.point_data
    assert 'vectors1' in mesh.point_data


def test_active_vectors_name_setter():
    mesh = pv.Plane(i_resolution=1, j_resolution=1)
    mesh.point_data.set_array(range(4), 'my-scalars')
    vectors0 = np.random.default_rng().random((4, 3))
    mesh.point_data.set_vectors(vectors0, 'vectors0')
    vectors1 = np.random.default_rng().random((4, 3))
    mesh.point_data.set_vectors(vectors1, 'vectors1')

    assert mesh.point_data.active_vectors_name == 'vectors1'
    mesh.point_data.active_vectors_name = 'vectors0'
    assert mesh.point_data.active_vectors_name == 'vectors0'

    with pytest.raises(KeyError, match='does not contain'):
        mesh.point_data.active_vectors_name = 'not a valid key'

    with pytest.raises(ValueError, match='needs 3 components'):
        mesh.point_data.active_vectors_name = 'my-scalars'


def test_active_vectors_eq():
    mesh = pv.Plane(i_resolution=1, j_resolution=1)
    vectors0 = np.random.default_rng().random((4, 3))
    mesh.point_data.set_vectors(vectors0, 'vectors0')
    vectors1 = np.random.default_rng().random((4, 3))
    mesh.point_data.set_vectors(vectors1, 'vectors1')

    other_mesh = mesh.copy(deep=True)
    assert mesh == other_mesh

    mesh.point_data.active_vectors_name = 'vectors0'
    assert mesh != other_mesh


def test_active_texture_coordinates_name(plane):
    plane.point_data['arr'] = plane.point_data.active_texture_coordinates
    plane.point_data.active_texture_coordinates_name = 'arr'

    with pytest.raises(AttributeError):
        plane.field_data.active_texture_coordinates_name = 'arr'


@pytest.mark.skip_windows("windows doesn't support np.complex256")
@pytest.mark.skip_mac('Test fails on Apple silicon (M1/M2)', processor='arm')
def test_complex_raises(plane):
    with pytest.raises(ValueError, match=r'Only numpy.complex64'):
        plane.point_data['data'] = np.empty(plane.n_points, dtype=np.complex256)


@pytest.mark.parametrize('dtype_str', ['complex64', 'complex128'])
def test_complex(plane, dtype_str):
    """Test if complex data can be properly represented in datasetattributes."""
    dtype = np.dtype(dtype_str)
    name = 'my_data'

    with pytest.raises(ValueError, match='Complex data must be single dimensional'):
        plane.point_data[name] = np.empty((plane.n_points, 2), dtype=dtype)

    real_type = np.float32 if dtype == np.complex64 else np.float64
    data = (
        np.random.default_rng().random((plane.n_points, 2)).astype(real_type).view(dtype).ravel()
    )
    plane.point_data[name] = data
    assert np.array_equal(plane.point_data[name], data)

    assert dtype_str in str(plane.point_data)

    # test setter
    plane.active_scalars_name = name

    # ensure that association is removed when changing datatype
    assert plane.point_data[name].dtype == dtype
    plane.point_data[name] = plane.point_data[name].real
    assert np.issubdtype(plane.point_data[name].dtype, real_type)


@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_complex_singleton(dtype):
    """Reading a singleton complex array returns an associated writable view."""
    mesh = pv.PolyData(np.zeros((1, 3)))
    mesh.point_data['values'] = np.array([1 + 2j], dtype=dtype)
    array = mesh.point_data['values']
    assert isinstance(array, pv.pyvista_ndarray)
    assert array.shape == ()
    assert array.dtype == dtype
    assert array.item() == 1 + 2j
    assert array.dataset.Get() is mesh
    array[...] = 3 + 4j
    assert mesh.point_data['values'].item() == 3 + 4j


@pytest.mark.parametrize('copy', [True, False])
def test_update(uniform, copy):
    new_mesh = pv.ImageData(dimensions=uniform.dimensions)

    # Test point data
    new_mesh.point_data.update(uniform.point_data, copy=copy)
    for array_name in uniform.point_data.keys():
        shares_memory = np.shares_memory(
            new_mesh.point_data[array_name], uniform.point_data[array_name]
        )
        if copy:
            assert not shares_memory
        else:
            assert shares_memory

    # Test cell data
    new_mesh.cell_data.update(uniform.cell_data, copy=copy)
    for array_name in uniform.cell_data.keys():
        shares_memory = np.shares_memory(
            new_mesh.cell_data[array_name], uniform.cell_data[array_name]
        )
        if copy:
            assert not shares_memory
        else:
            assert shares_memory


# -----------------------------------------------------------------------------
# Tabular export: to_pandas / to_arrow / __arrow_c_stream__
# -----------------------------------------------------------------------------


_NUMERIC_DTYPES = [
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.float32,
    np.float64,
]


def test_to_pandas_point_data_row_count(hexbeam):
    df = hexbeam.point_data.to_pandas()
    assert len(df) == hexbeam.n_points


def test_to_pandas_cell_data_row_count(hexbeam):
    df = hexbeam.cell_data.to_pandas()
    assert len(df) == hexbeam.n_cells


def test_to_pandas_column_order_matches_keys(hexbeam):
    hexbeam.clear_data()
    hexbeam.point_data['a'] = np.arange(hexbeam.n_points)
    hexbeam.point_data['b'] = np.arange(hexbeam.n_points) + 1
    hexbeam.point_data['c'] = np.arange(hexbeam.n_points) + 2
    df = hexbeam.point_data.to_pandas()
    assert list(df.columns) == ['a', 'b', 'c']


def test_to_pandas_scalar_values_equal(hexbeam):
    hexbeam.clear_data()
    expected = np.arange(hexbeam.n_points, dtype=np.int32)
    hexbeam.point_data['scalars'] = expected
    df = hexbeam.point_data.to_pandas()
    assert np.array_equal(df['scalars'].to_numpy(), expected)


def test_to_pandas_vector_expanded_columns(hexbeam):
    hexbeam.clear_data()
    hexbeam.point_data['vec'] = hexbeam.points.astype(np.float32)
    df = hexbeam.point_data.to_pandas()
    assert list(df.columns) == ['vec_0', 'vec_1', 'vec_2']
    for i in range(3):
        assert np.array_equal(df[f'vec_{i}'].to_numpy(), hexbeam.points[:, i].astype(np.float32))


def test_to_pandas_two_component_vector(hexbeam):
    hexbeam.clear_data()
    arr = np.column_stack([np.arange(hexbeam.n_points), np.arange(hexbeam.n_points) + 100]).astype(
        np.float64
    )
    hexbeam.point_data['pair'] = arr
    df = hexbeam.point_data.to_pandas()
    assert list(df.columns) == ['pair_0', 'pair_1']
    assert np.array_equal(df['pair_0'].to_numpy(), arr[:, 0])
    assert np.array_equal(df['pair_1'].to_numpy(), arr[:, 1])


def test_to_pandas_four_component_rgba_preserves_dtype(hexbeam):
    hexbeam.clear_data()
    rgba = np.arange(hexbeam.n_points * 4, dtype=np.uint8).reshape(hexbeam.n_points, 4)
    hexbeam.point_data['rgba'] = rgba
    df = hexbeam.point_data.to_pandas()
    assert list(df.columns) == ['rgba_0', 'rgba_1', 'rgba_2', 'rgba_3']
    for i in range(4):
        assert df[f'rgba_{i}'].dtype == np.uint8
        assert np.array_equal(df[f'rgba_{i}'].to_numpy(), rgba[:, i])


def test_to_pandas_tensor_flattens_to_nine_columns(hexbeam):
    hexbeam.clear_data()
    tensor = np.arange(hexbeam.n_points * 9, dtype=np.float64).reshape(hexbeam.n_points, 3, 3)
    hexbeam.point_data['tensor'] = tensor
    df = hexbeam.point_data.to_pandas()
    assert list(df.columns) == [f'tensor_{i}' for i in range(9)]
    stored = hexbeam.point_data['tensor']
    flat = np.asarray(stored).reshape(hexbeam.n_points, -1)
    for i in range(9):
        assert np.array_equal(df[f'tensor_{i}'].to_numpy(), flat[:, i])


@pytest.mark.parametrize('dtype', _NUMERIC_DTYPES)
def test_to_pandas_numeric_dtypes_preserved(hexbeam, dtype):
    hexbeam.clear_data()
    expected = np.arange(hexbeam.n_points, dtype=dtype)
    hexbeam.point_data['col'] = expected
    df = hexbeam.point_data.to_pandas()
    assert df['col'].dtype == dtype
    assert np.array_equal(df['col'].to_numpy(), expected)


def test_to_pandas_bool_preserved(hexbeam):
    hexbeam.clear_data()
    expected = np.arange(hexbeam.n_points) % 2 == 0
    hexbeam.point_data['flag'] = expected
    df = hexbeam.point_data.to_pandas()
    assert df['flag'].dtype == bool
    assert np.array_equal(df['flag'].to_numpy(), expected)


@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_to_pandas_complex_preserved_as_single_column(hexbeam, dtype):
    hexbeam.clear_data()
    expected = (np.arange(hexbeam.n_points) + 1j * np.arange(hexbeam.n_points)).astype(dtype)
    hexbeam.point_data['cplx'] = expected
    df = hexbeam.point_data.to_pandas()
    assert list(df.columns) == ['cplx']
    assert df['cplx'].dtype == dtype
    assert np.array_equal(df['cplx'].to_numpy(), expected)


def test_to_pandas_string_column(hexbeam):
    hexbeam.clear_data()
    expected = np.array(['a', 'b'] * ((hexbeam.n_points + 1) // 2))[: hexbeam.n_points]
    hexbeam.point_data['name'] = expected
    df = hexbeam.point_data.to_pandas()
    # pandas >= 3 stores string columns as a string dtype instead of object
    assert df['name'].dtype == object or isinstance(df['name'].dtype, pd.StringDtype)
    assert np.array_equal(df['name'].to_numpy(), expected)


def test_to_pandas_is_snapshot_not_view(hexbeam):
    hexbeam.clear_data()
    hexbeam.point_data['s'] = np.arange(hexbeam.n_points, dtype=np.float64)
    df = hexbeam.point_data.to_pandas()
    df.iloc[0, 0] = 999.0
    assert hexbeam.point_data['s'][0] != 999.0
    hexbeam.point_data['s'][0] = -7.0
    assert df.iloc[0, 0] == 999.0


def test_to_pandas_does_not_share_memory_with_vtk(hexbeam):
    """Pandas consolidates into blocks during construction, which copies."""
    hexbeam.clear_data()
    hexbeam.point_data['s'] = np.arange(hexbeam.n_points, dtype=np.float64)
    df = hexbeam.point_data.to_pandas()
    assert not np.shares_memory(hexbeam.point_data['s'], df['s'].to_numpy())


def test_to_arrow_scalar_column_is_zero_copy(hexbeam):
    """1D contiguous numeric columns wrap VTK memory zero-copy."""
    hexbeam.clear_data()
    hexbeam.point_data['s'] = np.arange(hexbeam.n_points, dtype=np.float64)
    table = hexbeam.point_data.to_arrow()
    assert np.shares_memory(
        hexbeam.point_data['s'],
        table.column('s').to_numpy(zero_copy_only=False),
    )


def test_to_arrow_multi_component_column_is_copied(hexbeam):
    """Expanded multi-component columns are strided slices; pyarrow copies."""
    hexbeam.clear_data()
    hexbeam.point_data['vec'] = hexbeam.points.astype(np.float64)
    table = hexbeam.point_data.to_arrow()
    assert not np.shares_memory(
        hexbeam.point_data['vec'],
        table.column('vec_0').to_numpy(zero_copy_only=False),
    )


def test_to_pandas_empty_point_data(hexbeam):
    hexbeam.clear_data()
    df = hexbeam.point_data.to_pandas()
    # With zero arrays we can't recover the row count from the dict of columns;
    # pandas builds a 0-row frame rather than one indexed over n_points.
    assert list(df.columns) == []
    assert len(df) == 0


def test_to_pandas_field_data_raises(hexbeam):
    with pytest.raises(ValueError, match=r'field data'):
        hexbeam.field_data.to_pandas()


def test_to_pandas_column_collision_raises(hexbeam):
    hexbeam.clear_data()
    hexbeam.point_data['vec'] = hexbeam.points.astype(np.float32)
    hexbeam.point_data['vec_0'] = np.arange(hexbeam.n_points, dtype=np.int64)
    with pytest.raises(ValueError, match=r"collision on 'vec_0'"):
        hexbeam.point_data.to_pandas()


@pytest.mark.parametrize('mesh_fixture', ['sphere', 'hexbeam', 'uniform', 'plane'])
def test_to_pandas_across_dataset_types(request, mesh_fixture):
    mesh = request.getfixturevalue(mesh_fixture)
    mesh.clear_data()
    mesh.point_data['scalar'] = np.arange(mesh.n_points, dtype=np.float64)
    mesh.point_data['vec'] = np.arange(mesh.n_points * 3, dtype=np.float64).reshape(
        mesh.n_points, 3
    )
    df = mesh.point_data.to_pandas()
    assert len(df) == mesh.n_points
    assert list(df.columns) == ['scalar', 'vec_0', 'vec_1', 'vec_2']


def test_to_arrow_returns_table(hexbeam):
    table = hexbeam.point_data.to_arrow()
    assert isinstance(table, pa.Table)
    assert table.num_rows == hexbeam.n_points


def test_to_arrow_schema_matches_expanded_keys(hexbeam):
    hexbeam.clear_data()
    hexbeam.point_data['s'] = np.arange(hexbeam.n_points, dtype=np.int32)
    hexbeam.point_data['v'] = hexbeam.points.astype(np.float32)
    table = hexbeam.point_data.to_arrow()
    assert table.schema.names == ['s', 'v_0', 'v_1', 'v_2']


@pytest.mark.parametrize('dtype', _NUMERIC_DTYPES)
def test_to_arrow_numeric_dtypes(hexbeam, dtype):
    hexbeam.clear_data()
    expected = np.arange(hexbeam.n_points, dtype=dtype)
    hexbeam.point_data['col'] = expected
    table = hexbeam.point_data.to_arrow()
    assert table.column('col').type == pa.from_numpy_dtype(dtype)
    assert np.array_equal(table.column('col').to_numpy(), expected)


def test_to_arrow_and_to_pandas_agree(hexbeam):
    hexbeam.clear_data()
    hexbeam.point_data['s'] = np.arange(hexbeam.n_points, dtype=np.int64)
    hexbeam.point_data['v'] = hexbeam.points.astype(np.float64)
    table = hexbeam.point_data.to_arrow()
    df_from_arrow = table.to_pandas()
    df_direct = hexbeam.point_data.to_pandas()
    pd.testing.assert_frame_equal(df_from_arrow, df_direct)


def test_to_arrow_field_data_raises(hexbeam):
    with pytest.raises(ValueError, match=r'field data'):
        hexbeam.field_data.to_arrow()


def test_arrow_c_stream_consumed_by_pyarrow(hexbeam):
    hexbeam.clear_data()
    hexbeam.point_data['s'] = np.arange(hexbeam.n_points, dtype=np.int64)
    hexbeam.point_data['v'] = hexbeam.points.astype(np.float32)

    table = pa.table(hexbeam.point_data)
    direct = hexbeam.point_data.to_arrow()
    assert table.schema.equals(direct.schema)
    assert table.equals(direct)


def test_arrow_c_stream_returns_pycapsule(hexbeam):
    hexbeam.clear_data()
    hexbeam.point_data['s'] = np.arange(hexbeam.n_points, dtype=np.int32)
    capsule = hexbeam.point_data.__arrow_c_stream__()
    assert type(capsule).__name__ == 'PyCapsule'


def test_arrow_c_stream_field_data_raises(hexbeam):
    with pytest.raises(ValueError, match=r'field data'):
        hexbeam.field_data.__arrow_c_stream__()


def test_arrow_c_stream_polars_round_trip(hexbeam):
    hexbeam.clear_data()
    hexbeam.point_data['s'] = np.arange(hexbeam.n_points, dtype=np.int64)
    hexbeam.point_data['v'] = hexbeam.points.astype(np.float64)
    pl_df = pl.from_arrow(pa.table(hexbeam.point_data))
    assert pl_df.shape == (hexbeam.n_points, 4)
    assert pl_df.columns == ['s', 'v_0', 'v_1', 'v_2']


def test_iter_flat_columns_raises_on_mismatched_leading_dim(hexbeam, mocker):
    """Defensive guard: if an array's leading dim disagrees with ``valid_array_len``."""
    hexbeam.clear_data()
    hexbeam.point_data['ok'] = np.arange(hexbeam.n_points)

    rogue_items = [('rogue', np.arange(hexbeam.n_points + 5))]
    mocker.patch.object(type(hexbeam.point_data), 'items', return_value=rogue_items)
    with pytest.raises(ValueError, match=r"Array 'rogue' has leading dimension"):
        list(hexbeam.point_data._iter_flat_columns())


# -----------------------------------------------------------------------------
# DataSet-level thin wrappers around point_data / cell_data
# -----------------------------------------------------------------------------


def test_dataset_to_pandas_defaults_to_point(hexbeam):
    hexbeam.clear_data()
    hexbeam.point_data['p'] = np.arange(hexbeam.n_points, dtype=np.float64)
    hexbeam.cell_data['c'] = np.arange(hexbeam.n_cells, dtype=np.float64)
    df = hexbeam.to_pandas()
    assert list(df.columns) == ['p']
    assert len(df) == hexbeam.n_points


def test_dataset_to_pandas_cell_association(hexbeam):
    hexbeam.clear_data()
    hexbeam.point_data['p'] = np.arange(hexbeam.n_points, dtype=np.float64)
    hexbeam.cell_data['c'] = np.arange(hexbeam.n_cells, dtype=np.float64)
    df = hexbeam.to_pandas('cell')
    assert list(df.columns) == ['c']
    assert len(df) == hexbeam.n_cells


def test_dataset_to_pandas_invalid_association_raises(hexbeam):
    with pytest.raises(ValueError, match=r"association must resolve to 'point' or 'cell'"):
        hexbeam.to_pandas('field')


def test_dataset_to_pandas_bogus_association_raises(hexbeam):
    # parse_field_choice rejects unknown strings
    with pytest.raises(ValueError, match=r'not supported'):
        hexbeam.to_pandas('nonsense')  # type: ignore[arg-type]


def test_dataset_to_pandas_accepts_field_association_enum(hexbeam):
    hexbeam.clear_data()
    hexbeam.point_data['p'] = np.arange(hexbeam.n_points, dtype=np.float64)
    hexbeam.cell_data['c'] = np.arange(hexbeam.n_cells, dtype=np.float64)
    df_point = hexbeam.to_pandas(pv.FieldAssociation.POINT)
    df_cell = hexbeam.to_pandas(pv.FieldAssociation.CELL)
    assert list(df_point.columns) == ['p']
    assert list(df_cell.columns) == ['c']


def test_dataset_to_arrow_accepts_field_association_enum(hexbeam):
    hexbeam.clear_data()
    hexbeam.cell_data['s'] = np.arange(hexbeam.n_cells, dtype=np.int32)
    table = hexbeam.to_arrow(pv.FieldAssociation.CELL)
    assert table.num_rows == hexbeam.n_cells


def test_dataset_attributes_for_association_rejects_row(hexbeam):
    with pytest.raises(ValueError, match=r"association must resolve to 'point' or 'cell'"):
        hexbeam._attributes_for_association(pv.FieldAssociation.ROW)


def test_dataset_to_arrow_defaults_to_point(hexbeam):
    hexbeam.clear_data()
    hexbeam.point_data['s'] = np.arange(hexbeam.n_points, dtype=np.int32)
    table = hexbeam.to_arrow()
    assert table.num_rows == hexbeam.n_points
    assert table.schema.names == ['s']


def test_dataset_to_arrow_cell_association(hexbeam):
    hexbeam.clear_data()
    hexbeam.cell_data['s'] = np.arange(hexbeam.n_cells, dtype=np.int32)
    table = hexbeam.to_arrow('cell')
    assert table.num_rows == hexbeam.n_cells


def test_dataset_arrow_c_stream_uses_point_data(hexbeam):
    hexbeam.clear_data()
    hexbeam.point_data['s'] = np.arange(hexbeam.n_points, dtype=np.int64)
    table = pa.table(hexbeam)
    assert table.num_rows == hexbeam.n_points
    assert table.schema.names == ['s']


def test_dataset_arrow_c_stream_returns_pycapsule(hexbeam):
    hexbeam.clear_data()
    hexbeam.point_data['s'] = np.arange(hexbeam.n_points, dtype=np.int32)
    capsule = hexbeam.__arrow_c_stream__()
    assert type(capsule).__name__ == 'PyCapsule'


def test_dataset_to_arrow_invalid_association_raises(hexbeam):
    with pytest.raises(ValueError, match=r"association must resolve to 'point' or 'cell'"):
        hexbeam.to_arrow('field')


@pytest.mark.parametrize('mesh_fixture', ['sphere', 'hexbeam', 'uniform', 'plane'])
def test_dataset_to_pandas_across_dataset_types(request, mesh_fixture):
    mesh = request.getfixturevalue(mesh_fixture)
    mesh.clear_data()
    mesh.point_data['s'] = np.arange(mesh.n_points, dtype=np.float64)
    mesh.cell_data['c'] = np.arange(mesh.n_cells, dtype=np.float64)
    assert len(mesh.to_pandas()) == mesh.n_points
    assert len(mesh.to_pandas('cell')) == mesh.n_cells


def test_dataset_to_pandas_cell_multi_component(hexbeam):
    hexbeam.clear_data()
    hexbeam.cell_data['vec'] = np.arange(hexbeam.n_cells * 3, dtype=np.float64).reshape(
        hexbeam.n_cells, 3
    )
    df = hexbeam.to_pandas('cell')
    assert list(df.columns) == ['vec_0', 'vec_1', 'vec_2']
    assert len(df) == hexbeam.n_cells


def test_dataset_to_arrow_schema_names_cell(hexbeam):
    hexbeam.clear_data()
    hexbeam.cell_data['s'] = np.arange(hexbeam.n_cells, dtype=np.int32)
    hexbeam.cell_data['v'] = np.arange(hexbeam.n_cells * 3, dtype=np.float32).reshape(
        hexbeam.n_cells, 3
    )
    table = hexbeam.to_arrow('cell')
    assert table.schema.names == ['s', 'v_0', 'v_1', 'v_2']


@pytest.mark.needs_vtk_version(9, 7)
def test_to_pandas_matches_vtk_native(hexbeam):
    """PyVista's ``to_pandas`` lines up with VTK's native ``to_pandas``.

    VTK 9.7 added ``to_pandas`` on ``vtkFieldDataBase`` using the same
    ``{name}_{i}`` expansion for multi-component arrays. We don't delegate
    to keep our error contract independent of VTK, but for the main happy
    path the two should agree column-for-column and value-for-value.
    """
    hexbeam.clear_data()
    hexbeam.point_data['pressure'] = np.arange(hexbeam.n_points, dtype=np.float64)
    hexbeam.point_data['velocity'] = np.arange(hexbeam.n_points * 3, dtype=np.float64).reshape(
        hexbeam.n_points, 3
    )

    pv_df = hexbeam.point_data.to_pandas()
    vtk_df = hexbeam.point_data.VTKObject.to_pandas()

    pd.testing.assert_frame_equal(pv_df, vtk_df, check_dtype=False)


@pytest.mark.parametrize('dtype', [np.bool_, np.complex64, np.complex128])
def test_dtype_preserved_when_reassigning_existing_array(dtype):
    values = np.array([1, 0, 1], dtype=dtype)
    source = pv.PolyData(np.zeros((3, 3)))
    source.point_data['data'] = values
    target = pv.PolyData(np.zeros((3, 3)))

    source.point_data['new_name'] = source.point_data['data']
    target.point_data['data'] = source.point_data['data']

    for array in (source.point_data['new_name'], target.point_data['data']):
        assert array.dtype == values.dtype
        assert np.array_equal(array, values)


@pytest.mark.parametrize('dtype', [np.bool_, np.complex64, np.complex128])
@pytest.mark.parametrize('new_name', ['data', 'renamed'])
def test_dtype_preserved_by_rename_array(dtype, new_name):
    values = np.array([1, 0, 1], dtype=dtype)
    mesh = pv.PolyData(np.zeros((3, 3)))
    mesh.point_data['data'] = values

    mesh.rename_array('data', new_name)

    assert mesh.point_data[new_name].dtype == values.dtype
    assert np.array_equal(mesh.point_data[new_name], values)


def test_removing_array_from_shallow_copy_keeps_complex_type_of_original():
    mesh = pv.PolyData(np.zeros((3, 3)))
    mesh.point_data['data'] = np.array([1j, 2, 3])
    shallow = mesh.copy(deep=False)

    shallow.point_data['data'] = shallow.point_data['data']
    shallow.clear_data()

    assert mesh.point_data['data'].dtype == np.complex128


@pytest.mark.parametrize('attribute', ['cell_data', 'field_data'])
def test_dtype_preserved_for_cell_and_field_data(attribute):
    mesh = pv.PolyData(np.zeros((3, 3)), faces=[3, 0, 1, 2, 3, 0, 1, 2])
    getattr(mesh, attribute)['flags'] = np.array([True, False])
    getattr(mesh, attribute)['signal'] = np.array([1 + 2j, 3j])

    mesh.rename_array('flags', 'new_flags')
    mesh.rename_array('signal', 'new_signal')

    assert getattr(mesh, attribute)['new_flags'].dtype == np.bool_
    assert getattr(mesh, attribute)['new_signal'].dtype == np.complex128


def test_complex_view_of_scalar_array_is_not_tagged_complex():
    mesh = pv.PolyData(np.zeros((4, 3)))
    mesh.point_data['floats'] = np.arange(4.0)

    mesh.point_data['view'] = mesh.point_data['floats'].view(np.complex64)[:4]

    assert mesh.point_data['view'].dtype.kind == 'f'


def test_reusing_plain_array_over_bool_or_complex_name_uses_new_dtype():
    mesh = pv.PolyData(np.zeros((4, 3)))
    mesh.point_data['flag'] = np.array([True, False, True, False])
    mesh.point_data['ids'] = np.array([0, 5, 7, 9], dtype=np.uint8)
    mesh.point_data['flag'] = mesh.point_data['ids']
    assert mesh.point_data['flag'].dtype == np.uint8
    assert np.array_equal(mesh.point_data['flag'], [0, 5, 7, 9])

    mesh = pv.PolyData(np.zeros((4, 3)))
    mesh.point_data['z'] = np.arange(4) + 1j
    mesh.point_data['x'] = np.arange(4.0)
    mesh.point_data['z'] = mesh.point_data['x']
    assert mesh.point_data['z'].dtype == np.float64
    assert np.array_equal(mesh.point_data['z'], [0.0, 1.0, 2.0, 3.0])


def test_rename_plain_array_over_removed_complex_name_uses_new_dtype():
    mesh = pv.PolyData(np.zeros((4, 3)))
    mesh.point_data['a'] = np.arange(4) + 1j
    mesh.rename_array('a', 'b')
    mesh.point_data.remove('b')
    mesh.point_data['c'] = np.arange(8.0).reshape(4, 2)
    mesh.rename_array('c', 'b')
    assert mesh.point_data['b'].dtype == np.float64
    assert mesh.point_data['b'].shape == (4, 2)
