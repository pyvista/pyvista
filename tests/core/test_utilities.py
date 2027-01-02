"""Test pyvista core utilities."""

from __future__ import annotations

from collections.abc import Iterable
import html
from importlib.metadata import requires
from importlib.metadata import version
import importlib.util
import inspect
from io import StringIO
import itertools
import json
import operator
import os
from pathlib import Path
import pickle
import platform
import re
import shutil
import signal
import sys
from types import SimpleNamespace
from types import new_class
from typing import TYPE_CHECKING
from typing import Any
from typing import Generic
from typing import Literal
from typing import TypeVar
from typing import Union
from typing import get_args
from unittest.mock import MagicMock
from unittest.mock import patch
import warnings

from hypothesis import given
from hypothesis import strategies as st
import numpy as np
from packaging.requirements import Requirement
import pytest
from pytest_cases import parametrize
from pytest_cases import parametrize_with_cases
from scipy.spatial.transform import Rotation

import pyvista as pv
from pyvista import _version
from pyvista import _vtk
from pyvista import examples as ex
from pyvista._deprecate_positional_args import _MAX_POSITIONAL_ARGS
from pyvista._deprecate_positional_args import _deprecate_positional_args
from pyvista.core._vtk_utilities import _SUPPORTS_FIXED_SIZE_STORAGE
from pyvista.core._vtk_utilities import is_vtk_attribute
from pyvista.core.celltype import _CELL_TYPE_INFO
from pyvista.core.errors import PyVistaDeprecationWarning
from pyvista.core.filters import _update_alg
from pyvista.core.utilities import _file_formats
from pyvista.core.utilities import cells
from pyvista.core.utilities import features
from pyvista.core.utilities import fileio
from pyvista.core.utilities import fit_line_to_points
from pyvista.core.utilities import fit_plane_to_points
from pyvista.core.utilities import line_segments_from_points
from pyvista.core.utilities import misc
from pyvista.core.utilities import principal_axes
from pyvista.core.utilities import transformations
from pyvista.core.utilities import vector_poly_data
from pyvista.core.utilities.arrays import _SerializedDictArray
from pyvista.core.utilities.arrays import convert_array
from pyvista.core.utilities.arrays import convert_string_array
from pyvista.core.utilities.arrays import copy_vtk_array
from pyvista.core.utilities.arrays import get_array
from pyvista.core.utilities.arrays import get_array_association
from pyvista.core.utilities.arrays import has_duplicates
from pyvista.core.utilities.arrays import parse_field_choice
from pyvista.core.utilities.arrays import raise_has_duplicates
from pyvista.core.utilities.arrays import raise_not_matching
from pyvista.core.utilities.arrays import vtk_id_list_to_array
from pyvista.core.utilities.cell_quality import _CELL_QUALITY_INFO
from pyvista.core.utilities.cell_quality import CellQualityInfo
from pyvista.core.utilities.docs import fix_edit_link_button
from pyvista.core.utilities.docs import linkcode_resolve
from pyvista.core.utilities.docs import pv_html_page_context
from pyvista.core.utilities.features import create_grid
from pyvista.core.utilities.features import sample_function
from pyvista.core.utilities.fileio import _CompressionOptions
from pyvista.core.utilities.fileio import _declared_vtk_class
from pyvista.core.utilities.fileio import _map_extensions
from pyvista.core.utilities.fileio import get_ext
from pyvista.core.utilities.helpers import is_inside_bounds
from pyvista.core.utilities.misc import AnnotatedIntEnum
from pyvista.core.utilities.misc import _classproperty
from pyvista.core.utilities.misc import _NoNewAttrMixin
from pyvista.core.utilities.misc import assert_empty_kwargs
from pyvista.core.utilities.misc import check_valid_vector
from pyvista.core.utilities.misc import has_module
from pyvista.core.utilities.observers import Observer
from pyvista.core.utilities.observers import ProgressMonitor
from pyvista.core.utilities.state_manager import _StateManager
from pyvista.core.utilities.transform import Transform
from pyvista.core.utilities.writer import _DataFormatMixin
from pyvista.core.utilities.writer import _XMLWriter
from pyvista.plotting.prop3d import _orientation_as_rotation_matrix
from pyvista.plotting.widgets import _parse_interaction_event
from tests.conftest import NUMPY_VERSION_INFO
from tests.vtk_backend_divergence import NO_SNAKE_CASE

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

IS_ARM_MAC = platform.system() == 'Darwin' and platform.machine() == 'arm64'
HAS_RUNTIME_SMP_BACKEND_SELECTION = hasattr(_vtk, 'vtkSMPTools') and hasattr(
    _vtk.vtkSMPTools, 'SetBackend'
)


@pytest.fixture
def reset_smp_tools():
    """Restore VTK's SMP backend state after a test that mutates it."""
    if not HAS_RUNTIME_SMP_BACKEND_SELECTION:
        yield
        return
    original_backend = _vtk.vtkSMPTools.GetBackend()
    original_threads = _vtk.vtkSMPTools.GetEstimatedNumberOfThreads()
    yield
    _vtk.vtkSMPTools.SetBackend(original_backend)
    _vtk.vtkSMPTools.Initialize(original_threads)


@pytest.fixture
def transform():
    return Transform()


def test_sample_function_raises(monkeypatch: pytest.MonkeyPatch):
    with monkeypatch.context() as m:
        # Scope the fake to this module: a global os.name breaks pathlib.Path
        m.setattr(features, 'os', SimpleNamespace(name='nt'))
        with pytest.raises(
            ValueError,
            match='This function on Windows only supports int32 or smaller',
        ):
            sample_function(_vtk.vtkPlane(), output_type=np.int64)

        with pytest.raises(
            ValueError,
            match='This function on Windows only supports int32 or smaller',
        ):
            sample_function(_vtk.vtkPlane(), output_type=np.uint64)

        with pytest.raises(
            ValueError,
            match='Invalid output_type 1',
        ):
            sample_function(_vtk.vtkPlane(), output_type=1)


def test_progress_monitor_raises(mocker: MockerFixture):
    from pyvista.core.utilities import observers

    m = mocker.patch.object(observers, 'importlib')
    m.util.find_spec.return_value = False

    with pytest.raises(
        ImportError,
        match=r'Please install `tqdm` to monitor algorithms.',
    ):
        ProgressMonitor('algo')


def test_create_grid_raises():
    with pytest.raises(NotImplementedError, match=r'Please specify dimensions.'):
        create_grid(pv.Sphere(), dimensions=None)
    with pytest.raises(ValueError, match='dimensions must have integer-like values'):
        create_grid(pv.Sphere(), dimensions=(2.5, 3, 3))


def test_parse_field_choice_raises():
    with pytest.raises(ValueError, match=re.escape('Data field (foo) not supported.')):
        parse_field_choice('foo')

    with pytest.raises(TypeError, match=re.escape('Data field (1) not supported.')):
        parse_field_choice(1)


def test_convert_array_raises():
    with pytest.raises(TypeError, match=re.escape("Invalid input array type (<class 'int'>).")):
        convert_array(1)


def test_get_array_raises():
    with pytest.raises(
        KeyError, match=re.escape("'Data array (foo) not present in this dataset.'")
    ):
        get_array(_vtk.vtkTable(), 'foo', err=True)

    with pytest.raises(
        KeyError, match=re.escape("'Data array (foo) not present in this dataset.'")
    ):
        get_array_association(_vtk.vtkTable(), 'foo', err=True)


def test_raise_not_matching_raises():
    with pytest.raises(
        ValueError,
        match=re.escape('Number of scalars (1) must match number of rows (0).'),
    ):
        raise_not_matching(scalars=np.array([0.0]), dataset=pv.Table())


@pytest.mark.parametrize(
    ('shape', 'association'),
    [
        ((2, 3, 4), 'points'),
        ((1, 2, 3), 'cells'),
    ],
)
def test_raise_not_matching_suggests_flattening(shape, association):
    grid = pv.ImageData(dimensions=(2, 3, 4))
    scalars = np.zeros(shape)

    with pytest.raises(ValueError, match='Number of scalars') as exc_info:
        grid['scalars'] = scalars

    message = str(exc_info.value)
    assert f'shape {shape}' in message
    assert f'matches the number of {association}' in message
    assert "scalars.ravel(order='F')" in message


def test_vtk_version_info():
    ver = _vtk.vtkVersion()
    assert ver.GetVTKMajorVersion() == pv.vtk_version_info.major
    assert ver.GetVTKMinorVersion() == pv.vtk_version_info.minor
    assert ver.GetVTKBuildVersion() == pv.vtk_version_info.micro
    ver_tup = (
        ver.GetVTKMajorVersion(),
        ver.GetVTKMinorVersion(),
        ver.GetVTKBuildVersion(),
    )
    assert str(ver_tup) == str(pv.vtk_version_info)
    assert ver_tup == pv.vtk_version_info
    assert pv.vtk_version_info >= pv._MIN_SUPPORTED_VTK_VERSION


@pytest.mark.parametrize('operation', [operator.le, operator.lt, operator.gt, operator.ge])
def test_vtk_version_info_raises(operation):
    version_str = '.'.join(map(str, pv._MIN_SUPPORTED_VTK_VERSION))
    match = f'Comparing against unsupported VTK version 1.2.3. Minimum supported is {version_str}'
    with pytest.raises(pv.VTKVersionError, match=match):
        operation(pv.vtk_version_info, (1, 2, 3))


@pytest.mark.skipif(
    sys.version_info < (3, 11) or sys.platform == 'darwin',
    reason='Requires Python 3.11+, path issues on macOS',
)
def test_min_supported_vtk_version_matches_pyproject():
    import tomllib

    def get_min_vtk_version_from_pyproject():
        # locate pyproject.toml relative to package
        root = Path(
            os.environ.get('TOX_ROOT', Path(pv.__file__).parents[1])
        )  # to make the test work when pyvista is installed via tox
        pyproject_path = root / 'pyproject.toml'

        with pyproject_path.open('rb') as f:
            pyproject_data = tomllib.load(f)

        # dependencies live under [project]
        dependencies = pyproject_data.get('project', {}).get('dependencies', [])

        # find the first vtk>= spec and strip env markers after `;`
        min_vtk = next(
            dep.split(';', 1)[0].strip().split('>=', 1)[1]
            for dep in dependencies
            if 'vtk>=' in dep.split(';', 1)[0]
        )
        assert isinstance(min_vtk, str)
        assert len(min_vtk) > 0
        return tuple(map(int, min_vtk.split('.')))

    from_pyproject = get_min_vtk_version_from_pyproject()
    from_code = pv._MIN_SUPPORTED_VTK_VERSION
    msg = (
        f"Min VTK version specified in 'pyproject.toml' should match the "
        f'min version specified in {_vtk.__name__!r}'
    )
    assert from_pyproject == from_code, msg


def test_createvectorpolydata_error():
    orig = np.random.default_rng().random((3, 1))
    with pytest.raises(ValueError, match='orig array must be 3D'):
        vector_poly_data(orig, [0, 1, 2])

    vec = np.random.default_rng().random((3, 1))
    with pytest.raises(ValueError, match='vec array must be 3D'):
        vector_poly_data([0, 1, 2], vec)


def test_createvectorpolydata_1d():
    orig = np.random.default_rng().random(3)
    vec = np.random.default_rng().random(3)
    vdata = vector_poly_data(orig, vec)
    assert np.any(vdata.points)
    assert np.any(vdata.point_data['vectors'])


def test_createvectorpolydata():
    orig = np.random.default_rng().random((100, 3))
    vec = np.random.default_rng().random((100, 3))
    vdata = vector_poly_data(orig, vec)
    assert np.any(vdata.points)
    assert np.any(vdata.point_data['vectors'])


@pytest.mark.parametrize(
    ('path', 'target_ext'),
    [
        ('/data/mesh.stl', '.stl'),
        ('/data/image.nii.gz', '.nii.gz'),
        ('/data/other.gz', '.gz'),
        ('/data/can.e.4.0', '.e.4.0'),
        ('/data/can.n.16.15', '.n.16.15'),
    ],
)
def test_get_ext(path, target_ext):
    ext = get_ext(path)
    assert ext == target_ext


@pytest.mark.parametrize('use_pathlib', [True, False])
def test_read(tmpdir, use_pathlib):
    fnames = (
        ex.antfile,
        ex.planefile,
        ex.hexbeamfile,
        ex.spherefile,
        ex.uniformfile,
        ex.rectfile,
    )
    if use_pathlib:
        fnames = [Path(fname) for fname in fnames]
    types = (
        pv.PolyData,
        pv.PolyData,
        pv.UnstructuredGrid,
        pv.PolyData,
        pv.ImageData,
        pv.RectilinearGrid,
    )
    for i, filename in enumerate(fnames):
        obj = fileio.read(filename)
        assert isinstance(obj, types[i])
    # this is also tested for each mesh types init from file tests
    filename = str(tmpdir.mkdir('tmpdir').join('tmp.npy'))
    arr = np.random.default_rng().random((10, 10))
    np.save(filename, arr)
    with pytest.raises(IOError):  # noqa: PT011
        _ = pv.read(filename)
    # read non existing file
    with pytest.raises(IOError):  # noqa: PT011
        _ = pv.read('this_file_totally_does_not_exist.vtk')
    # Now test reading lists of files as multi blocks
    multi = pv.read(fnames)
    assert isinstance(multi, pv.MultiBlock)
    assert multi.n_blocks == len(fnames)
    nested = [ex.planefile, [ex.hexbeamfile, ex.uniformfile]]

    multi = pv.read(nested)
    assert isinstance(multi, pv.MultiBlock)
    assert multi.n_blocks == 2
    assert isinstance(multi[1], pv.MultiBlock)
    assert multi[1].n_blocks == 2


def test_read_force_ext(tmpdir):
    fnames = (
        ex.antfile,
        ex.planefile,
        ex.hexbeamfile,
        ex.spherefile,
        ex.uniformfile,
        ex.rectfile,
    )
    types = (
        pv.PolyData,
        pv.PolyData,
        pv.UnstructuredGrid,
        pv.PolyData,
        pv.ImageData,
        pv.RectilinearGrid,
    )

    dummy_extension = '.dummy'
    for fname, type_ in zip(fnames, types, strict=True):
        path = Path(fname)
        root = str(path.parent / path.stem)
        original_ext = path.suffix
        _, name = os.path.split(root)
        new_fname = tmpdir / name + '.' + dummy_extension
        shutil.copy(fname, new_fname)
        data = fileio.read(new_fname, force_ext=original_ext)
        assert isinstance(data, type_)


@patch('pyvista.BaseReader.read')
@patch('pyvista.BaseReader.reader')
@patch('pyvista.BaseReader.show_progress')
def test_read_progress_bar(mock_show_progress, mock_reader, mock_read):  # noqa: ARG001
    """Test passing attrs in read."""
    pv.read(ex.antfile, progress_bar=True)
    mock_show_progress.assert_called_once()


def test_read_reader_kwargs():
    file = ex.download_openfoam_tubes(load=False)

    no_kwargs = pv.read(file)
    with_kwargs = pv.read(file, skip_zero_time=True)

    # Meshes should be different due to zero time skip
    assert no_kwargs != with_kwargs

    match = (
        '`POpenFOAMReader.enable_patch_array` is a method, but using kwargs with `pyvista.read` is'
        ' only\nsupported for attributes. Use `pyvista.get_reader` instead to call reader methods.'
    )
    with pytest.raises(TypeError, match=match):
        pv.read(file, enable_patch_array=True)


@pytest.mark.expect_vtk_output(
    'Cannot find StructuredGrid element in file.',
    'Error parsing XML in stream',
    'Error parsing input file.',
    'Algorithm vtkXMLStructuredGridReader',
    'Algorithm vtkXMLMultiBlockDataReader',
    reason='a .vtu file read as .vts fails in the reader, which is how PyVista detects it',
)
def test_read_force_ext_wrong_extension(tmpdir):
    # try to read a .vtu file as .vts
    # vtkXMLStructuredGridReader throws a VTK error about the validity of the XML file
    # the returned dataset is empty
    fname = tmpdir / 'airplane.vtu'
    ex.load_airplane().cast_to_unstructured_grid().save(fname)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        data = fileio.read(fname, force_ext='.vts')
    assert data.n_points == 0

    # try to read a .ply file as .vtm
    # the file is not XML at all, and VTK only reports the parse failure from 9.7 on
    fname = ex.planefile
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if pv.vtk_version_info >= (9, 7):
            with pytest.raises(pv.VTKExecutionError, match='Error parsing XML'):
                fileio.read(fname, force_ext='.vtm')
        else:
            assert len(fileio.read(fname, force_ext='.vtm')) == 0

    fname = ex.planefile
    with pytest.raises(IOError):  # noqa: PT011
        fileio.read(fname, force_ext='.not_supported')


def test_read_unsupported_extension_without_meshio(tmp_path, monkeypatch):
    # Simulate meshio being unavailable so the fallback import fails.
    monkeypatch.setitem(sys.modules, 'meshio', None)
    monkeypatch.setitem(sys.modules, 'meshio._exceptions', None)
    fname = tmp_path / 'dummy.nonexistent_ext_xyz'
    fname.write_bytes(b'not a real mesh file')
    with pytest.raises(OSError, match='not able to be automatically read'):
        fileio.read(fname)


def test_get_array_cell(hexbeam):
    carr = np.random.default_rng().random(hexbeam.n_cells)
    hexbeam.cell_data.set_array(carr, 'test_data')

    data = get_array(hexbeam, 'test_data', preference='cell')
    assert np.allclose(carr, data)


def test_get_array_point(hexbeam):
    parr = np.random.default_rng().random(hexbeam.n_points)
    hexbeam.point_data.set_array(parr, 'test_data')

    data = get_array(hexbeam, 'test_data', preference='point')
    assert np.allclose(parr, data)

    oarr = np.random.default_rng().random(hexbeam.n_points)
    hexbeam.point_data.set_array(oarr, 'other')

    data = get_array(hexbeam, 'other')
    assert np.allclose(oarr, data)


def test_get_array_field(hexbeam):
    hexbeam.clear_data()
    # no preference
    farr = np.random.default_rng().random(hexbeam.n_points * hexbeam.n_cells)
    hexbeam.field_data.set_array(farr, 'data')
    data = get_array(hexbeam, 'data')
    assert np.allclose(farr, data)

    # preference and multiple data
    hexbeam.point_data.set_array(np.random.default_rng().random(hexbeam.n_points), 'data')

    data = get_array(hexbeam, 'data', preference='field')
    assert np.allclose(farr, data)


def test_get_array_error(hexbeam):
    parr = np.random.default_rng().random(hexbeam.n_points)
    hexbeam.point_data.set_array(parr, 'test_data')

    # invalid inputs
    with pytest.raises(TypeError):
        get_array(hexbeam, 'test_data', preference={'invalid'})
    with pytest.raises(ValueError):  # noqa: PT011
        get_array(hexbeam, 'test_data', preference='invalid')
    with pytest.raises(ValueError, match='`preference` must be'):
        get_array(hexbeam, 'test_data', preference='row')


def test_get_array_none(hexbeam):
    arr = get_array(hexbeam, 'foo')
    assert arr is None


def test_get_array_vtk(hexbeam):
    # test raw VTK input
    grid_vtk = _vtk.vtkUnstructuredGrid()
    grid_vtk.DeepCopy(hexbeam)
    arr = get_array(grid_vtk, 'sample_point_scalars')
    assert arr is not None
    assert np.array_equal(arr, hexbeam['sample_point_scalars'])
    assert get_array(grid_vtk, 'foo') is None


def test_is_inside_bounds():
    data = ex.load_uniform()
    bnds = data.bounds
    assert is_inside_bounds((0.5, 0.5, 0.5), bnds)
    assert not is_inside_bounds((12, 5, 5), bnds)
    assert not is_inside_bounds((5, 12, 5), bnds)
    assert not is_inside_bounds((5, 5, 12), bnds)
    assert not is_inside_bounds((12, 12, 12), bnds)


def test_is_inside_bounds_raises():
    with pytest.raises(ValueError, match='Bounds mismatch point dimensionality'):
        is_inside_bounds(point=np.array([0]), bounds=(0,))

    with pytest.raises(ValueError, match='Bounds mismatch point dimensionality'):
        is_inside_bounds(point=np.array([0]), bounds=(0, 1, 3, 4, 5))

    with pytest.raises(
        TypeError, match=re.escape("Unknown input data type (<class 'NoneType'>).")
    ):
        is_inside_bounds(point=None, bounds=(0,))


def test_report_gpu_errors(monkeypatch):
    def fail(*_):
        msg = 'no GPU'
        raise RuntimeError(msg)

    monkeypatch.setattr('pyvista.report.GPUInfo.get_info', fail)
    monkeypatch.setattr('pyvista.report._get_render_window_class', fail)
    report = repr(pv.Report(gpu=True))
    assert 'GPU Details : error' in report
    assert 'Render Window : error' in report


def test_report():
    report = pv.Report(gpu=True)
    assert report is not None
    assert 'GPU Details : None' not in report.__repr__()
    assert re.search(r'Render Window : (vtk\w+RenderWindow|error)', report.__repr__())
    assert 'vtkRenderWindow' not in report.__repr__()  # must not be abstract
    report = pv.Report(gpu=False)
    assert report is not None
    assert 'GPU Details : None' in report.__repr__()
    assert 'Render Window : None' in report.__repr__()
    assert 'User Data Path' not in report.__repr__()


_RENDER_CMD = """
print('OpenGL vendor string:  Acme')
print('OpenGL renderer string:  Acme GPU')
print('OpenGL version string:  1.2.3')
print('vtkRenderWindow class name:  vtkAcmeRenderWindow')
"""
_MATH_TEXT_CMD = "\nprint('True', flush=True)\n"
_CRASH_CMD = "\nimport os; print('partial', flush=True); os._exit(1)\n"
_UNDECODABLE_CMD = "\nimport sys; sys.stdout.buffer.write(b'\\xff')\n"
_CRASH_AT_EXIT_CMD = '\nimport atexit, os; atexit.register(os._exit, 1)\n'
_PRINT_AT_EXIT_CMD = "\nimport atexit; atexit.register(print, 'late output')\n"


@pytest.fixture
def spy_report_run(monkeypatch, mocker):
    """Clear the cached report info and spy on the report's subprocess calls."""
    monkeypatch.setattr('pyvista.report._Cache.render_window_info', '')
    monkeypatch.setattr('pyvista.report._Cache.math_text_support', None)
    return mocker.spy(pv.report, '_run')


@pytest.mark.parametrize(
    ('render_cmd', 'math_text_cmd', 'gpu', 'math_text', 'n_processes'),
    [
        (_RENDER_CMD, _MATH_TEXT_CMD, 'GPU Vendor : Acme', True, 1),
        (_RENDER_CMD, "\nprint('False')\n", 'GPU Vendor : Acme', False, 1),
        (_RENDER_CMD, _CRASH_CMD, 'GPU Vendor : Acme', False, 2),
        (_RENDER_CMD + _CRASH_AT_EXIT_CMD, _MATH_TEXT_CMD, 'GPU Vendor : Acme', True, 2),
        (_RENDER_CMD + _PRINT_AT_EXIT_CMD, _MATH_TEXT_CMD, 'GPU Vendor : Acme', True, 2),
        (_CRASH_CMD, _MATH_TEXT_CMD, 'GPU Details : error', True, 2),
        (_UNDECODABLE_CMD, _MATH_TEXT_CMD, 'GPU Details : error', True, 2),
    ],
    ids=[
        'both_succeed',
        'math_text_unsupported',
        'math_text_crashes',
        'render_crashes_at_exit',
        'render_prints_at_exit',
        'render_crashes',
        'render_undecodable',
    ],
)
def test_report_subprocesses(
    monkeypatch, spy_report_run, render_cmd, math_text_cmd, gpu, math_text, n_processes
):
    monkeypatch.setattr('pyvista.report._cmd_render_window_info', render_cmd)
    monkeypatch.setattr('pyvista.report._cmd_math_text', math_text_cmd)

    report = repr(pv.Report(gpu=True))
    assert gpu in report
    assert f'MathText Support : {math_text}' in report
    assert spy_report_run.call_count == n_processes


def test_report_retries_gpu_in_next_report(monkeypatch, spy_report_run):
    monkeypatch.setattr('pyvista.report._cmd_math_text', _MATH_TEXT_CMD)
    monkeypatch.setattr('pyvista.report._cmd_render_window_info', _CRASH_CMD)
    report = repr(pv.Report(gpu=True))
    assert 'GPU Details : error' in report
    assert 'Render Window : error' in report

    spy_report_run.reset_mock()
    assert 'GPU Details : error' in repr(pv.Report(gpu=True))
    spy_report_run.assert_called_once()

    monkeypatch.setattr('pyvista.report._cmd_render_window_info', _RENDER_CMD)
    report = repr(pv.Report(gpu=True))
    assert 'GPU Vendor : Acme' in report
    assert 'Render Window : vtkAcmeRenderWindow' in report


REPORT = str(pv.Report(gpu=False))


DEPENDENCIES = sorted({Requirement(requirement).name for requirement in requires('pyvista')})


@pytest.mark.parametrize('package', DEPENDENCIES)
def test_report_dependencies(package):
    if package == 'pyobjc-framework-Cocoa' and sys.platform != 'darwin':
        pytest.xfail('package only available on macOS')
    elif package == 'cvista' and importlib.util.find_spec('cvista') is None:
        # cvista is an alternative VTK backend, installed only in the dedicated
        # vtk_cvista CI env (see tox.ini). The report covers it there.
        pytest.skip('cvista (alternative VTK backend) is not installed in this environment')
    assert package in REPORT, f'Package {package!r} should be defined in Report.__init__'


def test_report_downloads():
    report = pv.Report(downloads=True)
    repr_ = repr(report)
    assert f'User Data Path : {pv.examples.downloads.USER_DATA_PATH}' in repr_
    assert f'Data Source : {pv.examples.downloads.SOURCE}' in repr_
    assert 'VTK Data Source' not in repr_
    assert f'File Cache : {pv.examples.downloads._FILE_CACHE}' in repr_


def test_report_env_vars(monkeypatch):
    monkeypatch.setenv('PYVISTA_FOO', 'bar')
    monkeypatch.setenv('NOTPYVISTA_VAR', 'baz')
    assert 'PYVISTA_FOO' not in repr(pv.Report(gpu=False))
    repr_ = repr(pv.Report(gpu=False, env_vars=True))
    assert 'PYVISTA_FOO : bar' in repr_
    assert 'NOTPYVISTA_VAR' not in repr_


@pytest.mark.parametrize('mkl_info', [None, 'Intel(R) oneMKL <2025>'])
def test_report_repr_html_mkl(monkeypatch, mkl_info):
    monkeypatch.setattr(pv.Report, 'mkl_info', mkl_info)
    html_ = pv.Report(gpu=False)._repr_html_()
    assert ('>MKL<' in html_) is (mkl_info is not None)
    if mkl_info:
        assert html.escape(mkl_info) in html_


def test_report_repr_html(monkeypatch):
    monkeypatch.setenv('PYVISTA_FOO', '<b>')
    monkeypatch.setattr(pv.Report, 'date', 'Tue Oct 27 18:46:23 2026 UTC')
    report = pv.Report(gpu=False, env_vars=True, additional=['not_a_real_package'])
    html_ = report._repr_html_()
    assert html.escape(str(report)) in html_
    assert "<span class='pv-kv-key'>numpy</span>" in html_
    assert f"<span class='pv-kv-value'>{version('numpy')}</span>" in html_
    assert "<span class='pv-kv-value pv-kv-muted'>Module not found</span>" in html_
    assert "<span class='pv-kv-value'>&lt;b&gt;</span>" in html_
    assert "class='pv-copy-btn'" in html_
    assert 'id="pv-rp-g1"' in html_
    assert '<table' not in html_


@pytest.mark.parametrize('ncol', [1, 5])
def test_report_repr_html_ncol(ncol):
    html_ = pv.Report(gpu=False, ncol=ncol)._repr_html_()
    width = f'calc((100% - {ncol - 1} * 16px) / {ncol})'
    assert html_.count(f'minmax(max(16em, {width}), 1fr)') == 2


def test_gpu_info_repr_html(monkeypatch):
    monkeypatch.setattr('pyvista.report.GPUInfo.get_info', lambda _: [('GPU Vendor', 'Acme & Co')])
    html_ = pv.GPUInfo()._repr_html_()
    assert "<span class='pv-kv-key'>GPU Vendor</span>" in html_
    assert 'Acme &amp; Co' in html_
    assert '<table' not in html_


def test_line_segments_from_points():
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 1, 0]])
    poly = pv.line_segments_from_points(points)
    assert poly.n_cells == 2
    assert poly.n_points == 4
    cells = poly.lines
    assert np.allclose(cells[:3], [2, 0, 1])
    assert np.allclose(cells[3:], [2, 2, 3])
    if _SUPPORTS_FIXED_SIZE_STORAGE:
        assert poly.GetLines().IsStorageFixedSize()


@pytest.mark.parametrize('close', [False, True])
def test_lines_from_points(close):
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    poly = pv.lines_from_points(points, close=close)
    assert poly.n_cells == (3 if close else 2)
    assert poly.n_points == 3
    cells = poly.lines
    assert np.allclose(cells[:3], [2, 0, 1])
    assert np.allclose(cells[3:6], [2, 1, 2])
    if close:
        assert np.allclose(cells[6:], [2, 2, 0])
    if _SUPPORTS_FIXED_SIZE_STORAGE:
        assert poly.GetLines().IsStorageFixedSize()


def test_grid_from_sph_coords():
    x = np.arange(0.0, 360.0, 40.0)  # longitude
    y = np.arange(0.0, 181.0, 60.0)  # colatitude
    z = [1]  # elevation (radius)
    g = pv.grid_from_sph_coords(x, y, z)
    assert g.n_cells == 24
    assert g.n_points == 36
    assert np.allclose(
        g.bounds,
        [
            -0.8137976813493738,
            0.8660254037844387,
            -0.8528685319524434,
            0.8528685319524433,
            -1.0,
            1.0,
        ],
    )
    assert np.allclose(g.points[1], [0.8660254037844386, 0.0, 0.5])
    z = np.linspace(10, 30, 3)
    g = pv.grid_from_sph_coords(x, y, z)
    assert g.n_cells == 48
    assert g.n_points == 108
    assert np.allclose(g.points[0], [0.0, 0.0, 10.0])


def test_transform_vectors_sph_to_cart():
    lon = np.arange(0.0, 360.0, 40.0)  # longitude
    lat = np.arange(0.0, 181.0, 60.0)  # colatitude
    lev = [1]  # elevation (radius)
    u, v = np.meshgrid(lon, lat, indexing='ij')
    w = u**2 - v**2
    uu, vv, ww = pv.transform_vectors_sph_to_cart(theta=lon, phi=lat, r=lev, u=u, v=v, w=w)
    assert np.allclose(
        [uu[-1, -1], vv[-1, -1], ww[-1, -1]],
        [67.80403533828323, 360.8359915416445, -70000.0],
    )


def test_vtkmatrix_to_from_array():
    rng = np.random.default_rng()
    array3x3 = rng.integers(0, 10, size=(3, 3))
    matrix = pv.vtkmatrix_from_array(array3x3)
    assert isinstance(matrix, _vtk.vtkMatrix3x3)
    for i in range(3):
        for j in range(3):
            assert matrix.GetElement(i, j) == array3x3[i, j]

    array = pv.array_from_vtkmatrix(matrix)
    assert isinstance(array, np.ndarray)
    assert array.shape == (3, 3)
    for i in range(3):
        for j in range(3):
            assert array[i, j] == matrix.GetElement(i, j)

    array4x4 = rng.integers(0, 10, size=(4, 4))
    matrix = pv.vtkmatrix_from_array(array4x4)
    assert isinstance(matrix, _vtk.vtkMatrix4x4)
    for i in range(4):
        for j in range(4):
            assert matrix.GetElement(i, j) == array4x4[i, j]

    array = pv.array_from_vtkmatrix(matrix)
    assert isinstance(array, np.ndarray)
    assert array.shape == (4, 4)
    for i in range(4):
        for j in range(4):
            assert array[i, j] == matrix.GetElement(i, j)

    # invalid cases
    with pytest.raises(ValueError):  # noqa: PT011
        matrix = pv.vtkmatrix_from_array(np.arange(3 * 4).reshape(3, 4))
    invalid = _vtk.vtkTransform()
    with pytest.raises(TypeError):
        array = pv.array_from_vtkmatrix(invalid)


def test_assert_empty_kwargs():
    kwargs = {}
    assert assert_empty_kwargs(**kwargs)
    kwargs = {'foo': 6}
    with pytest.raises(TypeError):
        assert_empty_kwargs(**kwargs)
    kwargs = {'foo': 6, 'goo': 'bad'}
    with pytest.raises(TypeError):
        assert_empty_kwargs(**kwargs)


def test_assert_empty_kwargs_no_frame(mocker: MockerFixture):
    mocker.patch('inspect.currentframe', return_value=None)
    with pytest.raises(TypeError, match='for `function`'):
        assert_empty_kwargs(foo=6)


def test_convert_id_list():
    ids = np.array([4, 5, 8])
    id_list = _vtk.vtkIdList()
    id_list.SetNumberOfIds(len(ids))
    for i, v in enumerate(ids):
        id_list.SetId(i, v)
    converted = vtk_id_list_to_array(id_list)
    assert np.allclose(converted, ids)
    assert np.issubdtype(converted.dtype, np.integer)

    empty = vtk_id_list_to_array(_vtk.vtkIdList())
    assert empty.shape == (0,)
    assert np.issubdtype(empty.dtype, np.integer)


def test_vtkmatrix_from_array_like():
    values = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    matrix = pv.vtkmatrix_from_array(values)
    # Pin the row-major convention; a round trip alone would pass on a transposed matrix
    assert matrix.GetElement(0, 2) == 3
    assert matrix.GetElement(2, 0) == 7
    assert np.array_equal(pv.array_from_vtkmatrix(matrix), values)

    strided = np.asarray(values, dtype=np.float32)[::-1]
    matrix = pv.vtkmatrix_from_array(strided)
    assert np.array_equal(pv.array_from_vtkmatrix(matrix), strided)


def test_convert_array_strided():
    strided = np.arange(10.0)[::2]
    assert np.array_equal(convert_array(convert_array(strided)), strided)

    # Multi-component and non-contiguous, so the component count is read off a copy
    strided_2d = np.arange(12.0).reshape(3, 4)[:, ::2]
    assert not strided_2d.flags.c_contiguous
    roundtrip = convert_array(convert_array(strided_2d))
    assert roundtrip.shape == (3, 2)
    assert np.array_equal(roundtrip, strided_2d)

    strings = np.array(['a', 'bb', 'ccc', 'dddd'])[::2]
    assert np.array_equal(convert_array(convert_array(strings)), strings)


def test_progress_monitor():
    mesh = pv.Sphere()
    ugrid = mesh.warp_by_vector(progress_bar=True)
    assert isinstance(ugrid, pv.PolyData)


def test_progress_monitor_interrupt_without_abort_execute():
    from pyvista.core.utilities.reader import _PVDReader

    algorithm = _vtk.vtkSphereSource()
    monitor = ProgressMonitor(algorithm)
    monitor._interrupt_signal_received = True
    monitor._old_handler = signal.default_int_handler
    monitor(algorithm)
    assert algorithm.GetAbortExecute()

    reader = _PVDReader()
    monitor = ProgressMonitor(reader)
    monitor._interrupt_signal_received = True
    monitor._old_handler = signal.default_int_handler
    monitor(reader)


def _send_sigint_on_start(alg):
    """Make ``alg`` send SIGINT to the process the first time it starts executing."""

    def send_sigint(*_):
        alg.RemoveObservers(_vtk.vtkCommand.StartEvent)
        handler = signal.getsignal(signal.SIGINT)
        # An interrupt that reaches a VTK callback unhandled exits the process
        if isinstance(getattr(handler, '__self__', None), ProgressMonitor):  # pragma: no branch
            signal.raise_signal(signal.SIGINT)

    alg.AddObserver(_vtk.vtkCommand.StartEvent, send_sigint)


def _interrupting_elevation_filter():
    """Return an elevation filter that sends SIGINT to the process when it starts."""
    alg = _vtk.vtkElevationFilter()
    alg.SetInputData(pv.Sphere(theta_resolution=400, phi_resolution=400))
    _send_sigint_on_start(alg)
    return alg


@pytest.fixture
def restore_sigint():
    """Restore the SIGINT handler a test replaces."""
    old_handler = signal.getsignal(signal.SIGINT)
    yield
    signal.signal(signal.SIGINT, old_handler)


@pytest.mark.usefixtures('restore_sigint')
def test_progress_monitor_interrupt_raises():
    signal.signal(signal.SIGINT, signal.default_int_handler)
    alg = _interrupting_elevation_filter()
    with pytest.raises(KeyboardInterrupt), ProgressMonitor(alg):
        alg.Update()
    assert pv.wrap(alg.GetOutput()).n_points == 0
    assert not alg.GetAbortExecute()
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


@pytest.mark.usefixtures('restore_sigint')
def test_progress_monitor_interrupt_calls_previous_handler():
    received = []

    def previous_handler(sig, _frame):
        received.append(sig)

    signal.signal(signal.SIGINT, previous_handler)
    alg = _interrupting_elevation_filter()
    with ProgressMonitor(alg):
        alg.Update()
    assert pv.wrap(alg.GetOutput()).n_points == pv.wrap(alg.GetInput()).n_points
    assert not alg.GetAbortExecute()
    assert signal.getsignal(signal.SIGINT) is previous_handler
    assert received == [signal.SIGINT]


@pytest.mark.usefixtures('restore_sigint')
def test_progress_monitor_interrupt_without_abort_execute_off():
    from pyvista.core.utilities.reader import _PVDReader

    received = []

    def previous_handler(sig, _frame):
        received.append(sig)

    signal.signal(signal.SIGINT, previous_handler)
    with ProgressMonitor(_PVDReader()):
        signal.raise_signal(signal.SIGINT)
    assert received == [signal.SIGINT]


@pytest.mark.usefixtures('restore_sigint')
def test_reader_reads_again_after_interrupt(tmp_path):
    signal.signal(signal.SIGINT, signal.default_int_handler)
    path = tmp_path / 'sphere.vtp'
    sphere = pv.Sphere(theta_resolution=400, phi_resolution=400)
    sphere.save(path)
    reader = pv.get_reader(path)
    reader.show_progress()
    _send_sigint_on_start(reader.reader)
    with pytest.raises(KeyboardInterrupt):
        reader.read()
    assert reader.read().n_points == sphere.n_points


@pytest.mark.usefixtures('restore_sigint')
def test_progress_monitor_keeps_ignored_sigint():
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with ProgressMonitor(_vtk.vtkSphereSource()):
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN


def test_progress_monitor_keeps_handler_installed_outside_python(monkeypatch):
    monkeypatch.setattr(signal, 'getsignal', lambda _sig: None)
    set_handler = MagicMock()
    monkeypatch.setattr(signal, 'signal', set_handler)
    with ProgressMonitor(_vtk.vtkSphereSource()):
        pass
    set_handler.assert_not_called()


def test_observer():
    msg = 'KIND: In PATH, line 0\nfoo (0x000000): ALERT'
    obs = Observer()
    ret = obs.parse_message('foo')
    assert ret[3] == 'foo'
    ret = obs.parse_message(msg)
    assert ret[0] == 'KIND' == ret.kind
    assert ret[1] == 'PATH' == ret.path
    assert ret[2] == '0x000000' == ret.address
    assert ret[4] == '0' == ret.line
    assert ret[5] == 'foo' == ret.name
    assert ret[3] == 'ALERT' == ret.alert
    assert str(ret) == msg

    for kind in ['WARNING', 'ERROR']:
        obs.log_message(kind, 'foo')

    # Pass positionally as that's what VTK will do
    obs(None, None, msg)
    assert obs.has_event_occurred()
    assert obs.get_message() == 'ALERT'
    assert obs.get_message(etc=True) == msg

    alg = _vtk.vtkSphereSource()
    alg.GetExecutive()
    obs.observe(alg)
    with pytest.raises(RuntimeError, match='algorithm'):
        obs.observe(alg)


def test_observer_prints_traceback_of_handling_error(monkeypatch):
    def parse_message(_message):
        msg = 'parse failure'
        raise ValueError(msg)

    obs = Observer()
    monkeypatch.setattr(obs, 'parse_message', parse_message)
    stdout, stderr = StringIO(), StringIO()
    monkeypatch.setattr(sys, '__stdout__', stdout)
    monkeypatch.setattr(sys, '__stderr__', stderr)
    obs(None, None, 'foo')
    assert "'foo'" in stdout.getvalue()
    assert 'parse_message' in stderr.getvalue()
    assert 'ValueError: parse failure' in stderr.getvalue()


def test_observer_survives_unusable_streams(monkeypatch, caplog):
    def parse_message(_message):
        msg = 'parse failure'
        raise ValueError(msg)

    obs = Observer()
    monkeypatch.setattr(obs, 'parse_message', parse_message)
    closed = StringIO()
    closed.close()
    monkeypatch.setattr(sys, '__stdout__', closed)
    with caplog.at_level('DEBUG', logger='pyvista.core.utilities.observers'):
        obs(None, None, 'foo')
    assert 'Failed to print VTK error message' in caplog.text


def test_observer_default_event():
    msg = 'This message does not match parsing regex!'
    obs = Observer()
    ret = obs.parse_message(msg)
    assert ret.kind == ''
    assert ret.path == ''
    assert ret.address == ''
    assert ret.line == ''
    assert ret.name == ''
    assert ret.alert == msg

    assert str(ret) == msg


def test_observer_called_without_message():
    from pyvista.core.utilities.reader import _PVDReader

    obs = Observer(event_type='ProgressEvent', log=False, store_history=True)
    reader = _PVDReader()
    reader.AddObserver(obs.event_type, obs)

    reader.UpdateObservers(obs.event_type)

    assert obs.has_event_occurred()
    assert obs.get_message() == ''
    assert obs.event_history[-1].alert == ''


@pytest.mark.parametrize('value', [object(), None, [], ()])
def test_annotated_int_enum_from_any_raises(value):
    class Foo(AnnotatedIntEnum):
        BAR = (0, 'foo')

    with pytest.raises(
        TypeError,
        match=re.escape(f'Invalid type {type(value)} for class {Foo.__name__}'),
    ):
        Foo.from_any(value)


@given(points=st.lists(st.integers()).filter(lambda x: bool(len(x) % 2)))
def test_lines_segments_from_points(points):
    with pytest.raises(
        ValueError,
        match=r'An even number of points must be given to define each segment.',
    ):
        line_segments_from_points(points=points)


def test_cells_dict_utils():
    # No pyvista object
    with pytest.raises(TypeError):
        cells.get_mixed_cells(None)

    with pytest.raises(TypeError):
        cells.get_mixed_cells(np.zeros(shape=[3, 3]))


@pytest.mark.skipif(
    NUMPY_VERSION_INFO < (2, 3) and IS_ARM_MAC,
    reason='Specific to Mac M4. See https://github.com/numpy/numpy/issues/28687',
)
def test_apply_transformation_to_points():
    mesh = ex.load_airplane()
    points = mesh.points
    points_orig = points.copy()

    # identity 3 x 3
    tf = np.eye(3)
    points_new = transformations.apply_transformation_to_points(tf, points, inplace=False)
    assert points_new == pytest.approx(points)

    # identity 4 x 4
    tf = np.eye(4)
    points_new = transformations.apply_transformation_to_points(tf, points, inplace=False)
    assert points_new == pytest.approx(points)

    # scale in-place
    tf = np.eye(4) * 2
    tf[3, 3] = 1
    r = transformations.apply_transformation_to_points(tf, points, inplace=True)
    assert r is None
    assert mesh.points == pytest.approx(2 * points_orig)


def _generate_vtk_err():
    """Simple operation which generates a VTK error."""
    # vtkWriter.cxx:55     ERR| vtkDataWriter (0x141efbd10): No input provided!
    writer = _vtk.vtkDataWriter()
    writer.Write()


def _generate_vtk_warn():
    """Simple operation which generates a VTK warning."""
    # vtkMergeFilter.cxx:277   WARN| vtkMergeFilter (0x600003c18000): Nothing to merge!
    merge = _vtk.vtkMergeFilter()
    merge.AddInputData(_vtk.vtkPolyData())
    merge.Update()


def test_vtk_error_catcher():
    # raise_errors: False
    error_catcher = pv.core.utilities.observers.VtkErrorCatcher()
    with error_catcher:
        _generate_vtk_err()
        _generate_vtk_err()
        _generate_vtk_warn()
        _generate_vtk_warn()
    assert len(error_catcher.events) == 4
    assert len(error_catcher.error_events) == 2
    assert len(error_catcher.warning_events) == 2

    # raise_errors: False, no error
    error_catcher = pv.core.utilities.observers.VtkErrorCatcher()
    with error_catcher:
        pass

    # raise_errors: True
    error_catcher = pv.core.utilities.observers.VtkErrorCatcher(raise_errors=True)
    error_match = re.compile(
        r'ERROR: In vtkWriter\.cxx, line \d+\n'
        r'vtkDataWriter \(0x?[0-9a-fA-F]+\): No input provided!\n*'
    )
    with pytest.raises(RuntimeError, match=re.compile(error_match)):  # noqa: PT012
        with error_catcher:
            _generate_vtk_err()
            _generate_vtk_warn()
    assert len(error_catcher.events) == 2
    assert len(error_catcher.error_events) == 1
    assert len(error_catcher.warning_events) == 1

    # Raise two VTK errors as a single RuntimeError
    error_catcher = pv.core.utilities.observers.VtkErrorCatcher(
        raise_errors=True, emit_warnings=True
    )
    error_match2 = re.compile(f'{error_match.pattern}\n{error_match.pattern}')
    with pytest.raises(pv.VTKExecutionError, match=error_match2):  # noqa: PT012
        with error_catcher:
            _generate_vtk_err()
            _generate_vtk_err()

    # Warn and raise error. The order emitted by VTK is not guaranteed to be the same
    # since warn and err events are logged independently.
    # Here we generate VTK err then warn, but expect warning then error
    error_catcher = pv.core.utilities.observers.VtkErrorCatcher(
        raise_errors=True, emit_warnings=True
    )
    warning_match = re.compile(
        r'Warning: In vtkMergeFilter\.cxx, line \d+\n'
        r'vtkMergeFilter \(0x?[0-9a-fA-F]+\): Nothing to merge!'
    )
    with pytest.warns(pv.VTKExecutionWarning, match=warning_match):  # noqa: PT031
        with pytest.raises(pv.VTKExecutionError, match=error_match):  # noqa: PT012
            with error_catcher:
                _generate_vtk_err()
                _generate_vtk_warn()

    # Test raise/emit with no errors/warnings generated
    error_catcher = pv.core.utilities.observers.VtkErrorCatcher(
        raise_errors=True, emit_warnings=True
    )
    with error_catcher:
        pass


@pytest.mark.expect_vtk_output(
    'Error opening file this_file_does_not_exist.vtp',
    'Algorithm vtkXMLPolyDataReader',
    reason='the file does not exist, and _update_alg raises on the VTK error',
)
def test_update_alg_raises():
    reader = _vtk.vtkXMLPolyDataReader()
    reader.SetFileName('this_file_does_not_exist.vtp')
    with pytest.raises(pv.VTKExecutionError):
        _update_alg(reader)


@pytest.mark.expect_vtk_output(
    'Unexpected point index value: 0',
    'Algorithm vtkOBJReader',
    reason='the OBJ indices are out of range, and _update_alg raises on the VTK error',
)
def test_update_alg_raises_request_data_error(tmp_path):
    # OBJ indices are one-based, so the line element below is out of range
    obj_file = tmp_path / 'bad.obj'
    obj_file.write_text('v 0 0 0\nv 1 0 0\nl 0 1\n')
    reader = _vtk.vtkOBJReader()
    reader.SetFileName(str(obj_file))
    with pytest.raises(pv.VTKExecutionError, match='Unexpected point index value: 0'):
        _update_alg(reader)


def test_axis_angle_rotation():
    # rotate points around body diagonal
    points = np.eye(3)
    axis = [1, 1, 1]

    # no-op case
    angle = 360
    trans = transformations.axis_angle_rotation(axis, angle)
    actual = transformations.apply_transformation_to_points(trans, points)
    assert np.array_equal(actual, points)

    # default origin
    angle = np.radians(120)
    expected = points[[1, 2, 0], :]
    trans = transformations.axis_angle_rotation(axis, angle, deg=False)
    actual = transformations.apply_transformation_to_points(trans, points)
    assert np.allclose(actual, expected)

    # non-default origin
    p0 = [-2, -3, 4]
    points += p0
    expected += p0
    trans = transformations.axis_angle_rotation(axis, angle, point=p0, deg=False)
    actual = transformations.apply_transformation_to_points(trans, points)
    assert np.allclose(actual, expected)

    # invalid cases
    with pytest.raises(ValueError):  # noqa: PT011
        transformations.axis_angle_rotation([1, 0, 0, 0], angle)
    with pytest.raises(ValueError):  # noqa: PT011
        transformations.axis_angle_rotation(axis, angle, point=[1, 0, 0, 0])
    with pytest.raises(ValueError):  # noqa: PT011
        transformations.axis_angle_rotation([0, 0, 0], angle)


@pytest.mark.parametrize(
    ('axis', 'angle', 'times'),
    [
        ([1, 0, 0], 90, 4),
        ([1, 0, 0], 180, 2),
        ([1, 0, 0], 270, 4),
        ([0, 1, 0], 90, 4),
        ([0, 1, 0], 180, 2),
        ([0, 1, 0], 270, 4),
        ([0, 0, 1], 90, 4),
        ([0, 0, 1], 180, 2),
        ([0, 0, 1], 270, 4),
    ],
)
def test_axis_angle_rotation_many_times(axis, angle, times):
    # yields the exact same input
    expect = np.eye(3)
    actual = expect.copy()
    trans = transformations.axis_angle_rotation(axis, angle)
    for _ in range(times):
        actual = transformations.apply_transformation_to_points(trans, actual)
    assert np.array_equal(actual, expect)


def test_reflection():
    # reflect points of a square across a diagonal
    points = np.array(
        [
            [1, 1, 0],
            [-1, 1, 0],
            [-1, -1, 0],
            [1, -1, 0],
        ],
    )
    normal = [1, 1, 0]

    # default origin
    expected = points[[2, 1, 0, 3], :]
    trans = transformations.reflection(normal)
    actual = transformations.apply_transformation_to_points(trans, points)
    assert np.allclose(actual, expected)

    # non-default origin
    p0 = [1, 1, 0]
    expected += 2 * np.array(p0)
    trans = transformations.reflection(normal, point=p0)
    actual = transformations.apply_transformation_to_points(trans, points)
    assert np.allclose(actual, expected)

    nested = transformations.reflection([normal], point=[p0])
    assert np.array_equal(nested, trans)

    # invalid cases
    match = (
        'normal has shape (4,) which is not allowed. Shape must be one of [(3,), (1, 3), (3, 1)].'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        transformations.reflection([1, 0, 0, 0])
    match = (
        'point has shape (4,) which is not allowed. Shape must be one of [(3,), (1, 3), (3, 1)].'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        transformations.reflection(normal, point=[1, 0, 0, 0])
    with pytest.raises(ValueError):  # noqa: PT011
        transformations.reflection([0, 0, 0])


@pytest.mark.parametrize('merge_points', [True, False])
def test_merge_multiblock_nested_none_and_empty(sphere, cube, merge_points):
    multi = pv.MultiBlock([None, pv.MultiBlock([sphere, None]), pv.MultiBlock(), cube])
    merged = pv.merge(multi, merge_points=merge_points)
    expected = pv.merge([sphere, cube], merge_points=merge_points)
    assert isinstance(merged, pv.PolyData)
    assert merged.n_points == expected.n_points
    assert np.array_equal(merged.points, expected.points)

    with pytest.raises(ValueError, match='Expected at least one'):
        pv.merge(pv.MultiBlock([None, pv.MultiBlock()]))


def test_merge(sphere, cube, datasets):
    with pytest.raises(TypeError, match='Expected a sequence'):
        pv.merge(None)

    with pytest.raises(ValueError, match='Expected at least one'):
        pv.merge([])

    with pytest.raises(TypeError, match=r'Expected pyvista.DataSet'):
        pv.merge([None, sphere])

    with pytest.raises(TypeError, match=r'Expected pyvista.DataSet, not NoneType at index 1'):
        pv.merge([sphere, None])

    # check polydata
    merged_poly = pv.merge([sphere, cube])
    assert isinstance(merged_poly, pv.PolyData)
    assert merged_poly.n_points == sphere.n_points + cube.n_points

    merged = pv.merge([sphere, sphere], merge_points=True)
    assert merged.n_points == sphere.n_points

    merged = pv.merge([sphere, sphere], merge_points=False)
    assert merged.n_points == sphere.n_points * 2

    # check unstructured
    merged_ugrid = pv.merge(datasets, merge_points=False)
    assert isinstance(merged_ugrid, pv.UnstructuredGrid)
    assert merged_ugrid.n_points == sum(ds.n_points for ds in datasets)
    # check main has priority
    sphere_main = sphere.copy()
    sphere_other = sphere.copy()
    main_data = np.zeros(sphere_main.n_points)
    other_data = np.ones(sphere_main.n_points)
    sphere_main['data'] = main_data
    sphere_other['data'] = other_data

    merged = pv.merge(
        [sphere_main, sphere_other],
        merge_points=True,
    )
    assert np.allclose(merged['data'], main_data)


def test_convert_array():
    arr = np.arange(4).astype('O')
    arr2 = pv.core.utilities.arrays.convert_array(arr, array_type=np.dtype('O'))
    assert arr2.GetNumberOfValues() == 4

    # https://github.com/pyvista/pyvista/issues/2370
    arr3 = pv.core.utilities.arrays.convert_array(
        pickle.loads(pickle.dumps(np.arange(4).astype('O'))),
        array_type=np.dtype('O'),
    )
    assert arr3.GetNumberOfValues() == 4

    # check lists work
    my_list = [1, 2, 3]
    arr4 = pv.core.utilities.arrays.convert_array(my_list)
    assert arr4.GetNumberOfValues() == len(my_list)


CONVERT_SCALAR_MATCH = (
    'Converting a scalar to a VTK array is deprecated. '
    'Pass an array with at least one dimension instead.'
)


@pytest.mark.parametrize('value', [1.5, np.array(2), 'abc', np.array('abc')])
def test_convert_array_scalar_deprecated(value):
    with pytest.warns(PyVistaDeprecationWarning, match=CONVERT_SCALAR_MATCH):
        vtk_arr = pv.core.utilities.arrays.convert_array(np.asarray(value))
    assert vtk_arr.GetNumberOfTuples() == 1
    assert pv.core.utilities.arrays.convert_array(vtk_arr).tolist() == [np.asarray(value).item()]


def test_convert_array_str_deprecated():
    with pytest.warns(PyVistaDeprecationWarning, match=CONVERT_SCALAR_MATCH):
        vtk_arr = pv.core.utilities.arrays.convert_array('abc')
    assert vtk_arr.GetNumberOfValues() == 1


def test_check_valid_vector_deprecated():
    match = '`check_valid_vector` is deprecated'
    with pytest.warns(pv.PyVistaDeprecationWarning, match=match):
        check_valid_vector([0, 1, 2])
    with (
        pytest.warns(pv.PyVistaDeprecationWarning, match=match),
        pytest.raises(ValueError, match='length three'),
    ):
        check_valid_vector([0, 1])
    with (
        pytest.warns(pv.PyVistaDeprecationWarning, match=match),
        pytest.raises(TypeError, match='foo must be a length three iterable of floats'),
    ):
        check_valid_vector(1, name='foo')


def test_has_duplicates_deprecated():
    match = '`has_duplicates` is deprecated'
    with pytest.warns(pv.PyVistaDeprecationWarning, match=match):
        assert not has_duplicates(np.arange(100))
    with pytest.warns(pv.PyVistaDeprecationWarning, match=match):
        assert has_duplicates(np.array([0, 1, 2, 2]))
    with pytest.warns(pv.PyVistaDeprecationWarning, match=match):
        assert has_duplicates(np.array([[0, 1, 2], [0, 1, 2]]))


def test_raise_has_duplicates_deprecated():
    match = '`raise_has_duplicates` is deprecated'
    with pytest.warns(pv.PyVistaDeprecationWarning, match=match):
        raise_has_duplicates(np.arange(100))
    with (
        pytest.warns(pv.PyVistaDeprecationWarning, match=match),
        pytest.raises(ValueError, match='Array contains duplicate values'),
    ):
        raise_has_duplicates(np.array([0, 1, 2, 2]))


def test_copy_vtk_array():
    with pytest.raises(TypeError, match='Invalid type'):
        copy_vtk_array([1, 2, 3])

    value_0 = 10
    value_1 = 10
    arr = _vtk.vtkFloatArray()
    arr.SetNumberOfValues(2)
    arr.SetValue(0, value_0)
    arr.SetValue(1, value_1)
    arr_copy = copy_vtk_array(arr, deep=True)
    assert arr_copy.GetNumberOfValues()
    assert value_0 == arr_copy.GetValue(0)

    arr_copy_shallow = copy_vtk_array(arr, deep=False)
    new_value = 5
    arr.SetValue(1, new_value)
    assert value_1 == arr_copy.GetValue(1)
    assert new_value == arr_copy_shallow.GetValue(1)


def test_copy_implicit_vtk_array(plane):
    # Use the connectivity filter to generate an implicit vtkDataArray
    conn = plane.connectivity()
    vtk_object = conn['RegionId'].VTKObject
    if pv.vtk_version_info >= (9, 7):
        assert isinstance(vtk_object, _vtk.VTKImplicitArray)
    elif pv.vtk_version_info >= (9, 4):
        # The VTK array appears to be abstract but is not
        assert type(vtk_object) is _vtk.vtkDataArray
    else:
        assert type(vtk_object) is _vtk.vtkIdTypeArray

    # `copy_vtk_array` is called with this assignment
    plane['test'] = conn['RegionId']

    new_vtk_object = plane['test'].VTKObject
    if pv.vtk_version_info >= (9, 7):
        assert isinstance(new_vtk_object, _vtk.VTKAOSArray)
    elif pv.vtk_version_info >= (9, 4):
        # The VTK array type has changed and is now a concrete subclass
        assert type(new_vtk_object) is _vtk.vtkTypeInt64Array
    else:
        assert type(new_vtk_object) is _vtk.vtkIdTypeArray


def test_cartesian_to_spherical():
    def polar2cart(r, phi, theta):
        return np.vstack(
            (
                r * np.sin(phi) * np.cos(theta),
                r * np.sin(phi) * np.sin(theta),
                r * np.cos(phi),
            ),
        ).T

    points = np.random.default_rng().random((1000, 3))
    x, y, z = points.T
    r, phi, theta = pv.cartesian_to_spherical(x, y, z)
    assert np.allclose(polar2cart(r, phi, theta), points)


def test_spherical_to_cartesian():
    points = np.random.default_rng().random((1000, 3))
    r, phi, theta = points.T
    x, y, z = pv.spherical_to_cartesian(r, phi, theta)
    assert np.allclose(pv.cartesian_to_spherical(x, y, z), points.T)


def test_linkcode_resolve():
    assert linkcode_resolve('not-py', {}) is None
    link = linkcode_resolve('py', {'module': 'pyvista', 'fullname': 'pyvista.core.DataObject'})
    assert link.startswith('https://github.com/pyvista/pyvista/')
    assert 'dataobject.py' in link
    assert '#L' in link

    # badmodule name
    assert linkcode_resolve('py', {'module': 'doesnotexist', 'fullname': 'foo.bar'}) is None

    assert (
        linkcode_resolve('py', {'module': 'pyvista', 'fullname': 'pyvista.not.an.object'}) is None
    )

    # test property
    link = linkcode_resolve('py', {'module': 'pyvista', 'fullname': 'pyvista.core.DataSet.points'})
    assert 'dataset.py' in link

    # test metaclass property (e.g. CellType.dimension_map, defined on the metaclass)
    link = linkcode_resolve(
        'py', {'module': 'pyvista', 'fullname': 'pyvista.CellType.dimension_map'}
    )
    assert 'celltype.py' in link

    # test class property (e.g. BaseReader.extensions, evaluated by a plain getattr)
    link = linkcode_resolve(
        'py', {'module': 'pyvista', 'fullname': 'pyvista.BaseReader.extensions'}
    )
    assert 'fileio.py' in link

    # test wrapped function
    link = linkcode_resolve(
        'py',
        {'module': 'pyvista', 'fullname': 'pyvista.plotting.plotter.Plotter.add_ruler'},
    )
    assert 'renderer.py' in link

    link = linkcode_resolve('py', {'module': 'pyvista', 'fullname': 'pyvista.core'})
    assert link.endswith('__init__.py')

    # the blob view highlights the full definition
    info = {'module': 'pyvista', 'fullname': 'pyvista.core.DataObject'}
    blob_link = linkcode_resolve('py', info)
    blob_match = re.search(r'#L(\d+)-L(\d+)$', blob_link)
    assert blob_match is not None
    start, end = int(blob_match[1]), int(blob_match[2])
    assert end > start + 1  # DataObject spans many lines

    # the edit view gets a short two-line range at the same starting line: a
    # single-line #Lxx anchor doesn't reliably scroll the edit view there
    edit_link = linkcode_resolve('py', info, edit=True)
    assert '/edit/' in edit_link
    edit_match = re.search(r'#L(\d+)-L(\d+)$', edit_link)
    assert edit_match is not None
    assert int(edit_match[1]) == start
    assert int(edit_match[2]) == start + 1


def test_linkcode_resolve_edit_link_targets_main_for_a_release(monkeypatch):
    # The released docs' blob links point at that release's branch, but edits
    # are only ever made on main
    monkeypatch.setattr(pv, '__version__', '0.46.0')
    info = {'module': 'pyvista', 'fullname': 'pyvista.core.DataObject'}
    assert '/blob/release/0.46/' in linkcode_resolve('py', info)
    assert '/edit/main/' in linkcode_resolve('py', info, edit=True)


def test_fix_edit_link_button_gallery_example():
    # Gallery examples should point to the source .py file in /examples
    link = fix_edit_link_button('examples/00-load/create_draped_surface', 'default-link')
    assert link == (
        'https://github.com/pyvista/pyvista/edit/main/examples/00-load/create_draped_surface.py'
    )


def test_fix_edit_link_button_gallery_index_falls_through():
    # Gallery index pages are not source examples and should fall through
    link = fix_edit_link_button('examples/index', 'default-link')
    assert link == 'default-link'


def test_fix_edit_link_button_autosummary_stub():
    # Autosummary stubs should resolve to the same file and starting line as
    # the page's [source] button, in a short two-line range rather than the
    # full one -- a single-line anchor doesn't reliably scroll the edit view
    pagename = 'api/core/_autosummary/pyvista.core.DataObject'
    link = fix_edit_link_button(pagename, 'default-link')
    assert link is not None
    assert '/edit/' in link
    assert 'dataobject.py' in link
    match = re.search(r'#L(\d+)-L(\d+)$', link)
    assert match is not None
    assert int(match[2]) == int(match[1]) + 1


def test_fix_edit_link_button_autosummary_stub_falls_back_when_unresolved():
    # When linkcode can't locate the object -- so the page has no [source]
    # button either -- fall back to editing the page's own default link
    pagename = 'api/core/_autosummary/pyvista.not.an.object'
    link = fix_edit_link_button(pagename, 'default-link')
    assert link == 'default-link'


def test_fix_edit_link_button_other_pages_fall_through():
    # Other pages should return the default link unchanged
    link = fix_edit_link_button('user-guide/intro', 'default-link')
    assert link == 'default-link'


def _edit_button_context(pagename):
    # Mimic the context sphinx-book-theme builds for the header buttons
    default_url = f'https://github.com/pyvista/pyvista/edit/main/doc/source/{pagename}.rst'
    return {
        'get_edit_provider_and_url': lambda: ('GitHub', default_url),
        'header_buttons': [
            {'type': 'link', 'url': default_url, 'label': 'source-edit-button'},
            {
                'type': 'group',
                'label': 'download-buttons',
                'buttons': [
                    {'type': 'link', 'label': 'download-source-button'},
                    {'type': 'javascript', 'label': 'download-pdf-button'},
                ],
            },
            {'type': 'javascript', 'label': 'fullscreen-button'},
        ],
    }


def test_pv_html_page_context_patches_edit_button():
    # The button built by the theme should be rewritten to the .py source file
    pagename = 'examples/00-load/create_draped_surface'
    context = _edit_button_context(pagename)
    pv_html_page_context(None, pagename, 'page.html', context, None)

    expected = (
        'https://github.com/pyvista/pyvista/edit/main/examples/00-load/create_draped_surface.py'
    )
    assert context['header_buttons'][0]['url'] == expected
    assert context['get_edit_provider_and_url']() == ('GitHub', expected)


def test_pv_html_page_context_leaves_other_pages_alone():
    # Pages whose source really is in the repo must keep the theme's link
    pagename = 'api/core/index'
    context = _edit_button_context(pagename)
    default_url = context['header_buttons'][0]['url']
    pv_html_page_context(None, pagename, 'page.html', context, None)

    assert context['header_buttons'][0]['url'] == default_url


def test_pv_html_page_context_without_edit_button():
    # No-op when the edit button is disabled
    context = {}
    pv_html_page_context(None, 'index', 'page.html', context, None)
    assert context == {}


def test_pv_html_page_context_drops_download_button():
    # The download button offers nothing useful -- .rst 404s and PDF is a
    # browser feature -- so it is dropped, leaving other buttons untouched
    context = _edit_button_context('api/core/index')
    pv_html_page_context(None, 'api/core/index', 'page.html', context, None)

    labels = [button['label'] for button in context['header_buttons']]
    assert labels == ['source-edit-button', 'fullscreen-button']


def test_has_module():
    assert has_module('pytest')
    assert not has_module('not_a_module')


def test_fit_plane_to_points_resolution(airplane):
    DEFAULT_RESOLUTION = 10
    plane = fit_plane_to_points(airplane.points)
    assert plane.n_points == (DEFAULT_RESOLUTION + 1) ** 2

    resolution = (1.0, 2.0)  # Test with integer-valued floats
    plane = fit_plane_to_points(airplane.points, resolution=resolution)
    assert plane.n_points == (resolution[0] + 1) * (resolution[1] + 1)


def test_fit_plane_to_points():
    # Fit a plane to a plane's points
    center = (1, 2, 3)
    direction = np.array((4.0, 5.0, 6.0))
    direction /= np.linalg.norm(direction)
    # Keep the i-axis longest: it has no y-component to fix its sign as the second axis
    expected_plane = pv.Plane(center=center, direction=direction, i_size=3, j_size=2)
    fitted_plane, fitted_center, fitted_normal = fit_plane_to_points(
        expected_plane.points, return_meta=True
    )

    # Test bounds
    assert np.allclose(fitted_plane.bounds, expected_plane.bounds, atol=1e-6)

    # Test center
    assert np.allclose(fitted_plane.center, center)
    assert np.allclose(fitted_center, center)
    assert np.allclose(fitted_plane.points.mean(axis=0), center)

    # Test normal
    assert np.allclose(fitted_normal, direction)
    assert np.allclose(fitted_plane.point_normals.mean(axis=0), direction)

    flipped_normal = direction * -1
    _, _, new_normal = fit_plane_to_points(
        expected_plane.points, return_meta=True, init_normal=flipped_normal
    )
    assert np.allclose(new_normal, flipped_normal)


def test_fit_line_to_points():
    # Fit a line to a line's points
    point_a = (1, 2, 3)
    point_b = (4, 5, 6)
    resolution = 42
    expected_line = pv.Line(point_a, point_b, resolution=resolution)
    fitted_line, length, direction = fit_line_to_points(
        expected_line.points, resolution=resolution, return_meta=True
    )

    assert np.allclose(fitted_line.bounds, expected_line.bounds)
    assert np.allclose(fitted_line.points[0], point_a)
    assert np.allclose(fitted_line.points[-1], point_b)
    assert np.allclose(direction, np.abs(pv.principal_axes(fitted_line.points)[0]))
    assert np.allclose(length, fitted_line.length)

    fitted_line = fit_line_to_points(
        expected_line.points, resolution=resolution, return_meta=False
    )
    assert np.allclose(fitted_line.bounds, expected_line.bounds)


# Default output from `np.linalg.eigh`
DEFAULT_PRINCIPAL_AXES = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]


CASE_0 = (  # coincidental points
    [[0, 0, 0], [0, 0, 0]],
    [DEFAULT_PRINCIPAL_AXES],
)
CASE_1 = (  # non-coincidental points
    [[0, 0, 0], [1, 0, 0]],
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
)

CASE_2 = (  # non-collinear points
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [
        [0.0, -0.70710678, 0.70710678],
        [-0.81649658, 0.40824829, 0.40824829],
        [-0.57735027, -0.57735027, -0.57735027],
    ],
)
CASE_3 = (  # non-coplanar points
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]],
    [
        [-0.57735027, -0.57735027, -0.57735027],
        [0.0, -0.70710678, 0.70710678],
        [-0.81649658, 0.40824829, 0.40824829],
    ],
)


@pytest.mark.skipif(
    NUMPY_VERSION_INFO < (1, 26) or IS_ARM_MAC,
    reason='Different results for some tests.',
)
@pytest.mark.parametrize(
    ('points', 'expected_axes'),
    [CASE_0, CASE_1, CASE_2, CASE_3],
    ids=['case0', 'case1', 'case2', 'case3'],
)
def test_principal_axes(points, expected_axes):
    axes = principal_axes(points)
    assert np.allclose(axes, expected_axes, atol=1e-7)

    assert np.allclose(np.cross(axes[0], axes[1]), axes[2])
    assert np.allclose(np.linalg.norm(axes, axis=1), 1)
    assert isinstance(axes, np.ndarray)

    _, std = principal_axes(points, return_std=True)
    assert std[0] >= std[1]
    if not np.isnan(std[2]):
        assert std[1] >= std[2]
    assert isinstance(std, np.ndarray)


def test_principal_axes_return_std():
    # Create axis-aligned normally distributed points
    rng = np.random.default_rng(seed=42)
    n = 100_000
    std_in = np.array([3, 2, 1])
    normal_points = rng.normal(size=(n, 3)) * std_in

    _, std_out = principal_axes(normal_points, return_std=True)

    # Test output matches numpy std
    std_numpy = np.std(normal_points, axis=0)
    assert np.allclose(std_out, std_numpy, atol=1e-4)

    # Test output matches input std
    assert np.allclose(std_out, std_in, atol=0.02)

    # Test ratios of input sizes match ratios of output std
    ratios_in = std_in / sum(std_in)
    ratios_out = std_out / sum(std_out)
    assert np.allclose(ratios_in, ratios_out, atol=0.02)


@pytest.mark.filterwarnings('ignore:Mean of empty slice:RuntimeWarning')
@pytest.mark.filterwarnings('ignore:invalid value encountered in divide:RuntimeWarning')
def test_principal_axes_empty():
    axes = principal_axes(np.empty((0, 3)))
    assert np.allclose(axes, DEFAULT_PRINCIPAL_AXES)


def test_principal_axes_single_point():
    axes = principal_axes([1, 2, 3])
    assert np.allclose(axes, DEFAULT_PRINCIPAL_AXES)


@pytest.fixture
def one_million_points():
    return np.random.default_rng().random((1_000_000, 3))


def test_principal_axes_success_with_many_points(one_million_points):
    # Use many points to verify no memory errors are raised
    axes = pv.principal_axes(one_million_points)
    assert isinstance(axes, np.ndarray)


def test_fit_plane_to_points_success_with_many_points(one_million_points):
    # Use many points to verify no memory errors are raised
    plane = pv.fit_plane_to_points(one_million_points)
    assert isinstance(plane, pv.PolyData)


@pytest.fixture
def no_new_attributes_mixin_subclass():
    class A(_NoNewAttrMixin):
        def __init__(self):
            super().__init__()
            self.bar = 42

    class B(A):
        def __init__(self):
            super().__init__()
            self.baz = 42

    return A(), B()


def test_no_new_attr_mixin(no_new_attributes_mixin_subclass):
    a, b = no_new_attributes_mixin_subclass
    ham = 'ham'
    eggs = 'eggs'

    match = (
        "Attribute 'ham' does not exist and cannot be added to class 'A'\nUse "
        '`pyvista.set_new_attribute` or `pyvista.allow_new_attributes` to set new attributes.\n'
        'Setting new private variables (with `_` prefix) is allowed by default.'
    )
    with pytest.raises(pv.PyVistaAttributeError, match=re.escape(match)):
        setattr(a, ham, eggs)

    match = "Attribute 'ham' does not exist and cannot be added to class 'B'"
    with pytest.raises(pv.PyVistaAttributeError, match=match):
        setattr(b, ham, eggs)


def test_no_new_attr_mixin_side_effects():
    class Parent(_NoNewAttrMixin):
        getter_call_count = 0

        @property
        def foo(self):
            self.getter_call_count += 1

        @foo.setter
        def foo(self, val): ...

    class Child(Parent):
        pass

    # Test that setting attributes on lasses does not trigger a call to the getter
    obj = Parent()
    obj.foo = 42
    assert obj.getter_call_count == 0

    obj = Child()
    obj.foo = 42
    assert obj.getter_call_count == 0


def test_set_new_attribute(no_new_attributes_mixin_subclass):
    a, _ = no_new_attributes_mixin_subclass
    ham = 'ham'
    eggs = 'eggs'

    assert not hasattr(a, ham)
    pv.set_new_attribute(a, ham, eggs)
    assert hasattr(a, ham)
    assert getattr(a, ham) == eggs

    match = (
        "Attribute 'ham' already exists. "
        '`set_new_attribute` can only be used for setting NEW attributes.'
    )
    with pytest.raises(pv.PyVistaAttributeError, match=re.escape(match)):
        pv.set_new_attribute(a, ham, eggs)


@pytest.fixture
def serial_dict_empty():
    return _SerializedDictArray()


@pytest.fixture
def serial_dict_with_foobar():
    serial_dict = _SerializedDictArray()
    serial_dict.data = dict(foo='bar')
    return serial_dict


def test_serial_dict_init():
    # empty init
    serial_dict = _SerializedDictArray()
    assert serial_dict == {}
    assert str(serial_dict) == '{}'

    # init from dict
    new_dict = dict(ham='eggs')
    serial_dict = _SerializedDictArray(new_dict)
    assert serial_dict['ham'] == 'eggs'
    assert str(serial_dict) == '{"ham": "eggs"}'

    # init from UserDict
    serial_dict = _SerializedDictArray(serial_dict)
    assert serial_dict['ham'] == 'eggs'
    assert str(serial_dict) == '{"ham": "eggs"}'

    # init from JSON string
    json_dict = json.dumps(new_dict)
    serial_dict = _SerializedDictArray(json_dict)
    assert serial_dict['ham'] == 'eggs'
    assert str(serial_dict) == '{"ham": "eggs"}'


def test_convert_string_array_roundtrip():
    """numpy string array <-> vtkStringArray must round-trip without truncation."""
    arr = np.array(['alpha', 'beta', 'gamma', 'delta-with-much-more-text'])
    vtk_arr = convert_string_array(arr)
    assert vtk_arr.GetNumberOfValues() == arr.size
    assert vtk_arr.GetValue(0) == 'alpha'
    assert vtk_arr.GetValue(3) == 'delta-with-much-more-text'

    out = convert_string_array(vtk_arr)
    assert out.shape == arr.shape
    # Width must auto-size to longest value, not get truncated to 1 char.
    assert out[3] == 'delta-with-much-more-text'
    assert np.array_equal(out, arr)


@pytest.mark.parametrize('value', ['hello', np.array('hello')])
def test_convert_string_array_scalar_deprecated(value):
    with pytest.warns(PyVistaDeprecationWarning, match=CONVERT_SCALAR_MATCH):
        vtk_arr = convert_string_array(value)
    assert vtk_arr.GetNumberOfValues() == 1
    assert vtk_arr.GetValue(0) == 'hello'
    out = convert_string_array(vtk_arr)
    assert out.shape == (1,)
    assert out.tolist() == ['hello']


@pytest.mark.parametrize(
    'array', [np.array([['a', 'b'], ['c', 'd']]), np.array([[b'a', b'b'], [b'c', b'd']])]
)
def test_convert_string_array_keeps_second_axis(array):
    vtk_arr = convert_string_array(array)
    assert vtk_arr.GetNumberOfValues() == 4
    assert vtk_arr.GetNumberOfComponents() == 2
    assert vtk_arr.GetNumberOfTuples() == 2

    out = convert_string_array(vtk_arr)
    assert out.shape == (2, 2)
    assert np.array_equal(out, [['a', 'b'], ['c', 'd']])


def test_convert_string_array_single_column_is_not_flattened():
    column = np.array([['a'], ['b'], ['c']])
    vtk_arr = convert_string_array(column)
    assert vtk_arr.GetNumberOfComponents() == 1
    # A single component cannot be told apart from a 1D array once stored
    assert convert_string_array(vtk_arr).shape == (3,)


def test_convert_string_array_rejects_more_than_two_dimensions():
    match = re.escape('String array must be at most 2-dimensional, got shape (2, 2, 2).')
    with pytest.raises(ValueError, match=match):
        convert_string_array(np.full((2, 2, 2), 'a'))


def test_string_field_data_round_trips_shape():
    mesh = pv.Sphere()
    values = np.array([['a', 'bb'], ['ccc', 'dddd'], ['e', 'ff']])
    mesh.field_data['labels'] = values
    assert mesh.field_data['labels'].shape == (3, 2)
    assert np.array_equal(mesh.field_data['labels'], values)


def test_convert_string_array_rejects_non_ascii():
    with pytest.raises(ValueError, match='non-ASCII'):
        convert_string_array(np.array(['hello', 'wörld']))


def test_convert_string_array_with_name():
    vtk_arr = convert_string_array(np.array(['a', 'b']), name='my_array')
    assert vtk_arr.GetName() == 'my_array'


def test_serial_dict_uses_single_value_storage():
    """The setter stores the JSON string as a single vtkStringArray value
    instead of one value per character (the historical encoding).
    """
    serial = _SerializedDictArray({'foo': 'bar', 'n': 42})
    # New format: 1 value, not len(json_string).
    assert serial.GetNumberOfValues() == 1
    assert serial.GetValue(0) == '{"foo": "bar", "n": 42}'


def test_serial_dict_reads_legacy_char_per_value_format():
    """Files written with the old char-per-value format must still
    deserialize correctly. The getter joins all values.
    """
    legacy = _SerializedDictArray()
    # Wipe and manually re-encode the JSON char-by-char (the old behavior).
    legacy.SetNumberOfValues(0)
    for ch in '{"hello": "world"}':
        legacy.InsertNextValue(ch)
    # The getter joins all values so the read still produces the right string.
    assert legacy._string == '{"hello": "world"}'


def test_serial_dict_as_dict(serial_dict_with_foobar):
    assert not isinstance(serial_dict_with_foobar, dict)
    actual_dict = dict(serial_dict_with_foobar)
    assert isinstance(actual_dict, dict)
    assert actual_dict == serial_dict_with_foobar.data


def test_serial_dict_overrides__setitem__(serial_dict_empty):
    serial_dict_empty['foo'] = 'bar'
    assert str(serial_dict_empty) == '{"foo": "bar"}'


def test_serial_dict_overrides__delitem__(serial_dict_with_foobar):
    del serial_dict_with_foobar['foo']
    assert str(serial_dict_with_foobar) == '{}'


def test_serial_dict_overrides__setattr__(serial_dict_empty):
    serial_dict_empty.data = dict(foo='bar')
    assert str(serial_dict_empty) == '{"foo": "bar"}'


def test_serial_dict_overrides_popitem(serial_dict_with_foobar):
    serial_dict_with_foobar['ham'] = 'eggs'
    item = serial_dict_with_foobar.popitem()
    assert item == ('foo', 'bar')
    assert str(serial_dict_with_foobar) == '{"ham": "eggs"}'


def test_serial_dict_overrides_pop(serial_dict_with_foobar):
    item = serial_dict_with_foobar.pop('foo')
    assert item == 'bar'
    assert str(serial_dict_with_foobar) == '{}'


def test_serial_dict_overrides_update(serial_dict_empty):
    serial_dict_empty.update(dict(foo='bar'))
    assert str(serial_dict_empty) == '{"foo": "bar"}'


def test_serial_dict_overrides_clear(serial_dict_with_foobar):
    serial_dict_with_foobar.clear()
    assert str(serial_dict_with_foobar) == '{}'


def test_serial_dict_overrides_setdefault(serial_dict_empty, serial_dict_with_foobar):
    serial_dict_empty.setdefault('foo', 42)
    assert str(serial_dict_empty) == '{"foo": 42}'
    serial_dict_with_foobar.setdefault('foo', 42)
    assert str(serial_dict_with_foobar) == '{"foo": "bar"}'


SCALE = 2
ROTATION = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]  # rotate 90 deg about z axis
VECTOR = (1, 2, 3)
ANGLE = 30


@pytest.mark.parametrize('scale_args', [(SCALE,), (SCALE, SCALE, SCALE), [(SCALE, SCALE, SCALE)]])
def test_transform_scale(transform, scale_args):
    assert not transform.has_scale
    transform.scale(*scale_args)
    actual = transform.matrix
    expected = np.diag((SCALE, SCALE, SCALE, 1))
    assert np.array_equal(actual, expected)
    assert transform.n_transformations == 1
    assert transform.has_scale
    assert np.array_equal(transform.scale_factors, (SCALE, SCALE, SCALE))

    identity = transform.matrix @ transform.inverse_matrix
    assert np.array_equal(identity, np.eye(4))


@pytest.mark.parametrize('translate_args', [np.array(VECTOR), np.array([VECTOR])])
def test_transform_translate(transform, translate_args):
    assert not transform.has_translation
    transform.translate(*translate_args)
    actual = transform.matrix
    expected = np.eye(4)
    expected[:3, 3] = VECTOR
    assert np.array_equal(actual, expected)
    assert transform.has_translation
    assert np.array_equal(transform.translation, VECTOR)

    identity = transform.matrix @ transform.inverse_matrix
    assert np.array_equal(identity, np.eye(4))


@pytest.mark.parametrize('reflect_args', [VECTOR, [VECTOR]])
def test_transform_reflect(transform, reflect_args):
    assert transform.reflection == 1
    assert not transform.has_reflection
    transform.reflect(*reflect_args)
    actual = transform.matrix
    expected = transformations.reflection(VECTOR)
    assert np.array_equal(actual, expected)
    assert transform.has_reflection
    assert transform.reflection == -1

    identity = transform.matrix @ transform.inverse_matrix
    assert np.allclose(identity, np.eye(4))


@pytest.mark.parametrize(
    ('method', 'vector'),
    [('flip_x', (1, 0, 0)), ('flip_y', (0, 1, 0)), ('flip_z', (0, 0, 1))],
)
def test_transform_flip_xyz(transform, method, vector):
    getattr(transform, method)()
    actual = transform.matrix
    expected = transformations.reflection(vector)
    assert np.array_equal(actual, expected)

    identity = transform.matrix @ transform.inverse_matrix
    assert np.allclose(identity, np.eye(4))


def test_transform_rotate(transform):
    assert not transform.has_rotation
    transform.rotate(ROTATION)
    actual = transform.matrix
    expected = np.eye(4)
    expected[:3, :3] = ROTATION
    assert np.array_equal(actual, expected)
    assert transform.has_rotation
    assert np.array_equal(transform.rotation_matrix, ROTATION)

    identity = transform.matrix @ transform.inverse_matrix
    assert np.array_equal(identity, np.eye(4))


@pytest.mark.parametrize('multiply_mode', ['post', 'pre'])
@pytest.mark.parametrize(
    ('method', 'args'),
    [
        ('compose', (pv.Transform(ROTATION).translate(VECTOR),)),
        ('scale', (SCALE,)),
        ('reflect', (VECTOR,)),
        ('flip_x', ()),
        ('flip_y', ()),
        ('flip_z', ()),
        ('rotate', (ROTATION,)),
        ('rotate_x', (ANGLE,)),
        ('rotate_y', (ANGLE,)),
        ('rotate_z', (ANGLE,)),
        ('rotate_vector', (VECTOR, ANGLE)),
    ],
)
def test_transform_with_point(transform, multiply_mode, method, args):
    func = getattr(Transform, method)
    vector = np.array(VECTOR)

    transform.multiply_mode = multiply_mode
    transform.point = vector
    func(transform, *args)

    expected_transform = Transform().translate(-vector)
    func(expected_transform, *args)
    expected_transform.translate(vector)

    assert np.array_equal(transform.matrix, expected_transform.matrix)
    assert transform.n_transformations == 3

    # Test override point with kwarg
    vector2 = vector * 2  # new point
    transform.identity()  # reset
    func(transform, *args, point=vector2)  # override point

    expected_transform = Transform().translate(-vector2)
    func(expected_transform, *args)
    expected_transform.translate(vector2)

    assert np.array_equal(transform.matrix, expected_transform.matrix)
    assert transform.n_transformations == 3


def test_transform_rotate_x(transform):
    transform.rotate_x(ANGLE)
    actual = transform.matrix
    expected = transformations.axis_angle_rotation((1, 0, 0), ANGLE)
    assert np.array_equal(actual, expected)
    axis, angle = transform.rotation_axis_angle
    assert np.allclose(axis, (1, 0, 0))
    assert np.allclose(angle, ANGLE)

    identity = transform.matrix @ transform.inverse_matrix
    assert np.allclose(identity, np.eye(4))


def test_transform_rotate_y(transform):
    transform.rotate_y(ANGLE)
    actual = transform.matrix
    expected = transformations.axis_angle_rotation((0, 1, 0), ANGLE)
    assert np.array_equal(actual, expected)
    axis, angle = transform.rotation_axis_angle
    assert np.allclose(axis, (0, 1, 0))
    assert np.allclose(angle, ANGLE)

    identity = transform.matrix @ transform.inverse_matrix
    assert np.allclose(identity, np.eye(4))


def test_transform_rotate_z(transform):
    transform.rotate_z(ANGLE)
    actual = transform.matrix
    expected = transformations.axis_angle_rotation((0, 0, 1), ANGLE)
    assert np.array_equal(actual, expected)
    axis, angle = transform.rotation_axis_angle
    assert np.allclose(axis, (0, 0, 1))
    assert np.allclose(angle, ANGLE)

    identity = transform.matrix @ transform.inverse_matrix
    assert np.allclose(identity, np.eye(4))


def test_transform_rotate_vector(transform):
    transform.rotate_vector(VECTOR, ANGLE)
    actual = transform.matrix
    expected = transformations.axis_angle_rotation(VECTOR, ANGLE)
    assert np.array_equal(actual, expected)

    identity = transform.matrix @ transform.inverse_matrix
    assert np.allclose(identity, np.eye(4))


def test_transform_compose_vtkmatrix(transform):
    scale_array = np.diag((1, 2, 3, 1))
    vtkmatrix = pv.vtkmatrix_from_array(scale_array)
    transform.compose(vtkmatrix)
    actual = transform.matrix
    expected = scale_array
    assert np.array_equal(actual, expected)

    identity = transform.matrix @ transform.inverse_matrix
    assert np.array_equal(identity, np.eye(4))


def test_transform_invert(transform):
    assert transform.is_inverted is False

    # Add a transformation and check its output
    transform.scale(SCALE)
    inverse = transform.inverse_matrix
    transform.invert()
    assert transform.is_inverted is True
    assert np.array_equal(inverse, transform.matrix)

    transform.invert()
    assert transform.is_inverted is False


class CasesTransformApply:
    """Each case returns a *factory*, not an object.

    ``pytest_cases`` caches a case's return value for the whole session, so a case that
    returned a dataset directly would keep it alive to the end of the run (a leak the
    ``check_gc`` fixture reports) and share one mutable object between the ``copy=True``
    and ``copy=False`` runs.
    """

    def case_list_int(self):
        return lambda: list(VECTOR), False, np.ndarray, float

    def case_tuple_int(self):
        return lambda: VECTOR, False, np.ndarray, float

    def case_array1d_int(self):
        return lambda: np.array(VECTOR), False, np.ndarray, float

    def case_array2d_int(self):
        return lambda: np.array([VECTOR]), False, np.ndarray, float

    def case_array1d_float(self):
        return lambda: np.array(VECTOR, dtype=float), True, np.ndarray, float

    def case_array2d_float(self):
        return lambda: np.array([VECTOR], dtype=float), True, np.ndarray, float

    @pytest.mark.filterwarnings('ignore:Points is not a float type.*:UserWarning')
    def case_polydata_float32(self):
        return lambda: pv.PolyData(np.atleast_2d(VECTOR)), True, pv.PolyData, np.float32

    @pytest.mark.filterwarnings('ignore:Points is not a float type.*:UserWarning')
    def case_polydata_int(self):
        return (
            lambda: pv.PolyData(np.atleast_2d(VECTOR).astype(int)),
            True,
            pv.PolyData,
            np.float32,
        )

    def case_polydata_float(self):
        return (
            lambda: pv.PolyData(np.atleast_2d(VECTOR).astype(float)),
            True,
            pv.PolyData,
            float,
        )

    def case_multiblock_float(self):
        return (
            lambda: pv.MultiBlock([pv.PolyData(np.atleast_2d(VECTOR).astype(float))]),
            True,
            pv.MultiBlock,
            float,
        )


@parametrize(copy=[True, False])
@parametrize_with_cases(
    ('make_obj', 'return_self', 'return_type', 'return_dtype'), cases=CasesTransformApply
)
def test_transform_apply(transform, make_obj, return_self, return_type, return_dtype, copy):
    obj = make_obj()

    def _get_points_from_object(obj_):
        return (
            obj_.points
            if isinstance(obj_, pv.DataSet)
            else obj_[0].points
            if isinstance(obj_, pv.MultiBlock)
            else obj_
        )

    points_in_array = np.array(_get_points_from_object(obj))
    out = transform.scale(SCALE).apply(obj, copy=copy)

    if not copy and return_self:
        assert out is obj
    else:
        assert out is not obj
    assert isinstance(out, return_type)

    points_out = _get_points_from_object(out)
    assert isinstance(points_out, np.ndarray)
    assert points_out.dtype == return_dtype
    assert np.array_equal(points_in_array * SCALE, points_out)

    inverted = transform.apply(out, inverse=True)
    inverted_points = _get_points_from_object(inverted)
    assert np.array_equal(inverted_points, points_in_array)
    assert not transform.is_inverted


def test_transform_apply_longdouble_in_place():
    array = np.array([VECTOR], dtype=np.longdouble)
    out = Transform().scale(SCALE).apply(array, copy=False)
    assert out is array
    assert np.array_equal(array, np.array([VECTOR]) * SCALE)


@pytest.fixture
def scale_transform():
    return Transform() * SCALE


@pytest.fixture
def translate_transform():
    return Transform() + VECTOR


@pytest.mark.parametrize('method', [pv.Transform.apply, pv.Transform.apply_to_points])
@pytest.mark.parametrize('transformation', ['scale', 'translate'])
def test_transform_apply_to_points(scale_transform, translate_transform, method, transformation):
    array = np.array((0.0, 0.0, 1.0))

    if transformation == 'scale':
        trans = scale_transform
        expected = array * SCALE
    else:
        trans = translate_transform
        expected = array + VECTOR

    if method == pv.Transform.apply:
        transformed = method(trans, array, 'points')
    else:
        transformed = method(trans, array)
    assert np.allclose(transformed, expected)


@pytest.mark.parametrize('method', [pv.Transform.apply, pv.Transform.apply_to_vectors])
@pytest.mark.parametrize('transformation', ['scale', 'translate'])
def test_transform_apply_to_vectors(scale_transform, translate_transform, method, transformation):
    array = np.array((0.0, 0.0, 1.0))

    if transformation == 'scale':
        trans = scale_transform
        expected = array * SCALE
    else:
        trans = translate_transform
        expected = array

    if method == pv.Transform.apply:
        transformed = method(trans, array, 'vectors')
    else:
        transformed = method(trans, array)
    assert np.allclose(transformed, expected)


@pytest.mark.parametrize('mode', ['active_vectors', 'all_vectors'])
@pytest.mark.parametrize('method', [pv.Transform.apply, pv.Transform.apply_to_dataset])
def test_transform_apply_to_dataset(scale_transform, mode, method):
    vector = np.array(VECTOR, dtype=float)
    mesh = pv.PolyData(vector)
    mesh['vector'] = [vector]

    expected = mesh['vector']
    if mode == 'all_vectors':
        expected = expected * SCALE

    transformed = method(scale_transform, mesh, mode)
    assert np.allclose(transformed['vector'], expected)


@pytest.mark.parametrize('mode', ['replace', 'pre-multiply', 'post-multiply'])
@pytest.mark.parametrize('method', [pv.Transform.apply, pv.Transform.apply_to_actor])
def test_transform_apply_to_actor(scale_transform, translate_transform, mode, method):
    expected_matrix = scale_transform.matrix
    actor = pv.Actor()

    transformed = method(scale_transform, actor, mode)
    assert np.allclose(transformed.user_matrix, expected_matrix)

    # Transform again
    transformed = method(translate_transform, transformed, mode)
    if mode == 'replace':
        expected_matrix = translate_transform.matrix
    else:
        expected_matrix = scale_transform.compose(
            translate_transform, multiply_mode=mode.split('-')[0]
        ).matrix
    assert np.allclose(transformed.user_matrix, expected_matrix)


def test_transform_apply_invalid_mode():
    mesh = pv.PolyData()
    array = np.ndarray(())
    actor = pv.Actor()
    trans = pv.Transform()

    match = (
        "Transformation mode 'points' is not supported for datasets. Mode must be one of\n"
        "['active_vectors', 'all_vectors', None]"
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        trans.apply(mesh, 'points')

    match = (
        "Transformation mode 'all_vectors' is not supported for arrays. Mode must be one of\n"
        "['points', 'vectors', None]"
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        trans.apply(array, 'all_vectors')

    match = (
        "Transformation mode 'vectors' is not supported for actors. Mode must be one of\n"
        "['replace', 'pre-multiply', 'post-multiply', None]"
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        trans.apply(actor, 'vectors')


@pytest.mark.parametrize('attr', ['matrix_list', 'inverse_matrix_list'])
def test_transform_matrix_list(transform, attr):
    matrix_list = getattr(transform, attr)
    assert isinstance(matrix_list, list)
    assert len(matrix_list) == 0
    assert transform.n_transformations == 0

    transform.scale(SCALE)
    matrix_list = getattr(transform, attr)
    assert len(matrix_list) == 1
    assert transform.n_transformations == 1
    assert isinstance(matrix_list[0], np.ndarray)
    assert matrix_list[0].shape == (4, 4)

    transform.rotate([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    matrix_list = getattr(transform, attr)
    assert len(matrix_list) == 2

    identity = transform.matrix_list[0] @ transform.inverse_matrix_list[0]
    assert np.array_equal(identity, np.eye(4))


@pytest.mark.parametrize('point', [None, VECTOR])
def test_transform_set_matrix(point):
    # Create transform using point
    trans = pv.Transform(point=point).scale(SCALE)
    new_matrix = pv.Transform(ROTATION).matrix
    assert not np.allclose(trans.matrix, new_matrix)
    trans.matrix = new_matrix
    assert np.allclose(trans.matrix, new_matrix)


@pytest.fixture
def transformed_actor():
    actor = pv.Actor()
    actor.position = (-0.5, -0.5, 1)
    actor.orientation = (10, 20, 30)
    actor.scale = (1.5, 2, 2.5)
    actor.origin = (2, 1.5, 1)
    actor.user_matrix = pv.array_from_vtkmatrix(actor.GetMatrix())
    return actor


@pytest.mark.parametrize('override_mode', ['pre', 'post'])
@pytest.mark.parametrize('object_mode', ['pre', 'post'])
def test_transform_multiply_mode_override(
    transform, transformed_actor, object_mode, override_mode
):
    # This test validates multiply mode by performing the same transformations
    # applied by `Prop3D` objects and comparing the results
    transform.multiply_mode = object_mode

    # Center data at the origin
    transform.translate(np.array(transformed_actor.origin) * -1, multiply_mode=override_mode)

    # Scale and rotate
    transform.scale(transformed_actor.scale, multiply_mode=override_mode)
    rotation = _orientation_as_rotation_matrix(transformed_actor.orientation)
    transform.rotate(rotation, multiply_mode=override_mode)

    # Move to position
    transform.translate(np.array(transformed_actor.origin), multiply_mode=override_mode)
    transform.translate(transformed_actor.position, multiply_mode=override_mode)

    # Apply user matrix
    transform.compose(transformed_actor.user_matrix, multiply_mode=override_mode)

    # Check result
    transform_matrix = transform.matrix
    actor_matrix = pv.array_from_vtkmatrix(transformed_actor.GetMatrix())
    if override_mode == 'post':
        assert np.allclose(transform_matrix, actor_matrix)
    else:
        # Pre-multiplication produces a totally different result
        assert not np.allclose(transform_matrix, actor_matrix)


def test_transform_multiply_mode(transform):
    assert transform.multiply_mode == 'post'
    transform.multiply_mode = 'pre'
    assert transform.multiply_mode == 'pre'

    transform.post_multiply()
    assert transform.multiply_mode == 'post'
    transform.pre_multiply()
    assert transform.multiply_mode == 'pre'


def test_transform_identity(transform):
    transform.scale(2)
    assert not np.array_equal(transform.matrix, np.eye(4))
    transform.identity()
    assert np.array_equal(transform.matrix, np.eye(4))


def test_transform_init():
    matrix = np.diag((SCALE, SCALE, SCALE, 1))
    transform = Transform(matrix)
    assert np.allclose(transform.matrix, matrix)

    transform = Transform(matrix.tolist())
    assert np.allclose(transform.matrix, matrix)

    transform = Transform(matrix.tolist())
    assert np.array_equal(transform.matrix, matrix)


def test_transform_equivalent_methods():
    def assert_transform_equivalence(tr_a: pv.Transform, tr_b: pv.Transform):
        A = (tr_a * tr_b.inverse_matrix).matrix
        B = np.eye(4)
        assert np.allclose(A, B)
        assert tr_a.n_transformations == tr_b.n_transformations

    # All these transformations should be the same
    tr1 = pv.Transform(ROTATION, point=VECTOR)
    tr2 = pv.Transform(point=VECTOR).rotate(ROTATION)
    tr3 = pv.Transform().rotate(ROTATION, point=VECTOR)
    tr4 = pv.Transform().translate(-np.array(VECTOR)).rotate(ROTATION).translate(VECTOR)

    trans = [tr1, tr2, tr3, tr4]

    for _tr1, _tr2 in itertools.combinations(trans, 2):
        assert_transform_equivalence(_tr1, _tr2)


def test_transform_chain_methods():
    eye3 = np.eye(3)
    eye4 = np.eye(4)
    ones = (1, 1, 1)
    zeros = (0, 0, 0)
    matrix = (
        Transform()
        .reflect(ones)
        .flip_x()
        .flip_y()
        .flip_z()
        .rotate_x(0)
        .rotate_y(0)
        .rotate_z(0)
        .rotate_vector(ones, 0)
        .identity()
        .scale(ones)
        .translate(zeros)
        .rotate(eye3)
        .compose(eye4)
        .invert()
        .post_multiply()
        .pre_multiply()
        .matrix
    )
    assert np.array_equal(matrix, eye4)


def test_transform_mul():
    scale = Transform().scale(SCALE)
    translate = Transform().translate(VECTOR)

    transform = pv.Transform().post_multiply().translate(VECTOR).scale(SCALE)
    transform_add = translate * scale
    assert np.array_equal(transform_add.matrix, transform.matrix)

    # Validate with numpy matmul
    matrix_numpy = scale.matrix @ translate.matrix
    assert np.array_equal(transform_add.matrix, matrix_numpy)


def test_transform_add():
    transform_base = pv.Transform().post_multiply().scale(SCALE)
    # Translate with `translate` and `+`
    transform_translate = transform_base.copy().translate(VECTOR)
    transform_add = transform_base + VECTOR
    assert np.array_equal(transform_add.matrix, transform_translate.matrix)

    # Test multiply mode override to ensure post-multiply is always used
    transform_add = transform_base.pre_multiply() + VECTOR
    assert np.array_equal(transform_add.matrix, transform_translate.matrix)


def test_transform_radd():
    transform_base = pv.Transform().pre_multiply().scale(SCALE)
    # Translate with `translate` and `+`
    transform_translate = transform_base.copy().translate(VECTOR)
    transform_add = VECTOR + transform_base
    assert np.array_equal(transform_add.matrix, transform_translate.matrix)

    # Test multiply mode override to ensure post-multiply is always used
    transform_add = VECTOR + transform_base.post_multiply()
    assert np.array_equal(transform_add.matrix, transform_translate.matrix)


@pytest.mark.parametrize(
    'other',
    [
        SCALE,
        (SCALE, SCALE, SCALE),
        Transform().scale(SCALE),
        Transform().scale(SCALE).matrix,
    ],
)
def test_transform_mul_other(other):
    transform_base = pv.Transform().post_multiply().translate(VECTOR)
    # Scale with `scale` and `*`
    transform_scale = transform_base.copy().scale(SCALE)
    transform_mul = transform_base * other
    assert np.array_equal(transform_mul.matrix, transform_scale.matrix)

    # Test multiply mode override to ensure post-multiply is always used
    transform_mul = transform_base.pre_multiply() * other
    assert np.array_equal(transform_mul.matrix, transform_scale.matrix)


@pytest.mark.parametrize('scale_factor', [SCALE, (SCALE, SCALE, SCALE)])
def test_transform_rmul(scale_factor):
    transform_base = pv.Transform().pre_multiply().translate(VECTOR)
    # Scale with `scale` and `*`
    transform_scale = transform_base.copy().scale(scale_factor)
    transform_mul = scale_factor * transform_base
    assert np.array_equal(transform_mul.matrix, transform_scale.matrix)

    # Test multiply mode override to ensure pre-multiply is always used
    transform_scale = transform_base.copy().scale(scale_factor)
    transform_mul = scale_factor * transform_base.post_multiply()
    assert np.array_equal(transform_mul.matrix, transform_scale.matrix)


def test_transform_add_raises():
    match = (
        "Unsupported operand value(s) for +: 'Transform' and 'int'\n"
        'The right-side argument must be a length-3 vector.'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.Transform() + 1

    match = (
        "Unsupported operand type(s) for +: 'Transform' and 'dict'\n"
        'The right-side argument must be a length-3 vector.'
    )
    with pytest.raises(TypeError, match=re.escape(match)):
        pv.Transform() + {}


def test_transform_radd_raises():
    match = (
        "Unsupported operand value(s) for +: 'int' and 'Transform'\n"
        'The left-side argument must be a length-3 vector.'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        1 + pv.Transform()

    match = (
        "Unsupported operand type(s) for +: 'dict' and 'Transform'\n"
        'The left-side argument must be a length-3 vector.'
    )
    with pytest.raises(TypeError, match=re.escape(match)):
        {} + pv.Transform()


def test_transform_rmul_raises():
    match = (
        "Unsupported operand value(s) for *: 'tuple' and 'Transform'\n"
        'The left-side argument must be a single number or a length-3 vector.'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        (1, 2, 3, 4) * pv.Transform()

    match = (
        "Unsupported operand type(s) for *: 'dict' and 'Transform'\n"
        'The left-side argument must be a single number or a length-3 vector.'
    )
    with pytest.raises(TypeError, match=re.escape(match)):
        {} * pv.Transform()


def test_transform_mul_raises():
    match = (
        "Unsupported operand value(s) for *: 'Transform' and 'tuple'\n"
        'The right-side argument must be a single number or a length-3 vector '
        'or have 3x3 or 4x4 shape.'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        pv.Transform() * (1, 2, 3, 4)

    match = (
        "Unsupported operand type(s) for *: 'Transform' and 'dict'\n"
        'The right-side argument must be transform-like.'
    )
    with pytest.raises(TypeError, match=re.escape(match)):
        pv.Transform() * {}


@pytest.mark.parametrize('multiply_mode', ['pre', 'post'])
def test_transform_copy(multiply_mode):
    t1 = Transform().scale(SCALE)
    t1.multiply_mode = multiply_mode
    t1.point = (1, 2, 3)
    t1.check_finite = False
    t2 = t1.copy()
    assert np.array_equal(t1.matrix, t2.matrix)
    assert t1 is not t2
    assert t2.multiply_mode == t1.multiply_mode
    assert t2.point == t1.point
    assert t2.check_finite == t1.check_finite

    # The copy composes about the same point and validates the same way
    assert np.array_equal(t1.scale(SCALE).matrix, t2.scale(SCALE).matrix)
    t2.compose(np.diag([1.0, np.nan, 1.0, 1.0]))


@pytest.mark.parametrize(
    ('operation', 'expected'),
    [
        (lambda t: t * 2, lambda t: t.copy().scale(2)),
        (lambda t: 2 * t, lambda t: t.copy().scale(2, multiply_mode='pre')),
        (lambda t: t + (1, 2, 3), lambda t: t.copy().translate((1, 2, 3))),  # noqa: RUF005
        (lambda t: (1, 2, 3) + t, lambda t: t.copy().translate((1, 2, 3), multiply_mode='pre')),  # noqa: RUF005
    ],
    ids=['mul', 'rmul', 'add', 'radd'],
)
def test_transform_operators_compose_about_the_origin(operation, expected):
    with_point = Transform(point=(1, 2, 3))
    without_point = Transform()

    actual = operation(with_point)

    assert np.array_equal(actual.matrix, operation(without_point).matrix)
    assert np.array_equal(actual.matrix, expected(without_point).matrix)
    assert actual.n_transformations == 1


def test_transform_repr(transform):
    def _repr_no_first_line(trans):
        return '\n'.join(repr(trans).split('\n')[1:])

    # Test compact format with no unnecessary spacing
    repr_ = _repr_no_first_line(transform)
    assert repr_ == (
        '  Num Transformations: 0\n'
        '  Matrix:  [[1., 0., 0., 0.],\n'
        '            [0., 1., 0., 0.],\n'
        '            [0., 0., 1., 0.],\n'
        '            [0., 0., 0., 1.]]'
    )

    # Test with floats which have many decimals
    transform.compose(pv.transformations.axis_angle_rotation((0, 0, 1), 45))
    repr_ = _repr_no_first_line(transform)
    assert repr_ == (
        '  Num Transformations: 1\n'
        '  Matrix:  [[ 0.70710678, -0.70710678,  0.        ,  0.        ],\n'
        '            [ 0.70710678,  0.70710678,  0.        ,  0.        ],\n'
        '            [ 0.        ,  0.        ,  1.        ,  0.        ],\n'
        '            [ 0.        ,  0.        ,  0.        ,  1.        ]]'
    )


values = (0.1, 0.2, 0.3)
SHEAR = np.eye(3)
SHEAR[0, 1] = values[0]
SHEAR[1, 0] = values[0]
SHEAR[0, 2] = values[1]
SHEAR[2, 0] = values[1]
SHEAR[1, 2] = values[2]
SHEAR[2, 1] = values[2]


def test_transform_shear_matrix(transform):
    assert not transform.has_shear
    transform.compose(SHEAR)
    assert transform.has_shear
    assert np.allclose(transform.shear_matrix, SHEAR)


@pytest.mark.parametrize('do_shear', [True, False])
@pytest.mark.parametrize('do_scale', [True, False])
@pytest.mark.parametrize('do_reflection', [True, False])
@pytest.mark.parametrize('do_rotate', [True, False])
@pytest.mark.parametrize('do_translate', [True, False])
def test_transform_decompose(
    transform, do_shear, do_scale, do_reflection, do_rotate, do_translate
):
    if do_shear:
        transform.compose(SHEAR)
    if do_scale:
        transform.scale(VECTOR)
    if do_reflection:
        transform.scale(-1)
    if do_rotate:
        transform.rotate(ROTATION)
    if do_translate:
        transform.translate(VECTOR)

    T, R, N, S, K = transform.decompose()

    assert isinstance(T, np.ndarray)
    assert isinstance(R, np.ndarray)
    assert isinstance(N, np.ndarray)
    assert isinstance(S, np.ndarray)
    assert isinstance(K, np.ndarray)

    expected_translation = VECTOR if do_translate else np.zeros((3,))
    expected_rotation = ROTATION if do_rotate else np.eye(3)
    expected_reflection = -1 if do_reflection else 1
    expected_scale = VECTOR if do_scale else np.ones((3,))
    expected_shear = SHEAR if do_shear else np.eye(3)

    # Test decomposed translation and reflection always matches input exactly
    assert np.allclose(T, expected_translation)
    assert np.allclose(N, expected_reflection)
    # Test rotation, scale, and shear always matches input exactly unless
    # scale and shear and both specified
    is_exact_decomposition = not (do_scale and do_shear)
    assert np.allclose(R, expected_rotation) == is_exact_decomposition
    assert np.allclose(S, expected_scale) == is_exact_decomposition
    assert np.allclose(K, expected_shear) == is_exact_decomposition

    # Test composition from decomposed elements matches input
    T, R, N, S, K = transform.decompose(homogeneous=True)
    recomposed = pv.Transform([T, R, N, S, K], multiply_mode='pre')
    assert np.allclose(recomposed.matrix, transform.matrix)


@pytest.mark.parametrize('homogeneous', [True, False])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_transform_decompose_dtype(dtype, homogeneous):
    matrix = np.eye(4).astype(dtype)
    T, R, N, S, K = transformations.decomposition(matrix, homogeneous=homogeneous)
    assert np.issubdtype(T.dtype, dtype)
    assert np.issubdtype(R.dtype, dtype)
    assert np.issubdtype(N.dtype, dtype)
    assert np.issubdtype(S.dtype, dtype)
    assert np.issubdtype(K.dtype, dtype)


@pytest.mark.parametrize(
    ('representation', 'args', 'expected_type', 'expected_shape'),
    [
        (None, (), Rotation, None),
        ('quat', (), np.ndarray, (4,)),
        ('matrix', (), np.ndarray, (3, 3)),
        ('rotvec', (), np.ndarray, (3,)),
        ('mrp', (), np.ndarray, (3,)),
        ('euler', ('xyz',), np.ndarray, (3,)),
        ('davenport', (np.eye(3), 'extrinsic'), np.ndarray, (3,)),
    ],
)
def test_transform_as_rotation(representation, args, expected_type, expected_shape):
    out = pv.Transform().as_rotation(representation, *args)
    assert isinstance(out, expected_type)
    if expected_shape:
        assert out.shape == expected_shape


@pytest.mark.parametrize(
    ('event', 'expected'),
    [
        ('end', _vtk.vtkCommand.EndInteractionEvent),
        ('start', _vtk.vtkCommand.StartInteractionEvent),
        ('always', _vtk.vtkCommand.InteractionEvent),
        (_vtk.vtkCommand.InteractionEvent,) * 2,
        (_vtk.vtkCommand.EndInteractionEvent,) * 2,
        (_vtk.vtkCommand.StartInteractionEvent,) * 2,
    ],
)
def test_parse_interaction_event(
    event: str | _vtk.vtkCommand.EventIds,
    expected: _vtk.vtkCommand.EventIds,
):
    assert _parse_interaction_event(event) == expected


def test_parse_interaction_event_raises_str():
    with pytest.raises(
        ValueError,
        match=r'Expected.*start.*end.*always.*foo was given',
    ):
        _parse_interaction_event('foo')


def test_parse_interaction_event_raises_wrong_type():
    with pytest.raises(
        TypeError,
        match=r'.*either a str or.*vtk.vtkCommand.EventIds.*int.* was given',
    ):
        _parse_interaction_event(1)


def test_classproperty():
    magic_number = 42

    class Foo:
        @_classproperty
        def prop(cls):  # noqa: N805
            return magic_number

    assert Foo.prop == magic_number
    assert Foo().prop == magic_number

    with pytest.raises(TypeError, match='object is not callable'):
        Foo.prop()
    with pytest.raises(TypeError, match='object is not callable'):
        Foo().prop()


@pytest.fixture
def modifies_verbosity():
    initial_verbosity = _vtk.vtkLogger.GetCurrentVerbosityCutoff()
    yield
    _vtk.vtkLogger.SetStderrVerbosity(initial_verbosity)


@pytest.mark.usefixtures('modifies_verbosity')
@pytest.mark.parametrize(
    'verbosity',
    [
        'off',
        'error',
        'warning',
        'info',
        'max',
    ],
)
def test_vtk_verbosity_context(verbosity):
    initial_verbosity = _vtk.vtkLogger.VERBOSITY_OFF
    _vtk.vtkLogger.SetStderrVerbosity(initial_verbosity)
    with pv.vtk_verbosity(verbosity):
        ...
    assert _vtk.vtkLogger.GetCurrentVerbosityCutoff() == initial_verbosity


@pytest.mark.usefixtures('modifies_verbosity')
def test_vtk_verbosity_nested_context():
    LEVEL1 = 'off'
    LEVEL2 = 'error'
    LEVEL3 = 'warning'
    with pv.vtk_verbosity(LEVEL1):
        with pv.vtk_verbosity(LEVEL2):
            with pv.vtk_verbosity(LEVEL3):
                assert pv.vtk_verbosity() == LEVEL3
            assert pv.vtk_verbosity() == LEVEL2
        assert pv.vtk_verbosity() == LEVEL1


@pytest.mark.usefixtures('modifies_verbosity')
def test_vtk_verbosity_no_context():
    match = re.escape('State must be set before using it as a context manager.')
    with pytest.raises(ValueError, match=match):
        with pv.vtk_verbosity:
            ...

    # Use context normally
    with pv.vtk_verbosity('off'):
        ...

    # Test again to check reset after use
    with pytest.raises(ValueError, match=match):
        with pv.vtk_verbosity:
            ...


@pytest.mark.usefixtures('modifies_verbosity')
def test_vtk_verbosity_set_get():
    assert _vtk.vtkLogger.GetCurrentVerbosityCutoff() != _vtk.vtkLogger.VERBOSITY_OFF
    pv.vtk_verbosity('off')
    assert pv.vtk_verbosity() == 'off'
    assert _vtk.vtkLogger.GetCurrentVerbosityCutoff() == _vtk.vtkLogger.VERBOSITY_OFF

    # Set this to an invalid state with vtk methods
    _vtk.vtkLogger.SetStderrVerbosity(_vtk.vtkLogger.VERBOSITY_1)
    with pytest.raises(ValueError, match="state '1' is not valid"):
        pv.vtk_verbosity()


def test_vtk_verbosity_logging_disabled():
    # VTK built with VTK_ENABLE_LOGGING=OFF returns -10 (loguru Verbosity_OFF
    # sentinel) from GetCurrentVerbosityCutoff. It must map to 'off', not raise.
    mock_logger = MagicMock()
    mock_logger.GetCurrentVerbosityCutoff.return_value = -10
    with patch.object(_vtk, 'vtkLogger', mock_logger):
        assert pv.vtk_verbosity() == 'off'


@pytest.mark.parametrize('value', ['str', 'invalid'])
def test_vtk_verbosity_invalid_input(value):
    match = re.escape("state must be one of: \n\t('off', 'error', 'warning', 'info', 'max')")
    with pytest.raises(ValueError, match=match):
        with pv.vtk_verbosity(value):
            ...


@pytest.mark.needs_vtk_version(9, 4)
@pytest.mark.skip_vtk_backend('cvista', reason=NO_SNAKE_CASE)
def test_vtk_snake_case():
    assert pv.vtk_snake_case() == 'error'
    match = "The attribute 'information' is defined by VTK and is not part of the PyVista API"

    with pytest.raises(pv.PyVistaAttributeError, match=match):
        _ = pv.PolyData().information

    pv.vtk_snake_case('allow')
    assert pv.vtk_snake_case() == 'allow'
    _ = pv.PolyData().information

    with pv.vtk_snake_case('warning'):
        with pytest.warns(RuntimeWarning, match=match):
            _ = pv.PolyData().information


def test_allow_new_attributes():
    match = (
        "Attribute '_?foo' does not exist and cannot be added to class 'PolyData'\nUse "
        '`pyvista.set_new_attribute` or `pyvista.allow_new_attributes` to set new attributes.'
    )

    def set_private():
        _ = pv.PolyData()._foo = 42

    def set_public():
        _ = pv.PolyData().foo = 42

    pv.allow_new_attributes(False)
    assert pv.allow_new_attributes() is False
    with pytest.raises(pv.PyVistaAttributeError, match=match):
        set_private()
    with pytest.raises(pv.PyVistaAttributeError, match=match):
        set_public()

    pv.allow_new_attributes('private')
    assert pv.allow_new_attributes() == 'private'
    set_private()
    with pytest.raises(pv.PyVistaAttributeError, match=match):
        set_public()

    pv.allow_new_attributes(True)
    assert pv.allow_new_attributes() is True
    set_private()
    set_public()


@pytest.mark.skipif(
    not HAS_RUNTIME_SMP_BACKEND_SELECTION,
    reason='Requires runtime SMP backend selection support in VTK.',
)
def test_enable_smp_tools_default_backend(reset_smp_tools):  # noqa: ARG001
    _vtk.vtkSMPTools.SetBackend('Sequential')
    _vtk.vtkSMPTools.Initialize(1)

    pv.enable_smp_tools()

    assert _vtk.vtkSMPTools.GetBackend() == 'STDThread'
    assert _vtk.vtkSMPTools.GetEstimatedNumberOfThreads() >= 1


@pytest.mark.skipif(
    not HAS_RUNTIME_SMP_BACKEND_SELECTION,
    reason='Requires runtime SMP backend selection support in VTK.',
)
def test_enable_smp_tools_sets_threads(reset_smp_tools):  # noqa: ARG001
    pv.enable_smp_tools(n_threads=2)

    assert _vtk.vtkSMPTools.GetBackend() == 'STDThread'
    assert _vtk.vtkSMPTools.GetEstimatedNumberOfThreads() == 2

    pv.enable_smp_tools(n_threads=3.0)
    assert _vtk.vtkSMPTools.GetEstimatedNumberOfThreads() == 3


@pytest.mark.parametrize(
    ('kwargs', 'error_type', 'match'),
    [
        ({'backend': 'invalid'}, ValueError, 'Invalid SMP backend'),
        ({'backend': 1}, TypeError, '`backend` must be a string.'),
        ({'n_threads': 0}, ValueError, 'n_threads values must all be greater than or equal to 1'),
        ({'n_threads': 1.5}, ValueError, 'n_threads must have integer-like values'),
        ({'n_threads': True}, TypeError, 'n_threads must have real numbers'),
    ],
)
def test_enable_smp_tools_invalid_input(kwargs, error_type, match):
    with pytest.raises(error_type, match=re.escape(match)):
        pv.enable_smp_tools(**kwargs)


def test_enable_smp_tools_unsupported_vtk_build(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(misc, '_vtk', SimpleNamespace())

    match = 'This VTK build does not support runtime SMP backend selection.'
    with pytest.raises(RuntimeError, match=re.escape(match)):
        pv.enable_smp_tools()


@pytest.mark.skipif(
    not HAS_RUNTIME_SMP_BACKEND_SELECTION,
    reason='Requires runtime SMP backend selection support in VTK.',
)
def test_enable_smp_tools_context_manager_restores_state(reset_smp_tools):  # noqa: ARG001
    _vtk.vtkSMPTools.SetBackend('Sequential')
    _vtk.vtkSMPTools.Initialize(1)

    with pv.enable_smp_tools(n_threads=2):
        assert _vtk.vtkSMPTools.GetBackend() == 'STDThread'
        assert _vtk.vtkSMPTools.GetEstimatedNumberOfThreads() == 2

    assert _vtk.vtkSMPTools.GetBackend() == 'Sequential'
    assert _vtk.vtkSMPTools.GetEstimatedNumberOfThreads() == 1


@pytest.mark.skipif(
    not HAS_RUNTIME_SMP_BACKEND_SELECTION,
    reason='Requires runtime SMP backend selection support in VTK.',
)
def test_enable_smp_tools_context_manager_restores_on_exception(reset_smp_tools):  # noqa: ARG001
    _vtk.vtkSMPTools.SetBackend('Sequential')
    _vtk.vtkSMPTools.Initialize(1)

    msg = 'boom'
    with pytest.raises(RuntimeError, match=msg), pv.enable_smp_tools(n_threads=2):
        raise RuntimeError(msg)

    assert _vtk.vtkSMPTools.GetBackend() == 'Sequential'
    assert _vtk.vtkSMPTools.GetEstimatedNumberOfThreads() == 1


@pytest.mark.skipif(
    not HAS_RUNTIME_SMP_BACKEND_SELECTION,
    reason='Requires runtime SMP backend selection support in VTK.',
)
def test_enable_smp_tools_context_manager_nested(reset_smp_tools):  # noqa: ARG001
    # vtkSMPTools clamps the requested count to the runner's hardware concurrency,
    # so keep the requested counts within whatever the machine actually has.
    available = os.cpu_count() or 1
    outer_threads = min(2, available)
    inner_threads = min(4, available)

    _vtk.vtkSMPTools.SetBackend('Sequential')
    _vtk.vtkSMPTools.Initialize(1)

    with pv.enable_smp_tools(n_threads=outer_threads):
        assert _vtk.vtkSMPTools.GetEstimatedNumberOfThreads() == outer_threads
        with pv.enable_smp_tools(n_threads=inner_threads):
            assert _vtk.vtkSMPTools.GetEstimatedNumberOfThreads() == inner_threads
        assert _vtk.vtkSMPTools.GetEstimatedNumberOfThreads() == outer_threads

    assert _vtk.vtkSMPTools.GetBackend() == 'Sequential'
    assert _vtk.vtkSMPTools.GetEstimatedNumberOfThreads() == 1


def test_enable_smp_tools_restores_state_on_unavailable_backend(
    monkeypatch: pytest.MonkeyPatch,
):
    state = {'backend': 'Sequential', 'threads': 3}

    def get_backend() -> str:
        return state['backend']

    def get_estimated_number_of_threads() -> int:
        return state['threads']

    def initialize(n_threads: int = 0) -> None:
        state['threads'] = n_threads or 8

    def set_backend(backend: str) -> bool:
        if backend == 'TBB':
            state['backend'] = 'STDThread'
            return False
        state['backend'] = backend
        return True

    fake_smp_tools = SimpleNamespace(
        GetBackend=get_backend,
        GetEstimatedNumberOfThreads=get_estimated_number_of_threads,
        Initialize=initialize,
        SetBackend=set_backend,
    )
    monkeypatch.setattr(misc, '_vtk', SimpleNamespace(vtkSMPTools=fake_smp_tools))

    match = 'The requested SMP backend `tbb` is not available in this VTK build.'
    with pytest.raises(RuntimeError, match=re.escape(match)):
        pv.enable_smp_tools('tbb')

    assert get_backend() == 'Sequential'
    assert get_estimated_number_of_threads() == 3


T = TypeVar('T')


def _create_state_manager_subclass(arg1, arg2=None, sub_subclass=False):
    if arg2 is not None:

        class MyState(_StateManager[arg1, arg2]):
            @property
            def _state(self): ...

            @_state.setter
            def _state(self, state): ...
    else:

        class MyState(_StateManager[arg1]):
            @property
            def _state(self): ...

            @_state.setter
            def _state(self, state): ...

    if sub_subclass:

        class MyState2(MyState):
            pass

        return MyState2
    return MyState


@pytest.mark.parametrize('arg', [T, int, Literal, TypeVar, [int, float], [[int], [float]]])
def test_state_manager_invalid_type_arg(arg):
    if isinstance(arg, Iterable):
        cls = _create_state_manager_subclass(*arg)
    else:
        cls = _create_state_manager_subclass(arg)

    match = (
        'Type argument for subclasses must be a single non-empty Literal with all '
        'state options provided.'
    )
    with pytest.raises(TypeError, match=match):
        cls()


def test_state_manager_sub_subclass():
    options = Literal['on', 'off']
    cls = _create_state_manager_subclass(options, sub_subclass=True)
    manager = cls()
    manager('on')
    assert manager._valid_states == get_args(options)


@pytest.mark.parametrize(
    'cell_type',
    [pv.CellType.TRIANGLE, int(pv.CellType.TRIANGLE), 'triangle', 'TRIANGLE'],
)
def test_cell_quality_info(cell_type):
    measure = 'area'
    info = pv.cell_quality_info(cell_type, measure)
    assert isinstance(info, CellQualityInfo)
    assert info.cell_type == pv.CellType.TRIANGLE
    assert info.quality_measure == measure


CELL_QUALITY_IDS = [f'{info.cell_type.name}-{info.quality_measure}' for info in _CELL_QUALITY_INFO]


def _compute_unit_cell_quality(
    info: CellQualityInfo,
    null_value=-42.42,
    coincident: Literal['all', 'single', False] = False,
):
    example_name = _CELL_TYPE_INFO[info.cell_type.name].example
    cell_mesh = getattr(ex.cells, example_name)()
    if coincident == 'all':
        cell_mesh.points[:] = 0.0
    elif coincident == 'single':
        cell_mesh.points[1] = cell_mesh.points[0]
    qual = cell_mesh.cell_quality(info.quality_measure, null_value=null_value)
    return qual.active_scalars[0]


def xfail_wedge_negative_volume(info):
    """Xfail the wedge volume measure, which VTK reports as negative before 9.6."""
    if (
        pv.vtk_version_info < (9, 6)
        and info.cell_type == pv.CellType.WEDGE
        and info.quality_measure == 'volume'
    ):
        pytest.xfail(
            'vtkWedge returns negative volume, see https://gitlab.kitware.com/vtk/vtk/-/issues/19643'
        )


def xfail_distortion_returns_one(info):
    if (
        info.cell_type in [pv.CellType.TRIANGLE, pv.CellType.TETRA]
        and info.quality_measure == 'distortion'
    ):
        pytest.xfail(
            'Distortion always returns one, see https://gitlab.kitware.com/vtk/vtk/-/issues/19646.'
        )


@parametrize('info', _CELL_QUALITY_INFO, ids=CELL_QUALITY_IDS)
def test_cell_quality_info_unit_cell_value(info):
    """Test that the measure is valid for the cell type and matches the reported value."""
    null_value = -1
    qual_value = _compute_unit_cell_quality(info, null_value)
    if np.isclose(qual_value, null_value):  # pragma: no cover -- failure path
        pytest.fail(
            f'Measure {info.quality_measure!r} is not valid for cell type {info.cell_type.name!r}'
        )

    xfail_wedge_negative_volume(info)

    assert np.isclose(qual_value, info.unit_cell_value)


def _replace_range_infinity(rng):
    rng = list(rng)
    lower, upper = rng
    if lower == -float('inf'):
        rng[0] = np.finfo(lower).min
    if upper == float('inf'):
        rng[1] = np.finfo(upper).max
    return rng


@parametrize('info', _CELL_QUALITY_INFO, ids=CELL_QUALITY_IDS)
def test_cell_quality_info_ranges(info):
    """Test that each range contains the next, and the unit cell value is acceptable."""
    acceptable_range = _replace_range_infinity(info.acceptable_range)
    normal_range = _replace_range_infinity(info.normal_range)
    full_range = _replace_range_infinity(info.full_range)

    assert normal_range[0] <= acceptable_range[0]
    assert normal_range[1] >= acceptable_range[1]
    assert full_range[0] <= normal_range[0]
    assert full_range[1] >= normal_range[1]

    assert info.unit_cell_value >= info.acceptable_range[0]
    assert info.unit_cell_value <= info.acceptable_range[1]


@parametrize('info', _CELL_QUALITY_INFO, ids=CELL_QUALITY_IDS)
def test_cell_quality_info_degenerate_cell(info):
    # Some cells / measures have bugs and return invalid values and are expected to fail
    xfail_distortion_returns_one(info)

    # Compare non-generate cell with degenerate cell with coincident point(s)
    unit_cell_quality = _compute_unit_cell_quality(info, coincident=False)
    all_coincident_quality = _compute_unit_cell_quality(info, coincident='all')
    single_coincident_quality = _compute_unit_cell_quality(info, coincident='single')

    # Quality must differ in at least one of the degeneracy cases
    assert (not np.isclose(unit_cell_quality, all_coincident_quality)) or (
        not np.isclose(unit_cell_quality, single_coincident_quality)
    )


def test_cell_quality_info_raises():
    match = re.escape(
        "Cell quality info is not available for cell type 'QUADRATIC_EDGE'. Valid options are:\n"
        "['TRIANGLE', 'QUAD', 'TETRA', 'HEXAHEDRON', 'PYRAMID', 'WEDGE']"
    )
    with pytest.raises(ValueError, match=match):
        pv.cell_quality_info(pv.CellType.QUADRATIC_EDGE, 'area')
    with pytest.raises(ValueError, match=match):
        pv.cell_quality_info(pv.CellType.QUADRATIC_EDGE.name, 'area')

    match = re.escape(
        "Cell quality info is not available for 'TRIANGLE' measure 'volume'. Valid options are:\n"
        "['area', 'aspect_ratio', 'aspect_frobenius', 'condition', 'distortion', "
        "'max_angle', 'min_angle', 'scaled_jacobian', 'radius_ratio', 'shape', 'shape_and_size']"
    )
    with pytest.raises(ValueError, match=match):
        pv.cell_quality_info(pv.CellType.TRIANGLE, 'volume')


@pytest.mark.needs_vtk_version(9, 4)
@pytest.mark.skip_vtk_backend('cvista', reason=NO_SNAKE_CASE)
def test_is_vtk_attribute():
    assert is_vtk_attribute(pv.ImageData(), 'GetCells')
    assert is_vtk_attribute(pv.UnstructuredGrid(), 'GetCells')

    assert is_vtk_attribute(pv.ImageData(), 'cells')
    assert not is_vtk_attribute(pv.UnstructuredGrid(), 'cells')

    assert not is_vtk_attribute(pv.ImageData, 'foo')


@pytest.mark.parametrize('obj', [pv.ImageData(), pv.ImageData])
@pytest.mark.needs_vtk_version(9, 4)
def test_is_vtk_attribute_input_type(obj):
    assert is_vtk_attribute(obj, 'GetDimensions')


warnings.simplefilter('always')


@pytest.mark.parametrize('version', [(0, 49, 0), (0, 50, 'dev0'), (0, 50, 'dev1')])
def test_deprecate_positional_args_before_deadline(monkeypatch, version):
    monkeypatch.setattr(_version, 'version_info', version)

    @_deprecate_positional_args(version=(0, 50))
    def foo(bar):
        return bar

    with pytest.warns(pv.PyVistaDeprecationWarning, match='From version 0\\.50,'):
        assert foo(True) is True


@pytest.mark.parametrize('version', [(0, 50, '0rc1'), (0, 50, 0), (0, 51, 'dev0')])
def test_deprecate_positional_args_at_deadline(monkeypatch, version):
    monkeypatch.setattr(_version, 'version_info', version)

    with pytest.raises(RuntimeError, match='Positional arguments are no longer allowed'):

        @_deprecate_positional_args(version=(0, 50))
        def foo(bar): ...


def test_deprecate_positional_args_error_messages():
    # Test single arg
    @_deprecate_positional_args
    def foo(bar): ...

    match = (
        "Argument 'bar' must be passed as a keyword argument to function "
        "'test_deprecate_positional_args_error_messages.<locals>.foo'.\n"
        'From version 0.50, passing this as a positional argument will result in a TypeError.'
    )
    with pytest.warns(pv.PyVistaDeprecationWarning, match=match):
        foo(True)

    # Test many args
    @_deprecate_positional_args(version=(1, 2))
    def foo(bar, baz): ...

    match = (
        "Arguments 'bar', 'baz' must be passed as keyword arguments to function "
        "'test_deprecate_positional_args_error_messages.<locals>.foo'.\n"
        'From version 1.2, passing these as positional arguments will result in a TypeError.'
    )
    with pytest.warns(pv.PyVistaDeprecationWarning, match=match):
        foo(True, True)


def test_deprecate_positional_args_call_site_and_extra_args():
    @_deprecate_positional_args(version=(1, 2))
    def foo(bar, baz): ...

    # The warning names this file as the call site
    match = rf'\n{re.escape(Path(__file__).as_posix())}:\d+: Arguments'
    with pytest.warns(pv.PyVistaDeprecationWarning, match=match):
        foo(True, True)

    # Too many positional arguments still warn, then raise from the function itself
    with pytest.warns(pv.PyVistaDeprecationWarning, match=match), pytest.raises(TypeError):
        foo(True, True, True)


def test_deprecate_positional_args_call_site_no_frame(mocker: MockerFixture):
    @_deprecate_positional_args(version=(1, 2))
    def foo(bar, baz): ...

    mocker.patch('inspect.currentframe', return_value=None)
    with pytest.warns(pv.PyVistaDeprecationWarning, match=r'\n<unknown>: Arguments'):
        foo(True, True)


def test_deprecate_positional_args_post_deprecation():
    match = (
        r'Positional arguments are no longer allowed in '
        r"'test_deprecate_positional_args_post_deprecation.<locals>.foo'\.\n"
        r'Update the function signature at:\n'
        r'.*test_utilities\.py:\d+ to enforce keyword-only args:\n'
        r'    test_deprecate_positional_args_post_deprecation.<locals>.foo\(bar, \*, baz\)\n'
        r"and remove the '_deprecate_positional_args' decorator\."
    )
    with pytest.raises(RuntimeError, match=match):

        @_deprecate_positional_args(allowed=['bar'], version=(0, 46))
        def foo(bar, baz): ...

    match = 'foo(*, bar, baz, ham, ...)'
    with pytest.raises(RuntimeError, match=re.escape(match)):

        @_deprecate_positional_args(version=(0, 46))
        def foo(bar, baz, ham, eggs): ...

    match = 'foo(self, *, bar, baz, ham, ...)'
    with pytest.raises(RuntimeError, match=re.escape(match)):

        class Foo:
            @_deprecate_positional_args(version=(0, 46))
            def foo(self, bar, baz, ham, eggs): ...


def test_deprecate_positional_args_allowed():
    # Test single allowed
    @_deprecate_positional_args(allowed=['bar'])
    def foo(bar, baz):
        return bar, baz

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert foo(True, baz=False) == (True, False)
    with pytest.warns(pv.PyVistaDeprecationWarning):
        assert foo(True, False) == (True, False)

    # An allowed argument that is not first still leaves the ones before it deprecated
    @_deprecate_positional_args(allowed=['baz'])
    def qux(bar, baz):
        return bar, baz

    with pytest.warns(pv.PyVistaDeprecationWarning):
        assert qux(True, baz=False) == (True, False)

    # Too many allowed args
    match = (
        "In decorator '_deprecate_positional_args' for function "
        "'test_deprecate_positional_args_allowed.<locals>.foo':\n"
        f'A maximum of {_MAX_POSITIONAL_ARGS} positional arguments are allowed.\n'
        "Got 6: ['bar', 'baz', 'qux', 'ham', 'eggs', 'cats']"
    )
    with pytest.raises(ValueError, match=re.escape(match)):

        @_deprecate_positional_args(allowed=['bar', 'baz', 'qux', 'ham', 'eggs', 'cats'])
        def foo(bar, baz, qux, ham, eggs, cats): ...

    # Test invalid allowed
    match = (
        "Allowed positional argument 'invalid' in decorator '_deprecate_positional_args'\n"
        'is not a parameter of '
        "function 'test_deprecate_positional_args_allowed.<locals>.foo'."
    )
    with pytest.raises(ValueError, match=re.escape(match)):

        @_deprecate_positional_args(allowed=['invalid'])
        def foo(bar): ...

    match = (
        "In decorator '_deprecate_positional_args' for function "
        "'test_deprecate_positional_args_allowed.<locals>.foo':\n"
        "Allowed arguments must be a list, got <class 'str'>."
    )
    with pytest.raises(TypeError, match=re.escape(match)):

        @_deprecate_positional_args(allowed='invalid')
        def foo(bar): ...

    # Test invalid order
    match = (
        "The `allowed` list ['b', 'a'] in decorator '_deprecate_positional_args' "
        'is not in the\nsame order as the parameters in '
        "'test_deprecate_positional_args_allowed.<locals>.foo'.\n"
        "Expected order: ['a', 'b']."
    )
    with pytest.raises(ValueError, match=re.escape(match)):

        @_deprecate_positional_args(allowed=['b', 'a'])
        def foo(a, b, c): ...

    # Test not already kwonly
    match = (
        "Parameter 'b' in decorator '_deprecate_positional_args' is already keyword-only\n"
        'and should be removed from the allowed list.'
    )
    with pytest.raises(ValueError, match=match):

        @_deprecate_positional_args(allowed=['a', 'b'])
        def foo(a, *, b): ...


def test_deprecate_positional_args_n_allowed():
    n_allowed = 4
    assert n_allowed > _MAX_POSITIONAL_ARGS

    @_deprecate_positional_args(allowed=['a', 'b', 'c', 'd'], n_allowed=4)
    def foo(a, b, c, d, e=True): ...

    match = (
        "In decorator '_deprecate_positional_args' for function "
        "'test_deprecate_positional_args_n_allowed.<locals>.foo':\n"
        '`n_allowed` must be greater than 3 for it to be useful.'
    )
    with pytest.raises(ValueError, match=re.escape(match)):

        @_deprecate_positional_args(allowed=['a', 'b', 'c'], n_allowed=_MAX_POSITIONAL_ARGS)
        def foo(a, b, c): ...


def test_deprecate_positional_args_class_methods():
    # Test that 'cls' and 'self' args do not cause problems
    class Foo:
        @classmethod
        @_deprecate_positional_args
        def foo_classmethod(cls, bar=None): ...

        @_deprecate_positional_args
        def foo_method(self, bar=None): ...

    obj = Foo()
    obj.foo_method()
    obj.foo_classmethod()


def test_deprecate_positional_args_decorator_not_needed():
    match = (
        "Function 'test_deprecate_positional_args_decorator_not_needed.<locals>.Foo.foo' has 0 "
        'positional arguments, which is less than or equal to the\nmaximum number of allowed '
        f'positional arguments ({_MAX_POSITIONAL_ARGS}).\n'
        f'This decorator is not necessary and can be removed.'
    )
    with pytest.raises(RuntimeError, match=re.escape(match)):

        class Foo:
            @classmethod
            @_deprecate_positional_args
            def foo(cls, *, bar=None): ...

    with pytest.raises(RuntimeError, match=re.escape(match)):

        class Foo:
            @_deprecate_positional_args
            def foo(self, *, bar=None): ...

    match = (
        f"Function 'test_deprecate_positional_args_decorator_not_needed.<locals>.foo' has 3 "
        f'positional arguments, which is less than or equal to the\nmaximum number of allowed '
        f'positional arguments ({_MAX_POSITIONAL_ARGS}).\n'
        f'This decorator is not necessary and can be removed.'
    )
    with pytest.raises(RuntimeError, match=re.escape(match)):

        @_deprecate_positional_args(allowed=['a', 'b', 'c'])
        def foo(a, b, c): ...


@pytest.mark.skipif(
    sys.version_info < (3, 11) or sys.platform == 'darwin',
    reason='Requires Python 3.11+, path issues on macOS',
)
def test_max_positional_args_matches_pyproject():
    import tomllib

    root = Path(
        os.environ.get('TOX_ROOT', Path(pv.__file__).parents[1])
    )  # to make the test work when pyvista is installed via tox
    pyproject_path = root / 'pyproject.toml'
    with pyproject_path.open('rb') as f:
        pyproject_data = tomllib.load(f)
    expected_value = pyproject_data['tool']['ruff']['lint']['pylint']['max-positional-args']

    assert expected_value == _MAX_POSITIONAL_ARGS


@pytest.mark.parametrize('compression', get_args(_CompressionOptions))
def test_writer_compression(compression):
    writer = pv.XMLUnstructuredGridWriter('', pv.UnstructuredGrid())
    writer.compression = compression
    if compression is None:
        assert writer.writer.GetCompressor() is None
    else:
        compressor = writer.writer.GetCompressor()
        assert compression in str(type(compressor)).lower()


def get_concrete_classes(module, abc):
    """Collect all concrete BaseWriter subclasses"""
    concrete_classes = []
    for obj in vars(module).values():
        if not (inspect.isclass(obj) and issubclass(obj, abc)):
            continue
        # Skip abstract
        try:
            obj()
        except TypeError as e:
            if 'abstract' in repr(e):
                continue
        concrete_classes.append(obj)
    return concrete_classes


WRITER_CLASSES = get_concrete_classes(pv.core.utilities.writer, pv.BaseWriter)


def _writer_params():
    """Yield the writer classes."""
    for cls in WRITER_CLASSES:
        yield pytest.param(cls)


READER_CLASSES = get_concrete_classes(pv.core.utilities.reader, pv.BaseReader)


@pytest.mark.parametrize('writer_cls', _writer_params())
def test_writer_data_mode_mixin(writer_cls):
    """Test that classes with an ascii setter have a data_mode property."""
    if writer_cls is pv.HDFWriter and pv.vtk_version_info < (9, 4, 0):
        pytest.xfail('Needs vtk 9.4')
    if not any('ascii' in attr.lower() for attr in dir(_declared_vtk_class(writer_cls))):
        pytest.skip(f'{writer_cls.__name__} does not support ASCII mode, skipping')

    assert _DataFormatMixin in writer_cls.__mro__, f'{writer_cls.__name__} missing DataModeMixin'
    mesh = writer_cls.supported_mesh_types()[0]()

    obj = writer_cls('', mesh)
    assert obj.data_format == 'binary'
    obj.data_format = 'ascii'
    assert obj.data_format == 'ascii'
    obj.data_format = 'binary'
    assert obj.data_format == 'binary'


@pytest.mark.parametrize('cls', [*READER_CLASSES, *WRITER_CLASSES])
def test_fileio_extensions(cls):
    if cls is pv.HDFWriter and pv.vtk_version_info < (9, 4, 0):
        pytest.xfail('Needs vtk 9.4')
    if cls == pv.OpenFOAMReader:
        # These classes are not associated with any extensions
        pytest.xfail()
    assert len(cls.extensions) > 0 or len(cls.extension_patterns) > 0


FILE_FORMATS = [
    fmt for fmt in vars(_file_formats).values() if isinstance(fmt, _file_formats._FileFormat)
]


@pytest.mark.parametrize('cls', [*READER_CLASSES, *WRITER_CLASSES])
def test_fileio_format(cls):
    assert cls._format in FILE_FORMATS
    assert cls.format_description == cls._format.description


@pytest.mark.parametrize('cls', [*READER_CLASSES, *WRITER_CLASSES])
def test_fileio_extensions_match_format(cls):
    if cls is pv.HDFWriter and pv.vtk_version_info < (9, 4, 0):
        pytest.xfail('Needs vtk 9.4')
    if cls is pv.OpenFOAMReader:
        # The format is registered to its parallel subclass
        assert cls.extensions == ()
        return
    assert set(cls.extensions) == set(cls._format.extensions)
    assert cls.extension_patterns == tuple(pattern for _, pattern in cls._format.patterns)


@pytest.mark.parametrize('cls', [*READER_CLASSES, *WRITER_CLASSES])
def test_fileio_docstring_names_format(cls):
    summary = cls.__doc__.strip().splitlines()[0]
    assert f'the {cls.format_description} format' in summary
    for ext in (*cls._format.extensions, *(display for display, _ in cls._format.patterns)):
        assert f'``{ext}``' in summary


def test_file_formats_unique_and_used():
    names = [fmt.description for fmt in FILE_FORMATS]
    assert len(set(names)) == len(names)
    assert {cls._format for cls in [*READER_CLASSES, *WRITER_CLASSES]} == set(FILE_FORMATS)


# VTK writes ImageData, RectilinearGrid and StructuredGrid to VTKHDF from version 9.7
_HDF_GRID_EXTENSIONS = (
    {'.hdf': pv.HDFWriter, '.vtkhdf': pv.HDFWriter} if pv.vtk_version_info >= (9, 7) else {}
)


# Every extension save dispatches on, per mesh type, so dropping or moving one is deliberate
@pytest.mark.parametrize(
    ('mesh_type', 'expected'),
    [
        (
            pv.ImageData,
            {
                '.bmp': pv.BMPWriter,
                '.jpeg': pv.JPEGWriter,
                '.jpg': pv.JPEGWriter,
                '.nii': pv.NIFTIImageWriter,
                '.nii.gz': pv.NIFTIImageWriter,
                '.png': pv.PNGWriter,
                '.pnm': pv.PNMWriter,
                '.tif': pv.TIFFWriter,
                '.tiff': pv.TIFFWriter,
                '.vti': pv.XMLImageDataWriter,
                '.vtk': pv.DataSetWriter,
                **_HDF_GRID_EXTENSIONS,
            },
        ),
        (
            pv.RectilinearGrid,
            {
                '.vtk': pv.RectilinearGridWriter,
                '.vtr': pv.XMLRectilinearGridWriter,
                **_HDF_GRID_EXTENSIONS,
            },
        ),
        (
            pv.StructuredGrid,
            {
                '.vtk': pv.StructuredGridWriter,
                '.vts': pv.XMLStructuredGridWriter,
                **_HDF_GRID_EXTENSIONS,
            },
        ),
        (
            pv.PolyData,
            {
                '.geo': pv.HoudiniPolyDataWriter,
                '.hdf': pv.HDFWriter,
                '.iv': pv.IVWriter,
                '.obj': pv.OBJWriter,
                '.ply': pv.PLYWriter,
                '.stl': pv.STLWriter,
                '.vtk': pv.PolyDataWriter,
                '.vtkhdf': pv.HDFWriter,
                '.vtp': pv.XMLPolyDataWriter,
            },
        ),
        (
            pv.UnstructuredGrid,
            {
                '.case': pv.EnSightWriter,
                '.hdf': pv.HDFWriter,
                '.vtk': pv.UnstructuredGridWriter,
                '.vtkhdf': pv.HDFWriter,
                '.vtu': pv.XMLUnstructuredGridWriter,
            },
        ),
        (
            pv.ExplicitStructuredGrid,
            {'.vtk': pv.UnstructuredGridWriter, '.vtu': pv.XMLUnstructuredGridWriter},
        ),
        (pv.PointSet, {'.txt': pv.SimplePointsWriter, '.xyz': pv.SimplePointsWriter}),
        (
            pv.MultiBlock,
            {
                '.hdf': pv.HDFWriter,
                '.vtkhdf': pv.HDFWriter,
                '.vtm': pv.XMLMultiBlockDataWriter,
                '.vtmb': pv.XMLMultiBlockDataWriter,
            },
        ),
        (
            pv.PartitionedDataSet,
            {
                '.hdf': pv.HDFWriter,
                '.vtkhdf': pv.HDFWriter,
                '.vtpd': pv.XMLPartitionedDataSetWriter,
            },
        ),
    ],
)
def test_writers_snapshot(mesh_type, expected):
    if pv.vtk_version_info < (9, 4):
        expected = {ext: cls for ext, cls in expected.items() if cls is not pv.HDFWriter}
    assert expected == mesh_type._WRITERS


def _writable_test_meshes():
    """Return one small mesh of every type with a writer, keyed by type name."""
    image_data = pv.ImageData(dimensions=(4, 4, 1))
    image_data['data'] = np.arange(image_data.n_points, dtype=np.uint8)
    rectilinear_grid = pv.RectilinearGrid([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    structured_grid = pv.ImageData(dimensions=(3, 3, 3)).cast_to_structured_grid()
    poly_data = pv.Triangle()
    point_set = pv.PointSet(poly_data.points)
    unstructured_grid = ex.cells.Hexahedron()
    explicit_structured_grid = structured_grid.cast_to_explicit_structured_grid()
    multi_block = pv.MultiBlock([poly_data])
    partitioned_data_set = pv.PartitionedDataSet([poly_data])
    meshes = [
        image_data,
        rectilinear_grid,
        structured_grid,
        point_set,
        poly_data,
        unstructured_grid,
        explicit_structured_grid,
        multi_block,
        partitioned_data_set,
    ]
    return {type(mesh).__name__: mesh for mesh in meshes}


def _leaf_sizes(mesh):
    """Return the type and the point and cell counts of a mesh or of each mesh it contains."""
    if isinstance(mesh, (pv.MultiBlock, pv.PartitionedDataSet)):
        return [size for block in mesh for size in _leaf_sizes(block)]
    return [(type(mesh), mesh.n_points, mesh.n_cells)]


def _reads_back(path, mesh):
    """Return whether a written file holds the mesh, for the formats which can be checked."""
    if path.suffix in ('.geo', '.iv'):
        return True  # No reader
    if path.suffix == '.txt':
        return len(np.loadtxt(path, ndmin=2)) == mesh.n_points
    return _leaf_sizes(pv.read(path)) == _leaf_sizes(mesh)


def _writes_file(writer_cls, mesh, directory):
    """Return whether a writer writes a mesh, with no VTK error, to a file which holds it."""
    path = directory / f'{type(mesh).__name__}{writer_cls.extensions[0]}'
    try:
        with pv.VtkErrorCatcher() as catcher:
            writer = writer_cls(path, mesh)
            writer.write()
    except TypeError:  # VTK rejects the input type
        return False
    written = Path(writer.written_path)
    if catcher.events or not written.exists() or written.stat().st_size == 0:
        return False
    return _reads_back(written, mesh)


def _writable_mesh_type_names(writer_cls):
    """Return the names of the mesh types a writer declares."""
    return [mesh_type.__name__ for mesh_type in writer_cls.supported_mesh_types()]


@pytest.mark.skip_vtk_output_check(reason='A writer logs an error for a mesh type it rejects.')
@pytest.mark.parametrize('writer_cls', _writer_params())
def test_writer_writable_mesh_types(writer_cls, tmp_path, monkeypatch):
    """The mesh types a writer declares are the ones it writes and which read back."""
    if writer_cls is pv.HDFWriter and pv.vtk_version_info < (9, 4):
        pytest.skip('Needs vtk 9.4')
    declared = set(_writable_mesh_type_names(writer_cls))
    # Let every mesh type reach VTK
    monkeypatch.setattr(pv.core.utilities.writer, '_writable_mesh_types', lambda _: ())
    meshes = _writable_test_meshes()
    written = {name for name, mesh in meshes.items() if _writes_file(writer_cls, mesh, tmp_path)}
    assert declared == written


@pytest.mark.parametrize('writer_cls', _writer_params())
def test_writer_raises_unsupported_mesh_type(writer_cls, tmp_path):
    if writer_cls is pv.HDFWriter and pv.vtk_version_info < (9, 4):
        pytest.skip('Needs vtk 9.4')
    declared = _writable_mesh_type_names(writer_cls)
    path = tmp_path / f'mesh{writer_cls.extensions[0]}'
    for name, mesh in _writable_test_meshes().items():
        if name in declared:
            writer_cls(path, mesh)
        else:
            match = f'{writer_cls.__name__} cannot write {name}. Supported mesh types: '
            with pytest.raises(TypeError, match=re.escape(match + ', '.join(declared))):
                writer_cls(path, mesh)


def test_writer_accepts_subclass(tmp_path):
    mesh = type('Custom', (pv.PolyData,), {})()
    writer = pv.XMLPolyDataWriter(tmp_path / 'mesh.vtp', mesh)
    assert writer.data_object is mesh


def test_writer_raises_vtk_object(tmp_path):
    class AnyWriter(pv.BaseWriter[Any, _vtk.vtkXMLPolyDataWriter]): ...

    for writer_cls in (pv.XMLPolyDataWriter, AnyWriter):
        match = (
            f'{writer_cls.__name__} cannot write vtkPolyData, which is not a PyVista mesh. '
            'Wrap a VTK object with pyvista.wrap() first.'
        )
        with pytest.raises(TypeError, match=re.escape(match)):
            writer_cls(tmp_path / 'mesh.vtp', _vtk.vtkPolyData())


def test_writer_without_declared_mesh_types(tmp_path):
    """A writer which declares no mesh types accepts any."""

    class AnyWriter(pv.BaseWriter[Any, _vtk.vtkXMLPolyDataWriter]): ...

    AnyWriter(tmp_path / 'mesh.vtp', pv.ImageData())


def test_writer_declared_with_classes(tmp_path):
    """Mesh types can be declared as classes, unions and third-party subclasses."""

    class CustomMesh(pv.PolyData): ...

    class ClassWriter(pv.BaseWriter[pv.PolyData, _vtk.vtkXMLPolyDataWriter]): ...

    class UnionWriter(pv.BaseWriter[CustomMesh | pv.ImageData, _vtk.vtkXMLPolyDataWriter]): ...

    class TypingUnionWriter(
        pv.BaseWriter[Union['PolyData', pv.ImageData], _vtk.vtkXMLPolyDataWriter]  # noqa: F821
    ): ...

    assert ClassWriter.supported_mesh_types() == (pv.PolyData,)
    assert UnionWriter.supported_mesh_types() == (CustomMesh, pv.ImageData)
    assert TypingUnionWriter.supported_mesh_types() == (pv.PolyData, pv.ImageData)

    path = tmp_path / 'mesh.vtp'
    UnionWriter(path, CustomMesh())
    match = 'UnionWriter cannot write PolyData. Supported mesh types: CustomMesh, ImageData.'
    with pytest.raises(TypeError, match=re.escape(match)):
        UnionWriter(path, pv.PolyData())


def test_writer_subclass_inherits_mesh_types(tmp_path):
    T = TypeVar('T')

    class Mixin(Generic[T]): ...

    class Subclass(pv.XMLPolyDataWriter): ...

    class MixinSubclass(pv.XMLPolyDataWriter, Mixin[int]): ...

    for writer_cls in (Subclass, MixinSubclass):
        assert writer_cls.supported_mesh_types() == (pv.PolyData,)
        with pytest.raises(TypeError, match='cannot write ImageData'):
            writer_cls(tmp_path / 'mesh.vtp', pv.ImageData())


@pytest.mark.parametrize(
    ('declared', 'invalid'),
    [
        ('PolyDat', "'PolyDat', which is not defined in"),
        ('pv.PolyData', "'pv.PolyData', which is not defined in"),
        (pv.PolyData | int, "<class 'int'>, which is not a mesh type."),
    ],
)
def test_writer_raises_invalid_mesh_type_declaration(declared, invalid, tmp_path):
    class InvalidWriter(pv.BaseWriter[declared, _vtk.vtkXMLPolyDataWriter]): ...

    match = f'InvalidWriter declares {invalid}'
    with pytest.raises(TypeError, match=re.escape(match)):
        InvalidWriter(tmp_path / 'mesh.vtp', pv.PolyData())


@pytest.mark.parametrize(
    ('base', 'expected'),
    [
        (pv.BaseWriter['PolyData', '_vtk.vtkSTLWriter'], _vtk.vtkSTLWriter),
        (pv.BaseWriter[pv.PolyData, _vtk.vtkSTLWriter], _vtk.vtkSTLWriter),
        (pv.STLWriter, _vtk.vtkSTLWriter),
        (pv.BaseWriter, None),
        (pv.BaseWriter['PolyData'], None),
        (pv.BaseWriter['PolyData', Any], None),
    ],
)
def test_writer_subclass_vtk_class(base, expected):
    """A writer subclass and its own subclass wrap the declared VTK class."""
    cls = new_class('Custom', (base,), exec_body=_set_test_module)
    child = type('Child', (cls,), {})
    assert _declared_vtk_class(cls) is expected
    assert _declared_vtk_class(child) is expected


class _ThirdPartyVTKWriter(_vtk.vtkXMLPolyDataWriter):
    """VTK writer which pyvista does not wrap."""


class _ThirdPartyNamespace:
    """Namespace holding a VTK writer which pyvista does not wrap."""

    Writer = _ThirdPartyVTKWriter


@pytest.mark.parametrize(
    ('vtk_class', 'expected'),
    [
        (_ThirdPartyVTKWriter, _ThirdPartyVTKWriter),
        ('_ThirdPartyVTKWriter', _ThirdPartyVTKWriter),
        ('_ThirdPartyNamespace.Writer', _ThirdPartyVTKWriter),
        (_vtk.vtkXMLPolyDataWriter, _vtk.vtkXMLPolyDataWriter),
        ('_vtk.vtkXMLPolyDataWriter', _vtk.vtkXMLPolyDataWriter),
    ],
)
@pytest.mark.parametrize('mesh_type', [pv.PolyData, 'PolyData'])
def test_writer_subclass_public_declaration(vtk_class, expected, mesh_type, tmp_path):
    """A writer is declared with public classes, given as classes or as strings."""

    class CustomWriter(pv.BaseWriter[mesh_type, vtk_class]): ...

    writer = CustomWriter(tmp_path / 'mesh.vtp', pv.Triangle())
    assert type(writer.writer) is expected
    writer.write()
    assert pv.read(writer.path).n_points == 3
    with pytest.raises(TypeError, match='CustomWriter cannot write ImageData'):
        CustomWriter(tmp_path / 'mesh.vtp', pv.ImageData())


def _set_test_module(namespace):
    """Define a class made with ``new_class`` in this module."""
    namespace['__module__'] = __name__


def test_writer_subclass_redeclares_mesh_types_only():
    class Child(pv.STLWriter, pv.BaseWriter['PolyData | ImageData']): ...

    class XMLChild(pv.core.utilities.writer._XMLWriter['PolyData']): ...

    assert _declared_vtk_class(Child) is _vtk.vtkSTLWriter
    assert _declared_vtk_class(XMLChild) is None


def test_writer_subclass_overrides_declared_vtk_class():
    class Parent(pv.BaseWriter[pv.PolyData, _ThirdPartyVTKWriter]): ...

    class Child(Parent, pv.BaseWriter[pv.PolyData, _vtk.vtkSTLWriter]): ...

    assert _declared_vtk_class(Parent) is _ThirdPartyVTKWriter
    assert _declared_vtk_class(Child) is _vtk.vtkSTLWriter


@pytest.mark.parametrize(
    ('arg', 'name'),
    [
        (pv.PolyData, 'PolyData'),
        ('sys.path', 'sys.path'),
        ('_vtk.vtkPolyData', '_vtk.vtkPolyData'),
        (_vtk.vtkSTLWriter | _vtk.vtkPLYWriter, repr(_vtk.vtkSTLWriter | _vtk.vtkPLYWriter)),
        (42, '42'),
    ],
)
def test_writer_subclass_invalid_vtk_class(arg, name, tmp_path):
    match = f'Custom declares {name!r}, which is not a VTK algorithm class.'
    cls = new_class('Custom', (pv.BaseWriter['PolyData', arg],), exec_body=_set_test_module)
    with pytest.raises(TypeError, match=re.escape(match)):
        cls(tmp_path / 'mesh.vtp', pv.PolyData())


@pytest.mark.parametrize(
    'name',
    [
        '_vtk.vtkPLYWritr',
        'Missing',
        'missing.vtkSTLWriter',
        '_vtk.vtkSTLWriter | _vtk.vtkPLYWriter',
    ],
)
def test_writer_subclass_unknown_vtk_class_name(name, tmp_path):
    match = (
        f'Custom declares {name!r}, which cannot be found in {__name__}. '
        f'Declare the class itself instead of its name.'
    )
    cls = new_class('Custom', (pv.BaseWriter['PolyData', name],), exec_body=_set_test_module)
    with pytest.raises(TypeError, match=re.escape(match)):
        cls(tmp_path / 'mesh.vtp', pv.PolyData())


def test_writer_subclass_without_vtk_class(tmp_path):
    class Custom(pv.BaseWriter['PolyData']): ...

    match = (
        'Custom declares no VTK class. Declare it as the second argument of its base, '
        'such as BaseWriter[pv.PolyData, vtkSTLWriter].'
    )
    with pytest.raises(TypeError, match=re.escape(match)):
        Custom(tmp_path / 'mesh.vtp', pv.PolyData())


def test_writers_declare_mesh_type():
    """A mesh type is saved only with writers which declare it."""
    for name, mesh in _writable_test_meshes().items():
        # An ExplicitStructuredGrid is saved as an UnstructuredGrid
        declared = 'UnstructuredGrid' if name == 'ExplicitStructuredGrid' else name
        for writer_cls in mesh._WRITERS.values():
            assert declared in _writable_mesh_type_names(writer_cls)


def test_supported_mesh_types_unresolved_type_variable():
    with pytest.warns(UserWarning, match='_XMLWriter declares no mesh types'):
        assert _XMLWriter.supported_mesh_types() == ()
    assert pv.XMLPolyDataWriter.supported_mesh_types() == (pv.PolyData,)


def test_map_extensions_rejects_shared_extension():
    match = r'\.vtk is claimed by both DataSetWriter and PolyDataWriter'
    with pytest.raises(ValueError, match=match):
        _map_extensions(pv.DataSetWriter, pv.PolyDataWriter)


def test_format_description_undeclared():
    class _Reader(pv.BaseReader): ...

    assert _Reader.format_description == ''
    assert pv.core.utilities.fileio._FileIOBase.format_description == ''
    with pytest.raises(AttributeError, match='_Reader does not declare a file format'):
        _map_extensions(_Reader)


def test_format_description_custom_reader():
    class _Reader(pv.BaseReader):
        format_description = 'My Format'

    assert _Reader.format_description == 'My Format'
    assert pv.BaseReader.format_description == ''


def test_ply_writer(sphere, tmp_path):
    writer_cls = pv.PLYWriter
    assert writer_cls.extensions == ('.ply',)

    path = tmp_path / 'sphere.ply'
    writer = writer_cls(path, sphere)
    assert writer.path == str(path)

    if not sys.platform.startswith('win'):
        # Skip repr check on Windows due to escaped backslashes
        assert repr(writer) == f'PLYWriter({str(path)!r})'

    array = np.arange(sphere.n_points)
    with pytest.raises(TypeError, match='incorrect dtype'):
        writer.texture = array
    array = array.astype('uint8')

    # Test array is implicitly added to mesh
    texture_name = '_color_array'
    writer.texture = array
    assert writer.texture == texture_name
    writer.texture = texture_name
    assert writer.texture == texture_name


def test_try_callback_warns_every_time():
    # A callback bound to a high-frequency event (e.g. ``MouseMoveEvent``)
    # raises an identical exception at the same call site on every
    # invocation. ``try_callback`` must surface it every time rather than
    # letting Python's default filter de-duplicate it to a single message.
    def failing_callback():
        msg = 'callback failed'
        raise RuntimeError(msg)

    n_calls = 3
    with warnings.catch_warnings(record=True) as log:
        # Restore the default filter that ``catch_warnings(record=True)``
        # overrides, so that de-duplication would apply without the fix.
        warnings.simplefilter('default')
        for _ in range(n_calls):
            misc.try_callback(failing_callback)

    messages = [w for w in log if 'Encountered issue in callback' in str(w.message)]
    assert len(messages) == n_calls
    assert 'callback failed' in str(messages[0].message)


def test_write_path_of_ensight_writer(tmp_path, hexbeam):

    path = tmp_path / 'hexbeam.case'
    writer = pv.EnSightWriter(tmp_path / 'hexbeam.case', hexbeam)
    assert writer.path == str(path.parent / path.stem)
    # written_path is initialized same as path,
    # but is updated after write() is called
    assert writer.written_path == path

    writer.write()

    assert writer.path == str(path.parent / path.stem)

    expected_path = path.with_name(path.stem + f'.{writer.writer.GetProcessNumber()}.case')
    assert writer.written_path == expected_path


def test_supported_mesh_types():
    assert pv.STLWriter.supported_mesh_types() == (pv.PolyData,)
    assert pv.SimplePointsWriter.supported_mesh_types() == (
        pv.PointSet,
        pv.PolyData,
        pv.StructuredGrid,
        pv.UnstructuredGrid,
        pv.ExplicitStructuredGrid,
    )


class _ThirdPartyMesh(pv.PolyData): ...


def test_supported_mesh_types_third_party_mesh():
    class ClassWriter(pv.BaseWriter[_ThirdPartyMesh]): ...

    class NameWriter(pv.BaseWriter['_ThirdPartyMesh | ImageData']): ...

    assert ClassWriter.supported_mesh_types() == (_ThirdPartyMesh,)
    assert NameWriter.supported_mesh_types() == (_ThirdPartyMesh, pv.ImageData)


def test_supported_mesh_types_warns_none_declared():
    class AnyWriter(pv.BaseWriter[Any]): ...

    match = (
        'AnyWriter declares no mesh types, so it is assumed to write any mesh. '
        'Declare them as BaseWriter[pv.PolyData].'
    )
    with pytest.warns(UserWarning, match=re.escape(match)):
        assert AnyWriter.supported_mesh_types() == ()
    assert AnyWriter.can_write(pv.ImageData)


def test_can_write():
    class AnyWriter(pv.BaseWriter[Any]):
        _vtk_class_name = 'vtkXMLPolyDataWriter'

    class CustomMesh(pv.PolyData): ...

    assert pv.STLWriter.can_write(pv.PolyData())
    assert pv.STLWriter.can_write(pv.PolyData)
    assert pv.STLWriter.can_write(CustomMesh)
    assert not pv.STLWriter.can_write(pv.ImageData())
    assert not pv.STLWriter.can_write(_vtk.vtkPolyData())
    assert not pv.STLWriter.can_write(int)
    assert AnyWriter.can_write(pv.ImageData)
    assert not AnyWriter.can_write(_vtk.vtkPolyData)
