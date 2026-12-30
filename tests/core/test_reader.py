from __future__ import annotations

from pathlib import Path
import re
import shutil
from typing import TYPE_CHECKING
from typing import get_args

from hypothesis import HealthCheck
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st
import imageio
import numpy as np
import pytest

import pyvista as pv
from pyvista import _vtk
from pyvista import examples
from pyvista.core.utilities import reader as reader_module
from pyvista.core.utilities.fileio import _declared_vtk_class
from pyvista.core.utilities.fileio import _map_extensions
from pyvista.core.utilities.fileio import _try_imageio_imread
from pyvista.core.utilities.reader import _CLASS_READER_PATTERNS
from pyvista.core.utilities.reader import _CLASS_READER_RETURN_TYPE
from pyvista.core.utilities.reader import _CLASS_READERS
from pyvista.core.utilities.reader import _REPLACED_READERS
from pyvista.core.utilities.reader import _mesh_types
from pyvista.core.utilities.reader import _PVDReader
from pyvista.core.utilities.reader import _registered_readers
from pyvista.examples.downloads import download_file

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


def assert_output_type(mesh: pv.DataObject, reader: pv.BaseReader):
    mesh_type = _CLASS_READER_RETURN_TYPE[type(reader)]
    allowed_types = (mesh_type,) if isinstance(mesh_type, str) else mesh_type
    actual_type = type(mesh).__name__
    assert actual_type in allowed_types


def test_reader_output_type_defined():
    expected = set(_CLASS_READERS.values()) | {reader for _, _, reader in _CLASS_READER_PATTERNS}
    actual = set(_CLASS_READER_RETURN_TYPE.keys())
    assert actual == expected, 'Return type must be defined for every reader'


# Every extension get_reader and read dispatch on, so dropping or moving one is deliberate
_EXPECTED_CLASS_READERS = {
    '.3ds': pv.ThreeDSReader,
    '.bmp': pv.BMPReader,
    '.cas': pv.FluentReader,
    '.case': pv.EnSightReader,
    '.cgns': pv.CGNSReader,
    '.cube': pv.GaussianCubeReader,
    '.dat': pv.TecplotReader,
    '.dcm': pv.DICOMReader,
    '.dem': pv.DEMReader,
    '.e': pv.ExodusIIReader,
    '.ex2': pv.ExodusIIReader,
    '.exii': pv.ExodusIIReader,
    '.exo': pv.ExodusIIReader,
    '.facet': pv.FacetReader,
    '.foam': pv.POpenFOAMReader,
    '.g': pv.BYUReader,
    '.gif': pv.GIFReader,
    '.glb': pv.GLTFReader,
    '.gltf': pv.GLTFReader,
    '.grdecl': pv.GRDECLReader,
    '.h5': pv.FLUENTCFFReader,
    '.hdf': pv.HDFReader,
    '.hdr': pv.HDRReader,
    '.img': pv.DICOMReader,
    '.inp': pv.AVSucdReader,
    '.jpeg': pv.JPEGReader,
    '.jpg': pv.JPEGReader,
    '.mha': pv.MetaImageReader,
    '.mhd': pv.MetaImageReader,
    '.mnc': pv.MINCImageReader,
    '.mr': pv.GESignaReader,
    '.nek5000': pv.Nek5000Reader,
    '.neu': pv.GambitReader,
    '.nhdr': pv.NRRDReader,
    '.nii': pv.NIFTIReader,
    '.nii.gz': pv.NIFTIReader,
    '.nrrd': pv.NRRDReader,
    '.obj': pv.OBJReader,
    '.p3d': pv.Plot3DMetaReader,
    '.pdb': pv.PDBReader,
    '.ply': pv.PLYReader,
    '.png': pv.PNGReader,
    '.pnm': pv.PNMReader,
    '.pts': pv.PTSReader,
    '.pvd': pv.PVDReader,
    '.pvti': pv.XMLPImageDataReader,
    '.pvtk': pv.VTKPDataSetReader,
    '.pvtr': pv.XMLPRectilinearGridReader,
    '.pvtu': pv.XMLPUnstructuredGridReader,
    '.raw': pv.ParticleReader,
    '.res': pv.MFIXReader,
    '.segy': pv.SegYReader,
    '.series': pv.SeriesReader,
    '.sgy': pv.SegYReader,
    '.slc': pv.SLCReader,
    '.stl': pv.STLReader,
    '.tif': pv.TIFFReader,
    '.tiff': pv.TIFFReader,
    '.tri': pv.BinaryMarchingCubesReader,
    '.vrml': pv.VRMLReader,
    '.vrt': pv.ProStarReader,
    '.vti': pv.XMLImageDataReader,
    '.vtk': pv.VTKDataSetReader,
    '.vtkhdf': pv.HDFReader,
    '.vtm': pv.XMLMultiBlockDataReader,
    '.vtmb': pv.XMLMultiBlockDataReader,
    '.vtp': pv.XMLPolyDataReader,
    '.vtpd': pv.XMLPartitionedDataSetReader,
    '.vtr': pv.XMLRectilinearGridReader,
    '.vts': pv.XMLStructuredGridReader,
    '.vtu': pv.XMLUnstructuredGridReader,
    '.wrl': pv.VRMLReader,
    '.xdmf': pv.XdmfReader,
    '.xyz': pv.MultiBlockPlot3DReader,
}


def test_class_readers_snapshot():
    assert _CLASS_READERS == _EXPECTED_CLASS_READERS
    assert [(display, cls) for display, _, cls in _CLASS_READER_PATTERNS] == [
        ('.e.N.p', pv.PExodusIIReader),
        ('.n.N.p', pv.PExodusIIReader),
    ]


@pytest.mark.parametrize(('replaced', 'replacement'), _REPLACED_READERS.items())
def test_replaced_readers(replaced, replacement):
    assert issubclass(replacement, replaced)
    assert replacement._format is replaced._format
    assert replaced not in _CLASS_READERS.values()
    assert all(_CLASS_READERS[ext] is replacement for ext in replaced._format.extensions)


def test_reader_sharing_an_extension_must_be_replaced(monkeypatch):
    class _STLSubReader(pv.STLReader): ...

    monkeypatch.setitem(vars(reader_module), '_STLSubReader', _STLSubReader)
    with pytest.raises(ValueError, match=r'\.stl is claimed by both STLReader and _STLSubReader'):
        _map_extensions(*_registered_readers())


def test_class_readers_deprecated():
    with pytest.warns(pv.PyVistaDeprecationWarning, match='`CLASS_READERS` is deprecated'):
        class_readers = pv.core.utilities.reader.CLASS_READERS
    assert class_readers is _CLASS_READERS


def test_reader_output_type_derived_from_generic():
    """Single-type reader outputs are derived from ``BaseReader[X]``.

    This guards the automation in ``_derive_reader_output_types``: if a
    new reader is added as ``class NewReader(BaseReader['PolyData'])``,
    its entry in :data:`_CLASS_READER_RETURN_TYPE` should come from the
    generic parameter with no manual dict edit.
    """
    assert _CLASS_READER_RETURN_TYPE[pv.XMLPolyDataReader] == 'PolyData'
    assert _CLASS_READER_RETURN_TYPE[pv.STLReader] == 'PolyData'
    assert _CLASS_READER_RETURN_TYPE[pv.DICOMReader] == 'ImageData'
    assert _CLASS_READER_RETURN_TYPE[pv.XMLUnstructuredGridReader] == 'UnstructuredGrid'


def test_reader_output_type_any_mesh_type():
    series_types = _CLASS_READER_RETURN_TYPE[pv.SeriesReader]
    assert series_types == get_args(_mesh_types)


def test_reader_output_type_derived_from_union():
    """Readers that emit more than one concrete type declare each of them."""
    assert _CLASS_READER_RETURN_TYPE[pv.HDFReader] == (
        'ImageData',
        'RectilinearGrid',
        'StructuredGrid',
        'PolyData',
        'UnstructuredGrid',
        'MultiBlock',
        'PartitionedDataSet',
    )
    assert _CLASS_READER_RETURN_TYPE[pv.GaussianCubeReader] == ('ImageData', 'PolyData')
    assert _CLASS_READER_RETURN_TYPE[pv.XdmfReader] == (
        'MultiBlock',
        'UnstructuredGrid',
        'StructuredGrid',
        'RectilinearGrid',
        'ImageData',
    )


@pytest.mark.parametrize(
    'reader_class', sorted(_CLASS_READER_RETURN_TYPE, key=lambda cls: cls.__name__)
)
def test_reader_output_type_matches_vtk_reader(reader_class):
    """The declared mesh types agree with the output type of the wrapped VTK reader."""
    vtk_class = _declared_vtk_class(reader_class)
    if vtk_class is None:
        pytest.skip('The reader does not wrap a VTK reader.')
    declared = _CLASS_READER_RETURN_TYPE[reader_class]
    declared = (declared,) if isinstance(declared, str) else declared

    information = vtk_class().GetOutputPortInformation(0)
    vtk_type_name = information.Get(_vtk.vtkDataObject.DATA_TYPE_NAME())
    if vtk_type_name in ('vtkDataObject', 'vtkDataSet'):
        # The VTK reader chooses its output type from the file
        assert len(declared) > 1
        return
    mesh_type_name = type(pv.wrap(getattr(_vtk, vtk_type_name)())).__name__
    if 'read' in vars(reader_class):
        assert mesh_type_name in declared
    else:
        assert declared == (mesh_type_name,)


@pytest.mark.needs_vtk_version(at_least=(9, 7, 0))
def test_hdf_reader_output_types_match_writer():
    assert pv.HDFReader.returned_mesh_types() == pv.HDFWriter.supported_mesh_types()


def test_reader_output_type_without_block_types():
    assert reader_module._declared_mesh_type_name(pv.ExodusIIReader, pv.BaseReader) == (
        'MultiBlock[MultiBlock[UnstructuredGrid | None]]'
    )
    assert _CLASS_READER_RETURN_TYPE[pv.ExodusIIReader] == 'MultiBlock'
    assert _CLASS_READER_RETURN_TYPE[pv.TecplotReader] == 'MultiBlock'


def test_declared_mesh_type_name_returns_none_for_unparameterized():
    """``_declared_mesh_type_name`` returns ``None`` when no ``BaseReader[X]``
    is present in ``__orig_bases__``.
    """
    from pyvista.core.utilities.fileio import _declared_mesh_type_name

    class _NotAReader:
        pass

    assert _declared_mesh_type_name(_NotAReader, pv.BaseReader) is None


def test_declared_mesh_type_name_handles_real_class_parameterization():
    """The helper resolves ``BaseReader[ActualClass]`` (not only forward refs)."""
    from pyvista.core.utilities.fileio import _declared_mesh_type_name

    class _RealPolyReader(pv.BaseReader[pv.PolyData]): ...

    assert _declared_mesh_type_name(_RealPolyReader, pv.BaseReader) == 'PolyData'


class _ThirdPartyVTKReader(_vtk.vtkXMLPolyDataReader):
    """VTK reader which pyvista does not wrap."""


@pytest.mark.parametrize(
    ('vtk_class', 'expected'),
    [
        (_ThirdPartyVTKReader, _ThirdPartyVTKReader),
        ('_ThirdPartyVTKReader', _ThirdPartyVTKReader),
        (_vtk.vtkXMLPolyDataReader, _vtk.vtkXMLPolyDataReader),
        ('_vtk.vtkXMLPolyDataReader', _vtk.vtkXMLPolyDataReader),
    ],
)
@pytest.mark.parametrize('mesh_type', [pv.PolyData, 'PolyData'])
def test_reader_subclass_public_declaration(vtk_class, expected, mesh_type, tmp_path):
    """A reader is declared with public classes, given as classes or as strings."""

    class CustomReader(pv.BaseReader[mesh_type, vtk_class]): ...

    class Child(CustomReader): ...

    pv.Triangle().save(tmp_path / 'mesh.vtp')
    for reader_cls in (CustomReader, Child):
        reader = reader_cls(tmp_path / 'mesh.vtp')
        assert type(reader.reader) is expected
        assert reader.read() == pv.Triangle()


def test_reader_subclass_overrides_declared_vtk_class():
    class ThirdPartyVTKReader(_vtk.vtkOpenFOAMReader): ...

    class CustomReader(pv.OpenFOAMReader[ThirdPartyVTKReader]): ...

    class Child(pv.POpenFOAMReader): ...

    assert _declared_vtk_class(pv.OpenFOAMReader) is _vtk.vtkOpenFOAMReader
    assert _declared_vtk_class(pv.POpenFOAMReader) is _vtk.vtkPOpenFOAMReader
    assert _declared_vtk_class(CustomReader) is ThirdPartyVTKReader
    assert _declared_vtk_class(Child) is _vtk.vtkPOpenFOAMReader


def test_reader_subclass_redeclares_mesh_type_only():
    class Child(pv.STLReader, pv.BaseReader['PolyData']): ...

    assert _declared_vtk_class(Child) is _vtk.vtkSTLReader


def test_reader_subclass_without_vtk_class(tmp_path):
    class CustomReader(pv.BaseReader[pv.PolyData]): ...

    match = (
        'CustomReader declares no VTK class. Declare it as the second argument of its base, '
        'such as BaseReader[pv.PolyData, vtkSTLReader].'
    )
    with pytest.raises(TypeError, match=re.escape(match)):
        CustomReader(tmp_path / 'mesh.vtp')


def test_reader_subclass_invalid_vtk_class(tmp_path):
    class CustomReader(pv.BaseReader[pv.PolyData, int]): ...  # type: ignore[type-var]

    match = "CustomReader declares 'int', which is not a VTK algorithm class."
    with pytest.raises(TypeError, match=re.escape(match)):
        CustomReader(tmp_path / 'mesh.vtp')


def test_derive_reader_output_types_raises_for_unparameterized():
    """``_derive_reader_output_types`` raises on classes it cannot classify."""
    from pyvista.core.utilities.reader import _derive_reader_output_types

    class _UnparameterizedReader:
        pass

    with pytest.raises(TypeError, match='Cannot derive output type'):
        _derive_reader_output_types(_UnparameterizedReader)  # type: ignore[arg-type]


def test_declared_mesh_type_name_forward_ref_path():
    """The helper resolves the ForwardRef branch used by real reader subclasses."""
    from pyvista.core.utilities.fileio import _declared_mesh_type_name

    # Every real *Reader subclass uses ``BaseReader['PolyData']`` (string),
    # which stores a ForwardRef; the helper returns its text.
    assert _declared_mesh_type_name(pv.XMLPolyDataReader, pv.BaseReader) == 'PolyData'
    assert _declared_mesh_type_name(pv.DICOMReader, pv.BaseReader) == 'ImageData'
    assert _declared_mesh_type_name(pv.XMLMultiBlockDataReader, pv.BaseReader) == 'MultiBlock'


def test_declared_mesh_type_name_skips_non_base_reader_generics():
    """Generic bases that are not ``BaseReader`` subclasses are skipped."""
    from typing import Generic
    from typing import TypeVar

    from pyvista.core.utilities.fileio import _declared_mesh_type_name

    _T = TypeVar('_T')

    class _UnrelatedGeneric(Generic[_T]):
        pass

    class _MixedClass(_UnrelatedGeneric[int]):  # Generic, but not a BaseReader
        pass

    assert _declared_mesh_type_name(_MixedClass, pv.BaseReader) is None


def test_derive_reader_output_types_uses_generic_arg_for_single_output():
    """``_derive_reader_output_types`` returns the generic parameter for single-output readers."""
    from pyvista.core.utilities.reader import _derive_reader_output_types

    assert _derive_reader_output_types(pv.XMLPolyDataReader) == 'PolyData'
    assert _derive_reader_output_types(pv.STLReader) == 'PolyData'
    assert _derive_reader_output_types(pv.XMLUnstructuredGridReader) == 'UnstructuredGrid'
    assert _derive_reader_output_types(pv.DICOMReader) == 'ImageData'


def test_read_raises():
    with pytest.raises(
        ValueError, match=r'Only one of `file_format` and `force_ext` may be specified.'
    ):
        pv.read(Path('foo.vtp'), force_ext='foo', file_format='foo')


def test_read_cls_narrows(tmp_path):
    mesh = pv.Sphere()
    filepath = tmp_path / 'sphere.vtp'
    mesh.save(filepath)

    result = pv.read(filepath, cls=pv.PolyData)
    assert isinstance(result, pv.PolyData)
    assert result.n_points == mesh.n_points


def test_read_cls_mismatch_raises(tmp_path):
    mesh = pv.Sphere()
    filepath = tmp_path / 'sphere.vtp'
    mesh.save(filepath)

    match = (
        r'Expected an instance of UnstructuredGrid when reading .*sphere\.vtp.*, '
        r'but got PolyData\.'
    )
    with pytest.raises(TypeError, match=match):
        pv.read(filepath, cls=pv.UnstructuredGrid)


def test_read_cls_none_behaves_like_default(tmp_path):
    mesh = pv.Sphere()
    filepath = tmp_path / 'sphere.vtp'
    mesh.save(filepath)

    explicit = pv.read(filepath, cls=None)
    default = pv.read(filepath)
    assert type(explicit) is type(default)
    assert explicit.n_points == default.n_points


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(npoints=st.integers().filter(lambda x: x < 2))
def test_read_texture_raises(mocker: MockerFixture, npoints):
    from pyvista.core.utilities import fileio

    m = mocker.patch.object(fileio, 'read')
    m().n_points = npoints

    m = mocker.patch.object(fileio, '_try_imageio_imread')
    m.return_value = None

    pv.read_texture(file := Path('foo.vtp'))
    m.assert_called_once_with(file.expanduser().resolve())


@pytest.mark.parametrize('sideset', [1.0, None, object(), np.array([])])
def test_read_exodus_raises(sideset):
    match = (
        '`read_exodus` is deprecated and will be removed in a future version. '
        'Use `pyvista.read` or `pyvista.ExodusIIReader` instead.'
    )
    with pytest.warns(pv.PyVistaDeprecationWarning, match=match):
        with pytest.raises(
            TypeError,
            match=re.escape(f'Could not parse sideset ID/name: {sideset}'),
        ):
            pv.read_exodus(examples.download_mug(load=False), enabled_sidesets=[sideset])


def test_get_reader_fail():
    with pytest.raises(ValueError):  # noqa: PT011
        pv.get_reader('not_a_supported_file.no_data')


@pytest.mark.parametrize('func', [pv.get_reader, pv.read])
@pytest.mark.parametrize('name', ['plain', 'unknown.no_data', 'mesh.vtp', 'mesh.pv'])
def test_directory_without_reader_raises(tmp_path, func, name):
    directory = (tmp_path / name).resolve()
    directory.mkdir()
    (directory / 'mesh.stl').touch()
    match = re.escape(f"Unable to read directory: '{directory}'. Provide a file path instead.")
    with pytest.raises(IsADirectoryError, match=match):
        func(directory)


@pytest.mark.expect_vtk_output(
    "DICOMParser couldn't parse",
    reason='VTK < 9.7 warns about each file it skips',
)
@pytest.mark.parametrize('other', ['.DS_Store', '._1-1.dcm', 'notes.txt', '0.stl'])
def test_read_dicom_directory_ignores_other_files(tmp_path, other):
    stack = examples.download_dicom_stack(load=False)
    directory = shutil.copytree(stack, tmp_path / 'stack')
    (directory / other).write_bytes(b'not a slice')
    assert pv.read(directory) == pv.read(stack)


def test_read_dicom_directory_with_uppercase_extension(tmp_path):
    stack = examples.download_dicom_stack(load=False)
    for file in Path(stack).glob('*.dcm'):
        shutil.copy(file, tmp_path / f'{file.stem}.DCM')
    assert pv.read(tmp_path) == pv.read(stack)


def test_get_reader_directory_of_hidden_dicom_files_raises(tmp_path):
    (tmp_path / '._slice.dcm').touch()
    with pytest.raises(IsADirectoryError, match='Unable to read directory'):
        pv.get_reader(tmp_path)


def test_get_reader_directory_with_dicom_named_subdirectory_raises(tmp_path):
    (tmp_path / 'scan.dcm').mkdir()
    with pytest.raises(IsADirectoryError, match='Unable to read directory'):
        pv.get_reader(tmp_path)


@pytest.mark.expect_vtk_output(
    'Auto detection check failed',
    reason='the reader probes an empty file',
)
def test_get_reader_xyz_is_plot3d(tmp_path):
    path = tmp_path / 'grid.xyz'
    path.touch()
    assert isinstance(pv.get_reader(path), pv.MultiBlockPlot3DReader)


@pytest.mark.expect_vtk_output(
    'Unable to open',
    'Algorithm vtkPExodusIIReader',
    reason='the readers probe a file that exists but holds nothing they can read',
)
@pytest.mark.parametrize(
    'filename',
    [
        'mesh.e.4.0',
        'mesh.n.12.11',
        'mesh.E.4.0',
        'mesh.N.12.11',
    ],
)
def test_get_reader_pexodus_pattern(tmp_path, filename):
    path = tmp_path / filename
    path.touch()
    reader = pv.get_reader(path)
    assert isinstance(reader, pv.PExodusIIReader)


@pytest.mark.expect_vtk_output(
    'Unable to open',
    'Algorithm vtkExodusIIReader',
    'Algorithm vtkPExodusIIReader',
    reason='the readers probe a file that exists but holds nothing they can read',
)
@pytest.mark.parametrize(
    ('force_ext', 'reader_type'),
    [('.e', pv.ExodusIIReader), ('.e.4.0', pv.PExodusIIReader)],
)
def test_get_reader_pexodus_pattern_force_ext(tmp_path, force_ext, reader_type):
    path = tmp_path / 'mesh.e.4.0'
    path.touch()
    reader = pv.get_reader(path, force_ext=force_ext)
    assert isinstance(reader, reader_type)


def test_reader_invalid_file():
    # cannot use the BaseReader
    with pytest.raises(FileNotFoundError, match='does not exist'):
        pv.DICOMReader('dummy/')


@pytest.mark.parametrize(
    'reader_cls',
    [
        pv.POpenFOAMReader,
        pv.OpenFOAMReader,
        pv.STLReader,
        pv.PVDReader,
        pytest.param(pv.EnSightReader, marks=pytest.mark.needs_io_extra),
    ],
)
def test_reader_directory_not_supported(tmp_path: Path, reader_cls):
    match = re.escape(
        f"`{reader_cls.__name__}` does not support reading from a directory: '{tmp_path}'."
    )
    with pytest.raises(IsADirectoryError, match=match):
        reader_cls(tmp_path)


def test_reader_directory_path_setter_preserves_state(tmp_path: Path):
    tmpfile = tmp_path / 'temp.vti'
    pv.ImageData(dimensions=(2, 2, 2)).save(tmpfile)
    reader = pv.XMLImageDataReader(tmpfile)
    directory = tmp_path / 'subdir'
    directory.mkdir()

    match = re.escape(
        f"`XMLImageDataReader` does not support reading from a directory: '{directory}'."
    )
    with pytest.raises(IsADirectoryError, match=match):
        reader.path = directory
    assert reader.path == str(tmpfile)
    assert reader.read().n_points == 8


@pytest.mark.parametrize('func', [pv.get_reader, pv.read])
def test_empty_directory_raises(tmp_path, func):
    with pytest.raises(IsADirectoryError, match='Unable to read directory'):
        func(tmp_path)


@pytest.mark.parametrize(
    ('name', 'slice_name'),
    [('scan.vtp', 'slice.dcm'), ('scan.vtp', 'slice.DCM'), ('scan.dcm', 'IM0000')],
)
def test_get_reader_dicom_directory_named_with_file_extension(tmp_path, name, slice_name):
    directory = tmp_path / name
    directory.mkdir()
    (directory / slice_name).touch()
    with pv.VtkErrorCatcher():  # the slice is an empty file
        reader = pv.get_reader(directory)
    assert isinstance(reader, pv.DICOMReader)


@pytest.mark.parametrize('force_ext', ['', '.no_data'])
@pytest.mark.parametrize('func', [pv.get_reader, pv.read])
def test_directory_with_unknown_force_ext(tmp_path, func, force_ext):
    with pytest.raises(IsADirectoryError, match='Unable to read directory'):
        func(tmp_path, force_ext=force_ext)

    (tmp_path / 'slice.dcm').touch()
    with pv.VtkErrorCatcher():  # the slice is an empty file
        assert isinstance(pv.get_reader(tmp_path, force_ext=force_ext), pv.DICOMReader)


def test_get_reader_directory_with_file_extension_raises(tmp_path: Path):
    foam_dir = tmp_path / 'case.foam'
    foam_dir.mkdir()
    match = re.escape(f"Unable to read directory: '{foam_dir}'.")
    with pytest.raises(IsADirectoryError, match=match):
        pv.get_reader(foam_dir)

    force_match = re.escape(
        f"`POpenFOAMReader` does not support reading from a directory: '{tmp_path}'."
    )
    with pytest.raises(IsADirectoryError, match=force_match):
        pv.get_reader(tmp_path, force_ext='.foam')


def test_read_directory_with_file_extension_raises(tmp_path: Path):
    foam_dir = tmp_path / 'case.foam'
    foam_dir.mkdir()
    match = re.escape(f"Unable to read directory: '{foam_dir.resolve()}'.")
    with pytest.raises(IsADirectoryError, match=match):
        pv.read(foam_dir)

    force_match = re.escape(
        f"`POpenFOAMReader` does not support reading from a directory: '{tmp_path.resolve()}'."
    )
    with pytest.raises(IsADirectoryError, match=force_match):
        pv.read(tmp_path, force_ext='.foam')


def test_reader_path_setter_pathlib(tmpdir):
    tmpfile = tmpdir.join('temp.vti')
    pv.ImageData().save(tmpfile.strpath)

    # file branch
    reader = pv.get_reader(tmpfile.strpath)
    reader.path = Path(tmpfile.strpath)
    assert isinstance(reader.path, str)
    assert reader.path == tmpfile.strpath

    # directory branch
    directory = examples.download_dicom_stack(load=False)
    reader = pv.DICOMReader(directory)
    reader.path = Path(directory)
    assert isinstance(reader.path, str)
    assert reader.path == directory


def test_xmlimagedatareader(tmpdir):
    tmpfile = tmpdir.join('temp.vti')
    mesh = pv.ImageData()
    mesh.save(tmpfile.strpath)

    reader = pv.get_reader(tmpfile.strpath)
    assert reader.path == tmpfile.strpath
    new_mesh = reader.read()
    assert_output_type(new_mesh, reader)
    assert isinstance(new_mesh, pv.ImageData)
    assert new_mesh.n_points == mesh.n_points
    assert new_mesh.n_cells == mesh.n_cells


def test_xmlrectilineargridreader(tmpdir):
    tmpfile = tmpdir.join('temp.vtr')
    mesh = pv.RectilinearGrid()
    mesh.save(tmpfile.strpath)

    reader = pv.get_reader(tmpfile.strpath)
    assert reader.path == tmpfile.strpath
    new_mesh = reader.read()
    assert_output_type(new_mesh, reader)
    assert isinstance(new_mesh, pv.RectilinearGrid)
    assert new_mesh.n_points == mesh.n_points
    assert new_mesh.n_cells == mesh.n_cells


def test_xmlunstructuredgridreader(tmpdir):
    tmpfile = tmpdir.join('temp.vtu')
    mesh = pv.UnstructuredGrid()
    mesh.save(tmpfile.strpath)

    reader = pv.get_reader(tmpfile.strpath)
    assert reader.path == tmpfile.strpath
    new_mesh = reader.read()
    assert_output_type(new_mesh, reader)
    assert isinstance(new_mesh, pv.UnstructuredGrid)
    assert new_mesh.n_points == mesh.n_points
    assert new_mesh.n_cells == mesh.n_cells


def test_xmlpolydatareader(tmpdir):
    tmpfile = tmpdir.join('temp.vtp')
    mesh = pv.Sphere()
    mesh.save(tmpfile.strpath)

    reader = pv.get_reader(tmpfile.strpath)
    assert reader.path == tmpfile.strpath
    new_mesh = reader.read()
    assert_output_type(new_mesh, reader)
    assert isinstance(new_mesh, pv.PolyData)
    assert new_mesh.n_points == mesh.n_points
    assert new_mesh.n_cells == mesh.n_cells


def test_xmlstructuredgridreader(tmpdir):
    tmpfile = tmpdir.join('temp.vts')
    mesh = pv.StructuredGrid()
    mesh.save(tmpfile.strpath)

    reader = pv.get_reader(tmpfile.strpath)
    assert reader.path == tmpfile.strpath
    new_mesh = reader.read()
    assert_output_type(new_mesh, reader)
    assert isinstance(new_mesh, pv.StructuredGrid)
    assert new_mesh.n_points == mesh.n_points
    assert new_mesh.n_cells == mesh.n_cells


def test_xmlmultiblockreader(tmpdir):
    tmpfile = tmpdir.join('temp.vtm')
    mesh = pv.MultiBlock([pv.Sphere() for i in range(5)])
    mesh.save(tmpfile.strpath)

    reader = pv.get_reader(tmpfile.strpath)
    assert reader.path == tmpfile.strpath
    new_mesh = reader.read()
    assert isinstance(new_mesh, pv.MultiBlock)
    assert new_mesh.n_blocks == mesh.n_blocks
    for i in range(new_mesh.n_blocks):
        assert new_mesh[i].n_points == mesh[i].n_points
        assert new_mesh[i].n_cells == mesh[i].n_cells


def test_reader_cell_point_data(tmpdir):
    tmpfile = tmpdir.join('temp.vtp')
    mesh = pv.Sphere()
    mesh['height'] = mesh.points[:, 1]
    mesh['id'] = np.arange(mesh.n_cells)
    mesh.save(tmpfile.strpath)
    # mesh has an additional 'Normals' point data array

    reader = pv.get_reader(tmpfile.strpath)

    assert reader.number_cell_arrays == 1
    assert reader.number_point_arrays == 2

    assert reader.cell_array_names == ['id']
    assert reader.point_array_names == ['Normals', 'height']

    assert reader.all_cell_arrays_status == {'id': True}
    assert reader.all_point_arrays_status == {'Normals': True, 'height': True}

    assert reader.cell_array_status('id') is True
    assert reader.point_array_status('Normals') is True

    reader.disable_all_cell_arrays()
    assert reader.cell_array_status('id') is False

    reader.disable_all_point_arrays()
    assert reader.all_point_arrays_status == {'Normals': False, 'height': False}

    reader.enable_all_cell_arrays()
    assert reader.cell_array_status('id') is True

    reader.enable_all_point_arrays()
    assert reader.all_point_arrays_status == {'Normals': True, 'height': True}

    reader.disable_cell_array('id')
    assert reader.cell_array_status('id') is False

    reader.disable_point_array('Normals')
    assert reader.point_array_status('Normals') is False

    reader.enable_cell_array('id')
    assert reader.cell_array_status('id') is True

    reader.enable_point_array('Normals')
    assert reader.point_array_status('Normals') is True


def test_ensightreader_arrays():
    filename = examples.download_backward_facing_step(load=False)

    reader = pv.get_reader(filename)
    assert_output_type(reader.read(), reader)
    assert reader.path == filename
    assert reader.number_cell_arrays == 9
    assert reader.number_point_arrays == 0

    assert reader.cell_array_names == [
        'v2',
        'nut',
        'k',
        'nuTilda',
        'p',
        'omega',
        'f',
        'epsilon',
        'U',
    ]
    assert reader.point_array_names == []

    reader.disable_all_cell_arrays()
    reader.enable_cell_array('k')

    assert reader.all_cell_arrays_status == {
        'v2': False,
        'nut': False,
        'k': True,
        'nuTilda': False,
        'p': False,
        'omega': False,
        'f': False,
        'epsilon': False,
        'U': False,
    }

    mesh = reader.read()
    assert isinstance(mesh, pv.MultiBlock)

    for i in range(mesh.n_blocks):
        assert all([mesh[i].n_points, mesh[i].n_cells])
        assert mesh[i].array_names == ['k']

    # re-enable all cell arrays and read again
    reader.enable_all_cell_arrays()
    all_mesh = reader.read()
    assert isinstance(all_mesh, pv.MultiBlock)

    for i in range(all_mesh.n_blocks):
        assert all([all_mesh[i].n_points, all_mesh[i].n_cells])
        assert all_mesh[i].array_names == [
            'v2',
            'nut',
            'k',
            'nuTilda',
            'p',
            'omega',
            'f',
            'epsilon',
            'U',
        ]


def test_ensightreader_timepoints():
    filename = examples.download_naca(load=False)

    reader = pv.get_reader(filename)
    assert reader.path == filename

    assert reader.number_time_points == 2
    assert reader.time_values == [1.0, 3.0]
    assert reader.time_point_value(0) == 1.0
    assert reader.time_point_value(1) == 3.0

    assert reader.active_time_value == 1.0
    mesh_1 = reader.read()

    reader.set_active_time_value(3.0)
    assert reader.active_time_value == 3.0
    mesh_3 = reader.read()

    # assert all the data is different
    for m_1, m_3 in zip(mesh_1, mesh_3, strict=True):
        assert not all(m_1['DENS'] == m_3['DENS'])

    reader.set_active_time_point(0)
    assert reader.active_time_value == 1.0

    with pytest.raises(ValueError, match='Not a valid time'):
        reader.set_active_time_value(1000.0)


def test_ensightreader_time_sets():
    filename = examples.download_lshape(load=False)

    reader = pv.get_reader(filename)
    assert reader.active_time_set == 0

    reader.set_active_time_set(1)
    assert reader.number_time_points == 11

    mesh = reader.read()['all']
    assert reader.number_time_points == 11
    assert np.isclose(mesh['displacement'][1, 1], 0.0, 1e-10)

    reader.set_active_time_value(reader.time_values[-1])
    mesh = reader.read()['all']
    assert np.isclose(mesh['displacement'][1, 1], 0.0028727285, 1e-10)

    reader.set_active_time_set(0)
    assert reader.number_time_points == 1

    with pytest.raises(IndexError, match='Time set index'):
        reader.set_active_time_set(2)


def test_ensightreader_non_time_series_data():
    filename = examples.download_file('simple_tetra/example.case')
    examples.download_file('simple_tetra/example.geo')

    reader = pv.get_reader(filename)
    assert reader.number_time_points == 0
    assert reader.time_values == []


def test_dcmreader():
    # Test reading directory (image stack)
    directory = examples.download_dicom_stack(load=False)
    reader = pv.get_reader(directory)
    assert directory in str(reader)
    assert isinstance(reader, pv.DICOMReader)
    assert reader.path == directory

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert isinstance(mesh, pv.ImageData)
    assert all([mesh.n_points, mesh.n_cells])

    # Test reading single file (*.dcm)
    filename = str(Path(directory) / '1-1.dcm')
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.DICOMReader)
    assert reader.path == filename

    mesh = reader.read()
    assert isinstance(mesh, pv.ImageData)
    assert all([mesh.n_points, mesh.n_cells])


def test_plyreader():
    filename = examples.spherefile
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.PLYReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])


def test_objreader():
    filename = examples.download_doorman(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.OBJReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])


def test_stlreader():
    filename = examples.download_gears(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.STLReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])


def test_tecplotreader():
    filename = examples.download_tecplot_ascii(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.TecplotReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh[0].n_points, mesh[0].n_cells])


def test_vtkreader():
    filename = examples.hexbeamfile
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.VTKDataSetReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])


def test_byureader():
    filename = examples.download_teapot(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.BYUReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])


def test_facetreader():
    filename = examples.download_clown(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.FacetReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])


def test_plot3dmetareader():
    filename = download_file('multi.p3d')
    download_file('multi-bin.xyz')
    download_file('multi-bin.q')
    download_file('multi-bin.f')
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.Plot3DMetaReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    for m in mesh:
        assert all([m.n_points, m.n_cells])


def test_multiblockplot3dreader():
    filename = download_file('multi-bin.xyz')
    q_filename = download_file('multi-bin.q')
    reader = pv.MultiBlockPlot3DReader(filename)
    assert reader.path == filename

    mesh = reader.read()
    for m in mesh:
        assert all([m.n_points, m.n_cells])
        assert len(m.array_names) == 0

    # Reader doesn't yet support reusability
    reader = pv.MultiBlockPlot3DReader(filename)
    reader.add_q_files(q_filename)

    reader.add_function(112)  # add by int
    reader.add_function(pv.reader.Plot3DFunctionEnum.PRESSURE_GRADIENT)  # add by enum
    reader.add_function(reader.KINETIC_ENERGY)  # add by class variable (alias to enum value)
    reader.add_function(reader.ENTROPY)  # add ENTROPY by class variable
    reader.remove_function(170)  # remove ENTROPY by int

    reader.add_function(reader.ENTROPY)
    reader.remove_function(reader.ENTROPY)  # remove by class variable

    mesh = reader.read()
    for m in mesh:
        assert len(m.array_names) > 0

    assert 'MachNumber' in mesh[0].point_data
    assert 'PressureGradient' in mesh[0].point_data
    assert 'KineticEnergy' in mesh[0].point_data
    assert 'Entropy' not in mesh[0].point_data

    reader = pv.MultiBlockPlot3DReader(filename)
    reader.add_q_files([q_filename])
    mesh = reader.read()
    for m in mesh:
        assert len(m.array_names) > 0

    reader = pv.MultiBlockPlot3DReader(filename)

    # get/set of `auto_detect_format`
    reader.auto_detect_format = False
    assert reader.auto_detect_format is False
    reader.auto_detect_format = True
    assert reader.auto_detect_format is True

    # get/set of `preserve_intermediate_functions`
    reader.preserve_intermediate_functions = False
    assert reader.preserve_intermediate_functions is False
    reader.preserve_intermediate_functions = True
    assert reader.preserve_intermediate_functions is True

    # get/set of `gamma`
    reader.gamma = 1.5
    assert reader.gamma == 1.5
    reader.gamma = 99
    assert reader.gamma == 99

    # get/set of `r_gas_constant`
    reader.r_gas_constant = 5
    assert reader.r_gas_constant == 5
    reader.r_gas_constant = 10
    assert reader.r_gas_constant == 10

    # check removing all functions
    reader = pv.MultiBlockPlot3DReader(filename)
    reader.add_q_files(q_filename)
    reader.add_function(reader.ENTROPY)
    reader.remove_all_functions()
    mesh_no_functions = reader.read()
    assert 'ENTROPY' not in mesh_no_functions[0].point_data


def test_binarymarchingcubesreader():
    filename = examples.download_pine_roots(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.BinaryMarchingCubesReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])
    read_mesh = pv.read(filename)
    assert mesh == read_mesh


def test_pvdreader():
    filename = examples.download_wavy(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.PVDReader)
    assert isinstance(reader.reader, pv.core.utilities.reader._PVDReader)
    assert reader.path == filename

    assert reader.number_time_points == 15
    assert reader.time_point_value(1) == 1.0
    assert np.array_equal(reader.time_values, np.arange(0, 15, dtype=float))

    assert reader.active_time_value == reader.time_values[0]

    active_datasets = reader.active_datasets
    assert len(active_datasets) == 1
    active_dataset0 = active_datasets[0]
    assert active_dataset0.time == 0.0
    assert active_dataset0.path == 'wavy/wavy00.vts'
    assert active_dataset0.group == ''
    assert active_dataset0.part == 0

    assert len(reader.datasets) == len(reader.time_values)

    active_readers = reader.active_readers
    assert len(active_readers) == 1
    active_reader = active_readers[0]
    assert isinstance(active_reader, pv.XMLStructuredGridReader)

    reader.set_active_time_value(1.0)
    assert reader.active_time_value == 1.0

    reader.set_active_time_point(2)
    assert reader.active_time_value == 2.0

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert len(mesh) == 1
    assert isinstance(mesh[0], pv.StructuredGrid)


def test_pvdreader_no_time_group():
    filename = examples.download_dual_sphere_animation(load=False)  # download all the files
    # Use a pvd file that has no timestep or group and two parts.
    filename = str(Path(filename).parent / 'dualSphereNoTime.pvd')

    reader = pv.PVDReader(filename)
    assert reader.time_values == [0.0]
    assert reader.active_time_value == 0.0

    assert len(reader.active_datasets) == 2
    for i, dataset in enumerate(reader.active_datasets):
        assert dataset.time == 0.0
        assert dataset.group is None
        assert dataset.part == i


def test_pvdreader_no_filename():
    with pytest.raises(ValueError, match='Filename must be set'):
        _PVDReader().UpdateInformation()


@pytest.mark.skip_windows
def test_pvdreader_no_part_group():
    filename = examples.download_dual_sphere_animation(load=False)  # download all the files
    # Use a pvd file that has no parts and with timesteps.
    filename = str(Path(filename).parent / 'dualSphereAnimation4NoPart.pvd')

    reader = pv.PVDReader(filename)
    assert reader.active_time_value == 0.0
    assert len(reader.active_datasets) == 1

    reader.set_active_time_value(1.0)
    assert len(reader.active_datasets) == 2
    for dataset in reader.active_datasets:
        assert dataset.time == 1.0
        assert dataset.group == ''
        assert dataset.part == 0


def get_cavity_reader():
    filename = examples.download_cavity(load=False)
    return pv.get_reader(filename)


def test_openfoamreader_arrays_time():
    reader = get_cavity_reader()
    assert isinstance(reader, pv.OpenFOAMReader)

    assert reader.number_point_arrays == 0
    assert reader.number_cell_arrays == 2

    assert reader.number_time_points == 6
    assert reader.time_values == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]


def test_openfoamreader_active_time():
    reader = get_cavity_reader()
    assert reader.active_time_value == 0.0
    reader.set_active_time_point(1)
    assert reader.active_time_value == 0.5
    reader.set_active_time_value(1.0)
    assert reader.active_time_value == 1.0

    with pytest.raises(
        ValueError,
        match=r'Not a valid .* time values: \[0.0, 0.5, 1.0, 1.5, 2.0, 2.5\]',
    ):
        reader.set_active_time_value(1000)


def test_openfoamreader_read_data_time_value():
    reader = get_cavity_reader()

    reader.set_active_time_value(0.0)
    data = reader.read()['internalMesh']
    assert np.isclose(data.cell_data['U'][:, 1].mean(), 0.0, 0.0, 1e-10)

    reader.set_active_time_value(0.5)
    data = reader.read()['internalMesh']
    assert np.isclose(data.cell_data['U'][:, 1].mean(), 4.524879113887437e-05, 0.0, 1e-10)

    reader.set_active_time_value(1.0)
    data = reader.read()['internalMesh']
    assert np.isclose(data.cell_data['U'][:, 1].mean(), 4.5253094867803156e-05, 0.0, 1e-10)

    reader.set_active_time_value(1.5)
    data = reader.read()['internalMesh']
    assert np.isclose(data.cell_data['U'][:, 1].mean(), 4.525657641352154e-05, 0.0, 1e-10)

    reader.set_active_time_value(2.0)
    data = reader.read()['internalMesh']
    assert np.isclose(data.cell_data['U'][:, 1].mean(), 4.5258551836013794e-05, 0.0, 1e-10)

    reader.set_active_time_value(2.5)
    data = reader.read()['internalMesh']
    assert np.isclose(data.cell_data['U'][:, 1].mean(), 4.525951953837648e-05, 0.0, 1e-10)


def test_openfoamreader_read_data_time_point():
    reader = get_cavity_reader()

    reader.set_active_time_point(0)
    data = reader.read()['internalMesh']
    assert np.isclose(data.cell_data['U'][:, 1].mean(), 0.0, 0.0, 1e-10)

    reader.set_active_time_point(1)
    data = reader.read()['internalMesh']
    assert np.isclose(data.cell_data['U'][:, 1].mean(), 4.524879113887437e-05, 0.0, 1e-10)

    reader.set_active_time_point(2)
    data = reader.read()['internalMesh']
    assert np.isclose(data.cell_data['U'][:, 1].mean(), 4.5253094867803156e-05, 0.0, 1e-10)

    reader.set_active_time_point(3)
    data = reader.read()['internalMesh']
    assert np.isclose(data.cell_data['U'][:, 1].mean(), 4.525657641352154e-05, 0.0, 1e-10)

    reader.set_active_time_point(4)
    data = reader.read()['internalMesh']
    assert np.isclose(data.cell_data['U'][:, 1].mean(), 4.5258551836013794e-05, 0.0, 1e-10)

    reader.set_active_time_point(5)
    data = reader.read()['internalMesh']
    assert np.isclose(data.cell_data['U'][:, 1].mean(), 4.525951953837648e-05, 0.0, 1e-10)


def test_openfoam_skip_zero_time():
    reader = get_cavity_reader()

    reader.skip_zero_time = True
    assert reader.skip_zero_time is True
    assert 0.0 not in reader.time_values

    # Test from 'True' to 'False'
    reader.skip_zero_time = False
    assert reader.skip_zero_time is False
    assert 0.0 in reader.time_values

    # Test from 'False' to 'True'
    reader.skip_zero_time = True
    assert reader.skip_zero_time is True
    assert 0.0 not in reader.time_values


def test_openfoam_cell_to_point_default():
    reader = get_cavity_reader()
    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert reader.cell_to_point_creation is True
    assert mesh[0].n_arrays == 4

    reader = get_cavity_reader()
    reader.cell_to_point_creation = False
    assert reader.cell_to_point_creation is False
    mesh = reader.read()
    assert mesh[0].n_arrays == 2

    reader = get_cavity_reader()
    mesh = reader.read()
    reader.cell_to_point_creation = True
    assert reader.cell_to_point_creation is True
    assert mesh[0].n_arrays == 4


def test_openfoam_patch_arrays():
    patch_array_key = 'boundary'
    reader_patch_prefix = 'patch/'

    reader = get_cavity_reader()
    assert reader.number_patch_arrays == 4
    assert reader.patch_array_names == [
        'internalMesh',
        f'{reader_patch_prefix}movingWall',
        f'{reader_patch_prefix}fixedWalls',
        f'{reader_patch_prefix}frontAndBack',
    ]
    assert reader.all_patch_arrays_status == {
        'internalMesh': True,
        f'{reader_patch_prefix}movingWall': True,
        f'{reader_patch_prefix}fixedWalls': True,
        f'{reader_patch_prefix}frontAndBack': True,
    }

    # first only read in 'internalMesh'
    for patch_array in reader.patch_array_names[1:]:
        reader.disable_patch_array(patch_array)
    assert reader.all_patch_arrays_status == {
        'internalMesh': True,
        f'{reader_patch_prefix}movingWall': False,
        f'{reader_patch_prefix}fixedWalls': False,
        f'{reader_patch_prefix}frontAndBack': False,
    }
    mesh = reader.read()
    assert mesh.n_blocks == 1
    assert patch_array_key not in mesh.keys()

    # now read in one more patch
    reader = get_cavity_reader()
    reader.disable_all_patch_arrays()
    reader.enable_patch_array('internalMesh')
    reader.enable_patch_array(f'{reader_patch_prefix}fixedWalls')
    mesh = reader.read()
    assert mesh.n_blocks == 2
    assert patch_array_key in mesh.keys()
    assert mesh[patch_array_key].keys() == ['fixedWalls']

    # check multiple patch arrays without 'internalMesh'
    reader = get_cavity_reader()
    reader.disable_patch_array('internalMesh')
    mesh = reader.read()
    assert mesh.n_blocks == 1
    assert patch_array_key in mesh.keys()
    assert mesh[patch_array_key].keys() == ['movingWall', 'fixedWalls', 'frontAndBack']


def test_openfoam_case_type():
    reader = get_cavity_reader()
    reader.case_type = 'decomposed'
    assert reader.case_type == 'decomposed'
    reader.case_type = 'reconstructed'
    assert reader.case_type == 'reconstructed'
    with pytest.raises(ValueError, match=r"Unknown case type 'wrong_value'."):
        reader.case_type = 'wrong_value'


def test_read_cgns():
    filename = examples.download_cgns_structured(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.CGNSReader)
    assert 'CGNS' in str(reader)
    reader.show_progress()
    assert reader._progress_bar is True
    assert_output_type(reader.read(), reader)

    assert reader.distribute_blocks in [True, False]  # don't insist on a VTK default
    reader.distribute_blocks = True
    assert reader.distribute_blocks
    reader.disable_all_bases()
    reader.disable_all_families()
    reader.disable_all_cell_arrays()
    reader.disable_all_point_arrays()
    reader.load_boundary_patch = False
    empty_block = reader.read()
    assert len(empty_block) == 0

    reader.enable_all_bases()
    reader.enable_all_families()
    reader.enable_all_cell_arrays()
    reader.enable_all_point_arrays()

    # check can modify unsteady_pattern
    orig = reader.unsteady_pattern
    reader.unsteady_pattern = not orig
    assert reader.unsteady_pattern is not orig

    # check can modify vector_3d
    orig = reader.vector_3d
    reader.vector_3d = not orig
    assert reader.vector_3d is not orig

    # check can boundary_patch accessible
    assert reader.load_boundary_patch in [True, False]

    reader.hide_progress()
    assert reader._progress_bar is False

    block = reader.read()
    assert len(block[0]) == 12

    # actual block
    assert len(block[0][0].cell_data) == 3

    assert reader.base_array_names == ['SQNZ']
    assert reader.base_array_status('SQNZ') is True

    assert reader.family_array_names == ['inflow', 'outflow', 'sym', 'wall']
    assert reader.family_array_status('inflow') is True


def test_bmp_reader_writer(tmp_path):
    filename = examples.download_masonry_texture(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.BMPReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])

    new_filename = tmp_path / 'new.bmp'
    mesh.save(new_filename)
    assert pv.read(filename) == pv.read(new_filename)


def test_demreader():
    filename = examples.download_st_helens(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.DEMReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])


def test_jpeg_reader_writer(tmp_path):
    filename = examples.download_bird(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.JPEGReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])

    new_filename = tmp_path / 'new.jpg'
    mesh.save(new_filename)
    assert pv.compare_images(filename, new_filename) < 5

    new_filename = tmp_path / 'new.jpeg'
    mesh.save(new_filename)
    assert pv.compare_images(filename, new_filename) < 5


def test_meta_image_reader():
    filename = examples.download_chest(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.MetaImageReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])


def test_nifti_reader_writer(tmp_path):
    filename = examples.download_brain_atlas_with_sides(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.NIFTIReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])

    new_filename = tmp_path / 'new.nii'
    mesh.save(new_filename)
    assert pv.read(filename) == pv.read(new_filename)

    new_filename = tmp_path / 'new.nii.gz'
    mesh.save(new_filename)
    assert pv.read(filename) == pv.read(new_filename)


def test_nrrd_reader():
    filename = examples.download_beach(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.NRRDReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])


def test_png_reader_writer(tmp_path):
    filename = examples.download_vtk_logo(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.PNGReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])

    new_filename = tmp_path / 'new.png'
    mesh.save(new_filename)
    assert pv.read(filename) == pv.read(new_filename)


def test_pnm_reader_writer(tmp_path):
    filename = examples.download_gourds_pnm(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.PNMReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])

    new_filename = tmp_path / 'new.pnm'
    mesh.save(new_filename)
    assert pv.read(filename) == pv.read(new_filename)


def test_slc_reader():
    filename = examples.download_knee_full(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.SLCReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])


def test_tiff_reader_writer(tmp_path):
    filename = examples.download_crater_imagery(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.TIFFReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])

    new_filename = tmp_path / 'new.tif'
    mesh.save(new_filename)
    old = pv.read(filename)
    new = pv.read(new_filename)
    # We should be able to do `assert new == old` but the equality check is too strict since
    # there is floating point error associated with the spacing, so use `np.allclose` instead
    assert np.allclose(old.active_scalars, new.active_scalars)
    assert np.allclose(old.index_to_physical_matrix, new.index_to_physical_matrix)

    new_filename = tmp_path / 'new.tiff'
    mesh.save(new_filename)
    old = pv.read(filename)
    new = pv.read(new_filename)
    assert np.allclose(old.active_scalars, new.active_scalars)
    assert np.allclose(old.index_to_physical_matrix, new.index_to_physical_matrix)


def test_hdr_reader():
    filename = examples.download_parched_canal_4k(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.HDRReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])


def test_avsucd_reader():
    filename = examples.download_cells_nd(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.AVSucdReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])


def test_hdf_reader():
    filename = examples.download_can_crushed_hdf(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.HDFReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])
    assert mesh.n_points == 6724
    assert 'VEL' in mesh.point_data
    assert mesh.n_cells == 4800


def test_xdmf_reader_image_data(tmp_path):
    path = tmp_path / 'image.xdmf'
    path.write_text(
        '<Xdmf Version="2.0"><Domain>'
        '<Grid GridType="Collection" CollectionType="Temporal"><Grid GridType="Uniform">'
        '<Time Value="0.5"/><Topology TopologyType="3DCoRectMesh" Dimensions="3 4 5"/>'
        '<Geometry GeometryType="ORIGIN_DXDYDZ">'
        '<DataItem Dimensions="3" Format="XML">0 0 0</DataItem>'
        '<DataItem Dimensions="3" Format="XML">1 1 1</DataItem>'
        '</Geometry></Grid></Grid></Domain></Xdmf>'
    )
    reader = pv.XdmfReader(path)
    mesh = reader.read()
    assert isinstance(mesh, pv.ImageData)
    assert mesh.dimensions == (5, 4, 3)
    assert_output_type(mesh, reader)


def test_xdmf_reader():
    filename = examples.download_meshio_xdmf(load=False)

    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.XdmfReader)
    assert reader.path == filename

    assert reader.number_time_points == 5
    assert reader.time_values == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert reader.time_point_value(0) == 0.0
    assert reader.time_point_value(1) == 0.25

    assert reader.number_grids == 6
    assert reader.number_point_arrays == 2

    assert reader.point_array_names == ['phi', 'u']
    assert reader.cell_array_names == ['a']

    blocks = reader.read()
    assert_output_type(blocks, reader)
    assert reader.active_time_value == 0.0
    assert np.array_equal(blocks['TimeSeries_meshio']['phi'], np.array([0.0, 0.0, 0.0, 0.0]))
    reader.set_active_time_value(0.25)
    assert reader.active_time_value == 0.25
    blocks = reader.read()
    assert np.array_equal(blocks['TimeSeries_meshio']['phi'], np.array([0.25, 0.25, 0.25, 0.25]))
    reader.set_active_time_value(0.5)
    assert reader.active_time_value == 0.5
    blocks = reader.read()
    assert np.array_equal(blocks['TimeSeries_meshio']['phi'], np.array([0.5, 0.5, 0.5, 0.5]))
    reader.set_active_time_value(0.75)
    assert reader.active_time_value == 0.75
    blocks = reader.read()
    assert np.array_equal(blocks['TimeSeries_meshio']['phi'], np.array([0.75, 0.75, 0.75, 0.75]))
    reader.set_active_time_value(1.0)
    assert reader.active_time_value == 1.0
    blocks = reader.read()
    assert np.array_equal(blocks['TimeSeries_meshio']['phi'], np.array([1.0, 1.0, 1.0, 1.0]))

    reader.set_active_time_point(0)
    assert reader.active_time_value == 0.0

    with pytest.raises(ValueError, match='Not a valid time'):
        reader.set_active_time_value(1000.0)


def test_try_imageio_imread():
    img = _try_imageio_imread(examples.mapfile)
    assert isinstance(img, (imageio.core.util.Array, np.ndarray))


def test_xmlpartitioneddatasetreader(tmpdir):
    tmpfile = tmpdir.join('temp.vtpd')
    partitions = pv.PartitionedDataSet(
        [pv.Wavelet(extent=(0, 10, 0, 10, 0, 5)), pv.Wavelet(extent=(0, 10, 0, 10, 5, 10))],
    )
    partitions.save(tmpfile.strpath)
    reader = pv.get_reader(tmpfile)
    new_partitions = pv.read(tmpfile.strpath)
    assert_output_type(new_partitions, reader)
    assert len(new_partitions) == len(partitions)
    for i, new_partition in enumerate(new_partitions):
        assert isinstance(new_partition, pv.ImageData)
        assert new_partition.n_cells == partitions[i].n_cells


def test_fluent_reader(tmp_path):
    path = tmp_path / 'tetra.cas'
    path.write_text(
        '(0 "tetra")\n(2 3)\n'
        '(10 (0 1 4 0 3))\n(13 (0 1 4 0 0))\n(12 (0 1 1 0 0))\n'
        '(10 (1 1 4 1 3)(\n0 0 0\n1 0 0\n0 1 0\n0 0 1\n))\n'
        '(13 (3 1 4 3 3)(\n1 2 3 1 0\n1 4 2 1 0\n2 4 3 1 0\n1 3 4 1 0\n))\n'
        '(12 (2 1 1 1 2))\n'
        '(45 (2 fluid fluid)())\n(45 (3 wall wall)())\n'
    )
    with pv.VtkErrorCatcher():  # the case file has no data file
        reader = pv.get_reader(path)
        mesh = reader.read()
    assert isinstance(reader, pv.FluentReader)
    assert isinstance(mesh, pv.MultiBlock)
    assert isinstance(mesh[0], pv.UnstructuredGrid)
    assert mesh[0].n_cells == 1
    assert_output_type(mesh, reader)


def test_fluentcffreader():
    filename = examples.download_room_cff(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.FLUENTCFFReader)
    assert reader.path == filename

    blocks = reader.read()
    assert_output_type(blocks, reader)
    assert blocks.n_blocks == 1
    assert isinstance(blocks[0], pv.UnstructuredGrid)
    assert blocks.bounds == (0.0, 4.0, 0.0, 4.0, 0.0, 0.0)


def test_gambitreader():
    filename = examples.download_prism(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.GambitReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])


def test_gaussian_cubes_reader():
    filename = examples.download_m4_total_density(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.GaussianCubeReader)
    assert reader.path == filename

    hb_scale = 1.1
    b_scale = 10.0
    reader.hb_scale = hb_scale
    reader.b_scale = b_scale
    assert reader.hb_scale == hb_scale
    assert reader.b_scale == b_scale

    grid = reader.read(grid=True)
    assert isinstance(grid, pv.ImageData)
    assert_output_type(grid, reader)
    assert all([grid.n_points, grid.n_cells])

    poly = reader.read(grid=False)
    assert isinstance(poly, pv.PolyData)
    assert_output_type(poly, reader)
    assert all([poly.n_points, poly.n_cells])


def test_gesignareader():
    filename = examples.download_e07733s002i009(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.GESignaReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])


def test_pdbreader():
    filename = examples.download_caffeine(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.PDBReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])


def test_particle_reader():
    filename = examples.download_particles(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.ParticleReader)
    assert reader.path == filename

    reader.endian = 'BigEndian'
    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])

    reader.endian = 'LittleEndian'

    with pytest.raises(ValueError, match='Invalid endian:'):
        reader.endian = 'InvalidEndian'


def test_prostar_reader():
    filename = examples.download_prostar(load=False)
    reader = pv.get_reader(filename)
    assert isinstance(reader, pv.ProStarReader)
    assert reader.path == filename

    mesh = reader.read()
    assert_output_type(mesh, reader)
    assert all([mesh.n_points, mesh.n_cells])


@pytest.mark.parametrize('as_reader', [True, False])
def test_grdecl_reader(tmp_path, as_reader):
    def read(content, include_content, **kwargs):
        path = tmp_path

        with Path.open(path / '3x3x3.grdecl', 'w') as f:
            f.write(''.join(content))

        with Path.open(path / '3x3x3_include.grdecl', 'w') as f:
            f.write(''.join(include_content))

        filepath = path / '3x3x3.grdecl'
        if as_reader:
            reader = pv.GRDECLReader(filepath)
            for key, value in kwargs.items():
                setattr(reader, key, value)
            return reader.read()
        else:
            match = (
                '`read_grdecl` is deprecated and will be removed in a future version. '
                'Use `pyvista.read` or `pyvista.GRDECLReader` instead.'
            )
            with pytest.warns(pv.PyVistaDeprecationWarning, match=match):
                return pv.core.utilities.fileio.read_grdecl(filepath, **kwargs)

    path = Path(__file__).parent.parent / 'example_files'

    mesh = pv.read(path / '3x3x3.grdecl')
    assert isinstance(mesh, pv.ExplicitStructuredGrid)

    with Path.open(path / '3x3x3.grdecl') as f:
        content = list(f)

    with Path.open(path / '3x3x3_include.grdecl') as f:
        include_content = list(f)

    # Test base sample file
    grid = read(content, include_content, other_keywords=['KEYWORD'])

    assert grid.n_cells == 27
    assert grid.n_points == 216
    assert np.allclose(grid.cell_data['PORO'].sum(), 0.1 * 27)
    assert grid.user_dict['MAPAXES'] == [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    assert grid.user_dict['MAPUNITS'] == 'METRES'
    assert grid.user_dict['GRIDUNIT'] == 'METRES MAP'
    assert ''.join(grid.user_dict['KEYWORD']) == '1234'
    assert np.count_nonzero(grid.cell_data['vtkGhostType']) == 5
    assert np.allclose(grid.points[:, 1].sum(), 108.0)

    # Test fails
    match = 'Cylindric grids are not supported'
    content_copy = list(content)
    content_copy[1] = content_copy[1].replace('F', 'T')
    with pytest.raises(TypeError, match=match):
        _ = read(content_copy, include_content)

    match = "Unable to generate grid without keyword 'SPECGRID'"
    content_copy = list(content)
    content_copy[0] = content_copy[0].replace('SPECGRID', 'PLACEHOLDER')
    with pytest.raises(ValueError, match=match):
        _ = read(content_copy, include_content)

    # Test relative coordinates
    include_content[5] = include_content[5].replace('METRES MAP', 'METRES')
    grid = read(content, include_content)
    assert np.allclose(grid.points[:, 1].sum(), 324.0)

    # Test relative warnings
    match = 'Unable to convert relative coordinates with different grid and map units'
    include_content_copy = list(include_content)
    include_content_copy[3] = include_content_copy[3].replace('METRES', 'FEET')
    with pytest.warns(UserWarning, match=match):
        _ = read(content, include_content_copy)

    match = "Unable to convert relative coordinates without keyword 'MAPUNITS'"
    include_content_copy = list(include_content)
    include_content_copy[2] = include_content_copy[2].replace('MAPUNITS', 'PLACEHOLDER')
    with pytest.warns(UserWarning, match=match):
        _ = read(content, include_content_copy)

    match = "Unable to convert relative coordinates without keyword 'MAPAXES'"
    include_content_copy = list(include_content)
    include_content_copy[0] = include_content_copy[0].replace('MAPAXES', 'PLACEHOLDER')
    with pytest.warns(UserWarning, match=match):
        _ = read(content, include_content_copy)


def test_erdgcl_reader_properties():
    path = Path(__file__).parent.parent / 'example_files' / '3x3x3.grdecl'

    reader = pv.GRDECLReader(path)
    assert reader.elevation is True
    reader.elevation = False
    assert reader.elevation is False

    assert reader.other_keywords is None
    reader.other_keywords = ['KEYWORD']
    assert reader.other_keywords == ['KEYWORD']

    mesh = reader.read()
    assert isinstance(mesh, pv.ExplicitStructuredGrid)


def test_nek5000_reader():
    # load nek5000 file
    filename = examples.download_nek5000(load=False)

    # test get_reader
    nek_reader = pv.get_reader(filename)
    assert_output_type(nek_reader.read(), nek_reader)

    # test time routines
    # Check correct number of time points
    ntimes = 11
    dt = 0.01
    assert nek_reader.number_time_points == ntimes, 'Checks number of time points'
    assert nek_reader.active_time_point == 0, 'Checks the first time set'

    assert nek_reader.time_values == [dt * i for i in range(ntimes)]

    # check setting and getting of time points and times
    for i in range(ntimes):
        nek_reader.set_active_time_point(i)
        assert nek_reader.active_time_point == i, 'check time point set'

        t = i * dt
        assert nek_reader.time_point_value(i) == t, 'Check correct times'

        assert nek_reader.active_time_value == t, 'Check correct time set'

    # check time setting based on time
    for i in range(ntimes):
        nek_reader.set_active_time_value(i * dt)
        assert nek_reader.active_time_point == i, 'check time point set'

    assert all(
        array in nek_reader.point_array_names
        for array in ['Pressure', 'Velocity', 'Velocity Magnitude']
    )

    match = re.escape('Time point (-1) out of range [0, 10]')
    with pytest.raises(ValueError, match=match):
        nek_reader.set_active_time_point(-1)

    match = re.escape('Time point (11) out of range [0, 10]')
    with pytest.raises(ValueError, match=match):
        nek_reader.set_active_time_point(11)

    # check deactivation of cell array routines
    with pytest.raises(AttributeError):
        _ = nek_reader.number_cell_arrays

    with pytest.raises(AttributeError):
        _ = nek_reader.cell_array_names

    name = 'test'
    with pytest.raises(AttributeError):
        nek_reader.enable_cell_array(name)

    with pytest.raises(AttributeError):
        nek_reader.disable_cell_array(name)

    with pytest.raises(AttributeError):
        nek_reader.cell_array_status(name)

    with pytest.raises(AttributeError):
        nek_reader.enable_all_cell_arrays()

    with pytest.raises(AttributeError):
        nek_reader.disable_all_cell_arrays()

    # check enabling and disabling of point arrays
    for name in nek_reader.point_array_names:
        # Should be enabled by default
        assert nek_reader.point_array_status(name)

        nek_reader.disable_point_array(name)
        assert not nek_reader.point_array_status(name)

        nek_reader.enable_point_array(name)
        assert nek_reader.point_array_status(name)

    # check default clean grid option
    assert nek_reader.reader.GetCleanGrid() == 0

    # check default spectral element IDs
    assert nek_reader.reader.GetSpectralElementIds() == 0

    # check read() method produces the correct dataset
    nek_reader.set_active_time_point(0)
    nek_data = nek_reader.read()
    assert isinstance(nek_data, pv.UnstructuredGrid), 'Check read type is valid'
    assert all(
        key in nek_data.point_data.keys() for key in ['Pressure', 'Velocity', 'Velocity Magnitude']
    )

    # test merge points routines
    assert nek_data.n_points == 8 * 8 * 16 * 16, 'Check n_points without merging points'
    assert 'spectral element id' not in nek_data.cell_data

    # check that different arrays are returned when the time is changed
    # after an initial read() call
    nek_reader.set_active_time_point(1)
    nek_data1 = nek_reader.read()
    for scalar in nek_data.point_data.keys():
        assert not np.array_equal(nek_data.point_data[scalar], nek_data1.point_data[scalar])

    # Note that for some reason merging points after an initial read()
    # has no effect so re-creating reader
    nek_reader = pv.get_reader(filename)

    # check enable merge points
    nek_reader.enable_merge_points()
    assert nek_reader.reader.GetCleanGrid() == 1

    # positively check disable merge points
    nek_reader.disable_merge_points()
    assert nek_reader.reader.GetCleanGrid() == 0

    # re-enable
    nek_reader.enable_merge_points()

    # check enabling of spectral element IDs
    nek_reader.enable_spectral_element_ids()
    assert nek_reader.reader.GetSpectralElementIds() == 1

    # positively check disable spectral element IDs
    nek_reader.disable_spectral_element_ids()
    assert nek_reader.reader.GetSpectralElementIds() == 0
    nek_reader.enable_spectral_element_ids()

    nek_data = nek_reader.read()
    assert nek_data.n_points == (7 * 16 + 1) * (7 * 16 + 1), 'Check n_points with merging points'
    assert 'spectral element id' in nek_data.cell_data


_PICKLE_REFUSAL_MATCH = 'pickle is a Python serialization protocol, not a mesh'


@pytest.mark.parametrize('ext', ['.pkl', '.pickle'])
def test_pv_read_refuses_pickle_extension(tmp_path, ext):
    """``pv.read`` must refuse ``.pkl`` / ``.pickle`` — not a mesh format (CWE-502)."""
    p = tmp_path / f'x{ext}'
    p.write_bytes(b'\x80\x04N.')  # valid pickle of ``None``
    with pytest.raises(ValueError, match=_PICKLE_REFUSAL_MATCH):
        pv.read(p)


@pytest.mark.parametrize('ext', ['.pkl', '.pickle'])
def test_dataobject_save_refuses_pickle_extension(sphere, tmp_path, ext):
    """``DataObject.save`` must refuse ``.pkl`` / ``.pickle``."""
    with pytest.raises(ValueError, match=_PICKLE_REFUSAL_MATCH):
        sphere.save(tmp_path / f'x{ext}')


def test_top_level_read_pickle_stub_raises(sphere):
    """``pv.read_pickle`` / ``pv.save_pickle`` remain importable but refuse."""
    with pytest.raises(ValueError, match=_PICKLE_REFUSAL_MATCH):
        pv.read_pickle('anything.pkl')
    with pytest.raises(ValueError, match=_PICKLE_REFUSAL_MATCH):
        pv.save_pickle('anything.pkl', sphere)


def test_force_ext_pickle_refused(tmp_path):
    """``force_ext='.pkl'`` must not bypass the refusal."""
    p = tmp_path / 'x.vtp'
    p.write_bytes(b'\x80\x04N.')
    with pytest.raises(ValueError, match=_PICKLE_REFUSAL_MATCH):
        pv.read(p, force_ext='.pkl')


@pytest.mark.parametrize('scheme', ['https', 's3'])
@pytest.mark.parametrize('ext', ['.pkl', '.pickle'])
def test_remote_pickle_uri_refused(scheme, ext):
    """Remote ``.pkl`` URIs must refuse before any download attempt (P-1a)."""
    with pytest.raises(ValueError, match=_PICKLE_REFUSAL_MATCH):
        pv.read(f'{scheme}://attacker.example/x{ext}')


def test_exodus_reader_ext():
    # test against mug and exodus to check different valid file
    # extensions: .e and .exo
    reader = pv.ExodusIIReader
    assert reader.extensions == (
        '.e',
        '.ex2',
        '.exii',
        '.exo',
    )

    fname_e = examples.download_mug(load=False)
    fname_exo = examples.download_exodus(load=False)

    e_reader = pv.get_reader(fname_e)
    exo_reader = pv.get_reader(fname_exo)

    assert isinstance(e_reader, pv.ExodusIIReader)
    assert isinstance(exo_reader, pv.ExodusIIReader)

    assert_output_type(e_reader.read(), e_reader)
    assert_output_type(exo_reader.read(), exo_reader)


def test_exodus_reader_core():
    # check internals
    fname_e = examples.download_mug(load=False)
    e_reader = pv.get_reader(fname_e)

    # check enabling of displacements (To match functionality
    # from read_exodus)
    e_reader.enable_displacements()
    assert e_reader.reader.GetApplyDisplacements() == 1
    assert e_reader.reader.GetDisplacementMagnitude() == 1.0

    e_reader.disable_displacements()
    assert e_reader.reader.GetApplyDisplacements() == 0

    # check number of cell and point arrays and their names
    assert e_reader.number_point_arrays == 2
    assert e_reader.number_cell_arrays == 1

    assert all(array in e_reader.point_array_names for array in ['convected', 'diffused'])

    assert 'aux_elem' in e_reader.cell_array_names

    # check enabling and disabling of point arrays
    for name in e_reader.point_array_names:
        # Should be enabled by default
        assert e_reader.point_array_status(name)

        e_reader.disable_point_array(name)
        assert not e_reader.point_array_status(name)

        e_reader.enable_point_array(name)
        assert e_reader.point_array_status(name)

    # check enabling and disabling of cell arrays
    for name in e_reader.cell_array_names:
        # Should be enabled by default
        assert e_reader.cell_array_status(name)

        e_reader.disable_cell_array(name)
        assert not e_reader.cell_array_status(name)

        e_reader.enable_cell_array(name)
        assert e_reader.cell_array_status(name)

    # check global arrays handling
    assert e_reader.number_global_arrays == 1

    for name in e_reader.global_array_names:
        # Should not be enabled by default
        assert not e_reader.global_array_status(name)

        e_reader.enable_global_array(name)
        assert e_reader.global_array_status(name)

        e_reader.disable_global_array(name)
        assert not e_reader.cell_array_status(name)

    e_reader.enable_all_global_arrays()
    e_reader.disable_all_global_arrays()
    e_reader.enable_all_global_arrays()

    table = e_reader.read_global()
    assert table.keys() == ['func_pp', 'Time']
    assert table.n_rows == 21

    # test time routines
    ntimes = 21
    dt = 0.1

    # check correct number of time points
    assert e_reader.number_time_points == ntimes, 'Checks number of time points'
    assert e_reader.reader.GetTimeStep() == 0, 'Checks the first time set'

    assert np.allclose(e_reader.time_values, [dt * i for i in range(ntimes)], atol=1e-8, rtol=1e-8)

    # check setting and getting of time points and times
    for i in range(ntimes):
        e_reader.set_active_time_point(i)
        assert e_reader.reader.GetTimeStep() == i, 'check time point set'

        tp = e_reader.reader.GetTimeStep()
        assert tp == i, 'Check underlying reader time step setting'

        t = i * dt
        assert np.isclose(e_reader.time_point_value(i), t, atol=1e-8, rtol=1e-8), (
            'Check correct times'
        )

        assert np.isclose(e_reader.active_time_value, t, atol=1e-8, rtol=1e-8), (
            'Check correct time set'
        )

    # check time setting based on time
    for i, t in enumerate(e_reader.time_values):
        e_reader.set_active_time_value(t)
        assert e_reader.reader.GetTimeStep() == i, 'check time point set'

    # check for error if time not present
    bad_time = 1.25
    err_msg = re.escape(f'Time {bad_time} not present. Available times are {e_reader.time_values}')
    with pytest.raises(ValueError, match=err_msg):
        e_reader.set_active_time_value(1.25)

    # check read with point and cell arrays present
    multiblock = e_reader.read()

    unstruct = multiblock[0][0]

    assert isinstance(unstruct, pv.UnstructuredGrid)
    for key in e_reader.point_array_names:
        assert key in unstruct.point_data.keys()

    for key in e_reader.cell_array_names:
        assert key in unstruct.cell_data.keys()


def test_exodus_reader_global_arrays():
    reader = pv.get_reader(examples.download_parallel_exodus(load=False))

    expected_names = ['KE', 'XMOM', 'YMOM', 'ZMOM', 'NSTEPS', 'TMSTEP']
    assert reader.number_global_arrays == len(expected_names)
    assert reader.global_array_names == expected_names

    reader.enable_all_global_arrays()
    for name in expected_names:
        assert reader.global_array_status(name)

    reader.disable_all_global_arrays()
    for name in expected_names:
        assert not reader.global_array_status(name)


def _test_block_names(block, names):
    assert block.number == len(names)
    assert block.names == names

    block.enable_all()

    for name in names:
        assert block.status(name)

    block.disable_all()

    for name in names:
        assert not block.status(name)

    for name in names:
        block.enable(name)
        assert block.status(name)

    for name in names:
        block.disable(name)
        assert not block.status(name)


def _test_block_arrays(block, array_names):
    assert block.number_arrays == len(array_names)
    assert block.array_names == array_names
    block.enable_all_arrays()

    for array_name in array_names:
        assert block.array_status(array_name) is True

    block.disable_all_arrays()
    for array_name in array_names:
        assert block.array_status(array_name) is False

    for array_name in array_names:
        block.enable_array(array_name)
        assert block.array_status(array_name) is True

    for array_name in array_names:
        block.disable_array(array_name)
        assert block.array_status(array_name) is False


def test_exodus_blocks():
    fname_e = examples.download_mug(load=False)
    e_reader = pv.get_reader(fname_e)

    # test instantiation with invalid object type
    match = re.escape('object_type is invalid')
    with pytest.raises(ValueError, match=match):
        # 15 is not associated with ObjectType enum in the
        # vtkExodusIIReader
        pv.ExodusIIBlockSet(e_reader, 15)

    # tests all core routines for each block and set that contains
    # blocks and sets in the examples
    _test_block_names(e_reader.element_blocks, ['Unnamed block ID: 1', 'Unnamed block ID: 76'])

    _test_block_names(e_reader.side_sets, ['bottom', 'top'])

    _test_block_names(e_reader.node_sets, ['Unnamed set ID: 1', 'Unnamed set ID: 2'])

    _test_block_arrays(e_reader.element_blocks, ['aux_elem'])

    # Test example with set arrays
    fname_e = examples.download_biplane(load=False)
    e_reader = pv.get_reader(fname_e)
    _test_block_arrays(e_reader.side_sets, ['PressureRMS'])

    # check construct_result_array for those that do not have blocks in the example
    number_method = e_reader.face_blocks._construct_result_method('GetNumberOf', 's')
    assert number_method == e_reader._reader.GetNumberOfFaceResultArrays

    number_method = e_reader.edge_blocks._construct_result_method('GetNumberOf', 's')
    assert number_method == e_reader._reader.GetNumberOfEdgeResultArrays

    number_method = e_reader.element_sets._construct_result_method('GetNumberOf', 's')
    assert number_method == e_reader._reader.GetNumberOfElementSetResultArrays

    number_method = e_reader.face_sets._construct_result_method('GetNumberOf', 's')
    assert number_method == e_reader._reader.GetNumberOfFaceSetResultArrays


def test_parallel_exodus_reader():
    reader = pv.get_reader(examples.download_parallel_exodus(load=False))
    assert isinstance(reader, pv.PExodusIIReader)

    element_block_names = ['Unnamed block ID: 1', 'Unnamed block ID: 2']
    side_set_names = ['Unnamed set ID: 4']
    point_array_names = ['ACCL', 'DISPL', 'VEL']

    assert reader.element_blocks.names == element_block_names
    assert reader.element_blocks.array_names == ['EQPS']
    assert reader.side_sets.names == side_set_names
    assert reader.side_sets.array_names == []

    mesh = reader.read()
    element_blocks = mesh['Element Blocks']
    side_sets = mesh['Side Sets']

    assert element_blocks.keys() == element_block_names
    assert side_sets.keys() == side_set_names

    for block in element_blocks:
        assert block.point_data.keys() == point_array_names
        assert block.cell_data.keys() == ['EQPS', 'ObjectId']

    for side_set in side_sets:
        assert side_set.point_data.keys() == point_array_names
        assert side_set.cell_data.keys() == ['ObjectId']


def test_exodus_reader_animate_mode_shapes():
    fname_e = examples.download_mug(load=False)
    e_reader = pv.get_reader(fname_e)

    # check default value matches vtkExodusIIReader default
    default = bool(e_reader.reader.GetAnimateModeShapes())
    assert e_reader.animate_mode_shapes == default

    # check setter
    e_reader.animate_mode_shapes = True
    assert e_reader.reader.GetAnimateModeShapes() == 1

    e_reader.animate_mode_shapes = False
    assert e_reader.reader.GetAnimateModeShapes() == 0


def test_exodus_reader_side_set_arrays():
    fname_e = examples.download_mug(load=False)
    e_reader = pv.get_reader(fname_e)

    expected_names = ['bottom', 'top']

    # check count and names
    assert e_reader.number_side_set_arrays == len(expected_names)
    assert e_reader.side_set_array_names == expected_names

    # check all enabled by default (matching read_exodus default behavior)
    for name in expected_names:
        assert e_reader.side_set_array_status(name)

    # check disable/enable by name
    for name in expected_names:
        e_reader.disable_side_set_array(name)
        assert not e_reader.side_set_array_status(name)

        e_reader.enable_side_set_array(name)
        assert e_reader.side_set_array_status(name)

    # check disable/enable by index
    for i, _ in enumerate(expected_names):
        e_reader.disable_side_set_array(i)
        assert not e_reader.side_set_array_status(i)

        e_reader.enable_side_set_array(i)
        assert e_reader.side_set_array_status(i)

    # check enable_all / disable_all
    e_reader.disable_all_side_set_arrays()
    for name in expected_names:
        assert not e_reader.side_set_array_status(name)

    e_reader.enable_all_side_set_arrays()
    for name in expected_names:
        assert e_reader.side_set_array_status(name)


@pytest.mark.parametrize('sideset', [1.0, None, object(), np.array([])])
def test_exodus_reader_side_set_array_raises(sideset):
    e_reader = pv.get_reader(examples.download_mug(load=False))
    match = re.escape(f'Could not parse sideset ID/name: {sideset}')

    with pytest.raises(TypeError, match=match):
        e_reader.enable_side_set_array(sideset)

    with pytest.raises(TypeError, match=match):
        e_reader.disable_side_set_array(sideset)

    with pytest.raises(TypeError, match=match):
        e_reader.side_set_array_status(sideset)


def test_vtu_series_reader():
    filename = examples.download_file('vtu_series/wavy.zip')
    reader = pv.get_reader(filename[0])
    assert filename[0].endswith('.vtu.series')
    assert isinstance(reader, pv.SeriesReader)
    assert isinstance(reader.reader, pv.core.utilities.reader._SeriesReader)

    assert reader.path == filename[0]

    assert reader.number_time_points == 15
    assert reader.time_point_value(1) == 1.0
    assert np.array_equal(reader.time_values, np.arange(0, 15, dtype=float))

    assert reader.active_time_value == reader.time_values[0]

    active_dataset = reader.active_dataset
    assert active_dataset.time == 0.0
    assert active_dataset.name == 'ts/mesh_0.vtu'

    assert len(reader.datasets) == len(reader.time_values)

    assert isinstance(reader.active_reader, pv.XMLUnstructuredGridReader)

    reader.set_active_time_value(1.0)
    assert reader.active_time_value == 1.0

    reader.set_active_time_point(2)
    assert reader.active_time_value == 2.0

    mesh = reader.read()
    assert isinstance(mesh, pv.UnstructuredGrid)


@pytest.mark.parametrize(
    ('files', 'match'),
    [
        pytest.param(
            '{ "name" : "ts/mesh_0.vti", "time" : 0.0 },\n'
            '    { "name" : "ts/mesh_1.vti", "time" : 1.0 },\n'
            '    { "name" : "ts/mesh_2.vti", "time" : 2.0 }',
            r'Dataset extension .vti does not match series file parent extension',
            id='inconsistent_with_parent',
        ),
        pytest.param(
            '{ "name" : "ts/mesh_0.vtu", "time" : 0.0 },\n'
            '    { "name" : "ts/mesh_1.vti", "time" : 1.0 },\n'
            '    { "name" : "ts/mesh_2.vtp", "time" : 2.0 }',
            'Datasets in series file have multiple extensions',
            id='inconsistent_among_children',
        ),
        pytest.param('', 'No datasets found in series file', id='empty'),
    ],
)
def test_forbid_invalid_series_file(tmp_path: Path, files, match):
    """A series file disagreeing with its own name or itself is rejected."""
    series = f'{{\n"file-series-version" : "1.0",\n"files" : [\n    {files}\n    ]\n}}\n'
    Path(tmp_path / 'mesh.vtu.series').write_text(series)

    with pytest.raises(ValueError, match=match):
        pv.get_reader(tmp_path / 'mesh.vtu.series')


@pytest.mark.parametrize('series_name', ['mesh.VTP.SERIES', 'mesh.vtp.series'])
def test_series_reader_uppercase_extension(tmp_path: Path, series_name):
    """A series reads when its extensions are uppercase."""
    sphere = pv.Sphere()
    sphere.save(tmp_path / 'mesh_0.VTP')
    series = '{"file-series-version": "1.0", "files": [{"name": "mesh_0.VTP", "time": 0.0}]}'
    (tmp_path / series_name).write_text(series)

    assert pv.read(tmp_path / series_name) == sphere


def test_series_reader_non_ascii_dataset_name(tmp_path: Path):
    """Series files are UTF-8, regardless of the locale encoding."""
    sphere = pv.Sphere()
    sphere.save(tmp_path / 'mesh_é.vtp')
    series = '{"file-series-version": "1.0", "files": [{"name": "mesh_é.vtp", "time": 0.0}]}'
    (tmp_path / 'mesh.vtp.series').write_text(series, encoding='utf-8')

    assert pv.read(tmp_path / 'mesh.vtp.series') == sphere


def test_vrml_reader():
    filename = examples.download_grasshopper(load=False)
    reader = pv.get_reader(filename)
    mesh = reader.read()
    assert isinstance(mesh, pv.MultiBlock)


def test_threeds_reader():
    filename = examples.download_flamingo(load=False)
    reader = pv.get_reader(filename)
    mesh = reader.read()
    assert isinstance(mesh, pv.MultiBlock)

    # Necessary to check bounds since these will be uninitialized if Update()
    # wasn't called when reading
    expected_bounds = pv.BoundsTuple(
        x_min=-5.379246234893799,
        x_max=5.364696979522705,
        y_min=-1.9769330024719238,
        y_max=2.731842041015625,
        z_min=-7.883847236633301,
        z_max=5.437096118927002,
    )

    assert np.allclose(mesh.bounds, expected_bounds)


def test_returned_mesh_types():
    assert pv.STLReader.returned_mesh_types() == (pv.PolyData,)
    assert pv.GaussianCubeReader.returned_mesh_types() == (pv.ImageData, pv.PolyData)
    assert pv.ExodusIIReader.returned_mesh_types() == (pv.MultiBlock,)
    assert pv.CGNSReader.returned_mesh_types() == (pv.MultiBlock,)
    assert pv.SeriesReader.returned_mesh_types() == (pv.DataObject,)
    for reader_cls, names in pv.core.utilities.reader._CLASS_READER_RETURN_TYPE.items():
        if reader_cls is pv.SeriesReader:
            continue
        names_ = (names,) if isinstance(names, str) else names
        assert [typ.__name__ for typ in reader_cls.returned_mesh_types()] == list(names_)


class _ThirdPartyMesh(pv.PolyData): ...


def test_returned_mesh_types_third_party_mesh():
    class ClassReader(pv.BaseReader[_ThirdPartyMesh]): ...

    class NameReader(pv.BaseReader['_ThirdPartyMesh']): ...

    class NotAMeshReader(pv.BaseReader['Path']): ...  # type: ignore[type-var]

    assert ClassReader.returned_mesh_types() == (_ThirdPartyMesh,)
    assert NameReader.returned_mesh_types() == (_ThirdPartyMesh,)
    match = 'NotAMeshReader declares'
    with pytest.raises(TypeError, match=match):
        NotAMeshReader.returned_mesh_types()


def test_returned_mesh_types_warns_none_declared():
    match = (
        'BaseReader declares no mesh types, so the type it returns is unknown. '
        'Declare them as BaseReader[pv.PolyData].'
    )
    with pytest.warns(UserWarning, match=re.escape(match)):
        assert pv.BaseReader.returned_mesh_types() == ()


def test_can_read():
    assert pv.STLReader.can_read('mesh.stl')
    assert pv.STLReader.can_read(Path('dir') / 'MESH.STL')
    assert not pv.STLReader.can_read('mesh.vtp')
    assert not pv.STLReader.can_read('mesh')
    assert not pv.BaseReader.can_read('mesh.stl')
    assert pv.PExodusIIReader.can_read('mesh.e.4.0')
    assert not pv.ExodusIIReader.can_read('mesh.e.4.0')
    for _, reader_cls in pv.BaseReader._get_extension_pattern_mappings():
        assert not reader_cls.can_read('mesh.stl')
    for ext, reader_cls in pv.core.utilities.reader._CLASS_READERS.items():
        assert reader_cls.can_read(f'mesh{ext}')
