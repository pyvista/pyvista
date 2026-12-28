from __future__ import annotations

import copy
from dataclasses import dataclass
import inspect
import itertools
import os
from pathlib import Path
import shutil
from types import FunctionType
from types import ModuleType
from typing import TYPE_CHECKING
from typing import Any
from typing import get_overloads

import numpy as np
import pytest

import pyvista as pv
from pyvista.examples import downloads
from pyvista.examples import examples
from pyvista.examples import planets
from pyvista.examples._dataset_loader import _DOWNLOADABLE_TYPES
from pyvista.examples._dataset_loader import _DatasetLoader
from pyvista.examples._dataset_loader import _download_dataset
from pyvista.examples._dataset_loader import _DownloadableFile
from pyvista.examples._dataset_loader import _format_file_size
from pyvista.examples._dataset_loader import _get_all_nested_filepaths
from pyvista.examples._dataset_loader import _get_file_or_folder_ext
from pyvista.examples._dataset_loader import _get_file_or_folder_size
from pyvista.examples._dataset_loader import _load_and_merge
from pyvista.examples._dataset_loader import _load_as_cubemap
from pyvista.examples._dataset_loader import _load_as_multiblock
from pyvista.examples._dataset_loader import _MultiFileDatasetLoader
from pyvista.examples._dataset_loader import _MultiFileDownloadableDatasetLoader
from pyvista.examples._dataset_loader import _SingleFileDatasetLoader
from pyvista.examples._dataset_loader import _SingleFileDownloadableDatasetLoader
from pyvista.examples.planets import _download_dataset_texture

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass
class DatasetLoaderTestCase:
    dataset_name: str
    dataset_function: tuple[str, FunctionType]
    dataset_loader: tuple[str, _DatasetLoader]


@pytest.fixture(autouse=True)
def ignore_local_vtk_data_cache(monkeypatch):
    """Ignore local cache and force SOURCE to always be _DEFAULT_VTK_DATA_SOURCE for tests."""
    monkeypatch.setattr(downloads, 'SOURCE', downloads._DEFAULT_VTK_DATA_SOURCE)


def _generate_dataset_loader_test_cases_from_module(
    module: ModuleType,
) -> list[DatasetLoaderTestCase]:
    # Generate test cases by module with all dataset functions and their respective file loaders.
    test_cases_dict: dict = {}

    def add_to_dict(func: str, dataset_function: Callable[[], Any]):
        # Function for stuffing example functions into a dict.
        # We use a dict to allow for any entry to be made based on example name alone.
        # This way, we can defer checking for any mismatch between the download functions
        # and file loaders to test time.
        nonlocal test_cases_dict
        if func.startswith('_dataset_'):
            dataset_name = func.split('_dataset_')[1]
            key = 'dataset_loader'
        elif func.startswith('download_'):
            dataset_name = func.split('download_')[1]
            key = 'dataset_function'
        elif func.startswith('load_'):
            dataset_name = func.split('load_')[1]
            key = 'dataset_function'
        else:  # pragma: no cover -- parametrize covers every case
            msg = f'Invalid case specified: {(func, dataset_function)}'
            raise RuntimeError(msg)
        test_cases_dict.setdefault(dataset_name, {})
        test_cases_dict[dataset_name][key] = (func, dataset_function)

    module_members = dict(inspect.getmembers(module))

    # Collect all `download_<name> or `load_<name>` functions
    def _is_dataset_function(name, item):
        return isinstance(item, FunctionType) and name.startswith(('download_', 'load_'))

    dataset_functions = {
        name: item for name, item in module_members.items() if _is_dataset_function(name, item)
    }
    # Remove special case which is not a dataset function
    dataset_functions.pop('download_file', None)
    list(itertools.starmap(add_to_dict, dataset_functions.items()))

    # Collect all `_dataset_<name>` file loaders
    dataset_file_loaders = {
        name: item
        for name, item in module_members.items()
        if name.startswith('_dataset_') and isinstance(item, _DatasetLoader)
    }
    list(itertools.starmap(add_to_dict, dataset_file_loaders.items()))

    # Flatten dict
    test_cases_list: list[DatasetLoaderTestCase] = []
    for name, content in sorted(test_cases_dict.items()):
        dataset_function = content.setdefault('dataset_function', None)
        dataset_loader = content.setdefault('dataset_loader', None)
        test_case = DatasetLoaderTestCase(
            dataset_name=name,
            dataset_function=dataset_function,
            dataset_loader=dataset_loader,
        )
        test_cases_list.append(test_case)

    return test_cases_list


def _get_mismatch_fail_msg(test_case: DatasetLoaderTestCase):
    if test_case.dataset_function is None:
        return (
            f"A file loader:\n\t'{test_case.dataset_loader[0]}'"
            f'\n\t{test_case.dataset_loader[1]}\n'
            f'was found but is missing a corresponding download function.\n\n'
            f'Expected to find a function named:'
            f"\n\t'download_{test_case.dataset_name}'\nGot: {test_case.dataset_function}"
        )
    elif test_case.dataset_loader is None:
        return (
            f"A download function:\n\t'{test_case.dataset_function[0]}'"
            f'\n\t{test_case.dataset_function[1]}\n'
            f'was found but is missing a corresponding file loader.\n\n'
            f'Expected to find a loader named:'
            f"\n\t'_dataset_{test_case.dataset_name}'\nGot: {test_case.dataset_loader}"
        )
    else:
        return None


@pytest.fixture
def examples_local_repository_tmp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create a local repository with a bunch of datasets available for download."""
    # setup
    (repository_path := tmp_path / 'repo').mkdir()

    downloadable_basenames = [
        'airplane.ply',
        'hexbeam.vtk',
        'sphere.ply',
        'uniform.vtk',
        'rectilinear.vtk',
        'globe.vtk',
        '2k_earth_daymap.jpg',
        'channels.vti',
        'pyvista_logo.png',
    ]

    # copy datasets from the pyvista repo to the local repository

    [
        shutil.copyfile(Path(examples.dir_path) / base, repository_path / base)
        for base in downloadable_basenames
    ]

    # create a zipped copy of the datasets and include the zip with repository
    shutil.make_archive(tmp_path / 'archive', 'zip', repository_path)
    shutil.move(tmp_path / 'archive.zip', repository_path / 'archive.zip')
    downloadable_basenames.append('archive.zip')

    # initialize downloads fetcher from the existing one
    FETCHER = copy.deepcopy(downloads.FETCHER)
    for base in downloadable_basenames:
        FETCHER.registry[base] = None
    FETCHER.base_url = str(repository_path) + '/'
    (cache_path := tmp_path / 'cache').mkdir()
    FETCHER.path = cache_path

    monkeypatch.setattr(downloads, 'FETCHER', FETCHER)
    monkeypatch.setattr(downloads, '_FILE_CACHE', True)
    monkeypatch.setattr(downloads, 'USER_DATA_PATH', cache_path)

    return repository_path


@pytest.mark.usefixtures('examples_local_repository_tmp_dir')
@pytest.mark.parametrize('use_archive', [True, False])
@pytest.mark.parametrize(
    'file_loader',
    [_SingleFileDatasetLoader, _DownloadableFile, _SingleFileDownloadableDatasetLoader],
)
def test_single_file_loader(file_loader, use_archive):
    basename = 'pyvista_logo.png'
    if use_archive and issubclass(file_loader, _DOWNLOADABLE_TYPES):
        file_loader = file_loader('archive.zip', target_file=basename)
        expected_path_is_absolute = False
    else:
        file_loader = file_loader(basename)
        expected_path_is_absolute = True

    # test initial path
    (path,) = file_loader.paths
    assert os.path.basename(path) == basename
    assert not os.path.isfile(path)

    if expected_path_is_absolute:
        assert os.path.isabs(path)
    else:
        assert not os.path.isabs(path)

    # test download
    if isinstance(file_loader, _DOWNLOADABLE_TYPES):
        (path_download,) = file_loader.download()
        assert os.path.isfile(path_download)
        assert os.path.isabs(path_download)
        assert file_loader.paths == (path_download,)
        assert 'https://github.com/pyvista/data/raw/master/Data/' in file_loader.source_urls[0]
        assert 'https://github.com/pyvista/data/blob/master/Data/' in file_loader.web_urls[0]
    else:
        with pytest.raises(AttributeError):
            file_loader.download()
        # download manually to continue test
        downloads.download_file(basename)

    # test load
    if isinstance(file_loader, (_SingleFileDatasetLoader, _SingleFileDownloadableDatasetLoader)):
        assert isinstance(file_loader, _DatasetLoader)
        dataset = file_loader.load()
        assert file_loader.dataset is None
        file_loader.load_and_store_dataset()
        assert isinstance(dataset, pv.DataSet)
    else:
        with pytest.raises(AttributeError):
            file_loader.load()

    assert os.path.isfile(file_loader.paths[0])


def test_single_file_loader_reader_left_out_when_file_missing(tmp_path):
    """A path which does not exist resolves to no reader rather than raising."""
    loader = _SingleFileDatasetLoader(str(tmp_path / 'gone.vtk'))
    assert loader._readers == (None,)


def test_single_file_loader_reader_left_out_for_directory(tmp_path):
    """Test a directory with no reader yields no reader instead of raising."""
    loader = _SingleFileDatasetLoader(str(tmp_path))
    assert loader._readers == (None,)
    assert loader.unique_reader_types == ()


def test_single_file_loader_from_directory(examples_local_repository_tmp_dir):
    # Make sure directory only contains dataset files
    Path(examples_local_repository_tmp_dir, 'archive.zip').unlink()

    # Test all datasets loaded as multiblock
    filenames = sorted(
        [Path(fname).stem for fname in Path(examples_local_repository_tmp_dir).iterdir()],
    )
    loader = _SingleFileDatasetLoader(examples_local_repository_tmp_dir)
    dataset = loader.load()
    assert isinstance(dataset, pv.MultiBlock)
    assert dataset.n_blocks == len(filenames)
    assert dataset.keys() == filenames


@pytest.mark.parametrize('load_func', [_load_as_multiblock, _load_and_merge, None])
@pytest.mark.usefixtures('examples_local_repository_tmp_dir')
def test_multi_file_loader(load_func):
    basename_loaded1 = 'airplane.ply'
    basename_loaded2 = 'hexbeam.vtk'
    basename_not_loaded = 'pyvista_logo.png'

    file_loaded1 = _SingleFileDownloadableDatasetLoader(basename_loaded1)
    file_loaded2 = _SingleFileDownloadableDatasetLoader(basename_loaded2)
    file_not_loaded = _DownloadableFile(basename_not_loaded)

    expected_airplane = examples.load_airplane()
    expected_hexbeam = examples.load_hexbeam()

    def files_func():
        return file_loaded1, file_loaded2, file_not_loaded

    multi_file_loader = _MultiFileDownloadableDatasetLoader(files_func, load_func=load_func)
    # test files func is not called when initialized
    assert multi_file_loader._file_loaders_ is None

    path = multi_file_loader.paths
    assert multi_file_loader._file_loaders_ is not None
    assert isinstance(path, tuple)
    assert all(os.path.isabs(file) for file in path)
    assert len(path) == 3

    loadable_paths = multi_file_loader.loadable_paths
    assert isinstance(loadable_paths, tuple)
    assert all(os.path.isabs(file) for file in loadable_paths)
    assert len(loadable_paths) == 2
    assert basename_not_loaded not in loadable_paths

    # test download
    path_download = multi_file_loader.download()
    assert path_download == path
    assert all(os.path.isfile(file) for file in path_download)
    assert all(
        'https://github.com/pyvista/data/raw/master/Data/' in url
        for url in multi_file_loader.source_urls
    )
    assert all(
        'https://github.com/pyvista/data/blob/master/Data/' in url
        for url in multi_file_loader.web_urls
    )

    # test load
    # test calling load does not store the dataset internally
    assert multi_file_loader.dataset is None
    dataset_loaded = multi_file_loader.load()
    assert multi_file_loader.dataset is None

    # test load and store the dataset
    dataset_stored = multi_file_loader.load_and_store_dataset()
    # same dataset is stored, but different instance from previously loaded
    assert dataset_loaded is not dataset_stored
    if isinstance(dataset_loaded, pv.MultiBlock):
        assert np.array_equal(dataset_loaded[0].points, dataset_stored[0].points)
    else:
        assert np.array_equal(dataset_loaded.points, dataset_stored.points)
    # test calling load() again still returns yet another instance
    dataset_loaded2 = multi_file_loader.load()
    assert dataset_loaded2 is not dataset_stored
    assert dataset_loaded2 is not dataset_loaded

    if load_func is _load_as_multiblock or None:
        assert isinstance(dataset_loaded, pv.MultiBlock)
        assert dataset_loaded.keys() == ['airplane', 'hexbeam']
        assert np.array_equal(dataset_loaded[0].points, expected_airplane.points)
        assert np.array_equal(dataset_loaded[1].points, expected_hexbeam.points)
        assert len(dataset_loaded) == 2
    elif load_func is _load_and_merge:
        assert isinstance(dataset_loaded, pv.UnstructuredGrid)
        expected = pv.merge((expected_airplane, expected_hexbeam))
        assert np.array_equal(dataset_loaded.points, expected.points)


@pytest.fixture
def dataset_loader_one_file_local():
    # Test 'download' for a local built-in dataset
    loader = _SingleFileDownloadableDatasetLoader(examples.antfile)
    loader.download()
    loader.load_and_store_dataset()
    return loader


def test_dataset_loader_one_file_local(dataset_loader_one_file_local):
    loader = dataset_loader_one_file_local
    assert len(loader.paths) == 1
    assert loader.num_files == 1
    assert sum(loader._file_sizes) == 17941
    assert loader.total_size == '17.9 KB'
    assert loader.unique_extensions == ('.ply',)
    assert isinstance(loader._readers[0], pv.PLYReader)
    assert loader.unique_reader_types == (pv.PLYReader,)
    assert isinstance(loader.dataset, pv.PolyData)
    assert isinstance(loader.dataset_iterable[0], pv.PolyData)
    assert loader.unique_dataset_types == (pv.PolyData,)
    assert loader.source_names == ('ant.ply',)
    assert loader.source_urls == (
        'https://github.com/pyvista/pyvista/raw/main/pyvista/examples/ant.ply',
    )
    assert loader.web_urls == (
        'https://github.com/pyvista/pyvista/blob/main/pyvista/examples/ant.ply',
    )
    assert loader.unique_cell_types == (pv.CellType.TRIANGLE,)


@pytest.fixture
def dataset_loader_one_file():
    loader = _SingleFileDownloadableDatasetLoader('cow.vtp')
    loader.download()
    loader.load_and_store_dataset()
    return loader


def test_dataset_loader_one_file(dataset_loader_one_file):
    loader = dataset_loader_one_file
    assert len(loader.paths) == 1
    assert loader.num_files == 1
    assert sum(loader._file_sizes) == 60449
    assert loader.total_size == '60.4 KB'
    assert loader.unique_extensions == ('.vtp',)
    assert isinstance(loader._readers[0], pv.XMLPolyDataReader)
    assert loader.unique_reader_types == (pv.XMLPolyDataReader,)
    assert isinstance(loader.dataset, pv.PolyData)
    assert isinstance(loader.dataset_iterable[0], pv.PolyData)
    assert loader.unique_dataset_types == (pv.PolyData,)
    assert loader.source_names == ('cow.vtp',)
    assert loader.source_urls == ('https://github.com/pyvista/data/raw/master/Data/cow.vtp',)
    assert loader.web_urls == ('https://github.com/pyvista/data/blob/master/Data/cow.vtp',)
    assert loader.unique_cell_types == (
        pv.CellType.TRIANGLE,
        pv.CellType.POLYGON,
        pv.CellType.QUAD,
    )


@pytest.fixture
def dataset_loader_two_files_one_loadable():
    def _files_func():
        loadable = _SingleFileDownloadableDatasetLoader('HeadMRVolume.mhd')
        not_loadable = _DownloadableFile('HeadMRVolume.raw')
        return loadable, not_loadable

    loader = _MultiFileDownloadableDatasetLoader(_files_func)
    loader.download()
    loader.load_and_store_dataset()
    return loader


def test_dataset_loader_two_files_one_loadable(dataset_loader_two_files_one_loadable):
    loader = dataset_loader_two_files_one_loadable
    assert len(loader.paths) == 2
    assert loader.num_files == 2
    assert sum(loader._file_sizes) == 125223
    assert loader.total_size == '125.2 KB'
    assert loader.unique_extensions == ('.mhd', '.raw')
    assert pv.get_ext(loader.paths[0]) == '.mhd'
    assert pv.get_ext(loader.paths[1]) == '.raw'
    assert len(loader._readers) == 2
    assert isinstance(loader._readers[0], pv.MetaImageReader)
    assert loader._readers[1] is None
    assert loader.unique_reader_types == (pv.MetaImageReader,)
    assert isinstance(loader.dataset, pv.ImageData)
    assert isinstance(loader.dataset_iterable[0], pv.ImageData)
    assert loader.unique_dataset_types == (pv.ImageData,)
    assert loader.source_names == ('HeadMRVolume.mhd', 'HeadMRVolume.raw')
    assert loader.source_urls == (
        'https://github.com/pyvista/data/raw/master/Data/HeadMRVolume.mhd',
        'https://github.com/pyvista/data/raw/master/Data/HeadMRVolume.raw',
    )
    assert loader.web_urls == (
        'https://github.com/pyvista/data/blob/master/Data/HeadMRVolume.mhd',
        'https://github.com/pyvista/data/blob/master/Data/HeadMRVolume.raw',
    )
    assert loader.unique_cell_types == (pv.CellType.VOXEL,)


@pytest.fixture
def dataset_loader_two_files_both_loadable():
    def _files_func():
        loadable1 = _SingleFileDownloadableDatasetLoader('bolt.slc')
        loadable2 = _SingleFileDownloadableDatasetLoader('nut.slc')
        return loadable1, loadable2

    loader = _MultiFileDownloadableDatasetLoader(_files_func)
    loader.download()
    loader.load_and_store_dataset()
    return loader


def test_dataset_loader_two_files_both_loadable(dataset_loader_two_files_both_loadable):
    loader = dataset_loader_two_files_both_loadable
    assert len(loader.paths) == 2
    assert loader.num_files == 2
    assert sum(loader._file_sizes) == 132818
    assert loader.total_size == '132.8 KB'
    assert loader.unique_extensions == ('.slc',)
    assert pv.get_ext(loader.paths[0]) == '.slc'
    assert pv.get_ext(loader.paths[1]) == '.slc'
    assert len(loader._readers) == 2
    assert isinstance(loader._readers[0], pv.SLCReader)
    assert isinstance(loader._readers[1], pv.SLCReader)
    assert loader.unique_reader_types == (pv.SLCReader,)
    assert isinstance(loader.dataset, pv.MultiBlock)
    dataset1, dataset2 = loader.dataset
    assert isinstance(dataset1, pv.ImageData)
    assert isinstance(dataset2, pv.ImageData)
    assert isinstance(loader.dataset_iterable[0], pv.MultiBlock)
    assert isinstance(loader.dataset_iterable[1], pv.ImageData)
    assert isinstance(loader.dataset_iterable[2], pv.ImageData)
    assert loader.unique_dataset_types == (pv.MultiBlock, pv.ImageData)
    assert loader.source_names == ('bolt.slc', 'nut.slc')
    assert loader.source_urls == (
        'https://github.com/pyvista/data/raw/master/Data/bolt.slc',
        'https://github.com/pyvista/data/raw/master/Data/nut.slc',
    )
    assert loader.web_urls == (
        'https://github.com/pyvista/data/blob/master/Data/bolt.slc',
        'https://github.com/pyvista/data/blob/master/Data/nut.slc',
    )
    assert loader.unique_cell_types == (pv.CellType.VOXEL,)


@pytest.fixture
def dataset_loader_cubemap():
    loader = _SingleFileDownloadableDatasetLoader(
        'cubemap_park/cubemap_park.zip',
        read_func=_load_as_cubemap,
    )
    loader.download()
    loader.load_and_store_dataset()
    return loader


def test_multi_file_loader_path_loadable_falls_back_to_every_path():
    """With no individually loadable file, every path is loadable instead of none."""
    files = (_DownloadableFile('posx.jpg'), _DownloadableFile('negx.jpg'))

    loader = _MultiFileDownloadableDatasetLoader(lambda: files, load_func=_load_as_cubemap)

    assert loader.loadable_paths == loader.paths
    assert len(loader.loadable_paths) == 2


def test_multi_file_loader_path_loadable_prefers_the_loadable_files():
    """The fallback does not fire when a file is loadable on its own."""
    loadable = _SingleFileDownloadableDatasetLoader('airplane.ply')
    metafile = _DownloadableFile('pyvista_logo.png')

    loader = _MultiFileDownloadableDatasetLoader(lambda: (loadable, metafile))

    assert len(loader.paths) == 2
    assert loader.loadable_paths == loadable.paths


@pytest.mark.needs_download
def test_multi_file_loader_all_paths_loadable_when_none_are_individually():
    """A load function which reads every file reports every file as loadable."""
    loader = downloads._dataset_sky_box_cube_map
    loader.download()

    # none of the six faces is wrapped as a dataset loader of its own
    assert not any(isinstance(f, _SingleFileDatasetLoader) for f in loader._file_objects)
    assert loader.loadable_paths == loader.paths
    assert len(loader.loadable_paths) == 6


@pytest.mark.needs_download
def test_download_sky_box_cube_map_load_false_returns_every_face():
    """``load=False`` returns the six faces, in the order a cubemap needs them."""
    paths = downloads.download_sky_box_cube_map(load=False)

    assert len(paths) == 6
    assert [Path(p).stem.rsplit('-', 1)[-1] for p in paths] == [
        'posx',
        'negx',
        'posy',
        'negy',
        'posz',
        'negz',
    ]
    # the paths feed straight back into the function which builds the texture
    rebuilt = pv.cubemap_from_filenames(paths)
    assert rebuilt.cube_map
    assert rebuilt.dimensions == downloads.download_sky_box_cube_map().dimensions


def test_dataset_loader_cubemap(dataset_loader_cubemap):
    loader = dataset_loader_cubemap
    assert os.path.isdir(loader.paths[0])
    assert loader.num_files == 6
    assert sum(loader._file_sizes) == 606113
    assert loader.total_size == '606.1 KB'
    assert loader.unique_extensions == ('.jpg',)
    assert isinstance(loader.dataset, pv.Texture)
    assert isinstance(loader.dataset_iterable[0], pv.Texture)
    assert loader.unique_dataset_types == (pv.Texture,)
    assert loader.source_names == ('cubemap_park/cubemap_park.zip',)
    assert loader.source_urls == (
        'https://github.com/pyvista/data/raw/master/Data/cubemap_park/cubemap_park.zip',
    )
    assert loader.web_urls == (
        'https://github.com/pyvista/data/blob/master/Data/cubemap_park/cubemap_park.zip',
    )

    assert loader.unique_cell_types == (pv.CellType.PIXEL,)


@pytest.fixture
def dataset_loader_dicom():
    loader = _SingleFileDownloadableDatasetLoader('DICOM_Stack/data.zip', target_file='data')
    loader.download()
    loader.load_and_store_dataset()
    return loader


def test_dataset_loader_dicom(dataset_loader_dicom):
    loader = dataset_loader_dicom
    assert os.path.isdir(loader.paths[0])
    assert loader.num_files == 3
    assert sum(loader._file_sizes) == 1583688
    assert loader.total_size == '1.6 MB'
    assert loader.unique_extensions == ('.dcm',)
    assert isinstance(loader._readers[0], pv.DICOMReader)
    assert loader.unique_reader_types == (pv.DICOMReader,)
    assert isinstance(loader.dataset, pv.ImageData)
    assert loader.unique_dataset_types == (pv.ImageData,)
    assert loader.source_names == ('DICOM_Stack/data.zip',)
    assert loader.source_urls == (
        'https://github.com/pyvista/data/raw/master/Data/DICOM_Stack/data.zip',
    )
    assert loader.web_urls == (
        'https://github.com/pyvista/data/blob/master/Data/DICOM_Stack/data.zip',
    )
    assert loader.unique_cell_types == (pv.CellType.VOXEL,)


def test_dataset_loader_from_nested_files_and_directory(
    dataset_loader_one_file,
    dataset_loader_two_files_one_loadable,
    dataset_loader_dicom,
):
    # test complex multiple file case with separate ext and reader, which are loaded as a tuple
    # piece together new dataset from existing ones
    def files_func():
        return (
            dataset_loader_one_file,
            dataset_loader_two_files_one_loadable,
            dataset_loader_dicom,
        )

    loader = _MultiFileDownloadableDatasetLoader(files_func, load_func=_load_as_multiblock)
    loader.download()
    assert len(loader.paths) == 4
    assert loader.num_files == 6
    assert os.path.isfile(loader.paths[0])
    assert os.path.isfile(loader.paths[1])
    assert os.path.isfile(loader.paths[2])
    assert os.path.isdir(loader.paths[3])
    assert loader._file_sizes == (60449, 231, 124992, 1583688)
    assert sum(loader._file_sizes) == 1769360
    assert loader.total_size == '1.8 MB'
    assert loader.unique_extensions == ('.dcm', '.mhd', '.raw', '.vtp')
    assert len(loader._readers) == 4
    assert isinstance(loader._readers[0], pv.XMLPolyDataReader)
    assert isinstance(loader._readers[1], pv.MetaImageReader)
    assert loader._readers[2] is None
    assert isinstance(loader._readers[3], pv.DICOMReader)
    assert set(loader.unique_reader_types) == {
        pv.XMLPolyDataReader,
        pv.DICOMReader,
        pv.MetaImageReader,
    }
    assert loader.dataset is None
    assert loader.unique_dataset_types == (type(None),)
    loader.load_and_store_dataset()
    assert type(loader.dataset) is pv.MultiBlock
    assert isinstance(loader.dataset_iterable[0], pv.MultiBlock)
    assert isinstance(loader.dataset_iterable[1], pv.PolyData)
    assert isinstance(loader.dataset_iterable[2], pv.ImageData)
    assert isinstance(loader.dataset_iterable[3], pv.ImageData)
    assert set(loader.unique_dataset_types) == {pv.MultiBlock, pv.ImageData, pv.PolyData}
    assert loader.dataset.keys() == ['cow', 'HeadMRVolume', 'data']
    assert loader.source_names == (
        'cow.vtp',
        'HeadMRVolume.mhd',
        'HeadMRVolume.raw',
        'DICOM_Stack/data.zip',
    )
    assert loader.source_urls == (
        'https://github.com/pyvista/data/raw/master/Data/cow.vtp',
        'https://github.com/pyvista/data/raw/master/Data/HeadMRVolume.mhd',
        'https://github.com/pyvista/data/raw/master/Data/HeadMRVolume.raw',
        'https://github.com/pyvista/data/raw/master/Data/DICOM_Stack/data.zip',
    )
    assert loader.web_urls == (
        'https://github.com/pyvista/data/blob/master/Data/cow.vtp',
        'https://github.com/pyvista/data/blob/master/Data/HeadMRVolume.mhd',
        'https://github.com/pyvista/data/blob/master/Data/HeadMRVolume.raw',
        'https://github.com/pyvista/data/blob/master/Data/DICOM_Stack/data.zip',
    )
    assert loader.unique_cell_types == (
        pv.CellType.TRIANGLE,
        pv.CellType.POLYGON,
        pv.CellType.QUAD,
        pv.CellType.VOXEL,
    )


@pytest.fixture
def dataset_loader_nested_multiblock():
    loader = _SingleFileDownloadableDatasetLoader('mesh_fs8.exo')
    loader.download()
    loader.load_and_store_dataset()
    return loader


def test_dataset_loader_from_nested_multiblock(dataset_loader_nested_multiblock):
    loader = dataset_loader_nested_multiblock
    assert loader.num_files == 1
    assert os.path.isfile(loader.paths[0])
    assert loader._file_sizes == (69732,)
    assert sum(loader._file_sizes) == 69732
    assert loader.total_size == '69.7 KB'
    assert loader.unique_extensions == ('.exo',)
    assert isinstance(loader._readers[0], pv.ExodusIIReader)
    assert loader.unique_reader_types == (pv.ExodusIIReader,)
    assert type(loader.dataset) is pv.MultiBlock
    assert isinstance(loader.dataset_iterable[0], pv.MultiBlock)
    assert len(loader.dataset_iterable) == 12
    assert loader.unique_dataset_types == (pv.MultiBlock, pv.UnstructuredGrid)
    assert loader.source_names == ('mesh_fs8.exo',)
    assert loader.source_urls == ('https://github.com/pyvista/data/raw/master/Data/mesh_fs8.exo',)
    assert loader.web_urls == ('https://github.com/pyvista/data/blob/master/Data/mesh_fs8.exo',)
    assert loader.unique_cell_types == (
        pv.CellType.TRIANGLE,
        pv.CellType.QUAD,
        pv.CellType.WEDGE,
    )


def test_load_dataset_no_reader():
    # Test using dataset with .npy file
    dataset = downloads._dataset_cloud_dark_matter

    dataset.download()
    match = '`pyvista.get_reader` does not support a file with the .npy extension'
    with pytest.raises(ValueError, match=match):
        pv.get_reader(dataset.paths[0])
    assert dataset.unique_extensions == ('.npy',)
    assert dataset._readers == (None,)
    assert dataset.unique_reader_types == ()

    # try loading .npy file directly
    loader = _SingleFileDatasetLoader(dataset.paths[0])
    match = 'Error loading dataset from path'
    with pytest.raises(RuntimeError, match=match):
        loader.load()


def test_unique_cell_types_explicit_structured_grid():
    loader = examples._dataset_explicit_structured
    loader.load_and_store_dataset()
    try:
        assert loader.unique_cell_types == (pv.CellType.HEXAHEDRON,)
    finally:
        # The loader is module-level, so a stored dataset outlives this test
        loader.clear_dataset()


def test_format_file_size():
    assert _format_file_size(999) == '999 B'
    assert _format_file_size(1000) == '1.0 KB'

    assert _format_file_size(999949) == '999.9 KB'
    assert _format_file_size(999950) == '1.0 MB'
    assert _format_file_size(1000000) == '1.0 MB'

    assert _format_file_size(999949000) == '999.9 MB'
    assert _format_file_size(999950000) == '1.0 GB'
    assert _format_file_size(1000000000) == '1.0 GB'

    assert _format_file_size(999949000000) == '999.9 GB'
    assert _format_file_size(999950000000) == '1000.0 GB'
    assert _format_file_size(1000000000000) == '1000.0 GB'


def test_download_dataset_texture():
    loader = _SingleFileDownloadableDatasetLoader(
        'beach.nrrd',
    )
    loaded = _download_dataset_texture(loader, texture=True, load=True)
    assert isinstance(loaded, pv.Texture)

    loaded = _download_dataset_texture(loader, texture=False, load=True)
    assert isinstance(loaded, pv.ImageData)

    loaded = _download_dataset_texture(loader, texture=False, load=False)
    assert isinstance(loaded, str)

    loaded = _download_dataset_texture(loader, texture=True, load=False)
    assert isinstance(loaded, str)


def test_source_url_invalid_base_url_raises():
    loader = _DownloadableFile('foo.vtk', base_url='not-a-url')
    with pytest.raises(ValueError, match='Expected a URL starting with "http"'):
        _ = loader.web_urls


def test_source_url_missing_blob_raises():
    loader = _DownloadableFile('foo.vtk', base_url='https://example.com/no-raw-segment/')
    with pytest.raises(ValueError, match='Expected "/blob/" in URL'):
        _ = loader.web_urls


def test_dataset_loader_load_without_load_func_raises():
    loader = _DatasetLoader(None)
    with pytest.raises(RuntimeError, match='No load function has been set'):
        loader.load()


def test_dataset_iterable_flattens_multiple_levels_of_nesting():
    innermost = pv.MultiBlock([pv.Sphere(), pv.Cube()])
    middle = pv.MultiBlock([innermost])
    outer = pv.MultiBlock([middle])

    loader = _DatasetLoader(lambda: outer)
    loader.load_and_store_dataset()

    iterable = loader.dataset_iterable
    assert len(iterable) == 3
    assert iterable[0] is outer
    assert isinstance(iterable[1], pv.PolyData)
    assert isinstance(iterable[2], pv.PolyData)


def test_single_file_dataset_loader_load_without_read_func_raises():
    loader = _SingleFileDatasetLoader('', read_func=None)
    with pytest.raises(RuntimeError, match='No read function has been set'):
        loader.load()


def test_downloadable_file_absolute_path_must_be_builtin(tmp_path):
    with pytest.raises(ValueError, match='Absolute path must point to a built-in dataset'):
        _DownloadableFile(str(tmp_path / 'not_builtin.vtk'))


def test_downloadable_file_download_multiple_paths_raises():
    loader = _DownloadableFile('foo.vtk', download_func=lambda _: ['a', 'b'])
    with pytest.raises(TypeError, match='Expected a single downloaded file'):
        loader.download()


def test_downloadable_file_download_missing_path_raises():
    loader = _DownloadableFile('foo.vtk', download_func=lambda _: '/nonexistent/path/xyz')
    with pytest.raises(RuntimeError, match='Downloaded path does not exist'):
        loader.download()


def test_multi_file_dataset_loader_load_without_load_func_raises():
    loader = _MultiFileDatasetLoader(lambda: ())
    loader._load_func = None
    with pytest.raises(RuntimeError, match='No load function has been set'):
        loader.load()


def test_multi_file_downloadable_download_missing_path_raises(monkeypatch):
    loader = _MultiFileDownloadableDatasetLoader(
        lambda: (_DownloadableFile('foo.vtk', download_func=lambda _: 'unused'),),
    )
    monkeypatch.setattr(_DownloadableFile, 'download', lambda self: '/nonexistent/path')  # noqa: ARG005
    with pytest.raises(RuntimeError, match=r'Downloaded path\(s\) do not exist'):
        loader.download()


def test_download_dataset_returns_scalar_path_for_single_loadable_metafile(
    dataset_loader_two_files_one_loadable,
):
    result = _download_dataset(dataset_loader_two_files_one_loadable, load=False, metafiles=False)
    assert result == dataset_loader_two_files_one_loadable.loadable_paths[0]


def test_load_as_multiblock_explicit_names_skips_non_loadable_files():
    loadable = _SingleFileDownloadableDatasetLoader('HeadMRVolume.mhd')
    not_loadable = _DownloadableFile('HeadMRVolume.raw')
    loadable.download()
    not_loadable.download()

    multi = _load_as_multiblock((loadable, not_loadable), names=['head', 'header'])
    assert multi.keys() == ['head']
    assert isinstance(multi['head'], pv.ImageData)


def test_load_as_multiblock_raises_for_invalid_loaded_type():
    bad_loader = _DatasetLoader(lambda: np.array([1, 2, 3]))
    with pytest.raises(TypeError, match='Only MultiBlock or DataSet objects'):
        _load_as_multiblock([bad_loader], names=['bad'])


def test_load_and_merge_raises_when_no_loadable_files():
    with pytest.raises(ValueError, match='No loadable files were found to merge'):
        _load_and_merge([_DownloadableFile('foo.vtk')])


def test_load_and_merge_raises_for_invalid_loaded_type():
    bad_loader = _DatasetLoader(lambda: np.array([1, 2, 3]))
    with pytest.raises(TypeError, match='Only DataSet objects can be merged'):
        _load_and_merge([bad_loader])


def test_get_file_or_folder_size_missing_path_raises(tmp_path):
    missing = str(tmp_path / 'does-not-exist')
    with pytest.raises(ValueError, match='Expected a file or folder path'):
        _get_file_or_folder_size(missing)


def test_get_file_or_folder_ext_missing_path_raises(tmp_path):
    missing = str(tmp_path / 'does-not-exist')
    with pytest.raises(ValueError, match='Expected a file or folder path'):
        _get_file_or_folder_ext(missing)


def test_get_file_or_folder_ext_empty_dir_raises(tmp_path):
    empty_dir = tmp_path / 'empty'
    empty_dir.mkdir()
    with pytest.raises(ValueError, match='No files with extensions were found'):
        _get_file_or_folder_ext(str(empty_dir))


def test_get_all_nested_filepaths_missing_path_raises(tmp_path):
    missing = str(tmp_path / 'does-not-exist')
    with pytest.raises(ValueError, match='Expected a file or folder path'):
        _get_all_nested_filepaths(missing)


def test_get_all_nested_filepaths_includes_subfolders(tmp_path):
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'a.txt').write_text('a')
    (tmp_path / 'sub' / 'b.txt').write_text('bb')
    (tmp_path / 'sub' / 'README.md').write_text('readme')
    assert sorted(_get_all_nested_filepaths(str(tmp_path))) == [
        str(tmp_path / 'a.txt'),
        str(tmp_path / 'sub' / 'b.txt'),
    ]
    assert _get_file_or_folder_size(str(tmp_path)) == 3


def test_file_props_include_multiblock_sidecar(tmp_path):
    nested = pv.MultiBlock({'cube': pv.Cube()})
    multi = pv.MultiBlock(
        {'sphere': pv.Sphere(), 'nested': nested, 'image': pv.ImageData(dimensions=(2, 2, 2))}
    )
    path = tmp_path / 'multi.vtm'
    multi.save(path)
    all_files = [p for p in tmp_path.rglob('*') if p.is_file()]
    assert len(all_files) > 1

    loader = _SingleFileDatasetLoader(str(path))
    assert loader._file_sizes == (sum(p.stat().st_size for p in all_files),)
    assert loader.num_files == len(all_files)
    assert loader.unique_extensions == ('.vti', '.vtm', '.vtp')


def test_file_props_include_pvd_references(tmp_path):
    names = ['mesh_0.vtp', 'mesh_1.vtp']
    for name in names:
        pv.Sphere().save(tmp_path / name)
    datasets = ''.join(f'<DataSet timestep="{i}" file="{name}"/>' for i, name in enumerate(names))
    path = tmp_path / 'series.pvd'
    path.write_text(f'<VTKFile type="Collection"><Collection>{datasets}</Collection></VTKFile>')

    expected = sum((tmp_path / name).stat().st_size for name in [*names, 'series.pvd'])
    assert _get_file_or_folder_size(str(path)) == expected
    assert sorted(_get_file_or_folder_ext(str(path))) == ['.pvd', '.vtp', '.vtp']


def test_get_file_or_folder_size_counts_folder_sidecar_once(tmp_path):
    pv.MultiBlock({'sphere': pv.Sphere(), 'cube': pv.Cube()}).save(tmp_path / 'multi.vtm')
    expected = sum(p.stat().st_size for p in tmp_path.rglob('*') if p.is_file())
    assert _get_file_or_folder_size(str(tmp_path)) == expected


def test_get_file_or_folder_size_pvtu_pieces(tmp_path):
    pv.Sphere().cast_to_unstructured_grid().save(tmp_path / 'piece.vtu')
    path = tmp_path / 'mesh.pvtu'
    path.write_text(
        '<VTKFile><PUnstructuredGrid><Piece Source="piece.vtu"/></PUnstructuredGrid></VTKFile>'
    )
    expected = path.stat().st_size + (tmp_path / 'piece.vtu').stat().st_size
    assert _get_file_or_folder_size(str(path)) == expected


def test_get_file_or_folder_size_self_reference(tmp_path):
    path = tmp_path / 'loop.vtm'
    path.write_text('<VTKFile><Block><DataSet file="loop.vtm"/></Block></VTKFile>')
    assert _get_file_or_folder_size(str(path)) == path.stat().st_size


def test_get_file_or_folder_size_malformed_index(tmp_path):
    path = tmp_path / 'broken.vtm'
    path.write_text('<VTKFile><DataSet file="a.vtp"')
    assert _get_file_or_folder_size(str(path)) == path.stat().st_size


def test_get_file_or_folder_size_skips_missing_reference(tmp_path):
    path = tmp_path / 'series.pvd'
    path.write_text('<VTKFile><Collection><DataSet file="missing.vtp"/></Collection></VTKFile>')
    assert _get_file_or_folder_size(str(path)) == path.stat().st_size


def test_load_as_multiblock_non_loadable_file_before_loadable_file():
    # A non-loadable metafile listed before a loadable file must not cause the
    # loadable file to be dropped from the result.
    not_loadable = _DownloadableFile('HeadMRVolume.raw')
    loadable = _SingleFileDownloadableDatasetLoader('HeadMRVolume.mhd')
    not_loadable.download()
    loadable.download()

    multi = _load_as_multiblock((not_loadable, loadable))
    assert multi.keys() == ['HeadMRVolume']
    assert isinstance(multi['HeadMRVolume'], pv.ImageData)


@pytest.mark.skip_vtk_output_check(
    reason='the loader resolves readers for empty files of several suffixes'
)
@pytest.mark.parametrize(
    ('filename', 'companion_names', 'reader_types'),
    [
        ('mesh.frd', ('pyvista_frd.FRDReader',), ()),
        ('mesh.pv', ('pyvista_zstd.Reader',), ()),
        ('mesh.zvtk', ('pyvista_zstd.Reader',), ()),
        ('mesh.vtp', (), (pv.XMLPolyDataReader,)),
        ('mesh.npy', (), ()),
    ],
)
def test_unique_companion_reader_names(tmp_path, filename, companion_names, reader_types):
    (path := tmp_path / filename).touch()
    loader = _SingleFileDatasetLoader(str(path))
    assert loader.unique_companion_reader_names == companion_names
    assert loader.unique_reader_types == reader_types


def test_unique_companion_reader_names_deduplicates(tmp_path):
    paths = [tmp_path / 'mesh.pv', tmp_path / 'mesh.zvtk']
    for path in paths:
        path.touch()

    def _files_func():
        return tuple(_SingleFileDatasetLoader(str(path)) for path in paths)

    loader = _MultiFileDatasetLoader(_files_func)
    assert loader.unique_extensions == ('.pv', '.zvtk')
    assert loader.unique_companion_reader_names == ('pyvista_zstd.Reader',)


def test_overloads_register_with_typing_extensions():
    """Stubs must use `typing_extensions.overload` so `get_overloads` sees them on 3.10.

    The gallery's annotation validation reads them through
    `typing_extensions.get_overloads`, which on Python 3.10 only sees overloads
    registered by `typing_extensions.overload`.
    """
    assert get_overloads(downloads.download_bunny)
    assert get_overloads(planets.download_sun_surface)
