"""Writers for writing VTK objects to file."""

from __future__ import annotations

from abc import abstractmethod
import contextlib
from pathlib import Path
from types import UnionType
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import ForwardRef
from typing import Generic
from typing import Literal
from typing import Union
from typing import get_args
from typing import get_origin

import numpy as np
import pyvista_validation as _validation
from typing_extensions import TypeVar

import pyvista as pv
from pyvista import _vtk
from pyvista._warn_external import warn_external
from pyvista.core._typing_core._dataset_types import _DataObjectType
from pyvista.core._vtk_utilities import vtk_version_info
from pyvista.core.filters.composite import _format_nested_index
from pyvista.core.utilities import _file_formats as _formats
from pyvista.core.utilities.fileio import _CompressionOptions
from pyvista.core.utilities.fileio import _FileIOBase
from pyvista.core.utilities.fileio import _generic_arg
from pyvista.core.utilities.fileio import _GenericArg
from pyvista.core.utilities.fileio import _strip_appended_ext
from pyvista.core.utilities.fileio import _warn_multiblock_nested_field_data
from pyvista.core.utilities.fileio import get_ext
from pyvista.core.utilities.misc import abstract_class

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence
    from typing import TypeAlias

    from numpy.typing import NDArray
    from typing_extensions import TypeIs

    from pyvista import DataObject
    from pyvista import ExplicitStructuredGrid  # noqa: F401
    from pyvista import ImageData
    from pyvista import MultiBlock
    from pyvista import PartitionedDataSet
    from pyvista import PointSet  # noqa: F401
    from pyvista import PolyData
    from pyvista import RectilinearGrid
    from pyvista import StructuredGrid
    from pyvista import UnstructuredGrid

    # Writers with ``Get/SetFileType``
    _FileTypeWriter: TypeAlias = _vtk.vtkDataWriter | _vtk.vtkPLYWriter | _vtk.vtkSTLWriter

    # Writers with ``Get/SetDataMode``
    _XMLFileWriter: TypeAlias = _vtk.vtkXMLWriter | _vtk.vtkXMLPartitionedDataSetWriter

    # Closest common bases of the wrapped writers which have ``Get/SetFileName``
    _FileNameWriter: TypeAlias = (
        _FileTypeWriter
        | _vtk.vtkEnSightWriter
        | _vtk.vtkHDFWriter
        | _vtk.vtkHoudiniPolyDataWriter
        | _vtk.vtkIVWriter
        | _vtk.vtkImageWriter
        | _vtk.vtkOBJWriter
        | _XMLFileWriter
    )

_DataFormatOptions = Literal['binary', 'ascii']

_T_Writer_co = TypeVar(
    '_T_Writer_co', bound='_vtk.vtkAlgorithm', default='_FileNameWriter', covariant=True
)
_T_XMLWriter_co = TypeVar(
    '_T_XMLWriter_co', bound='_XMLFileWriter', default='_XMLFileWriter', covariant=True
)


def _has_data_mode(writer: _FileTypeWriter | _XMLFileWriter) -> TypeIs[_XMLFileWriter]:
    """Return whether the writer sets its format with a data mode instead of a file type."""
    return hasattr(writer, 'GetDataMode')


@abstract_class
class _DataFormatMixin:
    # Different writers use different values to indicate the current format
    """Add a ``data_format`` property to writers which support ASCII and binary output.

    .. note::
        This class is a private internal implementation detail. It is documented
        solely so that its public members, which are inherited by public classes,
        are visible in the documentation.

    Parameters
    ----------
    *args : tuple, optional
        Positional arguments passed to the parent class.

    **kwargs : dict, optional
        Keyword arguments passed to the parent class.


    """

    _ascii0_binary1: ClassVar[dict[int, _DataFormatOptions]] = {0: 'ascii', 1: 'binary'}
    _ascii1_binary2: ClassVar[dict[int, _DataFormatOptions]] = {1: 'ascii', 2: 'binary'}
    _format_mapping: ClassVar[dict[int, _DataFormatOptions]] = _ascii1_binary2

    @property
    @abstractmethod
    def writer(self) -> _FileTypeWriter | _XMLFileWriter:  # numpydoc ignore=RT01
        """Return the VTK writer this class configures."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.data_format = 'binary'

    @property
    def data_format(self) -> _DataFormatOptions:  # numpydoc ignore=RT01
        """Return or set whether the file is written as ``'ascii'`` or ``'binary'``."""
        writer = self.writer
        mode = writer.GetDataMode() if _has_data_mode(writer) else writer.GetFileType()
        return self._format_mapping[mode]

    @data_format.setter
    def data_format(self, data_format: _DataFormatOptions) -> None:
        _validation.check_contains(get_args(_DataFormatOptions), data_format, name='data format')
        writer = self.writer
        if _has_data_mode(writer):
            if data_format == 'binary':
                writer.SetDataModeToBinary()
            else:
                writer.SetDataModeToAscii()
        elif data_format == 'binary':
            writer.SetFileTypeToBinary()
        else:
            writer.SetFileTypeToASCII()


@abstract_class
class BaseWriter(_FileIOBase, Generic[_DataObjectType, _T_Writer_co]):
    """The base writer class.

    The base functionality includes writing data to a file,
    and allowing access to the underlying vtk writer.

    Subclasses declare the mesh types they can write as ``BaseWriter[pv.PolyData]``, or
    ``BaseWriter[pv.PolyData | pv.ImageData]`` for several. The VTK class a subclass
    wraps is the second argument, as a class or as its name:
    ``BaseWriter[pv.PolyData, vtkSTLWriter]``.

    .. versionchanged:: 0.50

        The class is generic: the mesh types a writer can write are its first argument,
        and the VTK class it wraps is an optional second argument. Raise ``TypeError``
        for a mesh type the writer does not declare, and for an object which is not a
        PyVista mesh.

    Parameters
    ----------
    path : str, Path
        Path of the file to write to.

    data_object : DataObject
        Data object to write.

    """

    def __init__(self, path: str | Path, data_object: _DataObjectType) -> None:
        """Initialize writer."""
        if (vtk_class := self._vtk_class) is None:
            msg = (
                f'{type(self).__name__} declares no VTK class. Declare it as the second '
                f'argument of its base, such as BaseWriter[pv.PolyData, vtkSTLWriter].'
            )
            raise TypeError(msg)
        self._writer = vtk_class()
        super().__init__()
        self.path = path
        self.data_object = data_object
        self.written_path = path

    @classmethod
    def _get_extension_mappings(cls) -> Sequence[Mapping[str, type]]:
        all_mesh_types = (
            pv.ImageData,
            pv.RectilinearGrid,
            pv.StructuredGrid,
            pv.PointSet,
            pv.PolyData,
            pv.UnstructuredGrid,
            pv.ExplicitStructuredGrid,
            pv.MultiBlock,
            pv.PartitionedDataSet,
        )
        return [mesh_type._WRITERS for mesh_type in all_mesh_types]

    @property
    def writer(self) -> _T_Writer_co:
        """Return the vtk writer object.

        Returns
        -------
        vtkWriter
            An instance of the vtk writer.

        """
        return self._writer

    @property
    def path(self) -> str:  # numpydoc ignore=RT01
        """Return or set the filename or directory of the writer.

        Notes
        -----
        This is the path that will be passed to the underlying VTK writer.
        For most writers, this is the actual path of the written file.
        For writers that write multiple files (for example, EnSightWriter),
        this path can be renamed. See :attr:`written_path` for the actual path of the written file.

        Returns
        -------
        str
            The path of the file to write to.

        """
        return self._writer.GetFileName()

    @path.setter
    def path(self, path: str | Path) -> None:
        self._writer.SetFileName(str(path))

    @property
    def data_object(self) -> _DataObjectType:  # numpydoc ignore=RT01
        """Get or set the dataset to write."""
        return self._data_object

    @data_object.setter
    def data_object(self, data_object: _DataObjectType) -> None:
        mesh_types = _writable_mesh_types(type(self))
        if not isinstance(data_object, pv.DataObject):
            msg = (  # type: ignore[unreachable]
                f'{type(self).__name__} cannot write {type(data_object).__name__}, which is not '
                f'a PyVista mesh. Wrap a VTK object with pyvista.wrap() first.'
            )
            raise TypeError(msg)
        if mesh_types and not isinstance(data_object, mesh_types):
            supported = ', '.join(mesh_type.__name__ for mesh_type in mesh_types)
            msg = (
                f'{type(self).__name__} cannot write {type(data_object).__name__}. '
                f'Supported mesh types: {supported}.'
            )
            raise TypeError(msg)
        self._data_object = data_object
        self._writer.SetInputData(data_object)

    @property
    def written_path(self) -> Path:
        """Return the formatted path of the written files.

        .. versionadded:: 0.49.0

        Notes
        -----
        Unlike :attr:`path`, ``written_path`` is the actual path of the written file.
        For most readers, ``path`` and ``written_path`` are identical. In cases where
        multiple files are written (for example, :class:`vtkEnSightWriter`), this path corresponds
        to the "main" output file that would be used for reading the mesh again.

        Returns
        -------
        pathlib.Path
            The path of the written file.

        """
        return self._written_path

    @written_path.setter
    def written_path(self, path: str | Path) -> None:
        self._written_path = Path(path)

    def _execute_before_write(self) -> None:
        """Execute code before calling ``write()``.

        Subclasses may optionally define this, for example, to issue warnings.
        """

    def write(self) -> None:
        """Write data to path."""
        self._execute_before_write()
        self._writer.Write()

    def _apply_kwargs_safely(self, **kwargs) -> None:
        """Try to set property keyword values and ignore attribute errors."""
        for name, value in kwargs.items():
            with contextlib.suppress(AttributeError):
                setattr(self, name, value)


class BMPWriter(BaseWriter['ImageData', '_vtk.vtkBMPWriter']):
    """Writer for the BMP Image format (``.bmp``).

    Wraps :vtk:`vtkBMPWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.BMP


class DataSetWriter(
    BaseWriter[
        'ImageData | RectilinearGrid | StructuredGrid | PolyData | UnstructuredGrid',
        '_vtk.vtkDataSetWriter',
    ],
    _DataFormatMixin,
):
    """Writer for the Legacy VTK format (``.vtk``), for any dataset.

    Wraps :vtk:`vtkDataSetWriter`.

    .. warning::
        The direction matrix of an :class:`~pyvista.ImageData` cannot be saved, and
        writing one which is not the identity raises ``ValueError``.
        Use :class:`~pyvista.XMLImageDataWriter` (``.vti``) instead.

    .. versionadded:: 0.47.0

    """

    _format = _formats.LEGACY_VTK

    def _execute_before_write(self) -> None:
        # Warn if data will be lost
        if isinstance(mesh := self.data_object, pv.ImageData) and not np.allclose(
            mesh.direction_matrix, np.eye(3)
        ):
            msg = (
                'The direction matrix for ImageData cannot be saved using the '
                'Legacy VTK `.vtk` format.\n'
                'See https://gitlab.kitware.com/vtk/vtk/-/issues/19663 \n'
                'Use the `.vti` extension instead (VTK ImageData format).'
            )
            raise ValueError(msg)


_HDF_WRITES_GRIDS = vtk_version_info >= (9, 7)
_HDF_GRID_UPGRADE = 'Upgrade to VTK>=9.7 for this functionality.'
_HDFGridTypes: TypeAlias = 'ImageData | RectilinearGrid | StructuredGrid'
_HDFOtherTypes: TypeAlias = 'PolyData | UnstructuredGrid | MultiBlock | PartitionedDataSet'

if TYPE_CHECKING or _HDF_WRITES_GRIDS:
    _HDFWriterBase = BaseWriter[Union[_HDFGridTypes, _HDFOtherTypes], '_vtk.vtkHDFWriter']  # noqa: UP007
else:
    _HDFWriterBase = BaseWriter[_HDFOtherTypes, '_vtk.vtkHDFWriter']


def _hdf_grid_types() -> tuple[type[DataObject], ...]:
    """Return the grid types which VTK 9.7 or later writes to the VTKHDF format."""
    return tuple(getattr(pv, name) for name in str(_HDFGridTypes).split(' | '))


class HDFWriter(_HDFWriterBase):
    """Writer for the VTKHDF format (``.hdf``, ``.vtkhdf``).

    Wraps :vtk:`vtkHDFWriter`.

    Writing :class:`~pyvista.ImageData`, :class:`~pyvista.RectilinearGrid` or
    :class:`~pyvista.StructuredGrid` requires VTK 9.7 or later.

    .. warning::
        Field data is only saved for a :class:`~pyvista.PolyData` or
        :class:`~pyvista.UnstructuredGrid` which, with VTK 9.6 or later, is not a
        block of a :class:`~pyvista.MultiBlock`. Field data of a :class:`~pyvista.MultiBlock`
        or :class:`~pyvista.PartitionedDataSet` itself is not saved either.

    .. warning::
        A non-zero extent start of a :class:`~pyvista.RectilinearGrid` or
        :class:`~pyvista.StructuredGrid` is not saved.

    .. versionadded:: 0.47.0

    .. versionchanged:: 0.50
        :class:`~pyvista.ImageData`, :class:`~pyvista.RectilinearGrid` and
        :class:`~pyvista.StructuredGrid` can be written with VTK 9.7 or later.

    """

    _format = _formats.VTKHDF

    @staticmethod
    def _warn_unsaved_data(mesh: DataObject | None, description: str, *, is_block: bool) -> None:
        """Warn about data of a mesh which VTK does not write to the VTKHDF format."""
        if mesh is None:
            return
        unsaved = []
        # Field data is only written for a PolyData or UnstructuredGrid, and from VTK 9.6
        # not for one which is a block
        keeps_field_data = isinstance(mesh, (pv.PolyData, pv.UnstructuredGrid)) and (
            not is_block or vtk_version_info < (9, 6)
        )
        if not keeps_field_data and mesh.field_data.keys():
            unsaved.append('field data')
        # See https://gitlab.kitware.com/vtk/vtk/-/issues/20093
        if isinstance(mesh, (pv.RectilinearGrid, pv.StructuredGrid)) and any(mesh.extent[::2]):
            unsaved.append('a non-zero extent start')
        remedy = 'Save to a VTK XML format instead to keep it.'
        if is_block and isinstance(mesh, pv.MultiBlock):
            remedy = 'Save to the `.pv` format instead to keep it.'
        for data in unsaved:
            msg = (
                f'{description} has {data} which will not be saved to the VTKHDF format.\n{remedy}'
            )
            warn_external(msg)

    def _execute_before_write(self) -> None:
        mesh = self.data_object
        self._warn_unsaved_data(mesh, type(mesh).__name__, is_block=False)
        if isinstance(mesh, pv.PartitionedDataSet):
            for index, partition in enumerate(mesh):
                description = f'Partition at index {index}'
                if not _HDF_WRITES_GRIDS and type(partition) in _hdf_grid_types():
                    msg = (
                        f'{description} has type {type(partition).__name__!r} which cannot be '
                        f'saved to the VTKHDF format.\n{_HDF_GRID_UPGRADE}'
                    )
                    raise TypeError(msg)
                self._warn_unsaved_data(partition, description, is_block=False)
        if not isinstance(mesh, pv.MultiBlock):
            return
        # Check multiblock block types
        if pv.vtk_version_info < (9, 5, 0):
            if mesh.is_nested:
                msg = (
                    'Nested MultiBlocks are not supported by the VTKHDF format in VTK 9.4.'
                    '\nUpgrade to VTK>=9.5 for this functionality.'
                )
                raise TypeError(msg)
            if type(None) in mesh.block_types:
                msg = (
                    'Saving None blocks is not supported by the VTKHDF format in VTK 9.4.'
                    '\nUpgrade to VTK>=9.5 for this functionality.'
                )
                raise TypeError(msg)

        supported_block_types: list[type] = [
            pv.PolyData,
            pv.UnstructuredGrid,
            type(None),
            pv.MultiBlock,
            pv.PartitionedDataSet,
        ]
        if _HDF_WRITES_GRIDS:
            supported_block_types += _hdf_grid_types()
        blocks = (
            *mesh.recursive_iterator('all'),
            *mesh.recursive_iterator('all', node_type='parent'),
        )
        for id_, name, block in blocks:
            description = f"Block at index {_format_nested_index(id_)} with name '{name}'"
            if type(block) not in supported_block_types:
                msg = (
                    f'{description} has type {block.__class__.__name__!r} '
                    f'which cannot be saved to the VTKHDF format.\n'
                    f'Supported types are: {[typ.__name__ for typ in supported_block_types]}.'
                )
                if type(block) in _hdf_grid_types():
                    msg += f'\n{_HDF_GRID_UPGRADE}'
                raise TypeError(msg)
            self._warn_unsaved_data(block, description, is_block=True)


# HDFWriter where the installed VTK can write VTKHDF, for splatting into a _WRITERS table
_HDF_WRITERS: tuple[type[HDFWriter], ...] = (HDFWriter,) if vtk_version_info >= (9, 4) else ()

# HDFWriter where the installed VTK can write ImageData, RectilinearGrid and StructuredGrid
_HDF_GRID_WRITERS: tuple[type[HDFWriter], ...] = (HDFWriter,) if _HDF_WRITES_GRIDS else ()


class HoudiniPolyDataWriter(BaseWriter['PolyData', '_vtk.vtkHoudiniPolyDataWriter']):
    """Writer for the Houdini Geometry format (``.geo``).

    Wraps :vtk:`vtkHoudiniPolyDataWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.HOUDINI


class IVWriter(BaseWriter['PolyData', '_vtk.vtkIVWriter']):
    """Writer for the Open Inventor format (``.iv``).

    Wraps :vtk:`vtkIVWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.OPEN_INVENTOR


class JPEGWriter(BaseWriter['ImageData', '_vtk.vtkJPEGWriter']):
    """Writer for the JPEG Image format (``.jpeg``, ``.jpg``).

    Wraps :vtk:`vtkJPEGWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.JPEG


class NIFTIImageWriter(BaseWriter['ImageData', '_vtk.vtkNIFTIImageWriter']):
    """Writer for the NIfTI format (``.nii``, ``.nii.gz``).

    Wraps :vtk:`vtkNIFTIImageWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.NIFTI


class OBJWriter(BaseWriter['PolyData', '_vtk.vtkOBJWriter']):
    """Writer for the Wavefront OBJ format (``.obj``).

    Wraps :vtk:`vtkOBJWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.OBJ


class PLYWriter(BaseWriter['PolyData', '_vtk.vtkPLYWriter'], _DataFormatMixin):
    """Writer for the Stanford PLY format (``.ply``).

    Wraps :vtk:`vtkPLYWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.PLY

    def write(self) -> None:
        """Write data to path."""
        super().write()
        path = Path(self.path)
        # VTK appends ``.ply`` to any name that does not end with it in lowercase
        if get_ext(path) == '.ply' and not path.name.endswith('.ply'):
            _strip_appended_ext(path, '.ply')

    @property
    def texture(self) -> str | None:  # numpydoc ignore=RT01
        """Get or set a texture array to be written."""
        return self.writer.GetArrayName()

    @texture.setter
    def texture(self, texture: str | NDArray[np.uint8] | None) -> None:
        if texture is None:
            self.writer.SetArrayName(None)  # type: ignore[arg-type, ty:invalid-argument-type]
            return
        _validation.check_instance(texture, (str, np.ndarray), name='texture')
        if isinstance(texture, str):
            array_name = texture
            array: NDArray[Any] = self.data_object[array_name]
        else:
            array_name = '_color_array'
            array = texture
            self.data_object[array_name] = texture

        _validation.check_subdtype(array, 'uint8', name='texture')
        self.writer.SetArrayName(array_name)

        # enable alpha channel if applicable
        enable_alpha = array.shape[-1] == 4
        self.writer.SetEnableAlpha(enable_alpha)


class PNGWriter(BaseWriter['ImageData', '_vtk.vtkPNGWriter']):
    """Writer for the PNG Image format (``.png``).

    Wraps :vtk:`vtkPNGWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.PNG


class PNMWriter(BaseWriter['ImageData', '_vtk.vtkPNMWriter']):
    """Writer for the PNM Image format (``.pnm``).

    Wraps :vtk:`vtkPNMWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.PNM


class PolyDataWriter(BaseWriter['PolyData', '_vtk.vtkPolyDataWriter'], _DataFormatMixin):
    """Writer for the Legacy VTK format (``.vtk``), for :class:`~pyvista.PolyData`.

    Wraps :vtk:`vtkPolyDataWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.LEGACY_VTK


class RectilinearGridWriter(
    BaseWriter['RectilinearGrid', '_vtk.vtkRectilinearGridWriter'], _DataFormatMixin
):
    """Writer for the Legacy VTK format (``.vtk``), for :class:`~pyvista.RectilinearGrid`.

    Wraps :vtk:`vtkRectilinearGridWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.LEGACY_VTK


class STLWriter(BaseWriter['PolyData', '_vtk.vtkSTLWriter'], _DataFormatMixin):
    """Writer for the Stereolithography format (``.stl``).

    Wraps :vtk:`vtkSTLWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.STL


class SimplePointsWriter(
    BaseWriter[
        'PointSet | PolyData | StructuredGrid | UnstructuredGrid | ExplicitStructuredGrid',
        '_vtk.vtkSimplePointsWriter',
    ],
    _DataFormatMixin,
):
    """Writer for the XYZ Point Cloud format (``.txt``, ``.xyz``).

    Wraps :vtk:`vtkSimplePointsWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.XYZ_POINTS


class StructuredGridWriter(
    BaseWriter['StructuredGrid', '_vtk.vtkStructuredGridWriter'], _DataFormatMixin
):
    """Writer for the Legacy VTK format (``.vtk``), for :class:`~pyvista.StructuredGrid`.

    Wraps :vtk:`vtkStructuredGridWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.LEGACY_VTK


class TIFFWriter(BaseWriter['ImageData', '_vtk.vtkTIFFWriter']):
    """Writer for the TIFF Image format (``.tif``, ``.tiff``).

    Wraps :vtk:`vtkTIFFWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.TIFF


class UnstructuredGridWriter(
    BaseWriter['UnstructuredGrid', '_vtk.vtkUnstructuredGridWriter'], _DataFormatMixin
):
    """Writer for the Legacy VTK format (``.vtk``), for :class:`~pyvista.UnstructuredGrid`.

    Wraps :vtk:`vtkUnstructuredGridWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.LEGACY_VTK


class EnSightWriter(BaseWriter['UnstructuredGrid', '_vtk.vtkEnSightWriter']):
    """Writer for the EnSight format (``.case``).

    Wraps :vtk:`vtkEnSightWriter`.

    .. note::
        This is a parallel writer that prepends a process number to the ``.case`` extension,
        for example, ``<filename>.0.case``. Use :attr:`~pyvista.BaseWriter.written_path`
        to get the saved file after calling :meth:`~pyvista.BaseWriter.write`.

    .. note::
        This writer saves the mesh as a multi-block dataset.
        Even if the input mesh is a single block, the output will be a multi-block dataset
        and the default block name will be ``VTK Part``.

    .. versionadded:: 0.49.0

    """

    _format = _formats.ENSIGHT

    @property
    def path(self) -> str:  # numpydoc ignore=RT01
        """Return or set the filename or directory of the writer."""
        # vtkEnSightWriter has no single FileName concept, only Path/BaseName.
        path = Path(self.writer.GetPath())
        basename = self.writer.GetBaseName()
        return str(path / basename) if basename else str(path)

    @path.setter
    def path(self, path: str | Path) -> None:
        # Set Path/BaseName directly to avoid vtkEnSightWriter's ComputeNames(),
        # which splits FileName on the last '/' and breaks on Windows backslash
        # paths (falls back to Path="./" and mangles the rest into BaseName).
        raw_path = Path(path)
        self.writer.SetPath(str(raw_path.parent))
        self.writer.SetBaseName(raw_path.stem)
        self._case_ext = raw_path.suffix if get_ext(raw_path) == '.case' else '.case'

    def _execute_before_write(self) -> None:
        # ProcessNumber can still change after path is set (e.g. via writer_kwargs),
        # so the final filename must be resolved here, not in the path setter.
        raw_path = Path(self.path)
        process_number = self.writer.GetProcessNumber()
        self.written_path = raw_path.parent / f'{raw_path.name}.{process_number}{self._case_ext}'

    def write(self) -> None:
        """Write data to path."""
        super().write()
        # VTK only writes a lowercase ``.case``
        lowercase = self.written_path.with_suffix('.case')
        if self._case_ext != '.case' and lowercase.is_file():
            lowercase.replace(self.written_path)


@abstract_class
class _XMLWriter(BaseWriter[_DataObjectType, _T_XMLWriter_co], _DataFormatMixin):
    """Base class for the XML writers, which also support compression.

    .. note::
        This class is a private internal implementation detail. It is documented
        solely so that its public members, which are inherited by public classes,
        are visible in the documentation.

    Parameters
    ----------
    path : str, Path
        Path of the file to write to.

    data_object : DataObject
        Data object to write.

    """

    _format_mapping = _DataFormatMixin._ascii0_binary1

    def __init__(self, path: str | Path, data_object: _DataObjectType) -> None:
        super().__init__(path, data_object)
        self.compression = 'zlib'

    @property
    def compression(self) -> _CompressionOptions:  # numpydoc ignore=RT01
        """Return or set the compressor the XML writer uses."""
        return self._compression

    @compression.setter
    def compression(self, compression: _CompressionOptions) -> None:
        supported = get_args(_CompressionOptions)
        _validation.check_contains(supported, must_contain=compression, name='compression')
        self._compression = compression
        if compression is None:
            self.writer.SetCompressorTypeToNone()
        elif compression == 'zlib':
            self.writer.SetCompressorTypeToZLib()
        elif compression == 'lz4':
            self.writer.SetCompressorTypeToLZ4()
        else:
            self.writer.SetCompressorTypeToLZMA()


class XMLImageDataWriter(_XMLWriter['ImageData', '_vtk.vtkXMLImageDataWriter']):
    """Writer for the VTK ImageData format (``.vti``).

    Wraps :vtk:`vtkXMLImageDataWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.VTK_IMAGE_DATA


class XMLMultiBlockDataWriter(_XMLWriter['MultiBlock', '_vtk.vtkXMLMultiBlockDataWriter']):
    """Writer for the VTK MultiBlock format (``.vtm``, ``.vtmb``).

    Wraps :vtk:`vtkXMLMultiBlockDataWriter`.

    .. warning::
        Field data of a nested :class:`~pyvista.MultiBlock` is not saved. Use
        :meth:`~pyvista.MultiBlock.move_nested_field_data_to_root` to keep it.

    .. versionadded:: 0.47.0

    """

    _format = _formats.VTK_MULTIBLOCK

    def _execute_before_write(self) -> None:
        _warn_multiblock_nested_field_data(self.data_object)


class XMLPartitionedDataSetWriter(
    _XMLWriter['PartitionedDataSet', '_vtk.vtkXMLPartitionedDataSetWriter']
):
    """Writer for the VTK PartitionedDataSet format (``.vtpd``).

    Wraps :vtk:`vtkXMLPartitionedDataSetWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.VTK_PARTITIONED_DATASET


class XMLPolyDataWriter(_XMLWriter['PolyData', '_vtk.vtkXMLPolyDataWriter']):
    """Writer for the VTK PolyData format (``.vtp``).

    Wraps :vtk:`vtkXMLPolyDataWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.VTK_POLYDATA


class XMLRectilinearGridWriter(_XMLWriter['RectilinearGrid', '_vtk.vtkXMLRectilinearGridWriter']):
    """Writer for the VTK RectilinearGrid format (``.vtr``).

    Wraps :vtk:`vtkXMLRectilinearGridWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.VTK_RECTILINEAR_GRID


class XMLStructuredGridWriter(_XMLWriter['StructuredGrid', '_vtk.vtkXMLStructuredGridWriter']):
    """Writer for the VTK StructuredGrid format (``.vts``).

    Wraps :vtk:`vtkXMLStructuredGridWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.VTK_STRUCTURED_GRID


class XMLUnstructuredGridWriter(
    _XMLWriter['UnstructuredGrid', '_vtk.vtkXMLUnstructuredGridWriter']
):
    """Writer for the VTK UnstructuredGrid format (``.vtu``).

    Wraps :vtk:`vtkXMLUnstructuredGridWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.VTK_UNSTRUCTURED_GRID


def _writable_mesh_types(cls: type[BaseWriter[Any, Any]]) -> tuple[type[DataObject], ...]:
    """Return the mesh types a writer declares, or nothing if it accepts any mesh type."""
    arg = _generic_arg(cls, BaseWriter, _GenericArg.MESH_TYPE)
    if arg is None or arg is Any or isinstance(arg, TypeVar):
        return ()
    mesh_types: list[Any] = []
    for member in get_args(arg) if get_origin(arg) in (Union, UnionType) else (arg,):
        if isinstance(member, ForwardRef):
            names = member.__forward_arg__.split('|')
            mesh_types.extend(vars(pv).get(name.strip(), name.strip()) for name in names)
        else:
            mesh_types.append(member)
    for mesh_type in mesh_types:
        if not (isinstance(mesh_type, type) and issubclass(mesh_type, pv.DataObject)):
            msg = (
                f'{cls.__name__} declares {mesh_type!r}, which is not a mesh type. Declare '
                f'DataObject subclasses, such as BaseWriter[pv.PolyData].'
            )
            raise TypeError(msg)
    return tuple(mesh_types)
