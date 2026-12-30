"""Writers for writing VTK objects to file."""

from __future__ import annotations

from abc import abstractmethod
import contextlib
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import Generic
from typing import Literal
from typing import Union
from typing import get_args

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
from pyvista.core.utilities.fileio import _declared_mesh_types
from pyvista.core.utilities.fileio import _declared_vtk_class
from pyvista.core.utilities.fileio import _FileIOBase
from pyvista.core.utilities.fileio import _strip_appended_ext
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
        if (vtk_class := _declared_vtk_class(type(self))) is None:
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

    @classmethod
    def supported_mesh_types(cls) -> tuple[type[DataObject], ...]:
        """Return the mesh types this writer can write.

        .. versionadded:: 0.50

        Returns
        -------
        tuple[type[DataObject], ...]
            Mesh types the writer accepts. Empty, with a warning, if the writer
            declares none, in which case it accepts any mesh.

        Examples
        --------
        >>> import pyvista as pv
        >>> pv.STLWriter.supported_mesh_types()
        (<class 'pyvista.core.pointset.PolyData'>,)

        """
        mesh_types = _writable_mesh_types(cls)
        if not mesh_types:
            msg = (
                f'{cls.__name__} declares no mesh types, so it is assumed to write any mesh. '
                f'Declare them as BaseWriter[pv.PolyData].'
            )
            warn_external(msg)
        return mesh_types

    @classmethod
    def can_write(cls, mesh: DataObject | type[DataObject]) -> bool:
        """Return whether this writer accepts a mesh or a mesh type.

        Only the mesh type is checked, not its contents.

        .. versionadded:: 0.50

        Parameters
        ----------
        mesh : DataObject | type[DataObject]
            Mesh or mesh type to check.

        Returns
        -------
        bool
            ``True`` if the mesh type is one of :meth:`supported_mesh_types`, or if
            the writer declares none.

        Examples
        --------
        >>> import pyvista as pv
        >>> pv.STLWriter.can_write(pv.Sphere())
        True
        >>> pv.STLWriter.can_write(pv.ImageData)
        False

        """
        mesh_type = mesh if isinstance(mesh, type) else type(mesh)
        return issubclass(mesh_type, _writable_mesh_types(cls) or pv.DataObject)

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
        if not isinstance(data_object, pv.DataObject):
            msg = (  # type: ignore[unreachable]
                f'{type(self).__name__} cannot write {type(data_object).__name__}, which is not '
                f'a PyVista mesh. Wrap a VTK object with pyvista.wrap() first.'
            )
            raise TypeError(msg)
        if not self.can_write(data_object):
            mesh_types = _writable_mesh_types(type(self))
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


_PV_REMEDY = 'Save to the `.pv` format instead to keep it.'
_XML_REMEDY = 'Save to a VTK XML format instead to keep it.'


def _describe_block(index: tuple[int, ...], name: str | None, kind: str = 'Block') -> str:
    """Return the words which identify a block of a multiblock in a message."""
    return f"{kind} at index {_format_nested_index(index)} with name '{name}'"


def _warn_unsaved_data(description: str, data: str, *, format_name: str, remedy: str) -> None:
    """Warn that data of a mesh will not be saved to a file format."""
    msg = (
        f'{description} has {data} which will not be saved to the {format_name} format.\n{remedy}'
    )
    warn_external(msg)


def _warn_unsaved_offset(
    grid: ImageData | RectilinearGrid | StructuredGrid,
    description: str,
    *,
    format_name: str,
    remedy: str,
) -> None:
    """Warn if a grid has a non-zero offset, for a format which does not save it."""
    if any(grid.offset):
        _warn_unsaved_data(
            description, 'a non-zero offset', format_name=format_name, remedy=remedy
        )


class _LegacyGridWriterMixin:
    """Warn about the data of a grid which the Legacy VTK format does not save."""

    data_object: Any

    def _execute_before_write(self) -> None:
        mesh = self.data_object
        xml_extensions: dict[type[ImageData | RectilinearGrid | StructuredGrid], str] = {
            pv.ImageData: '.vti',
            pv.RectilinearGrid: '.vtr',
            pv.StructuredGrid: '.vts',
        }
        for grid_type, extension in xml_extensions.items():
            if isinstance(mesh, grid_type):
                remedy = f'Use the `{extension}` extension instead to keep it.'
                _warn_unsaved_offset(
                    mesh, type(mesh).__name__, format_name='Legacy VTK', remedy=remedy
                )


class BMPWriter(BaseWriter['ImageData', '_vtk.vtkBMPWriter']):
    """Writer for the BMP Image format (``.bmp``).

    Wraps :vtk:`vtkBMPWriter`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.BMP


class DataSetWriter(
    _LegacyGridWriterMixin,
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

    .. warning::
        A non-zero
        :attr:`~pyvista.core._structured_data._StructuredDataMixin.offset`
        of an :class:`~pyvista.ImageData`, :class:`~pyvista.RectilinearGrid` or
        :class:`~pyvista.StructuredGrid` is not saved. The mesh is read back at the
        same position with an offset of zero. Use :class:`~pyvista.XMLImageDataWriter`
        (``.vti``), :class:`~pyvista.XMLRectilinearGridWriter` (``.vtr``) or
        :class:`~pyvista.XMLStructuredGridWriter` (``.vts``) instead.

    .. versionadded:: 0.47.0

    """

    _format = _formats.LEGACY_VTK

    def _execute_before_write(self) -> None:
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
        super()._execute_before_write()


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
        The following data is not saved:

        - Field data of a :class:`~pyvista.MultiBlock`, of a nested
          :class:`~pyvista.MultiBlock`, of a :class:`~pyvista.PartitionedDataSet`, and
          of an :class:`~pyvista.ImageData`, :class:`~pyvista.RectilinearGrid` or
          :class:`~pyvista.StructuredGrid`. With VTK 9.6 or later, field data of the
          other blocks of a :class:`~pyvista.MultiBlock` is not saved either.
        - A non-zero offset of a :class:`~pyvista.RectilinearGrid` or
          :class:`~pyvista.StructuredGrid`.
        - All but the first of the blocks of a :class:`~pyvista.MultiBlock` which share
          a name.

    .. warning::
        Writing any of the following raises an error:

        - A string array in point or cell data.
        - A block whose name is empty, is ``'.'`` or contains ``'/'``.
        - An :class:`~pyvista.ImageData`, :class:`~pyvista.RectilinearGrid` or
          :class:`~pyvista.StructuredGrid` among several partitions of a
          :class:`~pyvista.PartitionedDataSet`.

    .. versionadded:: 0.47.0

    .. versionchanged:: 0.50
        Writing a mesh with data which is not saved warns, and writing a mesh which
        VTK cannot write raises an error. :class:`~pyvista.ImageData`,
        :class:`~pyvista.RectilinearGrid` and :class:`~pyvista.StructuredGrid` can be
        written with VTK 9.7 or later.

    """

    _format = _formats.VTKHDF

    @staticmethod
    def _warn_field_data(mesh: DataObject, description: str, remedy: str) -> None:
        """Warn if a mesh has field data, for a mesh whose field data VTK does not write."""
        if mesh.field_data.keys():
            _warn_unsaved_data(description, 'field data', format_name='VTKHDF', remedy=remedy)

    @classmethod
    def _check_dataset(cls, mesh: DataObject | None, description: str) -> None:
        """Warn for the field data and offset of a grid, and raise for a string array."""
        if not isinstance(mesh, pv.DataSet):
            return
        if isinstance(mesh, _hdf_grid_types()):
            cls._warn_field_data(mesh, description, _XML_REMEDY)
        # See https://gitlab.kitware.com/vtk/vtk/-/issues/20093
        if isinstance(mesh, (pv.RectilinearGrid, pv.StructuredGrid)):
            _warn_unsaved_offset(mesh, description, format_name='VTKHDF', remedy=_XML_REMEDY)
        arrays = (*mesh.point_data.values(), *mesh.cell_data.values())
        if any(array.dtype.kind in 'SU' for array in arrays):
            msg = (
                f'{description} has a string array in its point or cell data, which cannot be '
                f'saved to the VTKHDF format.\n'
                f'Remove the array or save to a VTK XML format instead.'
            )
            raise TypeError(msg)

    @classmethod
    def _check_partitions(cls, mesh: PartitionedDataSet) -> None:
        """Check a partitioned dataset and each of its partitions."""
        cls._warn_field_data(mesh, 'PartitionedDataSet', _XML_REMEDY)
        grid_types = _hdf_grid_types()
        n_partitions = sum(partition is not None for partition in mesh)
        for index, partition in enumerate(mesh):
            description = f'Partition at index {index}'
            if n_partitions > 1 and isinstance(partition, grid_types):
                msg = (
                    f'{description} has type {type(partition).__name__!r}, which cannot be '
                    f'saved to the VTKHDF format with other partitions.\n'
                    f'Save to the `.vtpd` format instead.'
                )
                raise TypeError(msg)
            if not _HDF_WRITES_GRIDS and isinstance(partition, grid_types):
                msg = (
                    f'{description} has type {type(partition).__name__!r} which cannot be '
                    f'saved to the VTKHDF format.\n{_HDF_GRID_UPGRADE}'
                )
                raise TypeError(msg)
            cls._check_dataset(partition, description)

    @classmethod
    def _check_multiblock(cls, mesh: MultiBlock, description: str, remedy: str) -> None:
        """Warn for the field data and the same block names of a multiblock."""
        cls._warn_field_data(mesh, description, remedy)
        names = list(filter(None, mesh.keys()))  # A block without a name has None
        if len(set(names)) < len(names):
            msg = (
                f'{description} has blocks with the same name, and only the first of them '
                f'will be saved to the VTKHDF format.\n'
                f'Rename the blocks or save to the `.vtm` format instead.'
            )
            warn_external(msg)

    @classmethod
    def _check_blocks(cls, mesh: MultiBlock) -> None:
        """Check a multiblock and each of its blocks, nested ones included."""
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

        cls._check_multiblock(mesh, 'MultiBlock', _XML_REMEDY)
        supported_block_types: list[type] = [
            pv.PolyData,
            pv.UnstructuredGrid,
            type(None),
            pv.MultiBlock,
            pv.PartitionedDataSet,
        ]
        grid_types = _hdf_grid_types()
        if _HDF_WRITES_GRIDS:
            supported_block_types += grid_types
        blocks = (
            *mesh.recursive_iterator('all'),
            *mesh.recursive_iterator('all', node_type='parent'),
        )
        for id_, name, block in blocks:
            description = _describe_block(id_, name)
            if type(block) not in supported_block_types:
                msg = (
                    f'{description} has type {block.__class__.__name__!r} '
                    f'which cannot be saved to the VTKHDF format.\n'
                    f'Supported types are: {[typ.__name__ for typ in supported_block_types]}.'
                )
                if type(block) in grid_types:
                    msg += f'\n{_HDF_GRID_UPGRADE}'
                raise TypeError(msg)
            if name in ('', '.') or '/' in (name or ''):
                msg = (
                    f'{description} cannot be saved to the VTKHDF format. A block name cannot '
                    f"be empty, be '.' or contain '/'.\n"
                    f'Rename the block or save to the `.vtm` format instead.'
                )
                raise ValueError(msg)
            if isinstance(block, pv.MultiBlock):
                nested = _describe_block(id_, name, 'Nested MultiBlock')
                cls._check_multiblock(block, nested, _PV_REMEDY)
            elif block is not None:
                if pv.vtk_version_info >= (9, 6) and not isinstance(block, grid_types):
                    cls._warn_field_data(block, description, _XML_REMEDY)
                cls._check_dataset(block, description)

    def _execute_before_write(self) -> None:
        mesh = self.data_object
        if isinstance(mesh, pv.MultiBlock):
            self._check_blocks(mesh)
        elif isinstance(mesh, pv.PartitionedDataSet):
            self._check_partitions(mesh)
        else:
            self._check_dataset(mesh, type(mesh).__name__)


# HDFWriter where the installed VTK can write VTKHDF, for splatting into a _WRITERS table
_HDF_WRITERS: tuple[type[HDFWriter], ...] = (HDFWriter,) if vtk_version_info >= (9, 4) else ()
# HDFWriter where the installed VTK can write a grid to VTKHDF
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
    _LegacyGridWriterMixin,
    BaseWriter['RectilinearGrid', '_vtk.vtkRectilinearGridWriter'],
    _DataFormatMixin,
):
    """Writer for the Legacy VTK format (``.vtk``), for :class:`~pyvista.RectilinearGrid`.

    Wraps :vtk:`vtkRectilinearGridWriter`.

    .. warning::
        A non-zero
        :attr:`~pyvista.core._structured_data._StructuredDataMixin.offset`
        is not saved. The mesh is read back at the same position with an offset of
        zero. Use :class:`~pyvista.XMLRectilinearGridWriter`
        (``.vtr``) instead.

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
    _LegacyGridWriterMixin,
    BaseWriter['StructuredGrid', '_vtk.vtkStructuredGridWriter'],
    _DataFormatMixin,
):
    """Writer for the Legacy VTK format (``.vtk``), for :class:`~pyvista.StructuredGrid`.

    Wraps :vtk:`vtkStructuredGridWriter`.

    .. warning::
        A non-zero
        :attr:`~pyvista.core._structured_data._StructuredDataMixin.offset`
        is not saved. The mesh is read back at the same position with an offset of
        zero. Use :class:`~pyvista.XMLStructuredGridWriter`
        (``.vts``) instead.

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
        Field data of a nested :class:`~pyvista.MultiBlock` is not saved. Save to the
        ``.pv`` format from `pyvista-zstd <https://github.com/pyvista/pyvista-zstd>`_
        to keep it, or use :meth:`~pyvista.MultiBlock.move_nested_field_data_to_root`
        to store it with the root :class:`~pyvista.MultiBlock`.

    .. versionadded:: 0.47.0

    """

    _format = _formats.VTK_MULTIBLOCK

    def _execute_before_write(self) -> None:
        remedy = (
            f'{_PV_REMEDY}\nAlternatively, use `move_nested_field_data_to_root` to store it '
            f'with the root MultiBlock.'
        )
        mesh: DataObject = self.data_object
        if not isinstance(mesh, pv.MultiBlock):
            return
        # See https://gitlab.kitware.com/vtk/vtk/-/issues/19414
        for index, name, multi in mesh.recursive_iterator('all', node_type='parent'):
            if multi.field_data.keys():
                description = _describe_block(index, name, 'Nested MultiBlock')
                _warn_unsaved_data(description, 'field data', format_name='VTK XML', remedy=remedy)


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
    return _declared_mesh_types(cls, BaseWriter)
