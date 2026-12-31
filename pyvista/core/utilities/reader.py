"""Fine-grained control of reading data files."""

from __future__ import annotations

from abc import ABC
from abc import abstractmethod
from dataclasses import dataclass
from enum import Enum
from enum import IntEnum
import json
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import Generic
from typing import Literal
from typing import Never
from typing import cast
from typing import get_args
import warnings
import weakref
from xml.etree import ElementTree as ET

import numpy as np
import pyvista_validation as _validation
from typing_extensions import TypeVar

import pyvista as pv
from pyvista import _vtk
from pyvista._version import _is_deprecation_due
from pyvista._warn_external import warn_external
from pyvista.core._vtk_utilities import _HDF_CACHE_DROPS_REENABLED_ARRAYS
from pyvista.core._vtk_utilities import VersionInfo
from pyvista.core.errors import PyVistaDeprecationWarning
from pyvista.core.filters import _update_alg

from . import _file_formats as _formats
from .fileio import _declared_mesh_type_name
from .fileio import _declared_vtk_class
from .fileio import _FileIOBase
from .fileio import _get_ext_force
from .fileio import _map_extensions
from .fileio import _process_filename
from .fileio import _read_grdecl
from .fileio import get_ext
from .helpers import wrap
from .misc import _NoNewAttrMixin
from .misc import abstract_class

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence
    import re
    from typing import TypeAlias

    # Named in the string arguments of ``BaseReader[...]`` on subclasses
    from pyvista import DataObject
    from pyvista import ExplicitStructuredGrid  # noqa: F401
    from pyvista import ImageData
    from pyvista import MultiBlock
    from pyvista import PartitionedDataSet  # noqa: F401
    from pyvista import PolyData
    from pyvista import RectilinearGrid
    from pyvista import StructuredGrid
    from pyvista import Table
    from pyvista import UnstructuredGrid

_CaseTypeOptions = Literal['reconstructed', 'decomposed']
_EndianOptions = Literal['BigEndian', 'LittleEndian']

HDF_HELP = 'https://docs.vtk.org/en/latest/vtk_file_formats/index.html#vtkhdf'
_CLASS_READERS: dict[str, type[BaseReader[Any]]] = {}
_CLASS_READER_PATTERNS: list[tuple[str, re.Pattern[str], type[BaseReader[Any]]]] = []

# Covariant TypeVar for :class:`BaseReader`'s output type. Covariant is
# correct because ``BaseReader`` only *produces* values of ``T_Output``
# (via :meth:`BaseReader.read`); it never accepts them as input.
_T_Output_co = TypeVar('_T_Output_co', bound='DataObject', covariant=True)
_T_Reader_co = TypeVar('_T_Reader_co', bound='_vtk.vtkAlgorithm', default=Any, covariant=True)
# A reader with a parallel counterpart, which wraps a subclass of its VTK class
_T_OpenFOAMReader_co = TypeVar(
    '_T_OpenFOAMReader_co',
    bound='_vtk.vtkOpenFOAMReader',
    default='_vtk.vtkOpenFOAMReader',
    covariant=True,
)
_T_ExodusIIReader_co = TypeVar(
    '_T_ExodusIIReader_co',
    bound='_vtk.vtkExodusIIReader',
    default='_vtk.vtkExodusIIReader',
    covariant=True,
)

_mesh_types = Literal[
    'UnstructuredGrid',
    'ImageData',
    'PolyData',
    'MultiBlock',
    'RectilinearGrid',
    'StructuredGrid',
    'PointSet',
    'PartitionedDataSet',
    'ExplicitStructuredGrid',
]
# The mesh types of the Legacy VTK format, which has no PointSet
_LegacyDataSetTypes: TypeAlias = (
    'UnstructuredGrid | ImageData | PolyData | RectilinearGrid | StructuredGrid'
)
# The blocks of a reader whose blocks are nested to a depth which depends on the file
_CGNSBlock: TypeAlias = 'StructuredGrid | UnstructuredGrid | MultiBlock[_CGNSBlock] | None'
_GLTFBlock: TypeAlias = 'PolyData | MultiBlock[_GLTFBlock] | None'
_OpenFOAMBlock: TypeAlias = 'UnstructuredGrid | PolyData | MultiBlock[_OpenFOAMBlock] | None'


def get_reader(filename: str | Path, force_ext: str | None = None) -> Any:
    """Get a reader for fine-grained control of reading data files.

    Supported file formats and readers:

    .. include:: /api/readers/readers_table.rst

    .. versionchanged:: 0.50
        A directory that cannot be read raises :class:`IsADirectoryError` instead of
        :class:`ValueError`.

    .. versionchanged:: 0.50
        A directory with at least one ``.dcm`` file is read as DICOM, and other files
        in it are ignored.

    Parameters
    ----------
    filename : str, Path
        The string path to the file to read.

    force_ext : str, optional
        An extension to force a specific reader to be chosen.

    Returns
    -------
    pyvista.BaseReader
        A subclass of :class:`pyvista.BaseReader` is returned based on file type.

    See Also
    --------
    pyvista.register_reader
        Register a :class:`BaseReader` subclass for an extension PyVista
        does not ship a reader for.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_human(load=False)
    >>> Path(filename).name
    'Human.vtp'
    >>> reader = pv.get_reader(filename)
    >>> reader
    XMLPolyDataReader('...Human.vtp')
    >>> mesh = reader.read()
    >>> mesh
    PolyData ...
    >>> mesh.plot(color='lightblue')

    """
    # Circular import: reader_registry -> reader
    from pyvista.core.utilities.reader_registry import _ext_selects_reader  # noqa: PLC0415
    from pyvista.core.utilities.reader_registry import _get_ext_handler  # noqa: PLC0415
    from pyvista.core.utilities.reader_registry import _get_ext_reader_class  # noqa: PLC0415
    from pyvista.core.utilities.reader_registry import _missing_reader_message  # noqa: PLC0415
    from pyvista.core.utilities.reader_registry import _optional_reader_class_name  # noqa: PLC0415

    ext = _get_ext_force(filename, force_ext)

    use_ext = _ext_selects_reader(filename, ext, force_ext)

    # Plugins first, so ``override=True`` wins here as it does in ``pv.read``.
    # Without it, registration refuses an extension already in _CLASS_READERS.
    reader_class = (_get_ext_reader_class(ext) or _CLASS_READERS.get(ext)) if use_ext else None

    if reader_class is None and use_ext:
        reader_class = next(
            (
                candidate
                for _, pattern, candidate in _CLASS_READER_PATTERNS
                if pattern.fullmatch(ext)
            ),
            None,
        )

    if reader_class is not None:
        return reader_class(filename)

    if Path(filename).is_dir():
        has_handler = use_ext and _get_ext_handler(ext) is not None
        # Skip hidden files such as the ``._slice.dcm`` metadata files macOS writes
        has_dicom = any(
            get_ext(file) == '.dcm' and not file.name.startswith('.') and file.is_file()
            for file in Path(filename).iterdir()
        )
        if has_dicom and not has_handler:
            return DICOMReader(filename)

        msg = f"Unable to read directory: '{filename}'."
        if has_handler:
            msg += (
                f' The reader registered for {ext} is a plain callable, so it is only '
                f'reachable through `pyvista.read`.'
            )
        else:
            msg += ' Provide a file path instead.'
        raise IsADirectoryError(msg)

    if (missing := _missing_reader_message(ext)) is not None:
        raise ImportError(missing)

    msg = f'`pyvista.get_reader` does not support a file with the {ext} extension'
    if _get_ext_handler(ext) is not None:
        # Claimed by a callable, so there is no reader object to hand back.
        if (package_reader := _optional_reader_class_name(ext)) is not None:
            msg += (
                f'.\n{ext} is read by `pyvista.read`, which dispatches to the reader that '
                f'serves it. For time steps and other reader-level control, use '
                f'`{package_reader}` directly.'
            )
        else:
            msg += (
                f'.\nA custom reader is registered for {ext}, but as a plain callable, so it '
                f'is only reachable through `pyvista.read`. Ask the provider to register a '
                f'`pyvista.BaseReader` subclass to make it available here too.'
            )
    raise ValueError(msg)


class BaseVTKReader(ABC):
    """Simulate a VTK reader."""

    def __init__(self: BaseVTKReader) -> None:
        self._data_object: DataObject | None = None
        self._filename: str | Path | None = None
        self._observers: list[int | Callable[[Any], Any]] = []

    def SetFileName(self, filename: str | Path) -> None:
        """Set file name.

        Parameters
        ----------
        filename : str
            Path of the file to read.

        """
        self._filename = filename

    @abstractmethod
    def UpdateInformation(self) -> None:
        """Update Information from file."""

    def AddObserver(
        self, event_type: int | str, callback: Callable[[Any, int | str], Any]
    ) -> None:
        """Add Observer that can be triggered during Update.

        Parameters
        ----------
        event_type : str
            Event type to observe.

        callback : callable
            Function called when the event is triggered.

        """
        self._observers.append([event_type, callback])  # type: ignore[arg-type, ty:invalid-argument-type]

    def RemoveObservers(self, *args) -> None:  # noqa: ARG002  # numpydoc ignore=PR01
        """Remove Observer."""
        self._observers = []

    def GetProgress(self) -> float:
        """Return the load progress, ``0.0`` before the data loads and ``1.0`` after."""
        return 0.0 if self._data_object is None else 1.0

    def UpdateObservers(self, event_type: int | str) -> None:
        """Call matching observer.

        Parameters
        ----------
        event_type : str
            Event type whose observers are called.

        """
        for event_type_allowed, observer in self._observers:  # type: ignore[misc, ty:not-iterable]
            if event_type_allowed == event_type:
                observer(self, event_type)

    @abstractmethod
    def Update(self) -> None:
        """Update Reader from file and store data internally.

        Set self._data_object.
        """

    def GetOutputDataObject(self, *args) -> DataObject | None:  # noqa: ARG002  # numpydoc ignore=PR01
        """Return stored data."""
        return self._data_object


@abstract_class
class BaseReader(_FileIOBase, Generic[_T_Output_co, _T_Reader_co]):
    """The Base Reader class.

    The base functionality includes reading data from a file,
    and allowing access to the underlying vtk reader. See
    :func:`pyvista.get_reader` for an example using
    a built-in subclass.

    Subclasses parameterize ``BaseReader`` with the concrete
    :class:`~pyvista.DataObject` subclass they produce, e.g.
    :class:`XMLPolyDataReader` is declared as
    ``class XMLPolyDataReader(BaseReader[PolyData, vtkXMLPolyDataReader], ...)`` so
    :meth:`read` returns :class:`~pyvista.PolyData` under static analysis
    without each subclass needing its own ``read`` override. A reader which
    returns one of several types declares all of them, such as
    ``BaseReader['ImageData | PolyData']``. The VTK class a subclass wraps is
    the second argument, as a class or as its name:
    ``BaseReader[pv.PolyData, vtkSTLReader]``.

    .. versionchanged:: 0.50

        Add the VTK class a reader wraps as an optional second argument. A
        reader which returns one of several mesh types declares each of them
        instead of a common parent class.

    Parameters
    ----------
    path : str, Path
        Path of the file to read.

    """

    _class_reader: Any = None
    _reader: Any

    def __init__(self, path: str | Path) -> None:
        """Initialize Reader by setting path."""
        if cls := _declared_vtk_class(type(self)):
            self._reader = cls()
        elif self._class_reader is not None:
            # edge case where some class customization is needed on instantiation
            self._reader = self._class_reader()
        else:
            msg = (
                f'{type(self).__name__} declares no VTK class. Declare it as the second '
                f'argument of its base, such as BaseReader[pv.PolyData, vtkSTLReader].'
            )
            raise TypeError(msg)
        self._filename: str | None = None
        self._progress_bar = False
        self._progress_msg = ''
        self.__directory: str | None = None
        self._set_defaults()
        self.path = str(path)
        self._set_defaults_post()

    def __repr__(self) -> str:
        """Representation of a Reader object."""
        return f"{self.__class__.__name__}('{self.path}')"

    @classmethod
    def _get_extension_mappings(cls) -> Sequence[Mapping[str, type]]:
        # Includes plugins, so ``extensions`` answers for a registered class.
        # Holding the class means its registration already happened, so this
        # need not force entry-point discovery.
        from pyvista.core.utilities.reader_registry import _custom_class_readers  # noqa: PLC0415

        return [_CLASS_READERS, _custom_class_readers]

    @classmethod
    def _get_extension_pattern_mappings(
        cls,
    ) -> list[tuple[re.Pattern[str], type[_FileIOBase]]]:
        return [(pattern, reader) for _, pattern, reader in _CLASS_READER_PATTERNS]

    def show_progress(self, msg: str | None = None) -> None:
        """Show a progress bar when loading the file.

        Parameters
        ----------
        msg : str, optional
            Progress bar message. Defaults to ``"Reading <file base name>"``.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cavity(load=False)
        >>> reader = pv.OpenFOAMReader(filename)
        >>> reader.show_progress()

        """
        self._progress_bar = True
        if msg is None:
            msg = f'Reading {Path(self.path).name}'
        self._progress_msg = msg

    def hide_progress(self) -> None:
        """Hide the progress bar when loading the file.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cavity(load=False)
        >>> reader = pv.OpenFOAMReader(filename)
        >>> reader.hide_progress()

        """
        self._progress_bar = False

    @property
    def reader(self) -> _T_Reader_co:
        """Return the vtk Reader object.

        Returns
        -------
        pyvista.BaseReader
            An instance of the Reader object.

        """
        if self._reader is None:  # pragma: no cover
            raise NotImplementedError
        return self._reader

    @property
    def path(self) -> str:
        """Return or set the filename or directory of the reader.

        Returns
        -------
        str
            Filename or directory of the reader.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_human(load=False)
        >>> reader = pv.XMLPolyDataReader(filename)
        >>> reader.path  # doctest:+SKIP
        '/home/user/.local/share/pyvista/examples/Human.vtp'

        """
        if self._filename is not None:
            return self._filename
        return self.__directory  # type: ignore[return-value, ty:invalid-explicit-return]

    @path.setter
    def path(self, path: str | Path) -> None:
        path = str(path)
        if Path(path).is_dir():
            self._set_directory(str(path))
        elif Path(path).is_file():
            self._set_filename(str(path))
        else:
            msg = f"Path '{path}' is invalid or does not exist."
            raise FileNotFoundError(msg)

    def _set_directory(self, directory: str) -> None:
        """Set directory and update reader."""
        if not hasattr(self.reader, 'SetDirectoryName'):
            msg = (
                f'`{self.__class__.__name__}` does not support reading from a directory: '
                f"'{directory}'. Provide a file path instead."
            )
            raise IsADirectoryError(msg)
        self._filename = None
        self.__directory = directory
        self._reader.SetDirectoryName(directory)
        self._update_information()

    def _set_filename(self, filename: str) -> None:
        """Set filename and update reader."""
        # Private method since changing file type requires a
        # different subclass.
        self.__directory = None
        self._filename = filename
        self._reader.SetFileName(filename)
        self._update_information()

    def read(self, *, validate: bool | None = None) -> _T_Output_co:  # numpydoc ignore=RT01
        """Read data in file.

        Parameters
        ----------
        validate : bool, optional
            Forwarded to :func:`pyvista.wrap` as the ``validate`` keyword.
            When ``True``, perform a cheap array-length sanity check on the
            read dataset and emit a :class:`~pyvista.InvalidMeshWarning` on a
            mismatch. When ``False``, skip the check entirely. When ``None``
            (the default), honor
            :attr:`pyvista.core.config.Config.validate_on_wrap`.

            .. versionadded:: 0.48

        Returns
        -------
        pyvista.DataObject
            PyVista dataset. The concrete subclass is determined by the
            specific ``*Reader`` used; for example,
            :class:`~pyvista.XMLUnstructuredGridReader` produces an
            :class:`~pyvista.UnstructuredGrid`.

        """
        _update_alg(self._reader, progress_bar=self._progress_bar, message=self._progress_msg)
        data = wrap(self._reader.GetOutputDataObject(0), validate=validate)
        if data is None:  # pragma: no cover
            msg = 'File reader failed to read and/or produced no output.'
            raise RuntimeError(msg)
        data._post_file_load_processing()

        # check for any pyvista metadata
        data._restore_metadata()
        return cast('_T_Output_co', data)

    def _update_information(self) -> None:
        self._reader.UpdateInformation()

    def _set_defaults(self) -> None:
        """Set defaults on reader, if needed."""

    def _set_defaults_post(self) -> None:
        """Set defaults on reader post setting file, if needed."""


class PointCellDataSelection(_NoNewAttrMixin):
    """``Mixin`` for readers that support data array selections.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_backward_facing_step(load=False)
    >>> Path(filename).name
    'foam_case_0_0_0_0.case'
    >>> reader = pv.get_reader(filename)
    >>> reader
    EnSightReader('.../foam_case_0_0_0_0.case')
    >>> reader.cell_array_names
    ['v2', 'nut', 'k', 'nuTilda', 'p', 'omega', 'f', 'epsilon', 'U']
    >>> reader.point_array_names
    []
    >>> reader.all_cell_arrays_status  # doctest: +NORMALIZE_WHITESPACE
    {'v2': True, 'nut': True, 'k': True, 'nuTilda': True, 'p': True,
    'omega': True, 'f': True, 'epsilon': True, 'U': True}
    >>> reader.disable_all_cell_arrays()
    >>> reader.enable_cell_array('U')
    >>> mesh = reader.read()  # MultiBlock mesh
    >>> mesh[0].array_names
    ['U']

    """

    @property
    def number_point_arrays(self) -> int:
        """Return the number of point arrays.

        Returns
        -------
        int
            Number of point arrays.

        """
        return self.reader.GetNumberOfPointArrays()  # type: ignore[attr-defined, ty:missing-attribute]

    @property
    def point_array_names(self) -> list[str]:
        """Return the list of all point array names.

        Returns
        -------
        list[str]
            List of all point array names.

        """
        return [self.reader.GetPointArrayName(i) for i in range(self.number_point_arrays)]  # type: ignore[attr-defined, ty:missing-attribute]

    def enable_point_array(self, name: str) -> None:
        """Enable point array with name.

        Parameters
        ----------
        name : str
            Point array name.

        """
        self.reader.SetPointArrayStatus(name, 1)  # type: ignore[attr-defined, ty:missing-attribute]

    def disable_point_array(self, name: str) -> None:
        """Disable point array with name.

        Parameters
        ----------
        name : str
            Point array name.

        """
        self.reader.SetPointArrayStatus(name, 0)  # type: ignore[attr-defined, ty:missing-attribute]

    def point_array_status(self, name: str) -> bool:
        """Get status of point array with name.

        Parameters
        ----------
        name : str
            Point array name.

        Returns
        -------
        bool
            Whether reading the cell array is enabled.

        """
        return bool(self.reader.GetPointArrayStatus(name))  # type: ignore[attr-defined, ty:missing-attribute]

    def enable_all_point_arrays(self) -> None:
        """Enable all point arrays."""
        for name in self.point_array_names:
            self.enable_point_array(name)

    def disable_all_point_arrays(self) -> None:
        """Disable all point arrays."""
        for name in self.point_array_names:
            self.disable_point_array(name)

    @property
    def all_point_arrays_status(self) -> dict[str, bool]:
        """Return the status of all point arrays.

        Returns
        -------
        dict[str, bool]
            Status of all point arrays.

        """
        return {name: self.point_array_status(name) for name in self.point_array_names}

    @property
    def number_cell_arrays(self) -> int:
        """Return the number of cell arrays.

        Returns
        -------
        int
            Number of cell arrays.

        """
        return self.reader.GetNumberOfCellArrays()  # type: ignore[attr-defined, ty:missing-attribute]

    @property
    def cell_array_names(self) -> list[str]:
        """Return the list of all cell array names.

        Returns
        -------
        list[str]
            List of all cell array names.

        """
        return [self.reader.GetCellArrayName(i) for i in range(self.number_cell_arrays)]  # type: ignore[attr-defined, ty:missing-attribute]

    def enable_cell_array(self, name: str) -> None:
        """Enable cell array with name.

        Parameters
        ----------
        name : str
            Cell array name.

        """
        self.reader.SetCellArrayStatus(name, 1)  # type: ignore[attr-defined, ty:missing-attribute]

    def disable_cell_array(self, name: str) -> None:
        """Disable cell array with name.

        Parameters
        ----------
        name : str
            Cell array name.

        """
        self.reader.SetCellArrayStatus(name, 0)  # type: ignore[attr-defined, ty:missing-attribute]

    def cell_array_status(self, name: str) -> bool:
        """Get status of cell array with name.

        Parameters
        ----------
        name : str
            Cell array name.

        Returns
        -------
        bool
            Whether reading the cell array is enabled.

        """
        return bool(self.reader.GetCellArrayStatus(name))  # type: ignore[attr-defined, ty:missing-attribute]

    def enable_all_cell_arrays(self) -> None:
        """Enable all cell arrays."""
        for name in self.cell_array_names:
            self.enable_cell_array(name)

    def disable_all_cell_arrays(self) -> None:
        """Disable all cell arrays."""
        for name in self.cell_array_names:
            self.disable_cell_array(name)

    @property
    def all_cell_arrays_status(self) -> dict[str, bool]:
        """Return the status of all cell arrays.

        Returns
        -------
        dict[str, bool]
            Name and if the cell array is available.

        """
        return {name: self.cell_array_status(name) for name in self.cell_array_names}


class TimeReader(ABC):
    """Abstract class for readers supporting time."""

    @property
    @abstractmethod
    def number_time_points(self) -> int:
        """Return number of time points or iterations available to read."""

    @abstractmethod
    def time_point_value(self, time_point: int) -> float:
        """Value of time point or iteration by index.

        Parameters
        ----------
        time_point : int
            Time point index.

        Returns
        -------
        float
            Value of the time point or iteration.

        """

    @property
    def time_values(self) -> list[float]:
        """All time or iteration values."""
        return [self.time_point_value(idx) for idx in range(self.number_time_points)]

    @property
    @abstractmethod
    def active_time_value(self) -> float:
        """Active time or iteration value."""

    @abstractmethod
    def set_active_time_value(self, time_value: float) -> None:
        """Set active time or iteration value.

        Parameters
        ----------
        time_value : float
            Time or iteration value to set as active.

        """

    @abstractmethod
    def set_active_time_point(self, time_point: int) -> None:
        """Set active time or iteration by index.

        Parameters
        ----------
        time_point : int
            Time or iteration point index for setting active time.

        """


class XMLImageDataReader(
    BaseReader['ImageData', '_vtk.vtkXMLImageDataReader'], PointCellDataSelection
):
    """Reader for the VTK ImageData format (``.vti``).

    Wraps :vtk:`vtkXMLImageDataReader`.

    """

    _format = _formats.VTK_IMAGE_DATA


class XMLPImageDataReader(
    BaseReader['ImageData', '_vtk.vtkXMLPImageDataReader'], PointCellDataSelection
):
    """Reader for the VTK ImageData (partitioned) format (``.pvti``).

    Wraps :vtk:`vtkXMLPImageDataReader`.

    """

    _format = _formats.VTK_IMAGE_DATA_PARTITIONED


class XMLRectilinearGridReader(
    BaseReader['RectilinearGrid', '_vtk.vtkXMLRectilinearGridReader'], PointCellDataSelection
):
    """Reader for the VTK RectilinearGrid format (``.vtr``).

    Wraps :vtk:`vtkXMLRectilinearGridReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_rectilinear_grid(load=False)
    >>> Path(filename).name
    'RectilinearGrid.vtr'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> sliced_mesh = mesh.slice('y')
    >>> sliced_mesh.plot(
    ...     scalars='Void Volume Fraction',
    ...     cpos='xz',
    ...     show_scalar_bar=False,
    ... )

    """

    _format = _formats.VTK_RECTILINEAR_GRID


class XMLPRectilinearGridReader(
    BaseReader['RectilinearGrid', '_vtk.vtkXMLPRectilinearGridReader'], PointCellDataSelection
):
    """Reader for the VTK RectilinearGrid (partitioned) format (``.pvtr``).

    Wraps :vtk:`vtkXMLPRectilinearGridReader`.

    """

    _format = _formats.VTK_RECTILINEAR_GRID_PARTITIONED


class XMLUnstructuredGridReader(
    BaseReader['UnstructuredGrid', '_vtk.vtkXMLUnstructuredGridReader'], PointCellDataSelection
):
    """Reader for the VTK UnstructuredGrid format (``.vtu``).

    Wraps :vtk:`vtkXMLUnstructuredGridReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_notch_displacement(load=False)
    >>> Path(filename).name
    'notch_disp_v2.vtu'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot(
    ...     scalars='Nodal Displacement',
    ...     component=0,
    ...     cpos='xy',
    ...     show_scalar_bar=False,
    ... )

    """

    _format = _formats.VTK_UNSTRUCTURED_GRID


class XMLPUnstructuredGridReader(
    BaseReader['UnstructuredGrid', '_vtk.vtkXMLPUnstructuredGridReader'], PointCellDataSelection
):
    """Reader for the VTK UnstructuredGrid (partitioned) format (``.pvtu``).

    Wraps :vtk:`vtkXMLPUnstructuredGridReader`.

    """

    _format = _formats.VTK_UNSTRUCTURED_GRID_PARTITIONED


class XMLPolyDataReader(
    BaseReader['PolyData', '_vtk.vtkXMLPolyDataReader'], PointCellDataSelection
):
    """Reader for the VTK PolyData format (``.vtp``).

    Wraps :vtk:`vtkXMLPolyDataReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_cow_head(load=False)
    >>> Path(filename).name
    'cowHead.vtp'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> cpos = pv.CameraPosition(
    ...     position=(12, 3.5, -4.5), focal_point=(4.5, 1.6, 0), viewup=(0, 1, 0.3)
    ... )
    >>> mesh.plot(
    ...     cpos=cpos,
    ...     clim=[0, 100],
    ...     show_scalar_bar=False,
    ... )

    """

    _format = _formats.VTK_POLYDATA


class XMLStructuredGridReader(
    BaseReader['StructuredGrid', '_vtk.vtkXMLStructuredGridReader'], PointCellDataSelection
):
    """Reader for the VTK StructuredGrid format (``.vts``).

    Wraps :vtk:`vtkXMLStructuredGridReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_structured_grid(load=False)
    >>> Path(filename).name
    'StructuredGrid.vts'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot(style='wireframe', line_width=4, show_scalar_bar=False)

    """

    _format = _formats.VTK_STRUCTURED_GRID


class XMLMultiBlockDataReader(
    BaseReader['MultiBlock', '_vtk.vtkXMLMultiBlockDataReader'], PointCellDataSelection
):
    """Reader for the VTK MultiBlock format (``.vtm``, ``.vtmb``).

    Wraps :vtk:`vtkXMLMultiBlockDataReader`.

    """

    _format = _formats.VTK_MULTIBLOCK


class EnSightReader(
    BaseReader[
        'MultiBlock[UnstructuredGrid | StructuredGrid | RectilinearGrid | ImageData | None]',
        '_vtk.vtkGenericEnSightReader',
    ],
    PointCellDataSelection,
    TimeReader,
):
    """Reader for the EnSight format (``.case``).

    Wraps :vtk:`vtkGenericEnSightReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_cylinder_crossflow(load=False)
    >>> Path(filename).name
    'cylinder_Re35.case'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot(
    ...     scalars='velocity',
    ...     component=1,
    ...     clim=[-20, 20],
    ...     cpos='xy',
    ...     cmap='RdBu',
    ...     show_scalar_bar=False,
    ... )

    """

    _format = _formats.ENSIGHT

    def _set_filename(self, filename: str) -> None:
        """Set filename and update reader."""
        # Private method since changing file type requires a
        # different subclass.
        self._filename = filename
        self.reader.SetCaseFileName(filename)
        self._update_information()
        self._active_time_set = 0

    @property
    def number_time_points(self) -> int:
        """Return number of time points or iterations available to read."""
        item = self.reader.GetTimeSets().GetItem(self.active_time_set)
        if item is None:
            return 0
        return item.GetSize() if pv.vtk_version_info < (9, 7) else item.GetCapacity()

    def time_point_value(self, time_point: int) -> float:
        """Value of time point or iteration by index.

        Parameters
        ----------
        time_point : int
            Time point index.

        Returns
        -------
        float
            Value of the time point or iteration.

        """
        return self.reader.GetTimeSets().GetItem(self.active_time_set).GetValue(time_point)

    @property
    def active_time_value(self) -> float:
        """Active time or iteration value."""
        return self.reader.GetTimeValue()

    def set_active_time_value(self, time_value: float) -> None:
        """Set active time or iteration value.

        Parameters
        ----------
        time_value : float
            Time or iteration value to set as active.

        """
        if time_value not in self.time_values:
            msg = f'Not a valid time {time_value} from available time values: {self.time_values}'
            raise ValueError(msg)
        self.reader.SetTimeValue(time_value)

    def set_active_time_point(self, time_point: int) -> None:
        """Set active time or iteration by index.

        Parameters
        ----------
        time_point : int
            Time or iteration point index for setting active time.

        """
        self.reader.SetTimeValue(self.time_point_value(time_point))

    @property
    def active_time_set(self) -> int:
        """Return the index of the active time set of the reader."""
        return self._active_time_set

    def set_active_time_set(self, time_set: int) -> None:
        """Set the active time set by index.

        Parameters
        ----------
        time_set : int
            Index of the desired time set.

        Raises
        ------
        IndexError
            If the desired time set does not exist.

        """
        number_time_sets = self.reader.GetTimeSets().GetNumberOfItems()
        if time_set in range(number_time_sets):
            self._active_time_set = time_set
        else:
            msg = f'Time set index {time_set} not in {range(number_time_sets)}'
            raise IndexError(msg)


class OpenFOAMReader(
    BaseReader['MultiBlock[_OpenFOAMBlock]', _T_OpenFOAMReader_co],
    PointCellDataSelection,
    TimeReader,
):
    """Reader for the OpenFOAM format (``.foam``).

    By default, PyVista enables all patch arrays. This is a deviation
    from the VTK default.

    Wraps :vtk:`vtkOpenFOAMReader`.

    """

    _format = _formats.OPENFOAM

    def _set_defaults_post(self) -> None:
        self.enable_all_patch_arrays()

    @property
    def number_time_points(self) -> int:
        """Return number of time points or iterations available to read."""
        return self.reader.GetTimeValues().GetNumberOfValues()

    def time_point_value(self, time_point: int) -> float:
        """Value of time point or iteration by index.

        Parameters
        ----------
        time_point : int
            Time point index.

        Returns
        -------
        float
            Value of the time point or iteration.

        """
        return self.reader.GetTimeValues().GetValue(time_point)

    @property
    def active_time_value(self) -> float:
        """Active time or iteration value."""
        try:
            value = self.reader.GetTimeValue()
        except AttributeError as err:  # pragma: no cover
            msg = 'Inspecting active time value only supported for vtk versions >9.1.0'
            raise AttributeError(msg) from err
        return value

    def set_active_time_value(self, time_value: float) -> None:
        """Set active time or iteration value.

        Parameters
        ----------
        time_value : float
            Time or iteration value to set as active.

        """
        if time_value not in self.time_values:
            msg = f'Not a valid time {time_value} from available time values: {self.time_values}'
            raise ValueError(msg)
        self.reader.UpdateTimeStep(time_value)

    def set_active_time_point(self, time_point: int) -> None:
        """Set active time or iteration by index.

        Parameters
        ----------
        time_point : int
            Time or iteration point index for setting active time.

        """
        self.reader.UpdateTimeStep(self.time_point_value(time_point))

    @property
    def decompose_polyhedra(self) -> bool:
        """Whether polyhedra are to be decomposed when read.

        .. warning::
            Support for polyhedral decomposition has been deprecated
            in VTK 9.3 and has been removed prior to VTK 9.4

        Returns
        -------
        bool
            If ``True``, decompose polyhedra into tetrahedra and pyramids.

        """
        return bool(self._reader.GetDecomposePolyhedra())

    @decompose_polyhedra.setter
    def decompose_polyhedra(self, value: bool) -> None:
        self._reader.SetDecomposePolyhedra(value)

    @property
    def skip_zero_time(self) -> bool:
        """Indicate whether or not to ignore the '/0' time directory.

        Returns
        -------
        bool
            If ``True``, ignore the '/0' time directory.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cavity(load=False)
        >>> reader = pv.OpenFOAMReader(filename)
        >>> reader.skip_zero_time = False
        >>> reader.skip_zero_time
        False

        """
        return bool(self.reader.GetSkipZeroTime())

    @skip_zero_time.setter
    def skip_zero_time(self, value: bool) -> None:
        self.reader.SetSkipZeroTime(value)
        self._update_information()
        self.reader.SetRefresh()

    @property
    def cell_to_point_creation(self) -> bool:
        """Whether cell data is translated to point data when read.

        Returns
        -------
        bool
            If ``True``, translate cell data to point data.

        Warnings
        --------
        When ``True``, cell and point data arrays will have
        duplicate names.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cavity(load=False)
        >>> reader = pv.OpenFOAMReader(filename)
        >>> reader.cell_to_point_creation = False
        >>> reader.cell_to_point_creation
        False

        """
        return bool(self.reader.GetCreateCellToPoint())

    @cell_to_point_creation.setter
    def cell_to_point_creation(self, value: bool) -> None:
        self.reader.SetCreateCellToPoint(value)

    @property
    def number_patch_arrays(self) -> int:
        """Return number of patch arrays in dataset.

        Returns
        -------
        int
            Number of patch arrays in the dataset.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cavity(load=False)
        >>> reader = pv.OpenFOAMReader(filename)
        >>> reader.number_patch_arrays
        4

        """
        return self.reader.GetNumberOfPatchArrays()

    @property
    def patch_array_names(self) -> list[str]:
        """Names of patch arrays in a list.

        Returns
        -------
        list[str]
            Names of the patch arrays.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cavity(load=False)
        >>> reader = pv.OpenFOAMReader(filename)
        >>> reader.patch_array_names
        ['internalMesh', 'patch/movingWall', 'patch/fixedWalls', 'patch/frontAndBack']

        """
        return [self.reader.GetPatchArrayName(i) for i in range(self.number_patch_arrays)]

    def enable_patch_array(self, name: str) -> None:
        """Enable reading of patch array.

        Parameters
        ----------
        name : str
            Which patch array to enable.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cavity(load=False)
        >>> reader = pv.OpenFOAMReader(filename)
        >>> reader.enable_patch_array('patch/movingWall')
        >>> reader.patch_array_status('patch/movingWall')
        True

        """
        self.reader.SetPatchArrayStatus(name, 1)

    def disable_patch_array(self, name: str) -> None:
        """Disable reading of patch array.

        Parameters
        ----------
        name : str
            Which patch array to disable.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cavity(load=False)
        >>> reader = pv.OpenFOAMReader(filename)
        >>> reader.disable_patch_array('internalMesh')
        >>> reader.patch_array_status('internalMesh')
        False

        """
        self.reader.SetPatchArrayStatus(name, 0)

    def patch_array_status(self, name: str) -> bool:
        """Return status of reading patch array.

        Parameters
        ----------
        name : str
            Which patch array to report status.

        Returns
        -------
        bool
                Whether the patch with the given name is to be read.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cavity(load=False)
        >>> reader = pv.OpenFOAMReader(filename)
        >>> reader.enable_patch_array('patch/movingWall')
        >>> reader.patch_array_status('patch/movingWall')
        True

        """
        return bool(self.reader.GetPatchArrayStatus(name))

    def enable_all_patch_arrays(self) -> None:
        """Enable reading of all patch arrays.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cavity(load=False)
        >>> reader = pv.OpenFOAMReader(filename)
        >>> reader.enable_all_patch_arrays()
        >>> assert reader.patch_array_status('patch/movingWall')
        >>> assert reader.patch_array_status('patch/fixedWalls')

        """
        self.reader.EnableAllPatchArrays()

    def disable_all_patch_arrays(self) -> None:
        """Disable reading of all patch arrays.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cavity(load=False)
        >>> reader = pv.OpenFOAMReader(filename)
        >>> reader.disable_all_patch_arrays()
        >>> assert not reader.patch_array_status('patch.movingWall')
        >>> assert not reader.patch_array_status('internalMesh')

        """
        self.reader.DisableAllPatchArrays()

    @property
    def all_patch_arrays_status(self) -> dict[str, bool]:
        """Status of reading all patch arrays.

        Returns
        -------
        dict[str, bool]
            Dict key is the patch name and the value is whether it will be read.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cavity(load=False)
        >>> reader = pv.OpenFOAMReader(filename)
        >>> reader.all_patch_arrays_status  # doctest: +NORMALIZE_WHITESPACE
        {'internalMesh': True, 'patch/movingWall': True, 'patch/fixedWalls': True,
         'patch/frontAndBack': True}

        """
        return {name: self.patch_array_status(name) for name in self.patch_array_names}


class POpenFOAMReader(OpenFOAMReader['_vtk.vtkPOpenFOAMReader']):
    """Parallel reader for the OpenFOAM format (``.foam``).

    Wraps :vtk:`vtkPOpenFOAMReader`.

    Can read parallel-decomposed mesh information and time dependent data.
    This reader can be used for serial generated data,
    parallel reconstructed data, and decomposed data.
    """

    @property
    def case_type(self) -> _CaseTypeOptions:
        """Indicate whether decomposed mesh or reconstructed mesh should be read.

        Returns
        -------
        str
            If ``'reconstructed'``, reconstructed mesh should be read.
            If ``'decomposed'``, decomposed mesh should be read.

        Raises
        ------
        ValueError
            If the value is not in ['reconstructed', 'decomposed']

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cavity(load=False)
        >>> reader = pv.POpenFOAMReader(filename)
        >>> reader.case_type = 'reconstructed'
        >>> reader.case_type
        'reconstructed'

        """
        return 'reconstructed' if self.reader.GetCaseType() else 'decomposed'

    @case_type.setter
    def case_type(self, value: _CaseTypeOptions) -> None:
        _validation.check_contains(
            get_args(_CaseTypeOptions), must_contain=value, name='case_type'
        )
        self.reader.SetCaseType(1 if value == 'reconstructed' else 0)

        self._update_information()


class PLYReader(BaseReader['PolyData', '_vtk.vtkPLYReader']):
    """Reader for the Stanford PLY format (``.ply``).

    Wraps :vtk:`vtkPLYReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_lobster(load=False)
    >>> Path(filename).name
    'lobster.ply'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _format = _formats.PLY


class OBJReader(BaseReader['PolyData', '_vtk.vtkOBJReader']):
    """Reader for the Wavefront OBJ format (``.obj``).

    Wraps :vtk:`vtkOBJReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_trumpet(load=False)
    >>> Path(filename).name
    'trumpet.obj'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot(cpos='yz', show_scalar_bar=False)

    """

    _format = _formats.OBJ


class STLReader(BaseReader['PolyData', '_vtk.vtkSTLReader']):
    """Reader for the Stereolithography format (``.stl``).

    Wraps :vtk:`vtkSTLReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_cad_model(load=False)
    >>> Path(filename).name
    '42400-IDGH.stl'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _format = _formats.STL


class TecplotReader(
    BaseReader['MultiBlock[StructuredGrid | UnstructuredGrid | None]', '_vtk.vtkTecplotReader']
):
    """Reader for the Tecplot format (``.dat``).

    Reads ASCII Tecplot files. Wraps :vtk:`vtkTecplotReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> filename = examples.download_tecplot_ascii(load=False)
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh[0].plot()

    """

    _format = _formats.TECPLOT


class VTKDataSetReader(BaseReader[_LegacyDataSetTypes, '_vtk.vtkDataSetReader']):
    """Reader for the Legacy VTK format (``.vtk``).

    Wraps :vtk:`vtkDataSetReader`.

    Notes
    -----
    This reader calls ``ReadAllScalarsOn``, ``ReadAllColorScalarsOn``,
    ``ReadAllNormalsOn``, ``ReadAllTCoordsOn``, ``ReadAllVectorsOn``,
    and ``ReadAllFieldsOn`` on the underlying :vtk:`vtkDataSetReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_brain(load=False)
    >>> Path(filename).name
    'brain.vtk'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> sliced_mesh = mesh.slice('x')
    >>> sliced_mesh.plot(cpos='yz', show_scalar_bar=False)

    """

    _format = _formats.LEGACY_VTK

    def _set_defaults_post(self) -> None:
        self.reader.ReadAllScalarsOn()
        self.reader.ReadAllColorScalarsOn()
        self.reader.ReadAllNormalsOn()
        self.reader.ReadAllTCoordsOn()
        self.reader.ReadAllVectorsOn()
        self.reader.ReadAllFieldsOn()
        self.reader.ReadAllTensorsOn()


class VTKPDataSetReader(BaseReader[_LegacyDataSetTypes, '_vtk.vtkPDataSetReader']):
    """Reader for the Legacy VTK (partitioned) format (``.pvtk``).

    Wraps :vtk:`vtkPDataSetReader`.

    """

    _format = _formats.LEGACY_VTK_PARTITIONED


class BYUReader(BaseReader['PolyData', '_vtk.vtkBYUReader']):
    """Reader for the MOVIE.BYU format (``.g``).

    Wraps :vtk:`vtkBYUReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_teapot(load=False)
    >>> Path(filename).name
    'teapot.g'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot(cpos='xy', show_scalar_bar=False)

    """

    _format = _formats.BYU


class FacetReader(BaseReader['PolyData', '_vtk.vtkFacetReader']):
    """Reader for the Facet Polygonal Data format (``.facet``).

    Wraps :vtk:`vtkFacetReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_clown(load=False)
    >>> Path(filename).name
    'clown.facet'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot(color='red')

    """

    _format = _formats.FACET


class Plot3DMetaReader(
    BaseReader['MultiBlock[StructuredGrid | None]', '_vtk.vtkPlot3DMetaReader']
):
    """Reader for the PLOT3D Meta format (``.p3d``).

    Wraps :vtk:`vtkPlot3DMetaReader`.

    """

    _format = _formats.PLOT3D_META


class Plot3DFunctionEnum(IntEnum):
    """An enumeration for the functions used in :class:`MultiBlockPlot3DReader`."""

    DENSITY = 100
    PRESSURE = 110
    PRESSURE_COEFFICIENT = 111
    MACH = 112
    SPEED_OF_SOUND = 113
    TEMPERATURE = 120
    ENTHALPY = 130
    INTERNAL_ENERGY = 140
    KINETIC_ENERGY = 144
    VELOCITY_MAGNITUDE = 153
    STAGNATION_ENERGY = 163
    ENTROPY = 170
    SWIRL = 184
    VELOCITY = 200
    VORTICITY = 201
    MOMENTUM = 202
    PRESSURE_GRADIENT = 210
    STRAIN_RATE = 212
    VORTICITY_MAGNITUDE = 211


class MultiBlockPlot3DReader(
    BaseReader['MultiBlock[StructuredGrid | None]', '_vtk.vtkMultiBlockPLOT3DReader']
):
    """Reader for the PLOT3D format (``.xyz``).

    Wraps :vtk:`vtkMultiBlockPLOT3DReader`.

    The methods :meth:`add_function()` and :meth:`remove_function()` accept values from
    :class:`Plot3DFunctionEnum`. For convenience, the values of that enumeration are available as
    class variables, as shown below.

        - ``MultiBlockPlot3DReader.DENSITY = Plot3DFunctionEnum.DENSITY``
        - ``MultiBlockPlot3DReader.PRESSURE = Plot3DFunctionEnum.PRESSURE``
        - ``MultiBlockPlot3DReader.PRESSURE_COEFFICIENT = Plot3DFunctionEnum.PRESSURE_COEFFICIENT``
        - ``MultiBlockPlot3DReader.MACH = Plot3DFunctionEnum.MACH``
        - ``MultiBlockPlot3DReader.SPEED_OF_SOUND = Plot3DFunctionEnum.SPEED_OF_SOUND``
        - ``MultiBlockPlot3DReader.TEMPERATURE = Plot3DFunctionEnum.TEMPERATURE``
        - ``MultiBlockPlot3DReader.ENTHALPY = Plot3DFunctionEnum.ENTHALPY``
        - ``MultiBlockPlot3DReader.INTERNAL_ENERGY = Plot3DFunctionEnum.INTERNAL_ENERGY``
        - ``MultiBlockPlot3DReader.KINETIC_ENERGY = Plot3DFunctionEnum.KINETIC_ENERGY``
        - ``MultiBlockPlot3DReader.VELOCITY_MAGNITUDE = Plot3DFunctionEnum.VELOCITY_MAGNITUDE``
        - ``MultiBlockPlot3DReader.STAGNATION_ENERGY = Plot3DFunctionEnum.STAGNATION_ENERGY``
        - ``MultiBlockPlot3DReader.ENTROPY = Plot3DFunctionEnum.ENTROPY``
        - ``MultiBlockPlot3DReader.SWIRL = Plot3DFunctionEnum.SWIRL``
        - ``MultiBlockPlot3DReader.VELOCITY = Plot3DFunctionEnum.VELOCITY``
        - ``MultiBlockPlot3DReader.VORTICITY = Plot3DFunctionEnum.VORTICITY``
        - ``MultiBlockPlot3DReader.MOMENTUM = Plot3DFunctionEnum.MOMENTUM``
        - ``MultiBlockPlot3DReader.PRESSURE_GRADIENT = Plot3DFunctionEnum.PRESSURE_GRADIENT``
        - ``MultiBlockPlot3DReader.STRAIN_RATE = Plot3DFunctionEnum.STRAIN_RATE``
        - ``MultiBlockPlot3DReader.VORTICITY_MAGNITUDE = Plot3DFunctionEnum.VORTICITY_MAGNITUDE``
    """

    _format = _formats.PLOT3D

    # pull in function name enum values as class constants
    DENSITY = Plot3DFunctionEnum.DENSITY
    PRESSURE = Plot3DFunctionEnum.PRESSURE
    PRESSURE_COEFFICIENT = Plot3DFunctionEnum.PRESSURE_COEFFICIENT
    MACH = Plot3DFunctionEnum.MACH
    SPEED_OF_SOUND = Plot3DFunctionEnum.SPEED_OF_SOUND
    TEMPERATURE = Plot3DFunctionEnum.TEMPERATURE
    ENTHALPY = Plot3DFunctionEnum.ENTHALPY
    INTERNAL_ENERGY = Plot3DFunctionEnum.INTERNAL_ENERGY
    KINETIC_ENERGY = Plot3DFunctionEnum.KINETIC_ENERGY
    VELOCITY_MAGNITUDE = Plot3DFunctionEnum.VELOCITY_MAGNITUDE
    STAGNATION_ENERGY = Plot3DFunctionEnum.STAGNATION_ENERGY
    ENTROPY = Plot3DFunctionEnum.ENTROPY
    SWIRL = Plot3DFunctionEnum.SWIRL
    VELOCITY = Plot3DFunctionEnum.VELOCITY
    VORTICITY = Plot3DFunctionEnum.VORTICITY
    MOMENTUM = Plot3DFunctionEnum.MOMENTUM
    PRESSURE_GRADIENT = Plot3DFunctionEnum.PRESSURE_GRADIENT
    STRAIN_RATE = Plot3DFunctionEnum.STRAIN_RATE
    VORTICITY_MAGNITUDE = Plot3DFunctionEnum.VORTICITY_MAGNITUDE

    def _set_defaults(self) -> None:
        self.auto_detect_format = True

    def add_q_files(self, files: str | Path | Sequence[str | Path]) -> None:
        """Add q files.

        Parameters
        ----------
        files : str | sequence[str]
            Solution file or files to add.

        """
        # files may be a list or a single filename
        if isinstance(files, (str, Path)):
            files = [files] if files else []
        files = [_process_filename(f) for f in files]

        # AddFileName supports reading multiple q files
        for q_filename in files:
            self.reader.AddFileName(str(q_filename))

    @property
    def auto_detect_format(self) -> bool:
        """Whether to try to automatically detect format such as byte order, etc."""
        return bool(self.reader.GetAutoDetectFormat())

    @auto_detect_format.setter
    def auto_detect_format(self, value: bool) -> None:
        self.reader.SetAutoDetectFormat(value)

    def add_function(self, value: int | Plot3DFunctionEnum) -> None:
        """Specify additional functions to compute.

        The available functions are enumerated in :class:`Plot3DFunctionEnum`. The members of this
        enumeration are most easily accessed by their aliases as class variables.

        Multiple functions may be requested by calling this method multiple times.

        Parameters
        ----------
        value : int | Plot3DFunctionEnum
            The function to add.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_file('multi-bin.xyz')
        >>> reader = pv.reader.MultiBlockPlot3DReader(filename)
        >>> reader.add_function(112)  # add a function by its integer value
        >>> reader.add_function(
        ...     reader.PRESSURE_COEFFICIENT
        ... )  # add a function by enumeration via class variable alias

        """
        if isinstance(value, Enum):
            value = value.value
        self.reader.AddFunction(value)

    def remove_function(self, value: int | Plot3DFunctionEnum) -> None:
        """Remove one function from list of functions to compute.

        For details on the types of accepted values, see :meth:``add_function``.

        Parameters
        ----------
        value : int | Plot3DFunctionEnum
            The function to remove.

        """
        if isinstance(value, Enum):
            value = value.value
        self.reader.RemoveFunction(value)

    def remove_all_functions(self) -> None:
        """Remove all functions from list of functions to compute."""
        self.reader.RemoveAllFunctions()

    @property
    def preserve_intermediate_functions(self) -> bool:
        """When ``True`` (default), intermediate computed quantities will be preserved.

        For example, if ``VelocityMagnitude`` is enabled, but not ``Velocity``, the reader still
        needs to compute ``Velocity``. If ``preserve_intermediate_functions`` is
        ``False``, then the output will not have ``Velocity`` array, only the requested
        ``VelocityMagnitude``.

        This is useful to avoid using up memory for arrays that are not relevant for the analysis.

        Returns
        -------
        bool
            Whether intermediate computed quantities are preserved.

        """
        return bool(self.reader.GetPreserveIntermediateFunctions())

    @preserve_intermediate_functions.setter
    def preserve_intermediate_functions(self, val: bool) -> None:
        self.reader.SetPreserveIntermediateFunctions(val)

    @property
    def gamma(self) -> float:
        """Ratio of specific heats."""
        return self.reader.GetGamma()

    @gamma.setter
    def gamma(self, val: float) -> None:
        self.reader.SetGamma(val)

    @property
    def r_gas_constant(self) -> float:
        """Gas constant."""
        return self.reader.GetR()

    @r_gas_constant.setter
    def r_gas_constant(self, val: float) -> None:
        self.reader.SetR(val)


class CGNSReader(
    BaseReader['MultiBlock[_CGNSBlock]', '_vtk.vtkCGNSReader'], PointCellDataSelection
):
    """Reader for the CGNS format (``.cgns``).

    Creates a multi-block dataset and reads unstructured grids and structured
    meshes from binary files stored in CGNS file format, with data stored at
    the nodes, cells, or faces.

    By default, all point and cell arrays are loaded as well as the boundary
    patch. This varies from VTK's defaults. For more details, see
    :vtk:`vtkCGNSReader`.

    Examples
    --------
    Load a CGNS file. All arrays are loaded by default.

    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> filename = examples.download_cgns_multi(load=False)
    >>> reader = pv.CGNSReader(filename)
    >>> reader.load_boundary_patch = False
    >>> ds = reader.read()
    >>> ds[0][0].cell_data
    pyvista DataSetAttributes
    Association     : CELL
    Active Scalars  : None
    Active Vectors  : Momentum
    Active Texture  : None
    Active Normals  : None
    Contains arrays :
        Density                 float64    (2928,)
        Momentum                float64    (2928, 3)            VECTORS
        EnergyStagnationDensity float64    (2928,)
        ViscosityEddy           float64    (2928,)
        TurbulentDistance       float64    (2928,)
        TurbulentSANuTilde      float64    (2928,)

    """

    _format = _formats.CGNS

    def _set_defaults_post(self) -> None:
        self.enable_all_point_arrays()
        self.enable_all_cell_arrays()
        self.load_boundary_patch = True

    @property
    def distribute_blocks(self) -> bool:
        """Distribute each block in each zone across ranks.

        To make the reader disregard the piece request and read all blocks in the
        zone, set this to ``False``. The default is ``True``.

        Returns
        -------
        bool
            If ``True``, distribute each block in each zone across ranks.

        Examples
        --------
        Disable distributing blocks.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cgns_multi(load=False)
        >>> reader = pv.CGNSReader(filename)
        >>> reader.distribute_blocks = False
        >>> reader.distribute_blocks
        False

        """
        return bool(self._reader.GetDistributeBlocks())

    @distribute_blocks.setter
    def distribute_blocks(self, value: bool) -> None:
        self._reader.SetDistributeBlocks(value)

    def base_array_status(self, name: str) -> bool:
        """Get status of base array with name.

        Parameters
        ----------
        name : str
            Base array name.

        Returns
        -------
        bool
            Whether reading the base array is enabled.

        """
        return bool(self.reader.GetBaseArrayStatus(name))

    @property
    def base_array_names(self) -> list[str]:
        """Return the list of all base array names."""
        return [self.reader.GetBaseArrayName(i) for i in range(self.number_base_arrays)]

    @property
    def number_base_arrays(self) -> int:
        """Return the number of base arrays."""
        return self.reader.GetNumberOfBaseArrays()

    def enable_all_bases(self) -> None:
        """Enable reading all bases.

        By default only base 0 is read.

        Examples
        --------
        Read all bases.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cgns_multi(load=False)
        >>> reader = pv.CGNSReader(filename)
        >>> reader.enable_all_bases()

        """
        self._reader.EnableAllBases()

    def disable_all_bases(self) -> None:
        """Disable reading all bases.

        By default only base 0 is read.

        Examples
        --------
        Disable reading all bases.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cgns_multi(load=False)
        >>> reader = pv.CGNSReader(filename)
        >>> reader.disable_all_bases()

        """
        self._reader.DisableAllBases()

    def family_array_status(self, name: str) -> bool:
        """Get status of family array with name.

        Parameters
        ----------
        name : str
            Family array name.

        Returns
        -------
        bool
            Whether reading the family array is enabled.

        """
        return bool(self.reader.GetFamilyArrayStatus(name))

    @property
    def family_array_names(self) -> list[str]:
        """Return the list of all family array names."""
        return [self.reader.GetFamilyArrayName(i) for i in range(self.number_family_arrays)]

    @property
    def number_family_arrays(self) -> int:
        """Return the number of family arrays."""
        return self.reader.GetNumberOfFamilyArrays()

    def enable_all_families(self) -> None:
        """Enable reading all families.

        By default only family 0 is read.

        Examples
        --------
        Read all bases.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cgns_multi(load=False)
        >>> reader = pv.CGNSReader(filename)
        >>> reader.enable_all_families()

        """
        self._reader.EnableAllFamilies()

    def disable_all_families(self) -> None:
        """Disable reading all families.

        Examples
        --------
        Disable reading all bases.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cgns_multi(load=False)
        >>> reader = pv.CGNSReader(filename)
        >>> reader.disable_all_families()

        """
        self._reader.DisableAllFamilies()

    @property
    def unsteady_pattern(self) -> bool:
        """Return or set using an unsteady pattern.

        When set to ``True`` (default is ``False``), the reader will try to
        determine FlowSolution_t nodes to read with a pattern
        matching This can be useful for unsteady solutions when
        FlowSolutionPointers are not reliable.

        Returns
        -------
        bool
            Whether an unsteady pattern is used.

        Examples
        --------
        Set reading the unsteady pattern to ``True``.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cgns_multi(load=False)
        >>> reader = pv.CGNSReader(filename)
        >>> reader.unsteady_pattern = True
        >>> reader.unsteady_pattern
        True

        """
        return self._reader.GetUseUnsteadyPattern()

    @unsteady_pattern.setter
    def unsteady_pattern(self, enabled: bool) -> None:
        self._reader.SetUseUnsteadyPattern(bool(enabled))

    @property
    def vector_3d(self) -> bool:
        """Return or set adding an empty dimension to vectors in case of 2D solutions.

        Returns
        -------
        bool
            Whether an empty dimension is added to vectors.

        Examples
        --------
        Set adding an empty physical dimension to vectors to ``True``.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cgns_multi(load=False)
        >>> reader = pv.CGNSReader(filename)
        >>> reader.vector_3d = True
        >>> reader.vector_3d
        True

        """
        return self._reader.GetUse3DVector()

    @vector_3d.setter
    def vector_3d(self, enabled: bool) -> None:
        self._reader.SetUse3DVector(bool(enabled))

    @property
    def load_boundary_patch(self) -> bool:
        """Return or set loading boundary patches.

        Returns
        -------
        bool
            Whether boundary patches are loaded.

        Notes
        -----
        VTK default is ``False``, but PyVista uses ``True``.

        Examples
        --------
        Enable loading boundary patches .

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_cgns_multi(load=False)
        >>> reader = pv.CGNSReader(filename)
        >>> reader.load_boundary_patch = True
        >>> reader.load_boundary_patch
        True

        """
        return self._reader.GetLoadBndPatch()

    @load_boundary_patch.setter
    def load_boundary_patch(self, enabled: bool) -> None:
        self._reader.SetLoadBndPatch(bool(enabled))


class BinaryMarchingCubesReader(BaseReader['PolyData', '_vtk.vtkMCubesReader']):
    """Reader for the Binary Marching Cubes format (``.tri``).

    Wraps :vtk:`vtkMCubesReader`.

    Examples
    --------
    .. pyvista-plot::
        :force_static:

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> from pathlib import Path
        >>> filename = examples.download_pine_roots(load=False)
        >>> Path(filename).name
        'pine_root.tri'
        >>> reader = pv.get_reader(filename)
        >>> mesh = reader.read()
        >>> mesh.plot(color='brown')

    """

    _format = _formats.BINARY_MARCHING_CUBES


@dataclass(order=True)
class PVDDataSet(_NoNewAttrMixin):
    """Class for storing dataset info from PVD file."""

    time: float
    part: int
    path: str
    group: str


class _PVDReader(BaseVTKReader):
    """Simulate a VTK reader for PVD files."""

    def __init__(self) -> None:
        super().__init__()
        self._directory: str | None = None
        self._datasets: list[PVDDataSet] | None = None
        self._active_datasets: list[PVDDataSet] | None = None
        self._time_values: list[float] | None = None

    def SetFileName(self, filename: str | Path) -> None:
        """Set filename and update reader.

        Parameters
        ----------
        filename : str
            Path of the PVD file.

        """
        self._filename = str(filename)
        self._directory = str(Path(filename).parent)

    def UpdateInformation(self) -> None:
        """Parse PVD file."""
        if self._filename is None:
            msg = 'Filename must be set'
            raise ValueError(msg)
        tree = ET.parse(self._filename)
        root = tree.getroot()
        dataset_elements = root[0].findall('DataSet')
        datasets: list[PVDDataSet] = []
        for element in dataset_elements:
            element_attrib = element.attrib
            datasets.append(
                PVDDataSet(
                    float(element_attrib.get('timestep', 0)),
                    int(element_attrib.get('part', 0)),
                    element_attrib['file'],
                    element_attrib.get('group'),  # type: ignore[arg-type, ty:invalid-argument-type]
                ),
            )

        self._datasets = sorted(datasets)
        self._time_values = sorted({dataset.time for dataset in self._datasets})
        self._time_mapping: dict[float, list[PVDDataSet]] = {
            time: [] for time in self._time_values
        }
        for dataset in self._datasets:
            self._time_mapping[dataset.time].append(dataset)
        self._SetActiveTime(self._time_values[0])

    def Update(self) -> None:
        """Read data and store it."""
        self._data_object = pv.MultiBlock([reader.read() for reader in self._active_readers])

    def _SetActiveTime(self, time_value: float) -> None:
        """Set active time.

        Parameters
        ----------
        time_value : float
            Time value to set as active.

        """
        self._active_datasets = self._time_mapping[time_value]
        self._active_readers = [
            get_reader(Path(self._directory) / dataset.path)  # type: ignore[arg-type, ty:invalid-argument-type]
            for dataset in self._active_datasets
        ]


class PVDReader(BaseReader['MultiBlock'], TimeReader):
    """Reader for the ParaView Data format (``.pvd``).

    Reading a time point returns a :class:`pyvista.MultiBlock`, even when
    it contains only one dataset. This differs from ParaView, which returns
    the dataset directly for PVD files with one dataset per time point.
    Index the returned blocks to access an individual dataset. Selecting
    the first block does not combine multiple blocks.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_wavy(load=False)
    >>> Path(filename).name
    'wavy.pvd'
    >>> reader = pv.get_reader(filename)
    >>> reader.time_values
    [0.0, 1.0, 2.0, 3.0, ... 12.0, 13.0, 14.0]
    >>> reader.set_active_time_point(5)
    >>> reader.active_time_value
    5.0
    >>> blocks = reader.read()
    >>> blocks.n_blocks
    1
    >>> mesh = blocks[0]
    >>> isinstance(mesh, pv.StructuredGrid)
    True
    >>> mesh.plot(scalars='z')

    """

    _class_reader = _PVDReader
    _format = _formats.PARAVIEW_DATA

    @property
    def active_readers(self) -> list[BaseReader[Any]]:
        """Return the active readers."""
        return self.reader._active_readers

    @property
    def datasets(self) -> list[PVDDataSet]:
        """Return all datasets."""
        return self.reader._datasets

    @property
    def active_datasets(self) -> list[PVDDataSet]:
        """Return all active datasets."""
        return self.reader._active_datasets

    @property
    def time_values(self) -> list[float]:
        """All time or iteration values."""
        return self.reader._time_values

    @property
    def number_time_points(self) -> int:
        """Return number of time points or iterations available to read."""
        return len(self.reader._time_values)

    def time_point_value(self, time_point: int) -> float:
        """Value of time point or iteration by index.

        Parameters
        ----------
        time_point : int
            Time point index.

        Returns
        -------
        float
            Value of the time point or iteration.

        """
        return self.reader._time_values[time_point]

    @property
    def active_time_value(self) -> float:
        """Active time or iteration value."""
        # all active datasets have the same time
        return self.reader._active_datasets[0].time

    def set_active_time_value(self, time_value: float) -> None:
        """Set active time or iteration value.

        Parameters
        ----------
        time_value : float
            Time or iteration value to set as active.

        """
        self.reader._SetActiveTime(time_value)

    def set_active_time_point(self, time_point: int) -> None:
        """Set active time or iteration by index.

        Parameters
        ----------
        time_point : int
            Time or iteration point index for setting active time.

        """
        self.set_active_time_value(self.time_values[time_point])


class Nek5000Reader(
    BaseReader['UnstructuredGrid', '_vtk.vtkNek5000Reader'], PointCellDataSelection, TimeReader
):
    """Reader for the Nek5000 format (``.nek5000``).

    Reads files produced by Nek5000 and NekRS. Wraps :vtk:`vtkNek5000Reader`.

    .. versionadded:: 0.45.0

    .. note::
        This reader requires VTK version >=9.3.0.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> filename = examples.download_nek5000(load=False)
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot(scalars='Velocity', cpos='xy')

    """

    _format = _formats.NEK5000

    def _set_defaults_post(self) -> None:
        self.set_active_time_point(0)

    def enable_merge_points(self) -> None:
        """Enable merging coincident GLL points from different spectral elements on read."""
        self.reader.CleanGridOn()

    def disable_merge_points(self) -> None:
        """Disable merging coincident GLL points from different spectral elements on read."""
        self.reader.CleanGridOff()

    def enable_spectral_element_ids(self) -> None:
        """Enable spectral element IDs to be shown as cell data."""
        self.reader.SpectralElementIdsOn()

    def disable_spectral_element_ids(self) -> None:
        """Disable spectral element IDs to be shown as cell data."""
        self.reader.SpectralElementIdsOff()

    @property
    def number_time_points(self) -> int:
        """Return number of time points or iterations available to read."""
        return self.reader.GetNumberOfTimeSteps()

    @property
    def time_values(self) -> list[float]:
        """All time or iteration values."""
        vtkStreaming = _vtk.vtkStreamingDemandDrivenPipeline()
        key = vtkStreaming.TIME_STEPS()
        vtkinfo = self.reader.GetOutputInformation(0)
        return [vtkinfo.Get(key, i) for i in range(self.number_time_points)]

    def time_point_value(self, time_point: int) -> float:
        """Value of time point or iteration by index.

        Parameters
        ----------
        time_point : int
            Time point index.

        Returns
        -------
        float
            Value of the time point or iteration.

        """
        return self.time_values[time_point]

    @property
    def active_time_value(self) -> float:
        """Active time or iteration value."""
        vtkStreaming = _vtk.vtkStreamingDemandDrivenPipeline()
        key = vtkStreaming.UPDATE_TIME_STEP()
        vtkinfo = self.reader.GetOutputInformation(0)
        return vtkinfo.Get(key)

    @property
    def active_time_point(self) -> int:
        """Active time point."""
        return self.time_values.index(self.active_time_value)

    def set_active_time_value(self, time_value: float) -> None:
        """Set active time or iteration value.

        Parameters
        ----------
        time_value : float
            Time or iteration value to set as active.

        """
        vtkStreaming = _vtk.vtkStreamingDemandDrivenPipeline()
        key = vtkStreaming.UPDATE_TIME_STEP()
        vtkinfo = self.reader.GetOutputInformation(0)
        vtkinfo.Set(key, time_value)

    def set_active_time_point(self, time_point: int) -> None:
        """Set active time or iteration by index.

        Parameters
        ----------
        time_point : int
            Time or iteration point index for setting active time.

        """
        if time_point < 0 or time_point >= self.number_time_points:
            msg = f'Time point ({time_point}) out of range [0, {self.number_time_points - 1}]'
            raise ValueError(msg)

        self.set_active_time_value(self.time_values[time_point])

    _cell_attr_err_msg = 'Nek5000 data does not contain cell arrays, this method cannot be used'

    @property
    def number_cell_arrays(self) -> Never:
        """Raise Nek5000 data does not contain cell arrays.

        Raises
        ------
        AttributeError
            Nek5000 data does not contain cell arrays.

        """
        raise AttributeError(self._cell_attr_err_msg)

    @property
    def cell_array_names(self) -> Never:
        """Raise Nek5000 data does not contain cell arrays.

        Raises
        ------
        AttributeError
            Nek5000 data does not contain cell arrays.

        """
        raise AttributeError(self._cell_attr_err_msg)

    def enable_cell_array(self, name: str) -> None:  # noqa: ARG002
        """Raise Nek5000 data does not contain cell arrays.

        Parameters
        ----------
        name : str
            Cell array name.

        Raises
        ------
        AttributeError
            Nek5000 data does not contain cell arrays.

        """
        raise AttributeError(self._cell_attr_err_msg)

    def disable_cell_array(self, name: str) -> None:  # noqa: ARG002
        """Raise Nek5000 data does not contain cell arrays.

        Parameters
        ----------
        name : str
            Cell array name.

        Raises
        ------
        AttributeError
            Nek5000 data does not contain cell arrays.

        """
        raise AttributeError(self._cell_attr_err_msg)

    def cell_array_status(self, name: str) -> Never:  # noqa: ARG002
        """Raise Nek5000 data does not contain cell arrays.

        Parameters
        ----------
        name : str
            Cell array name.

        Raises
        ------
        AttributeError
            Nek5000 data does not contain cell arrays.

        """
        raise AttributeError(self._cell_attr_err_msg)

    def enable_all_cell_arrays(self) -> None:
        """Raise Nek5000 data does not contain cell arrays.

        Raises
        ------
        AttributeError
            Nek5000 data does not contain cell arrays.

        """
        raise AttributeError(self._cell_attr_err_msg)

    def disable_all_cell_arrays(self) -> None:
        """Raise Nek5000 data does not contain cell arrays.

        Raises
        ------
        AttributeError
            Nek5000 data does not contain cell arrays.

        """
        raise AttributeError(self._cell_attr_err_msg)


class DICOMReader(BaseReader['ImageData', '_vtk.vtkDICOMImageReader']):  # numpydoc ignore=PR02
    """Reader for the DICOM format (``.dcm``, ``.img``).

    Wraps :vtk:`vtkDICOMImageReader`.

    This reader reads a single file or a directory containing several ``.dcm``
    files (DICOM stack).

    Parameters
    ----------
    path : str
        Path to the single DICOM (``.dcm``) file to be opened or the directory
        containing a stack of DICOM files.

    Examples
    --------
    .. pyvista-plot::
        :force_static:

        Read a DICOM stack.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> path = examples.download_dicom_stack(load=False)
        >>> reader = pv.DICOMReader(path)
        >>> dataset = reader.read()
        >>> dataset.plot(volume=True, zoom=3, show_scalar_bar=False)

        .. note::

            The example dataset is the CPTAC-SAR collection from The Cancer
            Imaging Archive, distributed under CC BY 3.0 and subject to the
            TCIA Data Usage Policy. See
            :func:`~pyvista.examples.downloads.download_dicom_stack` for the
            required attribution and usage terms.

    """

    _format = _formats.DICOM


class BMPReader(BaseReader['ImageData', '_vtk.vtkBMPReader']):
    """Reader for the BMP Image format (``.bmp``).

    Wraps :vtk:`vtkBMPReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_masonry_texture(load=False)
    >>> Path(filename).name
    'masonry.bmp'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _format = _formats.BMP


class DEMReader(BaseReader['ImageData', '_vtk.vtkDEMReader']):
    """Reader for the Digital Elevation Model format (``.dem``).

    Wraps :vtk:`vtkDEMReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_st_helens(load=False)
    >>> Path(filename).name
    'SainteHelens.dem'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _format = _formats.DEM


class JPEGReader(BaseReader['ImageData', '_vtk.vtkJPEGReader']):
    """Reader for the JPEG Image format (``.jpeg``, ``.jpg``).

    Wraps :vtk:`vtkJPEGReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_bird(load=False)
    >>> Path(filename).name
    'Pileated.jpg'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _format = _formats.JPEG


class MetaImageReader(BaseReader['ImageData', '_vtk.vtkMetaImageReader']):
    """Reader for the MetaImage format (``.mha``, ``.mhd``).

    Wraps :vtk:`vtkMetaImageReader`.

    Examples
    --------
    .. pyvista-plot::
        :force_static:

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> from pathlib import Path
        >>> filename = examples.download_chest(load=False)
        >>> Path(filename).name
        'ChestCT-SHORT.mha'
        >>> reader = pv.get_reader(filename)
        >>> mesh = reader.read()
        >>> mesh.plot()

    """

    _format = _formats.META_IMAGE


class NIFTIReader(BaseReader['ImageData', '_vtk.vtkNIFTIImageReader']):
    """Reader for the NIfTI format (``.nii``, ``.nii.gz``).

    Wraps :vtk:`vtkNIFTIImageReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_brain_atlas_with_sides(load=False)
    >>> Path(filename).name
    'avg152T1_RL_nifti.nii.gz'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _format = _formats.NIFTI


class NRRDReader(BaseReader['ImageData', '_vtk.vtkNrrdReader']):
    """Reader for the NRRD format (``.nhdr``, ``.nrrd``).

    Wraps :vtk:`vtkNrrdReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_beach(load=False)
    >>> Path(filename).name
    'beach.nrrd'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _format = _formats.NRRD


class PNGReader(BaseReader['ImageData', '_vtk.vtkPNGReader']):
    """Reader for the PNG Image format (``.png``).

    Wraps :vtk:`vtkPNGReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_vtk_logo(load=False)
    >>> Path(filename).name
    'vtk.png'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _format = _formats.PNG


class PNMReader(BaseReader['ImageData', '_vtk.vtkPNMReader']):
    """Reader for the PNM Image format (``.pnm``).

    Wraps :vtk:`vtkPNMReader`.

    Examples
    --------
    .. pyvista-plot::
        :force_static:

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> from pathlib import Path
        >>> filename = examples.download_gourds_pnm(load=False)
        >>> Path(filename).name
        'Gourds.pnm'
        >>> reader = pv.get_reader(filename)
        >>> mesh = reader.read()
        >>> mesh.plot()

    """

    _format = _formats.PNM


class SLCReader(BaseReader['ImageData', '_vtk.vtkSLCReader']):
    """Reader for the SLC Volume format (``.slc``).

    Wraps :vtk:`vtkSLCReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_knee_full(load=False)
    >>> Path(filename).name
    'vw_knee.slc'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _format = _formats.SLC


class TIFFReader(BaseReader['ImageData', '_vtk.vtkTIFFReader']):
    """Reader for the TIFF Image format (``.tif``, ``.tiff``).

    Wraps :vtk:`vtkTIFFReader`.

    Examples
    --------
    .. pyvista-plot::
        :force_static:

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> from pathlib import Path
        >>> filename = examples.download_crater_imagery(load=False)
        >>> Path(filename).name
        'BJ34_GeoTifv1-04_crater_clip.tif'
        >>> reader = pv.get_reader(filename)
        >>> mesh = reader.read()
        >>> mesh.plot()

    """

    _format = _formats.TIFF

    def _set_defaults_post(self) -> None:
        """Set defaults on reader post setting file, if needed."""
        # Fix bug with default TIFF orientation https://gitlab.kitware.com/vtk/vtk/-/issues/19587
        ORIENTATION_BOTLEFT = 4
        self.reader.SetOrientationType(ORIENTATION_BOTLEFT)


class HDRReader(BaseReader['ImageData', '_vtk.vtkHDRReader']):
    """Reader for the Radiance HDR format (``.hdr``).

    Wraps :vtk:`vtkHDRReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_parched_canal_4k(load=False)
    >>> Path(filename).name
    'parched_canal_4k.hdr'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh
    ImageData (...)
      N Cells:      8382465
      N Points:     8388608
      X Bounds:     0.000e+00, 4.095e+03
      Y Bounds:     0.000e+00, 2.047e+03
      Z Bounds:     0.000e+00, 0.000e+00
      Dimensions:   4096, 2048, 1
      Spacing:      1.000e+00, 1.000e+00, 1.000e+00
      N Arrays:     1

    """

    _format = _formats.RADIANCE_HDR


class PTSReader(BaseReader['PolyData', '_vtk.vtkPTSReader']):
    """Reader for the PTS Point Cloud format (``.pts``).

    Wraps :vtk:`vtkPTSReader`.

    """

    _format = _formats.PTS


class AVSucdReader(BaseReader['UnstructuredGrid', '_vtk.vtkAVSucdReader']):
    """Reader for the AVS UCD format (``.inp``).

    Wraps :vtk:`vtkAVSucdReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_cells_nd(load=False)
    >>> Path(filename).name
    'cellsnd.ascii.inp'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot(cpos='xy')

    """

    _format = _formats.AVS_UCD


class HDFReader(
    BaseReader[
        'ImageData | RectilinearGrid | StructuredGrid | PolyData | UnstructuredGrid | MultiBlock | PartitionedDataSet',  # noqa: E501
        '_vtk.vtkHDFReader',
    ],
    PointCellDataSelection,
    TimeReader,
):
    """Reader for the VTKHDF format (``.hdf``, ``.vtkhdf``).

    Wraps :vtk:`vtkHDFReader`.

    Temporal files expose their physical time values through :attr:`time_values`.
    Select a frame with :meth:`set_active_time_point` or :meth:`set_active_time_value`
    before calling :meth:`read`. Selection reads no mesh data. Static files have
    no time points and can be read normally. VTK may treat a file with a single
    time step as static, in which case it exposes no time points.

    Disabled point and cell arrays are not read from disk, which reduces the cost
    of each frame when only some arrays are needed.

    Successive frames may share geometry buffers with each other, so copy a
    frame before modifying its points or cells.

    .. versionadded:: 0.50
        Support for the :class:`TimeReader` interface and point and cell array
        selection.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_can_crushed_hdf(load=False)
    >>> Path(filename).name
    'can-vtu.hdf'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    Read only one point array.

    >>> reader.point_array_names
    ['ACCL', 'DISPL', 'GlobalNodeId', 'PedigreeNodeId', 'VEL']
    >>> reader.disable_all_point_arrays()
    >>> reader.enable_point_array('VEL')
    >>> mesh = reader.read()
    >>> mesh.point_data.keys()
    ['VEL']

    """

    _format = _formats.VTKHDF

    def _update_information(self) -> None:
        """Reset the time selection when opening a file."""
        self.reader.SetStep(0)
        self.reader.GetOutputInformation(0).Remove(
            _vtk.vtkStreamingDemandDrivenPipeline.UPDATE_TIME_STEP()
        )
        super()._update_information()
        output = self.reader.GetOutputDataObject(0)
        if pv.vtk_version_info >= (9, 6) and isinstance(output, _vtk.vtkCompositeDataSet):
            # The first read after the first information request misreads temporal
            # blocks, so request the information again before that read.
            self.reader.Modified()
        if (9, 7) <= pv.vtk_version_info < (9, 7, 2) and isinstance(  # pragma: no cover
            output, (_vtk.vtkImageData, _vtk.vtkCompositeDataSet)
        ):
            # Composite outputs may contain images whose blocks are not loaded yet.
            # The cache can return a previously read ImageData time step. Fixed in
            # https://gitlab.kitware.com/vtk/vtk/-/merge_requests/13773
            self._disable_cache()

    def _disable_cache(self) -> None:  # pragma: no cover
        """Disable VTK's geometry cache while suppressing its deprecation warning."""
        # SetUseCache is deprecated in VTK 9.7, where the cache is on by default
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=DeprecationWarning)
            self.reader.SetUseCache(False)

    def _enable_array(self, association: Literal['Point', 'Cell'], name: str) -> None:
        """Enable an array and invalidate affected VTK caches after reading."""
        if association == 'Point':
            selection = self.reader.GetPointDataArraySelection()
        else:
            selection = self.reader.GetCellDataArraySelection()
        if selection.ArrayIsEnabled(name):
            return
        selection.EnableArray(name)
        output = self.reader.GetOutputDataObject(0)
        if _HDF_CACHE_DROPS_REENABLED_ARRAYS and output.GetUpdateTime() > 0:  # pragma: no cover
            # Fixed in https://gitlab.kitware.com/vtk/vtk/-/merge_requests/13790
            # Backported in https://gitlab.kitware.com/vtk/vtk/-/merge_requests/13884
            self._disable_cache()

    def enable_point_array(self, name: str) -> None:
        """Enable point array with name.

        Parameters
        ----------
        name : str
            Point array name.

        """
        self._enable_array('Point', name)

    def disable_point_array(self, name: str) -> None:
        """Disable point array with name.

        Parameters
        ----------
        name : str
            Point array name.

        """
        self.reader.GetPointDataArraySelection().DisableArray(name)

    def point_array_status(self, name: str) -> bool:
        """Get status of point array with name.

        Parameters
        ----------
        name : str
            Point array name.

        Returns
        -------
        bool
            Whether reading the point array is enabled.

        """
        return bool(self.reader.GetPointDataArraySelection().ArrayIsEnabled(name))

    def enable_cell_array(self, name: str) -> None:
        """Enable cell array with name.

        Parameters
        ----------
        name : str
            Cell array name.

        """
        self._enable_array('Cell', name)

    def disable_cell_array(self, name: str) -> None:
        """Disable cell array with name.

        Parameters
        ----------
        name : str
            Cell array name.

        """
        self.reader.GetCellDataArraySelection().DisableArray(name)

    def cell_array_status(self, name: str) -> bool:
        """Get status of cell array with name.

        Parameters
        ----------
        name : str
            Cell array name.

        Returns
        -------
        bool
            Whether reading the cell array is enabled.

        """
        return bool(self.reader.GetCellDataArraySelection().ArrayIsEnabled(name))

    @property
    def time_values(self) -> list[float]:
        """Physical time values, or an empty list for a static file."""
        info = self.reader.GetOutputInformation(0)
        values = info.Get(_vtk.vtkStreamingDemandDrivenPipeline.TIME_STEPS())
        return [] if values is None else list(values)

    @property
    def number_time_points(self) -> int:
        """Return the number of available time points."""
        return len(self.time_values)

    def time_point_value(self, time_point: int) -> float:
        """Return the physical time at an index.

        Parameters
        ----------
        time_point : int
            Zero-based time point index.

        Returns
        -------
        float
            Physical time value.

        """
        if time_point < 0 or time_point >= self.number_time_points:
            msg = f'Time point ({time_point}) out of range [0, {self.number_time_points - 1}]'
            raise ValueError(msg)
        return self.time_values[time_point]

    @property
    def active_time_value(self) -> float:
        """Return the selected physical time, raising ValueError for a static file."""
        if not self.number_time_points:
            msg = 'No time points available in this file.'
            raise ValueError(msg)
        return self.time_point_value(self.reader.GetStep())

    def set_active_time_point(self, time_point: int) -> None:
        """Select a time point without reading mesh data.

        Parameters
        ----------
        time_point : int
            Zero-based time point index.

        """
        time_value = self.time_point_value(time_point)
        self.reader.SetStep(time_point)
        # A pipeline time request takes precedence over SetStep in vtkHDFReader.
        self.reader.GetOutputInformation(0).Set(
            _vtk.vtkStreamingDemandDrivenPipeline.UPDATE_TIME_STEP(), time_value
        )

    def set_active_time_value(self, time_value: float) -> None:
        """Select a physical time without reading mesh data.

        Parameters
        ----------
        time_value : float
            One of the values in :attr:`time_values`.

        """
        if time_value not in self.time_values:
            msg = f'Not a valid time {time_value} from available time values: {self.time_values}'
            raise ValueError(msg)
        self.set_active_time_point(self.time_values.index(time_value))


class GLTFReader(BaseReader['MultiBlock[_GLTFBlock]', '_vtk.vtkGLTFReader']):
    """Reader for the glTF 2.0 format (``.glb``, ``.gltf``).

    Wraps :vtk:`vtkGLTFReader`.

    .. note::
        This reads the file's mesh geometry only. Any plot-specific
        items such as colors or material properties are not read.

    See Also
    --------
    pyvista.Plotter.import_gltf
        Import a glTF file into a plotter.

    """

    _format = _formats.GLTF


class FluentReader(BaseReader['MultiBlock[UnstructuredGrid | None]', '_vtk.vtkFLUENTReader']):
    """Reader for the Fluent Case format (``.cas``).

    Wraps :vtk:`vtkFLUENTReader`.

    """

    _format = _formats.FLUENT


class MFIXReader(BaseReader['UnstructuredGrid', '_vtk.vtkMFIXReader']):
    """Reader for the MFIX format (``.res``).

    Wraps :vtk:`vtkMFIXReader`.

    """

    _format = _formats.MFIX


class SegYReader(BaseReader['StructuredGrid | ImageData', '_vtk.vtkSegYReader']):
    """Reader for the SEG-Y format (``.segy``, ``.sgy``).

    Wraps :vtk:`vtkSegYReader`.

    """

    _format = _formats.SEGY


class _GRDECLReader(BaseVTKReader):
    """Simulate a VTK reader for GRDECL files."""

    def UpdateInformation(self) -> None:
        """Update information from file."""

    def Update(self) -> None:
        """Read the GRDECL file and store internally to ``_data_object``."""
        self._data_object = _read_grdecl(
            cast('str | Path', self._filename),
            elevation=self._elevation,
            other_keywords=self._other_keywords,
        )

    def __init__(self) -> None:
        super().__init__()
        self._elevation: bool = True
        self._other_keywords: Sequence[str] | None = None

    @property
    def elevation(self) -> bool:
        """Convert depths to elevations and flip grid along Z axis."""
        return self._elevation

    @elevation.setter
    def elevation(self, value: bool) -> None:
        self._elevation = value

    @property
    def other_keywords(self) -> Sequence[str] | None:
        """Additional keywords to read."""
        return self._other_keywords

    @other_keywords.setter
    def other_keywords(self, value: Sequence[str] | None) -> None:
        self._other_keywords = value


class GRDECLReader(BaseReader['ExplicitStructuredGrid']):  # numpydoc ignore=PR02
    """Reader for the Eclipse GRDECL format (``.grdecl``).

    Uses :func:`~pyvista.read_grdecl` internally.

    .. versionadded:: 0.49

    Parameters
    ----------
    path : str | Path
        Path to the GRDECL file.

    Examples
    --------
    >>> import pyvista as pv
    >>> reader = pv.get_reader('file.GRDECL')  # doctest:+SKIP
    >>> reader.elevation = False  # doctest:+SKIP
    >>> mesh = reader.read()  # doctest:+SKIP

    """

    _class_reader = _GRDECLReader
    _format = _formats.ECLIPSE_GRDECL

    @property
    def elevation(self) -> bool:
        """Convert depths to elevations and flip grid along Z axis."""
        return self._reader.elevation

    @elevation.setter
    def elevation(self, value: bool) -> None:
        self._reader.elevation = value

    @property
    def other_keywords(self) -> Sequence[str] | None:
        """Additional keywords to read."""
        return self._reader.other_keywords

    @other_keywords.setter
    def other_keywords(self, value: Sequence[str] | None) -> None:
        self._reader.other_keywords = value


class _GIFReader(BaseVTKReader):
    """Simulate a VTK reader for GIF files."""

    def __init__(self) -> None:
        super().__init__()
        self._n_frames = 0
        self._current_frame = 0

    def UpdateInformation(self) -> None:
        """Update Information from file."""

    def GetProgress(self) -> float:
        """Return the fraction of frames read so far."""
        return self._current_frame / self._n_frames

    def Update(self) -> None:
        """Read the GIF and store internally to ``_data_object``."""
        from PIL import Image  # noqa: PLC0415
        from PIL import ImageSequence  # noqa: PLC0415
        from PIL import __version__ as pillow_version  # noqa: PLC0415

        PILLOW_VERSION_INFO = VersionInfo(
            major=int(pillow_version.split('.')[0]),
            minor=int(pillow_version.split('.')[1]),
            micro=int(pillow_version.split('.')[2]),
        )

        img = Image.open(cast('str | Path', self._filename))
        self._data_object = pv.ImageData(dimensions=(img.size[0], img.size[1], 1))

        # load each frame to the grid (RGB since gifs do not support transparency
        self._n_frames = img.n_frames  # type: ignore[attr-defined, ty:missing-attribute]
        pillow_get_data = (
            Image.Image.get_flattened_data
            if PILLOW_VERSION_INFO >= (12, 1)
            else Image.Image.getdata
        )
        for i, frame in enumerate(ImageSequence.Iterator(img)):
            self._current_frame = i
            data = np.array(pillow_get_data(frame.convert('RGB')), dtype=np.uint8)
            self._data_object.point_data.set_array(data, f'frame{i}')
            self.UpdateObservers(6)

        if 'frame0' in self._data_object.point_data:
            self._data_object.point_data.active_scalars_name = 'frame0'

        img.close()


class GIFReader(BaseReader['ImageData']):  # numpydoc ignore=PR02
    """Reader for the GIF Image format (``.gif``).

    Parameters
    ----------
    path : str
        Path of the GIF to read.

    Examples
    --------
    .. pyvista-plot::
        :force_static:

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> from pathlib import Path
        >>> filename = examples.download_gif_simple(load=False)
        >>> Path(filename).name
        'sample.gif'
        >>> reader = pv.get_reader(filename)
        >>> mesh = reader.read()
        >>> mesh.plot(rgba=True, zoom='tight', border=True, border_width=2)

    """

    _class_reader = _GIFReader
    _format = _formats.GIF


def _read_from_plotter(filename: str | Path, kind: Literal['vrml', '3ds']) -> MultiBlock:
    pl = pv.Plotter(off_screen=True)
    importer = getattr(pl, f'import_{kind}')
    importer(filename)
    meshes = pv.MultiBlock(pl.meshes)
    pl.close()
    return meshes  # type: ignore[ty:invalid-explicit-return]


class _VRMLReader(BaseVTKReader):
    """Simulate a VTK reader for VRML files."""

    def Update(self) -> None:
        """Read the VRML and store internally to ``_data_object``."""
        self._data_object = _read_from_plotter(cast('str | Path', self._filename), 'vrml')

    def UpdateInformation(self) -> None:
        """Update Information from file."""


class VRMLReader(BaseReader['MultiBlock[PolyData]']):  # numpydoc ignore=PR02
    """Reader for the VRML 2.0 format (``.vrml``, ``.wrl``).

    .. note::
        This reads the file's mesh geometry only. Any plot-specific
        items such as colors or material properties are not read.

    .. versionadded:: 0.49

    Parameters
    ----------
    path : str
        Path of the VRML to read.

    See Also
    --------
    pyvista.Plotter.import_vrml
        Import a VTML file into a plotter.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_grasshopper(load=False)
    >>> Path(filename).name
    'grasshop.wrl'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _class_reader = _VRMLReader
    _format = _formats.VRML


class _ThreeDSReader(BaseVTKReader):
    """Simulate a VTK reader for 3DS files."""

    def Update(self) -> None:
        """Read the 3DS and store internally to ``_data_object``."""
        self._data_object = _read_from_plotter(cast('str | Path', self._filename), '3ds')

    def UpdateInformation(self) -> None:
        """Update Information from file."""


class ThreeDSReader(BaseReader['MultiBlock[PolyData]']):  # numpydoc ignore=PR02
    """Reader for the 3D Studio format (``.3ds``).

    .. note::
        This reads the file's mesh geometry only. Any plot-specific
        items such as colors or material properties are not read.

    .. versionadded:: 0.49

    Parameters
    ----------
    path : str
        Path of the 3DS to read.

    See Also
    --------
    pyvista.Plotter.import_3ds
        Import a 3DS file into a plotter.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_flamingo(load=False)
    >>> Path(filename).name
    'iflamigm.3ds'
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _class_reader = _ThreeDSReader
    _format = _formats.THREE_DS


class XdmfReader(
    BaseReader[
        'MultiBlock | UnstructuredGrid | StructuredGrid | RectilinearGrid | ImageData',
        '_vtk.vtkXdmfReader',
    ],
    PointCellDataSelection,
    TimeReader,
):  # numpydoc ignore=PR02
    """Reader for the XDMF format (``.xdmf``).

    Wraps :vtk:`vtkXdmfReader`.

    Parameters
    ----------
    path : str
        Path of the XDMF file to read.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_meshio_xdmf(load=False)
    >>> reader = pv.get_reader(filename)
    >>> Path(filename).name
    'out.xdmf'
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _format = _formats.XDMF

    @property
    def number_grids(self) -> int:
        """Return the number of grids that can be read by the reader.

        Returns
        -------
        int
            The number of grids to be read.

        """
        return self.reader.GetNumberOfGrids()

    def set_active_time_value(self, time_value: float) -> None:
        """Set active time or iteration value.

        Parameters
        ----------
        time_value : float
            Time or iteration value to set as active.

        """
        if time_value not in self.time_values:
            msg = f'Not a valid time {time_value} from available time values: {self.time_values}'
            raise ValueError(msg)
        self._active_time_value = time_value
        self.reader.UpdateTimeStep(time_value)

    @property
    def number_time_points(self) -> int:
        """Return number of time points or iterations available to read."""
        return len(self.time_values)

    def time_point_value(self, time_point: int) -> float:
        """Value of time point or iteration by index.

        Parameters
        ----------
        time_point : int
            Time point index.

        Returns
        -------
        float
            Value of the time point or iteration.

        """
        return self.time_values[time_point]

    @property
    def time_values(self) -> list[float]:
        """All time or iteration values."""
        info = self.reader.GetOutputInformation(0)
        return list(info.Get(_vtk.vtkCompositeDataPipeline.TIME_STEPS()))

    @property
    def active_time_value(self) -> float:
        """Active time or iteration value."""
        return self._active_time_value

    def set_active_time_point(self, time_point: int) -> None:
        """Set active time or iteration by index.

        Parameters
        ----------
        time_point : int
            Time or iteration point index for setting active time.

        """
        self.set_active_time_value(self.time_values[time_point])

    def _set_defaults_post(self) -> None:
        self._active_time_value = self.time_values[0]
        self.set_active_time_value(self._active_time_value)


class XMLPartitionedDataSetReader(
    BaseReader['PartitionedDataSet', '_vtk.vtkXMLPartitionedDataSetReader']
):
    """Reader for the VTK PartitionedDataSet format (``.vtpd``).

    Wraps :vtk:`vtkXMLPartitionedDataSetReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> partitions = pv.PartitionedDataSet(
    ...     [
    ...         pv.Wavelet(extent=(0, 10, 0, 10, 0, 5)),
    ...         pv.Wavelet(extent=(0, 10, 0, 10, 5, 10)),
    ...     ]
    ... )
    >>> partitions.save('my_partitions.vtpd')
    >>> _ = pv.read('my_partitions.vtpd')

    """

    _format = _formats.VTK_PARTITIONED_DATASET


class FLUENTCFFReader(
    BaseReader['MultiBlock[UnstructuredGrid | None]', '_vtk.vtkFLUENTCFFReader']
):
    """Reader for the Fluent CFF Case format (``.h5``).

    Wraps :vtk:`vtkFLUENTCFFReader`.

    Examples
    --------
    Read an example Fluent .h5 dataset and plot the temperature.

    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> filename = examples.download_room_cff(load=False)
    >>> reader = pv.get_reader(filename)
    >>> blocks = reader.read()
    >>> mesh = blocks[0]
    >>> mesh.plot(cpos='xy', scalars='SV_T')

    These Fluent result files typically contain several cell result arrays,
    including:

    >>> mesh.cell_data
    pyvista DataSetAttributes
    Association     : CELL
    Active Scalars  : SV_T
    Active Vectors  : None
    Active Texture  : None
    Active Normals  : None
    Contains arrays :
        SV_D                    float64    (4338,)
        SV_DENSITY              float64    (4338,)
        SV_DPM_PARTITION        float64    (4338,)
        SV_H                    float64    (4338,)
        SV_K                    float64    (4338,)
        SV_MU_LAM               float64    (4338,)
        SV_MU_T                 float64    (4338,)
        SV_P                    float64    (4338,)
        SV_T                    float64    (4338,)              SCALARS
        SV_U                    float64    (4338,)
        SV_V                    float64    (4338,)
        SV_BF_V                 float64    (4338, 2)

    For large files, you might want to turn off reading certain arrays to speed
    up performance. If you're only interested in a single array, disable all
    cell arrays and then enable just that one.

    >>> reader = pv.get_reader(filename)
    >>> reader.disable_all_cell_arrays()
    >>> reader.enable_cell_array('SV_D')
    >>> blocks = reader.read()
    >>> mesh = blocks[0]
    >>> mesh.cell_data
    pyvista DataSetAttributes
    Association     : CELL
    Active Scalars  : None
    Active Vectors  : None
    Active Texture  : None
    Active Normals  : None
    Contains arrays :
        SV_D                    float64    (4338,)

    """

    _format = _formats.FLUENT_CFF

    @property
    def cell_arrays(self) -> list[str]:
        """Return a list of available cell arrays from the Fluent file.

        Returns
        -------
        list[str]
            List of the names of each cell array.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_room_cff(load=False)
        >>> reader = pv.get_reader(filename)
        >>> reader.disable_all_cell_arrays()
        >>> blocks = reader.read()
        >>> len(blocks[0].cell_data)
        0

        """
        return [
            self.reader.GetCellArrayName(ii) for ii in range(self.reader.GetNumberOfCellArrays())
        ]

    def _set_cell_array_status(self, cell_array: str, enabled: bool) -> None:
        """Enable or disable reading a cell array."""
        # we need to check if it exists since VTK doesn't do it
        if cell_array not in self.cell_arrays:
            basename = Path(self.path).name
            msg = (
                f'cell_array "{cell_array}" does not exist in {basename}.\n\n'
                f'Available arrays: {self.cell_arrays}'
            )
            raise ValueError(msg)
        self.reader.SetCellArrayStatus(cell_array, enabled)

    def disable_cell_array(self, cell_array: str) -> None:
        """Disable reading a single cell array.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_room_cff(load=False)
        >>> reader = pv.get_reader(filename)
        >>> reader.disable_cell_array('SV_T')

        """
        self._set_cell_array_status(cell_array, False)

    def enable_cell_array(self, cell_array: str) -> None:
        """Enable reading a single cell array.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_room_cff(load=False)
        >>> reader = pv.get_reader(filename)
        >>> reader.disable_all_cell_arrays()
        >>> reader.enable_cell_array('SV_T')
        >>> blocks = reader.read()
        >>> len(blocks[0].cell_data)
        1

        """
        self._set_cell_array_status(cell_array, True)

    def disable_all_cell_arrays(self) -> None:
        """Disable reading all cell arrays.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_room_cff(load=False)
        >>> reader = pv.get_reader(filename)
        >>> reader.disable_all_cell_arrays()
        >>> blocks = reader.read()
        >>> len(blocks[0].cell_data)
        0

        """
        self.reader.DisableAllCellArrays()

    def enable_all_cell_arrays(self) -> None:
        """Enable reading all cell arrays.

        This is the default behavior.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> filename = examples.download_room_cff(load=False)
        >>> reader = pv.get_reader(filename)
        >>> reader.enable_all_cell_arrays()
        >>> blocks = reader.read()
        >>> len(blocks[0].cell_data)
        12

        """
        self.reader.EnableAllCellArrays()

    def __repr__(self) -> str:
        """Return the representation of this Fluent .h5 file."""
        num_arrays = len(self.cell_arrays)
        arrays_repr = '\n    '.join(self.cell_arrays) if num_arrays else 'None'

        return (
            super().__repr__() + '\n'
            f'  Number of Cell Arrays: {num_arrays}\n'
            f'  Cell Arrays:\n    {arrays_repr}'
        )


class GambitReader(BaseReader['UnstructuredGrid', '_vtk.vtkGAMBITReader']):
    """Reader for the GAMBIT Neutral format (``.neu``).

    Wraps :vtk:`vtkGAMBITReader`.

    .. versionadded:: 0.44.0

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> filename = examples.download_prism(load=False)
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _format = _formats.GAMBIT


class GaussianCubeReader(BaseReader['ImageData | PolyData', '_vtk.vtkGaussianCubeReader']):
    """Reader for the Gaussian Cube format (``.cube``).

    Wraps :vtk:`vtkGaussianCubeReader`.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path

    >>> filename = examples.download_m4_total_density(load=False)
    >>> Path(filename).name
    'm4_TotalDensity.cube'

    """

    _format = _formats.GAUSSIAN_CUBE

    def read(
        self,
        *,
        grid: bool = True,
        validate: bool | None = None,
    ) -> ImageData | PolyData:
        """Read the file and return the output.

        Parameters
        ----------
        grid : bool, default: True
            Output as a grid if ``True``, otherwise return the polydata.

        validate : bool, optional
            Forwarded to :func:`pyvista.wrap`. See :meth:`BaseReader.read`.

            .. versionadded:: 0.48

        Returns
        -------
        pyvista.ImageData | pyvista.PolyData
            Mesh read from the file.

        """
        _update_alg(self.reader, progress_bar=self._progress_bar, message=self._progress_msg)
        data = (
            wrap(self.reader.GetGridOutput(), validate=validate)
            if grid
            else wrap(self.reader.GetOutputDataObject(0), validate=validate)
        )
        if data is None:  # pragma: no cover
            msg = 'File reader failed to read and/or produced no output.'  # type: ignore[unreachable]
            raise RuntimeError(msg)
        data._post_file_load_processing()

        # check for any pyvista metadata
        data._restore_metadata()
        return cast('ImageData | PolyData', data)

    @property
    def hb_scale(self) -> float:
        """Get the scaling factor to compute bonds with hydrogen atoms."""
        return self.reader.GetHBScale()

    @hb_scale.setter
    def hb_scale(self, hb_scale: float) -> None:
        """Set the scaling factor to compute bonds with hydrogen atoms.

        Parameters
        ----------
        hb_scale : float
            The scaling factor to compute bonds with hydrogen atoms.

        """
        self.reader.SetHBScale(hb_scale)

    @property
    def b_scale(self) -> float:
        """Get the scaling factor to compute bonds between non-hydrogen atoms."""
        return self.reader.GetBScale()

    @b_scale.setter
    def b_scale(self, b_scale: float) -> None:
        """Set the scaling factor to compute bonds between non-hydrogen atoms.

        Parameters
        ----------
        b_scale : float
            The scaling factor to compute bonds between non-hydrogen atoms.

        """
        self.reader.SetBScale(b_scale)


class MINCImageReader(BaseReader['ImageData', '_vtk.vtkMINCImageReader']):
    """Reader for the MINC Image format (``.mnc``).

    Wraps :vtk:`vtkMINCImageReader`.

    .. versionadded:: 0.44.0

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> filename = examples.download_t3_grid_0(load=False)
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _format = _formats.MINC


class PDBReader(BaseReader['PolyData', '_vtk.vtkPDBReader']):
    """Reader for the Protein Data Bank format (``.pdb``).

    Wraps :vtk:`vtkPDBReader`.

    .. versionadded:: 0.44.0

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_caffeine(load=False)
    >>> Path(filename).name
    'caffeine.pdb'

    """

    _format = _formats.PDB


class GESignaReader(BaseReader['ImageData', '_vtk.vtkGESignaReader']):
    """Reader for the GE Signa MR format (``.mr``).

    Wraps :vtk:`vtkGESignaReader`.

    .. versionadded:: 0.44.0

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> filename = examples.download_e07733s002i009(load=False)
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _format = _formats.GE_SIGNA


class ParticleReader(BaseReader['PolyData', '_vtk.vtkParticleReader']):
    """Reader for the VTK Particle format (``.raw``).

    Wraps :vtk:`vtkParticleReader`.

    .. versionadded:: 0.44.0

    Warnings
    --------
    If the byte order is not set correctly,
    the reader will fail to read the file.

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_particles(load=False)
    >>> reader = pv.get_reader(filename)
    >>> reader.endian = 'BigEndian'
    >>> Path(filename).name
    'Particles.raw'
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _format = _formats.PARTICLE

    @property
    def endian(self) -> _EndianOptions:
        """Return or set the byte order of the data, ``'BigEndian'`` or ``'LittleEndian'``."""
        return cast('_EndianOptions', self.reader.GetDataByteOrderAsString())

    @endian.setter
    def endian(self, endian: _EndianOptions) -> None:
        _validation.check_contains(get_args(_EndianOptions), must_contain=endian, name='endian')
        if endian == 'BigEndian':
            self.reader.SetDataByteOrderToBigEndian()
        else:
            self.reader.SetDataByteOrderToLittleEndian()
        self.reader.Update()


class ProStarReader(BaseReader['UnstructuredGrid', '_vtk.vtkProStarReader']):
    """Reader for the proSTAR format (``.vrt``).

    Wraps :vtk:`vtkProStarReader`.

    Reads geometry in the proSTAR (STAR-CD) file format.

    .. versionadded:: 0.44.0

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> filename = examples.download_prostar(load=False)
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _format = _formats.PROSTAR


class ExodusIIReader(
    BaseReader['MultiBlock[MultiBlock[UnstructuredGrid | None]]', _T_ExodusIIReader_co],
    PointCellDataSelection,
    TimeReader,
):
    """Reader for the Exodus II format (``.e``, ``.ex2``, ``.exii``, ``.exo``).

    Wraps :vtk:`vtkExodusIIReader`.

    .. versionadded:: 0.45.0

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> filename = examples.download_mug(load=False)
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _format = _formats.EXODUS

    def _set_defaults_post(self) -> None:
        self._element_blocks = ExodusIIBlockSet(self, self._reader.ELEM_BLOCK)
        self._face_blocks = ExodusIIBlockSet(self, self._reader.FACE_BLOCK)
        self._edge_blocks = ExodusIIBlockSet(self, self._reader.EDGE_BLOCK)

        self._elem_sets = ExodusIIBlockSet(self, self._reader.ELEM_SET)
        self._face_sets = ExodusIIBlockSet(self, self._reader.FACE_SET)
        self._side_sets = ExodusIIBlockSet(self, self._reader.SIDE_SET)
        self._node_sets = ExodusIIBlockSet(self, self._reader.NODE_SET)

        self.enable_all_cell_arrays()
        self.enable_all_point_arrays()
        self.enable_all_side_set_arrays()

    def read_global(self) -> Table:
        """Read enabled global data.

        Returns
        -------
        pyvista.Table
            Global data from the Exodus II file.

        """
        global_extractor = _vtk.vtkExtractExodusGlobalTemporalVariables()
        global_extractor.SetInputConnection(self.reader.GetOutputPort())
        global_extractor.Update()
        return wrap(global_extractor.GetOutputDataObject(0))  # type: ignore[return-value]

    @property
    def element_blocks(self) -> ExodusIIBlockSet:
        """Returns an ExodusIIBlockSet object for the element blocks.

        Returns
        -------
        ExodusIIBlockSet
            Convenience object for accessing information about the element blocks.

        """
        return self._element_blocks

    @property
    def face_blocks(self) -> ExodusIIBlockSet:
        """Returns an ExodusIIBlockSet object for the face blocks.

        Returns
        -------
        ExodusIIBlockSet
            Convenience object for accessing information about the face blocks.

        """
        return self._face_blocks

    @property
    def edge_blocks(self) -> ExodusIIBlockSet:
        """Returns an ExodusIIBlockSet object for the edge blocks.

        Returns
        -------
        ExodusIIBlockSet
            Convenience object for accessing information about the edge blocks.

        """
        return self._edge_blocks

    @property
    def side_sets(self) -> ExodusIIBlockSet:
        """Returns an ExodusIIBlockSet object for the side sets.

        Returns
        -------
        ExodusIIBlockSet
            Convenience object for accessing information about the side sets.

        """
        return self._side_sets

    @property
    def node_sets(self) -> ExodusIIBlockSet:
        """Returns an ExodusIIBlockSet object for the node sets.

        Returns
        -------
        ExodusIIBlockSet
            Convenience object for accessing information about the node sets.

        """
        return self._node_sets

    @property
    def element_sets(self) -> ExodusIIBlockSet:
        """Returns an ExodusIIBlockSet object for the element sets.

        Returns
        -------
        ExodusIIBlockSet
            Convenience object for accessing information about the element sets.

        """
        return self._elem_sets

    @property
    def face_sets(self) -> ExodusIIBlockSet:
        """Returns an ExodusIIBlockSet object for the face sets.

        Returns
        -------
        ExodusIIBlockSet
            Convenience object for accessing information about the face sets.

        """
        return self._face_sets

    @property
    def number_time_points(self) -> int:
        """Return number of time points or iterations available to read."""
        return self.reader.GetNumberOfTimeSteps()

    def enable_displacements(self, displacement_magnitude: float = 1.0) -> None:
        """Nodal positions are 'displaced' by the standard exodus displacement vector.

        Parameters
        ----------
        displacement_magnitude : float, optional
            Magnitude of displacement, default 1.0.

        """
        self.reader.SetApplyDisplacements(True)
        self.reader.SetDisplacementMagnitude(displacement_magnitude)

    def disable_displacements(self) -> None:
        """Nodal positions are not 'displaced'."""
        self.reader.SetApplyDisplacements(False)

    @property
    def number_point_arrays(self) -> int:
        """Return the number of point arrays.

        Returns
        -------
        int
            Number of point arrays.

        """
        return self.reader.GetNumberOfPointResultArrays()

    @property
    def point_array_names(self) -> list[str]:
        """Return the list of all point array names.

        Returns
        -------
        list[str]
            List of all point array names.

        """
        return [self.reader.GetPointResultArrayName(i) for i in range(self.number_point_arrays)]

    def enable_point_array(self, name: str) -> None:
        """Enable point array with name.

        Parameters
        ----------
        name : str
            Point array name.

        """
        self.reader.SetPointResultArrayStatus(name, 1)

    def disable_point_array(self, name: str) -> None:
        """Disable point array with name.

        Parameters
        ----------
        name : str
            Point array name.

        """
        self.reader.SetPointResultArrayStatus(name, 0)

    def point_array_status(self, name: str) -> bool:
        """Get status of point array with name.

        Parameters
        ----------
        name : str
            Point array name.

        Returns
        -------
        bool
            Whether reading the cell array is enabled.

        """
        return bool(self.reader.GetPointResultArrayStatus(name))

    @property
    def number_cell_arrays(self) -> int:
        """Return the number of cell arrays.

        Returns
        -------
        int
            Number of cell arrays.

        """
        return self.reader.GetNumberOfElementResultArrays()

    @property
    def cell_array_names(self) -> list[str]:
        """Return the list of all cell array names.

        Returns
        -------
        list[str]
            List of all cell array names.

        """
        return [self.reader.GetElementResultArrayName(i) for i in range(self.number_cell_arrays)]

    def enable_cell_array(self, name: str) -> None:
        """Enable cell array with name.

        Parameters
        ----------
        name : str
            Cell array name.

        """
        self.reader.SetElementResultArrayStatus(name, 1)

    def disable_cell_array(self, name: str) -> None:
        """Disable cell array with name.

        Parameters
        ----------
        name : str
            Cell array name.

        """
        self.reader.SetElementResultArrayStatus(name, 0)

    def cell_array_status(self, name: str) -> bool:
        """Get status of cell array with name.

        Parameters
        ----------
        name : str
            Cell array name.

        Returns
        -------
        bool
            Whether reading the cell array is enabled.

        """
        return bool(self.reader.GetElementResultArrayStatus(name))

    @property
    def number_global_arrays(self) -> int:
        """Return the number of global arrays.

        Returns
        -------
        int
            Number of global arrays.

        """
        return self.reader.GetNumberOfGlobalResultArrays()

    @property
    def global_array_names(self) -> list[str]:
        """Return the list of all global array names.

        Returns
        -------
        list[str]
            List of all global array names.

        """
        return [self.reader.GetGlobalResultArrayName(i) for i in range(self.number_global_arrays)]

    def enable_global_array(self, name: str) -> None:
        """Enable global array with name.

        Parameters
        ----------
        name : str
            global array name.

        """
        self.reader.SetGlobalResultArrayStatus(name, 1)

    def disable_global_array(self, name: str) -> None:
        """Disable global array with name.

        Parameters
        ----------
        name : str
            global array name.

        """
        self.reader.SetGlobalResultArrayStatus(name, 0)

    def global_array_status(self, name: str) -> bool:
        """Get status of global array with name.

        Parameters
        ----------
        name : str
            global array name.

        Returns
        -------
        bool
            Whether reading the global array is enabled.

        """
        return bool(self.reader.GetGlobalResultArrayStatus(name))

    def enable_all_global_arrays(self) -> None:
        """Enable all global arrays."""
        for name in self.global_array_names:
            self.enable_global_array(name)

    def disable_all_global_arrays(self) -> None:
        """Disable all global arrays."""
        for name in self.global_array_names:
            self.disable_global_array(name)

    @property
    def time_values(self) -> list[float]:
        """All time or iteration values."""
        vtkStreaming = _vtk.vtkStreamingDemandDrivenPipeline()
        key = vtkStreaming.TIME_STEPS()
        vtkinfo = self.reader.GetOutputInformation(0)
        return [vtkinfo.Get(key, i) for i in range(self.number_time_points)]

    def time_point_value(self, time_point: int) -> float:
        """Value of time point or iteration by index.

        Parameters
        ----------
        time_point : int
            Time point index.

        Returns
        -------
        float
            Value of the time point or iteration.

        """
        return self.time_values[time_point]

    @property
    def active_time_value(self) -> float:
        """Active time or iteration value."""
        return self.time_values[self.reader.GetTimeStep()]

    def set_active_time_value(self, time_value: float) -> None:
        """Set active time or iteration value.

        Parameters
        ----------
        time_value : float
            Time or iteration value to set as active.

        """
        try:
            index = self.time_values.index(time_value)
        except ValueError:
            msg = f'Time {time_value} not present. Available times are {self.time_values}'
            raise ValueError(msg) from None

        self.set_active_time_point(index)

    def set_active_time_point(self, time_point: int) -> None:
        """Set active time or iteration by index.

        Parameters
        ----------
        time_point : int
            Time or iteration point index for setting active time.

        """
        self.reader.SetTimeStep(time_point)

    @property
    def animate_mode_shapes(self) -> bool:
        """Return or set whether mode shape animation is enabled.

        When ``True``, the reader will report a continuous time range [0, 1]
        and animate the displacements in a periodic sinusoid.

        .. versionadded:: 0.49

        Returns
        -------
        bool
            Whether mode shape animation is enabled.

        """
        return bool(self.reader.GetAnimateModeShapes())

    @animate_mode_shapes.setter
    def animate_mode_shapes(self, value: bool) -> None:
        self.reader.SetAnimateModeShapes(value)

    @property
    def number_side_set_arrays(self) -> int:
        """Return the number of side set arrays.

        .. versionadded:: 0.49

        Returns
        -------
        int
            Number of side set arrays.

        """
        return self.reader.GetNumberOfSideSetArrays()

    @property
    def side_set_array_names(self) -> list[str]:
        """Return the list of all side set array names.

        .. versionadded:: 0.49

        Returns
        -------
        list[str]
            List of all side set array names.

        """
        return [self.reader.GetSideSetArrayName(i) for i in range(self.number_side_set_arrays)]

    def _resolve_side_set_name(self, name: str | int) -> str:
        """Resolve a side set name or index to a name."""
        if isinstance(name, int):
            return self.reader.GetSideSetArrayName(name)
        if isinstance(name, str):
            return name
        msg = f'Could not parse sideset ID/name: {name} with type {type(name)}'  # type: ignore[unreachable]
        raise TypeError(msg)

    def enable_side_set_array(self, name: str | int) -> None:
        """Enable a side set array by name or index.

        .. versionadded:: 0.49

        Parameters
        ----------
        name : str | int
            Side set name or index.

        """
        self.reader.SetSideSetArrayStatus(self._resolve_side_set_name(name), 1)

    def disable_side_set_array(self, name: str | int) -> None:
        """Disable a side set array by name or index.

        .. versionadded:: 0.49

        Parameters
        ----------
        name : str | int
            Side set name or index.

        """
        self.reader.SetSideSetArrayStatus(self._resolve_side_set_name(name), 0)

    def side_set_array_status(self, name: str | int) -> bool:
        """Get the enabled status of a side set array by name or index.

        .. versionadded:: 0.49

        Parameters
        ----------
        name : str | int
            Side set name or index.

        Returns
        -------
        bool
            Whether the side set array is enabled.

        """
        return bool(self.reader.GetSideSetArrayStatus(self._resolve_side_set_name(name)))

    def enable_all_side_set_arrays(self) -> None:
        """Enable all side sets.

        .. versionadded:: 0.49

        """
        for name in self.side_set_array_names:
            self.enable_side_set_array(name)

    def disable_all_side_set_arrays(self) -> None:
        """Disable all side sets.

        .. versionadded:: 0.49

        """
        for name in self.side_set_array_names:
            self.disable_side_set_array(name)


class PExodusIIReader(ExodusIIReader['_vtk.vtkPExodusIIReader']):
    """Reader for the Exodus II (partitioned) format (``.e.N.p``, ``.n.N.p``).

    Reads parallel Exodus II and Nemesis files split into ``N`` partitions, with
    partition index ``p``. Passing any single file from a series to this reader
    automatically reads every file in the series and loads the complete dataset.
    Wraps :vtk:`vtkPExodusIIReader`.

    .. versionadded:: 0.49.0

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> filename = examples.download_parallel_exodus(load=False)
    >>> reader = pv.get_reader(filename)
    >>> mesh = reader.read()
    >>> mesh.plot()

    """

    _format = _formats.EXODUS_PARTITIONED

    def _set_defaults(self) -> None:
        # Create dummy multi-process controller
        dummy = _vtk.vtkDummyController()
        self.reader.SetController(dummy)


class ExodusIIBlockSet(_NoNewAttrMixin):
    """Class for enabling and disabling blocks, sets, and block/set arrays in Exodus II files.

    Parameters
    ----------
    exodus_reader : ExodusIIReader
        Reader this block set belongs to.

    object_type : int
        Exodus object type constant from :vtk:`vtkExodusIIReader`.

    """

    def __init__(self, exodus_reader: ExodusIIReader, object_type: int) -> None:
        if not exodus_reader.reader.GetObjectTypeName(object_type):
            msg = 'object_type is invalid'
            raise ValueError(msg)

        self._reader = weakref.proxy(exodus_reader.reader)
        self._object_type = object_type

    @property
    def number(self) -> int:
        """Return the number of blocks or sets in object.

        Returns
        -------
        int
            Number of block or sets in object.

        """
        return self._reader.GetNumberOfObjects(self._object_type)

    @property
    def names(self) -> list[str]:
        """Returns the list of the names of the sets or blocks in object.

        Returns
        -------
        list[str]
            List of all names of blocks/sets in object.

        """
        return [self._reader.GetObjectName(self._object_type, i) for i in range(self.number)]

    def enable(self, name: str) -> None:
        """Enable the block/set with name.

        Parameters
        ----------
        name : str
            name of set/block to be enabled.

        """
        self._reader.SetObjectStatus(self._object_type, name, 1)

    def enable_all(self) -> None:
        """Enable all names in block/set."""
        for name in self.names:
            self.enable(name)

    def disable(self, name: str) -> None:
        """Disable the block/set with name.

        Parameters
        ----------
        name : str
            name of set/block to be disabled.

        """
        self._reader.SetObjectStatus(self._object_type, name, 0)

    def disable_all(self) -> None:
        """Disable all names in block/set."""
        for name in self.names:
            self.disable(name)

    def status(self, name: str) -> bool:
        """Get the status of the block/set with name.

        Parameters
        ----------
        name : str
            name of set/block to be disabled.

        Returns
        -------
        bool
            Whether the block/set is enabled.

        """
        return bool(self._reader.GetObjectStatus(self._object_type, name))

    def _construct_result_method(self, prefix: str, suffix: str) -> Callable[..., Any]:
        """Construct result array methods from the object type enum."""
        # Get object name
        objectname = self._reader.GetObjectTypeName(self._object_type).title().replace(' ', '')

        # Construct result array method name with prefix/suffix
        method_name = prefix + objectname + 'ResultArray' + suffix

        # Get method from reader
        return getattr(self._reader, method_name)

    @property
    def number_arrays(self) -> int:
        """Return the number of block/set arrays in object.

        Returns
        -------
        int
            Number of block/set arrays in object.

        """
        method = self._construct_result_method('GetNumberOf', 's')
        return method()

    @property
    def array_names(self) -> list[str]:
        """Returns the list of the names of the block/set arrays in object.

        Returns
        -------
        list[str]
            List of all names of block/set arrays in object.

        """
        name_method = self._construct_result_method('Get', 'Name')
        return [name_method(i) for i in range(self.number_arrays)]

    def enable_array(self, name: str) -> None:
        """Enable the block/set array with name.

        Parameters
        ----------
        name : str
            name of set/block array to be enabled.

        """
        enable_method = self._construct_result_method('Set', 'Status')
        enable_method(name, 1)

    def enable_all_arrays(self) -> None:
        """Enable all arrays in block/set."""
        for name in self.array_names:
            self.enable_array(name)

    def disable_array(self, name: str) -> None:
        """Disable the block/set array with name.

        Parameters
        ----------
        name : str
            name of set/block array to be disabled.

        """
        disable_method = self._construct_result_method('Set', 'Status')
        disable_method(name, 0)

    def disable_all_arrays(self) -> None:
        """Disable all arrays in block/set."""
        for name in self.array_names:
            self.disable_array(name)

    def array_status(self, name: str) -> bool:
        """Get the status of the block/set array with name.

        Parameters
        ----------
        name : str
            name of set/block array to be disabled.

        Returns
        -------
        bool
            Whether the block/set array is enabled.

        """
        status_method = self._construct_result_method('Get', 'Status')
        return bool(status_method(name))


@dataclass(order=True)
class SeriesDataSet(_NoNewAttrMixin):
    """Class for storing dataset info from series file."""

    name: str
    time: float


_SeriesEachReader = TypeVar('_SeriesEachReader', bound='BaseReader[Any]')


class _SeriesReader(BaseVTKReader, Generic[_SeriesEachReader]):
    """Simulate a VTK reader for series file."""

    def __init__(self) -> None:
        super().__init__()
        self._filename: str | None = None  # type: ignore[ty:incompatible-mutable-override]
        self._directory: str | None = None
        self._datasets: list[SeriesDataSet] | None = None
        self._active_dataset: SeriesDataSet | None = None
        self._time_values: list[float] | None = None
        self._reader_type: type[_SeriesEachReader] | None = None
        self._active_reader: _SeriesEachReader | None = None

    def SetFileName(self, filename: str | Path) -> None:
        """Set filename and update reader.

        Parameters
        ----------
        filename : str
            Path of the series file.

        """
        self._filename = str(filename)
        self._directory = str(Path(filename).parent)

    def _deterimine_reader_type(self) -> type[_SeriesEachReader]:
        """Determine reader type from first dataset in series."""
        if self._datasets is None or len(self._datasets) == 0:
            msg = 'No datasets found in series file to determine reader type.'
            raise ValueError(msg)

        self._filename = cast('str', self._filename)
        parent_ext = get_ext(self._filename.lower().removesuffix('.series'))

        child_exts = {get_ext(dataset.name) for dataset in self._datasets}
        if len(child_exts) != 1:
            msg = 'Datasets in series file have multiple extensions, cannot determine reader type.'
            raise ValueError(msg)

        child_ext = child_exts.pop()
        if parent_ext != child_ext:
            msg = (
                f'Dataset extension {child_ext} does not match series file parent extension '
                f'{parent_ext}, cannot determine reader type.'
            )
            raise ValueError(msg)

        return cast('type[_SeriesEachReader]', _CLASS_READERS[child_ext])

    def UpdateInformation(self) -> None:
        """Parse series file."""
        if self._filename is None:
            msg = 'Filename must be set'
            raise ValueError(msg)

        with Path(self._filename).open(encoding='utf-8') as fr:
            content = json.load(fr)

        if 'files' not in content:
            msg = 'Invalid series file: missing "files" entry'
            raise ValueError(msg)

        datasets = [
            SeriesDataSet(element['name'], element['time']) for element in content['files']
        ]

        self._datasets = sorted(datasets)
        self._reader_type = self._deterimine_reader_type()
        self._time_values = sorted({dataset.time for dataset in self._datasets})
        self._time_mapping: dict[float, SeriesDataSet] = {
            dataset.time: dataset for dataset in self._datasets
        }
        self._SetActiveTime(self._time_values[0])

    def Update(self) -> None:
        """Read data and store it."""
        self._active_reader = cast('_SeriesEachReader', self._active_reader)
        self._data_object = self._active_reader.read()

    def _SetActiveTime(self, time_value: float) -> None:
        """Set active time.

        Parameters
        ----------
        time_value : float
            Time value to set as active.

        """
        self._active_dataset = self._time_mapping[time_value]
        self._reader_type = cast('type[_SeriesEachReader]', self._reader_type)
        self._active_reader = (
            self._reader_type(Path(self._directory) / self._active_dataset.name)  # type: ignore[arg-type, ty:invalid-argument-type]
        )


class SeriesReader(BaseReader['DataObject'], TimeReader, Generic[_SeriesEachReader]):
    """Reader for the VTK File Series format (``.series``).

    Reads the JSON file ParaView uses to list the files and times of a time series.

    .. versionadded:: 0.47.0

    Examples
    --------
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> from pathlib import Path
    >>> filename = examples.download_file('vtu_series/wavy.zip')
    >>> Path(filename[0]).name
    'mesh.vtu.series'
    >>> reader = pv.get_reader(filename[0])
    >>> reader.time_values
    [0.0, 1.0, 2.0, 3.0, ... 12.0, 13.0, 14.0]
    >>> reader.set_active_time_point(5)
    >>> reader.active_time_value
    5.0
    >>> mesh = reader.read()
    >>> mesh.plot(scalars='z')

    """

    _class_reader: type[_SeriesReader[_SeriesEachReader]] = _SeriesReader[_SeriesEachReader]
    _format = _formats.VTK_FILE_SERIES

    @property
    def active_reader(self) -> BaseReader[Any]:
        """Return the active reader."""
        return self.reader._active_reader

    @property
    def datasets(self) -> list[SeriesDataSet]:
        """Return all datasets."""
        return self.reader._datasets

    @property
    def active_dataset(self) -> SeriesDataSet:
        """Return the active dataset."""
        return self.reader._active_dataset

    @property
    def time_values(self) -> list[float]:
        """All time or iteration values."""
        return self.reader._time_values

    @property
    def number_time_points(self) -> int:
        """Return number of time points or iterations available to read."""
        return len(self.reader._time_values)

    def time_point_value(self, time_point: int) -> float:
        """Value of time point or iteration by index.

        Parameters
        ----------
        time_point : int
            Time point index.

        Returns
        -------
        float
            Value of the time point or iteration.

        """
        return self.reader._time_values[time_point]

    @property
    def active_time_value(self) -> float:
        """Active time or iteration value."""
        return self.reader._active_dataset.time

    def set_active_time_value(self, time_value: float) -> None:
        """Set active time or iteration value.

        Parameters
        ----------
        time_value : float
            Time or iteration value to set as active.

        """
        self.reader._SetActiveTime(time_value)

    def set_active_time_point(self, time_point: int) -> None:
        """Set active time or iteration by index.

        Parameters
        ----------
        time_point : int
            Time or iteration point index for setting active time.

        """
        self.set_active_time_value(self.time_values[time_point])


# Reader -> the subclass that takes over its extensions in the dispatch table
_REPLACED_READERS: dict[type[BaseReader[Any]], type[BaseReader[Any]]] = {
    OpenFOAMReader: POpenFOAMReader,
}


def _registered_readers() -> list[type[BaseReader[Any]]]:
    """Return this module's readers with a format, minus those in ``_REPLACED_READERS``."""
    return [
        obj
        for obj in globals().values()
        if isinstance(obj, type)
        and issubclass(obj, BaseReader)
        and hasattr(obj, '_format')
        and obj not in _REPLACED_READERS
    ]


_READERS = _registered_readers()
# Extension -> reader dispatch for get_reader and read; each extension maps to exactly one
# reader, so two readers with the same extension fail here unless one is in _REPLACED_READERS
_CLASS_READERS = _map_extensions(*_READERS)
# Matched against the filename only, so dots in parent directories cannot affect selection
_CLASS_READER_PATTERNS = [
    (display, pattern, cls) for cls in _READERS for display, pattern in cls._format.patterns
]
del _READERS


def __getattr__(name: str) -> Any:
    """Return the deprecated ``CLASS_READERS`` mapping."""
    if name == 'CLASS_READERS':
        # deprecated 0.50.0, convert to error in 0.53.0, remove 0.54.0
        msg = (
            '`CLASS_READERS` is deprecated. Use `pyvista.get_reader` to get the reader for a '
            'file, `extensions` and `format_description` on a reader class to look up its file '
            'format, or `pyvista.register_reader` to add a reader.'
        )
        warn_external(msg, PyVistaDeprecationWarning)
        if _is_deprecation_due((0, 53)):  # pragma: no cover
            msg = 'Convert this deprecation warning into an error.'
            raise RuntimeError(msg)
        if _is_deprecation_due((0, 54)):  # pragma: no cover
            msg = 'Remove the CLASS_READERS deprecation.'
            raise RuntimeError(msg)
        return _CLASS_READERS
    msg = f'module {__name__!r} has no attribute {name!r}'
    raise AttributeError(msg)


def _without_block_types(declared: str) -> str:
    """Remove the block types of each ``MultiBlock[...]`` from declared mesh types."""
    depth = 0
    kept = []
    for character in declared:
        depth += character == '['
        if depth == 0:
            kept.append(character)
        depth -= character == ']'
    return ''.join(kept)


def _derive_reader_output_types(
    cls: type[BaseReader[Any]],
) -> _mesh_types | tuple[_mesh_types, ...]:
    """Return the mesh types a reader class declares as the first argument of its base."""
    declared = _declared_mesh_type_name(cls, BaseReader)
    if declared is None:
        msg = (
            f'Cannot derive output type for reader {cls.__name__!r}: '
            f'it does not parameterize BaseReader[X].'
        )
        raise TypeError(msg)
    if declared == 'DataObject':
        return get_args(_mesh_types)
    names = tuple(name.strip() for name in _without_block_types(declared).split('|'))
    return cast('_mesh_types | tuple[_mesh_types, ...]', names[0] if len(names) == 1 else names)


# Define reader output types. Primarily used for testing and documentation.
# The mapping is derived from each reader's ``BaseReader[X]`` parameterization, so
# adding a new reader automatically produces the right entry here. We seed the
# iteration from :data:`_CLASS_READERS` and :data:`_CLASS_READER_PATTERNS`.
_CLASS_READER_RETURN_TYPE: dict[type[BaseReader[Any]], _mesh_types | tuple[_mesh_types, ...]] = {
    cls: _derive_reader_output_types(cls)
    for cls in {*_CLASS_READERS.values(), *(reader for *_, reader in _CLASS_READER_PATTERNS)}
}
