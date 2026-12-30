"""Contains a dictionary that maps file extensions to VTK readers."""

from __future__ import annotations

from abc import ABC
from abc import abstractmethod
from collections.abc import Sequence
from enum import IntEnum
import itertools
import json
from pathlib import Path
import sys
from types import UnionType
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import ForwardRef
from typing import Literal
from typing import Never
from typing import TextIO
from typing import TypeVar
from typing import Union
from typing import cast
from typing import get_args
from typing import get_origin
from typing import overload
import urllib.parse

import numpy as np
import pyvista_validation as _validation

import pyvista as pv
from pyvista import _vtk
from pyvista._version import _is_deprecation_due
from pyvista._warn_external import warn_external
from pyvista.core.errors import PyVistaDeprecationWarning
from pyvista.core.utilities.arrays import USER_DICT_KEY
from pyvista.core.utilities.misc import _classproperty
from pyvista.core.utilities.misc import _NoNewAttrMixin

from .observers import Observer

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping
    import re

    import imageio  # type: ignore[ty:import-not-found]
    import meshio
    from numpy.typing import NDArray
    import trimesh

    from pyvista import BaseReader
    from pyvista import DataObject
    from pyvista import DataSet
    from pyvista import ExplicitStructuredGrid
    from pyvista import MultiBlock
    from pyvista import PolyData
    from pyvista import Texture
    from pyvista import UnstructuredGrid

    from ._file_formats import _FileFormat

_CompressionOptions = Literal['zlib', 'lz4', 'lzma', None]  # noqa: PYI061
PathStrSeq = str | Path | Sequence['PathStrSeq']
_PICKLE_FILE_EXT = ('.pkl', '.pickle')
_PICKLE_REMOVED_MSG = (
    'Reading or writing pickle files (.pkl, .pickle) via PyVista is not '
    'supported: pickle is a Python serialization protocol, not a mesh '
    'file format. Loading an attacker-controlled .pkl is arbitrary code '
    'execution (CWE-502). Use a real mesh format (.vtu, .vtp, .vtm, .vtk, '
    '.ply, .stl, ...) or, for fast single-blob round-trips, install '
    '`pyvista-zstd` (`pip install pyvista[io]`) and use the `.pv` format. '
    "PyVista still supports Python's pickle protocol for cross-process "
    'serialization (multiprocessing, dask, joblib) via '
    '`__getstate__`/`__setstate__`; that path is unchanged.'
)


def _raise_pickle_removed() -> Never:
    raise ValueError(_PICKLE_REMOVED_MSG)


_PointCellField = Literal['point', 'cell', 'field']
_PassDataOptions = bool | _PointCellField | Sequence[_PointCellField]
_ReadReturnT = TypeVar('_ReadReturnT', bound='DataObject')


class _GenericArg(IntEnum):
    """Position of an argument of a ``BaseReader[X, Y]`` or ``BaseWriter[X, Y]`` base."""

    MESH_TYPE = 0
    VTK_CLASS = 1


def _declared_mesh_types(cls: type, generic: type) -> tuple[type[DataObject], ...]:
    """Return the mesh types declared as the first argument of a ``generic`` base, as classes."""
    if not issubclass(cls, generic):
        return ()
    arg, owner, _ = _base_arg(cls, _GenericArg.MESH_TYPE)
    return _resolve_mesh_types(arg, owner, generic)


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


def _resolve_mesh_types(arg: Any, klass: type, generic: type) -> tuple[type[DataObject], ...]:
    """Return the mesh types which ``klass`` declares with ``arg``, as classes."""
    # A plain string is the default of a type variable, filled in for an omitted argument
    if arg is None or arg is Any or isinstance(arg, (str, TypeVar)):
        return ()
    # A name is looked up where the class is defined, then in PyVista
    namespace = {**vars(pv), **vars(sys.modules.get(klass.__module__, pv))}
    mesh_types: list[Any] = []
    for member in get_args(arg) if get_origin(arg) in (Union, UnionType) else (arg,):
        if isinstance(member, ForwardRef):
            declared = _without_block_types(member.__forward_arg__)
            names = [name.strip() for name in declared.split('|')]
            mesh_types.extend(namespace.get(name, name) for name in names)
        else:
            mesh_types.append(member)
    for mesh_type in mesh_types:
        if not (isinstance(mesh_type, type) and issubclass(mesh_type, pv.DataObject)):
            msg = (
                f'{klass.__name__} declares {mesh_type!r}, which is not a mesh type. Declare '
                f'DataObject subclasses, such as {generic.__name__}[pv.PolyData].'
            )
            raise TypeError(msg)
    return tuple(mesh_types)


def _declared_mesh_type_name(cls: type, generic: type) -> str | None:
    """Return the name of the mesh type declared as the first argument of a ``generic`` base."""
    if not issubclass(cls, generic):
        return None
    arg = _base_arg(cls, _GenericArg.MESH_TYPE)[0]
    if isinstance(arg, ForwardRef):
        return arg.__forward_arg__
    if isinstance(arg, type):
        return arg.__name__
    return None


def _declared_vtk_class(cls: Any) -> Any:
    """Return the VTK class declared as the second argument of a generic base of ``cls``."""
    declared, owner, explicit = _base_arg(cls, _GenericArg.VTK_CLASS)
    if isinstance(declared, TypeVar):
        declared, explicit = getattr(declared, '__default__', None), False
    if isinstance(declared, (str, ForwardRef)):
        name = declared if isinstance(declared, str) else declared.__forward_arg__
        vtk_class = _find_in_module(name, owner, required=explicit)
    else:
        name = declared.__name__ if isinstance(declared, type) else repr(declared)
        vtk_class = declared
    if isinstance(vtk_class, type) and issubclass(vtk_class, _vtk.vtkAlgorithm):
        return vtk_class
    if explicit:
        msg = f'{owner.__name__} declares {name!r}, which is not a VTK algorithm class.'
        raise TypeError(msg)
    return None


def _is_explicit(arg: Any) -> bool:
    """Return whether a generic argument is given, and is not the default of a type variable."""
    # A plain string is the default of a type variable, filled in for an omitted argument
    return arg is not Any and not isinstance(arg, (str, TypeVar))


def _base_arg(cls: type, index: _GenericArg) -> tuple[Any, type, bool]:
    """Return an argument of the reader or writer base, its class, and if it is explicit."""
    bases = vars(cls).get('__orig_bases__', cls.__bases__)
    fallback: tuple[Any, type, bool] = None, cls, False
    # A base with arguments, such as BaseReader[X, Y], is checked before a plain base class
    for base in sorted(bases, key=lambda base: get_origin(base) is None):
        origin = get_origin(base) or base
        if not (isinstance(origin, type) and issubclass(origin, _FileIOBase)):
            # A mixin which is not a reader or writer, such as TimeReader or Generic[T]
            continue
        args = get_args(base)
        if _FileIOBase in origin.__bases__:
            # BaseReader[X, Y] or BaseWriter[X, Y] itself, which gives the argument or omits it
            arg = args[index] if index < len(args) else origin.__parameters__[index]  # type: ignore[attr-defined]
            found = arg, cls, _is_explicit(arg)
        else:
            # A reader or writer subclass, such as STLReader, which gets it from its own bases
            found = _base_arg(origin, index)
            parameters = getattr(origin, '__parameters__', ())
            arg = found[0]
            if (
                isinstance(arg, TypeVar)
                and arg in parameters
                and parameters.index(arg) < len(args)
            ):
                # The subclass leaves the argument as its own type variable, which this base
                # fills in, as in OpenFOAMReader['_vtk.vtkPOpenFOAMReader']
                arg = args[parameters.index(arg)]
                found = arg, cls, _is_explicit(arg)
        if found[2]:
            return found
        # A default is only used if no other base gives the argument
        if fallback[0] is None:
            fallback = found
    return fallback


def _find_in_module(name: str, klass: type, *, required: bool = True) -> Any:
    """Return the object with a dotted ``name`` in the module which defines ``klass``."""
    found: Any = sys.modules.get(klass.__module__)
    for attr in name.split('.'):
        found = getattr(found, attr, None)
    if found is None and required:
        msg = (
            f'{klass.__name__} declares {name!r}, which cannot be found in '
            f'{klass.__module__}. Declare the class itself instead of its name.'
        )
        raise TypeError(msg)
    return found


class _FileIOBase(ABC, _NoNewAttrMixin):
    """Base class for readers and writers, which are matched to files by extension.

    .. note::
        This class is a private internal implementation detail. It is documented
        solely so that its public members, which are inherited by public classes,
        are visible in the documentation.


    """

    _format: ClassVar[_FileFormat]

    def __repr__(self) -> str:
        """Representation of a FileIO object."""
        return f'{self.__class__.__name__}({self.path!r})'

    @property
    @abstractmethod
    def path(self) -> str:
        """Get the path."""

    @path.setter
    @abstractmethod
    def path(self, path: str | Path) -> None: ...

    @classmethod
    @abstractmethod
    def _get_extension_mappings(cls) -> Sequence[Mapping[str, type]]:
        # Subclasses must override this, but `extensions` is a `_classproperty` and so is
        # evaluated on this class too, e.g. when Sphinx imports it. Match
        # `_get_extension_pattern_mappings` and return nothing rather than None.
        return []

    @classmethod
    def _get_extension_pattern_mappings(
        cls,
    ) -> list[tuple[re.Pattern[str], type[_FileIOBase]]]:
        return []

    @_classproperty
    def extensions(cls) -> tuple[str, ...]:  # noqa: N805
        """Return the file extensions associated with this class.

        These extensions are used by :func:`~pyvista.read` and :class:`~pyvista.DataObject.save`
        to determine which reader and/or writer is used for reading and/or saving files.

        Returns
        -------
        tuple[str, ...]
            File extensions associated with this class.

        """
        extensions = set()
        for mapping in cls._get_extension_mappings():
            for ext, typ in mapping.items():
                if typ is cls:  # type: ignore[comparison-overlap]
                    extensions.add(ext)  # type: ignore[unreachable]
        return tuple(sorted(extensions))

    @classmethod
    def _get_format(cls) -> _FileFormat:
        """Return the file format this class reads or writes."""
        try:
            return cls._format
        except AttributeError:
            msg = f'{cls.__name__} does not declare a file format.'
            raise AttributeError(msg) from None

    @_classproperty
    def format_description(cls) -> str:  # noqa: N805
        """Return the human-readable description of the file format.

        A reader and a writer for the same format share the same description. A custom
        reader subclass can set its own with ``format_description = 'My Format'`` in the
        class body.

        .. versionadded:: 0.50

        Returns
        -------
        str
            Description of the file format, or an empty string if the class does not
            declare one.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> pv.get_reader(examples.hexbeamfile).format_description
        'Legacy VTK'
        >>> pv.XMLUnstructuredGridReader.format_description
        'VTK UnstructuredGrid'
        >>> pv.XMLUnstructuredGridWriter.format_description
        'VTK UnstructuredGrid'

        """
        return cls._format.description if hasattr(cls, '_format') else ''

    @_classproperty
    def extension_patterns(cls) -> tuple[re.Pattern[str], ...]:  # noqa: N805
        """Return mapping from regex pattern matching associated with this class.

        These extensions are used by :func:`~pyvista.read` and :class:`~pyvista.DataObject.save`
        to determine which reader and/or writer is used for reading and/or saving files.

        Returns
        -------
        tuple[re.Pattern[str], ...]
            Regex patterns associated with this class.

        """
        patterns = {
            pattern
            for pattern, typ in cls._get_extension_pattern_mappings()
            if typ is cls  # type: ignore[comparison-overlap, redundant-expr]
        }
        return tuple(sorted(patterns, key=lambda pattern: pattern.pattern))


_FileIOT = TypeVar('_FileIOT', bound=type[_FileIOBase])


def _map_extensions(*classes: _FileIOT) -> dict[str, _FileIOT]:
    """Map each extension of each class's file format to that class."""
    mapping: dict[str, _FileIOT] = {}
    for cls in classes:
        for ext in cls._get_format().extensions:
            if ext in mapping:
                msg = f'{ext} is claimed by both {mapping[ext].__name__} and {cls.__name__}.'
                raise ValueError(msg)
            mapping[ext] = cls
    return mapping


def _validate_pickle_format(format: str) -> Literal['vtk', 'xml', 'legacy']:  # noqa: A002
    """Normalize a pickle format name and raise for unsupported values."""
    supported = {'vtk', 'xml', 'legacy'}
    format_ = cast('Literal["vtk", "xml", "legacy"]', format.lower())
    if format_ not in supported:
        msg = (
            f'Unsupported pickle format `{format_}`. Valid options are `{"`, `".join(supported)}`.'
        )
        raise ValueError(msg)
    return format_


def set_pickle_format(format: Literal['vtk', 'xml', 'legacy']) -> None:  # noqa: A002
    """Set the format used to serialize :class:`pyvista.DataObject` when pickled.

    .. deprecated:: 0.50
        The ``'vtk'`` format is the only supported pickle format and is always used.

    .. note::

        This controls the **in-memory** pickle protocol used by
        ``DataObject.__getstate__`` / ``__setstate__`` for
        cross-process serialization (``multiprocessing``, ``dask``,
        ``joblib``). It does **not** enable a ``.pkl`` mesh file format.
        PyVista refuses ``.pkl`` / ``.pickle`` extensions in
        :func:`pyvista.read` and :meth:`~pyvista.DataObject.save` because
        unpickling untrusted files is arbitrary code execution.

    Parameters
    ----------
    format : str
        The format for serialization. Acceptable values are:

        - ``'vtk'`` (default) : objects are serialized using VTK's official
            marshalling methods.
        - ``'xml'``: objects are serialized as an XML-formatted string.
        - ``'legacy'`` objects are serialized to bytes in VTK's binary format.

    Raises
    ------
    ValueError
        If the provided format is not supported.

    """
    msg = (
        '`pyvista.set_pickle_format` is deprecated. The `vtk` format is the only supported '
        'pickle format and is always used.'
    )
    warn_external(msg, PyVistaDeprecationWarning)
    if _is_deprecation_due((0, 53)):  # pragma: no cover
        msg = 'Convert this deprecation warning into an error.'
        raise RuntimeError(msg)
    if _is_deprecation_due((0, 54)):  # pragma: no cover
        msg = 'Remove this deprecated function.'
        raise RuntimeError(msg)

    pv._PICKLE_FORMAT = _validate_pickle_format(format)


def _get_ext_force(filename: str | Path, force_ext: str | None = None) -> str:
    if force_ext:
        return str(force_ext).lower()
    else:
        return get_ext(filename)


def _strip_appended_ext(path: Path, ext: str) -> None:
    """Rename the file VTK wrote as ``path`` plus ``ext`` to ``path``."""
    appended = Path(f'{path}{ext}')
    if appended.is_file():
        appended.replace(path)


def get_ext(filename: str | Path) -> str:
    """Extract the extension of the filename.

    For files with the .gz suffix, the previous extension is returned as well.
    This is needed for example, for the compressed NIfTI format (``.nii.gz``).

    Parameters
    ----------
    filename : str, Path
        The filename from which to extract the extension.

    Returns
    -------
    str
        The extracted extension. For files with the .gz suffix, the previous
        extension is returned as well.

    """
    path = Path(filename)

    from .reader import PExodusIIReader  # noqa: PLC0415

    for pattern in PExodusIIReader.extension_patterns:
        if match := pattern.search(path.name):
            return match.group().lower()

    base = str(path.parent / path.stem)
    ext = path.suffix
    ext = ext.lower()
    if ext == '.gz':
        path = Path(base)
        ext_pre = path.suffix.lower()
        ext = f'{ext_pre}{ext}'
    return ext


# fmt: off
# ruff: disable[E501]
@overload
def read(filename: PathStrSeq, *, force_ext: str | None = ..., file_format: str | None = ..., progress_bar: bool = ..., cls: type[_ReadReturnT], validate: bool | None = ...) -> _ReadReturnT: ...
@overload
def read(filename: PathStrSeq, *, force_ext: str | None = ..., file_format: str | None = ..., progress_bar: bool = ..., cls: None = ..., validate: bool | None = ...) -> DataSet | MultiBlock: ...
# ruff: enable[E501]
# fmt: on
def read(
    filename: PathStrSeq,
    *,
    force_ext: str | None = None,
    file_format: str | None = None,
    progress_bar: bool = False,
    cls: type[DataObject] | None = None,
    validate: bool | None = None,
    **kwargs,
) -> DataObject:
    """Read any file type supported by ``vtk`` or ``meshio``.

    .. note::
        Reading a file and saving it in another format is also available via
        command-line interface. See :ref:`pyvista convert <cli_convert>` for details.

    Automatically determines the correct reader to use then wraps the
    corresponding mesh as a pyvista object. Attempts native ``vtk``
    readers first then tries to use ``meshio``.

    Remote URIs (``https://``, ``s3://``, etc.) are downloaded to a
    temporary file automatically. Install ``fsspec`` for full protocol
    support (``pip install pyvista[io]``); ``pooch`` is used as a
    fallback for HTTP(S). Third-party reader plugins registered via
    :func:`pyvista.register_reader` are also checked.

    See the tables below for a list of all supported file formats. See also
    :func:`pyvista.get_reader` for a similar list organized by reader class.

    .. include:: /api/utilities/mesh_io.rst

    .. note::
       See https://github.com/nschloe/meshio for formats supported by
       ``meshio``. Be sure to install ``meshio`` with ``pip install
       meshio`` if you wish to use it.

    .. warning::

        ``.pkl`` / ``.pickle`` files are **not** supported and will be
        refused. Pickle is a Python serialization protocol, not a mesh
        file format, and loading an untrusted pickle is arbitrary code
        execution (CWE-502). Use a real mesh format (``.vtu``, ``.vtp``,
        ``.vtm``, ``.vtk``, ``.ply``, ``.stl``, and so on) or install
        ``pyvista-zstd`` for the ``.pv`` single-blob format.

    See Also
    --------
    pyvista.DataObject.save
        Save a mesh to file.

    Parameters
    ----------
    filename : str, Path, Sequence[str | Path]
        The string path to the file to read. If a list of files is
        given, a :class:`pyvista.MultiBlock` dataset is returned with
        each file being a separate block in the dataset.

    force_ext : str, optional
        If specified, the reader will be chosen by an extension which
        is different to its actual extension. For example, ``'.vts'``,
        ``'.vtu'``.

    file_format : str, optional
        Format of file to read with meshio.

    progress_bar : bool, default: False
        Optionally show a progress bar. Ignored when using ``meshio``.

    cls : type, optional
        Expected concrete type of the returned mesh. When given, the
        result is checked with :func:`isinstance` and a
        :class:`TypeError` is raised on mismatch. Static type checkers
        (``mypy``, ``pyright``) use this to narrow the return type to
        ``cls`` directly, so callers do not need ``typing.cast`` or a
        manual ``assert isinstance`` to access subclass-specific
        attributes, for example, ``pv.read('file.vtu', cls=pv.UnstructuredGrid)``.

    validate : bool, optional
        Forwarded to :func:`pyvista.wrap` as the ``validate`` keyword when
        using a ``vtk`` reader. When ``None`` (the default), honors
        :attr:`pyvista.core.config.Config.validate_on_wrap`. Pass ``False`` to
        skip the cheap array-length sanity check on very large trusted
        files. Has no effect for ``meshio`` code paths.

        .. versionadded:: 0.48

    **kwargs : dict, optional
        Additional keyword arguments set on the reader after initialization but before reading
        the file.

        This is effectively the same as using :func:`~pyvista.get_reader` and ``setattr``.

        .. code-block:: python

            reader = pyvista.get_reader(file)
            for key, value in kwargs.items():
                setattr(reader, key, value)
            mesh = reader.read()

        When the extension resolves to a callable registered with
        :func:`pyvista.register_reader`, ``**kwargs`` is forwarded to that
        callable as ``handler(path, **kwargs)`` instead. ``progress_bar`` and
        ``validate`` are never forwarded, and a callable that overrides an
        extension PyVista already reads is bypassed entirely so that these
        arguments keep naming attributes of the built-in reader.

        .. versionadded:: 0.49

    Returns
    -------
    pyvista.DataObject
        Wrapped PyVista dataset. When ``cls`` is given, an instance of
        ``cls`` is returned instead.

    Examples
    --------
    Load an example mesh.

    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> mesh = pv.read(examples.antfile)
    >>> mesh.plot(cpos='xz')

    Narrow the return type to a specific class. This avoids the need for
    a manual ``cast`` when working with type checkers such as ``mypy``
    or ``pyright``.

    >>> mesh = pv.read('mesh.vtu', cls=pv.UnstructuredGrid)  # doctest:+SKIP

    Load a vtk file.

    >>> mesh = pv.read('my_mesh.vtk')  # doctest:+SKIP

    Load a meshio file.

    >>> mesh = pv.read('mesh.obj')  # doctest:+SKIP

    Load a ``.foam`` file and use keyword arguments to set reader-specific properties
    such as :attr:`~pyvista.OpenFOAMReader.skip_zero_time`.

    >>> file = examples.download_openfoam_tubes(load=False)
    >>> mesh = pv.read(file, skip_zero_time=True)

    """
    result = _read_dispatch(
        filename,
        force_ext=force_ext,
        file_format=file_format,
        progress_bar=progress_bar,
        validate=validate,
        **kwargs,
    )
    if cls is not None and not isinstance(result, cls):
        msg = (
            f'Expected an instance of {cls.__name__} when reading {filename!r}, '
            f'but got {type(result).__name__}.'
        )
        raise TypeError(msg)
    return result


def _needs_reader_object(
    ext: str, *, progress_bar: bool, validate: bool | None, kwargs: dict[str, Any]
) -> bool:
    """Return ``True`` when the caller asked for something a handler cannot serve.

    ``progress_bar`` and ``validate`` are reader-object features, and for a
    built-in extension ``kwargs`` name attributes of the built-in reader. An
    override of such an extension therefore steps aside rather than
    reinterpreting any of the three.
    """
    from pyvista.core.utilities.reader import _CLASS_READERS  # noqa: PLC0415

    asked = progress_bar or validate is not None or bool(kwargs)
    return asked and ext in _CLASS_READERS


def _read_dispatch(  # noqa: PLR0911
    filename: PathStrSeq,
    *,
    force_ext: str | None,
    file_format: str | None,
    progress_bar: bool,
    validate: bool | None,
    **kwargs,
) -> DataObject:
    """Dispatch a filename to the right reader and return the wrapped mesh."""
    if file_format is not None and force_ext is not None:
        msg = 'Only one of `file_format` and `force_ext` may be specified.'
        raise ValueError(msg)

    if isinstance(filename, Sequence) and not isinstance(filename, str):
        multi = pv.MultiBlock()
        for each in filename:
            name = Path(each).name if isinstance(each, (str, Path)) else None
            block = _read_dispatch(
                each,
                force_ext=None,
                file_format=file_format,
                progress_bar=progress_bar,
                validate=validate,
                **kwargs,
            )
            multi.append(
                block.cast_to_multiblock() if isinstance(block, pv.PartitionedDataSet) else block,
                name,
            )
        return multi

    # Circular import: reader_registry -> reader -> fileio
    from pyvista.core.utilities.reader_registry import LocalFileRequiredError  # noqa: PLC0415
    from pyvista.core.utilities.reader_registry import _download_uri  # noqa: PLC0415
    from pyvista.core.utilities.reader_registry import _ext_selects_reader  # noqa: PLC0415
    from pyvista.core.utilities.reader_registry import _get_ext_handler  # noqa: PLC0415
    from pyvista.core.utilities.reader_registry import _missing_reader_message  # noqa: PLC0415
    from pyvista.core.utilities.reader_registry import has_scheme  # noqa: PLC0415

    # Handle remote URIs before Path coercion
    if isinstance(filename, str) and has_scheme(filename):
        uri_ext = get_ext(urllib.parse.urlparse(filename).path)
        if uri_ext.lower() in _PICKLE_FILE_EXT:
            _raise_pickle_removed()
        # If a custom reader is registered for this extension, try it
        # with the raw URI first, the reader may handle cloud paths
        # natively (e.g. zarr stores on S3). If it fails, fall back to
        # downloading the file and retrying with a local path.
        ext_handler = _get_ext_handler(uri_ext)
        if ext_handler is not None and not _needs_reader_object(
            uri_ext, progress_bar=progress_bar, validate=validate, kwargs=kwargs
        ):
            try:
                return ext_handler(filename, **kwargs)
            except LocalFileRequiredError:
                filename = _download_uri(filename, uri_ext)
                return ext_handler(filename, **kwargs)
        filename = _download_uri(filename, uri_ext)

    filename = Path(filename).expanduser().resolve()
    if not filename.is_file() and not filename.is_dir():
        msg = f'File ({filename}) not found'
        raise FileNotFoundError(msg)

    # Read file using meshio.read if file_format is present
    if file_format:
        return read_meshio(filename, file_format)

    ext = _get_ext_force(filename, force_ext)
    if ext in _PICKLE_FILE_EXT:
        _raise_pickle_removed()

    # Check for registered custom extension readers
    use_ext = _ext_selects_reader(filename, ext, force_ext)
    ext_handler = _get_ext_handler(ext) if use_ext else None
    if ext_handler is not None and not _needs_reader_object(
        ext, progress_bar=progress_bar, validate=validate, kwargs=kwargs
    ):
        return ext_handler(str(filename), **kwargs)

    if use_ext and (missing := _missing_reader_message(ext, str(filename))) is not None:
        raise ImportError(missing)

    try:
        reader = pv.get_reader(filename, force_ext)
    except ValueError:
        msg = f'This file was not able to be automatically read by pyvista.\n  {str(filename)!r}'
        # if using force_ext, we are explicitly only using vtk readers
        if force_ext is not None:
            raise OSError(msg)
        try:
            from meshio._exceptions import ReadError  # noqa: PLC0415
        except ImportError:
            raise OSError(msg)
        try:
            return read_meshio(filename)
        except ReadError:
            raise OSError(msg)
    else:
        _set_reader_attributes(reader, **kwargs)
        observer = Observer()
        observer.observe(reader.reader)
        if progress_bar:
            reader.show_progress()
        mesh = reader.read(validate=validate)
        if observer.has_event_occurred():
            warn_external(
                f'The VTK reader `{reader.reader.GetClassName()}` in pyvista reader `{reader}` '
                'raised an error while reading the file.\n'
                f'\t"{observer.get_message()}"',
            )
        return mesh


def _set_reader_attributes(reader: BaseReader[Any], **kwargs) -> None:
    """Set reader attributes using keyword arguments.

    Parameters
    ----------
    reader : pyvista.BaseReader
        Reader to set attributes on.

    **kwargs : dict
        Mapping of attributes to set on reader.

    """
    for name, value in kwargs.items():
        attr = getattr(reader, name)
        if callable(attr):
            msg = (
                f'`{reader.__class__.__name__}.{name}` is a method, but using kwargs with '
                f'`pyvista.read` is only\nsupported for attributes. Use `pyvista.get_reader` '
                f'instead to call reader methods.'
            )
            raise TypeError(msg)
        setattr(reader, name, value)


def _raise_if_texture_directory(filename: str | Path) -> None:
    """Raise ``IsADirectoryError`` when a texture is read from a directory."""
    path = Path(filename).expanduser().resolve()
    if path.is_dir():
        msg = (
            f"Unable to read a texture from directory: '{path}'. Provide a file path instead, "
            f'or use `pyvista.cubemap` to read a cubemap from a directory of six images.'
        )
        raise IsADirectoryError(msg)


def read_texture(filename: str | Path, *, progress_bar: bool = False) -> Texture:
    """Load a texture from an image file.

    Will attempt to read any file type supported by ``vtk``, however
    if it fails, it will attempt to use ``imageio`` to read the file.

    .. versionchanged:: 0.50
        A directory always raises :class:`IsADirectoryError`.

    Parameters
    ----------
    filename : str | Path
        The path of the texture file to read.

    progress_bar : bool, default: False
        Optionally show a progress bar.

    Returns
    -------
    pyvista.Texture
        PyVista texture object.

    Examples
    --------
    Read in an example JPG map file as a texture.

    >>> from pathlib import Path
    >>> import pyvista as pv
    >>> from pyvista import examples
    >>> Path(examples.mapfile).name
    '2k_earth_daymap.jpg'
    >>> texture = pv.read_texture(examples.mapfile)
    >>> type(texture)
    <class 'pyvista.plotting.texture.Texture'>

    """
    _raise_if_texture_directory(filename)
    filename = Path(filename).expanduser().resolve()
    try:
        # initialize the reader using the extension to find it

        image = read(filename, progress_bar=progress_bar)
        if not isinstance(image, pv.ImageData) or image.n_points < 2:
            msg = 'Problem reading the image with VTK.'
            raise ValueError(msg)
        return pv.Texture(image)
    except (KeyError, ValueError):
        # Otherwise, use the imageio reader
        pass

    return pv.Texture(_try_imageio_imread(filename))  # pragma: no cover


def read_exodus(
    filename: str | Path,
    *,
    animate_mode_shapes: bool = True,
    apply_displacements: bool = True,
    displacement_magnitude: float = 1.0,
    read_point_data: bool = True,
    read_cell_data: bool = True,
    enabled_sidesets: Iterable[str | int] | None = None,
) -> DataSet | MultiBlock:
    """Read an ExodusII file (``'.e'`` or ``'.exo'``).

    .. deprecated:: 0.49
        Use :func:`pyvista.read` or :class:`pyvista.ExodusIIReader` instead.

    Parameters
    ----------
    filename : str, Path
        The path to the exodus file to read.

    animate_mode_shapes : bool, default: True
        When ``True`` then this reader will report a continuous time
        range [0,1] and animate the displacements in a periodic
        sinusoid.

    apply_displacements : bool, default: True
        Geometric locations can include displacements. When ``True``,
        the nodal positions are 'displaced' by the standard exodus
        displacement vector. If displacements are turned off, the user
        can explicitly add them by applying a warp filter.

    displacement_magnitude : float, default: 1.0
        This is a number between 0 and 1 that is used to scale the
        ``DisplacementMagnitude`` in a sinusoidal pattern.

    read_point_data : bool, default: True
        Read in data associated with points.

    read_cell_data : bool, default: True
        Read in data associated with cells.

    enabled_sidesets : Iterable[str | int], optional
        The name of the array that store the mapping from side set
        cells back to the global id of the elements they bound.

    Returns
    -------
    pyvista.DataSet
        Wrapped PyVista dataset.

    Examples
    --------
    >>> import pyvista as pv
    >>> data = pv.read_exodus('mymesh.exo')  # doctest:+SKIP

    """
    from .helpers import wrap  # noqa: PLC0415

    if pv.version_info >= (0, 52):  # pragma: no cover
        msg = 'Remove this deprecated function'
        raise RuntimeError(msg)
    msg = (
        '`read_exodus` is deprecated and will be removed in a future version. '
        'Use `pyvista.read` or `pyvista.ExodusIIReader` instead.'
    )
    warn_external(msg, PyVistaDeprecationWarning)

    reader = _vtk.vtkExodusIIReader()
    reader.SetFileName(str(filename))
    reader.UpdateInformation()
    reader.SetAnimateModeShapes(animate_mode_shapes)
    reader.SetApplyDisplacements(apply_displacements)
    reader.SetDisplacementMagnitude(displacement_magnitude)

    if read_point_data:  # read in all point data variables
        reader.SetAllArrayStatus(_vtk.vtkExodusIIReader.NODAL, 1)

    if read_cell_data:  # read in all cell data variables
        reader.SetAllArrayStatus(_vtk.vtkExodusIIReader.ELEM_BLOCK, 1)

    if enabled_sidesets is None:
        enabled_sidesets = list(range(reader.GetNumberOfSideSetArrays()))

    for sideset in enabled_sidesets:
        if isinstance(sideset, int):
            name = reader.GetSideSetArrayName(sideset)
        elif isinstance(sideset, str):
            name = sideset
        else:
            msg = f'Could not parse sideset ID/name: {sideset} with type {type(sideset)}'  # type: ignore[unreachable]
            raise TypeError(msg)

        reader.SetSideSetArrayStatus(name, 1)

    reader.Update()
    return cast('pv.DataSet', wrap(reader.GetOutput()))


def read_grdecl(
    filename: str | Path,
    *,
    elevation: bool = True,
    other_keywords: Sequence[str] | None = None,
) -> ExplicitStructuredGrid:
    """Read a GRDECL file (``'.GRDECL'``).

    Parameters
    ----------
    filename : str | Path
        The path to the GRDECL file to read.

    elevation : bool, default: True
        If True, convert depths to elevations and flip grid along Z axis.

    other_keywords : sequence[str], optional
        Additional keywords to read that are ignored by default.

    Returns
    -------
    pyvista.ExplicitStructuredGrid
        Output explicit structured grid.

    Examples
    --------
    Read a ``'.GRDECL'`` file.

    >>> import pyvista as pv
    >>> grid = pv.read('file.GRDECL')  # doctest:+SKIP

    Unused keywords contained in the file are stored in :attr:`pyvista.DataObject.user_dict`:

    >>> grid.user_dict  # doctest:+SKIP
    {"MAPUNITS": ..., "GRIDUNIT": ..., ...}

    """
    if pv.version_info >= (0, 52):  # pragma: no cover
        msg = 'Remove this deprecated function private'
        raise RuntimeError(msg)
    msg = (
        '`read_grdecl` is deprecated and will be removed in a future version. '
        'Use `pyvista.read` or `pyvista.GRDECLReader` instead.'
    )
    warn_external(msg, PyVistaDeprecationWarning)
    return _read_grdecl(filename, elevation=elevation, other_keywords=other_keywords)


def _read_grdecl(
    filename: str | Path,
    *,
    elevation: bool = True,
    other_keywords: Sequence[str] | None = None,
) -> ExplicitStructuredGrid:
    property_keywords = (
        'ACTNUM',
        'COORD',
        'ZCORN',
        'PERMEABILITY',
        'PERMX',
        'PERMY',
        'PERMZ',
        'POROSITY',
        'PORO',
        'LAYERS',
        'ZONES',
    )

    # fmt: off
    # ruff: disable[E501]
    @overload
    def read_keyword(f: TextIO, *, split: Literal[True] = True, converter: type = ...) -> list[str]: ...
    @overload
    def read_keyword(f: TextIO, *, split: Literal[False] = False, converter: type = ...) -> str: ...
    @overload
    def read_keyword(f: TextIO, *, split: bool = ..., converter: type = ...) -> list[str]: ...
    # ruff: enable[E501]
    # fmt: on
    def read_keyword(
        f: TextIO,
        *,
        split: bool = True,
        converter: type | None = None,
    ) -> str | list[str]:
        """Read a keyword.

        Parameters
        ----------
        f : TextIO
            File buffer.

        split : bool, default: True
            If True, split strings.

        converter : callable, optional
            Function to apply to split strings.

        Returns
        -------
        output : list | str
            A list or a string.

        """
        out: list[str] = []

        while True:
            line = f.readline().strip()

            if line.endswith('/'):
                line = line[:-1].strip()

                if line:
                    end = True

                else:
                    break

            elif line.startswith('--') or not line:
                continue

            else:
                end = False

            if split:
                line_ = line.split()
                out += [converter(x) for x in line_] if converter is not None else line_

            else:
                out.append(line)

            if end:
                break

        if not split:
            return ' '.join(out)

        return out

    def read_buffer(
        f: TextIO, other_keywords: Sequence[str]
    ) -> tuple[dict[str, Any], Sequence[str]]:
        """Read a file buffer.

        Parameters
        ----------
        f : TextIO
            File buffer.

        other_keywords : sequence[str], optional
            Additional keywords to read that are ignored by default.

        Returns
        -------
        dict
            Dictionary of read keywords.

        sequence[str]
            Included file names.

        """
        keys: Sequence[str] = list(property_keywords) + list(other_keywords)
        keys = tuple(keys)

        keywords: dict[str, str | list[Any]] = {}
        includes = []

        for line in f:
            line_ = line.strip()

            if line_.startswith('MAPUNITS'):
                keywords['MAPUNITS'] = read_keyword(f, split=False).replace("'", '').strip()

            elif line_.startswith('MAPAXES'):
                keywords['MAPAXES'] = read_keyword(f, converter=float)

            elif line_.startswith('GRIDUNIT'):
                keywords['GRIDUNIT'] = read_keyword(f, split=False).replace("'", '').strip()

            elif line_.startswith('SPECGRID'):
                data = read_keyword(f)
                keywords['SPECGRID'] = [
                    int(data[0]),
                    int(data[1]),
                    int(data[2]),
                    int(data[3]),
                    data[4].strip(),
                ]

            elif line_.startswith('INCLUDE'):
                filename = read_keyword(f, split=False)
                includes.append(filename.replace("'", ''))

            elif line_.startswith(keys):
                key = line.split()[0]
                data = read_keyword(f)

                if key in property_keywords:
                    keywords[key] = []

                    for x in data:
                        if '*' in x:
                            size, new_x = x.split('*')
                            keywords[key] += int(size) * [float(new_x)]  # type: ignore[operator, ty:unsupported-operator]

                        else:
                            keywords[key].append(float(x))  # type: ignore[union-attr, ty:missing-union-attribute]

                else:
                    keywords[key] = data

        return keywords, includes

    def read_keywords(filename: str | Path, other_keywords: Sequence[str]) -> dict[str, Any]:
        """Read a GRDECL file and return its keywords.

        Parameters
        ----------
        filename : str | Path
            The path to the GRDECL file to read.

        other_keywords : sequence[str], optional
            Additional keywords to read that are ignored by default.

        Returns
        -------
        dict
            Dictionary of read keywords.

        """
        with Path.open(Path(filename)) as f:
            keywords, includes = read_buffer(f, other_keywords)

        if includes:
            path = Path(filename).parent

            for include in includes:
                with Path.open(path / include) as f:
                    keywords_, _ = read_buffer(f, other_keywords)

                keywords.update(keywords_)

        return keywords

    # Read keywords
    other_keywords = other_keywords or []
    keywords = read_keywords(filename, other_keywords)

    try:
        ni, nj, nk = keywords['SPECGRID'][:3]
        cylindric = keywords['SPECGRID'][4] == 'T'

        if cylindric:
            msg = 'Cylindric grids are not supported.'
            raise TypeError(msg)

    except KeyError:
        msg = "Unable to generate grid without keyword 'SPECGRID'."
        raise ValueError(msg)

    relative = False

    if 'GRIDUNIT' in keywords:
        grid_unit = keywords['GRIDUNIT'].lower()

        if not grid_unit.endswith('map'):
            try:
                cond1 = grid_unit.startswith(keywords['MAPUNITS'].lower())

                if not cond1:
                    warn_external(
                        'Unable to convert relative coordinates with different '
                        'grid and map units. Skipping conversion.',
                    )

            except KeyError:
                warn_external(
                    "Unable to convert relative coordinates without keyword 'MAPUNITS'. "
                    'Skipping conversion.',
                )
                cond1 = False

            try:
                origin = keywords['MAPAXES'][2:4]

            except KeyError:
                warn_external(
                    "Unable to convert relative coordinates without keyword 'MAPAXES'. "
                    'Skipping conversion.',
                )
                origin = None

            relative = cond1 and origin is not None

    # Pillars and Z corner points
    pillars = np.reshape(keywords['COORD'], ((ni + 1) * (nj + 1), 6), order='C')
    zcorners = np.reshape(keywords['ZCORN'], (2 * ni, 2 * nj, 2 * nk), order='F')

    # Convert depth to elevation
    if elevation:
        zcorners = -zcorners[..., ::-1]
        pillars[:, [2, 5]] *= -1.0
        pillars[:] = pillars[:, [3, 4, 5, 0, 1, 2]]

    # Shift relative to absolute units
    if relative:
        pillars[:, [0, 3]] += origin[0]
        pillars[:, [1, 4]] += origin[1]

    # Interpolate X and Y corner points
    xcorners = np.empty_like(zcorners)
    ycorners = np.empty_like(zcorners)

    for i, j in itertools.product(range(2 * ni), range(2 * nj)):
        ip = np.ravel_multi_index(((i + 1) // 2, (j + 1) // 2), (ni + 1, nj + 1), order='F')
        z = pillars[ip, [2, 5]]
        xcorners[i, j] = np.interp(zcorners[i, j], z, pillars[ip, [0, 3]])
        ycorners[i, j] = np.interp(zcorners[i, j], z, pillars[ip, [1, 4]])

    # Generate explicit structured grid
    dims = ni + 1, nj + 1, nk + 1
    corners = np.column_stack(
        (
            xcorners.ravel(order='F'),
            ycorners.ravel(order='F'),
            zcorners.ravel(order='F'),
        )
    )
    grid = pv.ExplicitStructuredGrid(dims, corners)

    # Add property data
    for key in property_keywords:
        if key in {'ACTNUM', 'COORD', 'ZCORN'}:
            continue

        if key in keywords:
            v = keywords[key]

            if elevation:
                v = np.reshape(v, (ni, nj, nk), order='F')
                v = v[..., ::-1].ravel(order='F')

            grid[key] = v

    # Active cells
    if 'ACTNUM' in keywords:
        active = np.array(keywords['ACTNUM']) > 0.0
        grid.hide_cells(~active, inplace=True)

    # Store unused keywords in user dict
    grid.user_dict = {k: v for k, v in keywords.items() if k not in property_keywords}

    return grid


# unused; the shims exist solely to keep the import path callable while always
# raising. They must accept any historical call signature unchanged.
def read_pickle(*args: Any, **kwargs: Any) -> Never:  # noqa: ARG001  # numpydoc ignore=PR01
    """Raise :class:`ValueError`—pickle is not a supported mesh file format.

    This shim is kept only for backwards-compatible import paths. See
    the module-level refusal message for migration guidance. PyVista
    still supports Python's pickle protocol for cross-process
    serialization via ``DataObject.__getstate__`` /
    ``DataObject.__setstate__``; only the file-format API is removed.
    """
    _raise_pickle_removed()


def save_pickle(*args: Any, **kwargs: Any) -> Never:  # noqa: ARG001  # numpydoc ignore=PR01
    """Raise :class:`ValueError`—pickle is not a supported mesh file format.

    See :func:`read_pickle`.
    """
    _raise_pickle_removed()


def is_meshio_mesh(obj: object) -> bool:
    """Test if passed object is an instance of :class:`meshio.Mesh`.

    Parameters
    ----------
    obj : object
        Any object.

    Returns
    -------
    bool
        ``True`` if ``obj`` is a :class:`meshio.Mesh`.

    """
    try:
        import meshio  # noqa: PLC0415

        return isinstance(obj, meshio.Mesh)
    except ImportError:
        return False


def is_trimesh_mesh(obj: object) -> bool:
    """Test if passed object is an instance of :class:`trimesh.Trimesh`.

    .. versionadded:: 0.47

    Parameters
    ----------
    obj : object
        Any object.

    Returns
    -------
    bool
        ``True`` if ``obj`` is a :class:`trimesh.Trimesh`.

    """
    try:
        import trimesh  # noqa: PLC0415

        return isinstance(obj, trimesh.Trimesh)
    except ImportError:
        return False


def from_meshio(mesh: meshio.Mesh) -> UnstructuredGrid:
    """Convert a ``meshio`` mesh instance to a PyVista mesh.

    Parameters
    ----------
    mesh : meshio.Mesh
        A mesh instance from the ``meshio`` library.

    Returns
    -------
    pyvista.UnstructuredGrid
        A PyVista unstructured grid representation of the input ``meshio`` mesh.

    Raises
    ------
    ImportError
        If the appropriate version of ``meshio`` library is not found.

    """
    try:  # meshio<5.0 compatibility
        from meshio.vtk._vtk import meshio_to_vtk_type  # type: ignore[ty:import-not-found]  # noqa: PLC0415
        from meshio.vtk._vtk import vtk_type_to_numnodes  # type: ignore[ty:import-not-found]  # noqa: PLC0415
    except ImportError:  # pragma: no cover
        from meshio._vtk_common import meshio_to_vtk_type  # noqa: PLC0415
        from meshio.vtk._vtk_42 import vtk_type_to_numnodes  # noqa: PLC0415

    if len(mesh.cells) == 0:
        # Empty mesh
        grid = pv.UnstructuredGrid()
        if mesh.points.size > 0:
            grid.points = mesh.points
        return grid

    # Extract cells from meshio.Mesh object
    cells = []
    cell_type = []
    for c in mesh.cells:
        if c.type.startswith('polyhedron'):
            vtk_type = meshio_to_vtk_type['polyhedron']

            for cell in c.data:
                connectivity = [len(cell)]
                for face in cell:
                    connectivity += [len(face), *face]

                connectivity.insert(0, len(connectivity))
                cells.append(connectivity)

        else:
            vtk_type = meshio_to_vtk_type[c.type]
            numnodes = vtk_type_to_numnodes[vtk_type]
            if numnodes == -1:
                # Count nodes in each cell
                fill_values = np.array([[len(data)] for data in c.data], dtype=c.data.dtype)  # type: ignore[union-attr, ty:missing-union-attribute]
            else:
                fill_values = np.full((len(c.data), 1), numnodes, dtype=c.data.dtype)  # type: ignore[union-attr, ty:missing-union-attribute]
            cells.append(np.hstack((fill_values, c.data)).ravel())  # type: ignore[arg-type]

        cell_type += [vtk_type] * len(c.data)

    # Convert cell sets to cell data
    if mesh.cell_sets:
        mesh.cell_sets_to_data()

    # Extract cell data from meshio.Mesh object
    cell_data = {k: np.concatenate(v) for k, v in mesh.cell_data.items()}

    # Create pyvista.UnstructuredGrid object
    points = mesh.points

    # Convert to 3D if points are 2D
    if points.shape[1] == 2:
        zero_points = np.zeros((len(points), 1), dtype=points.dtype)
        points = np.hstack((points, zero_points))

    grid = pv.UnstructuredGrid(
        np.concatenate(cells).astype(pv.ID_TYPE, copy=False),
        np.array(cell_type),
        np.array(points, np.float64),
    )

    # Set point data
    grid.point_data.update({k: np.array(v, np.float64) for k, v in mesh.point_data.items()})

    # Set cell data
    grid.cell_data.update(cell_data)

    # Call datatype-specific post-load processing
    grid._post_file_load_processing()

    return grid


def to_meshio(mesh: DataSet) -> meshio.Mesh:
    """Convert a PyVista mesh to a ``meshio`` mesh instance.

    .. versionadded:: 0.45

    Parameters
    ----------
    mesh : pyvista.DataSet
        Any PyVista mesh/spatial data type.

    Returns
    -------
    meshio.Mesh
        A mesh instance from the ``meshio`` library.

    Raises
    ------
    ImportError
        If the meshio package is not installed.

    See Also
    --------
    from_meshio, read_meshio, save_meshio, :func:`~pyvista.wrap`

    Examples
    --------
    Convert a pyvista sphere to a ``meshio`` mesh instance.

    >>> import meshio
    >>> import pyvista as pv
    >>> sphere = pv.Sphere()
    >>> mesh = pv.to_meshio(sphere)

    """
    try:
        import meshio  # noqa: PLC0415

    except ImportError:  # pragma: no cover
        msg = 'To use this feature install meshio with:\n\npip install meshio'
        raise ImportError(msg)

    try:  # for meshio<5.0 compatibility
        from meshio.vtk._vtk import vtk_to_meshio_type  # type: ignore[ty:import-not-found]  # noqa: PLC0415

    except (ImportError, AttributeError):  # pragma: no cover
        from meshio._vtk_common import vtk_to_meshio_type  # noqa: PLC0415

    # Cast to unstructured grid
    mesh = mesh if isinstance(mesh, pv.UnstructuredGrid) else mesh.cast_to_unstructured_grid()
    mesh = (
        mesh.extract_cells(mesh.cell_data['vtkGhostType'] == 0)
        if 'vtkGhostType' in mesh.cell_data
        else mesh
    )
    if mesh.is_empty:
        return meshio.Mesh(mesh.points, [])

    vtk_celltypes = mesh.celltypes
    connectivity = mesh.cell_connectivity

    # Generate polyhedral cell faces if any
    def split(arr: NDArray[np.signedinteger]) -> list[NDArray[np.signedinteger]]:
        i = 0
        offsets: list[int] = [0]

        while i < len(arr):
            offsets.append(int(arr[i]) + 1)
            i += offsets[-1]

        offsets_ = np.cumsum(offsets)

        return [arr[i1 + 1 : i2] for i1, i2 in itertools.pairwise(offsets_)]

    polyhedron_faces = split(mesh.polyhedron_faces)

    if polyhedron_faces:
        polyhedron_locations = split(mesh.polyhedron_face_locations)
        polyhedral_cell_faces: list[list[NDArray[np.signedinteger]]] = [
            [polyhedron_faces[face] for face in cell] for cell in polyhedron_locations
        ]

    # Single cell type (except POLYGON and POLYHEDRON)
    cells: list[tuple[str, Any]]
    if vtk_celltypes.min() == vtk_celltypes.max() and vtk_celltypes[0] not in {
        pv.CellType.POLYGON,
        pv.CellType.POLYHEDRON,
    }:
        vtk_celltype = vtk_celltypes[0]
        cell_ids = connectivity.reshape((mesh.n_cells, connectivity.size // mesh.n_cells))

        if vtk_celltype == pv.CellType.PIXEL:
            cell_ids = cell_ids[:, [0, 1, 3, 2]]
            celltype = 'quad'

        elif vtk_celltype == pv.CellType.VOXEL:
            cell_ids = cell_ids[:, [0, 1, 3, 2, 4, 5, 7, 6]]
            celltype = 'hexahedron'

        else:
            celltype = vtk_to_meshio_type[vtk_celltype]

        cells = [(celltype, cell_ids)]

    # Mixed cell types
    else:
        cells = []
        offset = mesh.cell_offsets

        for i, (i1, i2, vtk_celltype) in enumerate(
            zip(offset[:-1], offset[1:], vtk_celltypes, strict=False)
        ):
            cell: Any = connectivity[i1:i2]

            if vtk_celltype == pv.CellType.POLYHEDRON:
                celltype = f'polyhedron{len(cell)}'
                cell = polyhedral_cell_faces[i]

            # Handle the missing voxel key (11) in vtk_to_meshio_type
            elif vtk_celltype == pv.CellType.VOXEL:
                celltype = 'hexahedron'
                cell = cell[[0, 1, 3, 2, 4, 5, 7, 6]]

            # Handle the missing "pixel" key in meshio._mesh.topological_dimension
            elif vtk_celltype == pv.CellType.PIXEL:
                celltype = 'quad'
                cell = cell[[0, 1, 3, 2]]

            else:
                celltype = (
                    f'polygon{len(cell)}'
                    if vtk_celltype == pv.CellType.POLYGON
                    else vtk_to_meshio_type[vtk_celltype]  # type: ignore[ty:invalid-argument-type]
                )

            if len(cells) > 0 and cells[-1][0] == celltype:
                cells[-1][1].append(cell)

            else:
                cells.append((celltype, [cell]))

        cells = [
            (celltype if not celltype.startswith('polygon') else 'polygon', celldata)
            for celltype, celldata in cells
        ]

    # Point data
    point_data = {k.replace(' ', '_'): v for k, v in mesh.point_data.items()}

    # Cell data
    vtk_cell_data = mesh.cell_data
    indices = np.insert(np.cumsum([len(c[1]) for c in cells]), 0, 0)
    cell_data = {
        k.replace(' ', '_'): [v[i1:i2] for i1, i2 in itertools.pairwise(indices)]
        for k, v in vtk_cell_data.items()
    }

    return meshio.Mesh(mesh.points, cells, point_data=point_data, cell_data=cell_data)  # type: ignore[arg-type, ty:invalid-argument-type]


def read_meshio(filename: str | Path, file_format: str | None = None) -> UnstructuredGrid:
    """Read any mesh file using meshio.

    Parameters
    ----------
    filename : str
        The name of the file to read. It should include the file extension.
    file_format : str, optional
        The format of the file to read. If not provided, the file format will
        be inferred from the file extension.

    Returns
    -------
    UnstructuredGrid
        The mesh read from the file.

    Raises
    ------
    ImportError
        If the meshio package is not installed.

    """
    try:
        import meshio  # noqa: PLC0415
    except ImportError:  # pragma: no cover
        msg = 'To use this feature install meshio with:\n\npip install meshio'
        raise ImportError(msg)

    # Make sure relative paths will work
    filename = Path(filename).expanduser().resolve()
    # Read mesh file
    mesh = meshio.read(filename, file_format)
    return from_meshio(mesh)


def save_meshio(
    filename: str | Path, mesh: DataSet, file_format: str | None = None, **kwargs
) -> None:
    """Save mesh to file using meshio.

    Parameters
    ----------
    filename : str
        Filename to save the mesh to.

    mesh : pyvista.DataSet
        Any PyVista mesh/spatial data type.

    file_format : str, optional
        File type for meshio to save. For example ``'.bdf'``. This
        is normally inferred from the extension but this can be
        overridden.

    **kwargs : dict, optional
        Additional keyword arguments. See
        ``meshio.Mesh.write`` for more details.

    Examples
    --------
    Save a pyvista sphere to a Abaqus data file.

    >>> import meshio
    >>> import pyvista as pv
    >>> sphere = pv.Sphere()
    >>> pv.save_meshio('mymesh.inp', sphere)  # doctest:+SKIP

    """
    # Make sure relative paths will work
    filename = Path(filename).expanduser().resolve()

    # Save using meshio
    to_meshio(mesh).write(filename, file_format=file_format, **kwargs)


def _process_filename(filename: str | Path) -> Path:
    return Path(filename).expanduser().resolve()


def _try_imageio_imread(filename: str | Path) -> imageio.core.util.Array:
    """Attempt to read a file using ``imageio.imread``.

    Parameters
    ----------
    filename : str, Path
        Name of the file to read using ``imageio``.

    Returns
    -------
    imageio.core.util.Array
        Image read from ``imageio``.

    Raises
    ------
    ModuleNotFoundError
        Raised when ``imageio`` is not installed when attempting to read
        ``filename``.

    """
    try:
        from imageio.v2 import imread  # type: ignore[ty:import-not-found]  # noqa: PLC0415
    except ModuleNotFoundError:  # pragma: no cover
        msg = (
            'Problem reading the image with VTK. Install imageio to try to read the '
            'file using imageio with:\n\n'
            '   pip install imageio'
        )
        raise ModuleNotFoundError(msg) from None

    return imread(filename)


def _validate_pass_data(pass_data: _PassDataOptions) -> tuple[bool, bool, bool]:
    pass_point_data = pass_cell_data = pass_field_data = False
    if pass_data is True:
        pass_point_data = pass_cell_data = pass_field_data = True
    elif pass_data:
        if isinstance(pass_data, str):
            if pass_data == 'point':
                pass_point_data = True
            elif pass_data == 'cell':
                pass_cell_data = True
            elif pass_data == 'field':
                pass_field_data = True
        elif isinstance(pass_data, Sequence):
            if 'point' in pass_data:
                pass_point_data = True
            if 'cell' in pass_data:
                pass_cell_data = True
            if 'field' in pass_data:
                pass_field_data = True

    if not (pass_point_data or pass_cell_data or pass_field_data) and pass_data is not False:
        # Input is not valid
        allowed = [True, False, 'point', 'cell', 'field']
        _validation.check_contains(allowed, must_contain=pass_data, name='pass_data')

    return pass_point_data, pass_cell_data, pass_field_data


def _as_arrays(attributes: Mapping[str, object]) -> dict[str, NDArray[Any]]:
    """Return the attribute mapping with every value as an array."""
    return {name: np.asarray(value) for name, value in attributes.items()}


def from_trimesh(
    mesh: trimesh.Trimesh, *, pass_data: _PassDataOptions = True
) -> PolyData:  # numpydoc ignore=RT01
    """Convert a Trimesh mesh to a PyVista mesh.

    - ``vertex_attributes`` are stored as point data.
    - ``face_attributes`` are stored as cell data.
    - ``metadata`` is stored as field data: NumPy arrays are stored directly as field data
      arrays, and any other metadata (for example, strings or lists) is stored in the
      :attr:`~pyvista.DataObject.user_dict`.

    .. note::

        No copies of point, cell, or data arrays are made. Use :meth:`~pyvista.DataObject.copy`
        after converting to avoid any side effects.

    .. versionadded:: 0.47

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Trimesh object to convert.

    pass_data : bool | str | sequence[str], default: True
        Pass point, cell, and/or field data from the Trimesh object. All data is passed by default.
        Set this to ``'point'``, ``'cell'``, ``'field'`` or any combination thereof to only pass
        specific fields.

    See Also
    --------
    to_trimesh, from_meshio, :func:`~pyvista.wrap`

    """
    try:
        import trimesh  # noqa: PLC0415
    except ImportError:  # pragma: no cover
        msg = 'To use this feature install trimesh with:\n\npip install trimesh'
        raise ImportError(msg)
    else:
        _validation.check_instance(mesh, trimesh.Trimesh, name='mesh')

    # Trimesh doesn't pad faces; reshaping gives an empty face array its (0, 3) shape
    polydata = pv.PolyData.from_regular_faces(
        mesh.vertices, faces=mesh.faces.reshape((-1, 3)), deep=False
    )

    pass_point_data, pass_cell_data, pass_field_data = _validate_pass_data(pass_data)

    if pass_point_data:
        # Set texture coordinates
        if (
            hasattr(visual := mesh.visual, 'uv')
            and visual is not None
            and (uv := visual.uv) is not None
        ):
            polydata.active_texture_coordinates = uv  # type: ignore[ty:invalid-assignment]
        polydata.point_data.update(_as_arrays(mesh.vertex_attributes), copy=False)

    if pass_cell_data:
        polydata.cell_data.update(_as_arrays(mesh.face_attributes), copy=False)

    if pass_field_data:
        for key, val in mesh.metadata.items():
            if isinstance(val, np.ndarray):
                polydata.field_data[key] = val
            else:
                try:
                    json.dumps(val)
                except TypeError:
                    msg = (
                        f'Unable to store metadata key {key!r} with value type {type(val)}.\n'
                        f'Only NumPy arrays or JSON-serializable values are supported.'
                    )
                    warn_external(msg)
                else:
                    polydata.user_dict[key] = val

    return polydata


def to_trimesh(  # numpydoc ignore=RT01
    mesh: DataSet,
    *,
    triangulate: bool = False,
    pass_data: _PassDataOptions = True,
) -> trimesh.Trimesh:
    """Convert a PyVista mesh to a Trimesh mesh.

    - Point data is stored as ``vertex_attributes``.
    - Cell data is stored as ``face_attributes``.
    - Field data is stored as ``metadata``. Any :attr:`~pyvista.DataObject.user_dict` keys
      are stored directly as metadata.

    .. note::

        No copies of point, cell, or data arrays are made. Use :meth:`~pyvista.DataObject.copy`
        before converting to avoid any side effects.

    .. versionadded:: 0.47

    Parameters
    ----------
    mesh : DataSet
        Dataset to convert.

    triangulate : bool, default: False
        Triangulate the mesh before conversion. If the mesh has 3D cells, the mesh's surface
        is extracted. All 2D polygonal cells are triangulated as required, and all 0D and 1D
        cells or any unused points are ignored.

    pass_data : bool | str | sequence[str], default: True
        Pass point, cell, and/or field data to the Trimesh object. All data is passed by default.
        Set this to ``'point'``, ``'cell'``, ``'field'`` or any combination thereof to only pass
        specific fields.

    See Also
    --------
    from_trimesh, to_meshio, :func:`~pyvista.wrap`

    """
    try:
        import trimesh  # noqa: PLC0415
        from trimesh.visual import TextureVisuals  # noqa: PLC0415
    except ImportError:  # pragma: no cover
        msg = 'To use this feature install trimesh with:\n\npip install trimesh'
        raise ImportError(msg)

    _validation.check_instance(mesh, pv.DataSet, name='mesh')

    if isinstance(mesh, pv.PolyData):
        is_all_triangles = mesh.is_all_triangles
    elif isinstance(mesh, pv.UnstructuredGrid):
        is_all_triangles = mesh.distinct_cell_types == {pv.CellType.TRIANGLE}
    elif mesh.is_empty:
        is_all_triangles = True
    else:
        is_all_triangles = False

    if not is_all_triangles and not triangulate:
        msg = (
            'Mesh must be all triangles to convert to Trimesh object.\n'
            'Use `triangulate=True` to automatically convert to a triangle surface mesh.'
        )
        raise pv.NotAllTrianglesError(msg)

    surf = (
        mesh
        if isinstance(mesh, pv.PolyData)
        else mesh.extract_surface(algorithm=None, pass_pointid=False, pass_cellid=False)
    )
    surf = surf if is_all_triangles else surf.triangulate()

    pass_point_data, pass_cell_data, pass_field_data = _validate_pass_data(pass_data)

    if pass_point_data:
        vertex_attributes = dict((point_data := mesh.point_data).items())
        vertex_normals = vertex_attributes.pop(point_data.active_normals_name, None)  # type: ignore[arg-type]
        # Store texture coordinates
        texture_coordinates = vertex_attributes.pop(
            point_data.active_texture_coordinates_name,  # type: ignore[arg-type]
            None,
        )
        visual = (
            TextureVisuals(uv=texture_coordinates) if texture_coordinates is not None else None
        )
    else:
        vertex_attributes = None
        vertex_normals = None
        visual = None

    if pass_cell_data:
        face_attributes = dict((cell_data := mesh.cell_data).items())
        face_normals = face_attributes.pop(cell_data.active_normals_name, None)  # type: ignore[arg-type]
    else:
        face_attributes = None
        face_normals = None

    if pass_field_data:
        metadata = dict(mesh.field_data.items())
        if USER_DICT_KEY in metadata.keys():
            metadata.pop(USER_DICT_KEY)
            metadata.update(mesh.user_dict)
    else:
        metadata = None

    return trimesh.Trimesh(
        vertices=surf.points,
        faces=surf.regular_faces,
        vertex_normals=vertex_normals,
        face_normals=face_normals,
        face_attributes=face_attributes,  # type: ignore[arg-type, ty:invalid-argument-type]
        vertex_attributes=vertex_attributes,  # type: ignore[arg-type, ty:invalid-argument-type]
        metadata=metadata,
        visual=visual,
        process=False,
    )
