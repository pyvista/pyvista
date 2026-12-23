"""A set of common filters that can be applied to any DataSet or MultiBlock."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from collections.abc import Sized
import copy as copylib
from dataclasses import InitVar
from dataclasses import dataclass
from dataclasses import fields
from enum import IntEnum
import functools
import itertools
import math
import re
import reprlib
from typing import TYPE_CHECKING
from typing import Any
from typing import Generic
from typing import Literal
from typing import NamedTuple
from typing import NoReturn
from typing import TypeVar
from typing import cast
from typing import get_args
from typing import overload
import warnings

import numpy as np
import pyvista_validation as _validation

import pyvista as pv
from pyvista import _vtk
from pyvista._version import _is_deprecation_due
from pyvista._version import version_info
from pyvista._warn_external import warn_external
from pyvista.core._typing_core import _DataSetOrMultiBlockType
from pyvista.core.celltype import CellType
from pyvista.core.errors import AmbiguousDataError
from pyvista.core.errors import DeprecationError
from pyvista.core.errors import MissingDataError
from pyvista.core.errors import PointSetDimensionReductionError
from pyvista.core.errors import PointSetNotSupported
from pyvista.core.errors import PyVistaDeprecationWarning
from pyvista.core.errors import VTKVersionError
from pyvista.core.filters import _get_output
from pyvista.core.filters import _match_points_dtype
from pyvista.core.filters import _points_dtype
from pyvista.core.filters import _raise_if_pointset
from pyvista.core.filters import _update_alg
from pyvista.core.utilities._cell_lengths import _cell_length_percentile
from pyvista.core.utilities._reflection import _AXIS_ALIGNED_TYPES
from pyvista.core.utilities._reflection import _align_voxels_and_pixels
from pyvista.core.utilities._reflection import _mirror_cells
from pyvista.core.utilities._reflection import _mirror_structured
from pyvista.core.utilities._reflection import _reorder_corners
from pyvista.core.utilities._reflection import _reorder_structured_arrays
from pyvista.core.utilities._reflection import _replace_cells
from pyvista.core.utilities._reflection import _warn_off_axis_cells
from pyvista.core.utilities._reflection import _warn_reflected_strips
from pyvista.core.utilities.helpers import _NormalsLiteral
from pyvista.core.utilities.helpers import _validate_plane_origin_and_normal
from pyvista.core.utilities.helpers import generate_plane
from pyvista.core.utilities.helpers import wrap
from pyvista.core.utilities.misc import _NoNewAttrMixin
from pyvista.core.utilities.misc import _reciprocal
from pyvista.core.utilities.misc import abstract_class
from pyvista.core.utilities.reader import _mesh_types
from pyvista.core.utilities.transform import Transform

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import ClassVar
    from typing import Self

    from numpy.typing import NDArray

    from pyvista import DataSet
    from pyvista import DataSetAttributes
    from pyvista import Grid
    from pyvista import ImageData
    from pyvista import MultiBlock
    from pyvista import PartitionedDataSet
    from pyvista import PointSet
    from pyvista import PolyData
    from pyvista import RectilinearGrid
    from pyvista import UnstructuredGrid
    from pyvista import pyvista_ndarray
    from pyvista.core._typing_core import RotationLike
    from pyvista.core._typing_core import TransformLike
    from pyvista.core._typing_core import VectorLikeFloat
    from pyvista.core._typing_core import VectorLikeInt
    from pyvista.core._typing_core import _DataSetType
    from pyvista.core._typing_core import _GenericT
    from pyvista.core._typing_core import _MultiBlockType
    from pyvista.core._typing_core import _OutputDataObject
    from pyvista.core._typing_core import _OutputDataSet
    from pyvista.core._typing_core._dataset_types import _UnstructuredGridType
    from pyvista.core.utilities.arrays import CellLiteral
    from pyvista.core.utilities.arrays import PointLiteral
    from pyvista.core.utilities.cell_quality import _CellQualityLiteral

    _MeshType_co = TypeVar('_MeshType_co', DataSet, MultiBlock, covariant=True)
    _T = TypeVar('_T')
    _RectilinearComponents = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.intp]]


def _rectilinear_transform_components(
    transform: Transform,
) -> _RectilinearComponents:
    """Return the translation, scale, and axis order of a transform a grid can represent."""
    # Follow similar decomposition performed by ImageData.index_to_physical_matrix
    T, R, N, S, K = transform.decompose()

    if not np.allclose(K, np.eye(3)):
        msg = (
            'The transformation has a shear component which is not supported by '
            'RectilinearGrid.\nCast to StructuredGrid first to support shear '
            'transformations, or use `Transform.decompose()`\nto remove this component.'
        )
        raise ValueError(msg)

    # A rotation is representable if it maps each axis onto an axis, i.e. if it is a
    # signed permutation matrix
    axes = np.argmax(np.abs(R), axis=1)
    signs = np.sign(R[np.arange(3), axes])
    permutation = np.zeros((3, 3))
    permutation[np.arange(3), axes] = signs
    if not np.allclose(R, permutation):
        msg = (
            'The transformation has a rotation component which is not axis-aligned and is '
            'not\nsupported by RectilinearGrid. Cast to StructuredGrid first to fully '
            'support rotations,\nor use `Transform.decompose()` to remove this component.'
        )
        raise ValueError(msg)

    # Lump the scale, the reflection, and any reflection from the rotation together
    return T, signs * (S * N)[axes], axes


def _transform_vector_names(
    point_data: DataSetAttributes,
    cell_data: DataSetAttributes,
    shape: tuple[int, int],
    *,
    all_vectors: bool,
) -> tuple[list[str | None], list[str | None]]:
    """Return the point and cell array names which the transform filter treats as vectors."""
    if all_vectors:
        n_points, n_cells = shape
        return (
            [name for name, data in point_data.items() if data.shape == (n_points, 3)],
            [name for name, data in cell_data.items() if data.shape == (n_cells, 3)],
        )
    return (
        [point_data.active_vectors_name, point_data.active_normals_name],
        [cell_data.active_vectors_name, cell_data.active_normals_name],
    )


def _has_arrays_to_transform(
    point_vectors: list[str | None], cell_vectors: list[str | None]
) -> bool:
    """Return whether the transform filter has any array to transform."""
    return any(name is not None for name in (*point_vectors, *cell_vectors))


def _convert_transform_input_to_float(
    dataset: DataSet,
    vectors: Sequence[tuple[DataSetAttributes, list[str | None]]],
    dtype: np.dtype[Any],
) -> bool:
    """Convert a dataset's integer points and named vector arrays to float, in place."""
    converted = False
    # A grid's points are computed from its structure and are always float
    if not isinstance(dataset, pv.Grid):
        points = dataset.points
        if not np.issubdtype(points.dtype, np.floating):
            dataset.points = points.astype(dtype)
            converted = True
    for attributes, names in vectors:
        for name in names:
            if name is None:
                continue
            array = attributes[name]
            if not np.issubdtype(array.dtype, np.floating):
                attributes[name] = array.astype(dtype)
                converted = True
    return converted


def _copy_transformed_arrays(output: DataSet, filtered: DataSet, *, copy: bool) -> None:
    """Copy the point, cell, and field arrays the transform filter produced."""
    output.point_data.update(filtered.point_data, copy=copy)
    output.cell_data.update(filtered.cell_data, copy=copy)
    output.field_data.update(filtered.field_data, copy=copy)
    # DataSetAttributes.update copies arrays without marking any of them active
    _copy_active_attributes(filtered, output)


def _orient_image_structure(output: ImageData, dataset: ImageData, transform: Transform) -> None:
    """Give an image the structure of another, oriented by a transformation."""
    # vtkTransformFilter returns a StructuredGrid, so the structure is transformed here
    output.copy_structure(dataset)
    matrix = Transform(output.index_to_physical_matrix).compose(transform).matrix
    output.index_to_physical_matrix = matrix


def _transform_rectilinear_axes(
    output: RectilinearGrid,
    dataset: RectilinearGrid,
    components: _RectilinearComponents,
) -> None:
    """Set a grid's axes to another grid's, permuted, scaled, and translated."""
    # vtkTransformFilter returns a StructuredGrid, so the axes are transformed here instead
    translation, scale, axes = components
    coordinates = (dataset.x, dataset.y, dataset.z)
    transformed = [
        coordinates[axis] * factor + offset
        for axis, factor, offset in zip(axes, scale, translation, strict=True)
    ]
    # A negative scale descends, which cell locators do not support, so reverse those axes
    output.x, output.y, output.z = (
        array[::-1] if factor < 0 else array
        for array, factor in zip(transformed, scale, strict=True)
    )


class _CellStatusTuple(NamedTuple):
    """Value and documentation of a cell status flag."""

    value: int
    doc: str


_VTK_CELL_STATUS_INFO = {
    # VTK bits, values match vtkCellStatus
    'VALID': _CellStatusTuple(
        value=0x00,
        doc='Cell is valid and has no issues.',
    ),
    'WRONG_NUMBER_OF_POINTS': _CellStatusTuple(
        value=0x01,
        doc='Cell does not have the minimum number of points needed to describe it.',
    ),
    'INTERSECTING_EDGES': _CellStatusTuple(
        value=0x02,
        doc='2D cell has two edges that intersect.',
    ),
    'INTERSECTING_FACES': _CellStatusTuple(
        value=0x04,
        doc='3D cell has two faces that intersect.',
    ),
    'NON_CONTIGUOUS_EDGES': _CellStatusTuple(
        value=0x08,
        doc="2D cell's perimeter edges are not contiguous.",
    ),
    'NON_CONVEX': _CellStatusTuple(
        value=0x10,
        doc='2D or 3D cell is not convex.',
    ),
    'INVERTED_FACES': _CellStatusTuple(
        value=0x20,
        doc='Cell faces do not point in the direction required by its :class:`~pyvista.CellType`.',
    ),
    'NON_PLANAR_FACES': _CellStatusTuple(
        value=0x40,
        doc='Vertices for a face do not all lie in the same plane.',
    ),
    'DEGENERATE_FACES': _CellStatusTuple(
        value=0x80,
        doc='Faces collapse to a line or a point through repeated collocated vertices.',
    ),
    'COINCIDENT_POINTS': _CellStatusTuple(
        value=0x100,
        doc='Cell has duplicate coordinates or repeated use of the same connectivity entry.',
    ),
}

# VTK cell validator uses a 16-bit status field.
# PyVista extends this to 32 bits by using the upper 16 bits.
_BIT_SHIFT = 16
_PYVISTA_CELL_STATUS_INFO = {
    'INVALID_POINT_REFERENCES': _CellStatusTuple(
        value=0x01 << _BIT_SHIFT,
        doc="Cell references points outside the mesh's :class:`~pyvista.DataSet.points` array.",
    ),
    'ZERO_SIZE': _CellStatusTuple(
        value=0x02 << _BIT_SHIFT,
        doc='1D, 2D, or 3D cell has zero length, area, or volume, respectively.',
    ),
    'NEGATIVE_SIZE': _CellStatusTuple(
        value=0x10 << _BIT_SHIFT,
        doc='1D, 2D, or 3D cell has negative length, area, or volume, respectively.',
    ),
}


class CellStatus(IntEnum):
    """Cell status bits used by :meth:`~pyvista.DataObjectFilters.cell_validator`.

    Most cell status values are used by :vtk:`vtkCellValidator` directly. Additional
    PyVista-exclusive values are also included.

    """

    # VTK bits
    VALID = _VTK_CELL_STATUS_INFO['VALID']
    WRONG_NUMBER_OF_POINTS = _VTK_CELL_STATUS_INFO['WRONG_NUMBER_OF_POINTS']
    INTERSECTING_EDGES = _VTK_CELL_STATUS_INFO['INTERSECTING_EDGES']
    INTERSECTING_FACES = _VTK_CELL_STATUS_INFO['INTERSECTING_FACES']
    NON_CONTIGUOUS_EDGES = _VTK_CELL_STATUS_INFO['NON_CONTIGUOUS_EDGES']
    NON_CONVEX = _VTK_CELL_STATUS_INFO['NON_CONVEX']
    INVERTED_FACES = _VTK_CELL_STATUS_INFO['INVERTED_FACES']
    NON_PLANAR_FACES = _VTK_CELL_STATUS_INFO['NON_PLANAR_FACES']
    DEGENERATE_FACES = _VTK_CELL_STATUS_INFO['DEGENERATE_FACES']
    COINCIDENT_POINTS = _VTK_CELL_STATUS_INFO['COINCIDENT_POINTS']

    # PyVista bits
    INVALID_POINT_REFERENCES = _PYVISTA_CELL_STATUS_INFO['INVALID_POINT_REFERENCES']
    ZERO_SIZE = _PYVISTA_CELL_STATUS_INFO['ZERO_SIZE']
    NEGATIVE_SIZE = _PYVISTA_CELL_STATUS_INFO['NEGATIVE_SIZE']

    def __new__(cls, value: int, _doc: str) -> Self:
        """Override method to include member documentation."""
        obj = int.__new__(cls, value)
        obj._value_ = value
        obj.__doc__ = _doc
        return obj


class _SENTINEL:
    """Sentinel marking an argument the caller did not give."""


_ExtractSurfaceOptions = Literal['geometry', 'dataset_surface', None]  # noqa: PYI061

_NestedStrings = str | Sequence['_NestedStrings']

_ActionOptions = Literal['warn', 'error']
_ReportBodyOptions = Literal['fields', 'message']
_DataFields = Literal[
    'cell_data_wrong_length',
    'point_data_wrong_length',
]
_PointFields = Literal[
    'non_finite_points',
    'unused_points',
]
_CellFields = Literal[
    'coincident_points',
    'degenerate_faces',
    'intersecting_edges',
    'intersecting_faces',
    'invalid_point_references',
    'inverted_faces',
    'negative_size',
    'non_contiguous_edges',
    'non_convex',
    'non_planar_faces',
    'wrong_number_of_points',
    'zero_size',
]
_MemorySafeFields = Literal[
    'cell_data_wrong_length',
    'invalid_point_references',
    'point_data_wrong_length',
]
_DefaultFieldGroups = Literal['data', 'points', 'cells']
_OtherFieldGroups = Literal['memory_safe']


class _MeshValidator(Generic[_DataSetOrMultiBlockType]):
    """Run the mesh validation checks and build the report.

    Parameters
    ----------
    mesh : DataSet | MultiBlock
        Mesh to validate.

    validation_fields : str | sequence[str], optional
        Fields to validate. All supported fields are validated by default.

    exclude_fields : str | sequence[str], optional
        Fields to leave out of the validation.

    name : str, optional
        Name to use in the report and error messages.

    **cell_validator_kwargs : dict, optional
        Keyword arguments passed to
        :meth:`~pyvista.DataObjectFilters.cell_validator`.


    """

    _allowed_data_fields = get_args(_DataFields)
    _allowed_point_fields = get_args(_PointFields)
    _allowed_cell_fields = get_args(_CellFields)
    _allowed_field_groups = (*get_args(_DefaultFieldGroups), *get_args(_OtherFieldGroups))

    # Define variables to output that may be colorized
    _SECTION_HEADINGS: ClassVar[set[str]] = set()
    _NORMALIZED_MESSAGE_FIELD_NAMES: ClassVar[set[str]] = set()
    _REPORT_TITLE = 'Mesh Validation Report'

    @dataclass
    class _FieldSummary:
        """One validated field's name, message, and offending values."""

        name: str
        message: str | list[str]
        values: Sequence[str | int] | None

    def __init__(
        self,
        mesh: _DataSetOrMultiBlockType,
        validation_fields: _LiteralMeshValidationFields
        | Sequence[_LiteralMeshValidationFields]
        | None = None,
        exclude_fields: _LiteralMeshValidationFields
        | Sequence[_LiteralMeshValidationFields]
        | None = None,
        *,
        name: str | None,
        **cell_validator_kwargs: Any,
    ) -> None:
        data_fields, point_fields, cell_fields = _MeshValidator._validate_fields(
            validation_fields, exclude_fields
        )
        self._validation_report = _MeshValidator._generate_report(
            mesh,
            name=name,
            data_fields=data_fields,
            point_fields=point_fields,
            cell_fields=cell_fields,
            explicit=validation_fields is not None,
            **cell_validator_kwargs,
        )

    @staticmethod
    def _supported_fields(
        mesh: DataSet,
        point_fields: tuple[_PointFields, ...],
        cell_fields: tuple[_CellFields, ...],
        *,
        explicit: bool,
    ) -> tuple[tuple[_PointFields, ...], tuple[_CellFields, ...]]:
        """Drop the fields this mesh type cannot check, or raise if they were asked for."""
        unsupported: tuple[_LiteralMeshValidationFields, ...] = ()
        if isinstance(mesh, pv.PointSet):
            unsupported = ('unused_points', *_MeshValidator._allowed_cell_fields)
        elif isinstance(mesh, pv.Grid):
            # Avoid vtkCellValidator fields since these may crash: https://gitlab.kitware.com/vtk/vtk/-/work_items/20096
            unsupported = (
                'wrong_number_of_points',
                'intersecting_edges',
                'intersecting_faces',
                'non_contiguous_edges',
                'non_convex',
                'inverted_faces',
                'non_planar_faces',
                'degenerate_faces',
            )
        for field in unsupported:
            if field in cell_fields or field in point_fields:
                if explicit:
                    kind = 'Point' if field in point_fields else 'Cell'
                    msg = f'{kind} field {field!r} is not supported for {type(mesh).__name__}.'
                    raise ValueError(msg)
                cell_fields = tuple(f for f in cell_fields if f != field)
                point_fields = tuple(f for f in point_fields if f != field)
        return point_fields, cell_fields

    @staticmethod
    def _validate_fields(
        validation_fields: _LiteralMeshValidationFields
        | Sequence[_LiteralMeshValidationFields]
        | None,
        exclude_fields: _LiteralMeshValidationFields
        | Sequence[_LiteralMeshValidationFields]
        | None,
    ) -> tuple[tuple[_DataFields, ...], tuple[_PointFields, ...], tuple[_CellFields, ...]]:
        # Validate inputs
        allowed_data_fields = _MeshValidator._allowed_data_fields
        allowed_point_fields = _MeshValidator._allowed_point_fields
        allowed_cell_fields = _MeshValidator._allowed_cell_fields
        data_fields_to_validate: list[_DataFields] = []
        point_fields_to_validate: list[_PointFields] = []
        cell_fields_to_validate: list[_CellFields] = []

        if validation_fields is not None and exclude_fields is not None:
            # Validate the fields separately and build new output
            valid_fields = _MeshValidator._validate_fields(validation_fields, None)
            excl_fields = _MeshValidator._validate_fields(exclude_fields, None)
            output_fields: tuple[list[_DataFields], list[_PointFields], list[_CellFields]] = (
                [],
                [],
                [],
            )
            # Check that excluded fields are a subset of valid fields.
            # Avoid using sets since we want to preserve order
            for valid, excluded, output in zip(
                valid_fields, excl_fields, output_fields, strict=True
            ):
                out = list(valid)
                for field in excluded:
                    if field in valid:
                        out.remove(field)
                    else:
                        # Invalid field
                        # Check if a group was passed to make the error message friendlier
                        if 'data' in exclude_fields and field in allowed_data_fields:
                            bad_field = 'data'
                        elif 'points' in exclude_fields and field in allowed_point_fields:
                            bad_field = 'points'
                        elif 'cells' in exclude_fields and field in allowed_cell_fields:
                            bad_field = 'cells'
                        else:
                            bad_field = field
                        msg = (
                            f'Excluded field {bad_field!r} must be a subset of the '
                            f'validation fields.'
                        )
                        raise ValueError(msg)
                output.extend(out)  # type: ignore[attr-defined]
            return tuple(tuple(fields) for fields in output_fields)  # type: ignore[return-value]

        elif (
            requested := validation_fields if validation_fields is not None else exclude_fields
        ) is not None:
            allowed_fields_or_groups = (
                *allowed_data_fields,
                *allowed_point_fields,
                *allowed_cell_fields,
                *_MeshValidator._allowed_field_groups,
            )
            requested_fields = (requested,) if isinstance(requested, str) else tuple(requested)
            for field_or_group in requested_fields:
                _validation.check_contains(
                    allowed_fields_or_groups, must_contain=field_or_group, name='validation_fields'
                )

            # Inputs are valid, but we need to categorize them
            input_fields = list(requested_fields)
            if 'memory_safe' in requested_fields:
                # Replace memory_safe group with the actual field names used
                input_fields.remove('memory_safe')
                memory_safe_fields = (
                    field for field in get_args(_MemorySafeFields) if field not in requested_fields
                )
                input_fields.extend(memory_safe_fields)

            for field_or_group in input_fields:
                if field_or_group == 'data':
                    data_fields_to_validate.extend(allowed_data_fields)
                elif field_or_group == 'points':
                    point_fields_to_validate.extend(allowed_point_fields)
                elif field_or_group == 'cells':
                    cell_fields_to_validate.extend(allowed_cell_fields)
                elif field_or_group in allowed_data_fields:
                    data_fields_to_validate.append(cast('_DataFields', field_or_group))
                elif field_or_group in allowed_point_fields:
                    point_fields_to_validate.append(cast('_PointFields', field_or_group))
                elif field_or_group in allowed_cell_fields:
                    cell_fields_to_validate.append(cast('_CellFields', field_or_group))
                else:  # pragma: no cover
                    msg = (
                        f'Something went wrong! Invalid field or group {field_or_group}. '
                        'This code should not be reachable.'
                    )
                    raise RuntimeError(msg)
        else:
            # Default values, no need to validate
            data_fields_to_validate.extend(allowed_data_fields)
            point_fields_to_validate.extend(allowed_point_fields)
            cell_fields_to_validate.extend(allowed_cell_fields)

        if exclude_fields:

            def exclude(left: Sequence[_T], right: Sequence[_T]) -> list[_T]:
                return [val for val in left if val not in right]

            return (
                tuple(exclude(allowed_data_fields, data_fields_to_validate)),
                tuple(exclude(allowed_point_fields, point_fields_to_validate)),
                tuple(exclude(allowed_cell_fields, cell_fields_to_validate)),
            )
        return (
            tuple(data_fields_to_validate),
            tuple(point_fields_to_validate),
            tuple(cell_fields_to_validate),
        )

    @staticmethod
    def _generate_report(
        mesh: _DataSetOrMultiBlockType,
        *,
        name: str | None,
        data_fields: tuple[_DataFields, ...],
        point_fields: tuple[_PointFields, ...],
        cell_fields: tuple[_CellFields, ...],
        explicit: bool,
        **cell_validator_kwargs: Any,
    ) -> _MeshValidationReport[_DataSetOrMultiBlockType]:
        with warnings.catch_warnings():
            # Ignore any warnings caused by wrapping alg outputs
            warnings.filterwarnings(
                'ignore',
                category=pv.InvalidMeshWarning,
            )
            if isinstance(mesh, pv.DataSet):
                return _MeshValidator._validate_dataset(  # type: ignore[return-value]
                    mesh,
                    name=name,
                    data_fields=data_fields,
                    point_fields=point_fields,
                    cell_fields=cell_fields,
                    explicit=explicit,
                    **cell_validator_kwargs,
                )
            else:
                return _MeshValidator._validate_multiblock(  # type: ignore[return-value]
                    mesh,
                    name=name,
                    data_fields=data_fields,
                    point_fields=point_fields,
                    cell_fields=cell_fields,
                    explicit=explicit,
                    **cell_validator_kwargs,
                )

    @staticmethod
    def _validate_dataset(
        mesh: _DataSetType,
        *,
        name: str | None,
        data_fields: tuple[_DataFields, ...],
        point_fields: tuple[_PointFields, ...],
        cell_fields: tuple[_CellFields, ...],
        explicit: bool,
        **cell_validator_kwargs: Any,
    ) -> _MeshValidationReport[_DataSetType]:
        point_fields, cell_fields = _MeshValidator._supported_fields(
            mesh, point_fields, cell_fields, explicit=explicit
        )
        validated_mesh = mesh.copy(deep=False)
        field_summaries: dict[str, _MeshValidator._FieldSummary] = {}
        # Validate data arrays
        if data_fields:
            for summary in _MeshValidator._validate_data(mesh, data_fields):
                field_summaries[summary.name] = summary

        # Validate points
        if point_fields:
            for summary in _MeshValidator._validate_points(mesh, point_fields):
                field_summaries[summary.name] = summary

        # Validate cells
        if cell_fields:
            # We also store the output from cell_validator
            summaries, validated_mesh = _MeshValidator._validate_cells(
                mesh, cell_fields, **cell_validator_kwargs
            )
            for summary in summaries:
                field_summaries[summary.name] = summary

        message_body: list[str] = []
        for summary in field_summaries.values():
            if summary.values:
                if isinstance((message := summary.message), list):
                    message_body.extend(message)
                else:
                    message_body.append(message)
        if message_body:
            header = _MeshValidator._create_message_header(validated_mesh, name=name)
            message_structure = [header, message_body]
        else:
            message_structure = []
        dataclass_fields = {issue.name: issue.values for issue in field_summaries.values()}
        return _MeshValidationReport(
            _name=name,
            _mesh=validated_mesh,
            _message=message_structure,
            _subreports=None,
            _report_body=None,
            **dataclass_fields,  # type: ignore[arg-type]
        )

    @staticmethod
    def _validate_multiblock(
        mesh: _MultiBlockType,
        *,
        name: str | None,
        data_fields: tuple[_DataFields, ...],
        point_fields: tuple[_PointFields, ...],
        cell_fields: tuple[_CellFields, ...],
        explicit: bool,
        **cell_validator_kwargs: Any,
    ) -> _MeshValidationReport[_MultiBlockType]:
        validated_mesh = mesh.copy(deep=False)

        # Generate reports and error messages for each block
        reports: list[_MeshValidationReport[DataSet] | None] = []
        message_body: list[str] = []
        for i, block in enumerate(mesh):
            if block is None:
                reports.append(None)
            else:
                report = _MeshValidator._generate_report(
                    block,
                    name=None,
                    data_fields=data_fields,
                    point_fields=point_fields,
                    cell_fields=cell_fields,
                    explicit=explicit,
                    **cell_validator_kwargs,
                )
                reports.append(report)
                validated_mesh.replace(i, report.mesh)

                if msg := report._message:  # type: ignore[attr-defined]
                    msg = copylib.copy(msg)
                    msg[0] = f'Block id {i} {validated_mesh.get_block_name(i)!r} ' + msg[0]
                    message_body.append(msg)

        # Iterate over fields in order and identify blocks with invalid fields
        dataclass_fields: dict[str, Sequence[int | str]] = {}
        for field in [
            *data_fields,
            *point_fields,
            *cell_fields,
        ]:
            invalid_block_ids: list[int] = []
            for i, report in enumerate(reports):  # type: ignore[assignment]
                if report is not None and field in report.invalid_fields:  # type: ignore[redundant-expr]
                    invalid_block_ids.append(i)
            dataclass_fields[field] = invalid_block_ids

        if message_body:
            header = _MeshValidator._create_message_header(validated_mesh, name=name)
            message = [header, message_body]
        else:
            message = []
        return _MeshValidationReport(
            _name=name,
            _mesh=validated_mesh,
            _message=message,
            _subreports=tuple(reports),
            _report_body=None,
            **dataclass_fields,  # type: ignore[arg-type]
        )

    @staticmethod
    def _normalize_field_name(name: str) -> str:
        return name.replace('_', ' ').replace('non ', 'non-')

    @staticmethod
    def _validate_cells(
        mesh: _DataSetType,
        validation_fields: tuple[_CellFields, ...],
        **cell_validator_kwargs: Any,
    ) -> tuple[list[_MeshValidator._FieldSummary], _DataSetType]:
        """Validate cells and only return summary objects for the requested fields."""

        def get_message(array_: list[int]) -> str | list[str]:
            if array_:
                # Create separate message of each cell type
                cell_types = sorted(_distinct_cell_types(mesh))
                if len(cell_types) > 1:
                    all_cell_types = mesh.cast_to_unstructured_grid().celltypes
                    arrays = []
                    for ctype in cell_types.copy():
                        ctype_ids = np.where(all_cell_types == ctype)[0]
                        invalid_ctype_ids = np.intersect1d(ctype_ids, array_)
                        if invalid_ctype_ids.size > 0:
                            arrays.append(invalid_ctype_ids.tolist())
                        else:
                            cell_types.remove(ctype)
                    return _MeshValidator._invalid_cell_msg(
                        name,
                        tuple(arrays),
                        cell_type=cell_types,
                    )
                else:
                    return _MeshValidator._invalid_cell_msg(name, array_, cell_type=cell_types[0])
            return ''

        summaries: list[_MeshValidator._FieldSummary] = []
        validated_mesh = mesh.cell_validator(**cell_validator_kwargs)
        for name in validation_fields:
            array = validated_mesh.field_data[name].tolist()
            msg = get_message(array)
            summary = _MeshValidator._FieldSummary(name=name, message=msg, values=array)
            summaries.append(summary)
        return summaries, validated_mesh

    # fmt: off
    # ruff: disable[E501]
    @staticmethod
    @overload  # one array
    def _invalid_cell_msg(name: str, array: list[int], cell_type: CellType | None = ...) -> str: ...
    @staticmethod
    @overload  # one array per cell type
    def _invalid_cell_msg(name: str, array: tuple[list[int], ...], cell_type: list[CellType]) -> list[str]: ...
    # ruff: enable[E501]
    # fmt: on
    @staticmethod
    def _invalid_cell_msg(
        name: str,
        array: list[int] | tuple[list[int], ...],
        cell_type: CellType | list[CellType] | None = None,
    ) -> str | list[str]:
        if not array:
            return ''
        if isinstance(cell_type, list) and isinstance(array, tuple):
            return [
                _MeshValidator._invalid_cell_msg(name, arr, ctype)
                for arr, ctype in zip(array, cell_type, strict=True)
            ]

        name_norm = _MeshValidator._normalize_field_name(name)
        ctype = cast('CellType', cell_type)
        if ctype and name_norm in ['zero size', 'negative size']:
            if ctype.dimension == 1:
                size = 'length'
            elif ctype.dimension == 2:
                size = 'area'
            elif ctype.dimension == 3:
                size = 'volume'
            else:
                size = 'size'
            name_norm = name_norm.replace('size', size)
        _MeshValidator._NORMALIZED_MESSAGE_FIELD_NAMES.add(name_norm)

        # Need to write name either before of after the word "cell"
        if name == 'non_convex':
            before = f' {name_norm} '
            after = ''
        else:
            before = ' '
            after = f' with {name_norm}'
        s = 's' if len(array) > 1 else ''
        celltype = f'{cell_type.name} ' if cell_type else ''  # type: ignore[union-attr]
        return (
            f'{_MeshValidator._MESH_HAS} {len(array)}{before}{celltype}cell{s}{after}. '
            f'Invalid cell id{s}: {reprlib.repr(array)}'
        )

    @staticmethod
    def _validate_data(
        mesh: DataSet, validation_fields: tuple[_DataFields, ...]
    ) -> list[_MeshValidator._FieldSummary]:
        """Validate data arrays and only return summary objects for the requested fields."""

        def join_limited(items: Sequence[str], max_items: int = 4) -> str:
            if len(items) <= max_items:
                return ', '.join(items)
            return ', '.join(items[:max_items]) + ', ...'

        def _invalid_array_length_msg(
            invalid_arrays: dict[str, int], kind: str, expected: int
        ) -> str:
            if not invalid_arrays:
                return ''
            n_arrays = len(invalid_arrays)
            s = 's' if n_arrays > 1 else ''
            msg_template = (
                f'{_MeshValidator._MESH_HAS} {n_arrays} {kind} array{s} with incorrect length '
                '(length must be {expected}). Invalid array{s}: {details}'
            )
            _MeshValidator._NORMALIZED_MESSAGE_FIELD_NAMES.add('incorrect length')
            details = join_limited(
                [f'{name!r} ({length})' for name, length in invalid_arrays.items()]
            )
            return msg_template.format(
                n_arrays=n_arrays,
                kind=kind,
                kind_lower=kind.lower() + 's',
                expected=expected,
                details=details,
                s=s,
            )

        def _validate_array_lengths(arrays: DataSetAttributes, expected: int) -> dict[str, int]:
            return {name: len(arrays[name]) for name in arrays if len(arrays[name]) != expected}

        summaries: list[_MeshValidator._FieldSummary] = []
        for (
            name,
            kind,
            data,
            expected_n,
        ) in [
            ('point_data_wrong_length', 'point', mesh.point_data, mesh.n_points),
            ('cell_data_wrong_length', 'cell', mesh.cell_data, mesh.n_cells),
        ]:
            if name in validation_fields:
                invalid_arrays: dict[str, int] = _validate_array_lengths(data, expected_n)
                message = _invalid_array_length_msg(
                    invalid_arrays=invalid_arrays, kind=kind, expected=expected_n
                )
                issue = _MeshValidator._FieldSummary(
                    name=name, message=message, values=list(invalid_arrays.keys())
                )
                summaries.append(issue)
        return summaries

    @staticmethod
    def _validate_points(
        mesh: DataSet, validation_fields: tuple[_PointFields, ...]
    ) -> list[_MeshValidator._FieldSummary]:
        """Validate points and only return summary objects for the requested fields."""

        def get_unused_point_ids() -> list[int]:
            # Grid and StructuredGrid cells are implicit; ExplicitStructuredGrid stores its cells
            if isinstance(mesh, (pv.Grid, pv.StructuredGrid)):
                return []
            grid = (
                mesh if isinstance(mesh, pv.UnstructuredGrid) else mesh.cast_to_unstructured_grid()
            )
            all_points = np.arange(grid.n_points)
            # Note: This may not include points used by Polyhedron cells
            used_points = np.unique(grid.cell_connectivity)
            return np.setdiff1d(all_points, used_points, assume_unique=True).tolist()

        def get_non_finite_point_ids() -> list[int]:
            if isinstance(mesh, pv.ImageData):
                # A non-finite origin, spacing or direction reaches every point
                if not np.isfinite(mesh.index_to_physical_matrix).all():
                    return list(range(mesh.n_points))
                # Points are affine in the index, so the corners that set the bounds are extremes
                if np.isfinite(mesh.bounds).all():
                    return []
            elif isinstance(mesh, pv.RectilinearGrid):
                # A point is non-finite if any of its coordinates is, with x varying fastest
                x, y, z = (~np.isfinite(coords) for coords in (mesh.x, mesh.y, mesh.z))
                mask = x | y[:, np.newaxis] | z[:, np.newaxis, np.newaxis]
                return np.flatnonzero(mask).tolist()
            mask = ~np.isfinite(mesh.points).all(axis=1)
            return np.where(mask)[0].tolist()

        def invalid_points_msg(name_: str, array: list[int], info_: str) -> str:
            if not array:
                return ''
            name_norm = _MeshValidator._normalize_field_name(name_)
            _MeshValidator._NORMALIZED_MESSAGE_FIELD_NAMES.add(name_norm)
            name_norm = name_norm.removesuffix('s')
            _MeshValidator._NORMALIZED_MESSAGE_FIELD_NAMES.add(name_norm)
            n_ids = len(array)
            s = 's' if n_ids > 1 else ''
            return (
                f'{_MeshValidator._MESH_HAS} {n_ids} {name_norm}{s}{info_}. Invalid point id{s}: '
                f'{reprlib.repr(array)}'
            )

        summaries: list[_MeshValidator._FieldSummary] = []
        for name, func, info in [
            ('unused_points', get_unused_point_ids, ' not referenced by any cell'),
            ('non_finite_points', get_non_finite_point_ids, ''),
        ]:
            if name in validation_fields:
                point_ids = func()
                msg = invalid_points_msg(name, point_ids, info)
                issue = _MeshValidator._FieldSummary(name=name, message=msg, values=point_ids)
                summaries.append(issue)
        return summaries

    _MESSAGE_BULLET = '-'
    _MULTIBLOCK_BULLET = '*'
    _MESH_HAS = 'Mesh has'

    @staticmethod
    def _create_message_header(obj: object, *, name: str | None) -> str:
        name = f' {name!r} ' if name else ' '
        return f'{obj.__class__.__name__} mesh{name}is not valid:'

    @property
    def validation_report(self) -> _MeshValidationReport[_DataSetOrMultiBlockType]:
        """Return the mesh validation report."""
        return self._validation_report

    @staticmethod
    def _colorize_output(string: str, invalid_fields: tuple[str, ...] | None = None) -> str:
        """Color and style text using Rich markup."""

        def _format_style(text: str, items: Iterable[str], style: str) -> str:
            for item in items:
                text = text.replace(item, f'[{style}]{item}[/{style}]')
            return text

        # Replace bullets
        replacements = {
            _MeshValidator._MULTIBLOCK_BULLET: '▸',
            _MeshValidator._MESSAGE_BULLET: '▪',
        }
        for old, new in replacements.items():
            pattern = rf'(?m)^(\s*){re.escape(old)}(?=\s)'
            string = re.sub(pattern, rf'\1{new}', string)

        # Highlight cell types in yellow
        # Reverse sort to ensure we replace things like 'QUADRATIC_HEXAHEDRON' before 'QUAD'
        cell_names = sorted(celltype.name for celltype in CellType)[::-1]
        # Ensure single-word cell types are last so that POLY_VERTEX is replaced before VERTEX
        for name in cell_names.copy():
            if '_' not in name:
                cell_names.remove(name)
                cell_names.append(name)
        string = _format_style(string, cell_names, 'yellow')

        # Highlight mesh types in purple
        mesh_names = {*get_args(_mesh_types), 'ExplicitStructuredGrid'}
        string = _format_style(string, mesh_names, 'purple')

        # Make section headings bold
        section_headings = [f'\n{heading}' for heading in _MeshValidator._SECTION_HEADINGS]
        string = _format_style(string, section_headings, 'bold')

        # Make report title bold
        title = _MeshValidator._REPORT_TITLE
        string = _format_style(string, [title], 'bold')

        # Make title underline bold
        underline = '-' * len(title)
        new_underline = '━' * len(title)
        string = string.replace(underline, new_underline)

        # Highlight invalid fields in message as red
        # Reverse sort to ensure we replace things like 'unused_points' before 'unused_point'
        norm_field_names = sorted(_MeshValidator._NORMALIZED_MESSAGE_FIELD_NAMES)[::-1]
        string = _format_style(string, norm_field_names, 'red')

        # Highlight invalid reported fields in red:
        if invalid_fields:
            norm_field_names = [
                _MeshValidator._normalize_field_name(name).capitalize() for name in invalid_fields
            ]
            string = _format_style(string, norm_field_names, 'red')
        return string


_LiteralMeshValidationFields = (
    _DataFields | _PointFields | _CellFields | _DefaultFieldGroups | _OtherFieldGroups
)
# Document the input fields
MeshValidationFields = _LiteralMeshValidationFields | CellStatus
# Create alias for reuse/export to other modules
_NestedMeshValidationFields = MeshValidationFields | Sequence[MeshValidationFields]


@dataclass(frozen=True)
class _MeshValidationReport(_NoNewAttrMixin, Generic[_DataSetOrMultiBlockType]):
    """Dataclass to report mesh validation results."""

    # Non-fields
    _name: InitVar[str | None]
    _mesh: InitVar[_DataSetOrMultiBlockType]
    _message: InitVar[_NestedStrings | None]
    _subreports: InitVar[tuple[_MeshValidationReport[DataSet] | None, ...] | None]
    _report_body: InitVar[_ReportBodyOptions | None]

    # Data fields
    cell_data_wrong_length: list[str] | None = None
    point_data_wrong_length: list[str] | None = None

    # Point fields
    non_finite_points: list[int] | None = None
    unused_points: list[int] | None = None

    # Cell fields
    coincident_points: list[int] | None = None
    degenerate_faces: list[int] | None = None
    intersecting_edges: list[int] | None = None
    intersecting_faces: list[int] | None = None
    invalid_point_references: list[int] | None = None
    inverted_faces: list[int] | None = None
    negative_size: list[int] | None = None
    non_contiguous_edges: list[int] | None = None
    non_convex: list[int] | None = None
    non_planar_faces: list[int] | None = None
    wrong_number_of_points: list[int] | None = None
    zero_size: list[int] | None = None

    def __post_init__(
        self,
        _name: str | None,
        _mesh: _DataSetOrMultiBlockType,
        _message: _NestedStrings | None,
        _subreports: tuple[_MeshValidationReport[DataSet] | None, ...] | None,
        _report_body: _ReportBodyOptions | None,
    ) -> None:
        object.__setattr__(self, '_name', _name)
        object.__setattr__(self, '_mesh', _mesh)
        object.__setattr__(self, '_message', _message)
        object.__setattr__(self, '_subreports', _subreports)
        object.__setattr__(self, '_report_body', _report_body)

    @property
    def name(self) -> str | None:
        """Return the name of the validated mesh."""
        return self._name  # type: ignore[attr-defined]

    @property
    def mesh(self) -> _DataSetOrMultiBlockType:
        """Return the validated mesh."""
        return self._mesh  # type: ignore[attr-defined]

    @property
    def message(self) -> str | None:
        """Return the formatted validation message, if any."""

        def insert_bullet(indent: str, string: str) -> str:
            bullet = (
                _MeshValidator._MESSAGE_BULLET
                if string.startswith(_MeshValidator._MESH_HAS)
                else _MeshValidator._MULTIBLOCK_BULLET
            )
            return f'{indent}{bullet} {string}'

        def render(node: _NestedStrings, *, level: int = 0) -> str:
            indent = ' ' + ('  ' * (level - 1) if level > 1 else '')
            if isinstance(node, str):
                return insert_bullet(indent, node)

            # Structured node: [header, children]
            header = cast('str', node[0])
            children = node[1]
            lines: list[str] = []

            # Render header
            if level == 0:
                lines.append(header)
            else:
                lines.append(insert_bullet(indent, header))

            # Render children
            lines.extend([render(child, level=level + 1) for child in children])
            return '\n'.join(lines)

        if self.is_valid:
            return None
        return render(self._message)  # type: ignore[attr-defined]

    @property
    def is_valid(self) -> bool:  # numpydoc ignore=RT01
        """Return ``True`` if the mesh is valid."""
        return not self.invalid_fields

    @property
    def invalid_fields(self) -> tuple[str, ...]:  # numpydoc ignore=RT01
        """Return any field names which have values."""
        return tuple(f.name for f in fields(self) if getattr(self, f.name))

    def _set_body(self, val: _ReportBodyOptions | None) -> None:
        object.__setattr__(self, '_report_body', val)
        if self._subreports is not None:  # type: ignore[attr-defined]
            for subreport in self._subreports:  # type: ignore[attr-defined]
                if subreport is not None:
                    subreport._set_body(val)

    def __getitem__(self, index: int) -> _MeshValidationReport[_DataSetType] | None:
        subreports: tuple[_MeshValidationReport[_DataSetType] | None, ...] | None = (
            self._subreports  # type: ignore[attr-defined]
        )
        if subreports is None:
            msg = 'Indexing mesh validation reports is only supported for composite meshes.'
            raise TypeError(msg)
        return subreports[index]

    def __len__(self) -> int:
        subreports: tuple[_MeshValidationReport[DataSet] | None, ...] | None = self._subreports  # type: ignore[attr-defined]
        if subreports is None:
            msg = 'Length of mesh validation report is only defined for composite meshes.'
            raise TypeError(msg)
        return len(subreports)

    def __str__(self) -> str:
        """Include all validation results in a printable string."""
        summary_fields = ['is_valid', 'invalid_fields']
        report_fields = summary_fields.copy()
        if self._report_body == 'fields':  # type: ignore[attr-defined]
            dataset_fields = [f.name for f in fields(self)]
            report_fields.extend(dataset_fields)

        def compute_label_width() -> int:
            max_width = 0
            for name in report_fields:
                width = len(name)
                if (value := getattr(self, name)) and isinstance(value, Sized):
                    num_digits = len(str(len(value)))
                    len_space_plus_brackets = 3  # Value will be printed inside two brackets
                    width += num_digits + len_space_plus_brackets
                max_width = max(max_width, width)

            return max_width

        indent = ' ' * 4
        label_width = compute_label_width()
        lines: list[str] = []

        title = _MeshValidator._REPORT_TITLE
        lines.append(title)
        lines.append('-' * len(title))

        def append_group_name(name: str) -> None:
            heading = f'{name}:'
            lines.append(heading)
            _MeshValidator._SECTION_HEADINGS.add(heading)

        def emit_group(name: str, field_names: Sequence[str]) -> None:
            if all(getattr(self, field) is None for field in field_names):
                return
            append_group_name(name)
            for field in field_names:
                value = getattr(self, field)
                if value is not None or field in summary_fields:
                    label = _MeshValidator._normalize_field_name(field).capitalize()
                    n_values = ''
                    try:
                        length = len(value)
                        if length:
                            n_values = f' ({length!s})'
                    except TypeError:
                        pass

                    lines.append(
                        f'{indent}{label + n_values:<{label_width}} : {reprlib.repr(value)}'
                    )

        def emit_mesh_info() -> None:
            append_group_name('Mesh info')
            for key, value in mesh_items.items():
                lines.append(f'{indent}{key:<{label_width}} : {value}')

        mesh = self.mesh
        name = self.name
        mesh_items: dict[str, str | int] = {} if name is None else {'Name': f'{name!r}'}
        mesh_items['Type'] = mesh.__class__.__name__
        # Set report content based on mesh type
        if isinstance(mesh, pv.DataSet):
            mesh_items['N Points'] = mesh.n_points
            mesh_items['N Cells'] = mesh.n_cells

            # This may cast to unstructured grid, which will warn if arrays are invalid
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    'ignore',
                    category=pv.InvalidMeshWarning,
                )
                cell_types_ = _distinct_cell_types(mesh)

            # Use a list to preserve order, but we format it to look like a set
            cell_types = sorted(cell_types_)
            cell_types_fmt = (
                str(set())
                if len(cell_types) == 0
                else str([celltype.name for celltype in cell_types])
                .replace('[', '{')
                .replace(']', '}')
                .replace("'", '')
            )
            mesh_items['Cell types'] = cell_types_fmt
            data_text = 'Invalid data arrays'
            cell_text = 'Invalid cell ids'
            point_text = 'Invalid point ids'
        else:
            mesh_items['N Blocks'] = mesh.n_blocks
            data_text = 'Blocks with invalid data arrays'
            cell_text = 'Blocks with invalid cells'
            point_text = 'Blocks with invalid points'

        emit_mesh_info()
        emit_group('Report summary', summary_fields)
        if self._report_body == 'fields':  # type: ignore[attr-defined]
            emit_group(data_text, _MeshValidator._allowed_data_fields)
            emit_group(point_text, _MeshValidator._allowed_point_fields)
            emit_group(cell_text, _MeshValidator._allowed_cell_fields)
        elif self._report_body == 'message' and self.message is not None:  # type: ignore[attr-defined]
            append_group_name('Error message')
            lines.extend(f'{indent}{line}' for line in self.message.split('\n'))

        return '\n'.join(lines)


@abstract_class
class DataObjectFilters:
    """A set of common filters that can be applied to any DataSet or MultiBlock."""

    points: pyvista_ndarray

    def validate_mesh(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        validation_fields: MeshValidationFields | Sequence[MeshValidationFields] | None = None,
        action: _ActionOptions | None = None,
        *,
        exclude_fields: MeshValidationFields | Sequence[MeshValidationFields] | None = None,
        report_body: _ReportBodyOptions = 'message',
        name: str | None = None,
        **cell_validator_kwargs: Any,
    ) -> _MeshValidationReport[_DataSetOrMultiBlockType]:
        """Validate this mesh's array data, points, and cells.

        This method returns a ``MeshValidationReport`` dataclass with information about the
        validity of a mesh. The dataclass contains validation fields which are specific to the
        mesh's data, points, and cells. By default, all validation fields below are checked and
        included in the report. Optionally, only a subset of fields may be requested, and a
        warning or error may be raised if the mesh is not valid.

        **Data validation fields**

        Fields specific to :attr:`~pyvista.DataSet.cell_data` and
        :attr:`~pyvista.DataSet.point_data` arrays.

        - ``cell_data_wrong_length``: Ensure the length of each cell data array matches
          :attr:`~pyvista.DataSet.n_cells`.
        - ``point_data_wrong_length``: Ensure the length of each point data array matches
          :attr:`~pyvista.DataSet.n_points`.

        .. note::
            When setting new arrays using PyVista's API, similar array validation checks are
            `already` implicitly performed. As such, these checks may be redundant in many cases.
            They are most useful for validating `newly` loaded or :func:`wrapped <pyvista.wrap>`
            meshes.

        **Point validation fields**

        - ``non_finite_points``: Ensure all points have real values (that is, no
          ``NaN`` or ``Inf``).
        - ``unused_points``: Ensure all points are referenced by at least one cell.

        **Cell validation fields**

        - ``coincident_points``: Ensure there are no duplicate coordinates or repeated use of the
          same connectivity entry.
        - ``degenerate_faces``: Ensure faces do not collapse to a line or a point through repeated
          collocated vertices.
        - ``intersecting_edges``: Ensure two edges of a 2D cell do not intersect.
        - ``intersecting_faces``: Ensure two faces of a 3D cell do not intersect.
        - ``invalid_point_references``: Ensure all points referenced by cells are valid point ids
          that can be indexed by :class:`~pyvista.DataSet.points`.
        - ``inverted_faces``: Ensure the faces of a cell point in the direction required by its
          :class:`~pyvista.CellType`.
        - ``negative_size``: Ensure 1D, 2D, and 3D cells have positive length, area, and volume,
          respectively.
        - ``non_contiguous_edges``: Ensure edges around the perimeter of a 2D cell are contiguous.
        - ``non_convex``: Ensure all 2D and 3D cells are convex.
        - ``non_planar_faces``: Ensure vertices for a face all lie in the same plane.
        - ``wrong_number_of_points``: Ensure each cell has the minimum number of points needed to
          describe it.
        - ``zero_size``: Ensure 1D, 2D, and 3D cells have non-zero length, area, and volume,
          respectively.

        .. note::
          All cell fields are computed using :meth:`~pyvista.DataObjectFilters.cell_validator`,
          and the field names correspond to :class:`~pyvista.CellStatus` names.

        For each field, its value is:

        - ``None`` if the field is omitted from the report,
        - an empty list ``[]`` if the field is included but there is no issue to report for it, or
        - a list of invalid items (for example, invalid array names or cell/point ids).

        In addition to the validation fields above, the report includes properties for
        convenience:

        - ``is_valid``: evaluates to ``True`` when all fields are ``None`` or empty.
        - ``invalid_fields``: tuple of validation field names where problems were detected.
        - ``mesh``: a shallow copy of the validated mesh. If any cell fields are included which
          are computed by :meth:`~pyvista.DataObjectFilters.cell_validator`, this mesh includes the
          output from that filter.
        - ``message``: message string generated by the report. The message contains a compact
          summary of any problems detected, and is formatted for printing to console. This is the
          message used when the ``action`` keyword is set for emitting warnings or raising errors.
          This value is ``None`` if the mesh is valid.
        - ``name``: The name of the mesh (if provided).

        Validating composite :class:`~pyvista.MultiBlock` is also supported. In this case, all
        mesh blocks are validated separately and the results are aggregated and reported per-block.

        .. note::
            This filter is also available via a command-line interface. See
            :ref:`pyvista validate <cli_validate>` for details.

        .. versionadded:: 0.47

        .. versionchanged:: 0.48

            - Include cell fields ``zero_size`` and ``negative_size``.
            - Report fields are now sorted in alphabetical order. Point fields are also reported
              before cell fields.
            - The body of the report now shows the error message instead of validation fields,
              that is, the default value of ``report_body`` is now ``'message'`` instead of
              ``'fields'``.

        Parameters
        ----------
        validation_fields : MeshValidationFields | sequence[MeshValidationFields], optional
            Select which fields to include in the validation report. All data, point, and cell
            fields are included by default. Specify individual fields by name, or use group names
            to include multiple related validation fields:

            - ``'data'`` to include all data fields
            - ``'points'`` to include all point fields
            - ``'cells'`` to include all cell fields
            - ``'memory_safe'`` to include all fields that, if invalid, may cause a segmentation
              fault and crash Python. This option includes ``cell_data_wrong_length``,
              ``point_data_wrong_length``, and ``invalid_point_references``.

            Fields that are excluded from the report will have a value of ``None``.

        action : 'warn' | 'error', optional
            Issue a warning or raise an error if the mesh is not valid for the specified fields.
            By default, no action is taken.

        exclude_fields : MeshValidationFields | sequence[MeshValidationFields], optional
            Select which fields to exclude from the validation report. This is similar to
            using ``validation_fields``, but is subtractive instead of additive. All data, point,
            and cell fields are `included` by default, and no fields are excluded.

            .. versionadded:: 0.48

        report_body : 'fields' | 'message', optional
            Contents to show in the body of the report.

            - ``'fields'``: Show all validated fields. A list of any/all invalid ids are shown.
            - ``'message'``: Show the error message as the body of the report (if any).

            Using ``'fields'`` as the body is more explicit in terms of showing `which` fields
            have been validated. Using ``'message'`` is typically visually more compact though,
            and the message includes additional cell type-specific information.

            .. versionadded:: 0.48

        name : str, optional
            Name to use in the validation report and error messages.

            .. versionadded:: 0.49

        **cell_validator_kwargs
            Keyword arguments passed to :meth:`~pyvista.DataObjectFilters.cell_validator`.

            .. versionadded:: 0.48

        Returns
        -------
        MeshValidationReport
            Report dataclass with information about mesh validity.

        See Also
        --------
        :meth:`~pyvista.DataObjectFilters.cell_validator`
        :meth:`~pyvista.DataObjectFilters.cell_quality`
        :meth:`~pyvista.UnstructuredGridFilters.remove_unused_points`

        Examples
        --------
        Create a :func:`~pyvista.Sphere` and check if it's a valid mesh.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> mesh = pv.Sphere()
        >>> report = mesh.validate_mesh()
        >>> report.is_valid
        True

        Print the report. By default, the report is relatively minimal, and only includes
        an error message if the mesh is invalid.

        >>> print(report)
        Mesh Validation Report
        ----------------------
        Mesh info:
            Type           : PolyData
            N Points       : 842
            N Cells        : 1680
            Cell types     : {TRIANGLE}
        Report summary:
            Is valid       : True
            Invalid fields : ()

        Use ``report_body`` to explicitly show the validated fields.

        >>> report = mesh.validate_mesh(report_body='fields')
        >>> print(report)
        Mesh Validation Report
        ----------------------
        Mesh info:
            Type                     : PolyData
            N Points                 : 842
            N Cells                  : 1680
            Cell types               : {TRIANGLE}
        Report summary:
            Is valid                 : True
            Invalid fields           : ()
        Invalid data arrays:
            Cell data wrong length   : []
            Point data wrong length  : []
        Invalid point ids:
            Non-finite points        : []
            Unused points            : []
        Invalid cell ids:
            Coincident points        : []
            Degenerate faces         : []
            Intersecting edges       : []
            Intersecting faces       : []
            Invalid point references : []
            Inverted faces           : []
            Negative size            : []
            Non-contiguous edges     : []
            Non-convex               : []
            Non-planar faces         : []
            Wrong number of points   : []
            Zero size                : []

        Load a mesh with invalid cells, for example,
        :func:`~pyvista.examples.downloads.download_cow`
        and validate it. Use ``'cells'`` to only validate the cells specifically.

        >>> mesh = examples.download_cow()
        >>> report = mesh.validate_mesh('cells', report_body='fields')

        Alternatively, use ``exclude_fields`` to `remove` fields from the report instead.
        For example, excluding ``data`` and ``points`` is the same as including ``cells``.

        >>> report_excluded = mesh.validate_mesh(exclude_fields=['data', 'points'])
        >>> report_excluded == report
        True

        Show the report. Note that only cell validation fields are reported (array and point
        fields are omitted).

        >>> print(report)
        Mesh Validation Report
        ----------------------
        Mesh info:
            Type                     : PolyData
            N Points                 : 2903
            N Cells                  : 3263
            Cell types               : {TRIANGLE, POLYGON, QUAD}
        Report summary:
            Is valid                 : False
            Invalid fields (1)       : ('non_convex',)
        Invalid cell ids:
            Coincident points        : []
            Degenerate faces         : []
            Intersecting edges       : []
            Intersecting faces       : []
            Invalid point references : []
            Inverted faces           : []
            Negative size            : []
            Non-contiguous edges     : []
            Non-convex (3)           : [1013, 1532, 3250]
            Non-planar faces         : []
            Wrong number of points   : []
            Zero size                : []

        >>> report.is_valid
        False

        Show what the issues are.

        >>> report.invalid_fields
        ('non_convex',)

        Show the cell ids of the non-convex cells.

        >>> report.non_convex
        [1013, 1532, 3250]

        Access the same underlying mesh array of non-convex cell ids that was internally computed
        by :meth:`~pyvista.DataObjectFilters.cell_validator`.

        >>> report.mesh.field_data['non_convex']
        pyvista_ndarray([1013, 1532, 3250])

        Print the message generated by the report. This is the message used when the
        ``action`` keyword is set for emitting warnings or raising errors.

        >>> print(report.message)
        PolyData mesh is not valid:
         - Mesh has 3 non-convex QUAD cells. Invalid cell ids: [1013, 1532, 3250]

        Show a validation report for cells with intersecting edges and unused points only.

        >>> report = mesh.validate_mesh(
        ...     ['intersecting_edges', 'unused_points'], report_body='fields'
        ... )
        >>> print(report)
        Mesh Validation Report
        ----------------------
        Mesh info:
            Type                     : PolyData
            N Points                 : 2903
            N Cells                  : 3263
            Cell types               : {TRIANGLE, POLYGON, QUAD}
        Report summary:
            Is valid                 : True
            Invalid fields           : ()
        Invalid point ids:
            Unused points            : []
        Invalid cell ids:
            Intersecting edges       : []

        Even though other fields are invalid (that is, ``non_convex``), for `these` specific
        validation fields the mesh is considered valid.

        >>> report.is_valid
        True

        Do minimal validation to ensure the mesh properties are ``'memory_safe'``. This helps
        to avoid a segmentation fault which may be caused by invalid memory accesses by VTK. In
        this case,
        we use ``action`` to raise an error if the mesh is not valid.

        >>> _ = mesh.validate_mesh('memory_safe', action='error')

        Validate the mesh as a :class:`~pyvista.MultiBlock` instead.

        >>> multi = mesh.cast_to_multiblock()
        >>> report = multi.validate_mesh()
        >>> print(report)
        Mesh Validation Report
        ----------------------
        Mesh info:
            Type               : MultiBlock
            N Blocks           : 1
        Report summary:
            Is valid           : False
            Invalid fields (1) : ('non_convex',)
        Error message:
            MultiBlock mesh is not valid:
             * Block id 0 'Block-00' PolyData mesh is not valid:
               - Mesh has 3 non-convex QUAD cells. Invalid cell ids: [1013, 1532, 3250]

        Validate again but show the fields in report body.
        Instead of reporting problems with specific arrays, point ids, or cell ids, the errors
        are reported by block id. Here, block id ``0`` is reported as having non-convex cells.

        >>> report = multi.validate_mesh(report_body='fields')
        >>> print(report)
        Mesh Validation Report
        ----------------------
        Mesh info:
            Type                     : MultiBlock
            N Blocks                 : 1
        Report summary:
            Is valid                 : False
            Invalid fields (1)       : ('non_convex',)
        Blocks with invalid data arrays:
            Cell data wrong length   : []
            Point data wrong length  : []
        Blocks with invalid points:
            Non-finite points        : []
            Unused points            : []
        Blocks with invalid cells:
            Coincident points        : []
            Degenerate faces         : []
            Intersecting edges       : []
            Intersecting faces       : []
            Invalid point references : []
            Inverted faces           : []
            Negative size            : []
            Non-contiguous edges     : []
            Non-convex (1)           : [0]
            Non-planar faces         : []
            Wrong number of points   : []
            Zero size                : []

        Subreports for each block can be accessed with indexing.

        >>> len(report)
        1
        >>> subreport = report[0]
        >>> subreport.non_convex
        [1013, 1532, 3250]

        """

        def _convert_cell_status(
            fields: _NestedMeshValidationFields | None,
        ) -> _LiteralMeshValidationFields | Sequence[_LiteralMeshValidationFields] | None:
            """Convert any CellStatus enums to strings."""
            if fields is None:
                return None
            elif isinstance(fields, CellStatus):
                return cast('_CellFields', fields.name.lower())
            elif isinstance(fields, Sequence) and not isinstance(fields, str):  # type: ignore[redundant-expr]
                return [
                    cast('_CellFields', field.name.lower())
                    if isinstance(field, CellStatus)
                    else field
                    for field in fields
                ]
            return fields

        if action is not None:
            allowed = get_args(_ActionOptions)
            _validation.check_contains(allowed, must_contain=action, name='action')

        report = _MeshValidator(
            self,
            _convert_cell_status(validation_fields),
            _convert_cell_status(exclude_fields),
            name=name,
            **cell_validator_kwargs,
        ).validation_report

        if action is not None and (message := report.message) is not None:
            if action == 'warn':
                warn_external(message, pv.InvalidMeshWarning)
            else:  # action == 'error':
                raise pv.InvalidMeshError(message)
        report._set_body(report_body)
        return report

    def _validate_mesh(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        validate: Literal[True] | _NestedMeshValidationFields,
    ) -> None:
        """Validate mesh using a ``bool`` or named fields and raise error."""
        validation_fields = None if validate is True else validate
        self.validate_mesh(validation_fields, action='error')

    # fmt: off
    # ruff: disable[E501]
    @overload  # MultiBlock
    def cell_validator(self: MultiBlock, *, tolerance: float | None = ..., planarity_tolerance: float | None = ..., size_tolerance: float | None = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None], which raises
    def cell_validator(self: MultiBlock[PointSet | None], *, tolerance: float | None = ..., planarity_tolerance: float | None = ..., size_tolerance: float | None = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet], which raises
    def cell_validator(self: MultiBlock[PointSet], *, tolerance: float | None = ..., planarity_tolerance: float | None = ..., size_tolerance: float | None = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # PointSet, which raises
    def cell_validator(self: PointSet, *, tolerance: float | None = ..., planarity_tolerance: float | None = ..., size_tolerance: float | None = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # DataSet or MultiBlock
    def cell_validator(self: _DataSetOrMultiBlockType, *, tolerance: float | None = ..., planarity_tolerance: float | None = ..., size_tolerance: float | None = ...) -> _DataSetOrMultiBlockType: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def cell_validator(  # type:ignore[misc]
        self: _DataSetOrMultiBlockType,
        *,
        tolerance: float | None = None,
        planarity_tolerance: float | None = None,
        size_tolerance: float | None = None,
    ) -> _DataSetOrMultiBlockType:
        """Check the validity of each cell in this dataset.

        The status of each cell is encoded as a bit field cell data array ``'validity_state'``.
        The possible cell status values are:

        {_cell_status_docs_insert()}

        Internally, :vtk:`vtkCellValidator` is first used to determine the initial status of each
        cell, then additional PyVista-exclusive checks are made and encoded in the validity state.

        .. note::
            When any cell of the mesh references a point id which does not exist, only the
            :attr:`~pyvista.CellStatus.INVALID_POINT_REFERENCES` and
            :attr:`~pyvista.CellStatus.COINCIDENT_POINTS` statuses are checked.

        For convenience, a field data array for each status is also appended:

        - Each field data array contains the indices of cells with the specified status.
        - The array names are lower-case versions of the status names above.
        - The ``VALID`` status is excluded from the field data, and an array named ``'invalid'``
          is included instead with cell ids for all invalid cells.

        .. versionadded:: 0.47

        .. versionchanged:: 0.48
            Include cell status checks for
            :attr:`~pyvista.CellStatus.INVALID_POINT_REFERENCES`,
            :attr:`~pyvista.CellStatus.ZERO_SIZE`,
            :attr:`~pyvista.CellStatus.NEGATIVE_SIZE`.

        .. versionchanged:: 0.48
            The ``'validity_state'`` array is now a 64-bit integer array. Previously, it was a
            16-bit array.

        .. versionadded:: 0.48
            Add tolerance keywords.

        Parameters
        ----------
        tolerance : float, default: 1.1920929e-07
            Value used for most floating point equality checks throughout the cell checking
            process, for example, for checking coincident points or intersecting edges.
            The default value is the epsilon (``eps``) of ``float32`` ``dtype`` using
            :class:`numpy.finfo`.

            .. note::
                This tolerance is independent of other tolerances.

        planarity_tolerance : float, default: 0.1
            Allowed relative distance a planar polyhedral cell face may protrude out of
            its plane compared to the largest distance between a face center and
            any of its corner points. Defaults to 0.1, meaning any polygonal cell whose face
            protrudes more than 10% of their radius out of the plane will be marked as invalid
            with status :attr:`~pyvista.CellStatus.NON_PLANAR_FACES`.

            Set this value to 0 to disable planarity checks for polyhedron cells.

            .. note::
                This tolerance only applies to :attr:`~pyvista.CellType.POLYHEDRON` cells, and
                is independent of other tolerances.

        size_tolerance : float, optional
            Value used for evaluating the
            :meth:`size <pyvista.DataObjectFilters.compute_cell_sizes>` of a cell. Cells with an
            absolute size less than or equal to this value are flagged as having
            :attr:`~pyvista.CellStatus.ZERO_SIZE`, and
            cells with a size less than this value are flagged as having
            :attr:`~pyvista.CellStatus.NEGATIVE_SIZE`.
            The default value is the epsilon (``eps``) of the mesh's points ``dtype`` using
            :class:`numpy.finfo`.

            Setting this tolerance explicitly may be useful for marking small cells as invalid.

            .. note::
                This tolerance is independent of any other tolerances.

        Returns
        -------
        DataSet | MultiBlock
            Dataset with field data of cell validity.
            Return type matches input.

        See Also
        --------
        :meth:`~pyvista.DataObjectFilters.validate_mesh`
        :meth:`~pyvista.DataObjectFilters.cell_quality`
        :ref:`mesh_validation_example`

        Examples
        --------
        Load a mesh with invalid cells.

        >>> import colorcet
        >>> import numpy as np
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> mesh = examples.download_cow()

        Validate the cells and show the included arrays.

        >>> validated = mesh.cell_validator()
        >>> validated.array_names  # doctest: +NORMALIZE_WHITESPACE
        ['validity_state',
         'invalid',
         'coincident_points',
         'degenerate_faces',
         'intersecting_edges',
         'intersecting_faces',
         'invalid_point_references',
         'inverted_faces',
         'negative_size',
         'non_contiguous_edges',
         'non_convex',
         'non_planar_faces',
         'wrong_number_of_points',
         'zero_size']

        There are many arrays, but most are empty. Show unique scalar values.

        >>> validity_state = validated.cell_data['validity_state']
        >>> np.unique(validity_state)
        pyvista_ndarray([ 0, 16])

        The ``0`` cells are valid, and the cells with value ``16`` (that is, hex ``0x10``) have a
        non-convex state. We confirm this by printing the ``'non_convex'`` array, which shows there
        are three invalid cells.

        >>> validated.field_data['non_convex']
        pyvista_ndarray([1013, 1532, 3250])

        Check the status of cells explicitly using :class:`~pyvista.CellStatus`. For checking
        if is a cell is valid, use equality ``==``.

        >>> validity_state[0] == pv.CellStatus.VALID
        np.True_

        >>> validity_state[1013] == pv.CellStatus.VALID
        np.False_

        Equality can also be used for checking specific status bits, but will only be ``True`` if
        the cell has exactly one status bit set.

        >>> validity_state[1013] == pv.CellStatus.NON_CONVEX
        np.True_

        In general, checking the status with bit operators should be preferred.

        >>> (
        ...     validity_state[1013] & pv.CellStatus.NON_CONVEX
        ... ) == pv.CellStatus.NON_CONVEX
        np.True_

        We can also show all invalid cells. This matches the non-convex ids, which confirms
        these are the only invalid cells.

        >>> validated.field_data['invalid']
        pyvista_ndarray([1013, 1532, 3250])

        Plot the cell states using :meth:`~pyvista.DataSetFilters.color_labels`. Orient the
        camera to show the underside of the cow where two of the invalid cells are located.

        >>> colored, color_map = validated.color_labels(
        ...     scalars='validity_state', return_dict=True
        ... )
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(colored)
        >>> _ = pl.add_legend(color_map)
        >>> pl.view_xz()
        >>> pl.camera.zoom(2.5)
        >>> pl.show()

        Extract the invalid cells and plot them along with the original mesh as wireframe for
        context. Orient the camera to focus on the cow's left eye where the third invalid cell is
        located.

        >>> invalid_cells = mesh.extract_cells(validated['invalid'])

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh, style='wireframe', color='light gray')
        >>> _ = pl.add_mesh(invalid_cells, color='lime')
        >>> pl.camera_position = pv.CameraPosition(
        ...     position=(5.1, 1.8, -4.9),
        ...     focal_point=(4.7, 1.8, 0.38),
        ...     viewup=(0.0, 1.0, 0.0),
        ... )
        >>> pl.show()

        """
        _raise_if_pointset(self)
        # Use single-precision eps by default (even if points have double precision)
        tol = tolerance if tolerance is not None else float(np.finfo(np.float32).eps)

        if planarity_tolerance is not None and pv.vtk_version_info < (9, 6, 0):
            msg = 'Planarity tolerance requires VTK 9.6 or later.'
            raise pv.VTKVersionError(msg)

        # Validate block by block so each block takes the path for its own type
        if isinstance(self, pv.MultiBlock):
            return cast(
                '_DataSetOrMultiBlockType',
                self.generic_filter(
                    'cell_validator',
                    tolerance=tolerance,
                    planarity_tolerance=planarity_tolerance,
                    size_tolerance=size_tolerance,
                ),
            )

        # A cell referencing a point id which does not exist makes VTK read out of bounds,
        # so skip the checks which dereference cell points when the connectivity is invalid
        invalid_references = _has_invalid_point_references(self)

        # Skip to avoid crash with ImageData/RectilinearGrid, see https://gitlab.kitware.com/vtk/vtk/-/work_items/20096
        skip_validator = isinstance(self, pv.Grid) or invalid_references
        if skip_validator:
            output = self.copy(deep=False)
        else:
            cell_validator = _vtk.vtkCellValidator()
            cell_validator.SetInputData(self)
            cell_validator.SetTolerance(tol)
            if pv.vtk_version_info >= (9, 6, 0):
                # vtkCellValidator stores PlanarityTolerance as static class state, so we must
                # always set it (defaulting to VTK's 0.1) to avoid leaking values across calls.
                cell_validator.SetPlanarityTolerance(
                    planarity_tolerance if planarity_tolerance is not None else 0.1
                )
            cell_validator.Update()
            output = _get_output(cell_validator, output_type=type(self))

        def post_process(mesh: DataSet) -> None:
            # Make scalars 64-bit, rename, and make them active
            # We only need 32 bits for the state, but the CellStatus enum requires 64-bit
            if skip_validator:
                validity_state = np.zeros(shape=(mesh.n_cells,), dtype=np.int64)
            else:
                validity_state = np.array(
                    mesh.cell_data['ValidityState'],
                    dtype=np.int64,
                    copy=True,
                )
            mesh.cell_data['validity_state'] = validity_state
            if not skip_validator:
                del mesh.cell_data['ValidityState']
            mesh.set_active_scalars('validity_state', preference='cell')

            set_pyvista_validity_state(mesh)

            # Extract indices of invalid cells and store as field data
            mesh.field_data['invalid'] = np.where(validity_state != 0)[0]
            for status in sorted(CellStatus, key=lambda s: s.name):
                if status == CellStatus.VALID:
                    continue
                mesh.field_data[status.name.lower()] = np.where(validity_state & status.value)[0]

        def set_pyvista_validity_state(mesh: DataSet) -> None:
            state = mesh.cell_data['validity_state']
            # Grids are checked from their geometry, other meshes from their cells
            ugrid: UnstructuredGrid | None = None
            if not isinstance(mesh, pv.Grid):
                ugrid = (
                    mesh
                    if isinstance(mesh, pv.UnstructuredGrid)
                    else mesh.cast_to_unstructured_grid()
                )

            # A cell's size cannot be computed when its points do not exist
            if not invalid_references:
                # Use points dtype eps by default
                size_tol: float = (
                    size_tolerance
                    if size_tolerance is not None
                    else np.finfo(mesh.points.dtype).eps
                )
                measured = mesh
                if isinstance(
                    mesh, (pv.RectilinearGrid, pv.StructuredGrid, pv.ExplicitStructuredGrid)
                ) and (_GHOST_ARRAY in mesh.cell_data or _GHOST_ARRAY in mesh.point_data):
                    # VTK measures the cells these types hide as empty cells, so measure the
                    # geometry of every cell without the ghost arrays
                    measured = mesh.copy(deep=False)
                    measured.cell_data.pop(_GHOST_ARRAY, None)
                    measured.point_data.pop(_GHOST_ARRAY, None)
                size_data = measured.compute_cell_sizes(
                    vertex_count=True, length=True, area=True, volume=True
                ).cell_data
                size = (
                    size_data['VertexCount']
                    + size_data['Length']
                    + size_data['Area']
                    + size_data['Volume']
                )
                # Verdict clamps triangle areas and hexahedron volumes to +/-1e30 and reports a
                # NaN one, from non-finite or overflowing points, as -1e30, summed over the
                # sub-cells of higher-order cells. Such a size is unknown; a real size beyond
                # -1e30 cannot be told apart from it. An overflowing quad measures 0 instead.
                unknown = (size_data['Area'] <= -_VERDICT_DBL_MAX) | (
                    size_data['Volume'] <= -_VERDICT_DBL_MAX
                )
                # A cell with a non-finite point cannot be measured either, which some cells,
                # such as polyhedra, report as zero. Its points are reported as non-finite.
                if ugrid is not None:
                    unknown |= _cells_with_non_finite_points(ugrid)
                size = np.where(unknown, np.nan, size)

                # NEGATIVE_SIZE
                state[size < -size_tol] |= CellStatus.NEGATIVE_SIZE

                # ZERO_SIZE
                state[np.abs(size) <= size_tol] |= CellStatus.ZERO_SIZE

            # COINCIDENT_POINTS
            if ugrid is None:
                grid = cast('Grid', mesh)
                state[_grid_coincident_cells(grid, tol)] |= CellStatus.COINCIDENT_POINTS
                # Grid connectivity is implicit, so skip the invalid point reference check below
                return

            conn = ugrid.cell_connectivity
            offset = ugrid.cell_offsets
            n_cells = ugrid.n_cells
            n_points = ugrid.n_points

            # VTK's face-based vtkCellValidator never flags 2D cells,
            # so a collapsed edge (two coincident points) is missed. Add a PyVista-side
            # check: a cell is coincident if any two of its points are within tol. This
            # applies to all cell types (also OR-ing the bit into already-caught cases).
            coincident = np.zeros(n_cells, dtype=bool)
            n_cell_points = np.diff(offset)
            valid_conn = (conn >= 0) & (conn < n_points)
            for size in np.unique(n_cell_points[n_cell_points >= 2]):
                cells = np.nonzero(n_cell_points == size)[0]
                # Gather this group's point ids as an (m, size) block via CSR offsets
                entry_ids = offset[cells, np.newaxis] + np.arange(size)[np.newaxis, :]
                pids = conn[entry_ids]
                # Skip cells with invalid connectivity (handled below); clamp for safe
                # indexing so the gather never raises on out-of-range ids.
                group_valid = np.all(valid_conn[entry_ids], axis=1)
                pts = ugrid.points[np.clip(pids, 0, n_points - 1)]
                # Non-finite points compare as not coincident; they are reported separately
                with np.errstate(invalid='ignore', over='ignore'):
                    diff = pts[:, :, np.newaxis, :] - pts[:, np.newaxis, :, :]
                    dist_sq = np.einsum('mijk,mijk->mij', diff, diff)
                iu = np.triu_indices(size, k=1)
                any_coincident = np.any(dist_sq[:, iu[0], iu[1]] <= tol * tol, axis=1)
                coincident[cells] = any_coincident & group_valid
            state[coincident] |= CellStatus.COINCIDENT_POINTS

            # INVALID_POINT_REFERENCES
            invalid_conn = ~valid_conn
            if not np.any(invalid_conn):
                return

            # Map invalid connectivity indices to cell IDs
            invalid_conn_ids = np.nonzero(invalid_conn)[0]
            cell_ids = np.searchsorted(offset, invalid_conn_ids, side='right') - 1

            # Build per-cell boolean mask
            is_invalid = np.zeros(n_cells, dtype=bool)
            is_invalid[cell_ids] = True
            state[is_invalid] |= CellStatus.INVALID_POINT_REFERENCES
            return

        post_process(output)
        return cast('_DataSetOrMultiBlockType', output)

    def transform(  # type: ignore[misc]
        self: _MeshType_co,
        trans: TransformLike,
        *,
        transform_all_input_vectors: bool = False,
        inplace: bool | None = None,
        progress_bar: bool = False,
    ) -> _MeshType_co:
        """Transform this mesh with a 4x4 transform.

        .. warning::
            When using ``transform_all_input_vectors=True``, there is
            no distinction in VTK between vectors and arrays with
            three components. This may be an issue if you have scalar
            data with three components (for example, RGB data). This will be
            improperly transformed as if it was vector data rather
            than scalar data. One possible (albeit ugly) workaround
            is to store the three components as separate scalar
            arrays.

        .. warning::
            In general, transformations give non-integer results. This
            method converts integer-typed vector data to float before
            performing the transformation. This applies to the points
            array, as well as any vector-valued data that is affected
            by the transformation. To prevent subtle bugs arising from
            in-place transformations truncating the result to integers,
            this conversion always applies to the input mesh.

        .. warning::
            Shear transformations are not supported for :class:`~pyvista.ImageData` or
            :class:`~pyvista.RectilinearGrid`, and :class:`~pyvista.RectilinearGrid` only
            supports rotations which map each axis onto a coordinate axis, that is, multiples
            of 90 degrees. If an unsupported transformation is present, a ``ValueError``
            is raised. To fully support these transformations, the input should be cast to
            :class:`~pyvista.StructuredGrid` `before` applying this filter.

        .. warning::
            A reflection reverses the orientation of
            :attr:`~pyvista.CellType.TRIANGLE_STRIP` cells and emits a ``RuntimeWarning``.
            Use :meth:`~pyvista.DataObjectFilters.triangulate` `before` applying this
            filter to preserve it.

        .. note::
            Transforming :class:`~pyvista.ImageData` modifies its
            :class:`~pyvista.ImageData.origin`,
            :class:`~pyvista.ImageData.spacing`, and
            :class:`~pyvista.ImageData.direction_matrix` properties.

        .. versionchanged:: 0.50
            Rotations which map each axis onto a coordinate axis are supported for
            :class:`~pyvista.RectilinearGrid`, whose coordinates always ascend. A
            reflection reverses or swaps index axes of an :class:`~pyvista.ImageData`,
            :class:`~pyvista.StructuredGrid` or :class:`~pyvista.ExplicitStructuredGrid` so
            its cells stay valid. In each case the
            :attr:`~pyvista.core._structured_data._StructuredDataMixin.dimensions` may be
            permuted. The points and arrays of an :class:`~pyvista.ImageData`,
            :class:`~pyvista.RectilinearGrid` or :class:`~pyvista.StructuredGrid` are
            ordered to match. An :class:`~pyvista.ExplicitStructuredGrid` keeps the order of
            its points, and its cells and cell arrays are ordered instead. The
            :attr:`~pyvista.core._structured_data._StructuredDataMixin.offset` is unchanged.

        .. versionchanged:: 0.50
            Reflecting :attr:`~pyvista.CellType.TRIANGLE_STRIP` cells emits a
            ``RuntimeWarning``.

        .. versionchanged:: 0.50
            Transforming :attr:`~pyvista.CellType.VOXEL` or :attr:`~pyvista.CellType.PIXEL`
            cells off the axes emits an :class:`~pyvista.InvalidMeshWarning`.
            Downstream computations assume these cells are axis-aligned and return
            incorrect results for them, e.g. a wrong :attr:`~pyvista.DataSet.volume`.
            Convert them to hexahedra and quads with
            :meth:`~pyvista.UnstructuredGridFilters.convert_axis_aligned_cells`.

        .. versionchanged:: 0.48.0
            The parameter ``inplace`` must be specified whereas it previously
            defaulted to ``True``.

        .. versionchanged:: 0.45.0
            Transforming :class:`~pyvista.ImageData` now returns ``ImageData``.
            Previously, :class:`~pyvista.StructuredGrid` was returned.

        .. versionchanged:: 0.46.0
            Transforming :class:`~pyvista.RectilinearGrid` now returns ``RectilinearGrid``.
            Previously, :class:`~pyvista.StructuredGrid` was returned.

        .. versionchanged:: 0.47.0
            An error is now raised instead of a warning if a transformation cannot be
            applied.

        Parameters
        ----------
        trans : TransformLike
            Accepts a vtk transformation object or a 4x4
            transformation matrix.

        transform_all_input_vectors : bool, default: False
            When ``True``, all arrays with three components are
            transformed. Otherwise, only the normals and vectors are
            transformed. See the warning for more details.

        inplace : bool
            When ``True``, modifies the dataset in-place and returned dataset is
            the same dataset. When ``False`` a new transformed dataset is
            returned with the original unchanged. The value of this parameter
            must be explicitly set.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        output : DataSet | MultiBlock
            Transformed dataset. Return type matches input.

        See Also
        --------
        pyvista.Transform
            Describe linear transformations via a 4x4 matrix.
        pyvista.Prop3D.transform
            Transform an actor.

        Examples
        --------
        Translate a mesh by ``(50, 100, 200)``.

        >>> import numpy as np
        >>> from pyvista import examples
        >>> mesh = examples.load_airplane()

        Here a 4x4 :class:`numpy.ndarray` is used, but any :data:`~pyvista.typing.TransformLike`
        is accepted.

        >>> transform_matrix = np.array(
        ...     [
        ...         [1, 0, 0, 50],
        ...         [0, 1, 0, 100],
        ...         [0, 0, 1, 200],
        ...         [0, 0, 0, 1],
        ...     ]
        ... )
        >>> transformed = mesh.transform(transform_matrix, inplace=False)
        >>> transformed.plot(show_edges=True)

        """
        # Deprecated v0.45, convert to error in v0.48, remove v0.51
        if inplace is None:
            # if inplace is None user has not explicitly opted into inplace behavior
            if version_info >= (0, 51):  # pragma: no cover
                msg = 'Remove this deprecation and update the docstring value/type for inplace.'
                raise RuntimeError(msg)

            msg = (
                f'The default value of `inplace` for the filter '
                f'`{self.__class__.__name__}.transform` will change in the future. '
                'Previously it defaulted to `True`, but will change to `False`. '
                'Explicitly set `inplace` to `True` or `False`.'
            )
            raise DeprecationError(msg)

        if isinstance(self, pv.MultiBlock):
            return self.generic_filter(
                'transform',
                trans=trans,
                transform_all_input_vectors=transform_all_input_vectors,
                inplace=inplace,
                progress_bar=progress_bar,
            )

        t = trans if isinstance(trans, Transform) else Transform(trans)

        if t.matrix[3, 3] == 0:
            msg = 'Transform element (3,3), the inverse scale term, is zero'
            raise ValueError(msg)

        # Validate before this mesh is modified below
        rectilinear_components = (
            _rectilinear_transform_components(t) if isinstance(self, pv.RectilinearGrid) else None
        )

        # Optimization: build the attribute wrappers once; they refer to the same VTK objects
        # for the whole filter, including after copy_from, so reusing them is safe
        point_data = self.point_data
        cell_data = self.cell_data
        point_vectors, cell_vectors = _transform_vector_names(
            point_data,
            cell_data,
            (self.n_points, self.n_cells),
            all_vectors=transform_all_input_vectors,
        )

        # vtkTransformFilter truncates the result if the input is an integer type, so convert
        # this mesh in place (creating a new copy would be harmful much more often)
        float_dtype = _points_dtype() or np.dtype(np.float32)
        if _convert_transform_input_to_float(
            self, [(point_data, point_vectors), (cell_data, cell_vectors)], float_dtype
        ):
            warn_external(
                'Integer points, vector, and normal data (if any) of the input mesh '
                f'have been converted to ``np.{float_dtype.name}``. '
                'This is necessary in order to transform properly.',
            )

        # vtkTransformFilter doesn't respect active scalars.  We need to track this
        active_point_scalars_name: str | None = point_data.active_scalars_name
        active_cell_scalars_name: str | None = cell_data.active_scalars_name
        active_tensors_info = self.active_tensors_info

        output = self if inplace else self.__class__()

        # A grid's structure carries the transformation, so the filter is only needed for
        # its vector arrays
        filter_needed = not isinstance(output, pv.Grid) or _has_arrays_to_transform(
            point_vectors, cell_vectors
        )

        if isinstance(self, pv.UnstructuredGrid):
            _warn_off_axis_cells(self, t.matrix)

        # A non-finite matrix, or a determinant that overflows, is not a reflection
        with np.errstate(invalid='ignore', over='ignore'):
            reflects = np.linalg.det(t.matrix[:3, :3]) < 0
        if reflects:
            _warn_reflected_strips(self)

        # vtkTransformFilter sometimes doesn't transform all vector arrays
        # when there are active point/cell scalars. Use this workaround
        self.set_active_scalars(None)

        try:
            if filter_needed:
                alg = _vtk.vtkTransformFilter()
                alg.SetInputDataObject(self)
                alg.SetTransform(t)
                alg.SetTransformAllInputVectors(transform_all_input_vectors)

                _update_alg(alg, progress_bar=progress_bar, message='Transforming')
                vtk_filter_output = _get_output(alg, output_type=pv.DataSet)
                if reflects:
                    vtk_filter_output = _mirror_cells(vtk_filter_output)
                if isinstance(vtk_filter_output, pv.UnstructuredGrid):
                    _align_voxels_and_pixels(vtk_filter_output, t.matrix)
            else:
                vtk_filter_output = self

            # The output has the class of this mesh
            if isinstance(output, pv.ImageData) and isinstance(self, pv.ImageData):
                _orient_image_structure(output, self, t)
                if filter_needed or not inplace:
                    _copy_transformed_arrays(output, vtk_filter_output, copy=not inplace)
            elif (
                isinstance(output, pv.RectilinearGrid)
                and isinstance(self, pv.RectilinearGrid)
                and rectilinear_components is not None
            ):
                _, scale, axes = rectilinear_components
                # Captured before the axes are permuted, which is in place when inplace=True
                dimensions = self.dimensions
                offset = self.offset
                _transform_rectilinear_axes(output, self, rectilinear_components)
                output.offset = offset
                if filter_needed or not inplace:
                    _copy_transformed_arrays(output, vtk_filter_output, copy=not inplace)
                _reorder_structured_arrays(output, dimensions, axes=axes, signs=scale)
            else:
                # A shallow copy leaves the output sharing everything but the points with
                # the filter's own output, which is only safe when transforming in place
                output.copy_from(vtk_filter_output, deep=not inplace)

            if reflects and isinstance(
                output, (pv.ImageData, pv.StructuredGrid, pv.ExplicitStructuredGrid)
            ):
                _mirror_structured(output, t.matrix)

            # Make the previously active scalars of the output active again
            if output is not self:
                output.point_data.active_scalars_name = active_point_scalars_name
                output.cell_data.active_scalars_name = active_cell_scalars_name
            # The active tensors are cached on the dataset as well as in the attributes
            output._active_tensors_info = active_tensors_info
        finally:
            # Make the previously active scalars of this mesh active again
            point_data.active_scalars_name = active_point_scalars_name
            cell_data.active_scalars_name = active_cell_scalars_name

        return output

    def reflect(  # type: ignore[misc]
        self: _MeshType_co,
        normal: VectorLikeFloat,
        *,
        point: VectorLikeFloat | None = None,
        inplace: bool = False,
        transform_all_input_vectors: bool = False,
        progress_bar: bool = False,
    ) -> _MeshType_co:
        """Reflect a dataset across a plane.

        .. warning::
            A reflection reverses the orientation of
            :attr:`~pyvista.CellType.TRIANGLE_STRIP` cells and emits a ``RuntimeWarning``.
            Use :meth:`~pyvista.DataObjectFilters.triangulate` `before` applying this
            filter to preserve it.

        .. note::
            See also the notes at :func:`transform` which is used by this filter
            under the hood.

        Parameters
        ----------
        normal : VectorLikeFloat
            Normal direction for reflection.

        point : VectorLikeFloat
            Point which, along with ``normal``, defines the reflection
            plane. If not specified, this is the origin.

        inplace : bool, default: False
            When ``True``, modifies the dataset in-place.

        transform_all_input_vectors : bool, default: False
            When ``True``, all input vectors are transformed. Otherwise,
            only the points, normals, and active vectors are transformed.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        output : DataSet | MultiBlock
            Reflected dataset. Return type matches input.

        See Also
        --------
        pyvista.Transform.reflect
            Concatenate a reflection matrix with a transformation.

        Examples
        --------
        >>> from pyvista import examples
        >>> mesh = examples.load_airplane()
        >>> mesh = mesh.reflect((0, 0, 1), point=(0, 0, -100))
        >>> mesh.plot(show_edges=True)

        """
        t = Transform().reflect(normal, point=point)
        return self.transform(
            t,
            transform_all_input_vectors=transform_all_input_vectors,
            inplace=inplace,
            progress_bar=progress_bar,
        )

    def rotate_x(  # type: ignore[misc]
        self: _MeshType_co,
        angle: float,
        *,
        point: VectorLikeFloat | None = None,
        transform_all_input_vectors: bool = False,
        inplace: bool = False,
    ) -> _MeshType_co:
        """Rotate mesh about the x-axis.

        .. note::
            See also the notes at :func:`transform` which is used by this filter
            under the hood.

        Parameters
        ----------
        angle : float
            Angle in degrees to rotate about the x-axis.

        point : VectorLikeFloat, optional
            Point to rotate about. Defaults to origin.

        transform_all_input_vectors : bool, default: False
            When ``True``, all input vectors are
            transformed. Otherwise, only the points, normals, and
            active vectors are transformed.

        inplace : bool, default: False
            Updates mesh in-place.

        Returns
        -------
        output : DataSet | MultiBlock
            Rotated dataset. Return type matches input.

        See Also
        --------
        pyvista.Transform.rotate_x
            Concatenate a rotation about the x-axis with a transformation.

        Examples
        --------
        Rotate a mesh 30 degrees about the x-axis.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> rot = mesh.rotate_x(30, inplace=False)

        Plot the rotated mesh.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(rot)
        >>> _ = pl.add_mesh(mesh, style='wireframe', line_width=3)
        >>> _ = pl.add_axes_at_origin()
        >>> pl.show()

        """
        t = Transform().rotate_x(angle, point=point)
        return self.transform(
            t,
            transform_all_input_vectors=transform_all_input_vectors,
            inplace=inplace,
        )

    def rotate_y(  # type: ignore[misc]
        self: _MeshType_co,
        angle: float,
        *,
        point: VectorLikeFloat | None = None,
        transform_all_input_vectors: bool = False,
        inplace: bool = False,
    ) -> _MeshType_co:
        """Rotate mesh about the y-axis.

        .. note::
            See also the notes at :func:`transform` which is used by this filter
            under the hood.

        Parameters
        ----------
        angle : float
            Angle in degrees to rotate about the y-axis.

        point : VectorLikeFloat, optional
            Point to rotate about.

        transform_all_input_vectors : bool, default: False
            When ``True``, all input vectors are transformed. Otherwise, only
            the points, normals, and active vectors are transformed.

        inplace : bool, default: False
            Updates mesh in-place.

        Returns
        -------
        output : DataSet | MultiBlock
            Rotated dataset. Return type matches input.

        See Also
        --------
        pyvista.Transform.rotate_y
            Concatenate a rotation about the y-axis with a transformation.

        Examples
        --------
        Rotate a cube 30 degrees about the y-axis.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> rot = mesh.rotate_y(30, inplace=False)

        Plot the rotated mesh.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(rot)
        >>> _ = pl.add_mesh(mesh, style='wireframe', line_width=3)
        >>> _ = pl.add_axes_at_origin()
        >>> pl.show()

        """
        t = Transform().rotate_y(angle, point=point)
        return self.transform(
            t,
            transform_all_input_vectors=transform_all_input_vectors,
            inplace=inplace,
        )

    def rotate_z(  # type: ignore[misc]
        self: _MeshType_co,
        angle: float,
        *,
        point: VectorLikeFloat | None = None,
        transform_all_input_vectors: bool = False,
        inplace: bool = False,
    ) -> _MeshType_co:
        """Rotate mesh about the z-axis.

        .. note::
            See also the notes at :func:`transform` which is used by this filter
            under the hood.

        Parameters
        ----------
        angle : float
            Angle in degrees to rotate about the z-axis.

        point : VectorLikeFloat, optional
            Point to rotate about. Defaults to origin.

        transform_all_input_vectors : bool, default: False
            When ``True``, all input vectors are
            transformed. Otherwise, only the points, normals, and
            active vectors are transformed.

        inplace : bool, default: False
            Updates mesh in-place.

        Returns
        -------
        output : DataSet | MultiBlock
            Rotated dataset. Return type matches input.

        See Also
        --------
        pyvista.Transform.rotate_z
            Concatenate a rotation about the z-axis with a transformation.

        Examples
        --------
        Rotate a mesh 30 degrees about the z-axis.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> rot = mesh.rotate_z(30, inplace=False)

        Plot the rotated mesh.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(rot)
        >>> _ = pl.add_mesh(mesh, style='wireframe', line_width=3)
        >>> _ = pl.add_axes_at_origin()
        >>> pl.show()

        """
        t = Transform().rotate_z(angle, point=point)
        return self.transform(
            t,
            transform_all_input_vectors=transform_all_input_vectors,
            inplace=inplace,
        )

    def rotate_vector(  # type: ignore[misc]
        self: _MeshType_co,
        vector: VectorLikeFloat,
        angle: float,
        *,
        point: VectorLikeFloat | None = None,
        transform_all_input_vectors: bool = False,
        inplace: bool = False,
    ) -> _MeshType_co:
        """Rotate mesh about a vector.

        .. note::
            See also the notes at :func:`transform` which is used by this filter
            under the hood.

        Parameters
        ----------
        vector : VectorLikeFloat
            Vector to rotate about.

        angle : float
            Angle to rotate.

        point : VectorLikeFloat, optional
            Point to rotate about. Defaults to origin.

        transform_all_input_vectors : bool, default: False
            When ``True``, all input vectors are
            transformed. Otherwise, only the points, normals, and
            active vectors are transformed.

        inplace : bool, default: False
            Updates mesh in-place.

        Returns
        -------
        output : DataSet | MultiBlock
            Rotated dataset. Return type matches input.

        See Also
        --------
        pyvista.Transform.rotate_vector
            Concatenate a rotation about a vector with a transformation.

        Examples
        --------
        Rotate a mesh 30 degrees about the ``(1, 1, 1)`` axis.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> rot = mesh.rotate_vector((1, 1, 1), 30, inplace=False)

        Plot the rotated mesh.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(rot)
        >>> _ = pl.add_mesh(mesh, style='wireframe', line_width=3)
        >>> _ = pl.add_axes_at_origin()
        >>> pl.show()

        """
        t = Transform().rotate_vector(vector, angle, point=point)
        return self.transform(
            t,
            transform_all_input_vectors=transform_all_input_vectors,
            inplace=inplace,
        )

    def rotate(  # type: ignore[misc]
        self: _MeshType_co,
        rotation: RotationLike,
        *,
        point: VectorLikeFloat | None = None,
        transform_all_input_vectors: bool = False,
        inplace: bool = False,
    ) -> _MeshType_co:
        """Rotate mesh about a point with a rotation matrix or ``Rotation`` object.

        .. note::
            See also the notes at :func:`transform` which is used by this filter
            under the hood.

        Parameters
        ----------
        rotation : RotationLike
            3x3 rotation matrix or a SciPy ``Rotation`` object.

        point : VectorLikeFloat, optional
            Point to rotate about. Defaults to origin.

        transform_all_input_vectors : bool, default: False
            When ``True``, all input vectors are
            transformed. Otherwise, only the points, normals, and
            active vectors are transformed.

        inplace : bool, default: False
            Updates mesh in-place.

        Returns
        -------
        output : DataSet | MultiBlock
            Rotated dataset. Return type matches input.

        See Also
        --------
        pyvista.Transform.rotate
            Concatenate a rotation matrix with a transformation.

        Examples
        --------
        Define a rotation. Here, a 3x3 matrix is used which rotates about the z-axis by
        60 degrees.

        >>> import pyvista as pv
        >>> rotation = [
        ...     [0.5, -0.8660254, 0.0],
        ...     [0.8660254, 0.5, 0.0],
        ...     [0.0, 0.0, 1.0],
        ... ]

        Use the rotation to rotate a cone about its tip.

        >>> mesh = pv.Cone()
        >>> tip = (0.5, 0.0, 0.0)
        >>> rot = mesh.rotate(rotation, point=tip)

        Plot the rotated mesh.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(rot)
        >>> _ = pl.add_mesh(mesh, style='wireframe', line_width=3)
        >>> _ = pl.add_axes_at_origin()
        >>> pl.show()

        """
        t = Transform().rotate(rotation, point=point)
        return self.transform(
            t,
            transform_all_input_vectors=transform_all_input_vectors,
            inplace=inplace,
        )

    def translate(  # type: ignore[misc]
        self: _MeshType_co,
        xyz: VectorLikeFloat,
        transform_all_input_vectors: bool = False,  # noqa: FBT001, FBT002
        inplace: bool = False,  # noqa: FBT001, FBT002
    ) -> _MeshType_co:
        """Translate the mesh.

        .. note::
            See also the notes at :func:`transform` which is used by this filter
            under the hood.

        Parameters
        ----------
        xyz : VectorLikeFloat
            A vector of three floats.

        transform_all_input_vectors : bool, default: False
            When ``True``, all input vectors are
            transformed. Otherwise, only the points, normals, and
            active vectors are transformed.

        inplace : bool, default: False
            Updates mesh in-place.

        Returns
        -------
        output : DataSet | MultiBlock
            Translated dataset. Return type matches input.

        See Also
        --------
        pyvista.Transform.translate
            Concatenate a translation matrix with a transformation.

        Examples
        --------
        Create a sphere and translate it by ``(2, 1, 2)``.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> mesh.center
        (0.0, 0.0, 0.0)
        >>> trans = mesh.translate((2, 1, 2), inplace=False)
        >>> trans.center
        (2.0, 1.0, 2.0)

        """
        transform = Transform().translate(xyz)
        return self.transform(
            transform,
            transform_all_input_vectors=transform_all_input_vectors,
            inplace=inplace,
        )

    def scale(  # type: ignore[misc]
        self: _MeshType_co,
        xyz: float | VectorLikeFloat,
        *,
        transform_all_input_vectors: bool = False,
        inplace: bool = False,
        point: VectorLikeFloat | None = None,
    ) -> _MeshType_co:
        """Scale the mesh.

        .. note::
            See also the notes at :func:`transform` which is used by this filter
            under the hood.

        Parameters
        ----------
        xyz : float | VectorLikeFloat
            A vector sequence defining the scale factors along x, y, and z. If
            a scalar, the same uniform scale is used along all three axes.

        transform_all_input_vectors : bool, default: False
            When ``True``, all input vectors are transformed. Otherwise, only
            the points, normals, and active vectors are transformed.

        inplace : bool, default: False
            Updates mesh in-place.

        point : VectorLikeFloat, optional
            Point to scale from. Defaults to origin.

        Returns
        -------
        output : DataSet | MultiBlock
            Scaled dataset. Return type matches input.

        See Also
        --------
        pyvista.Transform.scale
            Concatenate a scale matrix with a transformation.

        pyvista.DataObjectFilters.resize
            Resize a mesh.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> mesh1 = examples.download_teapot()
        >>> mesh2 = mesh1.scale([10.0, 10.0, 10.0], inplace=False)

        Plot meshes side-by-side

        >>> pl = pv.Plotter(shape=(1, 2))
        >>> # Create plot with unscaled mesh
        >>> pl.subplot(0, 0)
        >>> _ = pl.add_mesh(mesh1)
        >>> pl.show_axes()
        >>> _ = pl.show_grid()
        >>> # Create plot with scaled mesh
        >>> pl.subplot(0, 1)
        >>> _ = pl.add_mesh(mesh2)
        >>> pl.show_axes()
        >>> _ = pl.show_grid()
        >>> pl.show(cpos='xy')

        """
        transform = Transform().scale(xyz, point=point)
        return self.transform(
            transform,
            transform_all_input_vectors=transform_all_input_vectors,
            inplace=inplace,
        )

    def resize(  # type: ignore[misc]
        self: _MeshType_co,
        *,
        bounds: VectorLikeFloat | None = None,
        bounds_size: float | VectorLikeFloat | None = None,
        length: float | None = None,
        center: VectorLikeFloat | None = None,
        preserve_aspect_ratio: bool | None = None,
        transform_all_input_vectors: bool = False,
        inplace: bool = False,
    ) -> _MeshType_co:
        """Resize the dataset's bounds.

        This filter rescales and translates the mesh to fit specified bounds. This is useful for
        normalizing datasets, changing units, or fitting datasets into specific coordinate ranges.

        It has three independent use cases:

        #. Use ``bounds`` to set the mesh's :attr:`~pyvista.DataSet.bounds` directly.
        #. Use ``bounds_size`` to set the mesh's ``bounds_size`` directly.
        #. Use ``length`` to set the mesh's diagonal ``length`` directly.

        By default, the ``bounds_size`` and ``length`` options resize the mesh so that its
        ``center`` is unchanged. Optionally, ``center`` may be set explicitly for these cases.

        .. versionadded:: 0.46

        See Also
        --------
        :meth:`scale`, :meth:`translate`
            Scale and/or translate a mesh. Used internally by :meth:`resize`.

        Parameters
        ----------
        bounds : VectorLikeFloat, optional
            Target :attr:`~pyvista.DataSet.bounds` for the resized dataset in the format
            ``[xmin, xmax, ymin, ymax, zmin, zmax]``. If provided, the dataset is scaled and
            translated to fit exactly within these bounds. Cannot be used together with
            ``bounds_size``, ``length``, or ``center``.

        bounds_size : float | VectorLikeFloat, optional
            Target size of the :attr:`~pyvista.DataSet.bounds` for the resized dataset. Use a
            single float to specify the size of all three axes, or a 3-element vector to set the
            size of each axis independently. Cannot be used together with ``bounds`` or ``length``.

        length : float, optional
            Target length of the :attr:`~pyvista.DataSet.bounds` for the resized dataset.
            Cannot be used together with ``bounds`` or ``bounds_size``.

            .. versionadded:: 0.47

        center : VectorLikeFloat, optional
            Center of the resized dataset in ``[x, y, z]``. By default, the mesh's
            :attr:`~pyvista.DataSet.center` is used. Only used when ``bounds_size`` or ``length``
            is specified.

        preserve_aspect_ratio : bool, optional
            Whether to preserve the dataset's aspect ratio during resizing.

            - If ``True``, a uniform scale factor is applied. For ``bounds`` and
              ``bounds_size``, the specified values are treated as maximum extents
              rather than exact targets.
            - If ``False``, each axis is scaled independently to exactly match the
              requested ``bounds`` or ``bounds_size``.

            By default, ``bounds`` and ``bounds_size`` use independent axis scaling,
            while ``length`` preserves the aspect ratio. This parameter can be used to
            enable aspect ratio preservation for ``bounds`` and ``bounds_size``.

            .. versionadded:: 0.49

        transform_all_input_vectors : bool, default: False
            When ``True``, all input vectors are transformed as part of the resize. Otherwise, only
            the points, normals, and active vectors are transformed.

        inplace : bool, default: False
            If True, the dataset is modified in place. If False, a new dataset is returned.

        Returns
        -------
        output : DataSet | MultiBlock
            Resized dataset. Return type matches input.

        Examples
        --------
        Load a mesh with asymmetric bounds and show them.

        >>> import pyvista as pv
        >>> mesh = pv.Cube(
        ...     x_length=1.0, y_length=2.0, z_length=3.0, center=(1.0, 2.0, 3.0)
        ... )
        >>> mesh.bounds
        BoundsTuple(x_min = 0.5,
                    x_max = 1.5,
                    y_min = 1.0,
                    y_max = 3.0,
                    z_min = 1.5,
                    z_max = 4.5)

        Resize it to fit specific bounds.

        >>> resized = mesh.resize(bounds=[-1, 2, -3, 4, -5, 6])
        >>> resized.bounds
        BoundsTuple(x_min = -1.0,
                    x_max =  2.0,
                    y_min = -3.0,
                    y_max =  4.0,
                    z_min = -5.0,
                    z_max =  6.0)

        Resize the mesh so its diagonal length is ``4.0``. The mesh's center is unchanged.

        >>> resized = mesh.resize(length=4.0)
        >>> resized.length
        4.0
        >>> resized.center
        (1.0, 2.0, 3.0)

        Resize the mesh so its size is ``4.0``. The mesh's center is again unchanged.

        >>> resized = mesh.resize(bounds_size=4.0)
        >>> resized.bounds_size
        (4.0, 4.0, 4.0)
        >>> resized.center
        (1.0, 2.0, 3.0)
        >>> resized.bounds
        BoundsTuple(x_min = -1.0,
                    x_max =  3.0,
                    y_min =  0.0,
                    y_max =  4.0,
                    z_min =  1.0,
                    z_max =  5.0)

        Specify a different size for each axis and set the desired center.

        >>> resized = mesh.resize(bounds_size=(2.0, 1.0, 0.5), center=(1.0, 0.5, 0.25))
        >>> resized.bounds_size
        (2.0, 1.0, 0.5)
        >>> resized.center
        (1.0, 0.5, 0.25)

        Center the mesh at the origin and normalize its bounds to ``1.0``.

        >>> resized = mesh.resize(bounds_size=1.0, center=(0.0, 0.0, 0.0))
        >>> resized.bounds
        BoundsTuple(x_min = -0.5,
                    x_max =  0.5,
                    y_min = -0.5,
                    y_max =  0.5,
                    z_min = -0.5,
                    z_max =  0.5)

        Normalize it again, but preserve the aspect ratio. Its 1:2:3 x-y-z bounds
        ratio is preserved.

        >>> resized = mesh.resize(
        ...     bounds_size=1.0, center=(0.0, 0.0, 0.0), preserve_aspect_ratio=True
        ... )
        >>> resized.bounds
        BoundsTuple(x_min = -0.1666,
                    x_max =  0.1666,
                    y_min = -0.3333,
                    y_max =  0.3333,
                    z_min = -0.5,
                    z_max =  0.5)
        >>> resized.bounds_size
        (0.3333, 0.6666, 1.0)

        """
        if self.is_empty:
            return self.copy()
        bounds_set = bounds is not None
        length_set = length is not None
        bounds_size_set = bounds_size is not None
        n_set = bounds_set + length_set + bounds_size_set
        if n_set == 0:
            msg = (
                '`bounds`, `bounds_size`, and `length` cannot all be None. '
                'Choose one resizing method.'
            )
            raise ValueError(msg)
        elif n_set > 1:
            msg = (
                'Cannot specify more than one resizing method. Choose either `bounds`, '
                '`bounds_size`, or `length` independently.'
            )
            raise ValueError(msg)

        if preserve_aspect_ratio is False and length_set:
            msg = (
                '`preserve_aspect_ratio=False` cannot be used with `length` since '
                '`length` resizing always preserves the aspect ratio.'
            )
            raise ValueError(msg)

        if bounds is not None:
            if center is not None:
                msg = '`center` can only be used with the `bounds_size` and `length` parameters.'
                raise ValueError(msg)

            target_bounds3x2 = _validation.validate_array(
                bounds, must_have_shape=6, reshape_to=(3, 2), name='bounds'
            )
            target_size = np.diff(target_bounds3x2.T, axis=0)[0]
            current_center = np.array(self.center)
            target_center = np.mean(target_bounds3x2, axis=1)

        else:
            if bounds_size is not None:
                target_size = _validation.validate_array3(
                    bounds_size,
                    broadcast=True,
                    name='bounds_size',
                    must_be_in_range=[0, np.inf],
                    strict_lower_bound=True,
                )
            else:
                valid_length = _validation.validate_number(
                    cast('float', length),
                    name='length',
                    must_be_in_range=[0, np.inf],
                    strict_lower_bound=True,
                )
                target_size = np.array(self.bounds_size) * valid_length / self.length
            current_center = np.array(self.center)
            target_center = (
                current_center
                if center is None
                else _validation.validate_array3(center, name='center')
            )

        current_size = self.bounds_size
        scale_factors = target_size * _reciprocal(current_size, value_if_division_by_zero=1.0)

        if preserve_aspect_ratio:
            scale_factors = np.full(3, scale_factors.min())

        # Apply transformation
        transform = pv.Transform()
        transform.translate(-current_center)
        transform.scale(scale_factors)
        transform.translate(target_center)
        return self.transform(
            transform, transform_all_input_vectors=transform_all_input_vectors, inplace=inplace
        )

    def flip_x(  # type: ignore[misc]
        self: _MeshType_co,
        *,
        point: VectorLikeFloat | None = None,
        transform_all_input_vectors: bool = False,
        inplace: bool = False,
    ) -> _MeshType_co:
        """Flip mesh about the x-axis.

        .. note::
            See also the notes at :func:`transform` which is used by this filter
            under the hood.

        Parameters
        ----------
        point : VectorLikeFloat, optional
            Point to rotate about. Defaults to center of mesh at
            :attr:`~pyvista.DataSet.center`.

        transform_all_input_vectors : bool, default: False
            When ``True``, all input vectors are
            transformed. Otherwise, only the points, normals, and
            active vectors are transformed.

        inplace : bool, default: False
            Updates mesh in-place.

        Returns
        -------
        output : DataSet | MultiBlock
            Flipped dataset. Return type matches input.

        See Also
        --------
        pyvista.Transform.flip_x
            Concatenate a reflection about the x-axis with a transformation.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> pl = pv.Plotter(shape=(1, 2))
        >>> pl.subplot(0, 0)
        >>> pl.show_axes()
        >>> mesh1 = examples.download_teapot()
        >>> _ = pl.add_mesh(mesh1)
        >>> pl.subplot(0, 1)
        >>> pl.show_axes()
        >>> mesh2 = mesh1.flip_x(inplace=False)
        >>> _ = pl.add_mesh(mesh2)
        >>> pl.show(cpos='xy')

        """
        if point is None:
            point = self.center
        t = Transform().reflect((1, 0, 0), point=point)
        return self.transform(
            t,
            transform_all_input_vectors=transform_all_input_vectors,
            inplace=inplace,
        )

    def flip_y(  # type: ignore[misc]
        self: _MeshType_co,
        *,
        point: VectorLikeFloat | None = None,
        transform_all_input_vectors: bool = False,
        inplace: bool = False,
    ) -> _MeshType_co:
        """Flip mesh about the y-axis.

        .. note::
            See also the notes at :func:`transform` which is used by this filter
            under the hood.

        Parameters
        ----------
        point : VectorLikeFloat, optional
            Point to rotate about. Defaults to center of mesh at
            :attr:`~pyvista.DataSet.center`.

        transform_all_input_vectors : bool, default: False
            When ``True``, all input vectors are
            transformed. Otherwise, only the points, normals, and
            active vectors are transformed.

        inplace : bool, default: False
            Updates mesh in-place.

        Returns
        -------
        output : DataSet | MultiBlock
            Flipped dataset. Return type matches input.

        See Also
        --------
        pyvista.Transform.flip_y
            Concatenate a reflection about the y-axis with a transformation.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> pl = pv.Plotter(shape=(1, 2))
        >>> pl.subplot(0, 0)
        >>> pl.show_axes()
        >>> mesh1 = examples.download_teapot()
        >>> _ = pl.add_mesh(mesh1)
        >>> pl.subplot(0, 1)
        >>> pl.show_axes()
        >>> mesh2 = mesh1.flip_y(inplace=False)
        >>> _ = pl.add_mesh(mesh2)
        >>> pl.show(cpos='xy')

        """
        if point is None:
            point = self.center
        t = Transform().reflect((0, 1, 0), point=point)
        return self.transform(
            t,
            transform_all_input_vectors=transform_all_input_vectors,
            inplace=inplace,
        )

    def flip_z(  # type: ignore[misc]
        self: _MeshType_co,
        *,
        point: VectorLikeFloat | None = None,
        transform_all_input_vectors: bool = False,
        inplace: bool = False,
    ) -> _MeshType_co:
        """Flip mesh about the z-axis.

        .. note::
            See also the notes at :func:`transform` which is used by this filter
            under the hood.

        Parameters
        ----------
        point : VectorLikeFloat, optional
            Point to rotate about. Defaults to center of mesh at
            :attr:`~pyvista.DataSet.center`.

        transform_all_input_vectors : bool, default: False
            When ``True``, all input vectors are
            transformed. Otherwise, only the points, normals, and
            active vectors are transformed.

        inplace : bool, default: False
            Updates mesh in-place.

        Returns
        -------
        output : DataSet | MultiBlock
            Flipped dataset. Return type matches input.

        See Also
        --------
        pyvista.Transform.flip_z
            Concatenate a reflection about the z-axis with a transformation.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> pl = pv.Plotter(shape=(1, 2))
        >>> pl.subplot(0, 0)
        >>> pl.show_axes()
        >>> mesh1 = examples.download_teapot().rotate_x(90, inplace=False)
        >>> _ = pl.add_mesh(mesh1)
        >>> pl.subplot(0, 1)
        >>> pl.show_axes()
        >>> mesh2 = mesh1.flip_z(inplace=False)
        >>> _ = pl.add_mesh(mesh2)
        >>> pl.show(cpos='xz')

        """
        if point is None:
            point = self.center
        t = Transform().reflect((0, 0, 1), point=point)
        return self.transform(
            t,
            transform_all_input_vectors=transform_all_input_vectors,
            inplace=inplace,
        )

    def flip_normal(  # type: ignore[misc]
        self: _MeshType_co,
        normal: VectorLikeFloat,
        *,
        point: VectorLikeFloat | None = None,
        transform_all_input_vectors: bool = False,
        inplace: bool = False,
    ) -> _MeshType_co:
        """Flip mesh about the normal.

        .. note::
            See also the notes at :func:`transform` which is used by this filter
            under the hood.

        Parameters
        ----------
        normal : VectorLikeFloat
           Normal vector to flip about.

        point : VectorLikeFloat, optional
            Point to rotate about. Defaults to center of mesh at
            :attr:`~pyvista.DataSet.center`.

        transform_all_input_vectors : bool, default: False
            When ``True``, all input vectors are
            transformed. Otherwise, only the points, normals, and
            active vectors are transformed.

        inplace : bool, default: False
            Updates mesh in-place.

        Returns
        -------
        output : DataSet | MultiBlock
            Dataset flipped about its normal. Return type matches input.

        See Also
        --------
        pyvista.Transform.reflect
            Concatenate a reflection matrix with a transformation.

        Examples
        --------
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> pl = pv.Plotter(shape=(1, 2))
        >>> pl.subplot(0, 0)
        >>> pl.show_axes()
        >>> mesh1 = examples.download_teapot()
        >>> _ = pl.add_mesh(mesh1)
        >>> pl.subplot(0, 1)
        >>> pl.show_axes()
        >>> mesh2 = mesh1.flip_normal([1.0, 1.0, 1.0], inplace=False)
        >>> _ = pl.add_mesh(mesh2)
        >>> pl.show(cpos='xy')

        """
        if point is None:
            point = self.center
        t = Transform().reflect(normal, point=point)
        return self.transform(
            t,
            transform_all_input_vectors=transform_all_input_vectors,
            inplace=inplace,
        )

    # fmt: off
    # ruff: disable[E501]
    @overload  # DataSet, return_clipped=False
    def _clip_with_function(self: DataSet, function: _vtk.vtkImplicitFunction | None, *, invert: bool = ..., value: float = ..., return_clipped: Literal[False] = ..., progress_bar: bool = ..., crinkle: bool = ...) -> DataSet: ...  # type: ignore[misc]
    @overload  # DataSet, return_clipped=True
    def _clip_with_function(self: DataSet, function: _vtk.vtkImplicitFunction | None, *, invert: bool = ..., value: float = ..., return_clipped: Literal[True], progress_bar: bool = ..., crinkle: bool = ...) -> tuple[DataSet, DataSet]: ...  # type: ignore[misc]
    @overload  # DataSet, return_clipped not known
    def _clip_with_function(self: DataSet, function: _vtk.vtkImplicitFunction | None, *, invert: bool = ..., value: float = ..., return_clipped: bool = ..., progress_bar: bool = ..., crinkle: bool = ...) -> DataSet | tuple[DataSet, DataSet]: ...  # type: ignore[misc]
    @overload  # MultiBlock, return_clipped=False
    def _clip_with_function(self: MultiBlock, function: _vtk.vtkImplicitFunction | None, *, invert: bool = ..., value: float = ..., return_clipped: Literal[False] = ..., progress_bar: bool = ..., crinkle: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock, return_clipped=True
    def _clip_with_function(self: MultiBlock, function: _vtk.vtkImplicitFunction | None, *, invert: bool = ..., value: float = ..., return_clipped: Literal[True], progress_bar: bool = ..., crinkle: bool = ...) -> tuple[MultiBlock, MultiBlock]: ...  # type: ignore[misc]
    @overload  # MultiBlock, return_clipped not known
    def _clip_with_function(self: MultiBlock, function: _vtk.vtkImplicitFunction | None, *, invert: bool = ..., value: float = ..., return_clipped: bool = ..., progress_bar: bool = ..., crinkle: bool = ...) -> MultiBlock | tuple[MultiBlock, MultiBlock]: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def _clip_with_function(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        function: _vtk.vtkImplicitFunction | None,
        *,
        invert: bool = True,
        value: float = 0.0,
        return_clipped: bool = False,
        progress_bar: bool = False,
        crinkle: bool = False,
    ) -> DataSet | MultiBlock | tuple[DataSet | MultiBlock, DataSet | MultiBlock]:
        """Clip using an implicit function, or the active scalars if it is ``None``."""
        source = self
        if crinkle:
            source, active_scalars_info = _Crinkler._add_cell_ids(self)

        # Need to cast PointSet to PolyData since vtkTableBasedClipDataSet is broken
        # with vtk 9.4.X, see https://gitlab.kitware.com/vtk/vtk/-/issues/19649
        apply_vtk_94x_patch = (
            isinstance(self, pv.PointSet)
            and pv.vtk_version_info >= (9, 4)
            and pv.vtk_version_info < (9, 5)
        )
        mesh_in = source.cast_to_poly_points() if apply_vtk_94x_patch else _clip_input(source)

        alg = _clipper(mesh_in)
        alg.SetInputDataObject(mesh_in)  # Use the grid as the data we desire to cut
        alg.SetValue(value)
        # ``None`` clips by the active scalars instead, for a precomputed distance field
        if function is not None:
            alg.SetClipFunction(function)  # the implicit function
        alg.SetInsideOut(invert)  # invert the clip if needed
        alg.SetGenerateClippedOutput(return_clipped)
        _update_alg(alg, progress_bar=progress_bar, message='Clipping with Function')

        def _maybe_cast_to_point_set(in_: Any) -> Any:
            return in_.cast_to_pointset() if apply_vtk_94x_patch else in_

        if return_clipped:
            a = _keep_array_structure(
                _get_output(alg, output_type=(pv.DataSet, pv.MultiBlock), oport=0), source
            )
            b = _keep_array_structure(
                _get_output(alg, output_type=(pv.DataSet, pv.MultiBlock), oport=1), source
            )
            if crinkle:
                a, b = _Crinkler._extract_crinkle_cells(source, a, b, active_scalars_info)
            return _maybe_cast_to_point_set(a), _maybe_cast_to_point_set(b)
        clipped = _keep_array_structure(
            _get_output(alg, output_type=(pv.DataSet, pv.MultiBlock)), source
        )
        if crinkle:
            clipped = _Crinkler._extract_crinkle_cells(source, clipped, None, active_scalars_info)
        return _maybe_cast_to_point_set(clipped)

    # fmt: off
    # ruff: disable[E501]
    @overload  # PolyData, return_clipped=False
    def clip(self: PolyData, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: bool = ..., return_clipped: Literal[False] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> PolyData: ...  # type: ignore[misc]
    @overload  # PolyData, return_clipped=True
    def clip(self: PolyData, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: bool = ..., return_clipped: Literal[True] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> tuple[PolyData, PolyData]: ...  # type: ignore[misc]
    @overload  # PolyData, return_clipped not known
    def clip(self: PolyData, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: bool = ..., return_clipped: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> PolyData | tuple[PolyData, PolyData]: ...  # type: ignore[misc]
    @overload  # PointSet, return_clipped=False
    def clip(self: PointSet, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: bool = ..., return_clipped: Literal[False] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> PointSet: ...  # type: ignore[misc]
    @overload  # PointSet, return_clipped=True
    def clip(self: PointSet, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: bool = ..., return_clipped: Literal[True] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> tuple[PointSet, PointSet]: ...  # type: ignore[misc]
    @overload  # PointSet, return_clipped not known
    def clip(self: PointSet, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: bool = ..., return_clipped: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> PointSet | tuple[PointSet, PointSet]: ...  # type: ignore[misc]
    @overload  # UnstructuredGrid, return_clipped=False
    def clip(self: UnstructuredGrid, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: bool = ..., return_clipped: Literal[False] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> UnstructuredGrid: ...  # type: ignore[misc]
    @overload  # UnstructuredGrid, return_clipped=True
    def clip(self: UnstructuredGrid, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: bool = ..., return_clipped: Literal[True] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> tuple[UnstructuredGrid, UnstructuredGrid]: ...  # type: ignore[misc]
    @overload  # UnstructuredGrid, return_clipped not known
    def clip(self: UnstructuredGrid, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: bool = ..., return_clipped: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> UnstructuredGrid | tuple[UnstructuredGrid, UnstructuredGrid]: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def clip(self: MultiBlock, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[False] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[PolyData | None]
    def clip(self: MultiBlock[PolyData | None], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[False] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[PolyData | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PolyData]
    def clip(self: MultiBlock[PolyData], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[False] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[PolyData]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None]
    def clip(self: MultiBlock[PointSet | None], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[False] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[PointSet | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet]
    def clip(self: MultiBlock[PointSet], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[False] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[PointSet]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet | None]
    def clip(self: MultiBlock[_DataSetType | None], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[False] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[UnstructuredGrid | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet]
    def clip(self: MultiBlock[_DataSetType], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[False] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[UnstructuredGrid]: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def clip(self: MultiBlock[Any], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[False] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def clip(self: MultiBlock, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[True] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> tuple[MultiBlock, MultiBlock]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PolyData | None]
    def clip(self: MultiBlock[PolyData | None], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[True] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> tuple[MultiBlock[PolyData | None], MultiBlock[PolyData | None]]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PolyData]
    def clip(self: MultiBlock[PolyData], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[True] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> tuple[MultiBlock[PolyData], MultiBlock[PolyData]]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None]
    def clip(self: MultiBlock[PointSet | None], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[True] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> tuple[MultiBlock[PointSet | None], MultiBlock[PointSet | None]]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet]
    def clip(self: MultiBlock[PointSet], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[True] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> tuple[MultiBlock[PointSet], MultiBlock[PointSet]]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet | None]
    def clip(self: MultiBlock[_DataSetType | None], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[True] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> tuple[MultiBlock[UnstructuredGrid | None], MultiBlock[UnstructuredGrid | None]]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet]
    def clip(self: MultiBlock[_DataSetType], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[True] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> tuple[MultiBlock[UnstructuredGrid], MultiBlock[UnstructuredGrid]]: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def clip(self: MultiBlock[Any], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[True] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> tuple[MultiBlock, MultiBlock]: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def clip(self: MultiBlock, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock | tuple[MultiBlock, MultiBlock]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PolyData | None]
    def clip(self: MultiBlock[PolyData | None], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[PolyData | None] | tuple[MultiBlock[PolyData | None], MultiBlock[PolyData | None]]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PolyData]
    def clip(self: MultiBlock[PolyData], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[PolyData] | tuple[MultiBlock[PolyData], MultiBlock[PolyData]]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None]
    def clip(self: MultiBlock[PointSet | None], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[PointSet | None] | tuple[MultiBlock[PointSet | None], MultiBlock[PointSet | None]]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet]
    def clip(self: MultiBlock[PointSet], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[PointSet] | tuple[MultiBlock[PointSet], MultiBlock[PointSet]]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet | None]
    def clip(self: MultiBlock[_DataSetType | None], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[UnstructuredGrid | None] | tuple[MultiBlock[UnstructuredGrid | None], MultiBlock[UnstructuredGrid | None]]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet]
    def clip(self: MultiBlock[_DataSetType], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[UnstructuredGrid] | tuple[MultiBlock[UnstructuredGrid], MultiBlock[UnstructuredGrid]]: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def clip(self: MultiBlock[Any], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock | tuple[MultiBlock, MultiBlock]: ...  # type: ignore[misc]
    @overload  # DataSet, return_clipped=False
    def clip(self: DataSet, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[False] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> UnstructuredGrid: ...  # type: ignore[misc]
    @overload  # DataSet, return_clipped=True
    def clip(self: DataSet, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: Literal[True] = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> tuple[UnstructuredGrid, UnstructuredGrid]: ...  # type: ignore[misc]
    @overload  # DataSet, return_clipped not known
    def clip(self: DataSet, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., value: float = ..., inplace: Literal[False] = ..., return_clipped: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> UnstructuredGrid | tuple[UnstructuredGrid, UnstructuredGrid]: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def clip(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        normal: VectorLikeFloat | _NormalsLiteral | None = None,
        *,
        origin: VectorLikeFloat | None = None,
        invert: bool = True,
        value: float = 0.0,
        inplace: bool = False,
        return_clipped: bool = False,
        progress_bar: bool = False,
        crinkle: bool = False,
        plane: PolyData | None = None,
    ) -> _OutputDataObject | tuple[_OutputDataObject, _OutputDataObject]:
        """Clip a dataset by a plane by specifying the origin and normal.

        The origin and normal may be set explicitly or implicitly using a
        :func:`~pyvista.Plane`.

        If no parameters are given, the clip will occur in the center
        of the dataset along the x-axis.

        .. versionchanged:: 0.49

            Points that a :class:`~pyvista.PolyData` input keeps apart are no longer
            merged, unless it holds triangle strips, so a surface with coincident points
            is clipped without losing them. The output has slightly more points where the
            clip surface passes exactly through a point shared by several cells.

        Parameters
        ----------
        normal : VectorLikeFloat | str, optional
            Length-3 vector for the normal vector direction. Can also
            be specified as a string conventional direction such as
            ``'x'`` for ``(1, 0, 0)`` or ``'-x'`` for ``(-1, 0, 0)``, etc.
            The ``'x'`` direction is used by default.

        origin : VectorLikeFloat, optional
            The center ``(x, y, z)`` coordinate of the plane on which the clip
            occurs. The default is the center of the dataset.

        invert : bool, default: True
            If ``True``, remove mesh parts in the ``normal`` direction from ``origin``.
            If ``False``, remove parts in the opposite direction.

        value : float, default: 0.0
            Set the clipping value along the normal direction.

        inplace : bool, default: False
            Updates mesh in-place. Only :class:`~pyvista.PolyData`,
            :class:`~pyvista.PointSet` and :class:`~pyvista.UnstructuredGrid` inputs
            support this; any other input raises ``TypeError``.

        return_clipped : bool, default: False
            Return both unclipped and clipped parts of the dataset.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        crinkle : bool, default: False
            Crinkle the clip by extracting the entire cells along the
            clip. This adds the ``"cell_ids"`` array to the ``cell_data``
            attribute that tracks the original cell IDs of the original
            dataset.

        plane : PolyData, optional
            :func:`~pyvista.Plane` mesh to use for clipping. Use this as an
            alternative to setting ``origin`` and ``normal``. The mean of the
            plane's normal vectors is used for the ``normal`` parameter and
            the mean of the plane's points is used for the ``origin`` parameter.

            .. versionadded:: 0.47

        Returns
        -------
        output : DataSet | MultiBlock | tuple[DataSet | MultiBlock, DataSet | MultiBlock]
            Clipped mesh when ``return_clipped=False``, or a tuple of the kept and the
            removed mesh when it is ``True``. A :class:`~pyvista.PolyData` gives a
            ``PolyData`` and a :class:`~pyvista.PointSet` gives a ``PointSet``; every
            other dataset gives an :class:`~pyvista.UnstructuredGrid`. A
            :class:`~pyvista.MultiBlock` gives a ``MultiBlock`` whose blocks each follow
            that rule, nested blocks included.

        Examples
        --------
        Clip a cube along the +X direction. ``triangulate`` is used as
        the cube is initially composed of quadrilateral faces and
        subdivide only works on triangles.

        >>> import pyvista as pv
        >>> cube = pv.Cube().triangulate().subdivide(3)
        >>> clipped_cube = cube.clip()
        >>> clipped_cube.plot()

        Clip a cube in the +Z direction. This leaves half a cube
        below the XY plane.

        >>> import pyvista as pv
        >>> cube = pv.Cube().triangulate().subdivide(3)
        >>> clipped_cube = cube.clip('z')
        >>> clipped_cube.plot()

        See :ref:`clip_with_surface_example` for more examples using this filter.

        """
        inplace_target = _validate_clip_inplace(self) if inplace else None
        origin_, normal_ = _validate_plane_origin_and_normal(
            self, origin, normal, plane, default_normal='x'
        )
        # create the plane for clipping
        function = generate_plane(normal_, origin_)
        # run the clip
        result = self._clip_with_function(
            function,
            invert=invert,
            value=value,
            return_clipped=return_clipped,
            progress_bar=progress_bar,
            crinkle=crinkle,
        )

        # Post-process clip to fix output type and remove unused points
        if isinstance(result, tuple):
            kept = _remove_unused_points_post_clip(_clip_output(result[0], self), self)
            removed = _remove_unused_points_post_clip(_clip_output(result[1], self), self)
            if inplace_target is not None:
                inplace_target.copy_from(cast('DataSet', kept), deep=False)
                return inplace_target, removed
            return kept, removed
        clipped = _remove_unused_points_post_clip(_clip_output(result, self), self)
        if inplace_target is not None:
            inplace_target.copy_from(cast('DataSet', clipped), deep=False)
            return inplace_target
        return clipped

    # fmt: off
    # ruff: disable[E501]
    @overload  # PolyData
    def clip_box(self: PolyData, bounds: float | VectorLikeFloat | PolyData | None = ..., *, invert: bool = ..., factor: float = ..., progress_bar: bool = ..., merge_points: bool = ..., crinkle: bool = ...) -> PolyData: ...  # type: ignore[misc]
    @overload  # PointSet
    def clip_box(self: PointSet, bounds: float | VectorLikeFloat | PolyData | None = ..., *, invert: bool = ..., factor: float = ..., progress_bar: bool = ..., merge_points: bool = ..., crinkle: bool = ...) -> PointSet: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def clip_box(self: MultiBlock, bounds: float | VectorLikeFloat | PolyData | None = ..., *, invert: bool = ..., factor: float = ..., progress_bar: bool = ..., merge_points: bool = ..., crinkle: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[PolyData | None]
    def clip_box(self: MultiBlock[PolyData | None], bounds: float | VectorLikeFloat | PolyData | None = ..., *, invert: bool = ..., factor: float = ..., progress_bar: bool = ..., merge_points: bool = ..., crinkle: bool = ...) -> MultiBlock[PolyData | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PolyData]
    def clip_box(self: MultiBlock[PolyData], bounds: float | VectorLikeFloat | PolyData | None = ..., *, invert: bool = ..., factor: float = ..., progress_bar: bool = ..., merge_points: bool = ..., crinkle: bool = ...) -> MultiBlock[PolyData]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None]
    def clip_box(self: MultiBlock[PointSet | None], bounds: float | VectorLikeFloat | PolyData | None = ..., *, invert: bool = ..., factor: float = ..., progress_bar: bool = ..., merge_points: bool = ..., crinkle: bool = ...) -> MultiBlock[PointSet | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet]
    def clip_box(self: MultiBlock[PointSet], bounds: float | VectorLikeFloat | PolyData | None = ..., *, invert: bool = ..., factor: float = ..., progress_bar: bool = ..., merge_points: bool = ..., crinkle: bool = ...) -> MultiBlock[PointSet]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet | None]
    def clip_box(self: MultiBlock[_DataSetType | None], bounds: float | VectorLikeFloat | PolyData | None = ..., *, invert: bool = ..., factor: float = ..., progress_bar: bool = ..., merge_points: bool = ..., crinkle: bool = ...) -> MultiBlock[UnstructuredGrid | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet]
    def clip_box(self: MultiBlock[_DataSetType], bounds: float | VectorLikeFloat | PolyData | None = ..., *, invert: bool = ..., factor: float = ..., progress_bar: bool = ..., merge_points: bool = ..., crinkle: bool = ...) -> MultiBlock[UnstructuredGrid]: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def clip_box(self: MultiBlock[Any], bounds: float | VectorLikeFloat | PolyData | None = ..., *, invert: bool = ..., factor: float = ..., progress_bar: bool = ..., merge_points: bool = ..., crinkle: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # DataSet
    def clip_box(self: DataSet, bounds: float | VectorLikeFloat | PolyData | None = ..., *, invert: bool = ..., factor: float = ..., progress_bar: bool = ..., merge_points: bool = ..., crinkle: bool = ...) -> UnstructuredGrid: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def clip_box(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        bounds: float | VectorLikeFloat | PolyData | None = None,
        *,
        invert: bool = True,
        factor: float = 0.35,
        progress_bar: bool = False,
        merge_points: bool = True,
        crinkle: bool = False,
    ) -> _OutputDataObject:
        """Clip a dataset by a bounding box defined by the bounds.

        If no bounds are given, a corner of the dataset bounds will be removed.

        Every input is clipped by the six box planes in turn with the same clipper as
        :meth:`clip`, so the cells the box does not cut keep their type. A
        :class:`~pyvista.PointSet` is clipped through its vertices.

        .. versionchanged:: 0.49

            - Every input is clipped by the six box planes instead of
              :vtk:`vtkBoxClipDataSet`, so the cells the box does not cut keep their type
              instead of being split into simplices, and the output normally has fewer
              cells and points for the same clipped region. Call
              :meth:`~pyvista.DataObjectFilters.triangulate` on the output for an
              all-simplex mesh as before.
            - A :class:`~pyvista.PolyData` input gives a ``PolyData`` instead of an
              :class:`~pyvista.UnstructuredGrid`.
            - ``merge_points`` merges points that share a position, or leaves them
              apart, for every input class. No input now gets a copy of every point per
              cell; call
              :meth:`~pyvista.DataSetFilters.separate_cells` on the output for that.

        Parameters
        ----------
        bounds : VectorLikeFloat, optional
            Length 6 sequence of floats: ``(x_min, x_max, y_min, y_max, z_min, z_max)``.
            Length 3 sequence of floats: distances from the min coordinate
            of the input mesh. Single float value: uniform distance from the
            min coordinate. Length 12 sequence of length 3 sequence of floats:
            a plane collection (normal, center, and so on).
            :class:`pyvista.PolyData`: if a poly mesh is passed that represents
            a box with 6 faces that all form a standard box, then planes will
            be extracted from the box to define the clipping region.

        invert : bool, default: True
            Flag on whether to flip/invert the clip.

        factor : float, default: 0.35
            If bounds are not given this is the factor along each axis to
            extract the default box.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        merge_points : bool, default: True
            If ``True``, points that share a position are merged into one.
            If ``False``, points the input kept apart stay apart, unless a
            :class:`~pyvista.PolyData` holds triangle strips.

        crinkle : bool, default: False
            Crinkle the clip by extracting the entire cells along the
            clip. This adds the ``"cell_ids"`` array to the ``cell_data``
            attribute that tracks the original cell IDs of the original
            dataset.

        Returns
        -------
        pyvista.DataSet | pyvista.MultiBlock
            Clipped dataset. A :class:`~pyvista.PolyData` gives a ``PolyData`` and a
            :class:`~pyvista.PointSet` gives a ``PointSet``, clipped through its
            vertices; every other dataset gives an :class:`~pyvista.UnstructuredGrid`. A
            :class:`~pyvista.MultiBlock` gives a ``MultiBlock`` whose blocks each follow
            that rule, nested blocks included.

        Examples
        --------
        Clip a corner of a cube. The bounds of a cube are normally
        ``[-0.5, 0.5, -0.5, 0.5, -0.5, 0.5]``, and this removes 1/8 of
        the cube's surface.

        >>> import pyvista as pv
        >>> cube = pv.Cube().triangulate().subdivide(3)
        >>> clipped_cube = cube.clip_box([0, 1, 0, 1, 0, 1])
        >>> clipped_cube.plot()

        """
        if bounds is None:

            def _get_quarter(dmin: float, dmax: float) -> float:
                """Get a section of the given range (internal helper)."""
                return dmax - ((dmax - dmin) * factor)

            xmin, xmax, ymin, ymax, zmin, zmax = self.bounds
            xmin = _get_quarter(xmin, xmax)
            ymin = _get_quarter(ymin, ymax)
            zmin = _get_quarter(zmin, zmax)
            bounds = [xmin, xmax, ymin, ymax, zmin, zmax]
        if isinstance(bounds, (float, int)):
            bounds = [bounds, bounds, bounds]
        elif isinstance(bounds, pv.PolyData):
            poly = bounds
            if poly.n_cells != 6:
                msg = 'The bounds mesh must have only 6 faces.'
                raise ValueError(msg)
            normals = poly.compute_normals(point_normals=False, cell_normals=True).cell_normals
            bounds = np.vstack([(normals[cid], poly.get_cell(cid).center) for cid in range(6)])
        bounds_ = _validation.validate_array(
            bounds,
            dtype_out=float,
            must_have_length=[3, 6, 12],
            name='bounds',
        )
        if len(bounds_) == 3:
            xmin, xmax, ymin, ymax, zmin, zmax = self.bounds
            bounds_ = np.array(
                (
                    xmin,
                    xmin + bounds_[0],
                    ymin,
                    ymin + bounds_[1],
                    zmin,
                    zmin + bounds_[2],
                )
            )
        # Clip block by block so each block takes the path for its own type
        if isinstance(self, pv.MultiBlock):
            return self.generic_filter(
                'clip_box',
                bounds=bounds_,
                invert=invert,
                progress_bar=progress_bar,
                merge_points=merge_points,
                crinkle=crinkle,
            )

        if isinstance(self, pv.PointSet):
            # A PointSet has no cells to clip, so clip its vertices
            return (
                self.cast_to_poly_points()
                .clip_box(
                    bounds_,
                    invert=invert,
                    progress_bar=progress_bar,
                    merge_points=merge_points,
                    crinkle=crinkle,
                )
                .cast_to_pointset()
            )

        source = self
        if crinkle:
            source, active_scalars_info = _Crinkler._add_cell_ids(self)

        # Every class is clipped by the six box planes with the same clipper as ``clip``,
        # which keeps the cell types the box does not cut
        clipped = _clip_by_box_planes(
            source,
            _box_planes(bounds_),
            invert=invert,
            progress_bar=progress_bar,
        )

        if crinkle:
            clipped = _Crinkler._extract_crinkle_cells(source, clipped, None, active_scalars_info)
        clipped = _remove_unused_points_post_clip(clipped, self)
        if merge_points:
            clipped = _weld_points(clipped)
        return _clip_output(clipped, self)

    # fmt: off
    # ruff: disable[E501]
    @overload  # PolyData
    def clip_slab(self: PolyData, thickness: float, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> PolyData: ...  # type: ignore[misc]
    @overload  # PointSet
    def clip_slab(self: PointSet, thickness: float, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> PointSet: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def clip_slab(self: MultiBlock, thickness: float, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[PolyData | None]
    def clip_slab(self: MultiBlock[PolyData | None], thickness: float, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[PolyData | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PolyData]
    def clip_slab(self: MultiBlock[PolyData], thickness: float, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[PolyData]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None]
    def clip_slab(self: MultiBlock[PointSet | None], thickness: float, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[PointSet | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet]
    def clip_slab(self: MultiBlock[PointSet], thickness: float, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[PointSet]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet | None]
    def clip_slab(self: MultiBlock[_DataSetType | None], thickness: float, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[UnstructuredGrid | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet]
    def clip_slab(self: MultiBlock[_DataSetType], thickness: float, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock[UnstructuredGrid]: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def clip_slab(self: MultiBlock[Any], thickness: float, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # DataSet
    def clip_slab(self: DataSet, thickness: float, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., invert: bool = ..., progress_bar: bool = ..., crinkle: bool = ..., plane: PolyData | None = ...) -> UnstructuredGrid: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def clip_slab(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        thickness: float,
        normal: VectorLikeFloat | _NormalsLiteral | None = None,
        *,
        origin: VectorLikeFloat | None = None,
        invert: bool = False,
        progress_bar: bool = False,
        crinkle: bool = False,
        plane: PolyData | None = None,
    ) -> _OutputDataObject:
        """Clip a dataset by a slab of finite thickness around a plane.

        The slab is the volumetric region bounded by two parallel planes offset
        symmetrically by ``thickness / 2`` on each side of ``origin`` along
        ``normal``. This is sometimes called a "thick slice" because it yields
        a volumetric subset of the input rather than a 2D cross-section like
        :meth:`slice`.

        .. versionadded:: 0.48

        .. versionchanged:: 0.49

            Points that a :class:`~pyvista.PolyData` input keeps apart are no longer
            merged, unless it holds triangle strips.

        Parameters
        ----------
        thickness : float
            Total slab thickness measured perpendicular to ``normal``. Must be
            strictly positive. Half of ``thickness`` is applied on each side
            of ``origin``.

        normal : VectorLikeFloat | str, optional
            Length-3 vector defining the slab's normal direction. Can also be
            specified as a string conventional direction such as ``'x'`` for
            ``(1, 0, 0)`` or ``'-x'`` for ``(-1, 0, 0)``, etc. The ``'x'``
            direction is used by default.

        origin : VectorLikeFloat, optional
            The center ``(x, y, z)`` coordinate of the slab. The default is
            the center of the dataset.

        invert : bool, default: False
            If ``False`` (the default), the slab interior is kept. If
            ``True``, the slab interior is removed and everything outside the
            two bounding planes is returned.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        crinkle : bool, default: False
            Crinkle the clip by extracting the entire cells along the slab
            boundaries. This adds the ``"cell_ids"`` array to the ``cell_data``
            attribute that tracks the original cell IDs of the input dataset.

        plane : PolyData, optional
            :func:`~pyvista.Plane` mesh to use for defining the slab orientation.
            Use this as an alternative to setting ``origin`` and ``normal``.
            The mean of the plane's normal vectors is used for the ``normal``
            parameter and the mean of the plane's points is used for the
            ``origin`` parameter.

        Returns
        -------
        pyvista.DataSet | pyvista.MultiBlock
            Clipped dataset. A :class:`~pyvista.PolyData` gives a ``PolyData`` and a
            :class:`~pyvista.PointSet` gives a ``PointSet``; every other dataset gives
            an :class:`~pyvista.UnstructuredGrid`. A
            :class:`~pyvista.MultiBlock` gives a ``MultiBlock`` whose blocks each follow
            that rule, nested blocks included.

        Raises
        ------
        ValueError
            If ``thickness`` is not strictly positive, or if ``normal`` is a
            zero vector.

        See Also
        --------
        clip
        clip_box
        slice

        Examples
        --------
        Extract a thick slab through the center of a sphere along the
        ``z``-axis.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> slab = sphere.clip_slab(thickness=0.2, normal='z')
        >>> slab.plot(show_edges=True)

        """
        if thickness <= 0:
            msg = f'`thickness` must be strictly positive, got {thickness}.'
            raise ValueError(msg)

        origin_, normal_ = _validate_plane_origin_and_normal(
            self, origin, normal, plane, default_normal='x'
        )
        unit_normal = normal_ / np.linalg.norm(normal_)
        half = thickness / 2.0

        upper = _vtk.vtkPlane()
        upper.SetOrigin(*(origin_ + unit_normal * half))
        upper.SetNormal(*unit_normal)

        lower = _vtk.vtkPlane()
        lower.SetOrigin(*(origin_ - unit_normal * half))
        lower.SetNormal(*(-unit_normal))

        slab = _vtk.vtkImplicitBoolean()
        # vtkImplicitBoolean follows "f < 0 inside" convention and Intersection
        # takes max(f_a, f_b). max(f_upper, f_lower) is <= 0 only inside the
        # slab and > 0 anywhere outside it, so clipping with InsideOut=True
        # (i.e. invert=True to _clip_with_function) keeps the slab interior.
        slab.SetOperationTypeToIntersection()
        slab.AddFunction(upper)
        slab.AddFunction(lower)

        result = self._clip_with_function(
            slab,
            invert=not invert,
            progress_bar=progress_bar,
            crinkle=crinkle,
        )

        clipped = _clip_output(result, self)
        return _remove_unused_points_post_clip(clipped, self)

    # fmt: off
    # ruff: disable[E501]
    @overload  # MultiBlock
    def slice_implicit(self: MultiBlock, implicit_function: _vtk.vtkImplicitFunction, *, generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None], which raises
    def slice_implicit(self: MultiBlock[PointSet | None], implicit_function: _vtk.vtkImplicitFunction, *, generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet], which raises
    def slice_implicit(self: MultiBlock[PointSet], implicit_function: _vtk.vtkImplicitFunction, *, generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet | None]
    def slice_implicit(self: MultiBlock[_DataSetType | None], implicit_function: _vtk.vtkImplicitFunction, *, generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> MultiBlock[PolyData | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet]
    def slice_implicit(self: MultiBlock[_DataSetType], implicit_function: _vtk.vtkImplicitFunction, *, generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> MultiBlock[PolyData]: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def slice_implicit(self: MultiBlock[Any], implicit_function: _vtk.vtkImplicitFunction, *, generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # PointSet, which raises
    def slice_implicit(self: PointSet, implicit_function: _vtk.vtkImplicitFunction, *, generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # DataSet
    def slice_implicit(self: DataSet, implicit_function: _vtk.vtkImplicitFunction, *, generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> PolyData: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def slice_implicit(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        implicit_function: _vtk.vtkImplicitFunction,
        *,
        generate_triangles: bool = False,
        contour: bool = False,
        progress_bar: bool = False,
    ) -> PolyData | MultiBlock:
        """Slice a dataset by a VTK implicit function.

        Parameters
        ----------
        implicit_function : :vtk:`vtkImplicitFunction`
            Specify the implicit function to perform the cutting.

        generate_triangles : bool, default: False
            If ``True``, the output will be triangles. Otherwise the
            output will be the intersection polygons. If the cutting
            function is not a plane, the output will be 3D polygons,
            which might be nice to look at but hard to compute with
            downstream.

            .. note::

               PyVista's default is ``False``, which differs from
               :vtk:`vtkCutter`'s default of ``True``. The polygon
               codepath in :vtk:`vtkCutter` is significantly slower than
               the triangulation path: on a 1.3M-cell UnstructuredGrid
               the polygon path measures ~89 ms/op vs ~20 ms/op with
               ``generate_triangles=True`` (~5x slowdown). Pass
               ``generate_triangles=True`` for the fast path when the
               output cell shape is not load-bearing for your downstream
               code.

        contour : bool, default: False
            If ``True``, apply a ``contour`` filter after slicing.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData | pyvista.MultiBlock
            Sliced dataset. Every dataset gives a :class:`~pyvista.PolyData`, and a
            :class:`~pyvista.MultiBlock` gives a ``MultiBlock`` of ``PolyData``
            blocks, nested blocks included.

        Notes
        -----
        A :class:`~pyvista.PointSet` has no cells to slice, so slicing one raises
        :class:`~pyvista.core.errors.PointSetDimensionReductionError`, whether it is
        sliced directly or as a block of a :class:`~pyvista.MultiBlock`.

        .. versionchanged:: 0.50

            A ``PointSet`` block raises instead of giving an empty block.

        See Also
        --------
        slice
        slice_orthogonal
        slice_along_axis
        slice_along_line
        :meth:`~pyvista.ImageDataFilters.slice_index`

        Examples
        --------
        Slice the surface of a sphere.

        >>> import pyvista as pv
        >>> import vtk
        >>> sphere = vtk.vtkSphere()
        >>> sphere.SetRadius(10)
        >>> mesh = pv.Wavelet()
        >>> slice = mesh.slice_implicit(sphere)
        >>> slice.plot(show_edges=True, line_width=5)

        >>> cylinder = vtk.vtkCylinder()
        >>> cylinder.SetRadius(10)
        >>> mesh = pv.Wavelet()
        >>> slice = mesh.slice_implicit(cylinder)
        >>> slice.plot(show_edges=True, line_width=5)

        """
        _raise_if_pointset(self, PointSetDimensionReductionError)
        if isinstance(self, pv.MultiBlock):
            return self.generic_filter(
                'slice_implicit',
                implicit_function,
                generate_triangles=generate_triangles,
                contour=contour,
                progress_bar=progress_bar,
            )
        alg = _vtk.vtkCutter()  # Construct the cutter object
        alg.SetInputDataObject(self)  # Use the grid as the data we desire to cut
        alg.SetCutFunction(implicit_function)  # the cutter to use the function
        alg.SetGenerateTriangles(generate_triangles)
        _update_alg(alg, progress_bar=progress_bar, message='Slicing')
        output = _get_output(alg, output_type=pv.PolyData)
        # There is nothing to contour when the plane misses, and the cutter can leave
        # an empty output with no arrays for the contour to read
        if contour and output.n_cells:
            return output.contour()
        return output

    # fmt: off
    # ruff: disable[E501]
    @overload  # MultiBlock
    def slice(self: MultiBlock, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ..., plane: PolyData | None = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None], which raises
    def slice(self: MultiBlock[PointSet | None], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ..., plane: PolyData | None = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet], which raises
    def slice(self: MultiBlock[PointSet], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ..., plane: PolyData | None = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet | None]
    def slice(self: MultiBlock[_DataSetType | None], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ..., plane: PolyData | None = ...) -> MultiBlock[PolyData | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet]
    def slice(self: MultiBlock[_DataSetType], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ..., plane: PolyData | None = ...) -> MultiBlock[PolyData]: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def slice(self: MultiBlock[Any], normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ..., plane: PolyData | None = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # PointSet, which raises
    def slice(self: PointSet, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ..., plane: PolyData | None = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # DataSet
    def slice(self: DataSet, normal: VectorLikeFloat | _NormalsLiteral | None = ..., *, origin: VectorLikeFloat | None = ..., generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ..., plane: PolyData | None = ...) -> PolyData: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def slice(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        normal: VectorLikeFloat | _NormalsLiteral | None = None,
        *,
        origin: VectorLikeFloat | None = None,
        generate_triangles: bool = False,
        contour: bool = False,
        progress_bar: bool = False,
        plane: PolyData | None = None,
    ) -> PolyData | MultiBlock:
        """Slice a dataset by a plane at the specified origin and normal vector orientation.

        The origin and normal may be set explicitly or implicitly using a
        :func:`~pyvista.Plane`.

        If no parameters are given, the slice will occur in the center
        of the dataset along the x-axis.

        .. versionchanged:: 0.49

            Axis-aligned planes through an :class:`~pyvista.ImageData` with an identity
            :attr:`~pyvista.ImageData.direction_matrix` are sliced directly instead of with
            :vtk:`vtkCutter`. The points and cells are ordered differently, and integer point
            data interpolated across a cell can differ from the cutter's by one unit. Use
            :meth:`slice_implicit` with :func:`~pyvista.generate_plane` for the cutter's output.

        Parameters
        ----------
        normal : VectorLikeFloat | str, optional
            Length-3 vector for the normal vector direction. Can also
            be specified as a string conventional direction such as
            ``'x'`` for ``(1, 0, 0)`` or ``'-x'`` for ``(-1, 0, 0)``, etc.
            The ``'x'`` direction is used by default.

        origin : VectorLikeFloat, optional
            The center ``(x, y, z)`` coordinate of the plane on which
            the slice occurs. The default is the center of the dataset.

        generate_triangles : bool, default: False
            If this is enabled (``False`` by default), the output will
            be triangles. Otherwise the output will be the intersection
            polygons.

            .. note::

               PyVista's default is ``False``, which differs from
               :vtk:`vtkCutter`'s default of ``True``. The polygon
               codepath in :vtk:`vtkCutter` is significantly slower than
               the triangulation path: on a 1.3M-cell UnstructuredGrid
               the polygon path measures ~89 ms/op vs ~20 ms/op with
               ``generate_triangles=True`` (~5x slowdown). Pass
               ``generate_triangles=True`` for the fast path when the
               output cell shape is not load-bearing for your downstream
               code. This does not apply to the axis-aligned
               :class:`~pyvista.ImageData` slices described below, which
               do not use :vtk:`vtkCutter` and are fastest with the
               default ``False``.

        contour : bool, default: False
            If ``True``, apply a ``contour`` filter after slicing.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        plane : PolyData, optional
            :func:`~pyvista.Plane` mesh to use for slicing. Use this as an
            alternative to setting ``origin`` and ``normal``. The mean of the
            plane's normal vectors is used for the ``normal`` parameter and
            the mean of the plane's points is used for the ``origin`` parameter.

            .. versionadded:: 0.47

        Returns
        -------
        pyvista.PolyData | pyvista.MultiBlock
            Sliced dataset. Every dataset gives a :class:`~pyvista.PolyData`, and a
            :class:`~pyvista.MultiBlock` gives a ``MultiBlock`` of ``PolyData``
            blocks, nested blocks included.

        Notes
        -----
        An axis-aligned plane through an :class:`~pyvista.ImageData` with an identity
        :attr:`~pyvista.ImageData.direction_matrix` is sliced directly into quads, with
        point data interpolated between the two neighbouring grid planes. All other
        inputs use :vtk:`vtkCutter`.

        A :class:`~pyvista.PointSet` has no cells to slice, so slicing one raises
        :class:`~pyvista.core.errors.PointSetDimensionReductionError`, whether it is
        sliced directly or as a block of a :class:`~pyvista.MultiBlock`.

        .. versionchanged:: 0.50

            A ``PointSet`` block raises instead of giving an empty block.

        See Also
        --------
        slice_implicit
        slice_orthogonal
        slice_along_axis
        slice_along_line
        clip_slab
        :meth:`~pyvista.ImageDataFilters.slice_index`

        Examples
        --------
        Slice the surface of a sphere.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> slice_x = sphere.slice(normal='x')
        >>> slice_y = sphere.slice(normal='y')
        >>> slice_z = sphere.slice(normal='z')
        >>> slices = slice_x + slice_y + slice_z
        >>> slices.plot(line_width=5)

        """
        _raise_if_pointset(self, PointSetDimensionReductionError)
        origin_, normal_ = _validate_plane_origin_and_normal(
            self, origin, normal, plane, default_normal='x'
        )
        # Optimization: vtkCutter is much slower when it emits quads than triangles
        # (VTK 9.7), and an axis-aligned plane through an unrotated image has a closed form,
        # so build the quads and interpolate the point data directly instead
        if (
            isinstance(self, pv.ImageData)
            and not generate_triangles
            and np.count_nonzero(normal_) == 1
            and min(self.dimensions) > 1
            and np.array_equal(self.direction_matrix, np.eye(3))
            and all(array.dtype.kind in 'biuf' for array in self.point_data.values())
        ):
            axis = int(np.flatnonzero(normal_)[0])
            output = _slice_image_along_axis(
                self,
                axis=axis,
                coordinate=float(origin_[axis]),
                sign=float(np.sign(normal_[axis])),
            )
            # A plane that misses the image falls through to the cutter for its empty output
            if output is not None:
                return output.contour() if contour and output.n_cells else output
        # create the plane for clipping
        implicit_function = generate_plane(normal_, origin_)
        return self.slice_implicit(
            implicit_function,
            generate_triangles=generate_triangles,
            contour=contour,
            progress_bar=progress_bar,
        )

    # fmt: off
    # ruff: disable[E501]
    @overload  # MultiBlock
    def slice_orthogonal(self: MultiBlock, *, x: float | None = ..., y: float | None = ..., z: float | None = ..., generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None], which raises
    def slice_orthogonal(self: MultiBlock[PointSet | None], *, x: float | None = ..., y: float | None = ..., z: float | None = ..., generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet], which raises
    def slice_orthogonal(self: MultiBlock[PointSet], *, x: float | None = ..., y: float | None = ..., z: float | None = ..., generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # PointSet, which raises
    def slice_orthogonal(self: PointSet, *, x: float | None = ..., y: float | None = ..., z: float | None = ..., generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # DataSet or MultiBlock
    def slice_orthogonal(self: _DataSetOrMultiBlockType, *, x: float | None = ..., y: float | None = ..., z: float | None = ..., generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def slice_orthogonal(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        *,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        generate_triangles: bool = False,
        contour: bool = False,
        progress_bar: bool = False,
    ) -> MultiBlock:
        """Create three orthogonal slices through the dataset on the three Cartesian planes.

        Yields a MutliBlock dataset of the three slices.

        Parameters
        ----------
        x : float, optional
            The X location of the YZ slice.

        y : float, optional
            The Y location of the XZ slice.

        z : float, optional
            The Z location of the XY slice.

        generate_triangles : bool, default: False
            When ``True``, the output will be triangles. Otherwise the output
            will be the intersection polygons.

            .. note::

               PyVista's default differs from :vtk:`vtkCutter` (which
               defaults to ``True``). The polygon path is ~5x slower on
               UnstructuredGrids. Pass ``generate_triangles=True`` for
               the fast path. See :meth:`slice_implicit` for details.

        contour : bool, default: False
            If ``True``, apply a ``contour`` filter after slicing.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.MultiBlock
            Sliced dataset, with one :class:`~pyvista.PolyData` block per slice. A
            :class:`~pyvista.MultiBlock` gives one such ``MultiBlock`` per block,
            nested blocks included.

        Notes
        -----
        A :class:`~pyvista.PointSet` has no cells to slice, so slicing one raises
        :class:`~pyvista.core.errors.PointSetDimensionReductionError`, whether it is
        sliced directly or as a block of a :class:`~pyvista.MultiBlock`.

        .. versionchanged:: 0.50

            A ``PointSet`` block raises instead of giving an empty block.

        See Also
        --------
        slice
        slice_implicit
        slice_along_axis
        slice_along_line
        :meth:`~pyvista.ImageDataFilters.slice_index`

        Examples
        --------
        Slice the random hills dataset with three orthogonal planes.

        >>> from pyvista import examples
        >>> hills = examples.load_random_hills()
        >>> slices = hills.slice_orthogonal(contour=False)
        >>> slices.plot(line_width=5)

        """
        _raise_if_pointset(self, PointSetDimensionReductionError)
        # Create the three slices
        if x is None:
            x = self.center[0]
        if y is None:
            y = self.center[1]
        if z is None:
            z = self.center[2]
        if isinstance(self, pv.MultiBlock):
            return self.generic_filter(
                'slice_orthogonal',
                x=x,
                y=y,
                z=z,
                generate_triangles=generate_triangles,
                contour=contour,
            )
        output = pv.MultiBlock()
        output.append(
            self.slice(
                normal='x',
                origin=[x, y, z],
                generate_triangles=generate_triangles,
                progress_bar=progress_bar,
            ),
            'YZ',
        )
        output.append(
            self.slice(
                normal='y',
                origin=[x, y, z],
                generate_triangles=generate_triangles,
                progress_bar=progress_bar,
            ),
            'XZ',
        )
        output.append(
            self.slice(
                normal='z',
                origin=[x, y, z],
                generate_triangles=generate_triangles,
                progress_bar=progress_bar,
            ),
            'XY',
        )
        return output

    # fmt: off
    # ruff: disable[E501]
    @overload  # MultiBlock
    def slice_along_axis(self: MultiBlock, n: int = ..., axis: Literal['x', 'y', 'z', 0, 1, 2] = ..., *, tolerance: float | None = ..., generate_triangles: bool = ..., contour: bool = ..., bounds: VectorLikeFloat | None = ..., center: VectorLikeFloat | None = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None], which raises
    def slice_along_axis(self: MultiBlock[PointSet | None], n: int = ..., axis: Literal['x', 'y', 'z', 0, 1, 2] = ..., *, tolerance: float | None = ..., generate_triangles: bool = ..., contour: bool = ..., bounds: VectorLikeFloat | None = ..., center: VectorLikeFloat | None = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet], which raises
    def slice_along_axis(self: MultiBlock[PointSet], n: int = ..., axis: Literal['x', 'y', 'z', 0, 1, 2] = ..., *, tolerance: float | None = ..., generate_triangles: bool = ..., contour: bool = ..., bounds: VectorLikeFloat | None = ..., center: VectorLikeFloat | None = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # PointSet, which raises
    def slice_along_axis(self: PointSet, n: int = ..., axis: Literal['x', 'y', 'z', 0, 1, 2] = ..., *, tolerance: float | None = ..., generate_triangles: bool = ..., contour: bool = ..., bounds: VectorLikeFloat | None = ..., center: VectorLikeFloat | None = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # DataSet or MultiBlock
    def slice_along_axis(self: _DataSetOrMultiBlockType, n: int = ..., axis: Literal['x', 'y', 'z', 0, 1, 2] = ..., *, tolerance: float | None = ..., generate_triangles: bool = ..., contour: bool = ..., bounds: VectorLikeFloat | None = ..., center: VectorLikeFloat | None = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def slice_along_axis(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        n: int = 5,
        axis: Literal['x', 'y', 'z', 0, 1, 2] = 'x',
        *,
        tolerance: float | None = None,
        generate_triangles: bool = False,
        contour: bool = False,
        bounds: VectorLikeFloat | None = None,
        center: VectorLikeFloat | None = None,
        progress_bar: bool = False,
    ) -> MultiBlock:
        """Create many slices of the input dataset along a specified axis.

        Parameters
        ----------
        n : int, default: 5
            The number of slices to create.

        axis : str | int, default: 'x'
            The axis to generate the slices along. Perpendicular to the
            slices. Can be string name (``'x'``, ``'y'``, or ``'z'``) or
            axis index (``0``, ``1``, or ``2``).

        tolerance : float, optional
            The tolerance to the edge of the dataset bounds to create
            the slices. The ``n`` slices are placed equidistantly with
            an absolute padding of ``tolerance`` inside each side of the
            ``bounds`` along the specified axis. Defaults to 1% of the
            ``bounds`` along the specified axis.

        generate_triangles : bool, default: False
            When ``True``, the output will be triangles. Otherwise the output
            will be the intersection polygons.

            .. note::

               PyVista's default differs from :vtk:`vtkCutter` (which
               defaults to ``True``). The polygon path is ~5x slower on
               UnstructuredGrids. Pass ``generate_triangles=True`` for
               the fast path. See :meth:`slice_implicit` for details.

        contour : bool, default: False
            If ``True``, apply a ``contour`` filter after slicing.

        bounds : VectorLikeFloat, optional
            A 6-length sequence overriding the bounds of the mesh.
            The bounds along the specified axis define the extent
            where slices are taken.

        center : VectorLikeFloat, optional
            A 3-length sequence specifying the position of the line
            along which slices are taken. Defaults to the center of
            the mesh.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.MultiBlock
            Sliced dataset, with one :class:`~pyvista.PolyData` block per slice. A
            :class:`~pyvista.MultiBlock` gives one such ``MultiBlock`` per block,
            nested blocks included.

        Notes
        -----
        A :class:`~pyvista.PointSet` has no cells to slice, so slicing one raises
        :class:`~pyvista.core.errors.PointSetDimensionReductionError`, whether it is
        sliced directly or as a block of a :class:`~pyvista.MultiBlock`.

        .. versionchanged:: 0.50

            A ``PointSet`` block raises instead of giving an empty block.

        See Also
        --------
        slice
        slice_implicit
        slice_orthogonal
        slice_along_line
        :meth:`~pyvista.ImageDataFilters.slice_index`

        Examples
        --------
        Slice the random hills dataset in the X direction.

        >>> from pyvista import examples
        >>> hills = examples.load_random_hills()
        >>> slices = hills.slice_along_axis(n=10)
        >>> slices.plot(line_width=5)

        Slice the random hills dataset in the Z direction.

        >>> from pyvista import examples
        >>> hills = examples.load_random_hills()
        >>> slices = hills.slice_along_axis(n=10, axis='z')
        >>> slices.plot(line_width=5)

        """
        _raise_if_pointset(self, PointSetDimensionReductionError)
        # parse axis input
        XYZLiteral = Literal['x', 'y', 'z']
        labels: list[XYZLiteral] = ['x', 'y', 'z']
        label_to_index: dict[Literal['x', 'y', 'z'], Literal[0, 1, 2]] = {
            'x': 0,
            'y': 1,
            'z': 2,
        }
        if isinstance(axis, int):
            ax_index = axis
            ax_label = labels[ax_index]
        elif isinstance(axis, str):
            ax_str = axis.lower()
            if ax_str in labels:
                ax_label = ax_str
                ax_index = label_to_index[ax_label]
            else:
                msg = f'Axis ({axis!r}) not understood. Choose one of {labels}.'
                raise ValueError(msg) from None
        # get the locations along that axis
        if bounds is None:
            bounds = self.bounds
        if center is None:
            center = self.center
        bounds_ = np.asarray(bounds, dtype=float)
        if tolerance is None:
            tolerance = float(bounds_[ax_index * 2 + 1] - bounds_[ax_index * 2]) * 0.01
        rng = np.linspace(
            bounds_[ax_index * 2] + tolerance, bounds_[ax_index * 2 + 1] - tolerance, n
        )
        origin = [float(value) for value in center]
        # Make each of the slices
        if isinstance(self, pv.MultiBlock):
            return self.generic_filter(
                'slice_along_axis',
                n=n,
                axis=ax_label,
                tolerance=tolerance,
                generate_triangles=generate_triangles,
                contour=contour,
                bounds=bounds,
                center=origin,
            )
        output = pv.MultiBlock()
        for i in range(n):
            origin[ax_index] = rng[i]
            slc = self.slice(
                normal=ax_label,
                origin=origin,
                generate_triangles=generate_triangles,
                contour=contour,
                progress_bar=progress_bar,
            )
            output.append(slc, f'slice{i}')
        return output

    # fmt: off
    # ruff: disable[E501]
    @overload  # MultiBlock
    def slice_along_line(self: MultiBlock, line: PolyData, *, generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None], which raises
    def slice_along_line(self: MultiBlock[PointSet | None], line: PolyData, *, generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet], which raises
    def slice_along_line(self: MultiBlock[PointSet], line: PolyData, *, generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet | None]
    def slice_along_line(self: MultiBlock[_DataSetType | None], line: PolyData, *, generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> MultiBlock[PolyData | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet]
    def slice_along_line(self: MultiBlock[_DataSetType], line: PolyData, *, generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> MultiBlock[PolyData]: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def slice_along_line(self: MultiBlock[Any], line: PolyData, *, generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # PointSet, which raises
    def slice_along_line(self: PointSet, line: PolyData, *, generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # DataSet
    def slice_along_line(self: DataSet, line: PolyData, *, generate_triangles: bool = ..., contour: bool = ..., progress_bar: bool = ...) -> PolyData: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def slice_along_line(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        line: PolyData,
        *,
        generate_triangles: bool = False,
        contour: bool = False,
        progress_bar: bool = False,
    ) -> PolyData | MultiBlock:
        """Slice a dataset using a polyline/spline as the path.

        This also works for lines generated with :func:`pyvista.Line`.

        Parameters
        ----------
        line : pyvista.PolyData
            A PolyData object containing one single PolyLine cell.

        generate_triangles : bool, default: False
            When ``True``, the output will be triangles. Otherwise the output
            will be the intersection polygons.

            .. note::

               PyVista's default differs from :vtk:`vtkCutter` (which
               defaults to ``True``). The polygon path is ~5x slower on
               UnstructuredGrids. Pass ``generate_triangles=True`` for
               the fast path. See :meth:`slice_implicit` for details.

        contour : bool, default: False
            If ``True``, apply a ``contour`` filter after slicing.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData | pyvista.MultiBlock
            Sliced dataset. Every dataset gives a :class:`~pyvista.PolyData`, and a
            :class:`~pyvista.MultiBlock` gives a ``MultiBlock`` of ``PolyData``
            blocks, nested blocks included.

        Notes
        -----
        A :class:`~pyvista.PointSet` has no cells to slice, so slicing one raises
        :class:`~pyvista.core.errors.PointSetDimensionReductionError`, whether it is
        sliced directly or as a block of a :class:`~pyvista.MultiBlock`.

        .. versionchanged:: 0.50

            A ``PointSet`` block raises instead of giving an empty block.

        See Also
        --------
        slice
        slice_implicit
        slice_orthogonal
        slice_along_axis
        :meth:`~pyvista.ImageDataFilters.slice_index`

        Examples
        --------
        Slice the random hills dataset along a circular arc.

        >>> import numpy as np
        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> hills = examples.load_random_hills()
        >>> center = np.array(hills.center)
        >>> point_a = center + np.array([5, 0, 0])
        >>> point_b = center + np.array([-5, 0, 0])
        >>> arc = pv.CircularArc(
        ...     pointa=point_a, pointb=point_b, center=center, resolution=100
        ... )
        >>> line_slice = hills.slice_along_line(arc)

        Plot the circular arc and the hills mesh.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(hills, smooth_shading=True, style='wireframe')
        >>> _ = pl.add_mesh(
        ...     line_slice,
        ...     line_width=10,
        ...     render_lines_as_tubes=True,
        ...     color='k',
        ... )
        >>> _ = pl.add_mesh(arc, line_width=10, color='grey')
        >>> pl.show()

        """
        _raise_if_pointset(self, PointSetDimensionReductionError)
        # check that we have a PolyLine cell in the input line
        if line.GetNumberOfCells() != 1:
            msg = 'Input line must have only one cell.'
            raise ValueError(msg)
        polyline = line.GetCell(0)
        if not isinstance(polyline, _vtk.vtkPolyLine):
            msg = f'Input line must have a PolyLine cell, not ({type(polyline)})'
            raise TypeError(msg)
        if isinstance(self, pv.MultiBlock):
            return self.generic_filter(
                'slice_along_line',
                line,
                generate_triangles=generate_triangles,
                contour=contour,
                progress_bar=progress_bar,
            )
        # Generate PolyPlane
        polyplane = _vtk.vtkPolyPlane()
        polyplane.SetPolyLine(polyline)
        # Create slice
        alg = _vtk.vtkCutter()  # Construct the cutter object
        alg.SetInputDataObject(self)  # Use the grid as the data we desire to cut
        alg.SetCutFunction(polyplane)  # the cutter to use the poly planes
        if not generate_triangles:
            alg.GenerateTrianglesOff()
        _update_alg(alg, progress_bar=progress_bar, message='Slicing along Line')
        output = _get_output(alg, output_type=pv.PolyData)
        # There is nothing to contour when the plane misses, and the cutter can leave
        # an empty output with no arrays for the contour to read
        if contour and output.n_cells:
            return output.contour()
        return output

    # fmt: off
    # ruff: disable[E501]
    @overload  # MultiBlock
    def extract_all_edges(self: MultiBlock, *, use_all_points: bool | None = ..., clear_data: bool = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None], which raises
    def extract_all_edges(self: MultiBlock[PointSet | None], *, use_all_points: bool | None = ..., clear_data: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet], which raises
    def extract_all_edges(self: MultiBlock[PointSet], *, use_all_points: bool | None = ..., clear_data: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet | None]
    def extract_all_edges(self: MultiBlock[_DataSetType | None], *, use_all_points: bool | None = ..., clear_data: bool = ..., progress_bar: bool = ...) -> MultiBlock[PolyData | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet]
    def extract_all_edges(self: MultiBlock[_DataSetType], *, use_all_points: bool | None = ..., clear_data: bool = ..., progress_bar: bool = ...) -> MultiBlock[PolyData]: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def extract_all_edges(self: MultiBlock[Any], *, use_all_points: bool | None = ..., clear_data: bool = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # PointSet, which raises
    def extract_all_edges(self: PointSet, *, use_all_points: bool | None = ..., clear_data: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # DataSet
    def extract_all_edges(self: DataSet, *, use_all_points: bool | None = ..., clear_data: bool = ..., progress_bar: bool = ...) -> PolyData: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def extract_all_edges(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        *,
        use_all_points: bool | None = None,
        clear_data: bool = False,
        progress_bar: bool = False,
    ) -> PolyData | MultiBlock:
        """Extract all the internal/external edges of the dataset as PolyData.

        This produces a full wireframe representation of the input dataset.

        Parameters
        ----------
        use_all_points : bool, optional
            .. deprecated:: 0.44.0
               Parameter ``use_all_points`` is deprecated since VTK < 9.2 is no
               longer supported. This parameter has no effect and is always ``True``.

        clear_data : bool, default: False
            Clear any point, cell, or field data. This is useful
            if wanting to strictly extract the edges.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData | pyvista.MultiBlock
            Edges extracted from the dataset. Every dataset gives a
            :class:`~pyvista.PolyData`, and a :class:`~pyvista.MultiBlock` gives a
            ``MultiBlock`` of ``PolyData`` blocks, nested blocks included.

        See Also
        --------
        pyvista.PolyDataFilters.dash_lines
            Split the line cells into dashes.
        pyvista.PolyDataFilters.tube
            Generate a tube around each line.
        pyvista.Actor.line_style
            Dash the lines while rendering them.

        Examples
        --------
        Extract the edges of a sample unstructured grid and plot the edges.
        Note how it plots interior edges.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> hex_beam = pv.read(examples.hexbeamfile)
        >>> edges = hex_beam.extract_all_edges()
        >>> edges.plot(line_width=5, color='k')

        """
        _raise_if_pointset(self)
        if use_all_points is not None:
            warn_external(
                "Parameter 'use_all_points' is deprecated since VTK < 9.2 is no longer "
                'supported. This parameter has no effect and is always `True`.',
                PyVistaDeprecationWarning,
            )

        # Extract block by block so each block takes the path for its own type
        if isinstance(self, pv.MultiBlock):
            return self.generic_filter(
                'extract_all_edges', clear_data=clear_data, progress_bar=progress_bar
            )

        alg = _vtk.vtkExtractEdges()
        alg.SetInputDataObject(self)
        # Always use all points since VTK >= 9.2 is required
        alg.SetUseAllPoints(True)
        # Suppress improperly used INFO for debugging messages in vtkExtractEdges
        with pv.vtk_verbosity('off'):
            _update_alg(alg, progress_bar=progress_bar, message='Extracting All Edges')
        output = _get_output(alg, output_type=pv.PolyData)
        if clear_data:
            output.clear_data()
        return output

    # fmt: off
    # ruff: disable[E501]
    @overload  # MultiBlock
    def extract_surface(self: MultiBlock, *, pass_pointid: bool = ..., pass_cellid: bool = ..., nonlinear_subdivision: int | None = ..., algorithm: _ExtractSurfaceOptions | type[_SENTINEL] = ..., progress_bar: bool = ...) -> PolyData: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None], which raises
    def extract_surface(self: MultiBlock[PointSet | None], *, pass_pointid: bool = ..., pass_cellid: bool = ..., nonlinear_subdivision: int | None = ..., algorithm: _ExtractSurfaceOptions | type[_SENTINEL] = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet], which raises
    def extract_surface(self: MultiBlock[PointSet], *, pass_pointid: bool = ..., pass_cellid: bool = ..., nonlinear_subdivision: int | None = ..., algorithm: _ExtractSurfaceOptions | type[_SENTINEL] = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # PointSet, which raises
    def extract_surface(self: PointSet, *, pass_pointid: bool = ..., pass_cellid: bool = ..., nonlinear_subdivision: int | None = ..., algorithm: _ExtractSurfaceOptions | type[_SENTINEL] = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # DataSet or MultiBlock
    def extract_surface(self: DataSet | MultiBlock[Any], *, pass_pointid: bool = ..., pass_cellid: bool = ..., nonlinear_subdivision: int | None = ..., algorithm: _ExtractSurfaceOptions | type[_SENTINEL] = ..., progress_bar: bool = ...) -> PolyData: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def extract_surface(  # type: ignore[misc]
        self: DataSet | MultiBlock[Any],
        *,
        pass_pointid: bool = True,
        pass_cellid: bool = True,
        nonlinear_subdivision: int | None = None,
        algorithm: _ExtractSurfaceOptions | type[_SENTINEL] = _SENTINEL,
        progress_bar: bool = False,
    ) -> PolyData:
        """Extract surface geometry of the mesh as :class:`~pyvista.PolyData`.

        .. note::
            The underlying VTK algorithm can be selected for surface extraction.
            Using ``algorithm=None`` is recommended, and the appropriate algorithm
            will automatically be selected. The current default is ``'dataset_surface'``,
            but this will change to ``None`` in a future version.

        .. versionchanged:: 0.47
            This filter is now generalized to also work with :class:`~pyvista.MultiBlock`.

        Parameters
        ----------
        pass_pointid : bool, default: True
            Adds a point array ``"vtkOriginalPointIds"`` that identifies which original points
            these surface points correspond to.

        pass_cellid : bool, default: True
            Adds a cell array ``"vtkOriginalCellIds"`` that identifies which original cells these
            surface cells correspond to.

        nonlinear_subdivision : int, default: 1
            Determines how many times the faces of non-linear cells are subdivided into linear
            faces. This option is only relevant when the input is an
            :class:`~pyvista.UnstructuredGrid` with non-linear cells, and cannot be used with
            the ``'geometry'`` algorithm.

            If ``0``, the output is the equivalent to its linear counterpart (and the midpoints
            determining the non-linear interpolation are discarded). If ``1`` (the default), the
            non-linear face is triangulated based on the midpoints. If greater than ``1``, the
            triangulated pieces are recursively subdivided to reach the desired subdivision.
            Setting the value to greater than ``1`` may cause some point data to not be passed even
            if no nonlinear faces exist.

        algorithm : None | 'geometry' | 'dataset_surface'
            VTK algorithm to use internally.

            - ``'geometry'``: use :vtk:`vtkGeometryFilter`.
            - ``'dataset_surface'``: use :vtk:`vtkDataSetSurfaceFilter`.
            - ``None``: The algorithm is automatically selected based on the input. For most
              cases, the ``'geometry'`` algorithm is selected by default. The ``'dataset_surface'``
              algorithm is only selected for cases where the input is an
              :class:`~pyvista.UnstructuredGrid` with non-linear cells.

            Using ``algorithm=None`` is recommended. The current default is ``'dataset_surface'``,
            but this will change to ``None`` in a future version.

            Both algorithms produce similar surfaces, but ``'geometry'`` is more performant.
            The ``'geometry'`` algorithm also

            - merges points by default,
            - tends to preserve the original mesh's point order and connectivity, and
            - generates closed surfaces where closed surfaces would normally be expected.

            See :ref:`compare_surface_extract_algorithms` for some examples of differences.

            In general, users should not need to select the specific algorithm. This option is
            mostly provided for backwards-compatibility or specific use cases. For example, if
            working with both linear and non-linear meshes, it may be preferable to use
            ``'dataset_surface'`` explicitly so that the generated surfaces may be more directly
            comparable.

            .. versionadded:: 0.47

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Surface mesh of the grid.

        Warnings
        --------
        Both ``"vtkOriginalPointIds"`` and ``"vtkOriginalCellIds"`` may be
        affected by other VTK operations. See `issue 1164
        <https://github.com/pyvista/pyvista/issues/1164>`_ for
        recommendations on tracking indices across operations.

        Examples
        --------
        Extract the surface of an UnstructuredGrid.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> grid = examples.load_hexbeam()
        >>> surf = grid.extract_surface(algorithm=None)
        >>> type(surf)
        <class 'pyvista.core.pointset.PolyData'>
        >>> surf['vtkOriginalPointIds']
        pyvista_ndarray([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13,
                         14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
                         28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41,
                         42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
                         56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69,
                         70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83,
                         84, 85, 86, 87, 88, 89]...)
        >>> surf['vtkOriginalCellIds']
        pyvista_ndarray([ 0,  0,  0,  1,  1,  1,  3,  3,  3,  2,  2,  2, 36, 36,
                         36, 37, 37, 37, 39, 39, 39, 38, 38, 38,  5,  5,  9,  9,
                         13, 13, 17, 17, 21, 21, 25, 25, 29, 29, 33, 33,  4,  4,
                          8,  8, 12, 12, 16, 16, 20, 20, 24, 24, 28, 28, 32, 32,
                          7,  7, 11, 11, 15, 15, 19, 19, 23, 23, 27, 27, 31, 31,
                         35, 35,  6,  6, 10, 10, 14, 14, 18, 18, 22, 22, 26, 26,
                         30, 30, 34, 34]...)

        Note that in the "vtkOriginalCellIds" array, the same original cells
        appears multiple times since this array represents the original cell of
        each surface cell extracted.

        """
        _raise_if_pointset(self)

        def warn_future() -> None:
            # Deprecated v0.47, convert to error in v0.50, remove v0.51
            if _is_deprecation_due((0, 50)):  # pragma: no cover
                msg = (
                    'Convert this future warning into an error '
                    'and update the docstring default value to None.'
                )
                raise RuntimeError(msg)
            if pv.version_info >= (0, 51):  # pragma: no cover
                msg = (
                    'Remove this future warning. _SENTINEL should be removed and the default '
                    'value in the function signature should be `algorithm=None`.'
                )
                raise RuntimeError(msg)

            msg = (
                f'The default value of `algorithm` for the filter\n'
                f'`{self.__class__.__name__}.extract_surface` will change in the future. '
                "It currently defaults to\n`'dataset_surface'`, but will change to `None`. "
                'Explicitly set the `algorithm` keyword to\nsilence this warning.'
            )
            warn_external(msg, pv.PyVistaFutureWarning)

        if algorithm is _SENTINEL:
            # Warn about future change in default alg
            warn_future()
            # The old default is 'dataset_surface', will be None in the future
            algorithm = 'dataset_surface'
        else:
            _validation.check_contains(
                get_args(_ExtractSurfaceOptions), must_contain=algorithm, name='algorithm'
            )

        if isinstance(self, pv.MultiBlock):
            # Extract surface from each block separately and combine into a single PolyData
            multi_polys = self.generic_filter(
                'extract_surface',
                pass_pointid=pass_pointid,
                pass_cellid=pass_cellid,
                nonlinear_subdivision=nonlinear_subdivision,
                algorithm=algorithm,
                progress_bar=progress_bar,
            )
            append = _vtk.vtkAppendPolyData()
            for poly in multi_polys.recursive_iterator(skip_empty=True, skip_none=True):
                append.AddInputData(poly)
            _update_alg(append, progress_bar=progress_bar, message='Appending PolyData')
            return _get_output(append, output_type=pv.PolyData)

        if nonlinear_subdivision is None:
            nonlinear_subdivision = 1
        elif algorithm == 'geometry':
            msg = (
                'geometry algorithm cannot process non-linear cells and therefore '
                'cannot be used to control non-linear subdivision.'
            )
            raise ValueError(msg)

        return self._extract_surface(
            pass_pointid=pass_pointid,
            pass_cellid=pass_cellid,
            nonlinear_subdivision=nonlinear_subdivision,
            algorithm=algorithm,  # type: ignore[arg-type]
            progress_bar=progress_bar,
        )

    def convex_hull(  # type: ignore[misc]
        self: DataSet | MultiBlock[Any],
        *,
        dimensionality: Literal[1, 2, 3, 'auto'] = 3,
        progress_bar: bool = False,
    ) -> PolyData:
        """Compute the convex hull from this mesh's points.

        With ``vtk>=9.7``, this uses :vtk:`vtkConvexHull`. With older VTK, ``scipy``
        (Qhull) is used instead for ``dimensionality=2`` or ``3``; ``dimensionality=1``
        requires ``vtk>=9.7``.

        .. versionadded:: 0.49

        Parameters
        ----------
        dimensionality : int | 'auto', default: 3
            The dimensionality of the hull. If ``'auto'``, the dimensionality is set to
            this mesh's :attr:`~pyvista.DataSet.dimensionality`, that is, points are not
            assumed to span all three dimensions. Auto-detection has a computational cost
            and is not enabled by default. Note that a 2D hull is computed from points
            projected onto this mesh's best-fit plane, so requesting ``dimensionality=2``
            (or an auto-detected ``2``) for points that are not coplanar will discard
            information.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Surface mesh of the grid.

        Examples
        --------
        Compute the convex hull of a 3D mesh.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> mesh = examples.download_cow_head()
        >>> hull = mesh.convex_hull()

        Plot the hull with the original input.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh, color='red')
        >>> _ = pl.add_mesh(hull, opacity=0.5, show_edges=True)
        >>> cpos = pv.CameraPosition(
        ...     position=(9.159, 1.892, -4.015),
        ...     focal_point=(4.500, 1.731, -0.1015),
        ...     viewup=(0.08577, 0.9861, 0.1426),
        ... )
        >>> pl.camera_position = cpos
        >>> pl.show()

        Compute the convex hull of two circle meshes comprising a :class:`~pyvista.MultiBlock`.

        >>> circle1 = pv.Circle(radius=0.5)
        >>> circle2 = pv.Circle(radius=0.25).translate((1.0, 0.0, 0.0))
        >>> mesh = pv.MultiBlock([circle1, circle2])
        >>> hull = mesh.convex_hull(dimensionality=2)

        Plot the hull with the original input.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh, color='red')
        >>> _ = pl.add_mesh(hull, opacity=0.5, show_edges=True)
        >>> pl.view_xy()
        >>> pl.show()

        """
        if isinstance(self, pv.MultiBlock):
            points = np.vstack(
                [
                    block.points
                    for block in self.recursive_iterator(skip_empty=True, skip_none=True)
                ]
            )
            alg_input: DataSet = pv.PointSet(points)
        else:
            points = self.points
            alg_input = self

        dimensionality_: Literal[1, 2, 3] = (
            cast('Literal[1, 2, 3]', alg_input.dimensionality)
            if dimensionality == 'auto'
            else dimensionality
        )

        # Only the points dtype is taken from the setting here; `_get_output` would
        # also copy the input's metadata over a hull that does not want it.
        if pv.vtk_version_info >= (9, 7, 0):
            alg = _vtk.vtkConvexHull()
            alg.SetInputDataObject(alg_input)
            alg.SetDimension(int(dimensionality_))
            _update_alg(alg, progress_bar=progress_bar)
            output = pv.wrap(alg.GetOutput())
            _match_points_dtype(output, alg_input, algorithm=alg)
        else:
            output = _convex_hull_scipy(points, dimensionality=dimensionality_)
            # The hull's points are the input's own, so widening them fabricates
            # precision exactly as a VTK algorithm's output would
            _match_points_dtype(output, alg_input, algorithm='scipy.spatial.ConvexHull')
        output.point_data.clear()
        output.cell_data.clear()
        return output

    def elevation(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        *,
        low_point: VectorLikeFloat | None = None,
        high_point: VectorLikeFloat | None = None,
        scalar_range: str | VectorLikeFloat | None = None,
        preference: PointLiteral | CellLiteral = 'point',
        set_active: bool = True,
        progress_bar: bool = False,
    ) -> _DataSetOrMultiBlockType:
        """Generate scalar values on a dataset.

        The scalar values lie within a user specified range, and are
        generated by computing a projection of each dataset point onto
        a line. The line can be oriented arbitrarily. A typical
        example is to generate scalars based on elevation or height
        above a plane.

        .. warning::
           This will create a scalars array named ``'Elevation'`` on the
           point data of the input dataset and overwrite the array
           named ``'Elevation'`` if present.

        Parameters
        ----------
        low_point : VectorLikeFloat, optional
            The low point of the projection line in 3D space. Default is bottom
            center of the dataset. Otherwise pass a length 3 sequence.

        high_point : VectorLikeFloat, optional
            The high point of the projection line in 3D space. Default is top
            center of the dataset. Otherwise pass a length 3 sequence.

        scalar_range : str | VectorLikeFloat, optional
            The scalar range to project to the low and high points on the line
            that will be mapped to the dataset. If None given, the values will
            be computed from the elevation (Z component) range between the
            high and low points. Min and max of a range can be given as a length
            2 sequence. If ``str``, name of scalar array present in the
            dataset given, the valid range of that array will be used.

        preference : str, default: "point"
            When an array name is specified for ``scalar_range``, this is the
            preferred array type to search for in the dataset.
            Must be either ``'point'`` or ``'cell'``.

        set_active : bool, default: True
            A boolean flag on whether or not to set the new
            ``'Elevation'`` scalar as the active scalars array on the
            output dataset.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        output : DataSet | MultiBlock
            Dataset containing elevation scalars in the
            ``"Elevation"`` array in ``point_data``.
            Return type matches input.

        Examples
        --------
        Generate the "elevation" scalars for a sphere mesh. This is
        simply the height in Z from the XY plane.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> sphere_elv = sphere.elevation()
        >>> sphere_elv.plot(smooth_shading=True)

        Access the first 4 elevation scalars. This is a point-wise
        array containing the "elevation" of each point.

        >>> sphere_elv['Elevation'][:4]  # doctest:+SKIP
        array([-0.5       ,  0.5       , -0.49706897, -0.48831028], dtype=float32)

        """
        # Fix the projection line:
        if low_point is None:
            low_point_ = list(self.center)
            low_point_[2] = self.bounds.z_min
        else:
            low_point_ = _validation.validate_array3(low_point, dtype_out=float, to_list=True)
        if high_point is None:
            high_point_ = list(self.center)
            high_point_[2] = self.bounds.z_max
        else:
            high_point_ = _validation.validate_array3(high_point, dtype_out=float, to_list=True)
        # Fix scalar_range:
        if scalar_range is None:
            scalar_range_ = (low_point_[2], high_point_[2])
        elif isinstance(scalar_range, str):
            scalar_range_ = self.get_data_range(scalar_range, preference=preference)
        else:
            scalar_range_ = _validation.validate_data_range(scalar_range)

        # Elevate block by block so each block takes the path for its own type
        if isinstance(self, pv.MultiBlock):
            return cast(
                '_DataSetOrMultiBlockType',
                self.generic_filter(
                    'elevation',
                    low_point=low_point_,
                    high_point=high_point_,
                    scalar_range=scalar_range_,
                    preference=preference,
                    set_active=set_active,
                    progress_bar=progress_bar,
                ),
            )

        # Construct the filter
        alg = _vtk.vtkElevationFilter()
        alg.SetInputDataObject(self)
        # Set the parameters
        alg.SetScalarRange(scalar_range_)
        alg.SetLowPoint(low_point_)
        alg.SetHighPoint(high_point_)
        _update_alg(alg, progress_bar=progress_bar, message='Computing Elevation')
        # Decide on updating active scalars array
        output = _get_output(alg, output_type=type(self))
        if not set_active:
            # 'Elevation' is automatically made active by the VTK filter
            output.point_data.active_scalars_name = self.point_data.active_scalars_name
        return output

    # fmt: off
    # ruff: disable[E501]
    @overload  # MultiBlock
    def compute_cell_sizes(self: MultiBlock, *, length: bool = ..., area: bool = ..., volume: bool = ..., progress_bar: bool = ..., vertex_count: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None], which raises
    def compute_cell_sizes(self: MultiBlock[PointSet | None], *, length: bool = ..., area: bool = ..., volume: bool = ..., progress_bar: bool = ..., vertex_count: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet], which raises
    def compute_cell_sizes(self: MultiBlock[PointSet], *, length: bool = ..., area: bool = ..., volume: bool = ..., progress_bar: bool = ..., vertex_count: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # PointSet, which raises
    def compute_cell_sizes(self: PointSet, *, length: bool = ..., area: bool = ..., volume: bool = ..., progress_bar: bool = ..., vertex_count: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # DataSet or MultiBlock
    def compute_cell_sizes(self: _DataSetOrMultiBlockType, *, length: bool = ..., area: bool = ..., volume: bool = ..., progress_bar: bool = ..., vertex_count: bool = ...) -> _DataSetOrMultiBlockType: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def compute_cell_sizes(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        *,
        length: bool = True,
        area: bool = True,
        volume: bool = True,
        progress_bar: bool = False,
        vertex_count: bool = False,
    ) -> _DataSetOrMultiBlockType:
        """Compute sizes for 0D (vertex count), 1D (length), 2D (area) and 3D (volume) cells.

        Parameters
        ----------
        length : bool, default: True
            Specify whether or not to compute the length of 1D cells.
            This generates a ``'Length'`` cell data array.

        area : bool, default: True
            Specify whether or not to compute the area of 2D cells.
            This generates an ``'Area'`` cell data array.

        volume : bool, default: True
            Specify whether or not to compute the volume of 3D cells.
            This generates a ``'Volume'`` cell data array.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        vertex_count : bool, default: False
            Specify whether or not to compute sizes for vertex and polyvertex cells (0D cells).
            The computed value is the number of points in the cell.
            This generates a ``'VertexCount'`` cell data array.

        Returns
        -------
        output : DataSet | MultiBlock
            Dataset with ``cell_data`` containing the ``"VertexCount"``,
            ``"Length"``, ``"Area"``, and ``"Volume"`` arrays if set
            in the parameters.
            Return type matches input.

        Notes
        -----
        If cells do not have a dimension (for example, the length of
        hexahedral cells), the corresponding array will be all zeros.

        Examples
        --------
        Compute the face area of the example airplane mesh.

        >>> from pyvista import examples
        >>> surf = examples.load_airplane()
        >>> surf = surf.compute_cell_sizes(length=False, volume=False)
        >>> surf.plot(show_edges=True, scalars='Area')

        Create a mesh with cells of various dimensions.

        >>> mesh_0D = examples.cells.Vertex()
        >>> mesh_1D = examples.cells.Line()
        >>> mesh_2D = examples.cells.Quadrilateral()
        >>> mesh_3D = examples.cells.Hexahedron()
        >>> mesh = mesh_0D + mesh_1D + mesh_2D + mesh_3D

        Compute all arrays and compare them.

        >>> sizes = mesh.compute_cell_sizes(vertex_count=True)
        >>> sizes['VertexCount']
        pyvista_ndarray([1., 0., 0., 0.])

        >>> sizes['Length']
        pyvista_ndarray([0., 1., 0., 0.])

        >>> sizes['Area']
        pyvista_ndarray([0., 0., 1., 0.])

        >>> sizes['Volume']
        pyvista_ndarray([0., 0., 0., 1.])

        """
        _raise_if_pointset(self)

        def ensure_arrays_if_empty(dataset: DataSet) -> None:
            if vertex_count:
                dataset.cell_data['VertexCount'] = np.zeros(shape=(0,))
            if area:
                dataset.cell_data['Area'] = np.empty(shape=(0,))
            if length:
                dataset.cell_data['Length'] = np.empty(shape=(0,))
            if volume:
                dataset.cell_data['Volume'] = np.empty(shape=(0,))

        # Compute block by block so each block takes the path for its own type
        if isinstance(self, pv.MultiBlock):
            return cast(
                '_DataSetOrMultiBlockType',
                self.generic_filter(
                    'compute_cell_sizes',
                    length=length,
                    area=area,
                    volume=volume,
                    progress_bar=progress_bar,
                    vertex_count=vertex_count,
                ),
            )

        if self.is_empty:
            # Ensure outputs have arrays so things like `mesh.area` and `mesh.volume` still work
            # Also guard against seg fault https://gitlab.kitware.com/vtk/vtk/-/issues/19978
            out = self.copy()
            ensure_arrays_if_empty(out)
            return cast('_DataSetOrMultiBlockType', out)

        alg = _vtk.vtkCellSizeFilter()
        alg.SetInputDataObject(self)
        alg.SetComputeArea(area)
        alg.SetComputeVolume(volume)
        alg.SetComputeLength(length)
        alg.SetComputeVertexCount(vertex_count)
        _update_alg(alg, progress_bar=progress_bar, message='Computing Cell Sizes')
        return _get_output(alg, output_type=type(self))

    # fmt: off
    # ruff: disable[E501]
    @overload  # MultiBlock
    def cell_centers(self: MultiBlock, *, vertex: bool = ..., pass_cell_data: bool = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet | None]
    def cell_centers(self: MultiBlock[_DataSetType | None], *, vertex: bool = ..., pass_cell_data: bool = ..., progress_bar: bool = ...) -> MultiBlock[PolyData | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet]
    def cell_centers(self: MultiBlock[_DataSetType], *, vertex: bool = ..., pass_cell_data: bool = ..., progress_bar: bool = ...) -> MultiBlock[PolyData]: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def cell_centers(self: MultiBlock[Any], *, vertex: bool = ..., pass_cell_data: bool = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # DataSet
    def cell_centers(self: DataSet, *, vertex: bool = ..., pass_cell_data: bool = ..., progress_bar: bool = ...) -> PolyData: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def cell_centers(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        *,
        vertex: bool = True,
        pass_cell_data: bool = True,
        progress_bar: bool = False,
    ) -> PolyData | MultiBlock:
        """Generate points at the center of the cells in this dataset.

        These points can be used for placing glyphs or vectors.

        Parameters
        ----------
        vertex : bool, default: True
            Enable or disable the generation of vertex cells.

        pass_cell_data : bool, default: True
            If enabled, pass the input cell data through to the output.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData | pyvista.MultiBlock
            Points at the cell centers of the original dataset. Every dataset
            gives a :class:`~pyvista.PolyData`, and a :class:`~pyvista.MultiBlock`
            gives a ``MultiBlock`` of ``PolyData`` blocks, nested blocks included.

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Plane()
        >>> mesh.point_data.clear()
        >>> centers = mesh.cell_centers()
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(mesh, show_edges=True)
        >>> actor = pl.add_points(
        ...     centers,
        ...     render_points_as_spheres=True,
        ...     color='red',
        ...     point_size=20,
        ... )
        >>> pl.show()

        """
        input_mesh = self.cast_to_poly_points() if isinstance(self, pv.PointSet) else self
        alg = _vtk.vtkCellCenters()
        alg.SetInputDataObject(input_mesh)
        alg.SetVertexCells(vertex)
        alg.SetCopyArrays(pass_cell_data)
        _update_alg(
            alg, progress_bar=progress_bar, message='Generating Points at the Center of the Cells'
        )
        return _get_output(alg, output_type=(pv.PolyData, pv.MultiBlock))

    # fmt: off
    # ruff: disable[E501]
    @overload  # MultiBlock
    def cell_data_to_point_data(self: MultiBlock, *, pass_cell_data: bool = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None], which raises
    def cell_data_to_point_data(self: MultiBlock[PointSet | None], *, pass_cell_data: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet], which raises
    def cell_data_to_point_data(self: MultiBlock[PointSet], *, pass_cell_data: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # PointSet, which raises
    def cell_data_to_point_data(self: PointSet, *, pass_cell_data: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # DataSet or MultiBlock
    def cell_data_to_point_data(self: _DataSetOrMultiBlockType, *, pass_cell_data: bool = ..., progress_bar: bool = ...) -> _DataSetOrMultiBlockType: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def cell_data_to_point_data(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        *,
        pass_cell_data: bool = False,
        progress_bar: bool = False,
    ) -> _DataSetOrMultiBlockType:
        """Transform cell data into point data.

        Point data are specified per node and cell data specified
        within cells. Optionally, the input point data can be passed
        through to the output.

        The method of transformation is based on averaging the data
        values of all cells using a particular point. Optionally, the
        input cell data can be passed through to the output as well.

        String arrays are excluded from the conversion with a warning. They are
        passed through to the output when ``pass_cell_data=True``.

        Parameters
        ----------
        pass_cell_data : bool, default: False
            If enabled, pass the input cell data through to the output.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        output : DataSet | MultiBlock
            Dataset with the cell data transformed into point data.
            Return type matches input.

        See Also
        --------
        point_data_to_cell_data
            Similar transformation applied to point data.
        :meth:`~pyvista.ImageDataFilters.cells_to_points`
            Re-mesh :class:`~pyvista.ImageData` to a points-based representation.

        Examples
        --------
        First compute the face area of the example airplane mesh and
        show the cell values. This is to show discrete cell data.

        >>> from pyvista import examples
        >>> surf = examples.load_airplane()
        >>> surf = surf.compute_cell_sizes(length=False, volume=False)
        >>> surf.plot(scalars='Area')

        These cell scalars can be applied to individual points to
        effectively smooth out the cell data onto the points.

        >>> from pyvista import examples
        >>> surf = examples.load_airplane()
        >>> surf = surf.compute_cell_sizes(length=False, volume=False)
        >>> surf = surf.cell_data_to_point_data()
        >>> surf.plot(scalars='Area')

        """
        _raise_if_pointset(self, PointSetNotSupported, 'PointSets contain no cells or cell data.')
        # Convert block by block so each block takes the path for its own type
        if isinstance(self, pv.MultiBlock):
            return cast(
                '_DataSetOrMultiBlockType',
                self.generic_filter(
                    'cell_data_to_point_data',
                    pass_cell_data=pass_cell_data,
                    progress_bar=progress_bar,
                ),
            )

        # VTK drops or interpolates string arrays depending on the dataset type
        filtered = _exclude_string_arrays(self, 'cell')

        alg = _vtk.vtkCellDataToPointData()
        alg.SetInputDataObject(self if filtered is None else filtered)
        alg.SetPassCellData(pass_cell_data)
        _update_alg(
            alg, progress_bar=progress_bar, message='Transforming cell data into point data.'
        )
        output = _get_output(alg, output_type=type(self), active_scalars=self.active_scalars_name)
        if filtered is not None and pass_cell_data:
            output.cell_data.VTKObject.ShallowCopy(self.cell_data.VTKObject)
        return output

    # fmt: off
    # ruff: disable[E501]
    @overload  # MultiBlock
    def ctp(self: MultiBlock, *, pass_cell_data: bool = ..., progress_bar: bool = ..., **kwargs: Any) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None], which raises
    def ctp(self: MultiBlock[PointSet | None], *, pass_cell_data: bool = ..., progress_bar: bool = ..., **kwargs: Any) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet], which raises
    def ctp(self: MultiBlock[PointSet], *, pass_cell_data: bool = ..., progress_bar: bool = ..., **kwargs: Any) -> NoReturn: ...  # type: ignore[misc]
    @overload  # PointSet, which raises
    def ctp(self: PointSet, *, pass_cell_data: bool = ..., progress_bar: bool = ..., **kwargs: Any) -> NoReturn: ...  # type: ignore[misc]
    @overload  # DataSet or MultiBlock
    def ctp(self: _DataSetOrMultiBlockType, *, pass_cell_data: bool = ..., progress_bar: bool = ..., **kwargs: Any) -> _DataSetOrMultiBlockType: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def ctp(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        *,
        pass_cell_data: bool = False,
        progress_bar: bool = False,
        **kwargs: Any,
    ) -> _DataSetOrMultiBlockType:
        """Transform cell data into point data.

        Point data are specified per node and cell data specified
        within cells. Optionally, the input point data can be passed
        through to the output.

        This method is an alias for :func:`cell_data_to_point_data`.

        Parameters
        ----------
        pass_cell_data : bool, default: False
            If enabled, pass the input cell data through to the output.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        **kwargs : dict, optional
            Deprecated keyword argument ``pass_cell_arrays``.

        Returns
        -------
        output : DataSet | MultiBlock
            Dataset with the cell data transformed into point data.
            Return type matches input.

        """
        return cast(
            '_DataSetOrMultiBlockType',
            self.cell_data_to_point_data(
                pass_cell_data=pass_cell_data,
                progress_bar=progress_bar,
                **kwargs,
            ),
        )

    # fmt: off
    # ruff: disable[E501]
    @overload  # MultiBlock
    def point_data_to_cell_data(self: MultiBlock, *, pass_point_data: bool = ..., categorical: bool = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None], which raises
    def point_data_to_cell_data(self: MultiBlock[PointSet | None], *, pass_point_data: bool = ..., categorical: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet], which raises
    def point_data_to_cell_data(self: MultiBlock[PointSet], *, pass_point_data: bool = ..., categorical: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # PointSet, which raises
    def point_data_to_cell_data(self: PointSet, *, pass_point_data: bool = ..., categorical: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # DataSet or MultiBlock
    def point_data_to_cell_data(self: _DataSetOrMultiBlockType, *, pass_point_data: bool = ..., categorical: bool = ..., progress_bar: bool = ...) -> _DataSetOrMultiBlockType: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def point_data_to_cell_data(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        *,
        pass_point_data: bool = False,
        categorical: bool = False,
        progress_bar: bool = False,
    ) -> _DataSetOrMultiBlockType:
        """Transform point data into cell data.

        Point data are specified per node and cell data specified within cells.
        Optionally, the input point data can be passed through to the output.

        String arrays are excluded from the conversion with a warning. They are
        passed through to the output when ``pass_point_data=True``.

        Parameters
        ----------
        pass_point_data : bool, default: False
            If enabled, pass the input point data through to the output.

        categorical : bool, default: False
            Control whether the source point data is to be treated as
            categorical. If ``True``,  histogramming is used to assign the
            cell data. Specifically, a histogram is populated for each cell
            from the scalar values at each point, and the bin with the most
            elements is selected. In case of a tie, the smaller value is selected.

            .. note::

                If the point data is continuous, values that are almost equal (within
                ``1e-6``) are merged into a single bin. Otherwise, for discrete data
                the number of bins equals the number of unique values.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        output : DataSet | MultiBlock
            Dataset with the point data transformed into cell data.
            Return type matches input.

        See Also
        --------
        cell_data_to_point_data
            Similar transformation applied to cell data.
        :meth:`~pyvista.ImageDataFilters.points_to_cells`
            Re-mesh :class:`~pyvista.ImageData` to a cells-based representation.

        Examples
        --------
        Color cells by their z coordinates. First, create point
        scalars based on z-coordinates of a sample sphere mesh. Then
        convert this point data to cell data. Use a low resolution
        sphere for emphasis of cell valued data.

        First, plot these values as point values to show the
        difference between point and cell data.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere(theta_resolution=10, phi_resolution=10)
        >>> sphere['Z Coordinates'] = sphere.points[:, 2]
        >>> sphere.plot()

        Now, convert these values to cell data and then plot it.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere(theta_resolution=10, phi_resolution=10)
        >>> sphere['Z Coordinates'] = sphere.points[:, 2]
        >>> sphere = sphere.point_data_to_cell_data()
        >>> sphere.plot()

        """
        _raise_if_pointset(self, PointSetNotSupported, 'PointSets contain no cells or cell data.')
        # Convert block by block so each block takes the path for its own type
        if isinstance(self, pv.MultiBlock):
            return cast(
                '_DataSetOrMultiBlockType',
                self.generic_filter(
                    'point_data_to_cell_data',
                    pass_point_data=pass_point_data,
                    categorical=categorical,
                    progress_bar=progress_bar,
                ),
            )

        # String arrays segfault vtkPointDataToCellData, so convert without them
        filtered = _exclude_string_arrays(self, 'point')

        alg = _vtk.vtkPointDataToCellData()
        alg.SetInputDataObject(self if filtered is None else filtered)
        alg.SetPassPointData(pass_point_data)
        alg.SetCategoricalData(categorical)
        _update_alg(
            alg, progress_bar=progress_bar, message='Transforming point data into cell data'
        )
        output = _get_output(alg, output_type=type(self), active_scalars=self.active_scalars_name)
        if filtered is not None and pass_point_data:
            output.point_data.VTKObject.ShallowCopy(self.point_data.VTKObject)
        return output

    # fmt: off
    # ruff: disable[E501]
    @overload  # MultiBlock
    def ptc(self: MultiBlock, *, pass_point_data: bool = ..., progress_bar: bool = ..., **kwargs: Any) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None], which raises
    def ptc(self: MultiBlock[PointSet | None], *, pass_point_data: bool = ..., progress_bar: bool = ..., **kwargs: Any) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet], which raises
    def ptc(self: MultiBlock[PointSet], *, pass_point_data: bool = ..., progress_bar: bool = ..., **kwargs: Any) -> NoReturn: ...  # type: ignore[misc]
    @overload  # PointSet, which raises
    def ptc(self: PointSet, *, pass_point_data: bool = ..., progress_bar: bool = ..., **kwargs: Any) -> NoReturn: ...  # type: ignore[misc]
    @overload  # DataSet or MultiBlock
    def ptc(self: _DataSetOrMultiBlockType, *, pass_point_data: bool = ..., progress_bar: bool = ..., **kwargs: Any) -> _DataSetOrMultiBlockType: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def ptc(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        *,
        pass_point_data: bool = False,
        progress_bar: bool = False,
        **kwargs: Any,
    ) -> _DataSetOrMultiBlockType:
        """Transform point data into cell data.

        Point data are specified per node and cell data specified
        within cells. Optionally, the input point data can be passed
        through to the output.

        This method is an alias for :func:`point_data_to_cell_data`.

        Parameters
        ----------
        pass_point_data : bool, default: False
            If enabled, pass the input point data through to the output.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        **kwargs : dict, optional
            Deprecated keyword argument ``pass_point_arrays``.

        Returns
        -------
        output : DataSet | MultiBlock
            Dataset with the point data transformed into cell data.
            Return type matches input.

        """
        return cast(
            '_DataSetOrMultiBlockType',
            self.point_data_to_cell_data(
                pass_point_data=pass_point_data,
                progress_bar=progress_bar,
                **kwargs,
            ),
        )

    # fmt: off
    # ruff: disable[E501]
    @overload  # MultiBlock
    def triangulate(self: MultiBlock, *, inplace: bool = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None], which raises
    def triangulate(self: MultiBlock[PointSet | None], *, inplace: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet], which raises
    def triangulate(self: MultiBlock[PointSet], *, inplace: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[PolyData | None]
    def triangulate(self: MultiBlock[PolyData | None], *, inplace: bool = ..., progress_bar: bool = ...) -> MultiBlock[PolyData | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[PolyData]
    def triangulate(self: MultiBlock[PolyData], *, inplace: bool = ..., progress_bar: bool = ...) -> MultiBlock[PolyData]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet | None]
    def triangulate(self: MultiBlock[_DataSetType | None], *, inplace: bool = ..., progress_bar: bool = ...) -> MultiBlock[UnstructuredGrid | None]: ...  # type: ignore[misc]
    @overload  # MultiBlock[DataSet]
    def triangulate(self: MultiBlock[_DataSetType], *, inplace: bool = ..., progress_bar: bool = ...) -> MultiBlock[UnstructuredGrid]: ...  # type: ignore[misc]
    @overload  # MultiBlock
    def triangulate(self: MultiBlock[Any], *, inplace: bool = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # PointSet, which raises
    def triangulate(self: PointSet, *, inplace: bool = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # DataSet
    def triangulate(self: DataSet, *, inplace: bool = ..., progress_bar: bool = ...) -> UnstructuredGrid: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def triangulate(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        *,
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> UnstructuredGrid | MultiBlock:
        """Return an all triangle mesh.

        More complex polygons will be broken down into triangles.

        Parameters
        ----------
        inplace : bool, default: False
            Updates mesh in-place. Only a :class:`~pyvista.PolyData` or
            :class:`~pyvista.UnstructuredGrid` input can be updated in place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.UnstructuredGrid | pyvista.MultiBlock
            Mesh containing only linear cells. A dataset gives an
            :class:`~pyvista.UnstructuredGrid`, and a :class:`~pyvista.MultiBlock`
            gives a ``MultiBlock`` whose blocks each take the path for their own
            type, nested blocks included, so a :class:`~pyvista.PolyData` block gives
            a ``PolyData`` through :meth:`~pyvista.PolyDataFilters.triangulate`.

        Examples
        --------
        Generate a mesh with quadrilateral faces.

        >>> import pyvista as pv
        >>> plane = pv.Plane()
        >>> plane.point_data.clear()
        >>> plane.plot(show_edges=True, line_width=5)

        Convert it to an all triangle mesh.

        >>> mesh = plane.triangulate()
        >>> mesh.plot(show_edges=True, line_width=5)

        """
        _raise_if_pointset(self)
        # Triangulate block by block so each block takes the path for its own type
        if isinstance(self, pv.MultiBlock):
            return self.generic_filter('triangulate', inplace=inplace, progress_bar=progress_bar)

        inplace_target = _validate_triangulate_inplace(self) if inplace else None

        alg = _vtk.vtkDataSetTriangleFilter()
        alg.SetInputData(self)
        _update_alg(alg, progress_bar=progress_bar, message='Converting to triangle mesh')

        mesh = _get_output(alg, output_type=pv.UnstructuredGrid)
        if inplace_target is not None:
            inplace_target.copy_from(mesh, deep=False)
            return inplace_target
        return mesh

    def sample(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        target: DataSet | MultiBlock[Any] | PartitionedDataSet | _vtk.vtkDataSet,
        *,
        tolerance: float | None = None,
        pass_cell_data: bool = True,
        pass_point_data: bool = True,
        categorical: bool = False,
        progress_bar: bool = False,
        locator: Literal['cell', 'cell_tree', 'obb_tree', 'static_cell']
        | _vtk.vtkAbstractCellLocator
        | None = 'static_cell',
        pass_field_data: bool = True,
        mark_blank: bool = True,
        snap_to_closest_point: bool = False,
    ) -> _DataSetOrMultiBlockType:
        """Resample array data from a passed mesh onto this mesh.

        For ``mesh1.sample(mesh2)``, the arrays from ``mesh2`` are sampled onto
        the points of ``mesh1``. This function interpolates within an
        enclosing cell. This contrasts with
        :func:`pyvista.DataSetFilters.interpolate` that uses a distance
        weighting for nearby points. If there is cell topology, ``sample`` is
        usually preferred.

        The point data 'vtkValidPointMask' stores whether the point could be sampled
        with a value of 1 meaning successful sampling. And a value of 0 means
        unsuccessful.

        This uses :vtk:`vtkResampleWithDataSet`.

        Parameters
        ----------
        target : pyvista.DataSet | pyvista.MultiBlock | pyvista.PartitionedDataSet
            The vtk data object to sample from - point and cell arrays from
            this object are sampled onto the nodes of the ``dataset`` mesh. A
            composite target is sampled block by block, keeping the first block
            to sample each point.

        tolerance : float, optional
            Tolerance used to compute whether a point in the source is
            in a cell of the input. If not given, tolerance is
            automatically generated.

        pass_cell_data : bool, default: True
            Preserve source mesh's original cell data arrays.

        pass_point_data : bool, default: True
            Preserve source mesh's original point data arrays.

        categorical : bool, default: False
            Control whether the target's active point scalars are to be treated
            as categorical. If the data is categorical, then the resultant data
            will be determined by a nearest neighbor interpolation scheme. All
            other arrays are interpolated normally.

            The target must have single-component point scalars. They are made
            active when the target has exactly one such array and none is active
            already. A composite target is sampled block by block, keeping the
            first block to sample each point, so every block needs them.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        locator : :vtk:`vtkAbstractCellLocator` or str or None, default: 'static_cell'
            Prototype cell locator to perform the ``FindCell()``
            operation. If ``None``, uses the DataSet ``FindCell`` method.
            Valid strings with mapping to vtk cell locators are

                * ``'cell'`` - :vtk:`vtkCellLocator`
                * ``'cell_tree'`` - :vtk:`vtkCellTreeLocator`
                * ``'obb_tree'`` - :vtk:`vtkOBBTree`
                * ``'static_cell'`` - :vtk:`vtkStaticCellLocator`

            .. deprecated:: 0.50.0
                ``'obb_tree'`` is deprecated. :vtk:`vtkOBBTree` does not implement
                ``FindCell`` and never accelerated sampling. It raises with VTK 9.7
                and newer.

        pass_field_data : bool, default: True
            Preserve source mesh's original field data arrays.

        mark_blank : bool, default: True
            Whether to mark blank points and cells in "vtkGhostType".

        snap_to_closest_point : bool, default: False
            Whether to snap to cell with closest point if no cell is found. Useful
            when sampling from data with vertex cells. Requires vtk >=9.3.0.

            .. versionadded:: 0.43

        Returns
        -------
        output : DataSet | MultiBlock
            Dataset containing resampled data.
            Return type matches input.

        Raises
        ------
        TypeError
            If ``target`` cannot be wrapped as a dataset or a composite of datasets.

        ValueError
            If ``categorical=True`` and the target has no single-component point
            scalars, if it has several and none is active, or if ``locator`` is a
            :vtk:`vtkOBBTree` and VTK is 9.7 or newer.

        See Also
        --------
        pyvista.DataSetFilters.interpolate
            Interpolate values from one mesh onto another.

        pyvista.DataObjectFilters.resample_to_image
            Sample onto a new :class:`~pyvista.ImageData` which fits the input's bounds,
            without building the image first.

        pyvista.ImageDataFilters.resample
            Resample image data to modify its dimensions and spacing.

        pyvista.ImageDataFilters.reslice
            Sample an image at the points of a reference image. Prefer it when both
            meshes are :class:`~pyvista.ImageData`: it returns the resampled array alone,
            and offers the border, interpolation, and anti-aliasing options images need.

        Examples
        --------
        Resample data from another dataset onto a sphere.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> mesh = pv.Sphere(center=(4.5, 4.5, 4.5), radius=4.5)
        >>> data_to_probe = examples.load_uniform()
        >>> result = mesh.sample(data_to_probe)
        >>> result.plot(scalars='Spatial Point Data')

        If sampling from a set of points represented by a ``(n, 3)``
        shaped ``numpy.ndarray``, they need to be converted to a
        PyVista DataSet, for example, :class:`pyvista.PolyData`, first.

        >>> import numpy as np
        >>> points = np.array([[1.5, 5.0, 6.2], [6.7, 4.2, 8.0]])
        >>> mesh = pv.PolyData(points)
        >>> result = mesh.sample(data_to_probe)
        >>> result['Spatial Point Data']
        pyvista_ndarray([ 46.5 , 225.12])

        """
        options: dict[str, Any] = dict(
            tolerance=tolerance,
            pass_cell_data=pass_cell_data,
            pass_point_data=pass_point_data,
            progress_bar=progress_bar,
            locator=locator,
            pass_field_data=pass_field_data,
            mark_blank=mark_blank,
            snap_to_closest_point=snap_to_closest_point,
        )

        # Sample block by block so each block takes the path for its own type
        if isinstance(self, pv.MultiBlock):
            return cast(
                '_DataSetOrMultiBlockType',
                self.generic_filter('sample', target=target, categorical=categorical, **options),
            )

        target_ = wrap(target)
        if not isinstance(target_, (pv.DataSet, pv.MultiBlock, pv.PartitionedDataSet)):
            msg = (
                'Sampling target must be a dataset or a composite of datasets, got '
                f'{type(target_).__name__}.'
            )
            raise TypeError(msg)
        if categorical:
            blocks = _categorical_blocks(target_)
            if not blocks:
                categorical = False
            elif isinstance(target_, (pv.MultiBlock, pv.PartitionedDataSet)):
                return cast(
                    '_DataSetOrMultiBlockType',
                    _sample_composite_categorical(self, blocks, options=options),
                )
            else:
                target_ = blocks[0]

        alg = _vtk.vtkResampleWithDataSet()  # Construct the ResampleWithDataSet object
        alg.SetInputData(
            self
        )  # Set the Input data (actually the source i.e. where to sample from)
        # Set the Source data (actually the target, i.e. where to sample to)
        alg.SetSourceData(target_)
        alg.SetPassCellArrays(pass_cell_data)
        alg.SetPassPointArrays(pass_point_data)
        alg.SetPassFieldArrays(pass_field_data)

        alg.SetMarkBlankPointsAndCells(mark_blank)
        alg.SetCategoricalData(categorical)

        if tolerance is not None:
            alg.SetComputeTolerance(False)
            alg.SetTolerance(tolerance)
        if locator:
            if isinstance(locator, str):
                locator_map = {
                    'cell': _vtk.vtkCellLocator(),
                    'cell_tree': _vtk.vtkCellTreeLocator(),
                    'obb_tree': _vtk.vtkOBBTree(),
                    'static_cell': _vtk.vtkStaticCellLocator(),
                }
                try:
                    locator = locator_map[locator]
                except KeyError as err:
                    msg = f'locator must be a string from {locator_map.keys()}, got {locator}'
                    raise ValueError(msg) from err

            if isinstance(locator, _vtk.vtkOBBTree):
                _deprecate_obb_tree_locator()

            if pv.vtk_version_info >= (9, 7):
                alg.SetCellLocator(locator)
            else:
                alg.SetCellLocatorPrototype(locator)

        if snap_to_closest_point:
            try:
                alg.SnapToCellWithClosestPointOn()
            except AttributeError:  # pragma: no cover
                msg = '`snap_to_closest_point=True` requires vtk 9.3.0 or newer'
                raise VTKVersionError(msg)
        _update_alg(
            alg,
            progress_bar=progress_bar,
            message='Resampling array Data from a Passed Mesh onto Mesh',
        )
        return _get_output(alg, output_type=type(self))

    # fmt: off
    # ruff: disable[E501]
    @overload  # MultiBlock
    def cell_quality(self: MultiBlock, quality_measure: Literal['all', 'all_valid'] | _CellQualityLiteral | Sequence[_CellQualityLiteral] = ..., *, null_value: float = ..., progress_bar: bool = ...) -> MultiBlock: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet | None], which raises
    def cell_quality(self: MultiBlock[PointSet | None], quality_measure: Literal['all', 'all_valid'] | _CellQualityLiteral | Sequence[_CellQualityLiteral] = ..., *, null_value: float = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # MultiBlock[PointSet], which raises
    def cell_quality(self: MultiBlock[PointSet], quality_measure: Literal['all', 'all_valid'] | _CellQualityLiteral | Sequence[_CellQualityLiteral] = ..., *, null_value: float = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # PointSet, which raises
    def cell_quality(self: PointSet, quality_measure: Literal['all', 'all_valid'] | _CellQualityLiteral | Sequence[_CellQualityLiteral] = ..., *, null_value: float = ..., progress_bar: bool = ...) -> NoReturn: ...  # type: ignore[misc]
    @overload  # DataSet or MultiBlock
    def cell_quality(self: _DataSetOrMultiBlockType, quality_measure: Literal['all', 'all_valid'] | _CellQualityLiteral | Sequence[_CellQualityLiteral] = ..., *, null_value: float = ..., progress_bar: bool = ...) -> _DataSetOrMultiBlockType: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def cell_quality(  # type: ignore[misc]
        self: _DataSetOrMultiBlockType,
        quality_measure: Literal['all', 'all_valid']
        | _CellQualityLiteral
        | Sequence[_CellQualityLiteral] = 'scaled_jacobian',
        *,
        null_value: float = -1.0,
        progress_bar: bool = False,
    ) -> _DataSetOrMultiBlockType:
        r"""Compute a function of (geometric) quality for each cell of a mesh.

        The per-cell quality is added to the mesh's cell data, in an array with
        the same name as the quality measure. Cell types not supported by this
        filter or undefined quality of supported cell types will have an
        entry of ``-1``.

        See the :ref:`cell_quality_measures_table` below for all measures and the
        :class:`~pyvista.CellType` supported by each one.
        Defaults to computing the ``scaled_jacobian`` quality measure.

        .. _cell_quality_measures_table:

        .. include:: /api/core/cell_quality/cell_quality_measures_table.rst

        .. note::

            Refer to the `Verdict Library Reference Manual <https://github.com/sandialabs/verdict/raw/master/SAND2007-2853p.pdf>`_
            for low-level technical information about how each metric is computed.

        .. versionadded:: 0.45

        Parameters
        ----------
        quality_measure : str | sequence[str], default: 'scaled_jacobian'
            The cell quality measures to use. May be either:

            - A single measure or a sequence of measures listed in
              :ref:`cell_quality_measures_table`.
            - ``'all'`` to compute all measures.
            - ``'all_valid'`` to only keep quality measures that are valid for the mesh's
              cell types.

            A separate array is created for each measure.

        null_value : float, default: -1.0
            Float value for undefined quality. Undefined quality are qualities
            that could be addressed by this filter but is not well defined for
            the particular geometry of cell in question, for example, a volume query
            for a triangle. Undefined quality will always be undefined.
            The default value is -1.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        output : DataSet | MultiBlock
            Dataset with the computed mesh quality. Return type matches input.
            Cell data arrays with the computed quality measures are included.

        See Also
        --------
        :func:`~pyvista.cell_quality_info`
            Return information about a cell's quality measure, e.g. acceptable range.
        :meth:`~pyvista.DataObjectFilters.cell_validator`
        :meth:`~pyvista.DataObjectFilters.validate_mesh`

        Examples
        --------
        Compute and plot the minimum angle of a sample sphere mesh.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere(theta_resolution=20, phi_resolution=20)
        >>> cqual = sphere.cell_quality('min_angle')
        >>> cqual.plot(show_edges=True)

        Quality measures like ``'volume'`` do not apply to 2D cells, and a null value
        of ``-1`` is returned.

        >>> qual = sphere.cell_quality('volume')
        >>> qual.get_data_range('volume')
        (np.float64(-1.0), np.float64(-1.0))

        Compute all valid quality measures for the sphere. These measures all return
        non-null values for :attr:`~pyvista.CellType.TRIANGLE` cells.

        >>> cqual = sphere.cell_quality('all_valid')
        >>> valid_measures = cqual.cell_data.keys()
        >>> valid_measures  # doctest: +NORMALIZE_WHITESPACE
        ['area',
         'aspect_frobenius',
         'aspect_ratio',
         'condition',
         'distortion',
         'max_angle',
         'min_angle',
         'radius_ratio',
         'relative_size_squared',
         'scaled_jacobian',
         'shape',
         'shape_and_size']

        """
        _raise_if_pointset(self)
        # Validate measures
        _validation.check_instance(quality_measure, (str, list, tuple), name='quality_measure')
        keep_valid_only = quality_measure == 'all_valid'
        measures_available = _get_cell_quality_measures()
        measures_available_names = cast(
            'list[_CellQualityLiteral]', list(measures_available.keys())
        )
        if quality_measure in ['all', 'all_valid']:
            measures_requested = measures_available_names
        else:
            measures = [quality_measure] if isinstance(quality_measure, str) else quality_measure
            for measure in measures:
                _validation.check_contains(
                    measures_available_names, must_contain=measure, name='quality_measure'
                )
            measures_requested = cast('list[_CellQualityLiteral]', measures)

        cell_quality = functools.partial(
            DataObjectFilters._dataset_cell_quality,
            measures_requested=measures_requested,
            measures_available=measures_available,
            keep_valid_only=keep_valid_only,
            null_value=null_value,
            progress_bar=progress_bar,
        )
        return (
            self.generic_filter(cell_quality)  # type: ignore[return-value]
            if isinstance(self, pv.MultiBlock)
            else cell_quality(self)
        )

    def _dataset_cell_quality(  # type: ignore[misc]
        self: _DataSetType,
        *,
        measures_requested: list[_CellQualityLiteral],
        measures_available: dict[str, str],
        keep_valid_only: bool,
        null_value: float,
        progress_bar: bool,
    ) -> _DataSetType:
        """Compute cell quality of a DataSet (internal method)."""
        _raise_if_pointset(self)
        CELL_QUALITY = 'CellQuality'

        alg = _vtk.vtkCellQuality()
        alg.SetUndefinedQuality(null_value)

        if 'size' in ''.join(measures_requested):
            # Need to compute mesh quality statistics to get average cell size.
            # We only need to do this once. This will create field data arrays:
            # 'TriArea', 'QuadArea', 'TetVolume', 'PyrVolume', 'WedgeVolume', 'HexVolume'
            # which are used later by vtkCellQuality
            mesh_quality = _vtk.vtkMeshQuality()
            # Only the size statistics are kept, so its per-cell measure warnings are noise
            mesh_quality.AddObserver(_vtk.vtkCommand.WarningEvent, lambda *_: None)
            mesh_quality.SaveCellQualityOff()
            mesh_quality.SetInputData(self)
            # Setting any 'Size' measure for any cell (tri, quad, etc.) is sufficient to
            # ensure all necessary base stats are computed for all cell types and for
            # all 'Size' measures
            mesh_quality.SetTriangleQualityMeasureToShapeAndSize()
            mesh_quality.Update()

            alg.SetInputDataObject(mesh_quality.GetOutput())
        else:
            alg.SetInputDataObject(self)

        output = self.copy()

        # Compute all measures
        for measure in measures_requested:
            # Set measure and update
            getattr(alg, measures_available[measure])()
            _update_alg(
                alg, progress_bar=progress_bar, message=f"Computing Cell Quality '{measure}'"
            )

            # Store the cell quality array with the output
            cell_quality_array = _get_output(alg, output_type=pv.DataSet).cell_data[CELL_QUALITY]
            if keep_valid_only and (
                np.max(cell_quality_array) == np.min(cell_quality_array) == null_value
            ):
                continue
            output.cell_data[measure] = cell_quality_array
        return output

    def resample_to_image(  # type: ignore[misc]
        self: DataSet | MultiBlock,
        *,
        reference_volume: ImageData | None = None,
        dimensions: VectorLikeInt | None = None,
        spacing: float | VectorLikeFloat | None = None,
        target_n_points: int | None = None,
        max_n_points: int | None = None,
        rounding_func: Callable[[VectorLikeFloat], VectorLikeInt] | None = None,
        cell_length_percentile: float | None = None,
        cell_length_sample_size: int | None = None,
        method: Literal['sample', 'interpolate'] | None = None,
        null_value: float | None = None,
        mark_blank: bool = False,
        tolerance: float | None = None,
        categorical: bool | None = None,
        radius: float | None = None,
        sharpness: float | None = None,
        progress_bar: bool = False,
    ) -> ImageData:
        """Resample this mesh's arrays onto a uniform grid.

        The mesh's arrays are resampled at the points of a new
        :class:`~pyvista.ImageData`. Each point is the center of a voxel, and the voxels
        tile the input's bounds, so the image's points are inset half a spacing from
        those bounds. This is a one-line alternative to building the grid explicitly and
        calling :meth:`~pyvista.DataObjectFilters.sample` or
        :meth:`~pyvista.DataSetFilters.interpolate` on it.

        The output geometry can be controlled in several ways:

        #. Specify the output geometry using a ``reference_volume``.

        #. Specify the ``spacing`` explicitly.

        #. Specify the ``dimensions`` explicitly.

        #. Specify the ``target_n_points``. The spacing is isotropic and estimated so
           the output has approximately this many points.

        #. Specify the ``cell_length_percentile``. The spacing is estimated from the
           mesh's cells using the specified percentile.

        Set ``max_n_points`` to cap the result of any of these. It differs from
        ``target_n_points``, which is a resolution to aim for: a geometry specified
        explicitly raises if it exceeds the cap, while an estimated one is coarsened to
        fit.

        Use ``reference_volume`` for full control of the output's geometry. For
        all other options, the geometry is implicitly defined such that the generated
        voxels fit the bounds of the input mesh.

        If no inputs are provided, ``cell_length_percentile=0.1`` (tenth percentile) is
        used by default to estimate the spacing, so the input's own cells set the
        resolution.

        The values are resampled with one of two methods, chosen by ``method``:

        #. ``'sample'`` interpolates inside the input's cells, and is the default for
           an input with volumetric cells. It is the only method which uses the input's
           topology, and the only one which reads its cell data. It keeps the voxels
           whose centre lies inside a cell, so the result stops just inside a volumetric
           mesh's surface.

        #. ``'interpolate'`` interpolates from the input's points within ``radius``, and
           is the default otherwise, since a cell search misses most of a curved surface
           and all of a point cloud. It reads point data only. By default ``radius``
           reaches across the input's cells, so every voxel a cell crosses is filled and
           the result straddles the input.

        Both write to the output's point data, and resampling a solid therefore fills
        different voxels than resampling its surface.

        A flat input is the exception: its voxels are centered on it, so ``'sample'``
        reaches every one of them and reproduces the values exactly.

        .. versionadded:: 0.50

        .. note::
            Voxels with no value are flagged with a ``'vtkValidPointMask'`` point data
            array. Set ``mark_blank=True`` to also hide them with a ``'vtkGhostType'``
            array, so volume rendering the output shows those regions as transparent.

        .. note::
            A :class:`~pyvista.MultiBlock` is resampled as a whole: one grid covers every
            block, a voxel takes its value from whichever block reaches it, and only the
            arrays every block has are kept. The ``method`` is chosen for the composite as
            a whole, so a surface among solids needs ``method='interpolate'`` to be
            filled.

        Parameters
        ----------
        reference_volume : ImageData, optional
            Volume to use as a reference. The output will have the same ``dimensions``,
            ``origin``, ``spacing``, ``offset``, and ``direction_matrix`` as the reference.
            Only this geometry is taken from it; its arrays are not read.

        dimensions : VectorLikeInt, optional
            Dimensions of the generated image. Set this value to control the
            dimensions explicitly. If unset, the dimensions are defined implicitly
            through other parameters. See summary and examples for details.

        spacing : float | VectorLikeFloat, optional
            Approximate spacing to use for the generated image. Set this value
            to control the spacing explicitly. If unset, the spacing is defined
            implicitly through other parameters. See summary and examples for details.

        target_n_points : int, optional
            Approximate number of points to generate. The spacing is isotropic and
            chosen so the output holds about this many points, distributed between the
            axes in proportion to the input's bounds. An axis with no extent holds a
            single point and takes no part in the count. Rounding to whole voxels means
            the count is approached, not matched exactly. Cannot be set with
            ``reference_volume``, ``dimensions``, ``spacing``, or the cell length
            options.

        max_n_points : int, optional
            Strict upper bound on the number of points generated. Unlike
            ``target_n_points``, which is only approached, this limit is never exceeded.
            How it is enforced depends on how the geometry is defined:

            - Geometry set explicitly, with ``reference_volume``, ``dimensions``,
              ``spacing`` or a cell length option, raises if it exceeds the limit.
            - ``target_n_points`` must not exceed the limit, and the grid estimated from
              it is coarsened if rounding would take it above.
            - Geometry left to the defaults is coarsened to fit, without raising.

        rounding_func : Callable[VectorLikeFloat, VectorLikeInt], optional
            Control how the dimensions are rounded to integers based on the provided or
            calculated ``spacing``. Should accept a length-3 vector containing the
            dimension values along the three directions and return a length-3 vector.
            :func:`numpy.round` is used by default.

            Rounding the dimensions implies rounding the actual spacing.

            Cannot be set together with ``reference_volume`` or ``dimensions``.

        cell_length_percentile : float, optional
            Cell length percentage ``p`` to use for computing the default ``spacing``.
            Default is ``0.1`` (tenth percentile) and must be between ``0`` and ``1``.
            The ``p``-th percentile is computed from the lengths of the edges of the
            mesh's own cells, with every block of a composite included. Up to
            ``cell_length_sample_size`` cells are used, drawn at random with a fixed
            seed, and degenerate edges with zero length are ignored.

            The estimate is a single value which is used for all three axes, so an
            anisotropic input is resampled below its native spacing along its coarsest
            axis.

            Has no effect if ``dimensions`` or ``reference_volume`` are specified.

        cell_length_sample_size : int, optional
            Maximum number of cells to use when computing the ``cell_length_percentile``.
            ``100 000`` cells are used by default.

        method : 'sample' | 'interpolate', optional
            Method used to compute each voxel's value. ``'sample'`` interpolates inside
            the input's cells, and ``'interpolate'`` interpolates from its points within
            ``radius``. By default ``'sample'`` is used for an input with volumetric
            cells and ``'interpolate'`` is used otherwise. See summary for details.

            ``'interpolate'`` reads point data only, so the input's cell data is dropped
            and a warning is raised. Call
            :meth:`~pyvista.DataObjectFilters.cell_data_to_point_data` on the input to
            keep it.
            It writes every array as ``float32``, so an integer array comes back as
            floats.

        null_value : float, optional
            Value given to the voxels which no value could be resampled for. Every
            array of the output takes it, and zero is used by default. Both methods
            accept it, though only ``method='interpolate'`` has it natively; under
            ``method='sample'`` this filter fills the voxels itself, and the value must
            fit the data type of the arrays it fills.

        mark_blank : bool, default: False
            Hide the voxels which no value could be resampled for, by flagging them in a
            ``'vtkGhostType'`` array. These are the voxels holding ``null_value``. Every
            voxel is visible by default, and the blank ones can be filtered with the
            ``'vtkValidPointMask'`` array instead.

        tolerance : float, optional
            Requires ``method='sample'``, and is forwarded to
            :meth:`~pyvista.DataObjectFilters.sample`.
            Tolerance used when locating the cell a voxel is sampled from. The tolerance
            computed by :vtk:`vtkResampleWithDataSet` is used by default.

        categorical : bool, optional
            Requires ``method='sample'``, and is forwarded to
            :meth:`~pyvista.DataObjectFilters.sample`.
            Control whether the source point data is to be treated as categorical. If
            ``True``, the resampled point data will be determined by a nearest neighbor
            interpolation scheme. ``False`` by default.

        radius : float, optional
            Requires ``method='interpolate'``, and is forwarded to
            :meth:`~pyvista.DataSetFilters.interpolate`.
            Distance from a voxel's center within which the input's points contribute to
            it. By default it is the 95th percentile of the length of the input's cell
            edges, so that a cell's points reach every voxel the cell crosses, and never
            less than half a voxel's diagonal, which is what a point cloud gets.

        sharpness : float, optional
            Requires ``method='interpolate'``, and is forwarded to
            :meth:`~pyvista.DataSetFilters.interpolate`.
            Sharpness of the Gaussian interpolation kernel, ``2.0`` by default. As this
            value increases, the weights of points far from a voxel's center fall off
            faster.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        ImageData
            Uniform grid with the input's arrays sampled onto its points. The voxels are
            points, not :attr:`~pyvista.CellType.VOXEL` cells;
            :meth:`~pyvista.ImageDataFilters.points_to_cells` converts them and carries
            the blanking over. See :ref:`image_representations_example` for the
            difference.

        See Also
        --------
        pyvista.DataObjectFilters.sample
            Filter used by ``method='sample'``. Samples onto an existing mesh of any
            type, and exposes options this one does not.

        pyvista.DataSetFilters.interpolate
            Filter used by ``method='interpolate'``. Interpolates onto an existing mesh
            of any type, and exposes options this one does not.

        pyvista.ImageDataFilters.resample
            Change the dimensions or spacing of an image which is already
            :class:`~pyvista.ImageData`.

        pyvista.DataSetFilters.voxelize_binary_mask
            Voxelize the inside of a closed surface as a mask. Operates on a surface's
            geometry and generates a new array instead of resampling existing ones. It
            places its voxels identically to this filter, and keeps essentially the same
            voxels that ``method='sample'`` keeps for the solid a surface encloses.

        pyvista.create_grid
            Create a uniform grid surrounding a dataset. Its points lie on the dataset's
            bounds, whereas this filter's voxels fit them.

        Examples
        --------
        Resample a solid sphere's point data onto a uniform grid. The spacing is
        estimated from the mesh's own cells.

        >>> import pyvista as pv
        >>> solid_sphere = pv.SolidSphere()
        >>> solid_sphere['height'] = solid_sphere.points[:, 2]
        >>> volume = solid_sphere.resample_to_image()

        Volume render the result. Every voxel is visible, so the volume is a solid
        block.

        >>> volume.plot(volume=True)

        Set ``mark_blank=True`` to hide the voxels no value could be resampled for.

        >>> blanked = solid_sphere.resample_to_image(mark_blank=True)
        >>> blanked.plot(volume=True)

        Set the ``dimensions`` or the ``spacing`` to control the resolution explicitly.

        >>> solid_sphere.resample_to_image(spacing=0.05).dimensions
        (20, 20, 20)

        Compare the three kinds of input the sphere can be given as: a solid, the
        surface enclosing it, and its points alone.

        >>> def resample_as_voxels(mesh):
        ...     image = mesh.resample_to_image(spacing=0.05, mark_blank=True)
        ...     return image.points_to_cells()
        >>> surface = solid_sphere.extract_surface(algorithm=None)
        >>> pointset = solid_sphere.cast_to_pointset()
        >>> datasets = {
        ...     'solid': solid_sphere,
        ...     'solid voxels': resample_as_voxels(solid_sphere),
        ...     'surface': surface,
        ...     'surface voxels': resample_as_voxels(surface),
        ...     'pointset': pointset,
        ...     'pointset voxels': resample_as_voxels(pointset),
        ... }
        >>> pv.plot_compare(datasets, shape=(3, 2), scalars='height')

        The solid is filled throughout, and the surface fills only the shell its cells
        occupy. The point cloud keeps the solid's interior points, so it reaches the
        interior too, but only within ``radius`` of each point, which leaves gaps where
        the points are sparse.

        Resample every block of a :class:`~pyvista.MultiBlock` onto one grid.

        >>> blocks = pv.MultiBlock([pv.Sphere(), pv.Sphere(center=(1.5, 0, 0))])
        >>> for block in blocks:
        ...     block['height'] = block.points[:, 2]
        >>> blocks.resample_to_image(target_n_points=20_000).dimensions
        (50, 20, 20)

        """
        _validate_reference_volume_options(
            reference_volume=reference_volume,
            dimensions=dimensions,
            spacing=spacing,
            target_n_points=target_n_points,
            max_n_points=max_n_points,
            rounding_func=rounding_func,
            cell_length_percentile=cell_length_percentile,
            cell_length_sample_size=cell_length_sample_size,
        )
        # The filters below read a single dataset, not a composite
        source = self.combine() if isinstance(self, pv.MultiBlock) else self
        volume = _make_reference_volume(
            source,
            reference_volume=reference_volume,
            dimensions=dimensions,
            spacing=spacing,
            target_n_points=target_n_points,
            max_n_points=max_n_points,
            rounding_func=rounding_func,
            cell_length_percentile=cell_length_percentile,
            cell_length_sample_size=cell_length_sample_size,
        )
        chosen = method
        if chosen is None:
            chosen = 'sample' if source.max_cell_dimensionality == 3 else 'interpolate'
        else:
            _validation.check_contains(
                ['sample', 'interpolate'], must_contain=chosen, name='method'
            )
        chosen_for = '' if method is not None else ', chosen for this input'
        unused = (
            {'radius': radius, 'sharpness': sharpness}
            if chosen == 'sample'
            else {'tolerance': tolerance, 'categorical': categorical}
        )
        for name, value in unused.items():
            if value is not None:
                wanted = 'interpolate' if chosen == 'sample' else 'sample'
                msg = (
                    f'`{name}` requires `method={wanted!r}`, but `method={chosen!r}`{chosen_for}.'
                )
                raise TypeError(msg)

        if chosen == 'sample':
            sampled = volume.sample(
                source,
                tolerance=tolerance,
                categorical=False if categorical is None else categorical,
                mark_blank=mark_blank,
                progress_bar=progress_bar,
            )
            if null_value is not None:
                _fill_null_values(sampled, null_value)
            return sampled
        if dropped := [n for n in source.cell_data if not n.startswith('vtk')]:
            msg = (
                f'Cell data {dropped} is dropped by `method={chosen!r}`'
                f'{chosen_for}, which reads point data only. '
                'Call `cell_data_to_point_data` on the input to keep it.'
            )
            warn_external(msg)
        if radius is None:
            # A cell's points must reach every voxel the cell crosses
            sample_size = 100_000 if cell_length_sample_size is None else cell_length_sample_size
            radius = max(
                float(np.linalg.norm(volume.spacing)) / 2,
                _cell_length_percentile(source, 0.95, sample_size),
            )
        interpolated = volume.interpolate(
            source,
            radius=radius,
            sharpness=2.0 if sharpness is None else sharpness,
            strategy='mask_points',
            null_value=0.0 if null_value is None else null_value,
            progress_bar=progress_bar,
        )
        return _blank_invalid_points(interpolated) if mark_blank else interpolated


def _convex_hull_scipy(points: NDArray[np.floating], dimensionality: Literal[1, 2, 3]) -> PolyData:
    """Compute a convex hull surface from points using scipy's Qhull-based ConvexHull.

    Fallback for ``vtk<9.7``, which lacks :vtk:`vtkConvexHull`.
    """
    try:
        from scipy.spatial import ConvexHull  # noqa: PLC0415
        from scipy.spatial import QhullError  # noqa: PLC0415
    except ImportError:
        msg = (
            "The 'scipy' package must be installed to compute the convex hull with "
            f'vtk<9.7 (found vtk {".".join(map(str, pv.vtk_version_info))}).'
        )
        raise ImportError(msg)

    if dimensionality == 1:
        msg = (
            'Only dimensionality=2 or dimensionality=3 convex hulls are supported with '
            f'vtk<9.7 (found vtk {".".join(map(str, pv.vtk_version_info))}). '
            'Upgrade to vtk>=9.7 to use `dimensionality=1`.'
        )
        raise VTKVersionError(msg)

    # Project onto the best-fit plane for a 2D hull; use the points as-is for a 3D hull.
    proj = pv.PointSet(points).align_xyz().points[:, :2] if dimensionality == 2 else points
    try:
        hull = ConvexHull(proj)
    except QhullError as e:
        msg = (
            f'Failed to compute a {dimensionality}D convex hull from the input points. The '
            f'points may be degenerate (e.g. collinear or coplanar) for dimensionality='
            f'{dimensionality}.'
        )
        raise ValueError(msg) from e

    # `vertices` are the hull's boundary points; output only those points (matching
    # vtkConvexHull's compact output), remapped to the range [0, n_hull_points).
    vertex_ids = hull.vertices
    hull_points = points[vertex_ids]
    if dimensionality == 2:
        # `vertices` is already an ordered boundary loop for a 2D hull: one polygon face.
        faces = np.arange(len(vertex_ids)).reshape(1, -1)
    else:
        remap = np.full(points.shape[0], -1, dtype=int)
        remap[vertex_ids] = np.arange(len(vertex_ids))
        faces = remap[hull.simplices]
    return pv.PolyData.from_regular_faces(hull_points, faces)


def _distinct_cell_types(mesh: DataSet) -> set[CellType]:
    """Return the mesh's distinct cell types without reading the points of its cells.

    :attr:`~pyvista.DataSet.distinct_cell_types` builds every cell, so a cell referencing a
    point id which does not exist makes VTK read out of bounds.
    """
    if not isinstance(mesh, (pv.PolyData, pv.UnstructuredGrid, pv.ExplicitStructuredGrid)):
        # Connectivity is implicit and cannot reference an invalid point id
        return mesh.distinct_cell_types
    grid = mesh if isinstance(mesh, pv.UnstructuredGrid) else mesh.cast_to_unstructured_grid()
    cell_types = {CellType(cell_type) for cell_type in np.unique(grid.celltypes)}
    if mesh._has_hidden_cells:
        cell_types.add(CellType.EMPTY_CELL)
    return cell_types


def _cells_with_non_finite_points(grid: UnstructuredGrid) -> NDArray[np.bool_]:
    """Return a mask of the cells of a grid that reference a non-finite point."""
    non_finite = ~np.isfinite(grid.points).all(axis=1)
    if not non_finite.any():
        return np.zeros(grid.n_cells, dtype=bool)
    # Count each cell's non-finite points from the cumulative count along its connectivity
    count = np.concatenate([[0], np.cumsum(non_finite[grid.cell_connectivity])])
    offsets = grid.cell_offsets
    return count[offsets[1:]] > count[offsets[:-1]]


def _grid_coincident_cells(grid: Grid, tolerance: float) -> NDArray[np.bool_]:
    """Return a mask of the cells of a grid with two points within ``tolerance``.

    This uses the grid geometry rather than building every cell. Cells with non-finite points,
    which are reported separately, may differ from the per-cell check of other datasets.
    """
    if grid.n_cells == 0:
        return np.zeros(0, dtype=bool)
    if isinstance(grid, pv.ImageData):
        # Every cell has the shape of the first. Its corners are index offsets of 0 or 1 along
        # each axis with more than one point. The direction matrix may skew the cell, so every
        # pair of corners is compared, not only the edges.
        steps = [(0, 1) if dim > 1 else (0,) for dim in grid.dimensions]
        ijk = np.array(list(itertools.product(*steps)), dtype=float)
        matrix = grid.index_to_physical_matrix
        with np.errstate(invalid='ignore', over='ignore'):
            points = ijk @ matrix[:3, :3].T + matrix[:3, 3]
            dist = np.linalg.norm(points[:, np.newaxis] - points[np.newaxis], axis=-1)
        coincident = np.any(dist[np.triu_indices(len(points), k=1)] <= tolerance)
        return np.full(grid.n_cells, coincident)

    # A cell is an axis-aligned box, and its closest pair of corners are the ends of an edge
    with np.errstate(invalid='ignore', over='ignore'):
        x, y, z = (
            np.abs(np.diff(coords)) <= tolerance if coords.size > 1 else np.zeros(1, dtype=bool)
            for coords in (grid.x, grid.y, grid.z)
        )
    # Broadcast to (nz, ny, nx), which ravels to cell ids with x varying fastest
    return (x | y[:, np.newaxis] | z[:, np.newaxis, np.newaxis]).ravel()


def _has_invalid_point_references(dataset: DataSet | MultiBlock[Any]) -> bool:
    """Return ``True`` if any cell of a mesh or of its blocks references a missing point id."""
    blocks = (
        dataset.recursive_iterator(skip_none=True)
        if isinstance(dataset, pv.MultiBlock)
        else [dataset]
    )
    for mesh in blocks:
        if isinstance(mesh, pv.PolyData):
            arrays = [
                mesh.vert_connectivity,
                mesh.line_connectivity,
                mesh.face_connectivity,
                mesh.strip_connectivity,
            ]
        elif isinstance(mesh, pv.UnstructuredGrid):
            arrays = [mesh.cell_connectivity]
        elif isinstance(mesh, pv.ExplicitStructuredGrid):
            arrays = [_vtk.vtk_to_numpy(mesh.GetCells().GetConnectivityArray())]
        else:
            # Connectivity is implicit and cannot reference an invalid point id
            continue
        n_points = mesh.n_points
        if any(np.any((ids < 0) | (ids >= n_points)) for ids in arrays):
            return True
    return False


def _get_cell_quality_measures() -> dict[str, str]:
    """Return snake case quality measure keys and vtkCellQuality attribute setter names."""
    # Get possible quality measures dynamically
    str_start = 'SetQualityMeasureTo'
    measures = {}
    for attr in dir(_vtk.vtkCellQuality):
        if attr.startswith(str_start):
            # Get the part after 'SetQualityMeasureTo'
            measure_name = attr[len(str_start) :]
            # Convert to snake case
            # Add underscore before uppercase letters, except the first one
            measure_name = re.sub(r'([a-z])([A-Z])', r'\1_\2', measure_name).lower()
            measures[measure_name] = attr
    return measures


_VALID_POINT_MASK = 'vtkValidPointMask'
_GHOST_ARRAY = 'vtkGhostType'
_VERDICT_DBL_MAX = 1.0e30


def _slice_image_along_axis(
    image: ImageData, *, axis: int, coordinate: float, sign: float
) -> PolyData | None:
    """Slice an image by an axis-aligned plane without the generic cutter.

    A point is on the kept side of the plane when ``sign * (x - coordinate)`` is not
    negative, as in :vtk:`vtkCutter`, so a plane on grid plane ``k`` takes its values
    from that plane. Returns ``None`` when the plane misses the image.
    """
    dims = np.array(image.dimensions)
    spacing = np.array(image.spacing)
    origin = np.array(image.origin)
    offset = np.array(image.offset)
    grids = [origin[ax] + (offset[ax] + np.arange(dims[ax])) * spacing[ax] for ax in range(3)]
    side = sign * (grids[axis] - coordinate) >= 0
    crossing = np.flatnonzero(side[:-1] != side[1:])

    if crossing.size == 0:
        return None

    # The cutter interpolates an edge with t = (0 - s0) / (s1 - s0)
    k0 = int(crossing[0])
    s0 = sign * (grids[axis][k0] - coordinate)
    s1 = sign * (grids[axis][k0 + 1] - coordinate)
    t = (0.0 - s0) / (s1 - s0)
    grids[axis] = np.array([grids[axis][k0] + t * (grids[axis][k0 + 1] - grids[axis][k0])])
    points = np.column_stack(
        [coords.ravel(order='F') for coords in np.meshgrid(*grids, indexing='ij')]
    )
    n_i, n_j = (dims[ax] for ax in range(3) if ax != axis)
    ii, jj = np.meshgrid(np.arange(n_i - 1), np.arange(n_j - 1), indexing='ij')
    first = (ii + jj * n_i).ravel(order='F')
    faces = np.column_stack([first, first + 1, first + 1 + n_i, first + n_i])
    output = pv.PolyData.from_regular_faces(points, faces)

    def slab(array: NDArray[_GenericT], k: int) -> NDArray[_GenericT]:
        # The plane of values at index k along the axis, ordered like the points
        grid_shape = tuple(dims[::-1]) if len(array) == image.n_points else tuple(dims[::-1] - 1)
        index: list[Any] = [slice(None)] * 3
        index[2 - axis] = k
        return array.reshape(grid_shape + array.shape[1:])[tuple(index)].reshape(
            -1, *array.shape[1:]
        )

    for name in image.point_data.keys():
        array = np.asarray(image.point_data[name])
        lower, upper = slab(array, k0).astype(float), slab(array, k0 + 1).astype(float)
        output.point_data[name] = (lower * (1.0 - t) + upper * t).astype(array.dtype)
    for name in image.cell_data.keys():
        output.cell_data[name] = slab(np.asarray(image.cell_data[name]), k0)

    output.copy_meta_from(image, deep=True)
    output.field_data.update(image.field_data)
    output.set_active_scalars(image.active_scalars_name)
    _copy_active_attributes(image, output)
    return output


def _deprecate_obb_tree_locator() -> None:
    """Warn or raise for a :vtk:`vtkOBBTree` sampling locator."""
    # deprecated 0.50.0, convert to error in 0.53.0, remove 0.54.0
    if _is_deprecation_due((0, 53)):  # pragma: no cover
        msg = 'Convert this deprecation warning into an error.'
        raise RuntimeError(msg)
    if version_info >= (0, 54):  # pragma: no cover
        msg = "Remove 'obb_tree' from the sample locator map."
        raise RuntimeError(msg)

    msg = (
        "The 'obb_tree' locator is deprecated. `vtkOBBTree` does not implement `FindCell`, "
        "so it never accelerated sampling. Use 'static_cell', 'cell' or 'cell_tree' instead."
    )
    if pv.vtk_version_info >= (9, 7):
        msg += ' It crashes the interpreter with VTK 9.7 and newer.'
        raise ValueError(msg)
    warn_external(msg, PyVistaDeprecationWarning)


def _categorical_blocks(target: DataSet | MultiBlock[Any] | PartitionedDataSet) -> list[DataSet]:
    """Return the datasets a categorical sample of ``target`` probes, finest first."""
    if isinstance(target, pv.PartitionedDataSet):
        target = pv.MultiBlock(list(target))
    if isinstance(target, pv.MultiBlock):
        items = target.recursive_iterator('items', skip_none=True, skip_empty=True)
        # vtkCompositeDataProbeFilter traverses in reverse so the finest block wins
        named = [(f"block '{name}'", block) for name, block in items][::-1]
    else:
        named = [('target', target)]
    return [_activate_categorical_scalars(block, label) for label, block in named]


def _activate_categorical_scalars(target: DataSet, label: str) -> DataSet:
    """Return ``target`` with the point scalars a categorical sample interpolates made active."""
    scalars = target.point_data.active_scalars
    if scalars is not None:
        if scalars.ndim > 1:
            msg = (
                f'Categorical sampling requires single-component active point scalars, but the '
                f"{label}'s active point scalars '{target.point_data.active_scalars_name}' have "
                f'{scalars.shape[1]} components.'
            )
            raise ValueError(msg)
        return target

    attributes = target.point_data.VTKObject
    candidates = [
        name
        for name in target.point_data
        # GetArray is None for arrays which hold no numeric values, such as string arrays
        if (array := attributes.GetArray(name)) is not None and array.GetNumberOfComponents() == 1
    ]
    if not candidates:
        msg = (
            f'Categorical sampling requires single-component point scalars on the {label}, '
            f'which has none. Its point data arrays are {target.point_data.keys()}.'
        )
        raise MissingDataError(msg)
    if len(candidates) > 1:
        msg = (
            f'Categorical sampling requires active point scalars on the {label}, which has '
            f'none. Make one of {candidates} active with '
            "`target.set_active_scalars(name, preference='point')`."
        )
        raise AmbiguousDataError(msg)
    target = target.copy(deep=False)
    target.set_active_scalars(candidates[0], preference='point')
    return target


def _sample_composite_categorical(
    mesh: DataSet, blocks: list[DataSet], *, options: dict[str, Any]
) -> DataSet:
    """Sample each block of a composite target and keep the first block to hit each point."""
    result = mesh.sample(blocks[0], categorical=True, **options)
    for block in blocks[1:]:
        probed = mesh.sample(block, categorical=True, **options)
        fill = (result[_VALID_POINT_MASK] == 0) & (probed[_VALID_POINT_MASK] == 1)
        for name in list(result.point_data.keys()):
            array = result.point_data[name]
            other = probed.point_data.get(name)
            # vtkCompositeDataProbeFilter keeps an array only where every block agrees on it
            if other is None or other.shape != array.shape or other.dtype != array.dtype:
                del result.point_data[name]
            elif fill.any():
                array[fill] = other[fill]
    if len(blocks) > 1 and options['mark_blank']:
        _blank_invalid_points_and_cells(result)
    return result


def _blank_invalid_points_and_cells(result: DataSet) -> None:
    """Mark the points which were never sampled, and every cell using one, as hidden."""
    invalid = result[_VALID_POINT_MASK] == 0
    if _GHOST_ARRAY in result.point_data:
        hidden_point = np.uint8(_vtk.vtkDataSetAttributes.HIDDENPOINT)
        point_ghosts = result.point_data[_GHOST_ARRAY]
        point_ghosts[invalid] |= hidden_point
        point_ghosts[~invalid] &= np.invert(hidden_point)

    if _GHOST_ARRAY in result.cell_data:
        # Averaging a 0/1 indicator marks every cell with at least one invalid point
        indicator = result.copy(deep=False)
        indicator.clear_data()
        indicator.point_data['invalid'] = invalid.astype(float)
        per_cell = indicator.point_data_to_cell_data().cell_data['invalid'] > 0

        hidden_cell = np.uint8(_vtk.vtkDataSetAttributes.HIDDENCELL)
        cell_ghosts = result.cell_data[_GHOST_ARRAY]
        cell_ghosts[per_cell] |= hidden_cell
        cell_ghosts[~per_cell] &= np.invert(hidden_cell)


def _copy_active_attributes(source: DataSet, target: DataSet) -> None:
    """Mark the same point and cell arrays active on ``target`` as on ``source``."""
    for attributes_in, attributes_out in (
        (source.point_data, target.point_data),
        (source.cell_data, target.cell_data),
    ):
        # Adding arrays makes the first one the scalars, so having none active is copied too
        scalars = attributes_in.active_scalars_name
        if scalars is None or scalars in attributes_out:
            attributes_out.active_scalars_name = scalars
        for attr in (
            'active_vectors_name',
            'active_normals_name',
            'active_texture_coordinates_name',
        ):
            name = getattr(attributes_in, attr)
            if name is not None and name in attributes_out:
                setattr(attributes_out, attr, name)
        tensors = attributes_in.GetTensors()
        if tensors is not None and tensors.GetName() in attributes_out:
            attributes_out.SetActiveTensors(tensors.GetName())


def _exclude_string_arrays(
    dataset: _DataSetType, association: PointLiteral | CellLiteral
) -> _DataSetType | None:
    """Return a shallow copy without any string arrays, or ``None`` if there are none."""
    field = _vtk.vtkDataObject.POINT if association == 'point' else _vtk.vtkDataObject.CELL
    attributes = dataset.GetAttributes(field)
    # GetArray is None for arrays which are not numeric, such as string arrays
    indices = [
        index
        for index in range(attributes.GetNumberOfArrays())
        if attributes.GetArray(index) is None
    ]
    if not indices:
        return None
    names = [attributes.GetAbstractArray(index).GetName() for index in indices]
    other = 'cell' if association == 'point' else 'point'
    warn_external(
        f'String arrays cannot be converted and are excluded from the '
        f'{association}-to-{other} data conversion: {names}.'
    )
    filtered = dataset.copy(deep=False)
    filtered_attributes = filtered.GetAttributes(field)
    for index in reversed(indices):
        filtered_attributes.RemoveArray(index)
    return filtered


def _box_planes(
    bounds: NDArray[np.floating],
) -> list[tuple[NDArray[np.floating], NDArray[np.floating]]]:
    """Return the six ``(outward normal, origin)`` planes of a box clip specification."""
    if len(bounds) == 12:
        return [(bounds[i], bounds[i + 1]) for i in range(0, 12, 2)]
    planes: list[tuple[NDArray[np.floating], NDArray[np.floating]]] = []
    for axis in range(3):
        for sign, bound in ((-1.0, bounds[2 * axis]), (1.0, bounds[2 * axis + 1])):
            normal = np.zeros(3)
            normal[axis] = sign
            origin = np.zeros(3)
            origin[axis] = bound
            planes.append((normal, origin))
    return planes


def _clipper_keeps_input_points(mesh: DataSet | MultiBlock[Any] | None) -> bool:
    """Return whether a dataset is clipped by the clipper which retains the input's points."""
    # vtkTableBasedClipDataSet does not support triangle strips and duplicates the points
    # of a mesh that mixes them with other cells
    return isinstance(mesh, pv.PolyData) and bool(mesh.n_strips)


def _clipper(
    mesh: DataSet | MultiBlock[Any],
) -> _vtk.vtkClipPolyData | _vtk.vtkTableBasedClipDataSet:
    """Return the clipper that keeps the points a mesh holds apart."""
    if _clipper_keeps_input_points(mesh):
        return _vtk.vtkClipPolyData()
    return _vtk.vtkTableBasedClipDataSet()


def _validate_reference_volume_options(
    *,
    reference_volume: ImageData | None,
    dimensions: VectorLikeInt | None,
    spacing: float | VectorLikeFloat | None,
    rounding_func: Callable[[VectorLikeFloat], VectorLikeInt] | None,
    target_n_points: int | None,
    max_n_points: int | None,
    cell_length_percentile: float | None,
    cell_length_sample_size: int | None,
) -> None:
    """Raise if the geometry options of a filter which builds a voxel grid conflict."""
    if max_n_points is not None:
        max_n_points = _validation.validate_number(
            max_n_points, must_be_in_range=[1, np.inf], must_be_integer=True, name='max n points'
        )
        if target_n_points is not None and target_n_points > max_n_points:
            msg = (
                f'Target n points ({target_n_points}) cannot exceed max n points ({max_n_points}).'
            )
            raise ValueError(msg)

    if reference_volume is not None:
        if (
            dimensions is not None
            or spacing is not None
            or target_n_points is not None
            or rounding_func is not None
            or cell_length_percentile is not None
            or cell_length_sample_size is not None
        ):
            msg = (
                'Cannot specify a reference volume with other geometry parameters. '
                '`reference_volume` must define the geometry exclusively.'
            )
            raise TypeError(msg)
        _validation.check_instance(reference_volume, pv.ImageData, name='reference volume')
        return

    if spacing is not None and dimensions is not None:
        msg = 'Spacing and dimensions cannot both be set. Set one or the other.'
        raise TypeError(msg)

    if spacing is not None and (
        cell_length_percentile is not None or cell_length_sample_size is not None
    ):
        msg = 'Spacing and cell length options cannot both be set. Set one or the other.'
        raise TypeError(msg)

    if target_n_points is not None and (
        dimensions is not None
        or spacing is not None
        or cell_length_percentile is not None
        or cell_length_sample_size is not None
    ):
        msg = (
            'Target n points cannot be set with dimensions, spacing or cell length options. '
            'Set one or the other.'
        )
        raise TypeError(msg)

    if dimensions is not None and rounding_func is not None:
        msg = 'Rounding func cannot be set when dimensions is specified. Set one or the other.'
        raise TypeError(msg)


def _validate_spacing(spacing: float | VectorLikeFloat) -> NDArray[np.float64]:
    """Return a positive, finite spacing broadcast to three axes."""
    return _validation.validate_array3(
        spacing,
        broadcast=True,
        must_be_finite=True,
        must_be_in_range=[0, np.inf],
        strict_lower_bound=True,
        dtype_out=float,
        name='spacing',
    )


def _round_dimensions(
    dimensions: NDArray[np.floating],
    rounding_func: Callable[[VectorLikeFloat], VectorLikeInt] | None,
) -> NDArray[np.int64]:
    """Round fractional dimensions to integers, with ``numpy.round`` by default."""
    rounding_func = np.round if rounding_func is None else rounding_func
    return _validation.validate_array3(
        rounding_func(dimensions),
        must_be_integer=True,
        dtype_out=int,
        name='rounding_func output',
    )


def _spacing_for_n_points(
    size: NDArray[np.floating],
    target_n_points: int,
    name: str = 'target n points',
    *,
    point_offset: int = 0,
) -> float:
    """Return the isotropic spacing whose grid holds about ``target_n_points`` points."""
    target = _validation.validate_number(
        target_n_points, must_be_in_range=[1, np.inf], must_be_integer=True, name=name
    )
    extents = np.asarray(size, dtype=float)
    live = extents > 0
    if not live.any():
        msg = (
            'Spacing cannot be estimated for an input with no extent. Set `spacing` or '
            '`dimensions` instead of `target_n_points`.'
        )
        raise ValueError(msg)
    if point_offset == 0:
        # Flat axes hold a single point, so the budget is spread over the others
        return float((extents[live].prod() / target) ** (1.0 / live.sum()))
    # Past the flat axes, the point count is a polynomial in the inverse spacing
    budget = target / (1 + point_offset) ** int((~live).sum())
    if budget <= 1:
        return float(extents[live].max())
    polynomial = np.prod(extents[live]) * np.poly(-1 / extents[live])
    polynomial[-1] -= budget
    roots = np.roots(polynomial)
    inverse_spacing = roots[np.isreal(roots) & (roots.real > 0)].real.max()
    return float(1 / inverse_spacing)


def _count_points(dimensions: VectorLikeInt, point_offset: int) -> int:
    """Return the points of a grid, with a Python product which cannot overflow."""
    return math.prod(int(d) + point_offset for d in dimensions)


def _dimensions_within(
    size: NDArray[np.floating], max_n_points: int, point_offset: int
) -> NDArray[np.int_]:
    """Return the finest grid dimensions holding no more than ``max_n_points`` points."""
    spacing = _spacing_for_n_points(
        size, max_n_points, name='max n points', point_offset=point_offset
    )
    live = size > 0
    dimensions = np.ones(3, dtype=int)
    dimensions[live] = np.maximum(np.round(size[live] / spacing), 1).astype(int)
    while _count_points(dimensions, point_offset) > max_n_points and (dimensions > 1).any():
        dimensions[dimensions.argmax()] -= 1
    if (n_points := _count_points(dimensions, point_offset)) > max_n_points:
        msg = (
            f'`max_n_points={max_n_points}` is below the {n_points} points of a grid with '
            'one cell along each axis.'
        )
        raise ValueError(msg)
    return dimensions


def _make_reference_volume(
    mesh: DataSet,
    *,
    reference_volume: ImageData | None,
    dimensions: VectorLikeInt | None,
    spacing: float | VectorLikeFloat | None,
    target_n_points: int | None,
    max_n_points: int | None,
    rounding_func: Callable[[VectorLikeFloat], VectorLikeInt] | None,
    cell_length_percentile: float | None,
    cell_length_sample_size: int | None,
    point_offset: int = 0,
) -> ImageData:
    """Create an empty image whose voxels fit the bounds of a mesh."""
    if max_n_points is not None:
        max_n_points = _validation.validate_number(
            max_n_points,
            must_be_in_range=[1, np.inf],
            must_be_integer=True,
            dtype_out=int,
            name='max n points',
        )
    # The geometry is the caller's own only if they set one of these
    requested = (
        reference_volume is not None
        or dimensions is not None
        or spacing is not None
        or cell_length_percentile is not None
        or cell_length_sample_size is not None
    )
    if reference_volume is not None:
        volume = pv.ImageData()
        volume.extent = reference_volume.extent
        volume.spacing = reference_volume.spacing
        volume.origin = reference_volume.origin
        volume.direction_matrix = reference_volume.direction_matrix
        n_points = _count_points(np.array(volume.dimensions), point_offset)
        _check_n_points(n_points, max_n_points, requested=True)
        return volume

    size = np.array(mesh.bounds_size)
    initial_spacing = None

    if dimensions is None:
        if target_n_points is not None:
            spacing = _spacing_for_n_points(size, target_n_points, point_offset=point_offset)
        if spacing is None:
            if mesh.n_cells == 0:
                msg = (
                    'Spacing cannot be estimated from the input cells. '
                    'Set `dimensions` or `spacing` explicitly.'
                )
                raise ValueError(msg)
            # Estimate spacing from cell length percentile
            cell_length_percentile = (
                0.1 if cell_length_percentile is None else cell_length_percentile
            )
            cell_length_sample_size = (
                100_000 if cell_length_sample_size is None else cell_length_sample_size
            )
            spacing = _cell_length_percentile(
                mesh, cell_length_percentile, cell_length_sample_size
            )
            if spacing == 0:
                msg = (
                    'The sampled cells have no edges with nonzero length, so the '
                    'spacing cannot be estimated. Set `spacing` or `dimensions` explicitly.'
                )
                raise ValueError(msg)
        # Get initial spacing (will be adjusted later)
        initial_spacing = _validate_spacing(spacing)
        initial_dimensions = size / initial_spacing
        # Make sure we don't round dimensions to zero, make it one instead
        initial_dimensions[initial_dimensions < 1] = 1
        dimensions = _round_dimensions(initial_dimensions, rounding_func)

    n_points = _count_points(dimensions, point_offset)
    if max_n_points is not None and n_points > max_n_points:
        _check_n_points(n_points, max_n_points, requested=requested)
        dimensions = _dimensions_within(size, max_n_points, point_offset)

    volume = pv.ImageData()
    volume.dimensions = dimensions
    dimensions_ = np.array(volume.dimensions)
    flat = size == 0
    final_spacing = np.divide(size, dimensions_, out=np.ones(3), where=~flat)
    if flat.any():
        # A flat axis takes the requested spacing, else the finest of the other axes
        others = final_spacing[~flat]
        final_spacing[flat] = (
            initial_spacing[flat]
            if initial_spacing is not None
            else (others.min() if others.size else 1.0)
        )
    volume.spacing = final_spacing
    # Voxels are points, so inset them by 1/2 spacing to fit the cells to the bounds
    inset = np.where(flat, (1 - dimensions_) * final_spacing / 2, final_spacing / 2)
    volume.origin = np.array(mesh.bounds[::2]) + inset
    return volume


def _check_n_points(n_points: int, max_n_points: int | None, *, requested: bool) -> None:
    """Raise if a caller-specified geometry holds more points than allowed."""
    if requested and max_n_points is not None and n_points > max_n_points:
        msg = (
            f'The specified geometry has {n_points} points, which exceeds '
            f'`max_n_points={max_n_points}`. Raise the limit or specify a coarser geometry.'
        )
        raise ValueError(msg)


def _fill_null_values(image: ImageData, null_value: float) -> None:
    """Give every array one value at the points the valid-point mask marks as empty."""
    invalid = image.point_data[_VALID_POINT_MASK] == 0
    for name, array in image.point_data.items():
        if name not in (_VALID_POINT_MASK, _GHOST_ARRAY):
            _check_null_value_fits(null_value, name, array.dtype)
            array[invalid] = null_value


def _check_null_value_fits(null_value: float, name: str, dtype: np.dtype[Any]) -> None:
    """Reject a null value which an integer array cannot hold."""
    if not np.issubdtype(dtype, np.integer):
        return
    info = np.iinfo(dtype)
    if (
        np.isnan(null_value)
        or not info.min <= null_value <= info.max
        or null_value != int(null_value)
    ):
        msg = (
            f'`null_value={null_value}` cannot be stored in array {name!r}, whose '
            f'`{dtype}` data type holds integers from {info.min} to {info.max}.'
        )
        raise ValueError(msg)


def _blank_invalid_points(image: ImageData) -> ImageData:
    """Hide the points which the valid-point mask marks as empty."""
    invalid = image.point_data['vtkValidPointMask'] == 0
    ghosts = np.where(invalid, _vtk.vtkDataSetAttributes.HIDDENPOINT, 0).astype(np.uint8)
    image.point_data.set_array(ghosts, _vtk.vtkDataSetAttributes.GhostArrayName())
    return image


@overload
def _clip_input(mesh: _MultiBlockType) -> _MultiBlockType: ...
@overload
def _clip_input(mesh: DataSet) -> DataSet: ...
@overload
def _clip_input(mesh: DataSet | MultiBlock[Any]) -> DataSet | MultiBlock[Any]: ...
def _clip_input(mesh: DataSet | MultiBlock[Any]) -> DataSet | MultiBlock[Any]:
    """Return the mesh as a class the table-based clipper clips without tetrahedralizing."""
    if isinstance(mesh, pv.ExplicitStructuredGrid) and pv.vtk_version_info < (9, 5):
        grid = mesh.cast_to_unstructured_grid()
        for name in set(grid.cell_data.keys()) - set(mesh.cell_data.keys()):
            grid.cell_data.remove(name)
        return grid
    return mesh


def _keep_array_structure(
    output: _DataSetOrMultiBlockType, source: DataSet | MultiBlock[Any]
) -> _DataSetOrMultiBlockType:
    """Give an empty clip the array names of its input, which VTK drops."""
    if isinstance(output, pv.MultiBlock):
        for (ids, _, block), original in zip(
            output.recursive_iterator('all', skip_none=True),
            source.recursive_iterator(skip_none=True),
            strict=True,
        ):
            output.replace(ids, _keep_array_structure(block, original))
        return output
    if not output.n_points:
        output.GetPointData().CopyStructure(source.GetPointData())
        output.GetCellData().CopyStructure(source.GetCellData())
    return output


def _weld_points(mesh: DataSet) -> DataSet:
    """Merge points that share a position exactly, leaving the cells alone."""
    if not mesh.n_cells:
        return mesh
    alg = _vtk.vtkStaticCleanUnstructuredGrid()
    alg.SetInputData(
        mesh if isinstance(mesh, pv.UnstructuredGrid) else mesh.cast_to_unstructured_grid()
    )
    alg.ToleranceIsAbsoluteOn()
    alg.SetAbsoluteTolerance(0.0)
    alg.RemoveUnusedPointsOn()
    alg.Update()
    return _get_output(alg, output_type=pv.UnstructuredGrid)


def _clip_by_box_planes(
    dataset: DataSet,
    planes: Sequence[tuple[VectorLikeFloat, VectorLikeFloat]],
    *,
    invert: bool,
    progress_bar: bool,
) -> DataSet:
    """Clip by each plane in turn, keeping the inside or appending the outside pieces."""
    # Each plane keeps the box side of the mesh; with ``invert`` the pieces cut away are
    # collected and appended instead
    # A clip keeps the side its normal points to, boundary included, so clipping from the
    # inside keeps a cell lying flat in a box plane
    inside: DataSet = dataset
    outside = []
    for normal, origin in planes:
        inward = -np.asarray(normal, dtype=float)
        if invert:
            inside, piece = inside.clip(
                normal=inward,
                origin=origin,
                invert=False,
                return_clipped=True,
                progress_bar=progress_bar,
            )
            if piece.n_cells:
                outside.append(piece)
        else:
            inside = inside.clip(
                normal=inward, origin=origin, invert=False, progress_bar=progress_bar
            )
    if not invert:
        return inside
    if not outside:
        # Nothing lay outside the box
        return dataset.extract_cells([], pass_cell_ids=False, pass_point_ids=False)
    # The pieces are merged afterwards if asked, in one pass with everything else
    append = _vtk.vtkAppendFilter()
    append.MergePointsOff()
    for piece in outside:
        append.AddInputData(piece)
    _update_alg(append, progress_bar=progress_bar, message='Clipping a Dataset by a Bounding Box')
    return _get_output(append, output_type=pv.UnstructuredGrid)


# The corners of a pixel in the order of a quad
_QUAD_CORNERS = np.array([0, 1, 3, 2])

# The corners of a voxel in the order of a hexahedron
_HEXAHEDRON_CORNERS = np.array([0, 1, 3, 2, 4, 5, 7, 6])

# The corners of a mirrored voxel, with the two opposite faces of the hexahedron swapped
_MIRRORED_HEXAHEDRON_CORNERS = _HEXAHEDRON_CORNERS[[4, 5, 6, 7, 0, 1, 2, 3]]


# The corners of a quad in the opposite order, which makes it face the other way
_REVERSED_QUAD_CORNERS = np.array([0, 3, 2, 1])


def _is_mirrored_grid(mesh: ImageData | RectilinearGrid) -> bool:
    """Return whether the axes of an image or rectilinear grid are left-handed."""
    if isinstance(mesh, pv.ImageData):
        return bool(np.linalg.det(mesh.direction_matrix) < 0)
    return sum(axis[-1] < axis[0] for axis in (mesh.x, mesh.y, mesh.z)) % 2 == 1


# fmt: off
# ruff: disable[E501]
@overload  # UnstructuredGrid
def _convert_axis_aligned_cells(mesh: _UnstructuredGridType, *, inplace: bool = ...) -> _UnstructuredGridType: ...
@overload  # ImageData, RectilinearGrid in place
def _convert_axis_aligned_cells(mesh: ImageData | RectilinearGrid, *, inplace: Literal[True]) -> NoReturn: ...
@overload  # ImageData, RectilinearGrid
def _convert_axis_aligned_cells(mesh: ImageData | RectilinearGrid, *, inplace: bool = ...) -> UnstructuredGrid: ...
# ruff: enable[E501]
# fmt: on
def _convert_axis_aligned_cells(  # noqa: D417
    mesh: UnstructuredGrid | ImageData | RectilinearGrid,
    *,
    inplace: bool = False,
) -> UnstructuredGrid:
    """Convert voxels to hexahedra and pixels to quads.

    :attr:`~pyvista.CellType.VOXEL` and :attr:`~pyvista.CellType.PIXEL` cells must stay
    aligned with the axes. Their :attr:`~pyvista.CellType.HEXAHEDRON` and
    :attr:`~pyvista.CellType.QUAD` counterparts can take any orientation, for example
    after a rotation.

    This filter is available for :class:`~pyvista.UnstructuredGrid`,
    :class:`~pyvista.ImageData` and :class:`~pyvista.RectilinearGrid` meshes, which are
    the mesh types that can have these cells.

    - An :class:`~pyvista.UnstructuredGrid` keeps its other cells as they are.
    - An :class:`~pyvista.ImageData` or :class:`~pyvista.RectilinearGrid` is cast to
      an :class:`~pyvista.UnstructuredGrid`, and is valid for any
      :attr:`~pyvista.ImageData.direction_matrix`.

    The points, cells, and arrays stay in the same order. Voxels that are mirrored,
    for example by a reflection, are converted to hexahedra with a positive volume.

    .. note::
        Converting an :class:`~pyvista.ImageData` or :class:`~pyvista.RectilinearGrid`
        directly, and converting the output of its
        :meth:`~pyvista.DataSet.cast_to_unstructured_grid`, give the same cells with
        the same points, but a cell may list its points in a different order. Both
        results are valid. Converting a flat image or rectilinear grid directly also
        keeps the side its cells face, which :attr:`~pyvista.CellType.PIXEL` cells
        cannot store.

    .. note::
        Converting an image before extracting cells from it, for example with
        :meth:`~pyvista.DataSetFilters.threshold`, is faster when most of the cells
        are kept, unless its :attr:`~pyvista.ImageData.direction_matrix` mirrors the
        image. Converting afterward is faster when few cells are kept.

    .. versionadded:: 0.50

    Parameters
    ----------
    inplace : bool, default: False
        If ``True`` the mesh is updated in-place, otherwise a copy is returned.
        Only an :class:`~pyvista.UnstructuredGrid` can be updated in-place.

    Returns
    -------
    pyvista.UnstructuredGrid
        Mesh with hexahedra and quads in place of voxels and pixels.

    Raises
    ------
    TypeError
        If ``inplace`` is ``True`` and the mesh is not an
        :class:`~pyvista.UnstructuredGrid`.

    See Also
    --------
    pyvista.Grid.to_hexahedra
    pyvista.Grid.to_quads
    pyvista.DataSet.cast_to_unstructured_grid
    pyvista.UnstructuredGrid.linear_copy

    Examples
    --------
    Convert the voxels of an unstructured grid.

    >>> import pyvista as pv
    >>> grid = pv.ImageData(dimensions=(3, 3, 3)).cast_to_unstructured_grid()
    >>> grid.distinct_cell_types
    {<CellType.VOXEL: 11>}
    >>> converted = grid.convert_axis_aligned_cells()
    >>> converted.distinct_cell_types
    {<CellType.HEXAHEDRON: 12>}

    The hexahedra stay valid after a rotation that would turn the voxels off the
    axes.

    >>> rotated = converted.rotate_z(30)
    >>> rotated.validate_mesh().is_valid
    True

    Convert an :class:`~pyvista.ImageData` that is turned off the axes directly.

    >>> image = pv.ImageData(dimensions=(3, 3, 3)).rotate_z(30)
    >>> grid = image.convert_axis_aligned_cells()
    >>> grid.distinct_cell_types
    {<CellType.HEXAHEDRON: 12>}
    >>> grid.validate_mesh().is_valid
    True

    """
    if isinstance(mesh, pv.UnstructuredGrid):
        output = mesh if inplace else mesh.copy()
    elif inplace:
        msg = (
            f'Cannot use inplace=True for {type(mesh).__name__} input. Only '
            f'UnstructuredGrid inputs can be converted in place.'
        )
        raise TypeError(msg)
    elif not (mirrored := _is_mirrored_grid(mesh)) or mesh.dimensionality < 3:
        # The structured cast keeps the order of a grid that is flat or not mirrored
        output = mesh.cast_to_structured_grid().cast_to_unstructured_grid()
        if mirrored and CellType.QUAD in output.distinct_cell_types:
            # Quads face along the third axis of the grid, which mirroring an axis reverses
            connectivity = output.cell_connectivity.copy()
            _reorder_corners(connectivity, output.cell_offsets[:-1], _REVERSED_QUAD_CORNERS)
            cells = pv.CellArray.from_arrays(output.cell_offsets, connectivity)
            _replace_cells(output, cells, output.celltypes)
        return output
    else:
        # Cast without the warning about cells off the axes, since they are converted below
        output = mesh._cast_to_unstructured_grid()
    if output.distinct_cell_types.isdisjoint(_AXIS_ALIGNED_TYPES):
        return output

    celltypes = output.celltypes
    offsets = output.cell_offsets
    connectivity = output.cell_connectivity.copy()
    converted_types = celltypes.copy()
    pixels = np.flatnonzero(celltypes == CellType.PIXEL)
    voxels = np.flatnonzero(celltypes == CellType.VOXEL)
    converted_types[pixels] = CellType.QUAD
    converted_types[voxels] = CellType.HEXAHEDRON
    _reorder_corners(connectivity, offsets[pixels], _QUAD_CORNERS)

    starts = offsets[voxels]
    if isinstance(mesh, pv.RectilinearGrid):
        # The cast keeps the corner order of a rectilinear grid, which is mirrored here
        mirrored_voxels = np.full(len(starts), fill_value=True)
    else:
        # The voxels of an image all have the same handedness
        checked = starts if isinstance(mesh, pv.UnstructuredGrid) else starts[:1]
        points = np.asarray(output.points)
        origin, i_end, j_end, k_end = (
            points.take(connectivity.take(checked + corner), axis=0) for corner in (0, 1, 2, 4)
        )
        # A voxel is mirrored when the three edges at its first corner are left-handed
        normal = np.cross(i_end - origin, j_end - origin)
        mirrored_voxels = np.einsum('ij,ij->i', normal, k_end - origin) < 0
        if checked is not starts:
            mirrored_voxels = np.full(len(starts), mirrored_voxels.any())
    _reorder_corners(connectivity, starts[~mirrored_voxels], _HEXAHEDRON_CORNERS)
    _reorder_corners(connectivity, starts[mirrored_voxels], _MIRRORED_HEXAHEDRON_CORNERS)

    _replace_cells(output, pv.CellArray.from_arrays(offsets, connectivity), converted_types)
    return output


def _validate_triangulate_inplace(mesh: DataSet) -> UnstructuredGrid:
    """Return the mesh, or raise when a triangulated output cannot be copied back into it."""
    if not isinstance(mesh, pv.UnstructuredGrid):
        msg = (
            f'Cannot use inplace=True for {type(mesh).__name__} input. Only PolyData '
            f'and UnstructuredGrid inputs can be triangulated in place.'
        )
        raise TypeError(msg)
    return mesh


def _validate_clip_inplace(
    mesh: DataSet | MultiBlock[Any],
) -> _OutputDataSet:
    """Return the mesh, or raise when a clipped output cannot be copied back into it."""
    if not isinstance(mesh, (pv.PolyData, pv.PointSet, pv.UnstructuredGrid)):
        msg = (
            f'Cannot use inplace=True for {type(mesh).__name__} input. Only PolyData, '
            f'PointSet and UnstructuredGrid inputs can be clipped in place.'
        )
        raise TypeError(msg)
    return mesh


# fmt: off
# ruff: disable[E501]
@overload  # A composite is clipped block by block, and stays a composite
def _clip_output(output: MultiBlock, source: MultiBlock) -> MultiBlock: ...
@overload  # Any other output takes its source's class, or stays an UnstructuredGrid
def _clip_output(output: DataSet, source: DataSet | MultiBlock) -> _OutputDataSet: ...
@overload  # An output whose class is not known yet
def _clip_output(output: DataSet | MultiBlock, source: DataSet | MultiBlock) -> _OutputDataObject: ...
# ruff: enable[E501]
# fmt: on
def _clip_output(output: DataSet | MultiBlock, source: DataSet | MultiBlock) -> _OutputDataObject:
    """Give a clipped dataset the array structure and dataset type of its input."""
    # A clip keeps a PolyData or PointSet input's type, a composite stays a composite and
    # anything else gives an UnstructuredGrid
    return cast(
        '_OutputDataObject',
        _keep_array_structure(_cast_output_to_match_input_type(output, source), source),
    )


def _remove_unused_points_post_clip(
    clip_output: _DataSetOrMultiBlockType, source: DataSet | MultiBlock[Any]
) -> _DataSetOrMultiBlockType:
    """Drop points a buggy clipper kept from the input, when the clipper is one that does."""
    # vtkClipPolyData is buggy and retains unused points from the input, e.g.:
    # https://github.com/pyvista/pyvista/issues/6511
    # https://github.com/pyvista/pyvista/issues/7738
    blocks = source.recursive_iterator() if isinstance(source, pv.MultiBlock) else [source]
    if not any(_clipper_keeps_input_points(block) for block in blocks):
        return clip_output

    input_bounds = source.bounds

    def maybe_remove_unused_points(mesh: DataSet) -> DataSet:
        # Unused points are correctly removed sometimes, so for performance we only
        # remove points when the clipped bounds match input bounds
        if np.allclose(clip_output.bounds, input_bounds) and hasattr(mesh, 'remove_unused_points'):
            return _keep_array_structure(mesh.remove_unused_points(), mesh)
        return mesh

    return cast(
        '_DataSetOrMultiBlockType',
        clip_output.generic_filter(maybe_remove_unused_points)
        if isinstance(clip_output, pv.MultiBlock)
        else maybe_remove_unused_points(clip_output),
    )


# fmt: off
# ruff: disable[E501]
@overload  # Composites are matched block by block, so both must be composite
def _cast_output_to_match_input_type(output_mesh: MultiBlock[Any], input_mesh: MultiBlock[Any]) -> MultiBlock[Any]: ...
@overload  # A PolyData input is matched by extracting the output's surface
def _cast_output_to_match_input_type(output_mesh: DataSet, input_mesh: PolyData) -> PolyData: ...
@overload  # A PointSet input is matched by keeping only the output's points
def _cast_output_to_match_input_type(output_mesh: DataSet, input_mesh: PointSet) -> PointSet: ...
@overload  # Any other input leaves the output as it is
def _cast_output_to_match_input_type(output_mesh: _DataSetOrMultiBlockType, input_mesh: DataSet | MultiBlock[Any]) -> _DataSetOrMultiBlockType | PolyData | PointSet: ...
# ruff: enable[E501]
# fmt: on
def _cast_output_to_match_input_type(
    output_mesh: DataSet | MultiBlock[Any], input_mesh: DataSet | MultiBlock[Any]
) -> DataSet | MultiBlock[Any]:
    """Cast an output mesh to match the type of the input mesh it was generated from.

    A composite output is matched block by block, so it requires a composite input.
    """

    def cast_output(mesh_out: DataSet, mesh_in: DataSet | MultiBlock) -> DataSet:
        if isinstance(mesh_in, pv.PolyData) and not isinstance(mesh_out, pv.PolyData):
            return mesh_out.extract_surface(algorithm=None, pass_cellid=False, pass_pointid=False)
        elif isinstance(mesh_in, pv.PointSet) and not isinstance(mesh_out, pv.PointSet):
            return mesh_out.cast_to_pointset()
        return mesh_out

    def cast_output_blocks(mesh_out: MultiBlock[Any], mesh_in: MultiBlock[Any]) -> MultiBlock[Any]:
        # Replace all blocks in the output mesh with cast versions that match the input
        for (ids, _, block_out), block_in in zip(
            mesh_out.recursive_iterator('all', skip_none=True),
            mesh_in.recursive_iterator(skip_none=True),
            strict=True,
        ):
            mesh_out.replace(ids, cast_output(block_out, block_in))
        return mesh_out

    if isinstance(output_mesh, pv.MultiBlock):
        if not isinstance(input_mesh, pv.MultiBlock):
            msg = (
                f'Cannot match a composite output to a {type(input_mesh).__name__} input. '
                f'A composite output is matched block by block, so both must be composite.'
            )
            raise TypeError(msg)
        return cast_output_blocks(output_mesh, input_mesh)
    return cast_output(output_mesh, input_mesh)


class _Crinkler:
    """Extract crinkled cells from the output of a clip."""

    CELL_IDS = 'cell_ids'
    INT_DTYPE = np.int64
    ITER_KWARGS: ClassVar = dict(skip_none=True)

    @staticmethod
    def _extract_cells(
        dataset: DataSet, ids: NDArray[np.bool_], active_scalars_info_: Any
    ) -> DataSet:
        """Extract cells by ID and restore the active scalars."""
        output = dataset.extract_cells(ids, pass_cell_ids=False, pass_point_ids=False)
        association, name = active_scalars_info_
        if not dataset.is_empty:
            dataset.set_active_scalars(name, preference=association)
        if not output.is_empty:
            output.set_active_scalars(name, preference=association)
        return output

    @staticmethod
    def _extract_crinkle_cells(  # noqa: PLR0917
        dataset: Any, a_: Any, b_: Any, active_scalars_info: Any
    ) -> Any:
        """Extract crinkled cells from the clip output."""

        def clipped_cell_mask(block_: DataSet, clipped: DataSet) -> NDArray[np.bool_]:
            # Optimization: mark the ids in a boolean array instead of collecting them in
            # Python sets, whose construction dominated the crinkle clip for large meshes
            mask = np.zeros(block_.n_cells, dtype=bool)
            if _Crinkler.CELL_IDS in clipped.cell_data.keys():
                mask[clipped.cell_data[_Crinkler.CELL_IDS]] = True
            return mask

        def extract_cells_from_block(  # noqa: PLR0917
            block_: Any, clipped_a: Any, clipped_b: Any, active_scalars_info_: Any
        ) -> Any:
            # `clipped_b` is None unless `return_clipped` was set
            if _Crinkler.CELL_IDS not in clipped_a.cell_data.keys():
                return clipped_a if clipped_b is None else (clipped_a, clipped_b)
            mask_a = clipped_cell_mask(block_, clipped_a)
            if clipped_b is None:
                return _Crinkler._extract_cells(block_, mask_a, active_scalars_info_)
            mask_b = clipped_cell_mask(block_, clipped_b) & ~mask_a
            return (
                _Crinkler._extract_cells(block_, mask_a, active_scalars_info_),
                _Crinkler._extract_cells(block_, mask_b, active_scalars_info_),
            )

        def extract_cells_from_multiblock(  # noqa: PLR0917
            multi_in: Any, multi_a: Any, multi_b: Any, active_scalars_info_: Any
        ) -> Any:
            # Iterate though input and output multiblocks
            # `multi_b` may be None depending on `return_clipped`
            self_iter = multi_in.recursive_iterator('all', **_Crinkler.ITER_KWARGS)
            a_iter = multi_a.recursive_iterator(**_Crinkler.ITER_KWARGS)
            b_iter = (
                multi_b.recursive_iterator(**_Crinkler.ITER_KWARGS)
                if multi_b is not None
                else itertools.repeat(None)
            )

            for (ids, _, block_self), block_a, block_b, scalars_info in zip(
                self_iter, a_iter, b_iter, active_scalars_info_, strict=False
            ):
                crinkled = extract_cells_from_block(block_self, block_a, block_b, scalars_info)
                # Replace blocks with crinkled ones
                if block_b is None:
                    # Only need to replace one block
                    multi_a.replace(ids, crinkled)
                else:
                    multi_a.replace(ids, crinkled[0])
                    multi_b.replace(ids, crinkled[1])
            return multi_a if multi_b is None else (multi_a, multi_b)

        if isinstance(dataset, pv.MultiBlock):
            return extract_cells_from_multiblock(dataset, a_, b_, active_scalars_info)
        return extract_cells_from_block(dataset, a_, b_, active_scalars_info[0])

    @staticmethod
    def _add_cell_ids(
        dataset: _DataSetOrMultiBlockType,
    ) -> tuple[_DataSetOrMultiBlockType, list[Any]]:
        """Shallow copy the dataset, add cell ID arrays, and record the active scalars."""
        active_scalars_info = []
        # Shallow copies keep the cell ids off the caller's dataset and blocks
        copied: _DataSetOrMultiBlockType
        if isinstance(dataset, pv.MultiBlock):
            composite = dataset.generic_filter(lambda block: block.copy(deep=False))
            blocks: Iterable[DataSet] = composite.recursive_iterator(
                'blocks',
                **_Crinkler.ITER_KWARGS,  # type: ignore[call-overload]
            )
            # generic_filter is typed as returning a bare MultiBlock, not the input's class
            copied = cast('_DataSetOrMultiBlockType', composite)
        else:
            copied = dataset.copy(deep=False)
            blocks = [copied]
        for block in blocks:
            active_scalars_info.append(block.active_scalars_info)
            if not isinstance(block, pv.PointSet):
                block.cell_data[_Crinkler.CELL_IDS] = np.arange(
                    block.n_cells, dtype=_Crinkler.INT_DTYPE
                )
        return copied, active_scalars_info


def _cell_status_docs_insert() -> str:
    """Format CellStatus enum info for inserting into a docstring."""
    # Sort by name, but ensure VALID is the first value.
    statuses = sorted(
        CellStatus,
        key=lambda s: (s is not CellStatus.VALID, s.name),
    )

    return '\n' + '\n'.join(
        f'- :attr:`~pyvista.CellStatus.{status.name}`: {status.__doc__}' for status in statuses
    )


# `cell_validator` has a placeholder in its docstring that we need to replace.
# This is done so we can copy the CellStatus docs into cell_validator. And we
# cannot use f-strings with docstrings, so we insert the docs here.`
placeholder = '{_cell_status_docs_insert()}'
method = DataObjectFilters.cell_validator
if method.__doc__ is not None:
    if placeholder in method.__doc__:
        method.__doc__ = method.__doc__.replace(
            '{_cell_status_docs_insert()}', _cell_status_docs_insert()
        )
    else:
        msg = f'{method.__name__!r} docs are missing the cell status placeholder.'
        raise RuntimeError(msg)
