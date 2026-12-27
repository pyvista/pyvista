"""Attributes common to PolyData and Grid Objects."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
import functools
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import NamedTuple
from typing import Never
from typing import TypeVar
from typing import cast
from typing import overload

import numpy as np
import pyvista_validation as _validation

import pyvista as pv
from pyvista import _vtk
from pyvista._warn_external import warn_external

from ._structured_data import _StructuredDataMixin
from ._typing_core import BoundsTuple
from ._vtk_utilities import _VTKDataSetBase
from .dataobject import DataObject
from .datasetattributes import DataSetAttributes
from .datasetattributes import _active_scalars_name
from .datasetattributes import _active_vectors_name
from .datasetattributes import _array_names
from .errors import PyVistaDeprecationWarning
from .filters import DataSetFilters
from .filters import _get_output
from .filters import _raise_if_pointset
from .filters import _update_alg
from .filters._axis_aligned import _align_voxels_and_pixels
from .filters._axis_aligned import _warn_off_axis_cells
from .filters.data_object import _copy_active_attributes
from .formatting_html import _data_array_section
from .formatting_html import _fmt_memory
from .formatting_html import build_repr_html
from .pyvista_ndarray import pyvista_ndarray
from .utilities.accessor_registry import _resolve_pending_accessor
from .utilities.arrays import CellLiteral
from .utilities.arrays import FieldAssociation
from .utilities.arrays import FieldLiteral
from .utilities.arrays import PointLiteral
from .utilities.arrays import _coerce_pointslike_arg
from .utilities.arrays import _warn_scalar_array
from .utilities.arrays import get_array
from .utilities.arrays import get_array_association
from .utilities.arrays import parse_field_choice
from .utilities.arrays import raise_not_matching
from .utilities.arrays import vtk_id_list_to_array
from .utilities.helpers import is_pyvista_dataset
from .utilities.misc import _BoundsSizeMixin
from .utilities.misc import abstract_class
from .utilities.points import vtk_points

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from collections.abc import Iterator
    from typing import Self

    from numpy.typing import NDArray
    import pandas  # type: ignore[ty:import-not-found]
    import pyarrow  # type: ignore[ty:import-not-found]

    from pyvista import Cell
    from pyvista import CellType
    from pyvista import PointSet
    from pyvista import PolyData
    from pyvista import UnstructuredGrid

    from ._typing_core import MatrixLikeFloat
    from ._typing_core import VectorLikeFloat
    from ._typing_core import _AnyArrayLike
    from ._typing_core import _ArrayLikeOrScalar
    from ._typing_core import _NumericScalar
    from ._typing_core import _VectorSequence

    _Dimensionality = Literal[0, 1, 2, 3]

# vector array names
DEFAULT_VECTOR_KEY = '_vectors'

# array names that are never reported as the active scalars
_ACTIVE_SCALARS_EXCLUDE = frozenset({'__custom_rgba', 'Normals', 'vtkOriginalPointIds', 'TCoords'})


def _copy_association_names(names: Mapping[str, Iterable[str]]) -> defaultdict[str, set[str]]:
    """Return an independent copy of a per-association array name mapping."""
    # Optimization: the values are sets of strings, so this is much cheaper than copy.deepcopy
    return defaultdict(set, {key: set(value) for key, value in names.items()})


class ActiveArrayInfoTuple(NamedTuple):  # numpydoc ignore=PR02
    """Active array info tuple.

    Parameters
    ----------
    association : pyvista.core.utilities.arrays.FieldAssociation
        Association of the array.

    name : str
        The name of the array.

    """

    association: FieldAssociation
    name: str | None

    def copy(self: ActiveArrayInfoTuple) -> ActiveArrayInfoTuple:
        """Return a copy of this object.

        Returns
        -------
        ActiveArrayInfo
            A copy of this object.

        """
        return ActiveArrayInfoTuple(self.association, self.name)


class _ActiveArrayExistsInfoTuple(NamedTuple):
    """Active array info tuple for arrays that exist.

    This named tuple is similar to ActiveArrayInfoTuple except the
    ``name`` attribute cannot be ``None``.
    """

    association: FieldAssociation
    name: str


@abstract_class
class DataSet(_BoundsSizeMixin, DataSetFilters, DataObject, _VTKDataSetBase):  # type: ignore[ty:incompatible-property-override]
    """Methods in common to spatially referenced objects.

    Parameters
    ----------
    *args :
        Any extra ``args`` are passed as option to spatially referenced objects.

    **kwargs :
        Any extra keyword ``args`` are passed as option to spatially referenced objects.

    """

    plot = pv._plot.plot

    def __init__(self: Self, *args, **kwargs) -> None:
        """Initialize the common object."""
        super().__init__(*args, **kwargs)
        self._last_active_scalars_name: str | None = None
        self._active_scalars_info = ActiveArrayInfoTuple(FieldAssociation.POINT, name=None)
        self._active_vectors_info = ActiveArrayInfoTuple(FieldAssociation.POINT, name=None)
        self._active_tensors_info = ActiveArrayInfoTuple(FieldAssociation.POINT, name=None)

        # Used by glyph filter and plotter legend
        self._glyph_geom: Sequence[_vtk.vtkDataSet] | None = None

    def __getattr__(self: Self, item: str) -> Any:
        """Get attribute from base class if not found.

        Before falling through to the VTK base class, check whether
        ``item`` matches a pending ``pyvista.accessors`` entry point.
        A match triggers a one-shot plugin import, after which normal
        attribute resolution finds the newly attached accessor
        descriptor.
        """
        if _resolve_pending_accessor(item):
            return object.__getattribute__(self, item)
        return super().__getattribute__(item)

    @property
    def active_scalars_info(self: Self) -> ActiveArrayInfoTuple:
        """Return the active scalar's association and name.

        Association refers to the data association (for example, point, cell, or
        field) of the active scalars.

        Returns
        -------
        ActiveArrayInfo
            The scalars info in an object with namedtuple semantics,
            with attributes ``association`` and ``name``.

        Notes
        -----
        If the point and cell attributes both have active scalars and neither
        has been chosen at the dataset level, the point scalars are reported.

        Examples
        --------
        Create a mesh, add scalars to the mesh, and return the active
        scalars info. Note how when the scalars are added, they
        automatically become the active scalars.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> mesh['Z Height'] = mesh.points[:, 2]
        >>> mesh.active_scalars_info
        ActiveArrayInfoTuple(association=<FieldAssociation.POINT: 0>, name='Z Height')

        """
        field, name = self._active_scalars_info
        if name in _ACTIVE_SCALARS_EXCLUDE:
            name = self._last_active_scalars_name

        # verify this field is still valid
        # Optimization: read the VTK attributes directly rather than through point_data/cell_data,
        # which construct a DataSetAttributes wrapper on every access
        if name is not None:
            if field is FieldAssociation.CELL:
                if _active_scalars_name(self.GetCellData()) != name:
                    name = None
            elif field is FieldAssociation.POINT:
                if _active_scalars_name(self.GetPointData()) != name:
                    name = None

        if name is None:
            # Search on every read so an array activated later is seen
            for association, attributes in (
                (FieldAssociation.POINT, self.GetPointData()),
                (FieldAssociation.CELL, self.GetCellData()),
            ):
                active_name = _active_scalars_name(attributes)
                if active_name is not None:
                    return ActiveArrayInfoTuple(association, active_name)
            return ActiveArrayInfoTuple(field, None)

        return self._active_scalars_info

    @property
    def active_vectors_info(self: Self) -> ActiveArrayInfoTuple:
        """Return the active vector's association and name.

        Association refers to the data association (for example, point, cell, or
        field) of the active vectors.

        Returns
        -------
        ActiveArrayInfo
            The vectors info in an object with namedtuple semantics,
            with attributes ``association`` and ``name``.

        Notes
        -----
        If the point and cell attributes both have active vectors and neither
        has been chosen at the dataset level, the point vectors are reported.

        Examples
        --------
        Create a mesh, compute the normals inplace, set the active
        vectors to the normals, and show that the active vectors are
        the ``'Normals'`` array associated with points.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> _ = mesh.compute_normals(inplace=True)
        >>> mesh.active_vectors_name = 'Normals'
        >>> mesh.active_vectors_info
        ActiveArrayInfoTuple(association=<FieldAssociation.POINT: 0>, name='Normals')

        """
        field, name = self._active_vectors_info

        # verify this field is still valid
        # Optimization: read the VTK attributes directly, as in active_scalars_info
        if name is not None:
            if field is FieldAssociation.POINT:
                if _active_vectors_name(self.GetPointData()) != name:
                    name = None
            if field is FieldAssociation.CELL:
                if _active_vectors_name(self.GetCellData()) != name:
                    name = None

        if name is None:
            # Search on every read so an array activated later is seen
            for association, attributes in (
                (FieldAssociation.POINT, self.GetPointData()),
                (FieldAssociation.CELL, self.GetCellData()),
            ):
                name = _active_vectors_name(attributes)
                if name is not None:
                    return ActiveArrayInfoTuple(association, name)
            return ActiveArrayInfoTuple(field, None)

        return self._active_vectors_info

    @property
    def active_tensors_info(self: Self) -> ActiveArrayInfoTuple:
        """Return the active tensor's field and name: [field, name].

        Returns
        -------
        ActiveArrayInfo
            Active tensor's field and name: [field, name].

        """
        return self._active_tensors_info

    @property
    def active_vectors(self: Self) -> pyvista_ndarray | None:
        """Return the active vectors array.

        Returns
        -------
        Optional[pyvista_ndarray]
            Active vectors array.

        Examples
        --------
        Create a mesh, compute the normals inplace, and return the
        normals vector array.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> _ = mesh.compute_normals(inplace=True)
        >>> mesh.active_vectors  # doctest:+SKIP
        pyvista_ndarray([[-2.48721432e-10, -1.08815623e-09, -1.00000000e+00],
                         [-2.48721432e-10, -1.08815623e-09,  1.00000000e+00],
                         [-1.18888125e-01,  3.40539310e-03, -9.92901802e-01],
                         ...,
                         [-3.11940581e-01, -6.81432486e-02,  9.47654784e-01],
                         [-2.09880397e-01, -4.65070531e-02,  9.76620376e-01],
                         [-1.15582108e-01, -2.80492082e-02,  9.92901802e-01]],
                        dtype=float32)

        """
        field, name = self.active_vectors_info
        if name is not None:
            try:
                if field is FieldAssociation.POINT:
                    return self.point_data[name]
                if field is FieldAssociation.CELL:
                    return self.cell_data[name]
            except KeyError:
                return None
        return None

    @property
    def active_tensors(self: Self) -> pyvista_ndarray | None:
        """Return the active tensors array.

        Returns
        -------
        Optional[pyvista_ndarray]
            Active tensors array.

        """
        field: FieldAssociation = self.active_tensors_info.association
        name: str | None = self.active_tensors_info.name
        if name is not None:
            try:
                if field is FieldAssociation.POINT:
                    return self.point_data[name]
                if field is FieldAssociation.CELL:
                    return self.cell_data[name]
            except KeyError:
                return None
        return None

    @property
    def active_tensors_name(self: Self) -> str | None:
        """Return the name of the active tensor array.

        Returns
        -------
        str | None
            Name of the active tensor array.

        """
        return self.active_tensors_info.name

    @active_tensors_name.setter
    def active_tensors_name(self: Self, name: str | None) -> None:
        """Set the name of the active tensor array.

        Parameters
        ----------
        name : str
            Name of the active tensor array.

        """
        self.set_active_tensors(name)

    @property
    def active_vectors_name(self: Self) -> str | None:
        """Return the name of the active vectors array.

        Returns
        -------
        str | None
            Name of the active vectors array.

        Examples
        --------
        Create a mesh, compute the normals, set them as active, and
        return the name of the active vectors.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> mesh_w_normals = mesh.compute_normals()
        >>> mesh_w_normals.active_vectors_name = 'Normals'
        >>> mesh_w_normals.active_vectors_name
        'Normals'

        """
        return self.active_vectors_info.name

    @active_vectors_name.setter
    def active_vectors_name(self: Self, name: str | None) -> None:
        """Set the name of the active vectors array.

        Parameters
        ----------
        name : str
            Name of the active vectors array.

        """
        self.set_active_vectors(name)

    @property
    def active_scalars_name(self: Self) -> str | None:
        """Return the name of the active scalars.

        Returns
        -------
        str | None
            Name of the active scalars.

        Examples
        --------
        Create a mesh, add scalars to the mesh, and return the name of
        the active scalars.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> mesh['Z Height'] = mesh.points[:, 2]
        >>> mesh.active_scalars_name
        'Z Height'

        """
        return self.active_scalars_info.name

    @active_scalars_name.setter
    def active_scalars_name(self: Self, name: str | None) -> None:
        """Set the name of the active scalars.

        Parameters
        ----------
        name : str
             Name of the active scalars.

        """
        self.set_active_scalars(name)

    @property
    def points(self: Self) -> pyvista_ndarray:
        """Return a reference to the points as a NumPy object.

        Returns
        -------
        pyvista_ndarray
            Reference to the points as a NumPy object.

        Examples
        --------
        Create a mesh and return the points of the mesh as a NumPy
        array.

        >>> import pyvista as pv
        >>> cube = pv.Cube()
        >>> points = cube.points
        >>> points
        pyvista_ndarray([[-0.5, -0.5, -0.5],
                         [-0.5, -0.5,  0.5],
                         [-0.5,  0.5,  0.5],
                         [-0.5,  0.5, -0.5],
                         [ 0.5, -0.5, -0.5],
                         [ 0.5,  0.5, -0.5],
                         [ 0.5,  0.5,  0.5],
                         [ 0.5, -0.5,  0.5]], dtype=float32)

        Shift these points in the z direction and show that their
        position is reflected in the mesh points.

        >>> points[:, 2] += 1
        >>> cube.points
        pyvista_ndarray([[-0.5, -0.5,  0.5],
                         [-0.5, -0.5,  1.5],
                         [-0.5,  0.5,  1.5],
                         [-0.5,  0.5,  0.5],
                         [ 0.5, -0.5,  0.5],
                         [ 0.5,  0.5,  0.5],
                         [ 0.5,  0.5,  1.5],
                         [ 0.5, -0.5,  1.5]], dtype=float32)

        You can also update the points in-place:

        >>> cube.points[...] = 2 * points
        >>> cube.points
        pyvista_ndarray([[-1., -1.,  1.],
                         [-1., -1.,  3.],
                         [-1.,  1.,  3.],
                         [-1.,  1.,  1.],
                         [ 1., -1.,  1.],
                         [ 1.,  1.,  1.],
                         [ 1.,  1.,  3.],
                         [ 1., -1.,  3.]], dtype=float32)

        """
        vtkpts = self.GetPoints()
        if vtkpts is None:
            # create an empty array
            vtkpts = vtk_points(np.empty((0, 3)), deep=False)
            self.SetPoints(vtkpts)
        return pyvista_ndarray(vtkpts.GetData(), dataset=self)

    @points.setter
    def points(self: Self, points: MatrixLikeFloat | VectorLikeFloat | _vtk.vtkPoints) -> None:
        """Set a reference to the points as a NumPy object.

        Parameters
        ----------
        points : MatrixLikeFloat | VectorLikeFloat | :vtk:`vtkPoints`
            Points as a array object.

        """
        pdata = self.GetPoints()
        if isinstance(points, pyvista_ndarray):
            # simply set the underlying data
            if points.VTKObject is not None and pdata is not None:
                pdata.SetData(points.VTKObject)
                pdata.Modified()
                self.Modified()
                return
        # directly set the data if vtk object
        if isinstance(points, _vtk.vtkPoints):
            self.SetPoints(points)
            if pdata is not None:
                pdata.Modified()
            self.Modified()
            return
        # otherwise, wrap and use the array
        points, _ = _coerce_pointslike_arg(points, copy=False)
        vtkpts = vtk_points(points, deep=False)
        if not pdata:
            self.SetPoints(vtkpts)
        else:
            pdata.SetData(vtkpts.GetData())
        self.GetPoints().Modified()
        self.Modified()

    @property
    def arrows(
        self: Self,
    ) -> PolyData | None:
        """Return a glyph representation of the active vector data as arrows.

        Arrows will be located at the points or cells of the mesh and
        their size will be dependent on the norm of the vector.
        Their direction will be the "direction" of the vector.

        If there are both active point and cell vectors, preference is
        given to the point vectors.

        Returns
        -------
        pyvista.PolyData | None
            Active vectors represented as arrows.

        Examples
        --------
        Create a mesh, compute the normals and set them active.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh_w_normals = mesh.compute_normals()
        >>> mesh_w_normals.active_vectors_name = 'Normals'

        Plot the active vectors as arrows. Show the original mesh as wireframe for
        context.

        >>> arrows = mesh_w_normals.arrows
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh, style='wireframe')
        >>> _ = pl.add_mesh(arrows, color='red')
        >>> pl.show()

        """
        vectors = self.active_vectors
        if vectors is None:
            return None

        if vectors.ndim != 2:
            msg = 'Active vectors are not vectors.'
            raise ValueError(msg)

        field, vectors_name = self.active_vectors_info
        # Cast type since we know name is not None since vectors is not None at this point
        vectors_name = cast('str', vectors_name)

        scale_name = f'{vectors_name} Magnitude'
        scale = np.linalg.norm(vectors, axis=1)
        if field == FieldAssociation.POINT:
            self.point_data.set_array(scale, scale_name)
        else:
            self.cell_data.set_array(scale, scale_name)
        return self.glyph(orient=vectors_name, scale=scale_name)

    def set_active_scalars(
        self: Self,
        name: str | None,
        preference: PointLiteral | CellLiteral | FieldAssociation = 'cell',
    ) -> tuple[FieldAssociation, pyvista_ndarray]:
        """Find the scalars by name and appropriately sets it as active.

        To deactivate any active scalars, pass ``None`` as the ``name``.

        Parameters
        ----------
        name : str, optional
            Name of the scalars array to assign as active. If
            ``None``, deactivates active scalars for both point and
            cell data.

        preference : str | pyvista.core.utilities.arrays.FieldAssociation, default: "cell"
            If there are two arrays of the same name associated with
            points or cells, it will prioritize an array matching this
            type. Can be either ``'cell'`` or ``'point'``, or the matching
            :class:`~pyvista.core.utilities.arrays.FieldAssociation` member.

        Returns
        -------
        pyvista.core.utilities.arrays.FieldAssociation
            Association of the scalars matching ``name``.

        pyvista_ndarray
            An array from the dataset matching ``name``.

        """
        if preference not in [
            'point',
            'cell',
            FieldAssociation.CELL,
            FieldAssociation.POINT,
        ]:
            msg = '``preference`` must be either "point" or "cell"'
            raise ValueError(msg)
        if name is None:
            self.GetCellData().SetActiveScalars(None)  # type: ignore[mypy:arg-type, ty:invalid-argument-type]
            self.GetPointData().SetActiveScalars(None)  # type: ignore[mypy:arg-type, ty:invalid-argument-type]
            return FieldAssociation.NONE, pyvista_ndarray([])
        field = get_array_association(self, name, preference=preference)
        if field == FieldAssociation.NONE:
            if name in self.field_data:
                msg = f'Data named "{name}" is a field array which cannot be active.'
                raise ValueError(msg)
            else:
                msg = f'Data named "{name}" does not exist in this dataset.'
                raise KeyError(msg)
        self._last_active_scalars_name = self.active_scalars_info.name
        if field == FieldAssociation.POINT:
            ret = self.GetPointData().SetActiveScalars(name)
        elif field == FieldAssociation.CELL:
            ret = self.GetCellData().SetActiveScalars(name)
        else:
            msg = f'Data field ({name}) with type ({field}) not usable'
            raise ValueError(msg)

        if ret < 0:
            msg = f'Data field "{name}" with type ({field}) could not be set as the active scalars'
            raise ValueError(msg)

        self._active_scalars_info = ActiveArrayInfoTuple(field, name)

        if field == FieldAssociation.POINT:
            return field, self.point_data[name]
        else:  # must be cell
            return field, self.cell_data[name]

    def set_active_vectors(
        self: Self,
        name: str | None,
        preference: PointLiteral | CellLiteral | FieldAssociation = 'point',
    ) -> None:
        """Find the vectors by name and appropriately sets it as active.

        To deactivate any active vectors, pass ``None`` as the ``name``.

        Parameters
        ----------
        name : str, optional
            Name of the vectors array to assign as active.

        preference : str | pyvista.core.utilities.arrays.FieldAssociation, default: "point"
            If there are two arrays of the same name associated with
            points, cells, or field data, it will prioritize an array
            matching this type. Can be either ``'cell'``, ``'field'`` or
            ``'point'``, or the matching
            :class:`~pyvista.core.utilities.arrays.FieldAssociation` member.

        """
        if name is None:
            self.GetCellData().SetActiveVectors(None)  # type: ignore[mypy:arg-type, ty:invalid-argument-type]
            self.GetPointData().SetActiveVectors(None)  # type: ignore[mypy:arg-type, ty:invalid-argument-type]
            field = FieldAssociation.POINT
        else:
            field = get_array_association(self, name, preference=preference)
            if field == FieldAssociation.POINT:
                ret = self.GetPointData().SetActiveVectors(name)
            elif field == FieldAssociation.CELL:
                ret = self.GetCellData().SetActiveVectors(name)
            else:
                msg = f'Data field ({name}) with type ({field}) not usable'
                raise ValueError(msg)

            if ret < 0:
                msg = (
                    f'Data field ({name}) with type ({field}) could not be set as the '
                    f'active vectors'
                )
                raise ValueError(msg)

        self._active_vectors_info = ActiveArrayInfoTuple(field, name)

    def set_active_tensors(
        self: Self,
        name: str | None,
        preference: PointLiteral | CellLiteral | FieldAssociation = 'point',
    ) -> None:
        """Find the tensors by name and appropriately sets it as active.

        To deactivate any active tensors, pass ``None`` as the ``name``.

        Parameters
        ----------
        name : str, optional
            Name of the tensors array to assign as active.

        preference : str | pyvista.core.utilities.arrays.FieldAssociation, default: "point"
            If there are two arrays of the same name associated with
            points, cells, or field data, it will prioritize an array
            matching this type. Can be either ``'cell'``, ``'field'`` or
            ``'point'``, or the matching
            :class:`~pyvista.core.utilities.arrays.FieldAssociation` member.

        """
        if name is None:
            self.GetCellData().SetActiveTensors(None)  # type: ignore[mypy:arg-type, ty:invalid-argument-type]
            self.GetPointData().SetActiveTensors(None)  # type: ignore[mypy:arg-type, ty:invalid-argument-type]
            field = FieldAssociation.POINT
        else:
            field = get_array_association(self, name, preference=preference)
            if field == FieldAssociation.POINT:
                ret = self.GetPointData().SetActiveTensors(name)
            elif field == FieldAssociation.CELL:
                ret = self.GetCellData().SetActiveTensors(name)
            else:
                msg = f'Data field ({name}) with type ({field}) not usable'
                raise ValueError(msg)

            if ret < 0:
                msg = (
                    f'Data field ({name}) with type ({field}) could not be set as the '
                    f'active tensors'
                )
                raise ValueError(msg)

        self._active_tensors_info = ActiveArrayInfoTuple(field, name)

    def rename_array(
        self: Self,
        old_name: str,
        new_name: str,
        preference: PointLiteral | CellLiteral | FieldLiteral = 'cell',
    ) -> None:
        """Change array name by searching for the array then renaming it.

        Parameters
        ----------
        old_name : str
            Name of the array to rename.

        new_name : str
            Name to rename the array to.

        preference : str, default: "cell"
            If there are two arrays of the same name associated with
            points, cells, or field data, it will prioritize an array
            matching this type. Can be either ``'cell'``,
            ``'field'``, or ``'point'``.

        Examples
        --------
        Create a cube, assign a point array to the mesh named
        ``'my_array'``, and rename it to ``'my_renamed_array'``.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> cube = pv.Cube()
        >>> cube['my_array'] = range(cube.n_points)
        >>> cube.rename_array('my_array', 'my_renamed_array')
        >>> cube['my_renamed_array']
        pyvista_ndarray([0, 1, 2, 3, 4, 5, 6, 7])

        """
        field = get_array_association(self, old_name, preference=preference)

        if field == FieldAssociation.POINT:
            data = self.point_data
        elif field == FieldAssociation.CELL:
            data = self.cell_data
        elif field == FieldAssociation.NONE:
            data = self.field_data
        else:
            msg = f'Array with name {old_name} not found.'
            raise KeyError(msg)

        # An array can be the active scalars, normals, texture coordinates, vectors,
        # etc. Popping it clears those designations on the vtkDataSetAttributes, and
        # re-adding it can promote it to the active scalars even if it was not active
        # before (``DataSetAttributes.__setitem__`` activates new arrays when there
        # are no active scalars). Snapshot every attribute role before renaming and
        # restore the exact same state afterwards
        # (see https://github.com/pyvista/pyvista/issues/8746).
        prior_active: dict[int, str | None] = {}
        if field != FieldAssociation.NONE:
            attributes = data.VTKObject
            for attribute_type in range(_vtk.vtkDataSetAttributes.NUM_ATTRIBUTES):
                attribute = attributes.GetAttribute(attribute_type)
                prior_active[attribute_type] = None if attribute is None else attribute.GetName()

        arr = data.pop(old_name)
        # Update the array's name before reassigning. This prevents taking a copy of the array in
        # `DataSetAttributes._prepare_array` which can lead to the array being garbage collected.
        # See issue #5244.
        arr.VTKObject.SetName(new_name)  # type: ignore[mypy:union-attr, ty:missing-union-attribute]
        data[new_name] = arr

        # Restore active attributes
        for attribute_type, prior_name in prior_active.items():
            restored_name = new_name if prior_name == old_name else prior_name
            attribute = data.VTKObject.GetAttribute(attribute_type)
            current_name = None if attribute is None else attribute.GetName()
            if current_name != restored_name:
                data.VTKObject.SetActiveAttribute(restored_name, attribute_type)

    @property
    def active_scalars(self: Self) -> pyvista_ndarray | None:
        """Return the active scalars as an array.

        Returns
        -------
        Optional[pyvista_ndarray]
            Active scalars as an array.

        """
        field, name = self.active_scalars_info
        if name is not None:
            try:
                if field == FieldAssociation.POINT:
                    return self.point_data[name]
                if field == FieldAssociation.CELL:
                    return self.cell_data[name]
            except KeyError:
                return None
        return None

    @property
    def active_normals(self: Self) -> pyvista_ndarray | None:
        """Return the active normals as an array.

        Returns
        -------
        pyvista_ndarray | None
            Active normals of this dataset.

        Notes
        -----
        If both point and cell normals exist, this returns point
        normals by default.

        Examples
        --------
        Compute normals on an example sphere mesh and return the
        active normals for the dataset. Show that this is the same size
        as the number of points.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> mesh = mesh.compute_normals()
        >>> normals = mesh.active_normals
        >>> normals.shape
        (842, 3)
        >>> mesh.n_points
        842

        """
        point_normals = self.point_data.active_normals
        if point_normals is not None:
            return point_normals
        return self.cell_data.active_normals

    def get_data_range(  # type: ignore[ty:lost-keyword-for-regular-parameter]
        self: Self,
        arr_var: str | NDArray[np.floating] | None = None,
        preference: PointLiteral | CellLiteral | FieldLiteral = 'cell',
    ) -> tuple[float, float]:
        """Get the min and max of a named array.

        Parameters
        ----------
        arr_var : str, numpy.ndarray, optional
            The name of the array to get the range. If ``None``, the
            active scalars is used.

        preference : str, default: "cell"
            When scalars is specified, this is the preferred array type
            to search for in the dataset. Must be either ``'point'``,
            ``'cell'``, or ``'field'``.

        Returns
        -------
        tuple
            ``(min, max)`` of the named array.

        """
        if arr_var is None:  # use active scalars array
            arr_var = self.active_scalars_info.name
            if arr_var is None:
                return (np.nan, np.nan)

        arr: NDArray[Any]
        if isinstance(arr_var, str):
            name = arr_var
            arr = get_array(self, name, preference=preference, err=True)
        else:
            arr = arr_var

        # If array has no tuples return a NaN range
        if arr.size == 0 or not (arr.dtype == bool or np.issubdtype(arr.dtype, np.number)):
            return (np.nan, np.nan)
        # Use the array range
        return np.nanmin(arr), np.nanmax(arr)  # type: ignore[ty:invalid-explicit-return]

    def copy_meta_from(self: Self, ido: DataSet, *, deep: bool = True) -> None:
        """Copy pyvista meta data onto this object from another object.

        Parameters
        ----------
        ido : pyvista.DataSet
            Dataset to copy the metadata from.

        deep : bool, default: True
            Deep or shallow copy.

        """
        # Copy the private tuples, not the properties, which would resolve an unchosen array
        if deep:
            self._association_complex_names = _copy_association_names(
                ido._association_complex_names
            )
            self._association_bitarray_names = _copy_association_names(
                ido._association_bitarray_names
            )
            self._active_scalars_info = ido._active_scalars_info.copy()
            self._active_vectors_info = ido._active_vectors_info.copy()
            self._active_tensors_info = ido._active_tensors_info.copy()
        else:
            # pass by reference
            self._association_complex_names = ido._association_complex_names
            self._association_bitarray_names = ido._association_bitarray_names
            self._active_scalars_info = ido._active_scalars_info
            self._active_vectors_info = ido._active_vectors_info
            self._active_tensors_info = ido._active_tensors_info

    @property
    def point_data(self: Self) -> DataSetAttributes:  # type: ignore[ty:incompatible-property-override]
        """Return point data as DataSetAttributes.

        Returns
        -------
        DataSetAttributes
            Point data as DataSetAttributes.

        Examples
        --------
        Add point arrays to a mesh and list the available ``point_data``.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> mesh = pv.Cube()
        >>> mesh.clear_data()
        >>> mesh.point_data['my_array'] = np.random.default_rng().random(mesh.n_points)
        >>> mesh.point_data['my_other_array'] = np.arange(mesh.n_points)
        >>> mesh.point_data
        pyvista DataSetAttributes
        Association     : POINT
        Active Scalars  : my_array
        Active Vectors  : None
        Active Texture  : None
        Active Normals  : None
        Contains arrays :
            my_array                float64    (8,)                 SCALARS
            my_other_array          int64      (8,)

        Access an array from ``point_data``.

        >>> mesh.point_data['my_other_array']
        pyvista_ndarray([0, 1, 2, 3, 4, 5, 6, 7])

        Or access it directly from the mesh.

        >>> mesh['my_array'].shape
        (8,)

        """
        return DataSetAttributes(
            self.GetPointData(),
            dataset=self,
            association=FieldAssociation.POINT,
        )

    def clear_point_data(self: Self) -> None:
        """Remove all point arrays.

        Examples
        --------
        Clear all point arrays from a mesh.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> mesh = pv.Sphere()
        >>> mesh.point_data.keys()
        ['Normals']
        >>> mesh.clear_point_data()
        >>> mesh.point_data.keys()
        []

        """
        self.point_data.clear()

    def clear_cell_data(self: Self) -> None:
        """Remove all cell arrays."""
        self.cell_data.clear()

    def clear_data(self: Self) -> None:
        """Remove all arrays from point/cell/field data.

        Examples
        --------
        Clear all arrays from a mesh.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> mesh = pv.Sphere()
        >>> mesh.point_data.keys()
        ['Normals']
        >>> mesh.clear_data()
        >>> mesh.point_data.keys()
        []

        """
        self.clear_point_data()
        self.clear_cell_data()
        self.clear_field_data()

    def _attributes_for_association(
        self: Self, association: FieldAssociation
    ) -> DataSetAttributes:
        """Return :attr:`point_data` or :attr:`cell_data`; raise ``ValueError`` otherwise."""
        if association is FieldAssociation.POINT:
            return self.point_data
        if association is FieldAssociation.CELL:
            return self.cell_data
        msg = f"association must resolve to 'point' or 'cell'; got {association.name}."
        raise ValueError(msg)

    def to_pandas(
        self: Self, association: PointLiteral | CellLiteral = 'point'
    ) -> pandas.DataFrame:
        """Return this dataset's point or cell arrays as a :class:`pandas.DataFrame`.

        Thin wrapper around :meth:`DataSetAttributes.to_pandas`. See that
        method for column-expansion rules and ``dtype`` handling.

        Requires :mod:`pandas`.

        Parameters
        ----------
        association : str | pyvista.core.utilities.arrays.FieldAssociation, default: 'point'
            Which attribute set to convert. Accepts ``'point'`` or
            ``FieldAssociation.POINT``, which maps to :attr:`point_data`
            (``n_points`` rows); or ``'cell'`` or ``FieldAssociation.CELL``,
            which maps to :attr:`cell_data` (``n_cells`` rows). Field data is
            not supported because its arrays may have differing lengths.

        Returns
        -------
        pandas.DataFrame
            DataFrame with one column per (expanded) array.

        Examples
        --------
        >>> import pandas
        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.clear_data()
        >>> mesh.point_data['scalars'] = range(mesh.n_points)
        >>> df = mesh.to_pandas()
        >>> list(df.columns)
        ['scalars']

        """
        return self._attributes_for_association(parse_field_choice(association)).to_pandas()

    def to_arrow(self: Self, association: PointLiteral | CellLiteral = 'point') -> pyarrow.Table:
        """Return this dataset's point or cell arrays as a :class:`pyarrow.Table`.

        Thin wrapper around :meth:`DataSetAttributes.to_arrow`.

        Requires :mod:`pyarrow`.

        Parameters
        ----------
        association : str | pyvista.core.utilities.arrays.FieldAssociation, default: 'point'
            Which attribute set to convert. Accepts ``'point'`` /
            ``FieldAssociation.POINT`` or ``'cell'`` / ``FieldAssociation.CELL``.

        Returns
        -------
        pyarrow.Table
            Table with one column per (expanded) array.

        Examples
        --------
        >>> import pyarrow
        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.clear_data()
        >>> mesh.point_data['scalars'] = range(mesh.n_points)
        >>> mesh.to_arrow().num_rows
        8

        """
        return self._attributes_for_association(parse_field_choice(association)).to_arrow()

    def __arrow_c_stream__(self: Self, requested_schema: object | None = None) -> object:
        """Export :attr:`point_data` via the Arrow PyCapsule interface.

        Delegates to :meth:`DataSetAttributes.__arrow_c_stream__` on
        :attr:`point_data`. Callers wanting :attr:`cell_data` should use
        ``mesh.cell_data`` directly or ``mesh.to_arrow('cell')``.

        Requires :mod:`pyarrow`.
        """
        return self.point_data.__arrow_c_stream__(requested_schema)

    @property
    def cell_data(self: Self) -> DataSetAttributes:  # type: ignore[ty:incompatible-property-override]
        """Return cell data as DataSetAttributes.

        Returns
        -------
        DataSetAttributes
            Cell data as DataSetAttributes.

        Examples
        --------
        Add cell arrays to a mesh and list the available ``cell_data``.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> mesh = pv.Cube()
        >>> mesh.clear_data()
        >>> mesh.cell_data['my_array'] = np.random.default_rng().random(mesh.n_cells)
        >>> mesh.cell_data['my_other_array'] = np.arange(mesh.n_cells)
        >>> mesh.cell_data
        pyvista DataSetAttributes
        Association     : CELL
        Active Scalars  : my_array
        Active Vectors  : None
        Active Texture  : None
        Active Normals  : None
        Contains arrays :
            my_array                float64    (6,)                 SCALARS
            my_other_array          int64      (6,)

        Access an array from ``cell_data``.

        >>> mesh.cell_data['my_other_array']
        pyvista_ndarray([0, 1, 2, 3, 4, 5])

        Or access it directly from the mesh.

        >>> mesh['my_array'].shape
        (6,)

        """
        return DataSetAttributes(
            self.GetCellData(),
            dataset=self,
            association=FieldAssociation.CELL,
        )

    @property
    def n_points(self: Self) -> int:
        """Return the number of points in the entire dataset.

        Returns
        -------
        int
            Number of points in the entire dataset.

        Examples
        --------
        Create a mesh and return the number of points in the
        mesh.

        >>> import pyvista as pv
        >>> cube = pv.Cube()
        >>> cube.n_points
        8

        """
        return self.GetNumberOfPoints()

    @property
    def n_cells(self: Self) -> int:
        """Return the number of cells in the entire dataset.

        Returns
        -------
        int
            Number of cells in the entire dataset.

        Notes
        -----
        This returns the total number of cells -- for :class:`pyvista.PolyData`
        this includes vertices, lines, triangle strips and polygonal faces.

        Examples
        --------
        Create a mesh and return the number of cells in the
        mesh.

        >>> import pyvista as pv
        >>> cube = pv.Cube()
        >>> cube.n_cells
        6

        """
        return self.GetNumberOfCells()

    @property
    def number_of_points(self: Self) -> int:  # type: ignore[ty:incompatible-property-override]  # pragma: no cover
        """Return the number of points.

        Returns
        -------
        int
            Number of points.

        """
        return self.GetNumberOfPoints()

    @property
    def number_of_cells(self: Self) -> int:  # type: ignore[ty:incompatible-property-override]  # pragma: no cover
        """Return the number of cells.

        Returns
        -------
        int
            Number of cells.

        """
        return self.GetNumberOfCells()

    @property
    def bounds(self: Self) -> BoundsTuple:  # type: ignore[ty:incompatible-property-override]
        """Return the bounding box of this dataset.

        Returns
        -------
        BoundsTuple
            Bounding box of this dataset.
            The form is: ``(x_min, x_max, y_min, y_max, z_min, z_max)``.

        Examples
        --------
        Create a cube and return the bounds of the mesh.

        >>> import pyvista as pv
        >>> cube = pv.Cube()
        >>> cube.bounds
        BoundsTuple(x_min = -0.5,
                    x_max =  0.5,
                    y_min = -0.5,
                    y_max =  0.5,
                    z_min = -0.5,
                    z_max =  0.5)

        """
        return BoundsTuple(*self.GetBounds())

    @property
    def length(self: Self) -> float:  # type: ignore[ty:incompatible-property-override]
        """Return the length of the diagonal of the bounding box.

        Returns
        -------
        float
            Length of the diagonal of the bounding box.

        Examples
        --------
        Get the length of the bounding box of a cube. This should
        match ``3**(1/2)`` since it is the diagonal of a cube that is
        ``1 x 1 x 1``.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.length
        1.7320508075688772

        """
        return self.GetLength()

    @property
    def center(self: Self) -> tuple[float, float, float]:
        """Set or return the center of the bounding box.

        .. versionchanged:: 0.47
            Center can now be set.

        Returns
        -------
        tuple[float, float, float]
            Center of the bounding box.

        Examples
        --------
        Get the center of a mesh.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere(center=(1, 2, 0))
        >>> mesh.center
        (1.0, 2.0, 0.0)

        """
        return self.GetCenter()

    @center.setter
    def center(self, center: VectorLikeFloat) -> None:
        valid_center = _validation.validate_array3(center, name='center')
        self.translate(valid_center - self.center, inplace=True)

    @property
    def volume(
        self: Self,
    ) -> float:
        """Return the mesh volume.

        This will return 0 for meshes with 2D cells.

        Returns
        -------
        float
            Total volume of the mesh.

        Examples
        --------
        Get the volume of a cube of size 4x4x4.
        Note that there are 5 points in each direction.

        >>> import pyvista as pv
        >>> mesh = pv.ImageData(dimensions=(5, 5, 5))
        >>> mesh.volume
        64.0

        A mesh with 2D cells has no volume.

        >>> mesh = pv.ImageData(dimensions=(5, 5, 1))
        >>> mesh.volume
        0.0

        :class:`pyvista.PolyData` is special as a 2D surface can
        enclose a 3D volume. This case uses a different methodology,
        see :func:`pyvista.PolyData.volume`.

        >>> mesh = pv.Sphere()
        >>> mesh.volume
        0.51825

        """
        sizes = self.compute_cell_sizes(length=False, area=False, volume=True)
        return sizes.cell_data['Volume'].sum().item()

    @property
    def area(
        self: Self,
    ) -> float:
        """Return the mesh area if 2D.

        This will return 0 for meshes with 3D cells.

        Returns
        -------
        float
            Total area of the mesh.

        Examples
        --------
        Get the area of a square of size 2x2.
        Note 5 points in each direction.

        >>> import pyvista as pv
        >>> mesh = pv.ImageData(dimensions=(5, 5, 1))
        >>> mesh.area
        16.0

        A mesh with 3D cells does not have an area. To get
        the outer surface area, first extract the surface using
        :func:`~pyvista.DataObjectFilters.extract_surface`.

        >>> mesh = pv.ImageData(dimensions=(5, 5, 5))
        >>> mesh.area
        0.0

        Get the area of a sphere. Discretization error results
        in slight difference from ``pi``.

        >>> mesh = pv.Sphere()
        >>> mesh.area
        3.13

        """
        sizes = self.compute_cell_sizes(length=False, area=True, volume=False)
        return sizes.cell_data['Area'].sum().item()

    def get_array(
        self: Self,
        name: str,
        preference: CellLiteral | PointLiteral | FieldLiteral = 'cell',
    ) -> pyvista_ndarray:
        """Search both point, cell, and field data for an array.

        Parameters
        ----------
        name : str
            Name of the array.

        preference : str, default: "cell"
            When scalars is specified, this is the preferred array
            type to search for in the dataset. Must be either
            ``'point'``, ``'cell'``, or ``'field'``.

        Returns
        -------
        pyvista.pyvista_ndarray
            Requested array.

        Examples
        --------
        Create a DataSet with a variety of arrays.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.clear_data()
        >>> mesh.point_data['point-data'] = range(mesh.n_points)
        >>> mesh.cell_data['cell-data'] = range(mesh.n_cells)
        >>> mesh.field_data['field-data'] = ['a', 'b', 'c']
        >>> mesh.array_names
        ['point-data', 'field-data', 'cell-data']

        Get the point data array.

        >>> mesh.get_array('point-data')
        pyvista_ndarray([0, 1, 2, 3, 4, 5, 6, 7])

        Get the cell data array.

        >>> mesh.get_array('cell-data')
        pyvista_ndarray([0, 1, 2, 3, 4, 5])

        Get the field data array.

        >>> mesh.get_array('field-data')
        pyvista_ndarray(['a', 'b', 'c'], dtype='<U1')

        """
        arr = get_array(self, name, preference=preference, err=True)
        if arr is None:  # pragma: no cover
            raise RuntimeError  # this should never be reached with err=True
        return arr

    def get_array_association(
        self: Self,
        name: str,
        preference: PointLiteral | CellLiteral | FieldLiteral = 'cell',
    ) -> FieldAssociation:
        """Get the association of an array.

        Parameters
        ----------
        name : str
            Name of the array.

        preference : str, default: "cell"
            When ``name`` is specified, this is the preferred array
            association to search for in the dataset. Must be either
            ``'point'``, ``'cell'``, or ``'field'``.

        Returns
        -------
        pyvista.core.utilities.arrays.FieldAssociation
            Field association of the array.

        Examples
        --------
        Create a DataSet with a variety of arrays.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> mesh.clear_data()
        >>> mesh.point_data['point-data'] = range(mesh.n_points)
        >>> mesh.cell_data['cell-data'] = range(mesh.n_cells)
        >>> mesh.field_data['field-data'] = ['a', 'b', 'c']
        >>> mesh.array_names
        ['point-data', 'field-data', 'cell-data']

        Get the point data array association.

        >>> mesh.get_array_association('point-data')
        <FieldAssociation.POINT: 0>

        Get the cell data array association.

        >>> mesh.get_array_association('cell-data')
        <FieldAssociation.CELL: 1>

        Get the field data array association.

        >>> mesh.get_array_association('field-data')
        <FieldAssociation.NONE: 2>

        """
        return get_array_association(self, name, preference=preference, err=True)

    def __getitem__(
        self: Self,
        index: tuple[str, Literal['cell', 'point', 'field']] | str,
    ) -> pyvista_ndarray:
        """Search both point, cell, and field data for an array."""
        if isinstance(index, tuple):
            name, preference = index
        elif isinstance(index, str):
            name = index
            preference = 'cell'
        else:
            msg = (  # type: ignore[mypy:unreachable]
                f'Index ({index}) not understood.'
                ' Index must be a string name or a tuple of string name and string preference.'
            )
            raise KeyError(msg)
        return self.get_array(name, preference=preference)

    def _ipython_key_completions_(self: Self) -> list[str]:
        """Tab completion of IPython."""
        return self.array_names

    def __setitem__(
        self: Self,
        name: str,
        scalars: _ArrayLikeOrScalar | _AnyArrayLike,
    ) -> None:  # numpydoc ignore=PR01,RT01
        """Add/set an array in the ``point_data``, or ``cell_data`` accordingly.

        It depends on the array's length, or specified mode.

        """
        # First check points - think of case with vertex cells
        #   there would be the same number of cells as points but we'd want
        #   the data to be on the nodes.
        if scalars is None:
            msg = 'Empty array unable to be added.'  # type: ignore[mypy:unreachable]
            raise TypeError(msg)
        else:
            scalars = np.asanyarray(scalars)

        if scalars.ndim == 0:
            _warn_scalar_array(name, None)
            # reshape single scalar values from 0D to 1D so that shape[0] can be indexed
            scalars = scalars.reshape((1,))

        # Now check array size to determine which field to place array
        if scalars.shape[0] == self.n_points:
            self.point_data[name] = scalars
        elif scalars.shape[0] == self.n_cells:
            self.cell_data[name] = scalars
        else:
            # Field data must be set explicitly as it could be a point of
            # confusion for new users
            raise_not_matching(scalars, self)

    @property
    def n_arrays(self: Self) -> int:
        """Return the number of arrays present in the dataset.

        Returns
        -------
        int
           Number of arrays present in the dataset.

        """
        n = self.GetPointData().GetNumberOfArrays()
        n += self.GetCellData().GetNumberOfArrays()
        n += self.GetFieldData().GetNumberOfArrays()
        return n

    @property
    def array_names(self: Self) -> list[str]:
        """Return a list of array names for the dataset.

        This makes sure to put the active scalars' name first in the list.

        Returns
        -------
        list[str]
            List of array names for the dataset.

        Examples
        --------
        Return the array names for a mesh.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> mesh.point_data['my_array'] = range(mesh.n_points)
        >>> mesh.array_names
        ['my_array', 'Normals']

        """
        names: list[str] = []
        # Optimization: read the VTK attributes directly instead of wrapping them
        names.extend(_array_names(self.GetFieldData()))
        names.extend(_array_names(self.GetPointData()))
        names.extend(_array_names(self.GetCellData()))
        active_scalars_name = self.active_scalars_name
        if active_scalars_name is not None:
            names.remove(active_scalars_name)
            names.insert(0, active_scalars_name)
        return names

    def _get_attrs(self) -> list[tuple[str, Any, str]]:
        """Return the representation methods (internal helper)."""
        attrs: list[tuple[str, Any, str]] = []
        attrs.append(('N Cells', self.GetNumberOfCells(), '{}'))
        attrs.append(('N Points', self.GetNumberOfPoints(), '{}'))
        if isinstance(self, pv.PolyData):
            attrs.append(('N Strips', self.n_strips, '{}'))
        bds = self.bounds
        fmt = f'{pv.FLOAT_FORMAT}, {pv.FLOAT_FORMAT}'
        attrs.append(('X Bounds', (bds.x_min, bds.x_max), fmt))
        attrs.append(('Y Bounds', (bds.y_min, bds.y_max), fmt))
        attrs.append(('Z Bounds', (bds.z_min, bds.z_max), fmt))
        if isinstance(self, _StructuredDataMixin):
            attrs.append(('Dimensions', self.dimensions, '{:d}, {:d}, {:d}'))
        return attrs

    def _repr_html_(self) -> str:
        """Return a pretty representation for Jupyter notebooks.

        It includes header details and information about all arrays.

        """
        sections: list[str] = []

        # Metadata rows (always-visible)
        meta: list[tuple[str, list[tuple[str, str]], str]] = []

        # Bounds
        bds = self.bounds
        fmt = pv.FLOAT_FORMAT
        meta.append(
            (
                'Bounds',
                [
                    ('X', f'[{fmt.format(bds.x_min)}, {fmt.format(bds.x_max)}]'),
                    ('Y', f'[{fmt.format(bds.y_min)}, {fmt.format(bds.y_max)}]'),
                    ('Z', f'[{fmt.format(bds.z_min)}, {fmt.format(bds.z_max)}]'),
                ],
                repr(tuple(bds)),
            )
        )

        # PolyData cell-type breakdown
        if isinstance(self, pv.PolyData):
            poly_items: list[tuple[str, str]] = []
            if self.n_faces:
                poly_items.append(('faces', f'{self.n_faces:,}'))
            if self.n_lines:
                poly_items.append(('lines', f'{self.n_lines:,}'))
            if self.n_strips:
                poly_items.append(('strips', f'{self.n_strips:,}'))
            if self.n_verts:
                poly_items.append(('verts', f'{self.n_verts:,}'))
            if poly_items:
                meta.append(('Cells', poly_items, ''))

        # Grid-specific properties
        if isinstance(self, _StructuredDataMixin):
            dims = self.dimensions
            grid_items: list[tuple[str, str]] = [
                ('dims', f'{dims[0]} x {dims[1]} x {dims[2]}'),
            ]
            if hasattr(self, 'spacing'):
                sp = self.spacing
                grid_items.append(
                    ('spacing', f'({fmt.format(sp[0])}, {fmt.format(sp[1])}, {fmt.format(sp[2])})')
                )
            meta.append(('Grid', grid_items, ''))

        # Collect active array names per association
        pt_scalars = self.active_scalars_info
        active_pt_scalars = (
            pt_scalars.name if pt_scalars.association == FieldAssociation.POINT else None
        )
        active_cell_scalars = (
            pt_scalars.name if pt_scalars.association == FieldAssociation.CELL else None
        )
        active_vectors = self.active_vectors_name
        pt_normals = self.point_data.active_normals_name if self.point_data else None
        cell_normals = self.cell_data.active_normals_name if self.cell_data else None
        pt_tcoords = self.point_data.active_texture_coordinates_name if self.point_data else None

        vec_assoc = self.active_vectors_info.association
        pt_vectors = active_vectors if vec_assoc == FieldAssociation.POINT else None
        cell_vectors = active_vectors if vec_assoc == FieldAssociation.CELL else None

        # Point Data
        if self.point_data:
            sections.append(
                _data_array_section(
                    'Point Data',
                    self.point_data._html_array_info(show_range=True),
                    active_scalars=active_pt_scalars,
                    active_vectors=pt_vectors,
                    active_normals=pt_normals,
                    active_tcoords=pt_tcoords,
                )
            )

        # Cell Data
        if self.cell_data:
            sections.append(
                _data_array_section(
                    'Cell Data',
                    self.cell_data._html_array_info(show_range=True),
                    active_scalars=active_cell_scalars,
                    active_vectors=cell_vectors,
                    active_normals=cell_normals,
                )
            )

        # Field Data—show full shape since arrays are arbitrary length
        if self.field_data:
            sections.append(
                _data_array_section(
                    'Field Data',
                    self.field_data._html_array_info(show_shape=True),
                )
            )

        return build_repr_html(
            obj_type=type(self).__name__,
            mesh_type=type(self).__name__,
            header_badges=[
                f'{self.n_points:,} points',
                f'{self.n_cells:,} cells',
                _fmt_memory(self.actual_memory_size),
            ],
            metadata=meta,
            sections=sections,
            text_repr=self.head(display=False, html=False),
        )

    def __repr__(self: Self) -> str:
        """Return the object representation."""
        return self.head(display=False, html=False)

    def __str__(self: Self) -> str:
        """Return the object string representation."""
        return self.head(display=False, html=False)

    def copy_from(self: Self, mesh: DataSet | _vtk.vtkDataSet, *, deep: bool = True) -> None:
        """Overwrite this dataset in-place with the new dataset's geometries and data.

        Parameters
        ----------
        mesh : DataSet | :vtk:`vtkDataSet`
            The overwriting mesh.

        deep : bool, default: True
            Whether to perform a deep or shallow copy.

        Examples
        --------
        Create two meshes and overwrite ``mesh_a`` with ``mesh_b``.
        Show that ``mesh_a`` is equal to ``mesh_b``.

        >>> import pyvista as pv
        >>> mesh_a = pv.Sphere()
        >>> mesh_b = pv.Cube()
        >>> mesh_a.copy_from(mesh_b)
        >>> mesh_a == mesh_b
        True

        """
        # Allow child classes to overwrite parent classes
        if not isinstance(self, type(mesh)):
            msg = (
                f'The Input DataSet type {type(mesh)} must be '
                f'compatible with the one being overwritten {type(self)}'
            )
            raise TypeError(msg)
        if deep:
            self.deep_copy(mesh)
        else:
            self.shallow_copy(mesh)
        if is_pyvista_dataset(mesh):
            self.copy_meta_from(mesh, deep=deep)  # type: ignore[ty:invalid-argument-type]

    def cast_to_unstructured_grid(self: Self) -> UnstructuredGrid:
        """Get a new representation of this object as a :class:`~pyvista.UnstructuredGrid`.

        .. note::

            Casting preserves the cell types of the input. This means that any
            :class:`~pyvista.CellType.PIXEL` and :class:`~pyvista.CellType.VOXEL` cells from
            :class:`~pyvista.ImageData` or :class:`~pyvista.RectilinearGrid` are preserved.
            Use :meth:`~pyvista.UnstructuredGridFilters.convert_axis_aligned_cells`
            to convert the cell type for these cases.

        .. versionchanged:: 0.50
            Casting an :class:`~pyvista.ImageData` whose direction matrix is off the axes
            emits an :class:`~pyvista.InvalidMeshWarning`. Downstream computations assume
            these cells are axis-aligned and return incorrect results for them, e.g. a wrong
            :attr:`~pyvista.DataSet.volume`. Use
            :meth:`~pyvista.UnstructuredGridFilters.convert_axis_aligned_cells` instead.

        Returns
        -------
        pyvista.UnstructuredGrid
            Dataset cast into a :class:`pyvista.UnstructuredGrid`.

        Notes
        -----
        The coordinate precision of the input is preserved. This requires
        special handling for datasets with implicit geometry
        (:class:`~pyvista.RectilinearGrid`, :class:`~pyvista.ImageData`). The
        underlying ``vtkAppendFilter`` detects point precision by inspecting the
        input's stored points, but these datasets store their geometry
        implicitly (per-axis coordinates, or origin and spacing) and have no
        such points. The filter would otherwise default to single precision and
        silently downcast double coordinates. A ``RectilinearGrid`` is cast to
        double precision when any of its coordinate arrays is double; an
        ``ImageData`` is always cast to double since its origin and spacing are
        always stored in double precision. See the upstream VTK bug:
        https://gitlab.kitware.com/vtk/vtk/-/work_items/19965

        Examples
        --------
        Cast a :class:`pyvista.PolyData` to a
        :class:`pyvista.UnstructuredGrid`.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> type(mesh)
        <class 'pyvista.core.pointset.PolyData'>
        >>> grid = mesh.cast_to_unstructured_grid()
        >>> type(grid)
        <class 'pyvista.core.pointset.UnstructuredGrid'>

        """
        grid = self._cast_to_unstructured_grid()
        if isinstance(self, pv.ImageData):
            _warn_off_axis_cells(grid, self.index_to_physical_matrix)
        return grid

    def _cast_to_unstructured_grid(self: Self) -> UnstructuredGrid:
        """Cast to an unstructured grid without warning about voxels or pixels off the axes."""
        alg = _vtk.vtkAppendFilter()
        alg.AddInputData(self)
        # vtkAppendFilter falls back to single precision for datasets without
        # explicit points (RectilinearGrid, ImageData) because it infers
        # precision from vtkPointSet.GetPoints(), which is None for these types.
        # Work around the VTK bug by setting output precision explicitly.
        # See https://gitlab.kitware.com/vtk/vtk/-/work_items/19965
        # and https://github.com/pyvista/pyvista/issues/7931
        if isinstance(self, pv.RectilinearGrid):
            input_is_double = any(
                coords.dtype == np.float64 for coords in (self.x, self.y, self.z)
            )
        else:
            input_is_double = isinstance(self, pv.ImageData)
        if input_is_double:
            alg.SetOutputPointsPrecision(_vtk.vtkAlgorithm.DOUBLE_PRECISION)
        _update_alg(alg)
        grid = _get_output(alg, output_type=pv.UnstructuredGrid)
        if isinstance(self, pv.ImageData):
            # Voxels and pixels are only valid along the axes, with their corners along x first
            _align_voxels_and_pixels(grid, self.index_to_physical_matrix)
        return grid

    # fmt: off
    @overload  # PointSet with cell data, which raises
    def cast_to_pointset(self: PointSet, *, pass_cell_data: Literal[True]) -> Never: ...  # type: ignore[mypy:misc]
    @overload  # DataSet
    def cast_to_pointset(self: DataSet, *, pass_cell_data: bool = ...) -> PointSet: ...
    # fmt: on
    def cast_to_pointset(self: Self, *, pass_cell_data: bool = False) -> PointSet:
        """Extract the points of this dataset and return a :class:`pyvista.PointSet`.

        Parameters
        ----------
        pass_cell_data : bool, default: False
            Run the :func:`cell_data_to_point_data()
            <pyvista.DataObjectFilters.cell_data_to_point_data>` filter and pass
            cell data fields to the new pointset.

        Returns
        -------
        pyvista.PointSet
            Dataset cast into a :class:`pyvista.PointSet`.

        Notes
        -----
        This will produce a deep copy of the points and of the point, cell, and
        field data of the original mesh.

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Wavelet()
        >>> pointset = mesh.cast_to_pointset()
        >>> type(pointset)
        <class 'pyvista.core.pointset.PointSet'>

        """
        pset = pv.PointSet()
        pset.points = self.points.copy()
        out = self.cell_data_to_point_data() if pass_cell_data else self
        pset.GetPointData().DeepCopy(out.GetPointData())
        pset.GetFieldData().DeepCopy(self.GetFieldData())
        _copy_active_attributes(self, pset)
        # The scalars of the dataset win over the point scalars copied above
        field, name = out.active_scalars_info
        if field == FieldAssociation.POINT:
            pset.active_scalars_name = name
        return pset

    # fmt: off
    @overload  # PointSet with cell data, which raises
    def cast_to_poly_points(self: PointSet, *, pass_cell_data: Literal[True]) -> Never: ...  # type: ignore[mypy:misc]
    @overload  # DataSet
    def cast_to_poly_points(self: DataSet, *, pass_cell_data: bool = ...) -> PolyData: ...
    # fmt: on
    def cast_to_poly_points(self: Self, *, pass_cell_data: bool = False) -> PolyData:
        """Extract the points of this dataset and return a :class:`pyvista.PolyData`.

        Parameters
        ----------
        pass_cell_data : bool, default: False
            Run the :func:`cell_data_to_point_data()
            <pyvista.DataObjectFilters.cell_data_to_point_data>` filter and pass
            cell data fields to the new pointset.

        Returns
        -------
        pyvista.PolyData
            Dataset cast into a :class:`pyvista.PolyData`.

        Notes
        -----
        This will produce a deep copy of the points and of the point, cell, and
        field data of the original mesh.

        Examples
        --------
        >>> from pyvista import examples
        >>> mesh = examples.load_uniform()
        >>> points = mesh.cast_to_poly_points(pass_cell_data=True)
        >>> type(points)
        <class 'pyvista.core.pointset.PolyData'>
        >>> points.n_arrays
        2
        >>> points.point_data
        pyvista DataSetAttributes
        Association     : POINT
        Active Scalars  : Spatial Point Data
        Active Vectors  : None
        Active Texture  : None
        Active Normals  : None
        Contains arrays :
            Spatial Point Data      float64    (1000,)              SCALARS
        >>> points.cell_data
        pyvista DataSetAttributes
        Association     : CELL
        Active Scalars  : None
        Active Vectors  : None
        Active Texture  : None
        Active Normals  : None
        Contains arrays :
            Spatial Cell Data       float64    (1000,)

        """
        pset = pv.PolyData(self.points.copy())
        if pass_cell_data:
            cell_data = self.copy()
            cell_data.clear_point_data()
            cell_data = cell_data.cell_data_to_point_data()
            pset.GetCellData().DeepCopy(cell_data.GetPointData())
        pset.GetPointData().DeepCopy(self.GetPointData())
        pset.GetFieldData().DeepCopy(self.GetFieldData())
        field, name = self.active_scalars_info
        if field == FieldAssociation.POINT or pass_cell_data:
            pset.active_scalars_name = name
        return pset

    # fmt: off
    # ruff: disable[E501]
    @overload
    def find_closest_point(self: Self, point: Iterable[float], n: Literal[1] = 1) -> int: ...
    @overload
    def find_closest_point(self: Self, point: Iterable[float], n: int = ...) -> NDArray[np.int_]: ...
    # ruff: enable[E501]
    # fmt: on
    def find_closest_point(
        self: Self, point: Iterable[float], n: int = 1
    ) -> int | NDArray[np.int_]:
        """Find index of closest point in this mesh to the given point.

        If wanting to query many points, use a KDTree with scipy or another
        library as those implementations will be easier to work with.

        See: https://github.com/pyvista/pyvista-support/issues/107

        .. warning::

            This filter internally builds and caches a :vtk:`vtkPointLocator`. If the mesh's
            geometry is modified, the cache will no longer be valid.

        Parameters
        ----------
        point : sequence[float]
            Length 3 coordinate of the point to query.

        n : int, optional
            If greater than ``1``, returns the indices of the ``n`` closest
            points.

        Returns
        -------
        int | numpy.ndarray
            Index of the closest point, or indices of the ``n`` closest points.

        See Also
        --------
        DataSet.find_closest_cell
        DataSet.find_containing_cell
        DataSet.find_cells_along_line
        DataSet.find_cells_within_bounds
        DataSet.intersect_with_line
        PolyDataFilters.ray_trace

        Examples
        --------
        Find the index of the closest point to ``(0, 1, 0)``.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> index = mesh.find_closest_point((0, 1, 0))
        >>> index
        239

        Get the coordinate of that point.

        >>> mesh.points[index]
        pyvista_ndarray([-0.05218758,  0.49653167,  0.02706946], dtype=float32)

        """
        if not isinstance(point, (np.ndarray, Sequence)) or len(point) != 3:
            msg = 'Given point must be a length three sequence.'
            raise TypeError(msg)
        if not isinstance(n, int):
            msg = '`n` must be a positive integer.'  # type: ignore[mypy:unreachable]
            raise TypeError(msg)
        if n < 1:
            msg = '`n` must be a positive integer.'
            raise ValueError(msg)

        locator = self._point_locator
        if n > 1:
            id_list = _vtk.vtkIdList()
            locator.FindClosestNPoints(n, point, id_list)  # type: ignore[mypy:arg-type, ty:invalid-argument-type]
            return vtk_id_list_to_array(id_list)
        return locator.FindClosestPoint(point)  # type: ignore[mypy:arg-type, ty:invalid-argument-type]

    # fmt: off
    # ruff: disable[E501]
    @overload
    def find_closest_cell(self: Self, point: Sequence[float] | _VectorSequence, *, return_closest_point: Literal[False] = False) -> int: ...
    @overload
    def find_closest_cell(self: Self, point: Sequence[float] | _VectorSequence, *, return_closest_point: Literal[True]) -> tuple[int, NDArray[np.float64]]: ...
    @overload
    def find_closest_cell(self: Self, point: Sequence[Sequence[float]] | Sequence[Sequence[_NumericScalar]], *, return_closest_point: Literal[False] = False) -> NDArray[np.int_]: ...
    @overload
    def find_closest_cell(self: Self, point: Sequence[Sequence[float]] | Sequence[Sequence[_NumericScalar]], *, return_closest_point: Literal[True]) -> tuple[NDArray[np.int_], NDArray[np.float64]]: ...
    @overload
    def find_closest_cell(self: Self, point: VectorLikeFloat | MatrixLikeFloat, *, return_closest_point: Literal[False] = False) -> int | NDArray[np.int_]: ...
    @overload
    def find_closest_cell(self: Self, point: VectorLikeFloat | MatrixLikeFloat, *, return_closest_point: Literal[True]) -> tuple[int | NDArray[np.int_], NDArray[np.float64]]: ...
    @overload
    def find_closest_cell(self: Self, point: VectorLikeFloat | MatrixLikeFloat, *, return_closest_point: bool = ...) -> int | NDArray[np.int_] | tuple[int | NDArray[np.int_], NDArray[np.float64]]: ...
    # ruff: enable[E501]
    # fmt: on
    def find_closest_cell(
        self: Self,
        point: VectorLikeFloat | MatrixLikeFloat,
        *,
        return_closest_point: bool = False,
    ) -> int | NDArray[np.int_] | tuple[int | NDArray[np.int_], NDArray[np.float64]]:
        """Find index of closest cell in this mesh to the given point.

        .. warning::

            This filter internally builds and caches a :vtk:`vtkStaticCellLocator`. If the mesh's
            geometry is modified, the cache will no longer be valid.

        Parameters
        ----------
        point : VectorLikeFloat | MatrixLikeFloat
            Coordinates of point to query (length 3) or a
            :class:`numpy.ndarray` of ``n`` points with shape ``(n, 3)``.

        return_closest_point : bool, default: False
            If ``True``, the closest point within a mesh cell to that point is
            returned. This is not necessarily the closest nodal point on the
            mesh. Default is ``False``.

        Returns
        -------
        int or numpy.ndarray
            Index or indices of the cell in this mesh that is/are closest
            to the given points.

            .. versionchanged:: 0.35.0
               Inputs of shape ``(1, 3)`` now return a :class:`numpy.ndarray`
               of shape ``(1,)``.

        numpy.ndarray
            Point or points inside a cell of the mesh that is/are closest
            to the given points. Only returned if
            ``return_closest_point=True``.

            .. versionchanged:: 0.35.0
               Inputs of shape ``(1, 3)`` now return a :class:`numpy.ndarray`
               of the same shape.

        Warnings
        --------
        This method may still return a valid cell index even if the point
        contains a value like ``numpy.inf`` or ``numpy.nan``.

        See Also
        --------
        DataSet.find_closest_point
        DataSet.find_containing_cell
        DataSet.find_cells_along_line
        DataSet.find_cells_within_bounds
        DataSet.intersect_with_line
        PolyDataFilters.ray_trace

        Examples
        --------
        Find nearest cell on a sphere centered on the
        origin to the point ``[0.1, 0.2, 0.3]``.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> point = [0.1, 0.2, 0.3]
        >>> index = mesh.find_closest_cell(point)
        >>> index
        338

        Make sure that this cell indeed is the closest to
        ``[0.1, 0.2, 0.3]``.

        >>> import numpy as np
        >>> cell_centers = mesh.cell_centers()
        >>> relative_position = cell_centers.points - point
        >>> distance = np.linalg.norm(relative_position, axis=1)
        >>> np.argmin(distance)
        np.int64(338)

        Find the nearest cells to several random points that
        are centered on the origin.

        >>> points = 2 * np.random.default_rng().random((5000, 3)) - 1
        >>> indices = mesh.find_closest_cell(points)
        >>> indices.shape
        (5000,)

        For the closest cell, find the point inside the cell that is
        closest to the supplied point. The rectangle is a unit square
        with 1 cell and 4 nodal points at the corners in the plane with
        ``z`` normal and ``z=0``. The closest point inside the cell is
        not usually at a nodal point.

        >>> unit_square = pv.Rectangle()
        >>> index, closest_point = unit_square.find_closest_cell(
        ...     [0.25, 0.25, 0.5], return_closest_point=True
        ... )
        >>> closest_point
        array([0.25, 0.25, 0.  ])

        But, the closest point can be a nodal point, although the index of
        that point is not returned. If the closest nodal point by index is
        desired, see :func:`DataSet.find_closest_point`.

        >>> index, closest_point = unit_square.find_closest_cell(
        ...     [1.0, 1.0, 0.5], return_closest_point=True
        ... )
        >>> closest_point
        array([1., 1., 0.])

        """
        point, singular = _coerce_pointslike_arg(point, copy=False)
        locator = self._static_cell_locator
        cell = _vtk.vtkGenericCell()

        closest_cells: list[int] = []
        closest_points: list[list[float]] = []

        for node in point:
            closest_point = [0.0, 0.0, 0.0]
            cell_id = _vtk.mutable(0)
            sub_id = _vtk.mutable(0)
            dist2 = _vtk.mutable(0.0)

            locator.FindClosestPoint(node, closest_point, cell, cell_id, sub_id, dist2)  # type: ignore[mypy:call-overload, ty:invalid-argument-type]
            closest_cells.append(int(cell_id))  # type: ignore[mypy:call-overload, ty:invalid-argument-type]
            closest_points.append(closest_point)

        out_cells: int | NDArray[np.int_] = (
            closest_cells[0] if singular else np.array(closest_cells)
        )
        out_points = np.array(closest_points[0]) if singular else np.array(closest_points)

        if return_closest_point:
            return out_cells, out_points
        return out_cells

    # fmt: off
    # ruff: disable[E501]
    @overload
    def find_containing_cell(self: Self, point: Sequence[float] | _VectorSequence) -> int: ...
    @overload
    def find_containing_cell(self: Self, point: Sequence[Sequence[float]] | Sequence[Sequence[_NumericScalar]]) -> NDArray[np.int_]: ...
    @overload
    def find_containing_cell(self: Self, point: VectorLikeFloat | MatrixLikeFloat) -> int | NDArray[np.int_]: ...
    # ruff: enable[E501]
    # fmt: on
    def find_containing_cell(
        self: Self,
        point: VectorLikeFloat | MatrixLikeFloat,
    ) -> int | NDArray[np.int_]:
        """Find index of a cell that contains the given point.

        .. warning::

            This filter internally builds and caches a :vtk:`vtkStaticCellLocator`. If the mesh's
            geometry is modified, the cache will no longer be valid.

        Parameters
        ----------
        point : VectorLikeFloat | MatrixLikeFloat,
            Coordinates of point to query (length 3) or a
            :class:`numpy.ndarray` of ``n`` points with shape ``(n, 3)``.

        Returns
        -------
        output : int | numpy.ndarray
            Index or indices of the cell in this mesh that contains
            the given point.

            .. versionchanged:: 0.35.0
               Inputs of shape ``(1, 3)`` now return a :class:`numpy.ndarray`
               of shape ``(1,)``.

        See Also
        --------
        DataSet.find_closest_point
        DataSet.find_closest_cell
        DataSet.find_cells_along_line
        DataSet.find_cells_within_bounds
        DataSet.intersect_with_line
        PolyDataFilters.ray_trace

        Examples
        --------
        A unit square with 16 equal sized cells is created and a cell
        containing the point ``[0.3, 0.3, 0.0]`` is found.

        >>> import pyvista as pv
        >>> mesh = pv.ImageData(dimensions=[5, 5, 1], spacing=[1 / 4, 1 / 4, 0])
        >>> mesh
        ImageData...
        >>> mesh.find_containing_cell([0.3, 0.3, 0.0])
        5

        A point outside the mesh domain will return ``-1``.

        >>> mesh.find_containing_cell([0.3, 0.3, 1.0])
        -1

        Find the cells that contain 1000 random points inside the mesh.

        >>> import numpy as np
        >>> points = np.random.default_rng().random((1000, 3))
        >>> indices = mesh.find_containing_cell(points)
        >>> indices.shape
        (1000,)

        """
        points, singular = _coerce_pointslike_arg(point, copy=False)

        locator = self._static_cell_locator
        containing_cells = [locator.FindCell(node) for node in points]
        return containing_cells[0] if singular else np.array(containing_cells)

    # fmt: off
    # ruff: disable[E501]
    @overload  # PointSet, which raises
    def find_cells_along_line(self: PointSet, pointa: VectorLikeFloat, pointb: VectorLikeFloat, tolerance: float | None = ...) -> Never: ...  # type: ignore[mypy:misc]
    @overload  # DataSet
    def find_cells_along_line(self: DataSet, pointa: VectorLikeFloat, pointb: VectorLikeFloat, tolerance: float | None = ...) -> NDArray[np.int_]: ...
    # ruff: enable[E501]
    # fmt: on
    def find_cells_along_line(
        self: Self,
        pointa: VectorLikeFloat,
        pointb: VectorLikeFloat,
        tolerance: float | None = None,
    ) -> NDArray[np.int_]:
        """Find the index of cells whose bounds intersect a line.

        Line is defined from ``pointa`` to ``pointb``.

        .. warning::

            This filter internally builds and caches a :vtk:`vtkStaticCellLocator`. If the mesh's
            geometry is modified, the cache will no longer be valid.

        Parameters
        ----------
        pointa : VectorLikeFloat
            Length 3 coordinate of the start of the line.

        pointb : VectorLikeFloat
            Length 3 coordinate of the end of the line.

        tolerance : float, optional
            The absolute tolerance to use to find cells along line.
            The default value is the epsilon (``eps``) of ``float32`` ``dtype`` using
            :class:`numpy.finfo`.

        Returns
        -------
        numpy.ndarray
            Index or indices of the cells whose bounds intersect
            the line.

        Warnings
        --------
        This method returns cells whose bounds intersect the line.
        This means that the line may not intersect the cell itself.
        To obtain cells that intersect the line, use
        :func:`pyvista.DataSet.find_cells_intersecting_line`.

        See Also
        --------
        DataSet.find_closest_point
        DataSet.find_closest_cell
        DataSet.find_containing_cell
        DataSet.find_cells_within_bounds
        DataSet.find_cells_intersecting_line
        DataSet.intersect_with_line
        PolyDataFilters.ray_trace

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> cell_ids = mesh.find_cells_along_line([0.0, 0, 0], [1.0, 0, 0])
        >>> sorted(cell_ids.tolist())
        [86, 87, 1652, 1653]

        """
        _raise_if_pointset(self)
        if np.array(pointa).size != 3:
            msg = 'Point A must be a length three tuple of floats.'
            raise TypeError(msg)
        if np.array(pointb).size != 3:
            msg = 'Point B must be a length three tuple of floats.'
            raise TypeError(msg)
        if tolerance is None:
            tolerance = float(np.finfo(np.float32).eps)

        id_list = _vtk.vtkIdList()
        self._static_cell_locator.FindCellsAlongLine(
            cast('Sequence[float]', pointa),
            cast('Sequence[float]', pointb),
            tolerance,
            id_list,
        )
        return vtk_id_list_to_array(id_list)

    def find_cells_intersecting_line(
        self: Self,
        pointa: VectorLikeFloat,
        pointb: VectorLikeFloat,
        tolerance: float | None = None,
    ) -> NDArray[np.int_]:
        """Find the index of cells that intersect a line.

        Line is defined from ``pointa`` to ``pointb``.

        .. warning::

            This filter internally builds and caches a :vtk:`vtkStaticCellLocator`. If the mesh's
            geometry is modified, the cache will no longer be valid.

        Parameters
        ----------
        pointa : VectorLikeFloat
            Length 3 coordinate of the start of the line.

        pointb : VectorLikeFloat
            Length 3 coordinate of the end of the line.

        tolerance : float, optional
            The absolute tolerance to use to find cells along line.
            The default value is the epsilon (``eps``) of ``float32`` ``dtype`` using
            :class:`numpy.finfo`.

        Returns
        -------
        numpy.ndarray
            Index or indices of the cells that intersect
            the line.

        See Also
        --------
        DataSet.find_closest_point
        DataSet.find_closest_cell
        DataSet.find_containing_cell
        DataSet.find_cells_within_bounds
        DataSet.find_cells_along_line
        DataSet.intersect_with_line
        PolyDataFilters.ray_trace

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> cell_ids = mesh.find_cells_intersecting_line([0.0, 0, 0], [1.0, 0, 0])
        >>> sorted(cell_ids.tolist())
        [86, 1653]

        """
        return self.intersect_with_line(pointa, pointb, tolerance=tolerance)[1]

    def intersect_with_line(
        self: Self,
        pointa: VectorLikeFloat,
        pointb: VectorLikeFloat,
        *,
        tolerance: float | None = None,
        deduplicate_points: bool = False,
    ) -> tuple[NDArray[np.floating], NDArray[np.int_]]:
        """Locate points and cell ids that intersect a line.

        .. versionadded:: 0.49

        .. warning::

            This filter internally builds and caches a :vtk:`vtkStaticCellLocator`. If the mesh's
            geometry is modified, the cache will no longer be valid.

        Parameters
        ----------
        pointa : VectorLikeFloat
            Length 3 coordinate of the start of the line.

        pointb : VectorLikeFloat
            Length 3 coordinate of the end of the line.

        tolerance : float, optional
            The absolute tolerance to use to find cells along line.
            The default value is the epsilon (``eps``) of ``float32`` ``dtype`` using
            :class:`numpy.finfo`.

        deduplicate_points : bool, default: False
            By default, duplicate intersection points may be returned if an intersection point
            is shared by multiple cells; in this case, the same point is returned for each cell.
            Set this to ``True`` to only return a set of unique intersection points.

        Returns
        -------
        numpy.ndarray, numpy.ndarray
            Tuple of arrays. The first is a 2D float array of intersection points, the second is
            a 1D int array with indices of the cell IDs corresponding to the intersection points.
            The number of intersection points always matches the number of intersection cell ids.

        See Also
        --------
        PolyDataFilters.ray_trace
        DataSet.find_closest_point
        DataSet.find_closest_cell
        DataSet.find_containing_cell
        DataSet.find_cells_within_bounds
        DataSet.find_cells_along_line

        Examples
        --------
        Intersect a line with a surface mesh.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> points, cell_ids = mesh.intersect_with_line([0.0, 0, 0], [1.0, 0, 0])
        >>> points
        array([[0.4992667, 0.       , 0.       ],
               [0.4992667, 0.       , 0.       ]], dtype=float32)

        >>> cell_ids  # doctest:+SKIP
        array([   86, 1653])

        Observe that `two` identical points are returned since two adjacent cells were intersected.
        Use ``deduplicate_points`` to return unique intersection points only.

        >>> points, cell_ids = mesh.intersect_with_line(
        ...     [0.0, 0, 0], [1.0, 0, 0], deduplicate_points=True
        ... )
        >>> points
        array([[0.4992667, 0.       , 0.       ]], dtype=float32)

        >>> cell_ids  # doctest:+SKIP
        array([86])

        Intersect a line with a 3D cell. Here we create a single
        :attr:`~pyvista.CellType.HEXAHEDRON` from :class:`~pyvista.ImageData`.

        >>> mesh = pv.ImageData(dimensions=(2, 2, 2)).convert_axis_aligned_cells()

        Intersecting the cell returns a single intersection point where the line first "hits" the
        cell.

        >>> pointa, pointb = (-1.0, 0.5, 0.5), (1.0, 0.5, 0.5)
        >>> mesh.intersect_with_line(pointa, pointb)
        (array([[0. , 0.5, 0.5]]), array([0]))

        Reversing the point order returns a `different` intersection point on the opposite side
        of the cell.

        >>> mesh.intersect_with_line(pointb, pointa)
        (array([[1. , 0.5, 0.5]]), array([0]))

        Converting the cell to a surface mesh will yield `both` intersections since each face
        is now a separate cell.

        >>> mesh.extract_surface(algorithm=None).intersect_with_line(pointa, pointb)
        (array([[0. , 0.5, 0.5],
               [1. , 0.5, 0.5]]), array([2, 3]))

        An intersection is still found if the line coincides with one of the cell's edges.

        >>> mesh.intersect_with_line((0, 0, 0), (1, 0, 0))
        (array([[0., 0., 0.]]), array([0]))

        Similarly, intersections are found when the line is coincident with planar cells.

        >>> mesh = pv.Plane(i_resolution=2, j_resolution=2)
        >>> mesh.intersect_with_line((0, 0, 0), (1, 0, 0))
        (array([[0., 0., 0.],
               [0., 0., 0.],
               [0., 0., 0.],
               [0., 0., 0.]], dtype=float32), array([0, 1, 2, 3]))

        """
        if (pointa := np.asarray(pointa)).size != 3:
            msg = 'Point A must be a length three tuple of floats.'
            raise TypeError(msg)
        if (pointb := np.asarray(pointb)).size != 3:
            msg = 'Point B must be a length three tuple of floats.'
            raise TypeError(msg)
        if tolerance is None:
            tolerance = float(np.finfo(np.float32).eps)

        # Init output
        id_list = _vtk.vtkIdList()
        points = _vtk.vtkPoints()
        dtype = self.points.dtype
        if dtype == np.float64:
            points.SetDataTypeToDouble()
        else:
            points.SetDataTypeToFloat()

        self._static_cell_locator.IntersectWithLine(
            cast('Sequence[float]', pointa),
            cast('Sequence[float]', pointb),
            tolerance,
            points,
            id_list,
        )
        intersection_points = _vtk.vtk_to_numpy(points.GetData())
        intersection_cells = vtk_id_list_to_array(id_list)
        if intersection_points.size and deduplicate_points:
            _, idx = np.unique(intersection_points, return_index=True, axis=0)
            intersection_points = intersection_points[idx][::-1]
            intersection_cells = intersection_cells[idx][::-1]
        return intersection_points, intersection_cells

    def find_cells_within_bounds(self: Self, bounds: VectorLikeFloat) -> NDArray[np.int_]:
        """Find the index of cells in this mesh within bounds.

        .. warning::

            This filter internally builds and caches a :vtk:`vtkCellTreeLocator`. If the mesh's
            geometry is modified, the cache will no longer be valid.

        Parameters
        ----------
        bounds : VectorLikeFloat
            Bounding box. The form is: ``(x_min, x_max, y_min, y_max, z_min, z_max)``.

        Returns
        -------
        numpy.ndarray
            Indices of the cells whose bounds intersect ``bounds``.

        See Also
        --------
        DataSet.find_closest_point
        DataSet.find_closest_cell
        DataSet.find_containing_cell
        DataSet.find_cells_along_line
        DataSet.intersect_with_line
        PolyDataFilters.ray_trace

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> index = mesh.find_cells_within_bounds([-2.0, 2.0, -2.0, 2.0, -2.0, 2.0])

        """
        if np.array(bounds).size != 6:
            msg = 'Bounds must be a length six tuple of floats.'
            raise TypeError(msg)
        id_list = _vtk.vtkIdList()
        self._cell_tree_locator.FindCellsWithinBounds(
            np.asarray(bounds, dtype=float).tolist(), id_list
        )
        return vtk_id_list_to_array(id_list)

    def get_cell(self: Self, index: int) -> Cell:
        """Return a :class:`pyvista.Cell` object.

        Parameters
        ----------
        index : int
            Cell ID.

        Returns
        -------
        pyvista.Cell
            The i-th :class:`pyvista.Cell`.

        Notes
        -----
        Cells returned from this method are deep copies of the original
        cells. Changing properties (for example, ``points``) will not affect
        the dataset they originated from.

        Examples
        --------
        Get the 0-th cell.

        >>> from pyvista import examples
        >>> mesh = examples.load_airplane()
        >>> cell = mesh.get_cell(0)
        >>> cell
        Cell ...

        Get the point ids of the first cell

        >>> cell.point_ids
        [0, 1, 2]

        Get the point coordinates of the first cell

        >>> cell.points
        array([[897.0,  48.8,  82.3],
               [906.6,  48.8,  80.7],
               [907.5,  55.5,  83.7]])

        For the first cell, get the points associated with the first edge

        >>> cell.edges[0].point_ids
        [0, 1]

        For a Tetrahedron, get the point ids of the last face

        >>> mesh = examples.cells.Tetrahedron()
        >>> cell = mesh.get_cell(0)
        >>> cell.faces[-1].point_ids
        [0, 2, 1]

        """
        # must check bounds, otherwise segfaults (on Linux, 9.2) or returns an empty cell
        if not 0 <= index < self.n_cells:
            msg = f'Invalid index {index} for a dataset with {self.n_cells} cells.'
            raise IndexError(msg)

        # Note: we have to use vtkGenericCell here since
        # GetCell(vtkIdType cellId, vtkGenericCell* cell) is thread-safe,
        # while GetCell(vtkIdType cellId) is not.
        cell = pv.Cell()  # type: ignore[mypy:abstract, ty:abstract-class-instantiation]
        self.GetCell(index, cell)
        cell.SetCellType(self.GetCellType(index))
        return cell

    @property
    def cell(self: Self) -> Iterator[Cell]:
        """A generator that provides an easy way to loop over all cells.

        To access a single cell, use :func:`pyvista.DataSet.get_cell`.

        .. versionchanged:: 0.39.0
            Now returns a generator instead of a list.
            Use ``get_cell(i)`` instead of ``cell[i]``.

        Yields
        ------
        pyvista.Cell

        See Also
        --------
        pyvista.DataSet.get_cell

        Examples
        --------
        Loop over the cells

        >>> import pyvista as pv
        >>> # Create a grid with 9 points and 4 cells
        >>> mesh = pv.ImageData(dimensions=(3, 3, 1))
        >>> for cell in mesh.cell:  # doctest: +SKIP
        ...     cell

        """
        for i in range(self.n_cells):
            yield self.get_cell(i)

    def cell_neighbors(self: Self, ind: int, connections: str = 'points') -> list[int]:
        """Get the cell neighbors of the ind-th cell.

        Concrete implementation of :vtk:`vtkDataSet.GetCellNeighbors`.

        Parameters
        ----------
        ind : int
            Cell ID.

        connections : str, default: "points"
            Describe how the neighbor cells must be connected to the current
            cell to be considered as a neighbor.
            Can be either ``'points'``, ``'edges'`` or ``'faces'``.

        Returns
        -------
        list[int]
            List of neighbor cells IDs for the ind-th cell.

        Warnings
        --------
        For a :class:`pyvista.ExplicitStructuredGrid`, use
        :func:`pyvista.ExplicitStructuredGrid.neighbors`.

        See Also
        --------
        pyvista.DataSet.cell_neighbors_levels

        Examples
        --------
        >>> from pyvista import examples
        >>> mesh = examples.load_airplane()

        Get the neighbor cell ids that have at least one point in common with
        the 0-th cell.

        >>> mesh.cell_neighbors(0, 'points')
        [1, 2, 3, 388, 389, 11, 12, 395, 14, 209, 211, 212]

        Get the neighbor cell ids that have at least one edge in common with
        the 0-th cell.

        >>> mesh.cell_neighbors(0, 'edges')
        [1, 3, 12]

        For unstructured grids with cells of dimension 3 (Tetrahedron for example),
        cell neighbors can be defined using faces.

        >>> mesh = examples.download_tetrahedron()
        >>> mesh.cell_neighbors(0, 'faces')
        [1, 5, 7]

        Show a visual example.

        >>> from functools import partial
        >>> import pyvista as pv
        >>> mesh = pv.Sphere(theta_resolution=10)
        >>>
        >>> pl = pv.Plotter(shape=(1, 2))
        >>> pl.link_views()
        >>> add_point_labels = partial(
        ...     pl.add_point_labels,
        ...     text_color='white',
        ...     font_size=20,
        ...     shape=None,
        ...     show_points=False,
        ... )
        >>>
        >>> for i, connection in enumerate(['points', 'edges']):
        ...     pl.subplot(0, i)
        ...     pl.view_xy()
        ...     _ = pl.add_title(
        ...         f'{connection.capitalize()} neighbors',
        ...         color='red',
        ...         shadow=True,
        ...         font_size=8,
        ...     )
        ...
        ...     # Add current cell
        ...     i_cell = 0
        ...     current_cell = mesh.extract_cells(i_cell)
        ...     _ = pl.add_mesh(current_cell, show_edges=True, color='blue')
        ...     _ = add_point_labels(
        ...         current_cell.cell_centers().points,
        ...         labels=[f'{i_cell}'],
        ...     )
        ...
        ...     # Add neighbors
        ...     ids = mesh.cell_neighbors(i_cell, connection)
        ...     cells = mesh.extract_cells(ids)
        ...     _ = pl.add_mesh(cells, color='red', show_edges=True)
        ...     _ = add_point_labels(
        ...         cells.cell_centers().points,
        ...         labels=[f'{i}' for i in ids],
        ...     )
        ...
        ...     # Add other cells
        ...     ids.append(i_cell)
        ...     others = mesh.extract_cells(ids, invert=True)
        ...     _ = pl.add_mesh(others, show_edges=True)
        >>> pl.show()

        """
        if isinstance(self, _vtk.vtkExplicitStructuredGrid):
            msg = 'For an ExplicitStructuredGrid, use the `neighbors` method'  # type: ignore[mypy:unreachable]
            raise TypeError(msg)

        # Build links as recommended:
        # https://vtk.org/doc/nightly/html/classvtkPolyData.html#adf9caaa01f72972d9a986ba997af0ac7
        if hasattr(self, 'BuildLinks'):
            self.BuildLinks()

        needed = ['points', 'edges', 'faces']
        if connections not in needed:
            msg = f'`connections` must be one of: {needed} (got "{connections}")'
            raise ValueError(msg)

        cell = self.get_cell(ind)

        iterators = {
            'points': cell.point_ids,
            'edges': range(cell.n_edges),
            'faces': range(cell.n_faces),
        }

        def generate_ids(i: int, connections: str) -> _vtk.vtkIdList | None:
            if connections == 'points':
                ids = _vtk.vtkIdList()
                ids.InsertNextId(i)
                return ids
            elif connections == 'edges':
                return cell.get_edge(i).GetPointIds()
            elif connections == 'faces':
                return cell.get_face(i).GetPointIds()
            return None  # pragma: no cover

        neighbors = set()
        for i in iterators[connections]:
            point_ids = generate_ids(i, connections)
            cell_ids = _vtk.vtkIdList()
            self.GetCellNeighbors(ind, point_ids, cell_ids)

            neighbors.update([cell_ids.GetId(i) for i in range(cell_ids.GetNumberOfIds())])

        return list(neighbors)

    def point_neighbors(self: Self, ind: int) -> list[int]:
        """Get the point neighbors of the ind-th point.

        Parameters
        ----------
        ind : int
            Point ID.

        Returns
        -------
        list[int]
            List of neighbor points IDs for the ind-th point.

        See Also
        --------
        pyvista.DataSet.point_neighbors_levels

        Examples
        --------
        Get the point neighbors of the 0-th point.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere(theta_resolution=10)
        >>> mesh.point_neighbors(0)
        [2, 226, 198, 170, 142, 114, 86, 254, 58, 30]

        Plot them.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh, show_edges=True)
        >>>
        >>> # Label the 0-th point
        >>> _ = pl.add_point_labels(
        ...     mesh.points[0], ['0'], text_color='blue', font_size=40
        ... )
        >>>
        >>> # Get the point neighbors and plot them
        >>> neighbors = mesh.point_neighbors(0)
        >>> _ = pl.add_point_labels(
        ...     mesh.points[neighbors],
        ...     labels=[f'{i}' for i in neighbors],
        ...     text_color='red',
        ...     font_size=40,
        ... )
        >>> pl.camera_position = 'xy'
        >>> pl.camera.zoom(7.0)
        >>> pl.show()

        """
        if ind + 1 > self.n_points:
            msg = f'Invalid index {ind} for a dataset with {self.n_points} points.'
            raise IndexError(msg)

        out = []
        for cell in self.point_cell_ids(ind):
            out.extend([i for i in self.get_cell(cell).point_ids if i != ind])
        return list(set(out))

    def point_neighbors_levels(
        self: Self,
        ind: int,
        n_levels: int = 1,
    ) -> Generator[list[int], None, None]:
        """Get consecutive levels of point neighbors.

        Parameters
        ----------
        ind : int
            Point ID.

        n_levels : int, default: 1
            Number of levels to search for point neighbors.
            When equal to 1, it is equivalent to :func:`pyvista.DataSet.point_neighbors`.

        Returns
        -------
        generator[list[[int]]
            A generator of list of neighbor points IDs for the ind-th point.

        See Also
        --------
        pyvista.DataSet.point_neighbors

        Examples
        --------
        Get the point neighbors IDs starting from the 0-th point
        up until the third level.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere(theta_resolution=10)
        >>> pt_nbr_levels = mesh.point_neighbors_levels(0, 3)
        >>> pt_nbr_levels = list(pt_nbr_levels)
        >>> pt_nbr_levels[0]
        [2, 226, 198, 170, 142, 114, 86, 30, 58, 254]
        >>> pt_nbr_levels[1]
        [3, 227, 255, 199, 171, 143, 115, 87, 59, 31]
        >>> pt_nbr_levels[2]
        [256, 32, 4, 228, 200, 172, 144, 116, 88, 60]

        Visualize these points IDs.

        >>> from functools import partial
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh, show_edges=True)
        >>>
        >>> # Define partial function to add point labels
        >>> add_point_labels = partial(
        ...     pl.add_point_labels,
        ...     text_color='white',
        ...     font_size=40,
        ...     point_size=10,
        ...     always_visible=True,
        ... )
        >>>
        >>> # Add the first point label
        >>> _ = add_point_labels(mesh.points[0], labels=['0'], text_color='blue')
        >>>
        >>> # Add the neighbors to the plot
        >>> neighbors = mesh.point_neighbors_levels(0, n_levels=3)
        >>> for i, ids in enumerate(neighbors, start=1):
        ...     _ = add_point_labels(
        ...         mesh.points[ids],
        ...         labels=[f'{i}'] * len(ids),
        ...         text_color='red',
        ...     )
        >>>
        >>> pl.view_xy()
        >>> pl.camera.zoom(4.0)
        >>> pl.show()

        """
        method = self.point_neighbors
        return self._get_levels_neihgbors(ind, n_levels, method)

    def cell_neighbors_levels(
        self: Self,
        ind: int,
        connections: str = 'points',
        n_levels: int = 1,
    ) -> Generator[list[int], None, None]:
        """Get consecutive levels of cell neighbors.

        Parameters
        ----------
        ind : int
            Cell ID.

        connections : str, default: "points"
            Describe how the neighbor cells must be connected to the current
            cell to be considered as a neighbor.
            Can be either ``'points'``, ``'edges'`` or ``'faces'``.

        n_levels : int, default: 1
            Number of levels to search for cell neighbors.
            When equal to 1, it is equivalent to :func:`pyvista.DataSet.cell_neighbors`.

        Returns
        -------
        generator[list[int]]
            A generator of list of cell IDs for each level.

        Warnings
        --------
        For a :class:`pyvista.ExplicitStructuredGrid`, use
        :func:`pyvista.ExplicitStructuredGrid.neighbors`.

        See Also
        --------
        pyvista.DataSet.cell_neighbors

        Examples
        --------
        Get the cell neighbors IDs starting from the 0-th cell
        up until the third level.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere(theta_resolution=10)
        >>> nbr_levels = mesh.cell_neighbors_levels(0, connections='edges', n_levels=3)
        >>> nbr_levels = list(nbr_levels)
        >>> nbr_levels[0]
        [1, 21, 9]
        >>> nbr_levels[1]
        [2, 8, 74, 75, 20, 507]
        >>> nbr_levels[2]
        [128, 129, 3, 453, 7, 77, 23, 506]

        Visualize these cells IDs.

        >>> from functools import partial
        >>> pv.global_theme.color_cycler = [
        ...     'red',
        ...     'green',
        ...     'blue',
        ...     'purple',
        ... ]
        >>> pl = pv.Plotter()
        >>>
        >>> # Define partial function to add point labels
        >>> add_point_labels = partial(
        ...     pl.add_point_labels,
        ...     text_color='white',
        ...     font_size=40,
        ...     shape=None,
        ...     show_points=False,
        ... )
        >>>
        >>> # Add the 0-th cell to the plotter
        >>> cell = mesh.extract_cells(0)
        >>> _ = pl.add_mesh(cell, show_edges=True)
        >>> _ = add_point_labels(cell.cell_centers().points, labels=['0'])
        >>> other_ids = [0]
        >>>
        >>> # Add the neighbors to the plot
        >>> neighbors = mesh.cell_neighbors_levels(0, connections='edges', n_levels=3)
        >>> for i, ids in enumerate(neighbors, start=1):
        ...     cells = mesh.extract_cells(ids)
        ...     _ = pl.add_mesh(cells, show_edges=True)
        ...     _ = add_point_labels(
        ...         cells.cell_centers().points, labels=[f'{i}'] * len(ids)
        ...     )
        ...     other_ids.extend(ids)
        >>>
        >>> # Add the cell IDs that are not neighbors (ie. the rest of the sphere)
        >>> cells = mesh.extract_cells(other_ids, invert=True)
        >>> _ = pl.add_mesh(cells, color='white', show_edges=True)
        >>>
        >>> pl.view_xy()
        >>> pl.camera.zoom(6.0)
        >>> pl.show()

        """
        method = functools.partial(self.cell_neighbors, connections=connections)
        return self._get_levels_neihgbors(ind, n_levels, method)

    def _get_levels_neihgbors(
        self: Self,
        ind: int,
        n_levels: int,
        method: Callable[[Any], Any],
    ) -> Generator[list[int], None, None]:  # numpydoc ignore=PR01,RT01
        """Provide helper method that yields neighbors ids."""
        neighbors = set(method(ind))
        yield list(neighbors)

        # Keep track of visited points or cells
        all_visited = neighbors.copy()
        all_visited.add(ind)

        for _ in range(n_levels - 1):
            # Get the neighbors for the next level.
            new_visited = set()
            for n in neighbors:
                new_neighbors = method(n)
                new_visited.update(new_neighbors)
            neighbors = new_visited

            # Only return the ones that have not been visited yet
            yield list(neighbors.difference(all_visited))
            all_visited.update(neighbors)

    def point_cell_ids(self: Self, ind: int) -> list[int]:
        """Get the cell IDs that use the ind-th point.

        Implements :vtk:`vtkDataSet.GetPointCells`.

        Parameters
        ----------
        ind : int
            Point ID.

        Returns
        -------
        list[int]
            List of cell IDs using the ind-th point.

        Examples
        --------
        Get the cell ids using the 0-th point.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere(theta_resolution=10)
        >>> mesh.point_cell_ids(0)
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

        Plot them.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh, show_edges=True)
        >>>
        >>> # Label the 0-th point
        >>> _ = pl.add_point_labels(
        ...     mesh.points[0], ['0'], text_color='blue', font_size=20
        ... )
        >>>
        >>> # Get the cells ids using the 0-th point
        >>> ids = mesh.point_cell_ids(0)
        >>> cells = mesh.extract_cells(ids)
        >>> _ = pl.add_mesh(cells, color='red', show_edges=True)
        >>> centers = cells.cell_centers().points
        >>> _ = pl.add_point_labels(
        ...     centers,
        ...     labels=[f'{i}' for i in ids],
        ...     text_color='white',
        ...     font_size=20,
        ...     shape=None,
        ...     show_points=False,
        ... )
        >>>
        >>> # Plot the other cells
        >>> others = mesh.extract_cells(
        ...     [i for i in range(mesh.n_cells) if i not in ids]
        ... )
        >>> _ = pl.add_mesh(others, show_edges=True)
        >>>
        >>> pl.camera_position = 'xy'
        >>> pl.camera.zoom(7.0)
        >>> pl.show()

        """
        # Build links as recommended:
        # https://vtk.org/doc/nightly/html/classvtkPolyData.html#adf9caaa01f72972d9a986ba997af0ac7
        if hasattr(self, 'BuildLinks'):
            self.BuildLinks()

        ids = _vtk.vtkIdList()
        self.GetPointCells(ind, ids)
        out = [ids.GetId(i) for i in range(ids.GetNumberOfIds())]
        if (9, 4, 0) <= pv.vtk_version_info < (9, 5, 0):
            # Need to reverse the order
            return out[::-1]
        return out

    # fmt: off
    # ruff: disable[E501]
    @overload  # PointSet, which raises
    def point_is_inside_cell(self: PointSet, ind: int, point: VectorLikeFloat | MatrixLikeFloat) -> Never: ...  # type: ignore[mypy:misc]
    @overload
    def point_is_inside_cell(self: DataSet, ind: int, point: Sequence[float] | _VectorSequence) -> bool: ...
    @overload
    def point_is_inside_cell(self: DataSet, ind: int, point: Sequence[Sequence[float]] | Sequence[Sequence[_NumericScalar]]) -> NDArray[np.bool_]: ...
    @overload
    def point_is_inside_cell(self: DataSet, ind: int, point: VectorLikeFloat | MatrixLikeFloat) -> bool | NDArray[np.bool_]: ...
    # ruff: enable[E501]
    # fmt: on
    def point_is_inside_cell(
        self: Self,
        ind: int,
        point: VectorLikeFloat | MatrixLikeFloat,
    ) -> bool | NDArray[np.bool_]:
        """Return whether one or more points are inside a cell.

        .. versionadded:: 0.35.0

        Parameters
        ----------
        ind : int
            Cell ID.

        point : VectorLikeFloat | MatrixLikeFloat
            Point or points to query if are inside a cell.

        Returns
        -------
        output : bool | numpy.ndarray
            Whether points is/are inside cell. A single ``bool`` is only returned if
            the input point has shape ``(3,)``.

        Examples
        --------
        >>> from pyvista import examples
        >>> mesh = examples.load_hexbeam()
        >>> mesh.get_cell(0).bounds
        BoundsTuple(x_min = 0.0,
                    x_max = 0.5,
                    y_min = 0.0,
                    y_max = 0.5,
                    z_min = 0.0,
                    z_max = 0.5)
        >>> mesh.point_is_inside_cell(0, [0.2, 0.2, 0.2])
        True

        """
        _raise_if_pointset(self)
        if not isinstance(ind, (int, np.integer)):
            msg = f'ind must be an int, got {type(ind)}'  # type: ignore[mypy:unreachable]
            raise TypeError(msg)

        if not 0 <= ind < self.n_cells:
            msg = f'ind must be >= 0 and < {self.n_cells}, got {ind}'
            raise ValueError(msg)

        co_point, singular = _coerce_pointslike_arg(point, copy=False)

        cell = self.GetCell(ind)
        npoints = cell.GetPoints().GetNumberOfPoints()

        closest_point = [0.0, 0.0, 0.0]
        sub_id = _vtk.mutable(0)
        pcoords = [0.0, 0.0, 0.0]
        dist2 = _vtk.mutable(0.0)
        weights = [0.0] * npoints

        in_cell = np.empty(shape=co_point.shape[0], dtype=np.bool_)
        for i, node in enumerate(co_point):
            is_inside = cell.EvaluatePosition(node, closest_point, sub_id, pcoords, dist2, weights)  # type: ignore[mypy:arg-type, ty:invalid-argument-type]
            if not 0 <= is_inside <= 1:
                msg = f'Computational difficulty encountered for point {node} in cell {ind}'
                raise RuntimeError(msg)
            in_cell[i] = bool(is_inside)

        if singular:
            return in_cell[0].item()
        return in_cell

    @property
    def active_texture_coordinates(self: Self) -> pyvista_ndarray | None:
        """Return the active texture coordinates on the points.

        Returns
        -------
        Optional[pyvista_ndarray]
            Active texture coordinates on the points.

        Examples
        --------
        Return the active texture coordinates from the globe example.

        >>> from pyvista import examples
        >>> globe = examples.load_globe()
        >>> globe.active_texture_coordinates
        pyvista_ndarray([[0.        , 0.        ],
                         [0.        , 0.07142857],
                         [0.        , 0.14285714],
                         ...,
                         [1.        , 0.85714286],
                         [1.        , 0.92857143],
                         [1.        , 1.        ]], shape=(540, 2))

        """
        return self.point_data.active_texture_coordinates

    @active_texture_coordinates.setter
    def active_texture_coordinates(
        self: Self,
        texture_coordinates: NDArray[np.floating],
    ) -> None:
        """Set the active texture coordinates on the points.

        Parameters
        ----------
        texture_coordinates : np.ndarray
            Active texture coordinates on the points.

        """
        self.point_data.active_texture_coordinates = texture_coordinates

    @property
    def is_empty(self) -> bool:  # numpydoc ignore=RT01
        """Return ``True`` if there are no points.

        .. versionadded:: 0.45

        Examples
        --------
        >>> import pyvista as pv
        >>> mesh = pv.PolyData()
        >>> mesh.is_empty
        True

        >>> mesh = pv.Sphere()
        >>> mesh.is_empty
        False

        """
        return self.n_points == 0 and self.n_cells == 0

    @property
    def dimensionality(self) -> _Dimensionality:
        """Return the number of spatial dimensions spanned by this dataset's points.

        This is equivalent to computing the matrix rank of the points.

        .. versionchanged:: 0.47

            This property is now generalized for all datasets. Previously, it was only available
            for datasets with a ``dimensions`` property.

        Notes
        -----
        :attr:`dimensionality`:

        - ranges from ``0`` to ``3`` for all mesh types.
        - is equivalent to :attr:`max_cell_dimensionality` and :attr:`min_cell_dimensionality`
          for gridded data types :class:`~pyvista.ImageData` and :class:`~pyvista.RectilinearGrid`.

        Returns
        -------
        int
            The dimensionality of the dataset.

        See Also
        --------
        max_cell_dimensionality, min_cell_dimensionality

        Examples
        --------
        A single point has ``0`` dimensionality.

        >>> import pyvista as pv
        >>> mesh = pv.PointSet([[0.0, 0.0, 0.0]])
        >>> mesh.dimensionality
        0

        With two points, the dimensionality is ``1``.

        >>> mesh = pv.PointSet([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        >>> mesh.dimensionality
        1

        Two-dimensional :class:`~pyvista.ImageData` (that is, where one of its dimensions is
        one) has a dimensionality of ``2``.

        >>> mesh = pv.ImageData(dimensions=(100, 100, 1))
        >>> mesh.dimensionality
        2

        A :func:`~pyvista.Plane` also has dimensionality of ``2``, even if it's arbitrarily
        rotated in space.

        >>> mesh = pv.Plane().rotate_vector((1, 2, 3), 30)
        >>> mesh.dimensionality
        2

        A :func:`~pyvista.Cube` has a dimensionality of 3.

        >>> mesh = pv.Cube()
        >>> mesh.dimensionality
        3

        """
        if self.n_points == 0:
            return 0
        elif isinstance(self, pv.Grid):
            # Fast path for gridded types
            return self.max_cell_dimensionality

        # Align points first to make rank computation more robust
        aligned_points = self.align_xyz().points
        return int(np.linalg.matrix_rank(aligned_points))  # type: ignore[mypy:return-value, ty:invalid-explicit-return]

    @property
    def max_cell_dimensionality(self: Self) -> _Dimensionality:
        """Return the maximum spatial dimensionality of all cells in this mesh.

        .. versionadded:: 0.47

        Notes
        -----
        :attr:`max_cell_dimensionality`:

        - is always ``0`` for :class:`~pyvista.PointSet`
        - ranges from ``0`` to ``2`` for :class:`~pyvista.PolyData`.
        - ranges from ``0`` to ``3`` for all other mesh types.
        - is equivalent to :attr:`dimensionality` for gridded data types
          :class:`~pyvista.ImageData` and :class:`~pyvista.RectilinearGrid`.

        See Also
        --------
        min_cell_dimensionality, dimensionality, distinct_cell_types

        Returns
        -------
        int
            The maximum dimensionality of the dataset's cells.

        Examples
        --------
        :class:`~pyvista.PointSet` has no cells, so its :attr:`max_cell_dimensionality` is always
        ``0``.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> mesh = pv.Sphere().cast_to_pointset()
        >>> mesh.max_cell_dimensionality
        0

        A :class:`~pyvista.PolyData` surface mesh with 2D polygonal cells such as
        :func:`~pyvista.Sphere` has max cell dimensionality of ``2``.

        >>> mesh = pv.Sphere()
        >>> mesh.max_cell_dimensionality
        2

        Since there are no 1D :attr:`~pyvista.CellType.LINE` or 0D
        :attr:`~pyvista.CellType.VERTEX` cells, the :attr:`min_cell_dimensionality` is also ``2``
        in this case.

        >>> mesh.min_cell_dimensionality
        2

        A :class:`~pyvista.UnstructuredGrid` with 3D cells such as :func:`~pyvista.SolidSphere`
        has max and min cell dimensionality of ``3``.

        >>> mesh = pv.SolidSphere()
        >>> mesh.max_cell_dimensionality
        3
        >>> mesh.min_cell_dimensionality
        3

        A :func:`~pyvista.Line` or :func:`~pyvista.Spline` with 1D cells has a max and min
        cell dimensionality of ``1``.

        >>> mesh = pv.Line([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        >>> mesh.max_cell_dimensionality
        1
        >>> mesh.min_cell_dimensionality
        1

        A curvilinear :class:`~pyvista.StructuredGrid` such as the one from
        :func:`~pyvista.examples.downloads.download_wavy` has 2D cells.

        >>> mesh = examples.download_wavy()[0]
        >>> mesh.max_cell_dimensionality
        2
        >>> mesh.min_cell_dimensionality
        2

        But it has a spatial :attr:`dimensionality` of ``3`` since its points span three
        dimensions.

        >>> mesh.dimensionality
        3

        The dimensionality can vary if there are mixed cell types. For example, load
        :func:`~pyvista.examples.downloads.download_prostar`.

        >>> mesh = examples.download_prostar()
        >>> sorted(mesh.distinct_cell_types)  # doctest:+NORMALIZE_WHITESPACE
        [<CellType.VERTEX: 1>, <CellType.LINE: 3>, <CellType.TRIANGLE: 5>, <CellType.POLYGON: 7>,
         <CellType.QUAD: 9>, <CellType.TETRA: 10>, <CellType.HEXAHEDRON: 12>, <CellType.WEDGE: 13>,
         <CellType.PYRAMID: 14>, <CellType.POLYHEDRON: 42>]

        There are 3D volumetric cells, so the max dimensionality is ``3``.

        >>> mesh.max_cell_dimensionality
        3

        And since there are :attr:`~pyvista.CellType.VERTEX` cells its
        :attr:`min_cell_dimensionality` is ``0``.

        >>> mesh.min_cell_dimensionality
        0

        """
        if pv.vtk_version_info < (9, 4, 0):
            return max(self._distinct_cell_dimensions)
        return self.GetMaxSpatialDimension()  # type: ignore[mypy:return-value, ty:invalid-explicit-return]

    @property
    def min_cell_dimensionality(self) -> _Dimensionality:
        """Get the minimum spatial dimensionality of all cells in this mesh.

        .. versionadded:: 0.47

        Notes
        -----
        :attr:`min_cell_dimensionality`:

        - is always ``0`` for :class:`~pyvista.PointSet`
        - ranges from ``0`` to ``2`` for :class:`~pyvista.PolyData`.
        - ranges from ``0`` to ``3`` for all other mesh types.
        - is equivalent to :attr:`dimensionality` for gridded data types
          :class:`~pyvista.ImageData` and :class:`~pyvista.RectilinearGrid`.

        See Also
        --------
        max_cell_dimensionality, dimensionality, distinct_cell_types

        Returns
        -------
        int
            The minimum dimensionality of the dataset's cells.

        Examples
        --------
        Show the max and min cell dimensionality of a :attr:`~pyvista.CellType.LINE` cell and
        :attr:`~pyvista.CellType.TRIANGLE` cell.

        >>> from pyvista.examples import cells
        >>> line = cells.Line()
        >>> line.max_cell_dimensionality
        1
        >>> line.min_cell_dimensionality
        1

        >>> tri = cells.Triangle()
        >>> tri.max_cell_dimensionality
        2
        >>> tri.min_cell_dimensionality
        2

        Merge the two cells and show the max and min cell dimensionality.

        >>> merged = line + tri
        >>> merged.max_cell_dimensionality
        2
        >>> merged.min_cell_dimensionality
        1

        """
        if self.n_cells == 0:
            # GetMinSpatialDimension returns 3 by default for meshes with no cells, which is odd
            # because then we have min_cell_dimensionality > max_cell_dimensionality
            return 0
        if pv.vtk_version_info < (9, 5, 0):
            return min(self._distinct_cell_dimensions)
        return self.GetMinSpatialDimension()  # type: ignore[mypy:return-value, ty:invalid-explicit-return]

    @property
    def _has_hidden_cells(self) -> bool:
        """Return True if any cells are hidden via the ghost cell array."""
        name = _vtk.vtkDataSetAttributes.GhostArrayName()
        if name not in self.cell_data:
            return False
        return bool(np.any(self.cell_data[name] == _vtk.vtkDataSetAttributes.HIDDENCELL))

    @property
    def _distinct_cell_dimensions(self) -> set[_Dimensionality]:
        """Compute distinct dimensions of cells. Only needed for legacy vtk < 9.5."""
        if self.n_cells == 0:
            return {0}
        elif isinstance(self, _StructuredDataMixin):
            if self._has_hidden_cells:
                return {cell_type.dimension for cell_type in self.distinct_cell_types}
            dims = np.array(self.dimensions)
            return {int(3 - (dims == 1).sum())}  # type: ignore[mypy:arg-type, ty:invalid-explicit-return]
        elif isinstance(self, pv.PolyData):
            distinct_dimensions = set()
            if self.n_faces > 0 or self.n_strips > 0:
                distinct_dimensions.add(2)
            if self.n_lines > 0:
                distinct_dimensions.add(1)
            if self.n_verts > 0:
                distinct_dimensions.add(0)
            return distinct_dimensions  # type: ignore[mypy:return-value]
        elif isinstance(self, pv.UnstructuredGrid):
            distinct_dimensions = set()
            for cell_type in self.distinct_cell_types:
                distinct_dimensions.add(cell_type.dimension)
            return distinct_dimensions  # type: ignore[mypy:return-value]
        msg = f'Unexpected mesh type {type(self)}'
        raise RuntimeError(msg)

    @property
    def distinct_cell_types(self) -> set[CellType]:
        """Return the set of distinct cell types in this dataset.

        The set contains :class:`~pyvista.CellType` values corresponding to the
        :attr:`pyvista.Cell.type` of each distinct cell in the dataset.

        .. warning::
            Computing distinct cell types can be very slow for complex meshes with VTK version
            less than 9.6.

        .. versionadded:: 0.47

        Returns
        -------
        set[CellType]
            Set of :class:`~pyvista.CellType` values.

        See Also
        --------
        min_cell_dimensionality
        max_cell_dimensionality
        pyvista.UnstructuredGrid.celltypes

        Examples
        --------
        Load a mesh with linear :attr:`pyvista.CellType.HEXAHEDRON` cells.

        >>> from pyvista import examples
        >>> hex_beam = examples.load_hexbeam()
        >>> hex_beam.distinct_cell_types
        {<CellType.HEXAHEDRON: 12>}

        Load a mesh with mixed cells.

        >>> mesh = examples.download_cow()
        >>> sorted(mesh.distinct_cell_types)
        [<CellType.TRIANGLE: 5>, <CellType.POLYGON: 7>, <CellType.QUAD: 9>]

        Load 2D image.

        >>> mesh = examples.load_logo()
        >>> mesh.distinct_cell_types
        {<CellType.PIXEL: 8>}

        """
        if self.n_cells == 0:
            return set()
        has_hidden_cells = self._has_hidden_cells
        # Checked outside the mixin branch, where mypy cannot narrow to Grid
        is_grid = isinstance(self, pv.Grid)
        if isinstance(self, _StructuredDataMixin) and not has_hidden_cells:
            # Fast path for structured data without hidden/ghost cells
            cell_dimension = next(iter(self._distinct_cell_dimensions))
            if is_grid:
                mapping = {
                    0: pv.CellType.VERTEX,
                    1: pv.CellType.LINE,
                    2: pv.CellType.PIXEL,
                    3: pv.CellType.VOXEL,
                }
            else:
                mapping = {
                    0: pv.CellType.VERTEX,
                    1: pv.CellType.LINE,
                    2: pv.CellType.QUAD,
                    3: pv.CellType.HEXAHEDRON,
                }
            return {mapping[cell_dimension]}

        if hasattr(self, 'GetDistinctCellTypes'):
            types = _vtk.vtkCellTypes()
            self.GetDistinctCellTypes(types)
            types_array = _vtk.vtk_to_numpy(types.GetCellTypesArray())
        elif hasattr(self, 'GetCellTypesArray'):
            types_array = _vtk.vtk_to_numpy(self.GetCellTypesArray())
        else:
            grid = (
                self if isinstance(self, pv.UnstructuredGrid) else self.cast_to_unstructured_grid()
            )
            types_array = np.unique(grid.celltypes)
        distinct_types = {pv.CellType(cell_num) for cell_num in types_array}
        if has_hidden_cells:
            # Casting to an unstructured grid (or VTK's own type-collection methods, depending
            # on version) doesn't reliably preserve hidden cells as `EMPTY_CELL`, so add it
            # explicitly whenever the ghost-cell array marks any cells as hidden.
            distinct_types.add(pv.CellType.EMPTY_CELL)
        return distinct_types

    @property
    def has_nonlinear_cells(self) -> bool:  # numpydoc ignore=RT01
        """Return True if the mesh contains any non-linear cells.

        .. note::
            Only :class:`~pyvista.UnstructuredGrid` can have non-linear cells. This property is
            therefore always False for all other dataset types.

        .. warning::
            Checking for non-linear cells can be very slow for complex meshes with VTK version
            less than 9.6.

        .. versionadded:: 0.47

        Examples
        --------
        >>> from pyvista import examples
        >>> mesh = examples.cells.Hexahedron()
        >>> mesh.has_nonlinear_cells
        False

        >>> mesh = examples.cells.QuadraticHexahedron()
        >>> mesh.has_nonlinear_cells
        True

        """
        if not isinstance(self, pv.UnstructuredGrid):
            return False
        return not all(celltype.is_linear for celltype in self.distinct_cell_types)

    @property
    def bounding_sphere(self) -> tuple[float, tuple[float, float, float]]:
        """Compute the radius and center of a bounding sphere.

        The sphere is exact for meshes with 4 points or less, and is otherwise approximated
        using Ritter's algorithm. Returns NaN values if there are no points.

        Uses :vtk:`vtkCell.ComputeBoundingSphere` internally for the computation.

        .. versionadded:: 0.48

        Returns
        -------
        float, tuple
            Sphere radius as a float and center as a tuple of floats.

        Examples
        --------
        Get the bounding sphere geometry of a mesh.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> mesh = examples.load_airplane()
        >>> radius, center = mesh.bounding_sphere

        Create a sphere and plot it along with the original mesh.

        >>> sphere = pv.Icosphere(radius=radius, center=center)
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh)
        >>> _ = pl.add_mesh(sphere, style='wireframe', color='black')
        >>> pl.view_xy()
        >>> pl.camera.zoom(1.5)
        >>> pl.show()

        """
        # Create grid with a single POLY_VERTEX cell containing all the points
        n_points = self.n_points
        cells = np.hstack([[n_points], np.arange(n_points)])
        celltypes = np.array([pv.CellType.POLY_VERTEX], dtype=np.uint8)
        grid = pv.UnstructuredGrid(cells, celltypes, self.points)

        # Compute radius and center of the cell
        center = [0.0, 0.0, 0.0]
        r2 = grid.GetCell(0).ComputeBoundingSphere(center)
        return float(r2**0.5), (center[0], center[1], center[2])

    @functools.cached_property
    def _static_cell_locator(self) -> _vtk.vtkStaticCellLocator:  # numpydoc ignore=RT01
        """Return the pre-built locator for this dataset."""
        return _build_locator(self, _vtk.vtkStaticCellLocator)

    @functools.cached_property
    def _cell_tree_locator(self) -> _vtk.vtkCellTreeLocator:  # numpydoc ignore=RT01
        """Return the pre-built locator for this dataset."""
        return _build_locator(self, _vtk.vtkCellTreeLocator)

    @functools.cached_property
    def _point_locator(self) -> _vtk.vtkPointLocator:  # numpydoc ignore=RT01
        """Return the pre-built locator for this dataset."""
        return _build_locator(self, _vtk.vtkPointLocator)

    @functools.cached_property
    def _obb_tree(self) -> _vtk.vtkOBBTree:  # numpydoc ignore=RT01
        """Return the pre-built locator for this dataset."""
        msg = (
            'The obbTree property is deprecated. This property is primarily for internal use only,'
            '\nand the vtkOBBTree locator does not reliably find intersections in some cases.'
        )
        warn_external(msg, PyVistaDeprecationWarning)
        # Deprecated in 0.49, remove in 0.52
        if pv.version_info >= (0, 52):  # pragma: no cover
            msg = 'Remove PolyData.obbTree and DataSet._obb_tree properties.'
            raise RuntimeError(msg)
        return _build_locator(self, _vtk.vtkOBBTree)


_LocatorType = TypeVar('_LocatorType', bound=_vtk.vtkLocator)


def _build_locator(mesh: DataSet, locator: type[_LocatorType]) -> _LocatorType:
    if issubclass(locator, _vtk.vtkAbstractPointLocator):
        if mesh.n_points < 1:
            msg = f'Building {locator.__name__} requires a dataset with points.'
            raise ValueError(msg)
    elif mesh.n_points < 1 or mesh.n_cells < 1:
        msg = f'Building {locator.__name__} requires a dataset with points and cells.'
        raise ValueError(msg)
    instance = locator()
    instance.SetDataSet(mesh)
    instance.BuildLocator()
    return instance
