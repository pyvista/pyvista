"""Filters module with a class to manage filters/algorithms for polydata datasets."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING
from typing import Literal
from typing import cast
from typing import get_args
from typing import overload

import numpy as np
import pyvista_validation as _validation

import pyvista as pv
from pyvista import _vtk
from pyvista._version import _is_deprecation_due
from pyvista._warn_external import warn_external
from pyvista.core.errors import DeprecationError
from pyvista.core.errors import MissingDataError
from pyvista.core.errors import NotAllTrianglesError
from pyvista.core.errors import PyVistaDeprecationWarning
from pyvista.core.errors import PyVistaFutureWarning
from pyvista.core.filters import _get_output
from pyvista.core.filters import _update_alg
from pyvista.core.filters.data_object import _copy_active_attributes
from pyvista.core.filters.data_set import DataSetFilters
from pyvista.core.filters.data_set import _AdjacentCellsModeOptions
from pyvista.core.utilities._strip import _StripTrace
from pyvista.core.utilities.arrays import CellLiteral
from pyvista.core.utilities.arrays import FieldAssociation
from pyvista.core.utilities.arrays import PointLiteral
from pyvista.core.utilities.arrays import get_array
from pyvista.core.utilities.arrays import get_array_association
from pyvista.core.utilities.arrays import set_default_active_scalars
from pyvista.core.utilities.arrays import vtk_id_list_to_array
from pyvista.core.utilities.helpers import _NormalsLiteral
from pyvista.core.utilities.helpers import _validate_plane_origin_and_normal
from pyvista.core.utilities.helpers import generate_plane
from pyvista.core.utilities.helpers import wrap
from pyvista.core.utilities.misc import _LINE_STYLE_PATTERNS
from pyvista.core.utilities.misc import _resolve_line_style
from pyvista.core.utilities.misc import abstract_class
from pyvista.core.utilities.misc import assert_empty_kwargs

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence
    from typing import Any

    from numpy.typing import NDArray

    from pyvista import DataSet
    from pyvista import DataSetAttributes
    from pyvista import MultiBlock
    from pyvista import PolyData
    from pyvista import UnstructuredGrid
    from pyvista.core._typing_core import LineStyle
    from pyvista.core._typing_core import MatrixLikeFloat
    from pyvista.core._typing_core import VectorLikeBool
    from pyvista.core._typing_core import VectorLikeFloat
    from pyvista.core._typing_core import VectorLikeInt
    from pyvista.core._typing_core._dataset_types import _PolyDataType
    from pyvista.plotting._typing import ColorLike
    from pyvista.plotting.plotter import _ShowReturnType

_BooleanOperationOptions = Literal['union', 'intersection', 'difference']
_CurvatureOptions = Literal['mean', 'gaussian', 'maximum', 'minimum']
_BandedScalarModeOptions = Literal['value', 'index']
_SubdivisionFilterOptions = Literal['butterfly', 'loop', 'linear']
# VTK numbers each strategy in the order the options are listed here
_ExtrusionOptions = Literal['boundary_edges', 'all_edges']
_CappingOptions = Literal[
    'intersection', 'minimum_distance', 'maximum_distance', 'average_distance'
]
_BinnedPointGenerationOptions = Literal['bin_points', 'bin_centers', 'bin_averages']
_PROBE_BINS = 2**17
_MAX_BINS = 2**28  # VTK holds about 4 bytes per bin
_MAX_BIN_PASSES = 8


def _bin_to_target(
    sizes: NDArray[np.float64],
    target: int,
    binned: Callable[..., PolyData],
    *,
    progress_bar: bool,
) -> PolyData:
    """Return the binned mesh closest to ``target`` points from a few grid sizes.

    The search adjusts the edge length of cubic bins rather than the number of
    divisions, so every axis is resolved at the same scale.
    """
    # Axes with no extent always get a single division
    spanned = sizes[sizes > 0]
    if spanned.size == 0:
        return binned(np.ones(3, dtype=int), progress_bar=progress_bar)
    # First guess: _PROBE_BINS cubic bins filling the volume of the spanned axes
    edge = float((np.prod(spanned) / _PROBE_BINS) ** (1 / spanned.size))
    best: PolyData | None = None
    # Edge length and point count of the previous pass, to measure the growth rate
    last: tuple[float, int] | None = None
    for _ in range(_MAX_BIN_PASSES):
        divisions = np.maximum(np.round(sizes / edge), 1)
        # Memory is one integer per bin, so shrink every divided axis evenly to fit
        excess = np.prod(divisions) / _MAX_BINS
        capped = excess > 1
        if capped:
            shrink = excess ** (1 / np.count_nonzero(divisions > 1))
            divisions = np.maximum(np.floor(divisions / shrink), 1)
        mesh = binned(divisions.astype(int), progress_bar=progress_bar)
        n_points = mesh.n_points
        if best is None or abs(n_points - target) < abs(best.n_points - target):
            best = mesh
        # Stop when close enough, or when the grid can get no finer or no coarser
        if (
            abs(n_points - target) <= 0.05 * target
            or (capped and n_points < target)
            or (n_points > target and (divisions == 1).all())
        ):
            break
        # Every triangle collapsed, so there is no count to scale from yet
        if n_points == 0:
            edge /= 4
            continue
        # Points grow as edge ** -exponent: about 2 for a sheet, up to 3 for nested shells
        exponent = 2.0
        if last is not None and last[1] not in (0, n_points) and last[0] != edge:
            exponent = float(np.clip(np.log(n_points / last[1]) / np.log(last[0] / edge), 1, 3))
        last = (edge, n_points)
        # Scale the edge so the next pass predicts the target
        edge *= (n_points / target) ** (1 / exponent)
    return cast('PolyData', best)  # type: ignore[ty:redundant-cast]


def _check_all_triangles(*meshes: PolyData, operation: str) -> None:
    """Raise :class:`~pyvista.NotAllTrianglesError` unless every mesh is all triangles."""
    if not all(mesh.is_all_triangles for mesh in meshes):
        msg = (
            f'Input mesh for {operation} must be all triangles. Use `triangulate()` for '
            'polygons and strips, and remove lines and vertices.'
        )
        raise NotAllTrianglesError(msg)


@abstract_class
class PolyDataFilters(DataSetFilters):
    """An internal class to manage filters/algorithms for polydata datasets."""

    def edge_mask(  # type: ignore[misc]
        self: PolyData, angle: float, *, progress_bar: bool = False
    ) -> NDArray[np.bool_]:
        """Return a mask of the points of a surface mesh with a surface angle greater than angle.

        Parameters
        ----------
        angle : float
            Angle to consider an edge.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        numpy.ndarray
            Mask of points with an angle greater than ``angle``.

        Examples
        --------
        Plot the mask of points that exceed 45 degrees.

        >>> import pyvista as pv
        >>> mesh = pv.Cube().triangulate().subdivide(4)
        >>> mask = mesh.edge_mask(45)
        >>> mesh.plot(scalars=mask)

        Show the array of masked points.

        >>> mask  # doctest:+SKIP
        array([ True,  True,  True, ..., False, False, False])

        """
        # Track the point indices on a shallow copy to leave the input unchanged
        poly_data = self.copy(deep=False)
        poly_data.copy_meta_from(self, deep=True)
        poly_data.point_data['point_ind'] = np.arange(poly_data.n_points)
        featureEdges = _vtk.vtkFeatureEdges()
        featureEdges.SetInputData(poly_data)
        featureEdges.FeatureEdgesOn()
        featureEdges.BoundaryEdgesOff()
        featureEdges.NonManifoldEdgesOff()
        featureEdges.ManifoldEdgesOff()
        featureEdges.SetFeatureAngle(angle)
        _update_alg(featureEdges, progress_bar=progress_bar, message='Computing Edges')
        edges = _get_output(featureEdges, output_type=pv.PolyData)
        orig_id = edges.point_data['point_ind']

        return np.isin(poly_data.point_data['point_ind'], orig_id, assume_unique=True)

    def _boolean(  # type: ignore[misc]
        self: PolyData,
        btype: _BooleanOperationOptions,
        other_mesh: PolyData,
        *,
        tolerance: float,
        progress_bar: bool = False,
    ) -> PolyData:
        """Perform boolean operation."""
        _validation.check_contains(
            get_args(_BooleanOperationOptions), must_contain=btype, name='btype'
        )
        _validation.check_instance(other_mesh, pv.PolyData, name='Input mesh')
        if self.n_points == other_mesh.n_points and np.allclose(self.points, other_mesh.points):
            msg = (
                'The input mesh contains identical points to the surface being operated on. '
                'Unable to perform boolean operations on an identical surface.'
            )
            raise ValueError(msg)
        _check_all_triangles(self, other_mesh, operation='boolean operations')

        bfilter = _vtk.vtkBooleanOperationPolyDataFilter()
        if btype == 'union':
            bfilter.SetOperationToUnion()
        elif btype == 'intersection':
            bfilter.SetOperationToIntersection()
        else:
            bfilter.SetOperationToDifference()
        bfilter.SetInputData(0, self)
        bfilter.SetInputData(1, other_mesh)
        bfilter.ReorientDifferenceCellsOn()  # this is already default
        bfilter.SetTolerance(tolerance)
        _update_alg(bfilter, progress_bar=progress_bar, message='Performing Boolean Operation')

        return _get_output(bfilter, output_type=pv.PolyData)

    def boolean_union(  # type: ignore[misc]
        self: PolyData,
        other_mesh: PolyData,
        *,
        tolerance: float = 1e-5,
        progress_bar: bool = False,
    ) -> PolyData:
        """Perform a boolean union operation on two meshes.

        Essentially, boolean union, difference, and intersection are
        all the same operation. Just different parts of the objects
        are kept at the end.

        The union of two manifold meshes ``A`` and ``B`` is the mesh
        which is in ``A``, in ``B``, or in both ``A`` and ``B``.

        .. note::
           If your boolean operations don't react the way you think they
           should (that is, the wrong parts disappear), one of your meshes
           probably has its normals pointing inward. Use
           :func:`PolyDataFilters.plot_normals` to visualize the
           normals.

        .. note::
           The behavior of this filter varies from the
           :func:`PolyDataFilters.merge` filter. This filter attempts
           to create a manifold mesh and will not include internal
           surfaces when two meshes overlap.

        .. note::
           Both meshes must be composed of all triangles. Check with
           :attr:`PolyData.is_all_triangles` and convert with
           :func:`PolyDataFilters.triangulate`.

        .. versionchanged:: 0.32.0
           Behavior changed to match default VTK behavior.

        .. versionchanged:: 0.45.0
           Define ``|`` operator to perform boolean union.

        Parameters
        ----------
        other_mesh : pyvista.PolyData
            Mesh operating on the source mesh.

        tolerance : float, tolerance: 1e-5
            Tolerance used to determine when a point's absolute
            distance is considered to be zero.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            The result of the boolean operation.

        Examples
        --------
        Demonstrate a boolean union with two spheres. Note how the
        final mesh includes both spheres.

        >>> import pyvista as pv
        >>> sphere_a = pv.Sphere()
        >>> sphere_b = pv.Sphere(center=(0.5, 0, 0))
        >>> result = sphere_a | sphere_b
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(sphere_a, color='r', style='wireframe', line_width=3)
        >>> _ = pl.add_mesh(sphere_b, color='b', style='wireframe', line_width=3)
        >>> _ = pl.add_mesh(result, color='lightblue')
        >>> pl.camera_position = 'xz'
        >>> pl.show()

        See :ref:`boolean_operations_example` for more examples using this filter.

        """
        return self._boolean('union', other_mesh, tolerance=tolerance, progress_bar=progress_bar)

    def boolean_intersection(  # type: ignore[misc]
        self: PolyData,
        other_mesh: PolyData,
        *,
        tolerance: float = 1e-5,
        progress_bar: bool = False,
    ) -> PolyData:
        """Perform a boolean intersection operation on two meshes.

        Essentially, boolean union, difference, and intersection are
        all the same operation. Just different parts of the objects
        are kept at the end.

        The intersection of two manifold meshes ``A`` and ``B`` is the mesh
        which is the volume of ``A`` that is also in ``B``.

        .. note::
           If your boolean operations don't react the way you think they
           should (that is, the wrong parts disappear), one of your meshes
           probably has its normals pointing inward. Use
           :func:`PolyDataFilters.plot_normals` to visualize the
           normals.

        .. note::
           This method returns the "volume" intersection between two
           meshes whereas the :func:`PolyDataFilters.intersection`
           filter returns the surface intersection between two meshes
           (which often resolves as a line).


        .. note::
           Both meshes must be composed of all triangles. Check with
           :attr:`PolyData.is_all_triangles` and convert with
           :func:`PolyDataFilters.triangulate`.

        .. versionadded:: 0.32.0

        .. versionchanged:: 0.45.0
           Define ``&`` operator to perform boolean intersection.

        Parameters
        ----------
        other_mesh : pyvista.PolyData
            Mesh operating on the source mesh.

        tolerance : float, default: 1e-5
            Tolerance used to determine when a point's absolute
            distance is considered to be zero.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            The result of the boolean operation.

        Examples
        --------
        Demonstrate a boolean intersection with two spheres. Note how
        the final mesh only includes the intersection of the two.

        >>> import pyvista as pv
        >>> sphere_a = pv.Sphere()
        >>> sphere_b = pv.Sphere(center=(0.5, 0, 0))
        >>> result = sphere_a & sphere_b
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(sphere_a, color='r', style='wireframe', line_width=3)
        >>> _ = pl.add_mesh(sphere_b, color='b', style='wireframe', line_width=3)
        >>> _ = pl.add_mesh(result, color='lightblue')
        >>> pl.camera_position = 'xz'
        >>> pl.show()

        See :ref:`boolean_operations_example` for more examples using this filter.

        """
        bool_inter = self._boolean(
            'intersection', other_mesh, tolerance=tolerance, progress_bar=progress_bar
        )

        # check if a polydata is completely contained within another
        if bool_inter.is_empty:
            inter, s1, s2 = self.intersection(other_mesh)
            if inter.is_empty and s1.is_empty and s2.is_empty:
                warn_external(
                    'Unable to compute boolean intersection when one PolyData is '
                    'contained within another and no faces intersect.',
                )
        return bool_inter

    def boolean_difference(  # type: ignore[misc]
        self: PolyData,
        other_mesh: PolyData,
        *,
        tolerance: float = 1e-5,
        progress_bar: bool = False,
    ) -> PolyData:
        """Perform a boolean difference operation between two meshes.

        Essentially, boolean union, difference, and intersection are
        all the same operation. Just different parts of the objects
        are kept at the end.

        The difference of two manifold meshes ``A`` and ``B`` is the
        volume of the mesh in ``A`` not belonging to ``B``.

        .. note::
           If your boolean operations don't react the way you think they
           should (that is, the wrong parts disappear), one of your meshes
           probably has its normals pointing inward. Use
           :func:`PolyDataFilters.plot_normals` to visualize the
           normals.

        .. note::
           Both meshes must be composed of all triangles. Check with
           :attr:`PolyData.is_all_triangles` and convert with
           :func:`PolyDataFilters.triangulate`.

        .. versionchanged:: 0.32.0
           Behavior changed to match default VTK behavior.

        Parameters
        ----------
        other_mesh : pyvista.PolyData
            Mesh operating on the source mesh.

        tolerance : float, default: 1e-5
            Tolerance used to determine when a point's absolute
            distance is considered to be zero.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            The result of the boolean operation.

        Examples
        --------
        Demonstrate a boolean difference with two spheres. Note how
        the final mesh only includes ``sphere_a``.

        >>> import pyvista as pv
        >>> sphere_a = pv.Sphere()
        >>> sphere_b = pv.Sphere(center=(0.5, 0, 0))
        >>> result = sphere_a - sphere_b
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(sphere_a, color='r', style='wireframe', line_width=3)
        >>> _ = pl.add_mesh(sphere_b, color='b', style='wireframe', line_width=3)
        >>> _ = pl.add_mesh(result, color='lightblue')
        >>> pl.camera_position = 'xz'
        >>> pl.show()

        """
        return self._boolean(
            'difference', other_mesh, tolerance=tolerance, progress_bar=progress_bar
        )

    # fmt: off
    # ruff: disable[E501]
    @overload  # type: ignore[override]  # a composite, whose blocks decide
    def __add__(self: PolyData, dataset: MultiBlock[Any]) -> PolyData | UnstructuredGrid: ...  # type: ignore[misc]
    @overload  # polydata
    def __add__(self: PolyData, dataset: PolyData | Sequence[PolyData]) -> PolyData: ...  # type: ignore[misc, overload-overlap]
    @overload  # anything else
    def __add__(self: PolyData, dataset: DataSet | _vtk.vtkDataSet | Sequence[DataSet | _vtk.vtkDataSet]) -> UnstructuredGrid: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def __add__(  # type: ignore[misc]
        self: PolyData,
        dataset: DataSet | _vtk.vtkDataSet | MultiBlock[Any] | Sequence[DataSet | _vtk.vtkDataSet],
    ) -> PolyData | UnstructuredGrid:
        """Merge these two meshes."""
        return self.merge(dataset)

    def __iadd__(  # type: ignore[misc, override, ty:incompatible-method-override]
        self: PolyData,
        dataset: DataSet | _vtk.vtkDataSet | MultiBlock[Any] | Sequence[DataSet | _vtk.vtkDataSet],
    ) -> PolyData:
        """Merge another mesh into this one if possible.

        "If possible" means that ``dataset`` is also a :class:`PolyData`.
        Otherwise we have to return a :class:`pyvista.UnstructuredGrid`,
        so the in-place merge attempt will raise.

        """
        self.merge(dataset, inplace=True)
        return self

    def append_polydata(  # type: ignore[misc]
        self: PolyData,
        *meshes: PolyData,
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Append one or more PolyData into this one.

        Under the hood, the VTK :vtk:`vtkAppendPolyData`
        filter is used to perform the append operation.

        .. versionadded:: 0.40.0

        .. note::
            As stated in the VTK documentation of :vtk:`vtkAppendPolyData`,
            point and cell data are added to the output PolyData **only** if they
            are present across **all** input PolyData.

        .. seealso::
            :func:`pyvista.PolyDataFilters.merge`

        Parameters
        ----------
        *meshes : list[pyvista.PolyData]
            The ``PolyData`` objects to append with the current one.

        inplace : bool, default: False
            Whether to update the mesh in-place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            The appended ``PolyData`` objects.

        Examples
        --------
        >>> import pyvista as pv
        >>> sp0 = pv.Sphere()
        >>> sp1 = sp0.translate((1, 0, 0))
        >>> appended = sp0.append_polydata(sp1)
        >>> appended.plot()

        Append more than one PolyData.

        >>> sp2 = sp0.translate((-1, 0, 0))
        >>> appended = sp0.append_polydata(sp1, sp2)
        >>> appended.plot()

        """
        if not all(isinstance(mesh, pv.PolyData) for mesh in meshes):
            msg = 'All meshes need to be of PolyData type'
            raise TypeError(msg)

        append_filter = _vtk.vtkAppendPolyData()
        append_filter.AddInputData(self)
        for mesh in meshes:
            append_filter.AddInputData(mesh)

        _update_alg(append_filter, progress_bar=progress_bar, message='Append PolyData')
        merged = _get_output(append_filter, output_type=pv.PolyData)

        if inplace:
            self.deep_copy(merged)
            return self

        return merged

    # fmt: off
    # ruff: disable[E501]
    @overload  # type: ignore[override]  # PolyData with a composite, whose blocks decide
    def merge(self: PolyData, dataset: MultiBlock[Any], *, merge_points: bool = ..., tolerance: float = ..., inplace: bool = ..., main_has_priority: bool | None = ..., progress_bar: bool = ...) -> PolyData | UnstructuredGrid: ...  # type: ignore[misc]
    @overload  # PolyData with polydata
    def merge(self: PolyData, dataset: PolyData | Sequence[PolyData], *, merge_points: bool = ..., tolerance: float = ..., inplace: bool = ..., main_has_priority: bool | None = ..., progress_bar: bool = ...) -> PolyData: ...  # type: ignore[misc, overload-overlap]
    @overload  # PolyData with anything else
    def merge(self: PolyData, dataset: DataSet | _vtk.vtkDataSet | Sequence[DataSet | _vtk.vtkDataSet], *, merge_points: bool = ..., tolerance: float = ..., inplace: bool = ..., main_has_priority: bool | None = ..., progress_bar: bool = ...) -> UnstructuredGrid: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def merge(  # type: ignore[misc]
        self: PolyData,
        dataset: DataSet | _vtk.vtkDataSet | MultiBlock[Any] | Sequence[DataSet | _vtk.vtkDataSet],
        *,
        merge_points: bool = True,
        tolerance: float = 0.0,
        inplace: bool = False,
        main_has_priority: bool | None = None,
        progress_bar: bool = False,
    ) -> PolyData | UnstructuredGrid:
        """Merge this mesh with one or more datasets.

        .. note::
           The behavior of this filter varies from the
           :func:`PolyDataFilters.boolean_union` filter. This filter
           does not attempt to create a manifold mesh and will include
           internal surfaces when two meshes overlap.

        .. note::
           The ``+`` operator between two meshes uses this filter with
           the default parameters. When the other mesh is also a
           :class:`pyvista.PolyData`, in-place merging via ``+=`` is
           similarly possible.

        .. versionchanged:: 0.39.0
            Before version ``0.39.0``, if all input datasets were of type
            :class:`pyvista.PolyData`, the VTK :vtk:`vtkAppendPolyData` and
            :vtk:`vtkCleanPolyData` filters were used to perform merging.
            Otherwise, :func:`DataSetFilters.merge`, which uses the VTK
            :vtk:`vtkAppendFilter` filter, was called.
            To enhance performance and coherence with merging operations
            available for other datasets in pyvista, the merging operation
            has been delegated in ``0.39.0`` to :func:`DataSetFilters.merge`
            only, irrespectively of input datasets types.
            This induced that points ordering can be altered compared to
            previous pyvista versions when merging only PolyData together.
            To obtain similar results as before ``0.39.0`` for multiple PolyData, combine
            :func:`PolyDataFilters.append_polydata` and :func:`PolyDataFilters.clean`.


        .. warning::

            The merge order of this filter depends on the installed version
            of VTK. For example, if merging meshes ``a``, ``b``, and ``c``,
            the merged order is ``bca`` for VTK<9.5 and ``abc`` for VTK>=9.5.
            This may be a breaking change for some applications. If only
            merging two meshes, it may be possible to maintain `some` backwards
            compatibility by swapping the input order of the two meshes,
            though this may also affect the merged arrays and is therefore
            not fully backwards-compatible.

        .. seealso::
            :func:`PolyDataFilters.append_polydata`

        Parameters
        ----------
        dataset : pyvista.DataSet | Sequence[pyvista.DataSet]
            PyVista dataset, or sequence of datasets, to merge this mesh with.

        merge_points : bool, optional
            Merge equivalent points when ``True``.

        tolerance : float, default: 0.0
            The absolute tolerance to use to find coincident points when
            ``merge_points=True``.

        inplace : bool, default: False
            Updates grid in-place when ``True`` if the input type is a
            :class:`pyvista.PolyData`. For other input meshes the
            result is a :class:`pyvista.UnstructuredGrid` which makes
            in-place operation impossible.

        main_has_priority : bool, optional
            When this parameter is ``True`` and ``merge_points=True``,
            the arrays of the merging grids will be overwritten
            by the original main mesh.

            .. deprecated:: 0.46

                Omit this keyword; the main mesh already has priority. ``False`` raises
                :class:`ValueError` with VTK 9.5.0 or later and still selects the other
                mesh with older VTK. It will be removed in a future version.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData | pyvista.UnstructuredGrid
            :class:`pyvista.PolyData` if ``dataset`` is a
            :class:`pyvista.PolyData` or a sequence of them, otherwise a
            :class:`pyvista.UnstructuredGrid`.

        Examples
        --------
        >>> import pyvista as pv
        >>> sphere_a = pv.Sphere()
        >>> sphere_b = pv.Sphere(center=(0.5, 0, 0))
        >>> merged = sphere_a.merge(sphere_b)
        >>> merged.plot(style='wireframe', color='lightblue')

        """
        # check if dataset or datasets are not polydata
        datasets = (
            list(dataset) if isinstance(dataset, (list, tuple, pv.MultiBlock)) else [dataset]
        )
        polydata = [data for data in datasets if isinstance(data, pv.PolyData)]
        is_polydata = len(polydata) == len(datasets)

        if inplace and not is_polydata:
            msg = 'In-place merge requires both input datasets to be PolyData.'
            raise TypeError(msg)

        merged: PolyData | UnstructuredGrid = DataSetFilters.merge(
            self,
            dataset,
            merge_points=merge_points,
            tolerance=tolerance,
            main_has_priority=main_has_priority,
            inplace=False,
            progress_bar=progress_bar,
        )

        # convert back to a polydata if both inputs were polydata
        if is_polydata:
            # if either of the input datasets contained lines or strips, we
            # must use extract_surface to ensure they get converted back
            # correctly. This incurrs a performance penalty, but is needed to
            # maintain data consistency.
            dataset_has_lines_strips = any(
                ds.n_lines or ds.n_strips or ds.n_verts for ds in polydata
            )
            if self.n_lines or self.n_strips or self.n_verts or dataset_has_lines_strips:
                merged = merged.extract_surface(
                    algorithm=None, pass_cellid=False, pass_pointid=False
                )
            else:
                polydata_merged = pv.PolyData(
                    merged.points,
                    faces=merged.GetCells(),
                    deep=False,
                )
                # Calling update() will modify the active scalars and normals in this
                # specific case. Store values to restore after updating.
                active_point_scalars_name = merged.point_data.active_scalars_name
                active_cell_scalars_name = merged.cell_data.active_scalars_name
                active_point_normals_name = merged.point_data._active_normals_name
                active_cell_normals_name = merged.cell_data._active_normals_name

                polydata_merged.point_data.update(merged.point_data)
                polydata_merged.cell_data.update(merged.cell_data)
                polydata_merged.field_data.update(merged.field_data)

                # restore active scalars and normals
                polydata_merged.point_data.active_scalars_name = active_point_scalars_name
                polydata_merged.cell_data.active_scalars_name = active_cell_scalars_name
                polydata_merged.point_data._active_normals_name = active_point_normals_name
                polydata_merged.cell_data._active_normals_name = active_cell_normals_name

                merged = polydata_merged

        if inplace:
            self.deep_copy(merged)
            return self

        return merged

    def intersection(  # type: ignore[misc]
        self: PolyData,
        mesh: PolyData,
        *,
        split_first: bool = True,
        split_second: bool = True,
        progress_bar: bool = False,
    ) -> tuple[PolyData, PolyData, PolyData]:
        """Compute the intersection between two meshes.

        .. note::
           This method returns the surface intersection from two meshes
           (which often resolves as a line), whereas the
           :func:`PolyDataFilters.boolean_intersection` filter returns
           the "volume" intersection between two closed (manifold)
           meshes.

        Parameters
        ----------
        mesh : pyvista.PolyData
            The mesh to intersect with.

        split_first : bool, default: True
            If ``True``, return the first input mesh split by the
            intersection with the second input mesh.

        split_second : bool, default: True
            If ``True``, return the second input mesh split by the
            intersection with the first input mesh.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            The intersection line.

        pyvista.PolyData
            The first mesh split along the intersection. Returns the
            original first mesh if ``split_first=False``.

        pyvista.PolyData
            The second mesh split along the intersection. Returns the
            original second mesh if ``split_second=False``.

        Examples
        --------
        Intersect two spheres, returning the intersection and both spheres
        which have new points/cells along the intersection line.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> s1 = pv.Sphere(phi_resolution=15, theta_resolution=15)
        >>> s2 = s1.copy()
        >>> s2.points += np.array([0.25, 0, 0])
        >>> intersection, s1_split, s2_split = s1.intersection(s2)
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(s1, style='wireframe')
        >>> _ = pl.add_mesh(s2, style='wireframe')
        >>> _ = pl.add_mesh(intersection, color='r', line_width=10)
        >>> pl.show()

        The mesh splitting takes additional time and can be turned
        off for either mesh individually.

        >>> intersection, _, s2_split = s1.intersection(
        ...     s2, split_first=False, split_second=True
        ... )

        """
        intfilter = _vtk.vtkIntersectionPolyDataFilter()
        intfilter.SetInputDataObject(0, self)
        intfilter.SetInputDataObject(1, mesh)
        intfilter.SetComputeIntersectionPointArray(True)
        intfilter.SetSplitFirstOutput(split_first)
        intfilter.SetSplitSecondOutput(split_second)
        _update_alg(
            intfilter,
            progress_bar=progress_bar,
            message='Computing the intersection between two meshes',
        )

        intersection = _get_output(intfilter, output_type=pv.PolyData, oport=0)
        first = _get_output(intfilter, output_type=pv.PolyData, oport=1)
        second = _get_output(intfilter, output_type=pv.PolyData, oport=2)

        return intersection, first, second

    def curvature(  # type: ignore[misc]
        self: PolyData,
        curv_type: _CurvatureOptions = 'mean',
        *,
        progress_bar: bool = False,
    ) -> NDArray[np.float64]:
        """Return the point-wise curvature of a mesh.

        Parameters
        ----------
        curv_type : str, default: "mean"
            Curvature type. One of the following:

            * ``"mean"``
            * ``"gaussian"``
            * ``"maximum"``
            * ``"minimum"``

            For ``"maximum"`` and ``"minimum"``, points where the discrete Gaussian
            and mean curvatures are inconsistent are assigned the mean curvature.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        numpy.ndarray
            Array of curvature values.

        Examples
        --------
        Calculate the mean curvature of the hills example mesh and plot it.

        >>> from pyvista import examples
        >>> hills = examples.load_random_hills()
        >>> curv = hills.curvature()
        >>> hills.plot(scalars=curv)

        Show the curvature array.

        >>> curv  # doctest:+SKIP
        array([0.20587616, 0.06747695, ..., 0.11781171, 0.15988467])

        """
        _validation.check_instance(curv_type, str, name='curv_type')
        curvature_type = curv_type.lower()
        _validation.check_contains(
            get_args(_CurvatureOptions), must_contain=curvature_type, name='curv_type'
        )

        # Create curve filter and compute curvature
        curvefilter = _vtk.vtkCurvatures()
        # Warns once per point where the Gaussian and mean curvatures are inconsistent
        curvefilter.AddObserver(_vtk.vtkCommand.WarningEvent, lambda *_: None)
        curvefilter.SetInputData(self)
        if curvature_type == 'mean':
            curvefilter.SetCurvatureTypeToMean()
        elif curvature_type == 'gaussian':
            curvefilter.SetCurvatureTypeToGaussian()
        elif curvature_type == 'maximum':
            curvefilter.SetCurvatureTypeToMaximum()
        else:
            curvefilter.SetCurvatureTypeToMinimum()
        _update_alg(curvefilter, progress_bar=progress_bar, message='Computing Curvature')

        # Compute and return curvature
        curv = _get_output(curvefilter, output_type=pv.PolyData)
        return _vtk.vtk_to_numpy(curv.GetPointData().GetScalars())

    def plot_curvature(  # type: ignore[misc]
        self: PolyData,
        curv_type: _CurvatureOptions = 'mean',
        **kwargs,
    ) -> _ShowReturnType:
        """Plot the curvature.

        Parameters
        ----------
        curv_type : str, default: "mean"
            One of the following strings indicating curvature type:

            * ``'mean'``
            * ``'gaussian'``
            * ``'maximum'``
            * ``'minimum'``

        **kwargs : dict, optional
            See :func:`pyvista.plot`.

        Returns
        -------
        pyvista.CameraPosition
            List of camera position, focal point, and view up.
            Returned when ``return_cpos`` is ``True``.

        Examples
        --------
        Plot the Gaussian curvature of an example mesh. Override the
        default scalar bar range as the mesh edges report high
        curvature.

        >>> from pyvista import examples
        >>> hills = examples.load_random_hills()
        >>> hills.plot_curvature(
        ...     curv_type='gaussian', smooth_shading=True, clim=[0, 1]
        ... )

        """
        kwargs.setdefault('scalar_bar_args', {'title': f'{curv_type.capitalize()} Curvature'})
        return self.plot(scalars=self.curvature(curv_type), **kwargs)

    def triangulate(  # type: ignore[misc, override]
        self: PolyData,
        *,
        pass_verts: bool = False,
        pass_lines: bool = False,
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Return an all triangle mesh.

        More complex polygons will be broken down into triangles.

        Parameters
        ----------
        pass_verts : bool, default: False
            Whether vertices cells are passed to the output PolyData.

            .. versionadded:: 0.45.0

        pass_lines : bool, default: False
            Whether lines cells are passed to the output PolyData.

            .. versionadded:: 0.45.0

        inplace : bool, default: False
            Whether to update the mesh in-place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Mesh containing only triangles.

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
        trifilter = _vtk.vtkTriangleFilter()
        trifilter.SetPassVerts(pass_verts)
        trifilter.SetPassLines(pass_lines)
        counts = (self.n_verts, self.n_lines, self.n_faces, self.n_strips)
        if pv.vtk_version_info >= (9, 7, 3) or np.count_nonzero(counts) <= 1:
            trifilter.SetInputData(self)
            _update_alg(trifilter, progress_bar=progress_bar, message='Computing Triangle Mesh')
            mesh = _get_output(trifilter, output_type=pv.PolyData)
        else:
            # In vtk<9.7.3 (VTK MR 13873), vtkTriangleFilter shifts cell data and
            # ignores PassLines when multiple cell kinds are present together.
            out_cells: dict[str, _vtk.vtkCellArray | None] = {
                'verts': None,
                'lines': None,
                'faces': None,
            }
            out_ids: dict[str, list[NDArray[np.signedinteger]]] = {
                'verts': [],
                'lines': [],
                'faces': [],
            }
            start = 0
            for setter, cell_array, keep in (
                ('SetVerts', self.GetVerts(), pass_verts),
                ('SetLines', self.GetLines(), pass_lines),
                ('SetPolys', self.GetPolys(), True),
                ('SetStrips', self.GetStrips(), True),
            ):
                count = cell_array.GetNumberOfCells()
                if keep and count:
                    part = pv.PolyData()
                    part.SetPoints(self.GetPoints())
                    getattr(part, setter)(cell_array)
                    part.cell_data['ids'] = np.arange(start, start + count)
                    trifilter.SetInputData(part)
                    _update_alg(
                        trifilter, progress_bar=progress_bar, message='Computing Triangle Mesh'
                    )
                    tri = _get_output(trifilter, output_type=pv.PolyData)
                    tri_ids = tri.cell_data['ids']
                    offset = 0
                    for out_kind, tri_cells in (
                        ('verts', tri.GetVerts()),
                        ('lines', tri.GetLines()),
                        ('faces', tri.GetPolys()),
                    ):
                        n_out = tri_cells.GetNumberOfCells()
                        if n_out:
                            existing = out_cells[out_kind]
                            if existing is None:
                                out_cells[out_kind] = tri_cells
                            else:
                                combined = _vtk.vtkCellArray()
                                combined.DeepCopy(existing)
                                combined.Append(tri_cells)
                                out_cells[out_kind] = combined
                            out_ids[out_kind].append(tri_ids[offset : offset + n_out])
                            offset += n_out
                start += count

            mesh = self.copy(deep=False)
            mesh.SetVerts(out_cells['verts'] or _vtk.vtkCellArray())
            mesh.SetLines(out_cells['lines'] or _vtk.vtkCellArray())
            mesh.SetPolys(out_cells['faces'] or _vtk.vtkCellArray())
            mesh.SetStrips(_vtk.vtkCellArray())
            mesh.cell_data.clear()
            cell_ids = np.concatenate(
                [np.empty(0, dtype=int), *out_ids['verts'], *out_ids['lines'], *out_ids['faces']]
            )
            mesh.cell_data.update(
                {name: array[cell_ids] for name, array in self.cell_data.items()}, copy=False
            )
            _copy_active_attributes(self, mesh)
        if inplace:
            self.copy_from(mesh, deep=False)
            return self
        return mesh

    def smooth(  # type: ignore[misc]
        self: PolyData,
        *,
        n_iter: int = 20,
        relaxation_factor: float = 0.01,
        convergence: float = 0.0,
        edge_angle: float = 15.0,
        feature_angle: float = 45.0,
        boundary_smoothing: bool = True,
        feature_smoothing: bool = False,
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Adjust point coordinates using Laplacian smoothing.

        The effect is to "relax" the mesh, making the cells better shaped and
        the vertices more evenly distributed.

        Parameters
        ----------
        n_iter : int, default: 20
            Number of iterations for Laplacian smoothing.

        relaxation_factor : float, default: 0.01
            Relaxation factor controls the amount of displacement in a single
            iteration. Generally a lower relaxation factor and higher number of
            iterations is numerically more stable.

        convergence : float, default: 0.0
            Convergence criterion for the iteration process. Smaller numbers
            result in more smoothing iterations. Range from (0 to 1).

        edge_angle : float, default: 15
            Edge angle to control smoothing along edges (either interior or boundary).

        feature_angle : float, default: 45
            Feature angle for sharp edge identification.

        boundary_smoothing : bool, default: True
            Flag to control smoothing of boundary edges. When ``False``,
            boundary edges remain fixed.

        feature_smoothing : bool, default: False
            Flag to control smoothing of feature edges. When ``True``,
            feature edges remain fixed as defined by ``feature_angle`` and
            ``edge_angle``.

        inplace : bool, default: False
            Updates mesh in-place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Smoothed mesh.

        Examples
        --------
        Smooth the edges of an all triangular cube

        >>> import pyvista as pv
        >>> cube = pv.Cube().triangulate().subdivide(5)
        >>> smooth_cube = cube.smooth(n_iter=1000, feature_smoothing=False)
        >>> n_edge_cells = cube.extract_feature_edges().n_cells
        >>> n_smooth_cells = smooth_cube.extract_feature_edges().n_cells
        >>> f'Sharp Edges on Cube:        {n_edge_cells}'
        'Sharp Edges on Cube:        384'
        >>> f'Sharp Edges on Smooth Cube: {n_smooth_cells}'
        'Sharp Edges on Smooth Cube: 12'
        >>> smooth_cube.plot()

        """
        alg = _vtk.vtkSmoothPolyDataFilter()
        alg.SetInputData(self)
        alg.SetNumberOfIterations(n_iter)
        alg.SetConvergence(convergence)
        alg.SetFeatureEdgeSmoothing(feature_smoothing)
        alg.SetFeatureAngle(feature_angle)
        alg.SetEdgeAngle(edge_angle)
        alg.SetBoundarySmoothing(boundary_smoothing)
        alg.SetRelaxationFactor(relaxation_factor)
        _update_alg(alg, progress_bar=progress_bar, message='Smoothing Mesh')

        mesh = _get_output(alg, output_type=pv.PolyData)
        if inplace:
            self.copy_from(mesh, deep=False)
            return self
        return mesh

    def smooth_taubin(  # type: ignore[misc]
        self: PolyData,
        *,
        n_iter: int = 20,
        pass_band: float = 0.1,
        edge_angle: float = 15.0,
        feature_angle: float = 45.0,
        boundary_smoothing: bool = True,
        feature_smoothing: bool = False,
        non_manifold_smoothing: bool = False,
        normalize_coordinates: bool = False,
        window_function: Literal['blackman', 'hamming', 'hanning', 'nuttall'] | None = None,
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Smooth a PolyData DataSet with Taubin smoothing.

        This filter allows you to smooth the mesh as in the Laplacian smoothing
        implementation in :func:`smooth() <PolyDataFilters.smooth>`. However,
        unlike Laplacian smoothing the surface does not "shrink" since this
        filter relies on an alternative approach to smoothing. This filter is
        more akin to a low pass filter where undesirable high frequency features
        are removed.

        This PyVista filter uses the VTK :vtk:`vtkWindowedSincPolyDataFilter`
        filter.

        Parameters
        ----------
        n_iter : int, default: 20
            This is the degree of the polynomial used to approximate the
            windowed sync function. This is generally much less than the number
            needed by :func:`smooth() <PolyDataFilters.smooth>`.

        pass_band : float, default: 0.1
            The passband value for the windowed sinc filter. This should be
            between 0 and 2, where lower values cause more smoothing.

        edge_angle : float, default: 15.0
            Edge angle to control smoothing along edges (either interior or
            boundary).

        feature_angle : float, default: 45.0
            Feature angle for sharp edge identification.

        boundary_smoothing : bool, default: True
            Flag to control smoothing of boundary edges. When ``False``,
            boundary edges remain fixed.

        feature_smoothing : bool, default: False
            Flag to control smoothing of feature edges. When ``True``,
            feature edges remain fixed as defined by ``feature_angle`` and
            ``edge_angle``.

        non_manifold_smoothing : bool, default: False
            Smooth non-manifold points.

        normalize_coordinates : bool, default: False
            Flag to control coordinate normalization. To improve the
            numerical stability of the solution and minimize the scaling of the
            translation effects, the algorithm can translate and scale the
            position coordinates to within the unit cube ``[-1, 1]``, perform the
            smoothing, and translate and scale the position coordinates back to
            the original coordinate frame.

        window_function : str, optional
            Window function used by the underlying
            :vtk:`vtkWindowedSincPolyDataFilter`. Accepted values are
            ``'blackman'``, ``'hamming'``, ``'hanning'``, and ``'nuttall'``.
            ``'nuttall'`` is used by default when available. This option
            requires VTK 9.4.0 or later.

        inplace : bool, default: False
            Updates mesh in-place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Smoothed mesh.

        Notes
        -----
        For maximum performance, do not enable ``feature_smoothing`` or
        ``boundary_smoothing``. ``feature_smoothing`` is especially expensive.

        References
        ----------
        See `Optimal Surface Smoothing as Filter Design
        <https://dl.acm.org/doi/pdf/10.1145/218380.218473>`_ for details
        regarding the implementation of Taubin smoothing.

        Examples
        --------
        Smooth the example bone mesh. Here, it's necessary to subdivide the
        mesh to increase the number of faces as the original mesh is so coarse.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> mesh = examples.download_foot_bones().subdivide(2)
        >>> smoothed_mesh = mesh.smooth_taubin()
        >>> pv.plot_compare({'Original Mesh': mesh, 'Smoothed Mesh': smoothed_mesh})

        Use :func:`~pyvista.plot_compare` to show differences between
        window functions. The keys of the dict are used as labels.

        >>> mesh = examples.download_foot_bones()
        >>> window_functions = ['nuttall', 'blackman', 'hamming', 'hanning']
        >>> datasets = {
        ...     window: mesh.smooth_taubin(window_function=window)
        ...     for window in window_functions
        ... }
        >>>
        >>> cpos = pv.CameraPosition(
        ...     position=(-0.778, -12.74, -2.019),
        ...     focal_point=(1.257, -1.716, -0.2136),
        ...     viewup=(-0.2696, -0.107, 0.957),
        ... )
        >>>
        >>> pv.plot_compare(
        ...     datasets,
        ...     show_edges=True,
        ...     cpos=cpos,
        ... )

        """
        alg = _vtk.vtkWindowedSincPolyDataFilter()
        alg.SetInputData(self)
        alg.SetNumberOfIterations(n_iter)
        alg.SetFeatureEdgeSmoothing(feature_smoothing)
        alg.SetNonManifoldSmoothing(non_manifold_smoothing)
        alg.SetFeatureAngle(feature_angle)
        alg.SetEdgeAngle(edge_angle)
        alg.SetBoundarySmoothing(boundary_smoothing)
        alg.SetPassBand(pass_band)
        alg.SetNormalizeCoordinates(normalize_coordinates)
        if window_function is not None and pv.vtk_version_info < (9, 4, 0):
            msg = '`window_function` requires VTK 9.4.0 or later.'
            raise pv.VTKVersionError(msg)

        if pv.vtk_version_info >= (9, 4, 0):
            window_functions = {
                'blackman': alg.SetWindowFunctionToBlackman,
                'hamming': alg.SetWindowFunctionToHamming,
                'hanning': alg.SetWindowFunctionoHanning,
                'nuttall': alg.SetWindowFunctionToNuttall,
            }

            window_function_ = 'nuttall' if window_function is None else window_function.lower()
            try:
                set_window_function = window_functions[window_function_]
            except KeyError as err:
                msg = (
                    f"Invalid window_function '{window_function}'. "
                    f'Expected one of: {", ".join(window_functions)}.'
                )
                raise ValueError(msg) from err

            set_window_function()
        _update_alg(
            alg, progress_bar=progress_bar, message='Smoothing Mesh using Taubin Smoothing'
        )

        mesh = _get_output(alg, output_type=pv.PolyData)
        if inplace:
            self.copy_from(mesh, deep=False)
            return self
        return mesh

    def decimate_pro(  # type: ignore[misc]
        self: PolyData,
        reduction: float,
        *,
        feature_angle: float = 45.0,
        split_angle: float = 75.0,
        splitting: bool = True,
        pre_split_mesh: bool = False,
        preserve_topology: bool = False,
        boundary_vertex_deletion: bool = True,
        max_degree: int | None = None,
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Reduce the number of triangles in a triangular mesh.

        It forms a good approximation to the original geometry. Based
        on the algorithm originally described in "Decimation of
        Triangle Meshes", Proc Siggraph 92
        (https://doi.org/10.1145/133994.134010).

        Parameters
        ----------
        reduction : float
            Reduction factor. A value of 0.9 will leave 10% of the
            original number of vertices.

        feature_angle : float, default: 45.0
            Angle used to define what an edge is (that is, if the surface
            normal between two adjacent triangles is >= ``feature_angle``,
            an edge exists).

        split_angle : float, default: 75.0
            Angle used to control the splitting of the mesh. A split
            line exists when the surface normals between two edge
            connected triangles are >= ``split_angle``.

        splitting : bool, default: True
            Controls the splitting of the mesh at corners, along
            edges, at non-manifold points, or anywhere else a split is
            required. Turning splitting off will better preserve the
            original topology of the mesh, but may not necessarily
            give the exact requested decimation.

        pre_split_mesh : bool, default: False
            Separates the mesh into semi-planar patches, which are
            disconnected from each other. This can give superior
            results in some cases. If ``pre_split_mesh`` is set to
            ``True``, the mesh is split with the specified
            ``split_angle``. Otherwise mesh splitting is deferred as
            long as possible.

        preserve_topology : bool, default: False
            Controls topology preservation. If on, mesh splitting and
            hole elimination will not occur. This may limit the
            maximum reduction that may be achieved.

        boundary_vertex_deletion : bool, default: True
            Allow deletion of vertices on the boundary of the mesh.
            Turning this off may limit the maximum reduction that may
            be achieved.

        max_degree : int, optional
            The maximum vertex degree. If the number of triangles
            connected to a vertex exceeds ``max_degree``, then the
            vertex will be split. The complexity of the triangulation
            algorithm is proportional to ``max_degree**2``. Setting ``max_degree``
            small can improve the performance of the algorithm.

        inplace : bool, default: False
            Whether to update the mesh in-place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Decimated mesh.

        See Also
        --------
        decimate
            Another option for triangular meshes.
        decimate_binned
            Much faster option for large triangular meshes.
        decimate_polyline
            For use with polylines.

        Examples
        --------
        Decimate a sphere. First plot the sphere.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere(phi_resolution=60, theta_resolution=60)
        >>> sphere.plot(show_edges=True, line_width=2)

        Now decimate it and plot it.

        >>> decimated = sphere.decimate_pro(0.75)
        >>> decimated.plot(show_edges=True, line_width=2)

        """
        _check_all_triangles(self, operation='decimation')

        alg = _vtk.vtkDecimatePro()
        alg.SetInputData(self)
        alg.SetTargetReduction(reduction)
        alg.SetPreserveTopology(preserve_topology)
        alg.SetFeatureAngle(feature_angle)
        alg.SetSplitting(splitting)
        alg.SetSplitAngle(split_angle)
        alg.SetPreSplitMesh(pre_split_mesh)
        alg.SetBoundaryVertexDeletion(boundary_vertex_deletion)

        if max_degree is not None:
            alg.SetDegree(max_degree)

        _update_alg(alg, progress_bar=progress_bar, message='Decimating Mesh')

        mesh = _get_output(alg, output_type=pv.PolyData)
        if inplace:
            self.copy_from(mesh, deep=False)
            return self

        return mesh

    def decimate_polyline(  # type: ignore[misc]
        self: PolyData,
        reduction: float,
        *,
        maximum_error: float = 10.0,
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Reduce the number of lines in a polyline mesh.

        This filter uses :vtk:`vtkDecimatePolylineFilter`.

        .. versionadded:: 0.45.0

        Parameters
        ----------
        reduction : float
            Reduction factor. A value of 0.9 will leave 10% of the
            original number of vertices.

        maximum_error : float, default: 10.
            Fraction of the maximum length of the input data bounding box
            to limit reduction. This might prevent the full reduction from
            being achieved. Default of ``10.`` should not limit reduction.

        inplace : bool, default: False
            Whether to update the mesh in-place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Decimated mesh.

        Warnings
        --------
        From :vtk:`vtkDecimatePolylineFilter` documentation: this algorithm is a very
        simple implementation that overlooks some potential complexities.
        For example, if a vertex is multiply connected, meaning that it is
        used by multiple distinct polylines, then the extra topological
        constraints are ignored. This can produce less than optimal results.

        See Also
        --------
        decimate
            For use with triangular meshes.
        decimate_pro
            Another option for triangular meshes.

        Examples
        --------
        Generate a circle, builtin function returns a Polygon cell.

        >>> import pyvista as pv
        >>> circle = pv.Circle(resolution=30)

        Convert to a Polyline. A polyline requires duplicating reference
        to initial point to close the circle.

        >>> circle_polyline = pv.PolyData(
        ...     circle.points, lines=[31] + list(range(30)) + [0]
        ... )
        >>> circle_polyline.n_points
        30

        Decimate ~50% of points.

        >>> decimate_some = circle_polyline.decimate_polyline(0.5)
        >>> decimate_some.n_points
        14

        Decimate more points.

        >>> decimate_more = circle_polyline.decimate_polyline(0.75)
        >>> decimate_more.n_points
        6

        Compare decimated polylines.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(circle_polyline, label='Circle', color='red', line_width=5)
        >>> _ = pl.add_mesh(
        ...     decimate_some,
        ...     label='Decimated some',
        ...     color='blue',
        ...     line_width=5,
        ... )
        >>> _ = pl.add_mesh(
        ...     decimate_more,
        ...     label='Decimated more',
        ...     color='black',
        ...     line_width=5,
        ... )
        >>> pl.view_xy()
        >>> _ = pl.add_legend(face='line', size=(0.25, 0.25))
        >>> pl.show()

        """
        alg = _vtk.vtkDecimatePolylineFilter()
        alg.SetInputData(self)
        alg.SetTargetReduction(reduction)
        alg.SetMaximumError(maximum_error)

        _update_alg(alg, progress_bar=progress_bar, message='Decimating Mesh')

        mesh = _get_output(alg, output_type=pv.PolyData)
        if inplace:
            self.copy_from(mesh, deep=False)
            return self

        return mesh

    def tube(  # type: ignore[misc]
        self: PolyData,
        *,
        radius: float | None = None,
        scalars: str | None = None,
        capping: bool = True,
        n_sides: int = 20,
        radius_factor: float = 10.0,
        absolute: bool = False,
        preference: PointLiteral | CellLiteral = 'point',
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Generate a tube around each input line.

        The radius of the tube can be set to linearly vary with a
        scalar value.

        Parameters
        ----------
        radius : float, optional
            Minimum tube radius (minimum because the tube radius may
            vary).

        scalars : str, optional
            Scalars array by which the radius varies.

        capping : bool, default: True
            Turn on/off whether to cap the ends with polygons.

        n_sides : int, default: 20
            Set the number of sides for the tube. Minimum of 3.

        radius_factor : float, default: 10.0
            Maximum tube radius in terms of a multiple of the minimum
            radius.

        absolute : bool, default: False
            Vary the radius with values from scalars in absolute units.

        preference : str, default: 'point'
            The field preference when searching for the scalars array by
            name. Either ``'point'`` or ``'cell'``.

        inplace : bool, default: False
            Whether to update the mesh in-place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Tube-filtered mesh.

        Examples
        --------
        Convert a single line to a tube.

        >>> import pyvista as pv
        >>> line = pv.Line()
        >>> tube = line.tube(radius=0.02)
        >>> f'Line Cells: {line.n_cells}'
        'Line Cells: 1'
        >>> f'Tube Cells: {tube.n_cells}'
        'Tube Cells: 22'
        >>> tube.plot(color='lightblue')

        """
        poly_data = self
        n_sides = max(n_sides, 3)
        tube = _vtk.vtkTubeFilter()
        tube.SetInputDataObject(poly_data)
        # User Defined Parameters
        tube.SetCapping(capping)
        if radius is not None:
            tube.SetRadius(radius)
        tube.SetNumberOfSides(n_sides)
        tube.SetRadiusFactor(radius_factor)
        # Check if scalars array given
        if scalars is not None:
            _validation.check_instance(scalars, str, name='scalars')
            field = poly_data.get_array_association(scalars, preference=preference)
            # args: (idx, port, connection, field, name)
            tube.SetInputArrayToProcess(0, 0, 0, field.value, scalars)
            if absolute:
                tube.SetVaryRadiusToVaryRadiusByAbsoluteScalar()
            else:
                tube.SetVaryRadiusToVaryRadiusByScalar()
        # Apply the filter
        _update_alg(tube, progress_bar=progress_bar, message='Creating Tube')

        mesh = _get_output(tube, output_type=pv.PolyData)
        if inplace:
            poly_data.copy_from(mesh, deep=False)
            return poly_data
        return mesh

    def dash_lines(  # type: ignore[misc]
        self: PolyData,
        style: LineStyle | None = None,
        *,
        pattern: VectorLikeFloat | None = None,
        scale: float | None = None,
        join: bool = True,
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Split line cells into dashes.

        Line and polyline cells are resampled into shorter line cells following a
        repeating on-off pattern. Only those cells are returned, so vertices, polygons,
        and strips are removed.

        Point data is interpolated onto the dash end points. Cell data is copied from
        the line cell each dash lies on.

        .. versionadded:: 0.50

        Parameters
        ----------
        style : str, optional
            Named dash pattern, one of:

            * ``''``: hidden, returning no lines at all.
            * ``'-'``: solid, returning the lines whole.
            * ``'--'``: dashed, equivalent to ``pattern=[8, 8]``.
            * ``':'``: dotted, equivalent to ``pattern=[1, 7, 1, 7]``.
            * ``'-.'``: dash-dot, equivalent to ``pattern=[4, 6, 2, 4]``.
            * ``'-..'``: dash-dot-dot, equivalent to ``pattern=[3, 3, 1, 3, 3, 3]``.

            Every named style repeats over sixteen intervals. Defaults to ``'--'``.
            Cannot be set together with ``pattern``.

        pattern : VectorLikeFloat, optional
            Lengths of alternating drawn and undrawn intervals, starting with a
            drawn one and repeating. ``[4, 6, 2, 4]`` draws four intervals, skips
            six, draws two and skips four. Cannot be set together with ``style``.

        scale : float, optional
            Length of one pattern interval in world units. Defaults to
            :attr:`~pyvista.DataSet.length` divided by ``200``.

        join : bool, default: True
            Join connected line cells into polylines with :func:`strip` first so the
            pattern runs continuously across them. A dash crossing into a cell with
            different cell data is split there, so each piece keeps its own cell's data.

        inplace : bool, default: False
            Update this dataset in place. When ``False``, return a new dataset.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Dataset holding the dashes as its only cells.

        See Also
        --------
        pyvista.PolyDataFilters.strip
            Join connected line cells into polylines.
        pyvista.PolyDataFilters.tube
            Generate a tube around each input line.
        pyvista.Actor.line_style
            Dash an actor's lines in the shader instead of splitting the cells.

        Notes
        -----
        .. include:: /api/plotting/line_styles.rst

        Examples
        --------
        Dash a circle.

        >>> import pyvista as pv
        >>> circle = pv.Circle(resolution=200).extract_all_edges()
        >>> circle.dash_lines().plot(color='black', line_width=4, cpos='xy')

        Use a long dash and a short one instead of a named style.

        >>> dashed = circle.dash_lines(pattern=[6, 2, 2, 2])
        >>> dashed.plot(color='black', line_width=4, cpos='xy')

        The dashes keep the cell data of the edges they lie on. The pattern runs
        across the joined edges, and a dash is split where the data changes.

        >>> import numpy as np
        >>> centers = circle.cell_centers().points
        >>> circle.cell_data['angle'] = np.degrees(
        ...     np.arctan2(centers[:, 1], centers[:, 0])
        ... )
        >>> dashed = circle.dash_lines()
        >>> dashed.plot(scalars='angle', line_width=4, cpos='xy')

        """
        runs, period = _resolve_dash_pattern(style, pattern)
        if scale is not None:
            _validation.check_finite(scale, name='scale')
            _validation.check_greater_than(scale, 0, name='scale')

        source, segment_cells = self, None
        if join:
            source, segment_cells = _join_lines(self, progress_bar=progress_bar)
        output = _dashed_polydata(
            source, self, runs, period=period, scale=scale, segment_cells=segment_cells
        )
        for array_name, array in self.field_data.items():
            output.field_data[array_name] = array
        _copy_active_names(self.point_data, output.point_data)
        _copy_active_names(self.cell_data, output.cell_data)

        if not inplace:
            return output
        self.copy_from(output, deep=False)
        return self

    def subdivide(  # type: ignore[misc]
        self: PolyData,
        nsub: int,
        subfilter: _SubdivisionFilterOptions = 'linear',
        *,
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Increase the number of triangles in a single, connected triangular mesh.

        Uses one of the following vtk subdivision filters to subdivide a mesh:

        * :vtk:`vtkButterflySubdivisionFilter`
        * :vtk:`vtkLoopSubdivisionFilter`
        * :vtk:`vtkLinearSubdivisionFilter`

        Linear subdivision results in the fastest mesh subdivision,
        but it does not smooth mesh edges, but rather splits each
        triangle into 4 smaller triangles.

        Butterfly and loop subdivision perform smoothing when
        dividing, and may introduce artifacts into the mesh when
        dividing.

        .. note::
           Subdivision filter sometimes fails for multiple part
           meshes. The input should be one connected mesh.

        Parameters
        ----------
        nsub : int
            Number of subdivisions. Each subdivision creates 4 new
            triangles, so the number of resulting triangles is
            ``nface*4**nsub`` where ``nface`` is the current number of
            faces.

        subfilter : str, default: "linear"
            Can be one of the following:

            * ``'butterfly'``
            * ``'loop'``
            * ``'linear'``

        inplace : bool, default: False
            Updates mesh in-place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Subdivided mesh.

        Examples
        --------
        First, create an example coarse sphere mesh and plot it.

        >>> from pyvista import examples
        >>> import pyvista as pv
        >>> mesh = pv.Sphere(phi_resolution=10, theta_resolution=10)
        >>> mesh.plot(show_edges=True, line_width=3)

        Subdivide the sphere mesh using linear subdivision.

        >>> submesh = mesh.subdivide(1, 'linear')
        >>> submesh.plot(show_edges=True, line_width=3)

        Subdivide the sphere mesh using loop subdivision.

        >>> submesh = mesh.subdivide(1, 'loop')
        >>> submesh.plot(show_edges=True, line_width=3)

        Subdivide the sphere mesh using butterfly subdivision.

        >>> submesh = mesh.subdivide(1, 'butterfly')
        >>> submesh.plot(show_edges=True, line_width=3)

        """
        _check_all_triangles(self, operation='subdivision')

        subdivision = _validation.check_contains(
            get_args(_SubdivisionFilterOptions), must_contain=subfilter.lower(), name='subfilter'
        )
        if subdivision == 'linear':
            sfilter = _vtk.vtkLinearSubdivisionFilter()
        elif subdivision == 'butterfly':
            sfilter = _vtk.vtkButterflySubdivisionFilter()  # type: ignore[assignment]
        else:
            sfilter = _vtk.vtkLoopSubdivisionFilter()  # type: ignore[assignment]

        # Subdivide
        sfilter.SetCheckForTriangles(False)  # we already check for this
        sfilter.SetNumberOfSubdivisions(nsub)
        sfilter.SetInputData(_with_64_bit_faces(self))
        _update_alg(sfilter, progress_bar=progress_bar, message='Subdividing Mesh')

        submesh = _get_output(sfilter, output_type=pv.PolyData)
        if inplace:
            self.copy_from(submesh, deep=False)
            return self

        return submesh

    def subdivide_adaptive(  # type: ignore[misc]
        self: PolyData,
        *,
        max_edge_len: float | None = None,
        max_tri_area: float | None = None,
        max_n_tris: int | None = None,
        max_n_passes: int | None = None,
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Increase the number of triangles in a triangular mesh based on edge and/or area metrics.

        This filter uses a simple case-based, multi-pass approach to
        repeatedly subdivide the input triangle mesh to meet the area
        and/or edge length criteria. New points may be inserted only
        on edges; depending on the number of edges to be subdivided a
        different number of triangles are inserted ranging from two
        (that is, two triangles replace the original one) to four.

        Point and cell data is treated as follows: The cell data from
        a parent triangle is assigned to its subdivided
        children. Point data is interpolated along edges as the edges
        are subdivided.

        This filter retains mesh watertightness if the mesh was
        originally watertight; and the area and max triangles criteria
        are not used.

        Parameters
        ----------
        max_edge_len : float, optional
            The maximum edge length that a triangle may have. Edges
            longer than this value are split in half and the
            associated triangles are modified accordingly.

        max_tri_area : float, optional
            The maximum area that a triangle may have. Triangles
            larger than this value are subdivided to meet this
            threshold. Note that if this criterion is used it may
            produce non-watertight meshes as a result.

        max_n_tris : int, optional
            The maximum number of triangles that can be created. If
            the limit is hit, it may result in premature termination
            of the algorithm and the results may be less than
            satisfactory (for example non-watertight meshes may be
            created). By default, the limit is set to a very large
            number (that is, no effective limit).

        max_n_passes : int, optional
            The maximum number of passes (that is, levels of
            subdivision). If the limit is hit, then the subdivision
            process stops and additional passes (needed to meet other
            criteria) are aborted. The default limit is set to a very
            large number (that is, no effective limit).

        inplace : bool, default: False
            Updates mesh in-place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Subdivided mesh.

        Examples
        --------
        First, load the example airplane mesh and plot it.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> mesh = pv.PolyData(examples.planefile)
        >>> mesh.plot(show_edges=True, line_width=3)

        Subdivide the mesh

        >>> submesh = mesh.subdivide_adaptive(max_n_passes=2)
        >>> submesh.plot(show_edges=True)

        """
        _check_all_triangles(self, operation='subdivision')

        sfilter = _vtk.vtkAdaptiveSubdivisionFilter()
        if max_edge_len:
            sfilter.SetMaximumEdgeLength(max_edge_len)
        if max_tri_area:
            sfilter.SetMaximumTriangleArea(max_tri_area)
        if max_n_tris:
            sfilter.SetMaximumNumberOfTriangles(max_n_tris)
        if max_n_passes:
            sfilter.SetMaximumNumberOfPasses(max_n_passes)

        sfilter.SetInputData(self)
        _update_alg(sfilter, progress_bar=progress_bar, message='Adaptively Subdividing Mesh')
        submesh = _get_output(sfilter, output_type=pv.PolyData)

        if inplace:
            self.copy_from(submesh, deep=False)
            return self

        return submesh

    def decimate(  # type: ignore[misc]
        self: PolyData,
        target_reduction: float,
        *,
        volume_preservation: bool = False,
        attribute_error: bool | None = None,
        scalars: bool | None = None,
        vectors: bool | None = None,
        normals: bool | None = None,
        tcoords: bool | None = None,
        tensors: bool | None = None,
        scalars_weight: float = 0.1,
        vectors_weight: float = 0.1,
        normals_weight: float = 0.1,
        tcoords_weight: float = 0.1,
        tensors_weight: float = 0.1,
        inplace: bool = False,
        progress_bar: bool = False,
        boundary_constraints: bool = False,
        boundary_weight: float = 1.0,
        enable_all_attribute_error: bool = False,
    ) -> PolyData:
        """Reduce the number of triangles in a triangular mesh using :vtk:`vtkQuadricDecimation`.

        .. versionchanged:: 0.45
          ``scalars``, ``vectors``, ``normals``, ``tcoords`` and ``tensors`` are now disabled by
          default. They can be enabled all together using ``enable_all_attribute_error``.

        Parameters
        ----------
        target_reduction : float
            Fraction of the original mesh to remove.
            If ``target_reduction`` is set to 0.9, this filter will try
            to reduce the data set to 10% of its original size and will
            remove 90% of the input triangles.

        volume_preservation : bool, default: False
            Decide whether to activate volume preservation which greatly
            reduces errors in triangle normal direction. If ``False``,
            volume preservation is disabled and if ``enable_all_attribute_error``
            is active, these errors can be large.

        attribute_error : bool, optional
            .. deprecated:: 0.45.0
               Use ``enable_all_attribute_error=True`` and ``normals=False`` instead.

        scalars : bool, default: False
            This flags control specifically if the **scalar** attributes
            are to be included in the error calculation.

        vectors : bool, default: False
            See ``scalars`` parameter.

        normals : bool, default: False
            See ``scalars`` parameter.
            .. versionchanged:: 0.45.0

        tcoords : bool, default: False
            See ``scalars`` parameter.

        tensors : bool, default: False
            See ``scalars`` parameter.

        scalars_weight : float, default: 0.1
            The scaling weight contribution of the scalar attribute.
            These values are used to weight the contribution of the
            attributes towards the error metric.

        vectors_weight : float, default: 0.1
            See ``scalars_weight`` parameter.

        normals_weight : float, default: 0.1
            See ``scalars_weight`` parameter.

        tcoords_weight : float, default: 0.1
            See ``scalars_weight`` parameter.

        tensors_weight : float, default: 0.1
            See ``scalars_weight`` parameter.

        inplace : bool, default: False
            Whether to update the mesh in-place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        boundary_constraints : bool, default: False
            Use the legacy weighting by ``boundary_edge_length`` instead of by
            boundary_edge_length^2 for backwards compatibility.

            .. versionadded:: 0.45.0

        boundary_weight : float, default: 1.0
            A floating point factor to weigh the boundary quadric constraints
            by: higher factors further constrain the boundary.

            .. versionadded:: 0.45.0

        enable_all_attribute_error : bool, default: False
            This flag control the default value of all attribute metrics to
            eventually include them in the error calculation

            .. versionadded:: 0.45.0

        Returns
        -------
        pyvista.PolyData
            Decimated mesh.

        See Also
        --------
        decimate_pro
            Another option for triangular meshes.
        decimate_binned
            Much faster option for large triangular meshes.
        decimate_polyline
            For use with polylines.

        Notes
        -----
        If you encounter a segmentation fault or other error, consider using
        :func:`pyvista.PolyDataFilters.clean` to remove any invalid cells
        before using this filter.

        Examples
        --------
        Decimate a sphere. First plot the sphere.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere(phi_resolution=60, theta_resolution=60)
        >>> sphere.plot(show_edges=True, line_width=2)

        Now decimate it by 75% and plot it.

        >>> decimated = sphere.decimate(0.75)
        >>> decimated.plot(show_edges=True, line_width=2)

        Decimate taking scalars attributes into account:

        >>> decimated = sphere.decimate(0.5, scalars=True)

        Decimate taking all attributes **except** normals into account:

        >>> decimated = sphere.decimate(
        ...     0.5, enable_all_attribute_error=True, normals=False
        ... )

        """
        # Deprecated on v0.45.0, error on v0.50.0, remove on v0.51.0
        if attribute_error:
            if _is_deprecation_due((0, 51)):  # pragma: no cover
                msg = 'Remove the `attribute_error` parameter.'
                raise RuntimeError(msg)
            msg = (
                'Since 0.45, use of `attribute_error=True` is deprecated. '
                "Use 'enable_all_attribute_error' instead."
            )
            raise DeprecationError(msg)

        _check_all_triangles(self, operation='decimation')

        # Get each attributes if defined, otherwise fallback to the
        # enable_all_attribute_error value
        use_scalars = enable_all_attribute_error if scalars is None else scalars
        use_vectors = enable_all_attribute_error if vectors is None else vectors
        use_normals = enable_all_attribute_error if normals is None else normals
        use_tcoords = enable_all_attribute_error if tcoords is None else tcoords
        use_tensors = enable_all_attribute_error if tensors is None else tensors
        use_attribute = use_scalars or use_vectors or use_normals or use_tcoords or use_tensors

        # create decimation filter
        alg = _vtk.vtkQuadricDecimation()

        alg.SetVolumePreservation(volume_preservation)
        alg.SetAttributeErrorMetric(use_attribute)
        alg.SetScalarsAttribute(use_scalars)
        alg.SetVectorsAttribute(use_vectors)
        alg.SetNormalsAttribute(use_normals)
        alg.SetTCoordsAttribute(use_tcoords)
        alg.SetTensorsAttribute(use_tensors)
        alg.SetScalarsWeight(scalars_weight)
        alg.SetVectorsWeight(vectors_weight)
        alg.SetNormalsWeight(normals_weight)
        alg.SetTCoordsWeight(tcoords_weight)
        alg.SetTensorsWeight(tensors_weight)
        alg.SetTargetReduction(target_reduction)
        alg.SetWeighBoundaryConstraintsByLength(boundary_constraints)
        alg.SetBoundaryWeightFactor(boundary_weight)

        alg.SetInputData(self)
        _update_alg(alg, progress_bar=progress_bar, message='Decimating Mesh')

        mesh = _get_output(alg, output_type=pv.PolyData)
        if inplace:
            self.copy_from(mesh, deep=False)
            return self

        return mesh

    def decimate_binned(  # type: ignore[misc]
        self: PolyData,
        target_reduction: float | None = None,
        *,
        target_points: int | None = None,
        divisions: int | VectorLikeInt | None = None,
        point_generation: _BinnedPointGenerationOptions = 'bin_points',
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Reduce the number of triangles by merging points that share a spatial bin.

        The bounds of the mesh are split into a regular grid of bins, every bin
        collapses to a single point, and a triangle survives only when its three
        points land in three different bins. This uses :vtk:`vtkBinnedDecimation`,
        which is threaded and typically orders of magnitude faster than
        :meth:`decimate` and :meth:`decimate_pro` on large meshes, at the cost of
        not preserving topology. It suits previews and level-of-detail rendering
        of very large surfaces.

        Give exactly one of ``target_reduction``, ``target_points`` or
        ``divisions``.

        .. versionadded:: 0.50

        Parameters
        ----------
        target_reduction : float, optional
            Fraction of the points to remove, from 0 up to but not including 1.
            A value of 0.9 leaves about 10% of the points. The grid is then
            sized as for ``target_points``.

        target_points : int, optional
            Approximate number of points in the output. Cubic bins are sized
            over a few passes until the output is within about 5 percent of
            the target. Small targets can land further off, since each bin then
            covers a large part of the surface, and very large ones stop short
            when the grid reaches 2**28 bins.

        divisions : int | VectorLikeInt, optional
            Number of bins along each axis. A single integer applies to the
            longest axis of the bounds and the other axes get proportionally
            fewer, with at least one per axis. Three integers set each axis
            explicitly.

        point_generation : str, default: 'bin_points'
            How the point of each bin is chosen.

            - ``'bin_points'``: keep one of the input points in the bin along
              with its point data.
            - ``'bin_averages'``: average the points in the bin and their point
              data. Smoother, and slightly slower. Integer point arrays become
              floating point and non-numeric point arrays are dropped.
            - ``'bin_centers'``: place the point at the center of the bin,
              giving a voxelized look, with the point data of one input point.

        inplace : bool, default: False
            Whether to update the mesh in-place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Decimated mesh.

        Warns
        -----
        UserWarning
            When ``target_reduction`` or ``target_points`` is given and the
            output has fewer than half of the target points, or of the input
            points if there are fewer.

        See Also
        --------
        decimate
            Quadric decimation, slower and closer to the input.
        decimate_pro
            Topology-aware decimation of triangular meshes.

        Notes
        -----
        The filter allocates one integer per bin, so memory grows with the
        product of the divisions rather than with the size of the mesh: about
        1 GB at the 2**28 bins a target stops at. Explicit
        ``divisions`` are not limited.

        The bins span the bounds of the points used by the mesh, so a part far
        from the rest coarsens the whole grid and parts smaller than a bin
        merge away.

        Points created by ``'bin_centers'`` and ``'bin_averages'`` are single
        precision.

        Examples
        --------
        Decimate a sphere to roughly 2000 points and plot it.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere(theta_resolution=200, phi_resolution=200)
        >>> decimated = sphere.decimate_binned(target_points=2000)
        >>> decimated.plot(show_edges=True, line_width=2)

        Remove about 90% of the points.

        >>> decimated = sphere.decimate_binned(0.9)

        Use an explicit bin grid, averaging the points in each bin.

        >>> decimated = sphere.decimate_binned(
        ...     divisions=20, point_generation='bin_averages'
        ... )

        """
        # VTK returns an empty mesh for any other cell, rather than an error
        _check_all_triangles(self, operation='decimation')
        _validation.check_contains(
            get_args(_BinnedPointGenerationOptions),
            must_contain=point_generation,
            name='point_generation',
        )
        if [target_reduction, target_points, divisions].count(None) != 2:
            msg = 'Specify exactly one of `target_reduction`, `target_points` or `divisions`.'
            raise ValueError(msg)

        averaging = point_generation == 'bin_averages'

        # VTK converts integer arrays to float32 and fails on string arrays, so
        # only float64 ids go through the filter and the data is gathered after
        source = pv.PolyData()
        source.SetPoints(self.GetPoints())
        source.SetPolys(self.GetPolys())
        source.cell_data['vtkOriginalCellIds'] = np.arange(self.n_cells, dtype=float)
        # Averaged point data has to be averaged by VTK, so those arrays go through it
        if averaging:
            for name, array in self.point_data.items():
                if np.issubdtype(array.dtype, np.floating):
                    source.point_data[name] = array
                elif np.issubdtype(array.dtype, np.number):
                    source.point_data[name] = array.astype(float)
        else:
            source.point_data['vtkOriginalPointIds'] = np.arange(self.n_points, dtype=float)
        # Unused points would stretch the bounds the bins span, so drop any there are
        used = np.zeros(self.n_points, dtype=bool)
        used[self.regular_faces.ravel()] = True
        if not used.all():
            source = source.remove_unused_points()
        sizes = np.ptp(np.reshape(source.bounds, (3, 2)), axis=1)

        def _per_axis(edge: float) -> NDArray[np.int_]:
            """Return the divisions per axis for cubic bins ``edge`` wide."""
            return np.maximum(np.round(sizes / edge), 1).astype(int)

        def _binned(divs: VectorLikeInt, *, progress_bar: bool) -> PolyData:
            """Run the binned decimation with the given divisions per axis."""
            alg = _vtk.vtkBinnedDecimation()
            alg.SetInputData(source)
            alg.SetPointGenerationMode(getattr(alg, point_generation.upper()))
            alg.ProducePointDataOn()
            alg.ProduceCellDataOn()
            alg.AutoAdjustNumberOfDivisionsOff()
            alg.SetNumberOfDivisions(*(int(d) for d in divs))
            _update_alg(alg, progress_bar=progress_bar, message='Decimating Mesh')
            return _get_output(alg, output_type=pv.PolyData)

        if divisions is not None:
            # One number sets the longest axis and the others follow with cubic bins
            if np.ndim(divisions) == 0:
                longest = _validation.validate_number(
                    cast('int', divisions),
                    must_have_dtype=int,
                    must_be_in_range=[1, np.inf],
                    name='divisions',
                )
                divs = _per_axis(max(sizes.max(), np.finfo(float).tiny) / longest)
            else:
                divs = _validation.validate_array3(
                    divisions,
                    must_have_dtype=int,
                    must_be_in_range=[1, np.inf],
                    dtype_out=int,
                    name='divisions',
                )
            mesh = _binned(divs, progress_bar=progress_bar)
        else:
            if target_reduction is not None:
                reduction = _validation.validate_number(
                    target_reduction,
                    must_be_in_range=[0, 1],
                    strict_upper_bound=True,
                    name='target_reduction',
                )
                target = max(round(source.n_points * (1 - reduction)), 1)
            else:
                target = _validation.validate_number(
                    cast('int', target_points),
                    must_have_dtype=int,
                    must_be_in_range=[1, np.inf],
                    name='target_points',
                )
            mesh = _bin_to_target(sizes, target, _binned, progress_bar=progress_bar)
            # Far apart parts or the bin limit can leave the result well short
            if mesh.n_points < 0.5 * min(target, source.n_points):
                extent = ' x '.join(f'{size:.3g}' for size in sizes)
                msg = (
                    f'`decimate_binned` kept {mesh.n_points} of the {target} target points. '
                    f'The bins span the bounds of the mesh ({extent}) and are limited to '
                    '2**28, so parts smaller than a bin merge away. Remove parts far from '
                    'the rest of the mesh, or use `decimate_pro`.'
                )
                warn_external(msg)

        # Gather the input arrays at the ids VTK carried through, keeping their dtypes
        cell_ids = mesh.cell_data.pop('vtkOriginalCellIds').astype(int)
        mesh.cell_data.update(
            {name: array[cell_ids] for name, array in self.cell_data.items()}, copy=False
        )
        if not averaging:
            point_ids = mesh.point_data.pop('vtkOriginalPointIds').astype(int)
            mesh.point_data.update(
                {name: array[point_ids] for name, array in self.point_data.items()}, copy=False
            )
            # VTK writes single precision points, so take the kept points from the input
            if point_generation == 'bin_points':
                mesh.points = self.points[point_ids]
        _copy_active_attributes(self, mesh)
        mesh.field_data.update(self.field_data)

        if inplace:
            self.copy_from(mesh, deep=False)
            return self

        return mesh

    def compute_normals(  # type: ignore[misc]
        self: PolyData,
        *,
        cell_normals: bool = True,
        point_normals: bool = True,
        split_vertices: bool = False,
        flip_normals: bool = False,
        consistent_normals: bool = True,
        auto_orient_normals: bool = False,
        non_manifold_traversal: bool = True,
        feature_angle: float = 30.0,
        recompute: bool = True,
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Compute point and/or cell normals for a mesh.

        The filter can reorder polygons to ensure consistent
        orientation across polygon neighbors. Sharp edges can be split
        and points duplicated with separate normals to give crisp
        (rendered) surface definition. It is also possible to globally
        flip the normal orientation.

        The algorithm works by determining normals for each polygon
        and then averaging them at shared points. When sharp edges are
        present, the edges are split and new points generated to
        prevent blurry edges (due to Phong shading).

        Requested normals are stored as the active ``"Normals"`` array of the
        point data and/or cell data (see ``recompute``). A previously active
        normals array with another name is kept as an inactive array. Normals
        that are not requested are left unchanged.

        .. warning::

           - Normals can only be computed for polygons and triangle strips.
             A mesh with only vertex or line cells is returned unchanged if it
             already has active normals of a requested kind.
           - Triangle strips are broken up into triangle polygons.
             You may want to restrip the triangles.

        Parameters
        ----------
        cell_normals : bool, default: True
            Calculation of cell normals.

        point_normals : bool, default: True
            Calculation of point normals.

        split_vertices : bool, default: False
            Splitting of sharp edges. Indices to the original points are
            tracked in the ``"pyvistaOriginalPointIds"`` array.

        flip_normals : bool, default: False
            Set global flipping of normal orientation. Flipping
            modifies both the normal direction and the order of a
            cell's points.

        consistent_normals : bool, default: True
            Enforcement of consistent polygon ordering.

        auto_orient_normals : bool, default: False
            Turn on/off the automatic determination of correct normal
            orientation. NOTE: This assumes a completely closed
            surface (that is, no boundary edges) and no non-manifold
            edges. If these constraints do not hold, all bets are
            off. This option adds some computational complexity, and
            is useful if you do not want to have to inspect the
            rendered image to determine whether to turn on the
            ``flip_normals`` flag. However, this flag can work with
            the ``flip_normals`` flag, and if both are set, all the
            normals in the output will point "inward".

        non_manifold_traversal : bool, default: True
            Turn on/off traversal across non-manifold edges. Changing
            this may prevent problems where the consistency of
            polygonal ordering is corrupted due to topological
            loops.

        feature_angle : float, default: 30.0
            The angle that defines a sharp edge. If the difference in
            angle across neighboring polygons is greater than this
            value, the shared edge is considered "sharp".

        recompute : bool, default: True
            Recompute normals that already exist as
            :attr:`~pyvista.DataSetAttributes.active_normals`. If ``False`` and
            every requested kind of normals (point and/or cell) is already
            active, the mesh is returned unchanged and all other options are
            ignored. Otherwise, all requested normals are recomputed as with
            ``True``.

            .. versionadded:: 0.50

        inplace : bool, default: False
            Updates mesh in-place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Raises
        ------
        TypeError
            If the mesh contains only ``LINE`` or ``VERTEX`` cell types and has
            no active normals of a requested kind.

        Returns
        -------
        pyvista.PolyData
            Updated mesh with cell and point normals.

        See Also
        --------
        pyvista.PolyData.point_normals
            Returns the array of point normals.
        pyvista.PolyData.cell_normals
            Returns the array of cell normals.
        pyvista.PolyDataFilters.flip_normal_vectors
            Flip cell and point normals.
        pyvista.PolyDataFilters.flip_faces
            Flip the orientation of the faces.

        Examples
        --------
        Compute the point normals of the surface of a sphere.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> sphere = sphere.compute_normals(cell_normals=False)
        >>> normals = sphere['Normals']
        >>> normals.shape
        (842, 3)

        Alternatively, create a new mesh when computing the normals
        and compute both cell and point normals.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> sphere_with_norm = sphere.compute_normals()
        >>> sphere_with_norm.point_data['Normals'].shape
        (842, 3)
        >>> sphere_with_norm.cell_data['Normals'].shape
        (1680, 3)

        Existing normals are recomputed by default, so they can be flipped.

        >>> sphere = pv.Sphere()
        >>> float(sphere.point_data['Normals'][0, 2])
        1.0
        >>> flipped = sphere.compute_normals(flip_normals=True)
        >>> float(flipped.point_data['Normals'][0, 2])
        -1.0

        With ``recompute=False``, the existing point normals are kept when only
        point normals are requested.

        >>> kept = sphere.compute_normals(
        ...     cell_normals=False, flip_normals=True, recompute=False
        ... )
        >>> float(kept.point_data['Normals'][0, 2])
        1.0

        The sphere has no cell normals, so requesting both recomputes both.

        >>> flipped = sphere.compute_normals(flip_normals=True, recompute=False)
        >>> float(flipped.point_data['Normals'][0, 2])
        -1.0

        """
        old_normals = (
            (point_normals, self.point_data.active_normals_name),
            (cell_normals, self.cell_data.active_normals_name),
        )
        requested = [name for compute, name in old_normals if compute]
        no_polygons = (self.n_verts + self.n_lines) == self.n_cells
        if (not recompute and all(name is not None for name in requested)) or (
            no_polygons and any(name is not None for name in requested)
        ):
            return self if inplace else self.copy(deep=False)
        if no_polygons:
            msg = (
                'Normals cannot be computed for PolyData containing only vertex cells '
                '(e.g. point clouds)\n'
                'and/or line cells. The PolyData cells must be polygons (e.g. triangle cells).'
            )
            raise TypeError(msg)

        normal = _vtk.vtkPolyDataNormals()
        normal.SetComputeCellNormals(cell_normals)
        normal.SetComputePointNormals(point_normals)
        normal.SetSplitting(split_vertices)
        normal.SetFlipNormals(flip_normals)
        normal.SetConsistency(consistent_normals)
        normal.SetAutoOrientNormals(auto_orient_normals)
        normal.SetNonManifoldTraversal(non_manifold_traversal)
        normal.SetFeatureAngle(feature_angle)

        # vtkPolyDataNormals reuses any active normals, so hide them all from it
        input_mesh = self.copy(deep=False)
        input_mesh.point_data.active_normals_name = None
        input_mesh.cell_data.active_normals_name = None
        if split_vertices:
            # Track the original point indices
            input_mesh.copy_meta_from(self, deep=True)
            input_mesh.point_data['pyvistaOriginalPointIds'] = np.arange(
                input_mesh.n_points, dtype=np.dtype(pv.ID_TYPE)
            )
        normal.SetInputData(input_mesh)
        _update_alg(normal, progress_bar=progress_bar, message='Computing Normals')

        mesh = _get_output(normal, output_type=pv.PolyData)
        attributes = (mesh.point_data, mesh.cell_data)
        if any(
            compute and data.active_normals_name != 'Normals'
            for data, (compute, _) in zip(attributes, old_normals, strict=True)
        ):  # pragma: no cover
            msg = (
                'Normals could not be computed for unknown reasons.\n'
                'Please report the issue at https://github.com/pyvista/pyvista/issues.'
            )
            raise RuntimeError(msg)
        for data, (compute, name) in zip(attributes, old_normals, strict=True):
            if not compute and name is not None:
                data.active_normals_name = name

        if inplace:
            self.copy_from(mesh, deep=False)
            return self

        return mesh

    def clip_closed_surface(  # type: ignore[misc]
        self: PolyData,
        normal: VectorLikeFloat | _NormalsLiteral | None = None,
        *,
        origin: VectorLikeFloat | None = None,
        tolerance: float = 1e-06,
        inplace: bool = False,
        progress_bar: bool = False,
        plane: PolyData | None = None,
    ) -> PolyData:
        """Clip a closed polydata surface with a plane.

        The origin and normal may be set explicitly or implicitly using a
        :func:`~pyvista.Plane`.

        If no parameters are given, the clip will occur in the center
        of the dataset along the x-axis.

        This currently only supports one plane but could be
        implemented to handle a plane collection.

        It will produce a new closed surface by creating new polygonal
        faces where the input data was clipped.

        Non-manifold surfaces should not be used as input for this
        filter. The input surface should have no open edges, and must
        not have any edges that are shared by more than two faces. In
        addition, the input surface should not self-intersect, meaning
        that the faces of the surface should only touch at their
        edges.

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

        tolerance : float, optional
            The tolerance for creating new points while clipping. If
            the tolerance is too small, then degenerate triangles
            might be produced.

        inplace : bool, default: False
            Updates mesh in-place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        plane : PolyData, optional
            :func:`~pyvista.Plane` mesh to use for clipping. Use this as an
            alternative to setting ``origin`` and ``normal``. The mean of the
            plane's normal vectors is used for the ``normal`` parameter and
            the mean of the plane's points is used for the ``origin`` parameter.

            .. versionadded:: 0.47

        Returns
        -------
        pyvista.PolyData
            The clipped mesh. The point and cell data of the input are not
            carried over to it.

        Notes
        -----
        This filter is not available on a :class:`~pyvista.MultiBlock`. Use
        :meth:`~pyvista.DataObjectFilters.clip` or
        :meth:`~pyvista.DataObjectFilters.clip_box` for a composite, or apply this
        filter to each block with :meth:`~pyvista.CompositeFilters.generic_filter`.

        Examples
        --------
        Clip a sphere in the negative Z direction centered at the origin.
        This will leave behind half a sphere in the negative Z direction.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> clipped_mesh = sphere.clip_closed_surface('-z')
        >>> clipped_mesh.plot(show_edges=True, line_width=3)

        Clip the sphere at the XY plane and leave behind half the
        sphere in the positive Z direction. Shift the clip upwards to
        leave a smaller mesh behind.

        >>> clipped_mesh = sphere.clip_closed_surface('z', origin=[0, 0, 0.3])
        >>> clipped_mesh.plot(show_edges=True, line_width=3)

        """
        # verify it is manifold
        if not self.is_manifold:
            msg = 'This surface appears to be non-manifold.'
            raise ValueError(msg)
        origin_, normal_ = _validate_plane_origin_and_normal(
            self, origin, normal, plane, default_normal='x'
        )
        # create the plane for clipping
        vtk_plane = generate_plane(normal_, origin_)
        collection = _vtk.vtkPlaneCollection()
        collection.AddItem(vtk_plane)

        alg = _vtk.vtkClipClosedSurface()
        alg.SetGenerateFaces(True)
        alg.SetInputDataObject(self)
        alg.SetTolerance(tolerance)
        alg.SetClippingPlanes(collection)
        _update_alg(alg, progress_bar=progress_bar, message='Clipping Closed Surface')
        result = _get_output(alg, output_type=pv.PolyData)

        if inplace:
            self.copy_from(result, deep=False)
            return self
        else:
            return result

    def fill_holes(  # type: ignore[misc]
        self: PolyData,
        hole_size: float,
        *,
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:  # pragma: no cover
        """Fill holes in a :class:`pyvista.PolyData` or :vtk:`vtkPolyData` object.

        Holes are identified by locating boundary edges, linking them
        together into loops, and then triangulating the resulting
        loops. Note that you can specify an approximate limit to the
        size of the hole that can be filled.

        .. warning::
           This method is known to segfault. Use at your own risk.

        Parameters
        ----------
        hole_size : float
            Specifies the maximum hole size to fill. This is
            represented as a radius to the bounding circumsphere
            containing the hole. Note that this is an approximate
            area; the actual area cannot be computed without first
            triangulating the hole.

        inplace : bool, default: False
            Return new mesh or overwrite input.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Mesh with holes filled if ``inplace=False``.

        Examples
        --------
        Create a partial sphere with a hole and then fill it.

        >>> import pyvista as pv
        >>> sphere_with_hole = pv.Sphere(end_theta=330)
        >>> sphere = sphere_with_hole.fill_holes(1000)  # doctest:+SKIP
        >>> edges = sphere.extract_feature_edges(
        ...     feature_edges=False, manifold_edges=False
        ... )  # doctest:+SKIP
        >>> assert edges.n_cells == 0  # doctest:+SKIP

        """
        alg = _vtk.vtkFillHolesFilter()
        alg.SetHoleSize(hole_size)
        alg.SetInputData(self)
        _update_alg(alg, progress_bar=progress_bar, message='Filling Holes')

        mesh = _get_output(alg, output_type=pv.PolyData)
        if inplace:
            self.copy_from(mesh, deep=False)
            return self
        return mesh

    def clean(  # type: ignore[misc]
        self: PolyData,
        *,
        point_merging: bool = True,
        tolerance: float | None = None,
        lines_to_points: bool = True,
        polys_to_lines: bool = True,
        strips_to_polys: bool = True,
        inplace: bool = False,
        absolute: bool = True,
        progress_bar: bool = False,
        **kwargs,
    ) -> PolyData:
        """Clean the mesh.

        This merges duplicate points, removes unused points, and/or
        removes degenerate cells.

        Parameters
        ----------
        point_merging : bool, optional
            Enables point merging. ``True`` by default.

        tolerance : float, optional
            Set merging tolerance. When enabled merging is set to
            absolute distance. If ``absolute`` is ``False``, then the
            merging tolerance is a fraction of the bounding box
            length. The alias ``merge_tol`` is also excepted.

        lines_to_points : bool, optional
            Enable or disable the conversion of degenerate lines to
            points. Enabled by default.

        polys_to_lines : bool, optional
            Enable or disable the conversion of degenerate polys to
            lines. Enabled by default.

        strips_to_polys : bool, optional
            Enable or disable the conversion of degenerate strips to
            polys.

        inplace : bool, default: False
            Updates mesh in-place.

        absolute : bool, optional
            Control if ``tolerance`` is an absolute distance or a
            fraction.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        **kwargs : dict, optional
            Accepts for ``merge_tol`` to replace the ``tolerance``
            keyword argument. This may be deprecated in future.

        Returns
        -------
        pyvista.PolyData
            Cleaned mesh.

        See Also
        --------
        remove_unused_points
            Strictly remove unused points `without` merging points.
        :meth:`~pyvista.DataObjectFilters.cell_quality`
        :meth:`~pyvista.DataObjectFilters.cell_validator`
        :meth:`~pyvista.DataObjectFilters.validate_mesh`

        Examples
        --------
        Create a mesh with a degenerate face and then clean it,
        removing the degenerate face

        >>> import pyvista as pv
        >>> import numpy as np
        >>> points = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0]], dtype=np.float32)
        >>> faces = np.array([3, 0, 1, 2, 3, 0, 2, 2])
        >>> mesh = pv.PolyData(points, faces)
        >>> mout = mesh.clean()
        >>> mout.faces  # doctest:+SKIP
        array([3, 0, 1, 2])

        """
        if tolerance is None:
            tolerance = kwargs.pop('merge_tol', None)
        assert_empty_kwargs(**kwargs)
        alg = _vtk.vtkCleanPolyData()
        alg.SetPointMerging(point_merging)
        alg.SetConvertLinesToPoints(lines_to_points)
        alg.SetConvertPolysToLines(polys_to_lines)
        alg.SetConvertStripsToPolys(strips_to_polys)
        if isinstance(tolerance, (int, float)):
            if absolute:
                alg.ToleranceIsAbsoluteOn()
                alg.SetAbsoluteTolerance(tolerance)
            else:
                alg.SetTolerance(tolerance)
        alg.SetInputData(self)
        _update_alg(alg, progress_bar=progress_bar, message='Cleaning')
        output = _get_output(alg, output_type=pv.PolyData)

        # Check output so no segfaults occur
        if output.n_points < 1 and self.n_cells > 0:
            msg = 'Clean tolerance is too high. Empty mesh returned.'
            raise ValueError(msg)

        if inplace:
            self.copy_from(output, deep=False)
            return self
        return output

    def geodesic(  # type: ignore[misc]
        self: PolyData,
        start_vertex: int,
        end_vertex: int,
        *,
        inplace: bool = False,
        keep_order: bool = True,
        use_scalar_weights: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Calculate the geodesic path between two vertices using Dijkstra's algorithm.

        This will add an array titled ``'vtkOriginalPointIds'`` of the input
        mesh's point ids to the output mesh. The default behavior of the
        underlying :vtk:`vtkDijkstraGraphGeodesicPath` filter is that the
        geodesic path is reversed in the resulting mesh. This is overridden
        in PyVista by default.

        Parameters
        ----------
        start_vertex : int
            Vertex index indicating the start point of the geodesic segment.

        end_vertex : int
            Vertex index indicating the end point of the geodesic segment.

        inplace : bool, default: False
            Whether the input mesh should be replaced with the path. The
            geodesic path is always returned.

        keep_order : bool, default: True
            If ``True``, the points of the returned path are guaranteed
            to start with the start vertex (as opposed to the end vertex).

            .. versionadded:: 0.32.0

        use_scalar_weights : bool, default: False
            If ``True``, use scalar values in the edge weight.
            This only works for point data.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            ``PolyData`` object consisting of the line segment between the
            two given vertices. If ``inplace`` is ``True`` this is the
            same object as the input mesh.

        Examples
        --------
        Plot the path between two points on the random hills mesh.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> hills = examples.load_random_hills()
        >>> path = hills.geodesic(560, 5820)
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(hills)
        >>> _ = pl.add_mesh(path, line_width=5, color='k')
        >>> pl.show()

        """
        if not (0 <= start_vertex < self.n_points and 0 <= end_vertex < self.n_points):
            msg = 'Invalid point indices.'
            raise IndexError(msg)
        _check_all_triangles(self, operation='geodesic path')

        dijkstra = _vtk.vtkDijkstraGraphGeodesicPath()
        dijkstra.SetInputData(self)
        dijkstra.SetStartVertex(start_vertex)
        dijkstra.SetEndVertex(end_vertex)
        dijkstra.SetUseScalarWeights(use_scalar_weights)
        _update_alg(dijkstra, progress_bar=progress_bar, message='Calculating the Geodesic Path')
        original_ids = vtk_id_list_to_array(dijkstra.GetIdList())

        output = _get_output(dijkstra, output_type=pv.PolyData)
        if output.is_empty:
            msg = (
                f'There is no path between vertices {start_vertex} and {end_vertex}. '
                'It is likely the vertices belong to disconnected regions.'
            )
            raise ValueError(msg)

        output['vtkOriginalPointIds'] = original_ids

        # ensure proper order if requested
        if keep_order and original_ids[0] == end_vertex:
            output.points[...] = output.points[::-1, :]
            output['vtkOriginalPointIds'] = output['vtkOriginalPointIds'][::-1]

        if inplace:
            self.copy_from(output, deep=False)
            return self

        return output

    def geodesic_distance(  # type: ignore[misc]
        self: PolyData,
        start_vertex: int,
        end_vertex: int,
        *,
        use_scalar_weights: bool = False,
        progress_bar: bool = False,
    ) -> float:
        """Calculate the geodesic distance between two vertices using Dijkstra's algorithm.

        Parameters
        ----------
        start_vertex : int
            Vertex index indicating the start point of the geodesic segment.

        end_vertex : int
            Vertex index indicating the end point of the geodesic segment.

        use_scalar_weights : bool, default: False
            If ``True``, use scalar values in the edge weight.
            This only works for point data.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        float
            Length of the geodesic segment.

        Examples
        --------
        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> length = sphere.geodesic_distance(0, 100)
        >>> f'Length is {length:.3f}'
        'Length is 0.812'

        """
        path = self.geodesic(start_vertex, end_vertex, use_scalar_weights=use_scalar_weights)
        sizes = path.compute_cell_sizes(
            length=True,
            area=False,
            volume=False,
            progress_bar=progress_bar,
        )
        distance = np.sum(sizes['Length'])
        del path
        del sizes
        return distance

    def ray_trace(  # type: ignore[misc]
        self: PolyData,
        origin: VectorLikeFloat,
        end_point: VectorLikeFloat,
        *,
        first_point: bool = False,
        plot: bool = False,
        off_screen: bool | None = None,
    ) -> tuple[NDArray[np.floating], NDArray[np.int_]]:
        """Perform a single ray trace calculation.

        This requires a mesh and a line segment defined by an origin
        and ``end_point``.

        .. warning::

            This filter uses the mesh's :attr:`~pyvista.PolyData.obbTree` property internally to
            compute the intersection. Since the obb tree is cached, the intersection may not be
            valid if the mesh's geometry is modified in between filter calls.

        Parameters
        ----------
        origin : VectorLikeFloat
            Start of the line segment.

        end_point : VectorLikeFloat
            End of the line segment.

        first_point : bool, default: False
            Returns intersection of first point only.

        plot : bool, default: False
            Whether to plot the ray trace results.

        off_screen : bool, optional
            Plots off screen when ``plot=True``. Used for unit testing.

        Returns
        -------
        intersection_points : numpy.ndarray
            Location of the intersection points. Empty array if no
            intersections.

        intersection_cells : numpy.ndarray
            Indices of the intersection cells. Empty array if no
            intersections.

        See Also
        --------
        PolyDataFilters.multi_ray_trace
        DataSet.intersect_with_line
        DataSet.find_closest_cell
        DataSet.find_containing_cell
        DataSet.find_cells_along_line
        DataSet.find_cells_within_bounds
        :ref:`ray_trace_moeller_example`
            Example of ray-tracing using the Moeller-Trumbore intersection algorithm.
        DataSet.find_cells_within_bounds

        Examples
        --------
        Compute the intersection between a ray from the origin to
        ``[1, 0, 0]`` and a sphere with radius 0.5 centered at the
        origin.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> point, cell = sphere.ray_trace([0, 0, 0], [1, 0, 0], first_point=True)
        >>> f'Intersected at {point[0]:.3f} {point[1]:.3f} {point[2]:.3f}'
        'Intersected at 0.499 0.000 0.000'

        Show a plot of the ray trace.

        >>> point, cell = sphere.ray_trace([0, 0, 0], [1, 0, 0], plot=True)

        """
        intersection_points, intersection_cells = self.intersect_with_line(
            origin, end_point, deduplicate_points=True
        )

        has_intersection = intersection_points.shape[0] >= 1
        if first_point and has_intersection:
            intersection_points = intersection_points[0]

        if plot:
            pl = pv.Plotter(off_screen=off_screen)
            pl.add_mesh(self, label='Test Mesh')
            segment = np.array([origin, end_point])
            pl.add_lines(segment, color='b', label='Ray Segment')
            pl.add_mesh(intersection_points, color='r', point_size=10, label='Intersection Points')
            pl.add_legend()
            pl.add_axes()
            pl.show()

        return intersection_points, intersection_cells

    def multi_ray_trace(  # type:ignore[misc]
        self: PolyData,
        origins: MatrixLikeFloat,
        directions: MatrixLikeFloat,
        *,
        first_point: bool = False,
        retry: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.intp], NDArray[np.intp]]:  # pragma: no cover
        """Perform multiple ray trace calculations.

        This requires a mesh with only triangular faces, an array of
        origin points and an equal sized array of direction vectors to
        trace along.

        The embree library used for vectorization of the ray traces is
        known to occasionally return no intersections where the VTK
        implementation would return an intersection. If the result
        appears to be missing some intersection points, set
        ``retry=True`` to run a second pass over rays that returned no
        intersections, using :func:`PolyDataFilters.ray_trace`.

        Parameters
        ----------
        origins : MatrixLikeFloat
            Starting point for each trace.

        directions : MatrixLikeFloat
            Direction vector for each trace.

        first_point : bool, default: False
            Returns intersection of first point only.

        retry : bool, default: False
            Will retry rays that return no intersections using
            :func:`PolyDataFilters.ray_trace`.

        Returns
        -------
        intersection_points : numpy.ndarray
            Location of the intersection points. Empty array if no
            intersections.

        intersection_rays : numpy.ndarray
            Indices of the ray for each intersection point. Empty array if no
            intersections.

        intersection_cells : numpy.ndarray
            Indices of the intersection cells. Empty array if no
            intersections.

        See Also
        --------
        PolyDataFilters.ray_trace
        DataSet.intersect_with_line
        DataSet.find_closest_cell
        DataSet.find_containing_cell
        DataSet.find_cells_along_line
        DataSet.find_cells_within_bounds

        Examples
        --------
        Compute the intersection between rays from the origin in
        directions ``[1, 0, 0]``, ``[0, 1, 0]`` and ``[0, 0, 1]``, and
        a sphere with radius 0.5 centered at the origin

        >>> import trimesh
        >>> import pyvista as pv  # doctest:+SKIP
        >>> sphere = pv.Sphere()  # doctest:+SKIP
        >>> points, rays, cells = sphere.multi_ray_trace(
        ...     [[0, 0, 0]] * 3,
        ...     [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        ...     first_point=True,
        ... )  # doctest:+SKIP
        >>> string = ', '.join(
        ...     [
        ...         f'({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f})'
        ...         for point in points
        ...     ]
        ... )  # doctest:+SKIP
        >>> f'Rays intersected at {string}'  # doctest:+SKIP
        'Rays intersected at (0.499, 0.000, 0.000), (0.000, 0.497, 0.000), (0.000, 0.000, 0.500)'

        """
        _check_all_triangles(self, operation='multi_ray_trace')

        try:
            import trimesh  # noqa: PLC0415

            if not trimesh.ray.has_embree:
                raise ImportError
        except ImportError:
            msg = (
                'To use multi_ray_trace please install trimesh, embree (v2.17.7) '
                'and pyembree/embreex with:\n'
                '\tconda install embree=2 trimesh pyembree\nOR\n'
                '\tpip install trimesh embreex'
            )
            raise ImportError(msg)

        origins = np.asarray(origins)
        directions = np.asarray(directions)
        tmesh = trimesh.Trimesh(self.points, self.regular_faces)
        locations, index_ray, index_tri = tmesh.ray.intersects_location(
            origins,
            directions,
            multiple_hits=not first_point,
        )
        if retry:
            # gather intersecting rays in lists
            loc_lst = locations.tolist()
            ray_lst = index_ray.tolist()
            tri_lst = index_tri.tolist()

            # find indices that trimesh failed on
            all_ray_indices = np.arange(len(origins))
            retry_ray_indices = np.setdiff1d(all_ray_indices, index_ray, assume_unique=True)

            # compute ray points for all failed rays at once
            origins_retry = origins[retry_ray_indices, :]  # shape (n_retry, 3)
            directions_retry = directions[retry_ray_indices, :]
            unit_directions = directions_retry / np.linalg.norm(
                directions_retry,
                axis=1,
                keepdims=True,
            )

            origin_to_centre_vectors = self.center - origins_retry  # shape (n_retry, 3)
            origin_to_centre_lengths = np.linalg.norm(
                origin_to_centre_vectors,
                axis=-1,
                keepdims=True,
            )
            second_points = origins_retry + unit_directions * (
                origin_to_centre_lengths + self.length
            )

            for id_r, origin, second_point in zip(
                retry_ray_indices, origins_retry, second_points, strict=True
            ):
                locs, indices = self.ray_trace(origin, second_point, first_point=first_point)
                if locs.any():
                    if first_point:
                        locs = locs.reshape([1, 3])
                    ray_lst.extend([id_r] * indices.size)
                    tri_lst.extend(indices)
                    loc_lst.extend(locs)

            # sort result arrays by ray index
            index_ray = np.array(ray_lst, dtype=np.intp)
            sorting_inds = index_ray.argsort()
            index_ray = index_ray[sorting_inds]
            index_tri = np.array(tri_lst, dtype=np.intp)[sorting_inds]
            locations = np.array(loc_lst, dtype=float)[sorting_inds]

        return locations, index_ray, index_tri

    def plot_boundaries(  # type: ignore[misc]
        self: PolyData,
        *,
        edge_color: ColorLike = 'red',
        line_width: int | None = None,
        progress_bar: bool = False,
        **kwargs,
    ) -> _ShowReturnType:
        """Plot boundaries of a mesh.

        Parameters
        ----------
        edge_color : ColorLike, default: "red"
            The color of the edges when they are added to the plotter.

        line_width : int, optional
            Width of the boundary lines.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        **kwargs : dict, optional
            All additional keyword arguments will be passed to
            :func:`pyvista.Plotter.add_mesh`.

        Returns
        -------
        pyvista.CameraPosition
            List of camera position, focal point, and view up.
            Returned when ``return_cpos`` is ``True``.

        Examples
        --------
        >>> from pyvista import examples
        >>> hills = examples.load_random_hills()
        >>> hills.plot_boundaries(line_width=10)

        """
        edges = DataSetFilters.extract_feature_edges(self, progress_bar=progress_bar)

        pl = pv.Plotter(
            off_screen=kwargs.pop('off_screen', None),
            notebook=kwargs.pop('notebook', None),
        )
        pl.add_mesh(
            edges,
            color=edge_color,
            style='wireframe',
            label='Edges',
            line_width=line_width,
        )
        pl.add_mesh(self, label='Mesh', **kwargs)
        pl.add_legend()
        return pl.show()

    def plot_normals(  # type: ignore[misc]
        self: PolyData,
        *,
        show_mesh: bool = True,
        mag: float = 1.0,
        flip: bool = False,
        use_every: int = 1,
        faces: bool = False,
        color: ColorLike | None = None,
        **kwargs,
    ) -> _ShowReturnType:
        """Plot the point normals of a mesh.

        Parameters
        ----------
        show_mesh : bool, default: True
            Plot the mesh itself.

        mag : float, default: 1.0
            Size magnitude of the normal arrows.

        flip : bool, default: False
            Flip the normal direction when ``True``.

        use_every : int, default: 1
            Display every nth normal. By default every normal is
            displayed. Display every tenth normal by setting this
            parameter to 10.

        faces : bool, default: False
            Plot face normals instead of the default point normals.

        color : ColorLike, optional
            Color of the arrows. Defaults to
            :attr:`pyvista.plotting.themes.Theme.edge_color`.

        **kwargs : dict, optional
            All additional keyword arguments will be passed to
            :func:`pyvista.Plotter.add_mesh`.

        Returns
        -------
        pyvista.CameraPosition
            List of camera position, focal point, and view up.
            Returned when ``return_cpos`` is ``True``.

        Examples
        --------
        Plot the point normals of a sphere.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere(phi_resolution=10, theta_resolution=10)
        >>> sphere.plot_normals(mag=0.1, show_edges=True)

        Plot the face normals of a sphere.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere(phi_resolution=10, theta_resolution=10)
        >>> sphere.plot_normals(mag=0.1, faces=True, show_edges=True)

        """
        pl = pv.Plotter(
            off_screen=kwargs.pop('off_screen', None),
            notebook=kwargs.pop('notebook', None),
        )
        if show_mesh:
            pl.add_mesh(self, **kwargs)

        color = pv.Color(color, default_color=pv.global_theme.edge_color)

        if faces:
            centers = self.cell_centers().points[::use_every]
            normals = self.cell_normals
        else:
            centers = self.points[::use_every]
            normals = self.point_normals

        if flip:
            normals *= -1

        pl.add_arrows(
            centers,
            normals[::use_every],
            mag=mag,
            color=color,
            show_scalar_bar=False,
        )

        return pl.show()

    def remove_points(  # type: ignore[misc, override]
        self: PolyData,
        remove: VectorLikeBool | VectorLikeInt | None = None,
        mode: _AdjacentCellsModeOptions = 'any',
        *,
        keep_scalars: bool | None = None,
        inplace: bool = False,
        ind: int | VectorLikeInt | VectorLikeBool | None = None,
        invert: bool | None = None,
        pass_point_ids: bool | None = None,
        pass_cell_ids: bool | None = None,
        progress_bar: bool | None = None,
    ) -> PolyData | tuple[PolyData, NDArray[np.signedinteger]]:
        """Rebuild a mesh by removing points.

        .. deprecated:: 0.49
            Returning a ``(mesh, ids)`` tuple is deprecated and only the mesh will be
            returned in a future version. Until then this filter returns one or the
            other depending on how it is called:

            - The points passed positionally or as ``remove`` return the tuple, and
              warn. Only all-triangle meshes are supported.
            - The points named ``ind``, or any of ``invert``, ``pass_point_ids``,
              ``pass_cell_ids`` and ``progress_bar``, return only the mesh from
              :meth:`pyvista.DataSetFilters.remove_points`, for any mesh. The ids that
              were the second return value are the ``'vtkOriginalPointIds'`` array, and
              :meth:`~pyvista.DataSet.clear_data` replaces ``keep_scalars``.

        Parameters
        ----------
        remove : VectorLikeBool | VectorLikeInt, optional
            If remove is a ``bool`` array, points that are ``True`` will
            be removed. Otherwise, it is treated as a list of
            indices. Only valid for all-triangle meshes.

        mode : str, default: "any"
            When ``'all'``, only faces containing all points flagged
            for removal will be removed.

        keep_scalars : bool, optional
            When ``True``, point and cell scalars will be passed on to
            the new mesh. Defaults to ``True`` and cannot be used when only the mesh
            is returned.

        inplace : bool, default: False
            Updates mesh in-place.

        ind : int | VectorLikeInt | VectorLikeBool, optional
            Point indices to remove, the same as ``remove``. Passing this returns only
            the mesh. See :meth:`pyvista.DataSetFilters.remove_points`.

        invert : bool, default: False
            Invert the selection. Passing this returns only the mesh.

        pass_point_ids : bool, default: True
            Add the ``'vtkOriginalPointIds'`` point array. Passing this returns only
            the mesh.

        pass_cell_ids : bool, default: True
            Add the ``'vtkOriginalCellIds'`` cell array. Passing this returns only the
            mesh.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress. Passing this returns only the
            mesh.

        Returns
        -------
        pyvista.PolyData | tuple[pyvista.PolyData, numpy.ndarray]
            Mesh without the points flagged for removal, and the indices of its points
            relative to the original mesh. The indices are returned with the mesh as a
            deprecated ``(mesh, ids)`` tuple unless one of ``ind``, ``invert``,
            ``pass_point_ids``, ``pass_cell_ids`` or ``progress_bar`` is passed, in
            which case only the mesh is returned.

        Examples
        --------
        Remove 150 points from a sphere.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> reduced_sphere = sphere.remove_points(ind=range(100, 250))
        >>> reduced_sphere.plot(show_edges=True, line_width=3)

        """
        # `ind` and the keywords this filter never had select the new return value
        if any(
            arg is not None for arg in (ind, invert, pass_point_ids, pass_cell_ids, progress_bar)
        ):
            if ind is not None and remove is not None:
                msg = 'Pass the points to remove with `ind` or `remove`, not both.'
                raise TypeError(msg)
            if keep_scalars is not None:
                msg = '`keep_scalars` cannot be used with the mesh return. Use `clear_data`.'
                raise TypeError(msg)
            ind = remove if ind is None else ind
            if ind is None:
                msg = "remove_points() missing required argument 'ind'"
                raise TypeError(msg)
            return DataSetFilters.remove_points(
                self,
                ind,
                mode,
                invert=invert is True,
                pass_point_ids=pass_point_ids is not False,
                pass_cell_ids=pass_cell_ids is not False,
                inplace=inplace,
                progress_bar=progress_bar is True,
            )

        if remove is None:
            msg = "remove_points() missing required argument 'ind'"
            raise TypeError(msg)
        # deprecated 0.49.0, convert to error in 0.52.0, remove 0.53.0
        warn_external(
            '`remove_points` will return only the mesh in a future version instead of a '
            '`(mesh, ids)` tuple. Pass the points to remove with `ind=` to opt in now; the '
            "original point ids are then kept as 'vtkOriginalPointIds'.",
            PyVistaDeprecationWarning,
        )
        keep_scalars = True if keep_scalars is None else keep_scalars
        remove_array = np.asarray(remove)

        # np.asarray will eat anything, so we have to weed out bogus inputs
        if not issubclass(remove_array.dtype.type, (np.bool_, np.integer)):
            msg = 'Remove must be either a mask or an integer array-like'
            raise TypeError(msg)

        if remove_array.dtype == np.bool_:
            if remove_array.size != self.n_points:
                msg = 'Mask different size than n_points'
                raise ValueError(msg)
            remove_mask = remove_array
        else:
            remove_mask = np.zeros(self.n_points, np.bool_)
            remove_mask[remove_array] = True

        _check_all_triangles(self, operation='remove_points')

        f = self.regular_faces
        vmask = remove_mask.take(f)
        fmask = ~vmask.all(1) if mode == 'all' else ~vmask.any(1)

        # Regenerate face and point arrays
        uni = np.unique(f.compress(fmask, 0), return_inverse=True)
        new_points = self.points.take(uni[0], 0)

        nfaces = fmask.sum()
        faces = cast(
            'NDArray[np.signedinteger]',
            np.reshape(uni[1], (nfaces, 3)).astype(pv.ID_TYPE, copy=False),
        )

        newmesh = pv.PolyData.from_regular_faces(new_points, faces, deep=True)
        ridx = uni[0]

        # Add scalars back to mesh if requested
        if keep_scalars:
            for key in self.point_data:
                newmesh.point_data[key] = self.point_data[key][ridx]

            for key in self.cell_data:
                try:
                    newmesh.cell_data[key] = self.cell_data[key][fmask]
                except (ValueError, TypeError, KeyError):  # pragma: no cover
                    warn_external(f'Unable to pass cell key {key} onto reduced mesh')

        # Return vtk surface and reverse indexing array
        if inplace:
            self.copy_from(newmesh, deep=False)
            return self, ridx
        return newmesh, ridx

    def _reverse_sense(  # type: ignore[misc]
        self: PolyData,
        *,
        reverse_cells: bool,
        reverse_normals: bool,
        inplace: bool,
        progress_bar: bool,
    ) -> PolyData:
        """Flip faces and/or normal vectors."""
        alg = _vtk.vtkReverseSense()
        alg.SetInputData(self)
        alg.SetReverseNormals(reverse_normals)
        alg.SetReverseCells(reverse_cells)
        _update_alg(alg, progress_bar=progress_bar)
        output = _get_output(alg, output_type=pv.PolyData)
        if inplace:
            self.copy_from(output, deep=False)
            return self
        return output

    def flip_faces(  # type: ignore[misc]
        self: PolyData,
        *,
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Flip the orientation of the faces.

        The flip is performed by reversing the order of indices in the cell
        connectivity list. In other libraries, this operation is sometimes
        referred to as "flip orientation", "reverse cells", "reverse face
        orientations", or similar.

        .. note::

            Polygon cells have an implicitly defined orientation, and reversing
            the ordering affects how normals are computed by filters like
            :meth:`~pyvista.PolyDataFilters.compute_normals`.

        .. note::
            This filter does not modify any existing normals which may be present
            in the dataset. Use :meth:`~pyvista.PolyDataFilters.flip_normal_vectors`
            to flip the normal vectors.

        .. warning::

            This filter does not produce the correct output for
            :attr:`~pyvista.CellType.TRIANGLE_STRIP` cells and emits a ``RuntimeWarning``,
            see https://gitlab.kitware.com/vtk/vtk/-/issues/18634.
            Use :meth:`~pyvista.PolyDataFilters.triangulate` to triangulate the mesh
            first.

        .. versionchanged:: 0.50
            A ``RuntimeWarning`` is emitted for a mesh with
            :attr:`~pyvista.CellType.TRIANGLE_STRIP` cells that have an even number of
            points.

        .. versionadded:: 0.45

        Parameters
        ----------
        inplace : bool, default: False
            Overwrites the original mesh in-place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Mesh with flipped faces.

        See Also
        --------
        pyvista.PolyDataFilters.flip_normal_vectors
            Flip the direction of the point and cell normals.
        pyvista.PolyDataFilters.compute_normals
            Compute new normals. Includes the option to flip the normals.
        pyvista.PolyData.point_normals
            Returns the array of point normals.
        pyvista.PolyData.cell_normals
            Returns the array of cell normals.

        Examples
        --------
        Flip the faces of a sphere. Show the point ids of the first cell
        before and after the flip.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> sphere.regular_faces[0]
        array([ 2, 30,  0]...)

        >>> sphere_flipped = sphere.flip_faces()
        >>> sphere_flipped.regular_faces[0]
        array([ 0, 30,  2]...)

        Note that the sphere also has pre-computed normals which have not been
        affected by this filter.

        >>> sphere.point_data['Normals'][0]
        pyvista_ndarray([0., 0., 1.], dtype=float32)

        >>> sphere_flipped.point_data['Normals'][0]
        pyvista_ndarray([0., 0., 1.], dtype=float32)

        """
        # Reversing a strip with an even number of points does not flip it
        if np.any(np.diff(self.strip_offsets) % 2 == 0):
            msg = (
                '`flip_faces` does not flip every TRIANGLE_STRIP cell. '
                'Use `triangulate` before flipping to flip them all.'
            )
            warn_external(msg, RuntimeWarning)
        return self._reverse_sense(
            reverse_cells=True,
            reverse_normals=False,
            inplace=inplace,
            progress_bar=progress_bar,
        )

    def flip_normal_vectors(  # type: ignore[misc]
        self: PolyData,
        *,
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Flip the direction of the mesh's point and cell normal vectors.

        This filter effectively multiplies the point and cell normals by ``-1``.
        It has no effect if no active normals are currently set.

        .. note::

            Polygon cells have an implicitly defined orientation which may differ
            from the orientation of the normal vectors. To ensure that the normals
            are consistent with this implicit definition, consider also using
            :meth:`~pyvista.PolyDataFilters.flip_faces` or re-computing normals with
            :meth:`~pyvista.PolyDataFilters.compute_normals` and enabling the
            ``flip_normals`` option.

        .. versionadded:: 0.45

        Parameters
        ----------
        inplace : bool, default: False
            Overwrites the original mesh in-place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Mesh with point and cell normal directions flipped.

        See Also
        --------
        pyvista.PolyDataFilters.flip_faces
            Flip the orientation of the faces.
        pyvista.PolyDataFilters.compute_normals
            Compute new normals. Includes the option to flip the normals.
        pyvista.PolyData.point_normals
            Returns the array of point normals.
        pyvista.PolyData.cell_normals
            Returns the array of cell normals.

        Examples
        --------
        Flip the normal vectors of a sphere. Show one of the normal vectors
        before and after the flip.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> sphere.point_data['Normals'][0]
        pyvista_ndarray([0., 0., 1.], dtype=float32)

        >>> sphere_flipped = sphere.flip_normal_vectors()
        >>> sphere_flipped.point_data['Normals'][0]
        pyvista_ndarray([-0., -0., -1.], dtype=float32)

        Note that the sphere's cell ordering has not been affected by this filter.

        >>> sphere.regular_faces[0]
        array([ 2, 30,  0]...)

        >>> sphere_flipped.regular_faces[0]
        array([ 2, 30,  0]...)

        """
        return self._reverse_sense(
            reverse_cells=False,
            reverse_normals=True,
            inplace=inplace,
            progress_bar=progress_bar,
        )

    def delaunay_2d(  # type: ignore[misc]
        self: PolyData,
        *,
        tol: float = 1e-05,
        alpha: float = 0.0,
        offset: float = 1.0,
        bound: bool = False,
        inplace: bool = False,
        edge_source: PolyData | None = None,
        progress_bar: bool = False,
    ) -> PolyData:
        """Apply a 2D Delaunay filter along the best fitting plane.

        This filter can be used to generate a 2d surface from a set of
        points on a plane. If you want to create a surface from a
        point cloud, see :func:`pyvista.PolyDataFilters.reconstruct_surface`.

        Parameters
        ----------
        tol : float, default: 1e-05
            Specify a tolerance to control discarding of closely
            spaced points. This tolerance is specified as a fraction
            of the diagonal length of the bounding box of the points.

        alpha : float, default: 0.0
            Specify alpha (or distance) value to control output of
            this filter. For a non-zero alpha value, only edges or
            triangles contained within a sphere centered at mesh
            vertices will be output. Otherwise, only triangles will be
            output.

        offset : float, default: 1.0
            Specify a multiplier to control the size of the initial,
            bounding Delaunay triangulation.

        bound : bool, default: False
            Boolean controls whether bounding triangulation points
            and associated triangles are included in the
            output. These are introduced as an initial triangulation
            to begin the triangulation process. This feature is nice
            for debugging output.

        inplace : bool, default: False
            If ``True``, overwrite this mesh with the triangulated
            mesh.

        edge_source : pyvista.PolyData, optional
            Specify the source object used to specify constrained
            edges and loops. If set, and lines/polygons are defined, a
            constrained triangulation is created. The lines/polygons
            are assumed to reference points in the input point set
            (that is, point ids are identical in the input and
            source).

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Mesh from the 2D Delaunay filter.

        Examples
        --------
        .. autoopengraph_thumbnail:: 2

        First, generate 30 points on circle and plot them.

        >>> import pyvista as pv
        >>> points = pv.Polygon(n_sides=30).points
        >>> circle = pv.PolyData(points)
        >>> circle.plot(show_edges=True, point_size=15)

        Use :func:`delaunay_2d` to fill the interior of the circle.

        >>> filled_circle = circle.delaunay_2d()
        >>> filled_circle.plot(show_edges=True, line_width=5)

        Use the ``edge_source`` parameter to create a constrained Delaunay
        triangulation and plot it.

        >>> squar = pv.Polygon(n_sides=4, radius=8, fill=False)
        >>> squar = squar.rotate_z(45, inplace=False)
        >>> circ0 = pv.Polygon(center=(2, 3, 0), n_sides=30, radius=1)
        >>> circ1 = pv.Polygon(center=(-2, -3, 0), n_sides=30, radius=1)
        >>> comb = circ0.append_polydata(circ1, squar)
        >>> tess = comb.delaunay_2d(edge_source=comb)
        >>> tess.plot(cpos='xy', show_edges=True)

        """
        alg = _vtk.vtkDelaunay2D()
        alg.SetProjectionPlaneMode(_vtk.VTK_BEST_FITTING_PLANE)
        alg.SetInputDataObject(self)
        alg.SetTolerance(tol)
        alg.SetAlpha(alpha)
        alg.SetOffset(offset)
        alg.SetBoundingTriangulation(bound)
        if edge_source is not None:
            alg.SetSourceData(edge_source)
        _update_alg(alg, progress_bar=progress_bar, message='Computing 2D Triangulation')

        # Sometimes lines are given in the output. The
        # `.triangulate()` filter cleans those
        mesh = _get_output(alg, output_type=pv.PolyData).triangulate()
        if inplace:
            self.copy_from(mesh, deep=False)
            return self
        return mesh

    def compute_arc_length(self: PolyData, *, progress_bar: bool = False) -> PolyData:  # type: ignore[misc]
        """Compute the arc length over the length of the probed line.

        It adds a new point-data array named ``"arc_length"`` with the
        computed arc length for each of the polylines in the
        input. For all other cell types, the arc length is set to 0.

        Parameters
        ----------
        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Mesh with the ``"arc_length"`` point data array.

        Examples
        --------
        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> path = sphere.geodesic(0, 100)
        >>> length = path.compute_arc_length()['arc_length'][-1]
        >>> f'Length is {length:.3f}'
        'Length is 0.812'

        This is identical to the ``geodesic_distance``.

        >>> length = sphere.geodesic_distance(0, 100)
        >>> f'Length is {length:.3f}'
        'Length is 0.812'

        You can also plot the ``arc_length``.

        >>> arc = path.compute_arc_length()
        >>> arc.plot(scalars='arc_length')

        """
        alg = _vtk.vtkAppendArcLength()
        alg.SetInputData(self)
        _update_alg(alg, progress_bar=progress_bar, message='Computing the Arc Length')
        return _get_output(alg, output_type=pv.PolyData)

    def project_points_to_plane(  # type: ignore[misc]
        self: PolyData,
        *,
        origin: VectorLikeFloat | None = None,
        normal: VectorLikeFloat | _NormalsLiteral | None = None,
        inplace: bool = False,
        plane: PolyData | None = None,
    ) -> PolyData:
        """Project points of this mesh to a plane.

        The origin and normal may be set explicitly or implicitly using a
        :func:`~pyvista.Plane`.

        Parameters
        ----------
        origin : VectorLikeFloat, optional
            Plane origin. Defaults to the approximate center of the
            input mesh minus half the length of the input mesh in the
            direction of the normal.

        normal : VectorLikeFloat | str, optional
            Length-3 vector for the plane's normal. Can also
            be specified as a string conventional direction such as
            ``'x'`` for ``(1, 0, 0)`` or ``'-x'`` for ``(-1, 0, 0)``, etc.
            The ``'z'`` direction is used by default.

        inplace : bool, default: False
            Whether to overwrite the original mesh with the projected
            points.

        plane : PolyData, optional
            :func:`~pyvista.Plane` mesh to project to. Use this as an
            alternative to setting ``origin`` and ``normal``. The mean of the
            plane's normal vectors is used for the ``normal`` parameter and
            the mean of the plane's points is used for the ``origin`` parameter.

            .. versionadded:: 0.47

        Returns
        -------
        pyvista.PolyData
            The points of this mesh projected onto a plane.

        See Also
        --------
        :ref:`project_points_tessellate_example`

        Examples
        --------
        Flatten a sphere to the XY plane.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> projected = sphere.project_points_to_plane()

        Plot the projected sphere along with the original.

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(projected, show_edges=True, line_width=3)
        >>> _ = pl.add_mesh(sphere)
        >>> _ = pl.show_grid()
        >>> cpos = pv.CameraPosition(
        ...     position=(2.5, 2.5, 1.1),
        ...     focal_point=(0.0, 0.0, -0.3),
        ...     viewup=(-0.25, -0.25, 1.0),
        ... )
        >>> pl.camera_position = cpos
        >>> pl.show()

        """
        origin_, normal_ = _validate_plane_origin_and_normal(
            self, origin, normal, plane, default_normal='z'
        )
        if origin is None and plane is None:
            # Default validated origin is the mesh's center which we need to translate
            origin_ -= normal_ * self.length / 2.0
        # Make plane
        vtk_plane = generate_plane(normal_, origin_)
        # choose what mesh to use
        mesh = self.copy() if not inplace else self
        # Perform projection in place on the copied mesh
        f = lambda p: vtk_plane.ProjectPoint(p, p)
        np.apply_along_axis(f, 1, mesh.points)
        return mesh

    def ribbon(  # type: ignore[misc]
        self: PolyData,
        *,
        width: float | None = None,
        scalars: str | None = None,
        angle: float = 0.0,
        factor: float = 2.0,
        normal: VectorLikeFloat | None = None,
        tcoords: bool | str = False,
        preference: PointLiteral | CellLiteral = 'point',
        progress_bar: bool = False,
    ) -> PolyData:
        """Create a ribbon of the lines in this dataset.

        .. note::
           If there are no lines in the input dataset, then the output
           will be an empty :class:`pyvista.PolyData` mesh.

        Parameters
        ----------
        width : float, optional
            Set the "half" width of the ribbon. If the width is
            allowed to vary, this is the minimum width. The default is
            10% the length.

        scalars : str, optional
            String name of the scalars array to use to vary the ribbon
            width. This is only used if a scalars array is specified.

        angle : float, optional
            Angle in degrees of the offset angle of the ribbon from
            the line normal. The default is 0.0.

        factor : float, optional
            Set the maximum ribbon width in terms of a multiple of the
            minimum width. The default is 2.0.

        normal : VectorLikeFloat, optional
            Normal to use as default.

        tcoords : bool, str, optional
            If ``True``, generate texture coordinates along the
            ribbon. This can also be specified to generate the texture
            coordinates with either ``'length'`` or ``'normalized'``.

        preference : str, default: 'point'
            The field preference when searching for the scalars array by
            name. Either ``'point'`` or ``'cell'``.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Ribbon mesh. Empty if there are no lines in the input dataset.

        Examples
        --------
        Convert a line to a ribbon and plot it.

        >>> import numpy as np
        >>> import pyvista as pv
        >>> n = 1000
        >>> theta = np.linspace(-10 * np.pi, 10 * np.pi, n)
        >>> z = np.linspace(-2, 2, n)
        >>> r = z**2 + 1
        >>> x = r * np.sin(theta)
        >>> y = r * np.cos(theta)
        >>> points = np.column_stack((x, y, z))
        >>> pdata = pv.PolyData(points)
        >>> pdata.lines = np.hstack((n, range(n)))
        >>> pdata['distance'] = range(n)
        >>> ribbon = pdata.ribbon(width=0.2)
        >>> ribbon.plot(show_scalar_bar=False)

        """
        if scalars is not None:
            field = get_array_association(self, scalars, preference=preference)
        if width is None:
            width = self.length * 0.1
        alg = _vtk.vtkRibbonFilter()
        alg.SetInputDataObject(self)
        alg.SetWidth(width)
        if normal is not None:
            alg.SetUseDefaultNormal(True)
            alg.SetDefaultNormal(*_validation.validate_array3(normal, name='normal'))  # type: ignore[ty:no-matching-overload]
        alg.SetAngle(angle)
        if scalars is not None:
            alg.SetVaryWidth(True)
            alg.SetInputArrayToProcess(
                0,
                0,
                0,
                field.value,
                scalars,
            )  # args: (idx, port, connection, field, name)
            alg.SetWidthFactor(factor)
        else:
            alg.SetVaryWidth(False)
        if tcoords:
            alg.SetGenerateTCoords(True)
            if isinstance(tcoords, str):
                if tcoords.lower() == 'length':
                    alg.SetGenerateTCoordsToUseLength()
                elif tcoords.lower() == 'normalized':
                    alg.SetGenerateTCoordsToNormalizedLength()
            else:
                alg.SetGenerateTCoordsToUseLength()
        else:
            alg.SetGenerateTCoordsToOff()
        _update_alg(alg, progress_bar=progress_bar, message='Creating a Ribbon')
        return _get_output(alg, output_type=pv.PolyData)

    def extrude(  # type: ignore[misc]
        self: PolyData,
        vector: VectorLikeFloat,
        *,
        capping: bool | None = None,
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Sweep polygonal data creating a "skirt" from free edges.

        This will create a line from vertices.

        This takes polygonal data as input and generates polygonal
        data on output. The input dataset is swept according to some
        extrusion function and creates new polygonal primitives. These
        primitives form a "skirt" or swept surface. For example,
        sweeping a line results in a quadrilateral, and sweeping a
        triangle creates a "wedge".

        The skirt is generated by locating certain topological
        features. Free edges (edges of polygons or triangle strips
        only used by one polygon or triangle strips) generate
        surfaces. This is true also of lines or polylines. Vertices
        generate lines.

        .. versionchanged:: 0.32.0
           The ``capping`` keyword was added with a default of ``False``.
           The previously used VTK default corresponds to ``capping=True``.
           In a future version the default will be changed to ``True`` to
           match the behavior of the underlying VTK filter.

        Parameters
        ----------
        vector : VectorLikeFloat
            Direction and length to extrude the mesh in.

        capping : bool, optional
            Control if the sweep of a 2D object is capped. The default is
            ``False``, which differs from VTK's default.

            .. warning::
               The ``capping`` keyword was added in version 0.32.0 with a
               default value of ``False``. In a future version this default
               will be changed to ``True`` to match the behavior of the
               underlying VTK filter. It is recommended to explicitly pass
               a value for this keyword argument to prevent future changes
               in behavior and warnings.

        inplace : bool, default: False
            Overwrites the original mesh in-place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Extruded mesh.

        Examples
        --------
        Extrude a half circle arc.

        >>> import pyvista as pv
        >>> arc = pv.CircularArc(pointa=[-1, 0, 0], pointb=[1, 0, 0], center=[0, 0, 0])
        >>> mesh = arc.extrude([0, 0, 1], capping=False)
        >>> mesh.plot(color='lightblue')

        Extrude and cap an 8 sided polygon.

        >>> poly = pv.Polygon(n_sides=8)
        >>> mesh = poly.extrude((0, 0, 1.5), capping=True)
        >>> mesh.plot(line_width=5, show_edges=True)

        """
        if capping is None:
            capping = False
            warn_external(
                'The default value of the ``capping`` keyword argument will change in '
                'a future version to ``True`` to match the behavior of VTK. We recommend '
                'passing the keyword explicitly to prevent future surprises.',
                PyVistaFutureWarning,
            )

        alg = _vtk.vtkLinearExtrusionFilter()
        alg.SetExtrusionTypeToVectorExtrusion()
        alg.SetVector(*vector)  # type: ignore[ty:no-matching-overload]
        alg.SetInputData(self)
        alg.SetCapping(capping)
        _update_alg(alg, progress_bar=progress_bar, message='Extruding')
        output = _get_output(alg, output_type=pv.PolyData)
        if inplace:
            self.copy_from(output, deep=False)
            return self
        return output

    def extrude_rotate(  # type: ignore[misc]
        self: PolyData,
        *,
        resolution: int = 30,
        inplace: bool = False,
        translation: float = 0.0,
        dradius: float = 0.0,
        angle: float = 360.0,
        capping: bool | None = None,
        rotation_axis: VectorLikeFloat = (0.0, 0.0, 1.0),
        progress_bar: bool = False,
    ) -> PolyData:
        """Sweep polygonal data creating "skirt" from free edges/lines, and lines from vertices.

        This takes polygonal data as input and generates polygonal
        data on output. The input dataset is swept around the axis
        to create new polygonal primitives. These primitives form a
        "skirt" or swept surface. For example, sweeping a line results
        in a cylindrical shell, and sweeping a circle creates a torus.

        There are a number of control parameters for this filter. You
        can control whether the sweep of a 2D object (polygon or
        triangle strip) is capped with the generating geometry via the
        ``capping`` parameter. Also, you can control the angle of
        rotation, and whether translation along the axis is
        performed along with the rotation. (Translation is useful for
        creating "springs".) You also can adjust the radius of the
        generating geometry with the ``dradius`` parameter.

        The skirt is generated by locating certain topological
        features. Free edges (edges of polygons or triangle strips
        only used by one polygon or triangle strips) generate
        surfaces. This is true also of lines or polylines. Vertices
        generate lines.

        This filter can be used to model axisymmetric objects like
        cylinders, bottles, and wine glasses; or translational
        rotational symmetric objects like springs or corkscrews.

        .. versionchanged:: 0.32.0
           The ``capping`` keyword was added with a default of ``False``.
           The previously used VTK default corresponds to ``capping=True``.
           In a future version the default will be changed to ``True`` to
           match the behavior of the underlying VTK filter.

        Parameters
        ----------
        resolution : int, optional
            Number of pieces to divide line into.

        inplace : bool, default: False
            Overwrites the original mesh in-place.

        translation : float, optional
            Total amount of translation along the axis.

        dradius : float, optional
            Change in radius during sweep process.

        angle : float, optional
            The angle of rotation in degrees.

        capping : bool, optional
            Control if the sweep of a 2D object is capped. The default is
            ``False``, which differs from VTK's default.

            .. warning::
               The ``capping`` keyword was added in version 0.32.0 with a
               default value of ``False``. In a future version this default
               will be changed to ``True`` to match the behavior of the
               underlying VTK filter. It is recommended to explicitly pass
               a value for this keyword argument to prevent future changes
               in behavior and warnings.

        rotation_axis : VectorLikeFloat, optional
            The direction vector of the axis around which the rotation is done.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Rotationally extruded mesh.

        Examples
        --------
        Create a "spring" using the rotational extrusion filter.

        >>> import pyvista as pv
        >>> profile = pv.Polygon(
        ...     center=[1.25, 0.0, 0.0],
        ...     radius=0.2,
        ...     normal=(0, 1, 0),
        ...     n_sides=30,
        ... )
        >>> extruded = profile.extrude_rotate(
        ...     resolution=360,
        ...     translation=4.0,
        ...     dradius=0.5,
        ...     angle=1500.0,
        ...     capping=True,
        ... )
        >>> extruded.plot(smooth_shading=True)

        Create a "wine glass" using the rotational extrusion filter.

        >>> import numpy as np
        >>> points = np.array(
        ...     [
        ...         [-0.18, 0, 0],
        ...         [-0.18, 0, 0.01],
        ...         [-0.18, 0, 0.02],
        ...         [-0.01, 0, 0.03],
        ...         [-0.01, 0, 0.04],
        ...         [-0.02, 0, 0.5],
        ...         [-0.05, 0, 0.75],
        ...         [-0.1, 0, 0.8],
        ...         [-0.2, 0, 1.0],
        ...     ]
        ... )
        >>> spline = pv.Spline(points, 30)
        >>> extruded = spline.extrude_rotate(resolution=20, capping=False)
        >>> extruded.plot(color='lightblue')

        """
        if capping is None:
            capping = False
            warn_external(
                'The default value of the ``capping`` keyword argument will change in '
                'a future version to ``True`` to match the behavior of VTK. We recommend '
                'passing the keyword explicitly to prevent future surprises.',
                PyVistaFutureWarning,
            )

        axis = _validation.validate_array3(rotation_axis, name='rotation_axis')

        resolution = _validation.validate_number(
            resolution,
            must_be_integer=True,
            dtype_out=int,
            must_be_in_range=[0, np.inf],
            strict_lower_bound=True,
            name='resolution',
        )
        alg = _vtk.vtkRotationalExtrusionFilter()
        alg.SetInputData(self)
        alg.SetResolution(resolution)
        alg.SetTranslation(translation)
        alg.SetDeltaRadius(dradius)
        alg.SetCapping(capping)
        alg.SetAngle(angle)
        alg.SetRotationAxis(*axis)  # type: ignore[ty:no-matching-overload]

        _update_alg(alg, progress_bar=progress_bar, message='Extruding')
        output = _get_output(alg, output_type=pv.PolyData)
        if inplace:
            self.copy_from(output, deep=False)
            return self
        return output

    def extrude_trim(  # type: ignore[misc]
        self: PolyData,
        direction: VectorLikeFloat,
        trim_surface: PolyData,
        *,
        extrusion: _ExtrusionOptions = 'boundary_edges',
        capping: _CappingOptions = 'intersection',
        inplace: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Extrude polygonal data trimmed by a surface.

        The input dataset is swept along a specified direction forming a
        "skirt" from the boundary edges 2D primitives (that is, edges used
        by only one polygon); and/or from vertices and lines. The extent
        of the sweeping is defined where the sweep intersects a
        user-specified surface.

        Parameters
        ----------
        direction : VectorLikeFloat
            Direction vector to extrude.

        trim_surface : pyvista.PolyData
            Surface which trims the surface.

        extrusion : str, default: "boundary_edges"
            Control the strategy of extrusion. One of the following:

            * ``"boundary_edges"``
            * ``"all_edges"``

            The default only generates faces on the boundary of the original
            input surface. When using ``"all_edges"``, faces are created along
            interior points as well.

        capping : str, default: "intersection"
            Control the strategy of capping. One of the following:

            * ``"intersection"``
            * ``"minimum_distance"``
            * ``"maximum_distance"``
            * ``"average_distance"``

        inplace : bool, default: False
            Overwrites the original mesh in-place.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Extruded mesh trimmed by a surface.

        Examples
        --------
        Extrude a disc.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> plane = pv.Plane(i_size=2, j_size=2, direction=[0, 0.8, 1])
        >>> disc = pv.Disc(center=(0, 0, -1), c_res=50)
        >>> direction = [0, 0, 1]
        >>> extruded_disc = disc.extrude_trim(direction, plane)
        >>> extruded_disc.plot(smooth_shading=True, split_sharp_edges=True)

        """
        extrusion_direction = _validation.validate_array3(direction, name='direction')

        _validation.check_instance(extrusion, str, name='extrusion')
        extrusions = get_args(_ExtrusionOptions)
        _validation.check_contains(extrusions, must_contain=extrusion, name='extrusion')

        _validation.check_instance(capping, str, name='capping')
        cappings = get_args(_CappingOptions)
        _validation.check_contains(cappings, must_contain=capping, name='capping')

        alg = _vtk.vtkTrimmedExtrusionFilter()
        alg.SetInputData(self)
        alg.SetExtrusionDirection(*extrusion_direction)  # type: ignore[ty:no-matching-overload]
        alg.SetTrimSurfaceData(trim_surface)
        alg.SetExtrusionStrategy(extrusions.index(extrusion))
        alg.SetCappingStrategy(cappings.index(capping))
        _update_alg(alg, progress_bar=progress_bar, message='Extruding with trimming')
        output = wrap(alg.GetOutput())
        if inplace:
            self.copy_from(output, deep=False)
            return self
        return output

    def strip(  # type: ignore[misc]
        self: PolyData,
        *,
        join: bool = False,
        max_length: int = 1000,
        pass_cell_data: bool = False,
        pass_cell_ids: bool = False,
        pass_point_ids: bool = False,
        progress_bar: bool = False,
    ) -> PolyData:
        """Strip poly data cells.

        Generates triangle strips and/or polylines from input
        polygons, triangle strips, and lines.

        Polygons are assembled into triangle strips only if they are
        triangles; other types of polygons are passed through to the
        output and not stripped. (Use ``triangulate`` filter to
        triangulate non-triangular polygons prior to running this
        filter if you need to strip all the data.) The filter will
        pass through (to the output) vertices if they are present in
        the input polydata.

        Also note that if triangle strips or polylines are defined in
        the input they are passed through and not joined nor
        extended, except that ``join`` joins polylines too. (If you
        wish to strip these use ``triangulate`` filter to fragment the
        input into triangles and lines prior to running this filter.)

        This filter implements :vtk:`vtkStripper`.

        .. versionchanged:: 0.50
            ``pass_cell_data`` and ``pass_cell_ids`` give one tuple per line
            segment and keep the input's field data, and ``join`` keeps to
            the input's edges.

        Parameters
        ----------
        join : bool, default: False
            If ``True``, the output polygonal segments will be joined
            if they are contiguous. This is useful after slicing a
            surface.

        max_length : int, default: 1000
            Specify the maximum number of triangles in a triangle
            strip, and/or the maximum number of lines in a polyline.

        pass_cell_data : bool, default: False
            Pass the cell data of the input to the output as field data,
            with one tuple per piece of the output in cell order: each
            vertex and polygon cell, each line segment and each triangle
            of a strip. A line with fewer than two points holds no
            segment, so it adds no tuple.

        pass_cell_ids : bool, default: False
            If ``True``, the output has a field data array
            ``'vtkOriginalCellIds'`` holding the id of the input cell
            that produced each piece of the output, in the same order
            as ``pass_cell_data``.

        pass_point_ids : bool, default: False
            If ``True``, the output polygonal dataset will have a
            point data array that holds the point index of the original
            vertex that produced each output vertex. This is useful
            for picking. The default is ``False`` to conserve memory.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Stripped mesh.

        Examples
        --------
        >>> from pyvista import examples
        >>> mesh = examples.load_airplane()
        >>> slc = mesh.slice(normal='z', origin=(0, 0, -10))
        >>> stripped = slc.strip()
        >>> stripped.n_cells
        1
        >>> stripped.plot(show_edges=True, line_width=3)

        """
        trace = _StripTrace(self, join=join)
        alg = _vtk.vtkStripper()
        alg.SetInputDataObject(trace.source)
        alg.SetJoinContiguousSegments(join)
        alg.SetMaximumLength(max_length)
        alg.SetPassThroughPointIds(pass_point_ids)
        _update_alg(alg, progress_bar=progress_bar, message='Stripping Mesh')
        output = _get_output(alg, output_type=pv.PolyData)
        trace.restore(output)
        if pass_cell_data or pass_cell_ids:
            # the stripper's own tracing skips segments and miscounts after verts
            ids = trace.original_cell_ids(output)
            if pass_cell_data:
                for name, array in self.cell_data.items():
                    output.field_data[name] = np.asarray(array)[ids]
            if pass_cell_ids:
                output.field_data['vtkOriginalCellIds'] = ids
        return output

    def collision(  # type: ignore[misc]
        self: PolyData,
        other_mesh: DataSet,
        *,
        contact_mode: int = 0,
        box_tolerance: float = 0.001,
        cell_tolerance: float = 0.0,
        n_cells_per_node: int = 2,
        generate_scalars: bool = False,
        progress_bar: bool = False,
    ) -> tuple[PolyData, int]:
        """Perform collision determination between two polyhedral surfaces.

        If ``collision_mode`` is set to all contacts, the output will
        be lines of contact. If ``collision_mode`` is first contact or half
        contacts then the Contacts output will be vertices.

        .. warning::
            Currently only triangles are processed. Use
            :func:`PolyDataFilters.triangulate` to convert any strips
            or polygons to triangles. Otherwise, the mesh will be
            converted for you within this method.

        Parameters
        ----------
        other_mesh : pyvista.DataSet
            Other mesh to test collision with. If the other mesh is
            not a surface, its external surface will be extracted and
            triangulated.

        contact_mode : int, default: 0
            Contact mode. One of the following:

            * 0 - All contacts. Find all the contacting cell pairs
              with two points per collision
            * 1 - First contact. Quickly find the first contact point.
            * 2 - Half contacts. Find all the contacting cell pairs
              with one point per collision.

        box_tolerance : float, default: 0.001
             Oriented bounding box (OBB) tree tolerance in world coordinates.

        cell_tolerance : float, default: 0.0
            Cell tolerance (squared value).

        n_cells_per_node : int, default: 2
            Number of cells in each OBB.

        generate_scalars : bool, default: False
            Flag to visualize the contact cells. If ``True``, the
            contacting cells will be colored from red through blue,
            with collisions first determined colored red. This array
            is stored as ``"collision_rgba"``.

            .. note::
               This will remove any other cell arrays in the mesh.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Mesh containing collisions in the ``field_data``
            attribute named ``"ContactCells"``. Array only exists
            when there are collisions.

        int
            Number of collisions.

        Notes
        -----
        Due to the nature of the :vtk:`vtkCollisionDetectionFilter`,
        repeated uses of this method will be slower that using the
        :vtk:`vtkCollisionDetectionFilter` directly. The first
        update of the filter creates two instances of :vtk:`vtkOBBTree`,
        which can be subsequently updated by modifying the transform or
        matrix of the input meshes.

        This method assumes no transform and is easier to use for
        single collision tests, but it is recommended to use a
        combination of ``pyvista`` and ``vtk`` for rapidly computing
        repeated collisions. See the `Collision Detection Example
        <https://kitware.github.io/vtk-examples/site/Python/Visualization/CollisionDetection/>`_

        Examples
        --------
        Compute the collision between a sphere and the back faces of a
        cube and output the indices of the colliding cells. The order of
        ``"ContactCells"`` can differ between platforms, so sort it first.

        >>> import numpy as np
        >>> import pyvista as pv
        >>> mesh_a = pv.Sphere(radius=0.5)
        >>> mesh_b = pv.Cube(center=(0.5, 0.5, 0.5)).extract_cells([0, 2, 4])
        >>> collision, ncol = mesh_a.collision(mesh_b, cell_tolerance=1)
        >>> contact_cells = np.unique(collision['ContactCells'])
        >>> contact_cells.size
        125
        >>> contact_cells[:10]
        pyvista_ndarray([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]...)

        Plot the collisions by creating a collision mask with the
        ``"ContactCells"`` field data. Cells with a collision are
        colored red.

        >>> scalars = np.zeros(collision.n_cells, dtype=bool)
        >>> scalars[collision.field_data['ContactCells']] = True
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(
        ...     collision,
        ...     scalars=scalars,
        ...     show_scalar_bar=False,
        ...     cmap='bwr',
        ... )
        >>> _ = pl.add_mesh(
        ...     mesh_b,
        ...     color='lightblue',
        ...     line_width=5,
        ...     opacity=0.7,
        ...     show_edges=True,
        ... )
        >>> pl.show()

        Alternatively, simply plot the collisions using the default
        ``'collision_rgba'`` array after enabling ``generate_scalars``.

        >>> collision, ncol = mesh_a.collision(
        ...     mesh_b, cell_tolerance=1, generate_scalars=True
        ... )
        >>> collision.plot()

        """
        # other mesh must be a polydata
        if not isinstance(other_mesh, pv.PolyData):
            other_mesh = other_mesh.extract_surface(
                algorithm=None, pass_pointid=False, pass_cellid=False
            )

        # according to VTK limitations
        poly_data = self
        if not poly_data.is_all_triangles:
            poly_data = poly_data.triangulate()
        if not other_mesh.is_all_triangles:
            other_mesh = other_mesh.triangulate()

        alg = _vtk.vtkCollisionDetectionFilter()
        alg.SetInputData(0, poly_data)
        alg.SetTransform(0, _vtk.vtkTransform())
        alg.SetInputData(1, other_mesh)
        alg.SetMatrix(1, _vtk.vtkMatrix4x4())
        alg.SetBoxTolerance(box_tolerance)
        alg.SetCellTolerance(cell_tolerance)
        alg.SetNumberOfCellsPerNode(n_cells_per_node)
        alg.SetCollisionMode(contact_mode)
        alg.SetGenerateScalars(generate_scalars)
        _update_alg(alg, progress_bar=progress_bar, message='Computing collisions')

        output = _get_output(alg, output_type=pv.PolyData)

        if generate_scalars:
            # must rename array as VTK sets the cell scalars array name to
            # a nullptr.
            # See https://github.com/pyvista/pyvista/pull/1540
            #
            # Note: Since all other cell arrays are destroyed when
            # generate_scalars is True, we can always index the first cell
            # array.
            output.cell_data.GetAbstractArray(0).SetName('collision_rgba')

        return output, alg.GetNumberOfContacts()

    # fmt: off
    # ruff: disable[E501]
    @overload
    def contour_banded(self: PolyData, n_contours: int, *, rng: VectorLikeFloat | None = ..., scalars: str | None = ..., component: int = ..., clip_tolerance: float = ..., generate_contour_edges: Literal[True] = ..., scalar_mode: _BandedScalarModeOptions = ..., clipping: bool = ..., progress_bar: bool = ...) -> tuple[PolyData, PolyData]: ...  # type: ignore[misc]
    @overload
    def contour_banded(self: PolyData, n_contours: int, *, rng: VectorLikeFloat | None = ..., scalars: str | None = ..., component: int = ..., clip_tolerance: float = ..., generate_contour_edges: Literal[False], scalar_mode: _BandedScalarModeOptions = ..., clipping: bool = ..., progress_bar: bool = ...) -> PolyData: ...  # type: ignore[misc]
    @overload
    def contour_banded(self: PolyData, n_contours: int, *, rng: VectorLikeFloat | None = ..., scalars: str | None = ..., component: int = ..., clip_tolerance: float = ..., generate_contour_edges: bool = ..., scalar_mode: _BandedScalarModeOptions = ..., clipping: bool = ..., progress_bar: bool = ...) -> PolyData | tuple[PolyData, PolyData]: ...  # type: ignore[misc]
    # ruff: enable[E501]
    # fmt: on
    def contour_banded(  # type: ignore[misc]
        self: PolyData,
        n_contours: int,
        *,
        rng: VectorLikeFloat | None = None,
        scalars: str | None = None,
        component: int = 0,
        clip_tolerance: float = 1e-6,
        generate_contour_edges: bool = True,
        scalar_mode: _BandedScalarModeOptions = 'value',
        clipping: bool = True,
        progress_bar: bool = False,
    ) -> PolyData | tuple[PolyData, PolyData]:
        """Generate filled contours.

        Generates filled contours for :vtk:`vtkPolyData`. Filled contours are
        bands of cells that all have the same cell scalar value, and can
        therefore be colored the same. The method is also referred to as
        filled contour generation.

        This filter implements :vtk:`vtkBandedPolyDataContourFilter`.

        Parameters
        ----------
        n_contours : int
            Number of contours.

        rng : VectorLikeFloat, optional
            Range of the scalars. Defaults to the minimum and maximum of the
            ``component`` of ``scalars``.

        scalars : str, optional
            The name of the scalar array to use for contouring. If ``None``,
            the active scalar array will be used.

        component : int, default: 0
            The component to use of an input scalars array with more than one
            component.

        clip_tolerance : float, default: 1e-6
            Set/Get the clip tolerance. Warning: setting this too large will
            certainly cause numerical issues. Change from the default value at
            your own risk. The actual internal clip tolerance is computed by
            multiplying ``clip_tolerance`` by the scalar range.

        generate_contour_edges : bool, default: True
            Controls whether contour edges are generated. Contour edges are
            the edges between bands. If enabled, they are generated from
            polygons/triangle strips and returned as a second output.

        scalar_mode : str, default: 'value'
            Control whether the cell scalars are output as an integer index or
            a scalar value. If ``'index'``, the index refers to the bands
            produced by the clipping range. If ``'value'``, then a scalar value
            which is a value between clip values is used.

        clipping : bool, default: True
            Indicate whether to clip outside ``rng`` and only return cells with
            values within ``rng``.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        output : pyvista.PolyData
            Surface containing the contour surface.

        edges : pyvista.PolyData
            Contour edges, returned only when ``generate_contour_edges`` is ``True``.

        Examples
        --------
        Plot the random hills dataset and with 8 contour lines. Note how we use 7
        colors here (``n_contours - 1``).

        >>> import pyvista as pv
        >>> from pyvista import examples

        >>> mesh = examples.load_random_hills()
        >>> n_contours = 8
        >>> _, edges = mesh.contour_banded(n_contours)

        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(
        ...     edges,
        ...     line_width=5,
        ...     render_lines_as_tubes=True,
        ...     color='k',
        ... )
        >>> _ = pl.add_mesh(mesh, n_colors=n_contours - 1, cmap='Set3')
        >>> pl.show()

        Extract the surface from the uniform grid dataset and plot its contours
        alongside the output from the banded contour filter.

        >>> surf = examples.load_uniform().extract_surface(algorithm=None)
        >>> n_contours = 5
        >>> rng = [200, 500]
        >>> output, edges = surf.contour_banded(n_contours, rng=rng)

        >>> dargs = dict(n_colors=n_contours - 1, clim=rng)
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(
        ...     edges,
        ...     line_width=5,
        ...     render_lines_as_tubes=True,
        ...     color='k',
        ... )
        >>> _ = pl.add_mesh(surf, opacity=0.3, **dargs)
        >>> _ = pl.add_mesh(output, **dargs)
        >>> pl.show()

        """
        _validation.check_contains(
            get_args(_BandedScalarModeOptions), must_contain=scalar_mode, name='scalar_mode'
        )
        # Activate the default scalars on a shallow copy to leave the input unchanged
        input_mesh = self.copy(deep=False)
        if scalars is None:
            _, scalars = set_default_active_scalars(input_mesh)
            if input_mesh.point_data.active_scalars_name is None:
                msg = 'No point scalars to contour.'
                raise MissingDataError(msg)
        arr = get_array(input_mesh, scalars, preference='point', err=False)
        if arr is None:
            msg = 'No arrays present to contour.'
            raise ValueError(msg)
        field = get_array_association(input_mesh, scalars, preference='point')
        if field != FieldAssociation.POINT:
            msg = 'Only point data can be contoured.'
            raise ValueError(msg)
        input_mesh.set_active_scalars(scalars, preference='point')

        if rng is None:
            rng = input_mesh.get_data_range(arr if arr.ndim == 1 else arr[:, component])

        alg = _vtk.vtkBandedPolyDataContourFilter()
        alg.SetInputArrayToProcess(
            0,
            0,
            0,
            field.value,
            scalars,
        )  # args: (idx, port, connection, field, name)
        alg.GenerateValues(n_contours, float(rng[0]), float(rng[1]))
        alg.SetInputDataObject(input_mesh)
        alg.SetClipping(clipping)
        if scalar_mode == 'value':
            alg.SetScalarModeToValue()
        else:
            alg.SetScalarModeToIndex()
        alg.SetGenerateContourEdges(generate_contour_edges)
        alg.SetClipTolerance(clip_tolerance)
        alg.SetComponent(component)
        _update_alg(alg, progress_bar=progress_bar, message='Contouring Mesh')
        mesh = _get_output(alg, output_type=pv.PolyData)

        if generate_contour_edges:
            return mesh, wrap(alg.GetContourEdgesOutput())
        return mesh

    def reconstruct_surface(  # type: ignore[misc]
        self: PolyData,
        *,
        nbr_sz: int | None = None,
        sample_spacing: float | None = None,
        progress_bar: bool = False,
    ) -> PolyData:
        """Reconstruct a surface from the points in this dataset.

        This filter takes a list of points assumed to lie on the
        surface of a solid 3D object. A signed measure of the distance
        to the surface is computed and sampled on a regular grid. The
        grid can then be contoured at zero to extract the surface. The
        default values for neighborhood size and sample spacing should
        give reasonable results for most uses but can be set if
        desired.

        This is helpful when generating surfaces from point clouds and
        is more reliable than :func:`DataSetFilters.delaunay_3d`.

        Parameters
        ----------
        nbr_sz : int, optional
            Specify the number of neighbors each point has, used for
            estimating the local surface orientation.

            The default value of 20 should be fine for most
            applications, higher values can be specified if the spread
            of points is uneven. Values as low as 10 may yield
            adequate results for some surfaces. Higher values cause
            the algorithm to take longer and will cause
            errors on sharp boundaries.

        sample_spacing : float, optional
            The spacing of the 3D sampling grid. Must be positive. If
            not set, the spacing is estimated from the bounds of the
            points and the number of points ``n``. With the bounds
            sizes sorted as ``a >= b >= c``, the estimate is the
            largest of:

            - ``(a * b * c / n) ** (1 / 3)``, for points that fill a volume.
            - ``(a * b / n) ** (1 / 2)``, for points that lie near a plane.
            - ``a / n``, for points that lie near a line.

            .. versionchanged:: 0.50
                The estimate also considers points that lie near a
                plane or a line, and a value that is not positive
                raises an error.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Reconstructed surface.

        Examples
        --------
        Create a point cloud out of a sphere and reconstruct a surface
        from it.

        >>> import pyvista as pv
        >>> points = pv.wrap(pv.Sphere().points)
        >>> surf = points.reconstruct_surface()

        >>> pl = pv.Plotter(shape=(1, 2))
        >>> _ = pl.add_mesh(points)
        >>> _ = pl.add_title('Point Cloud of 3D Surface')
        >>> pl.subplot(0, 1)
        >>> _ = pl.add_mesh(surf, color=True, show_edges=True)
        >>> _ = pl.add_title('Reconstructed Surface')
        >>> pl.show()

        """
        if sample_spacing is not None:
            sample_spacing = _validation.validate_number(
                sample_spacing,
                must_be_in_range=[0, np.inf],
                strict_lower_bound=True,
                name='sample_spacing',
            )
        elif self.n_points:
            a, b, c = sorted(self.bounds_size, reverse=True)
            n = self.n_points
            sample_spacing = max((a * b * c / n) ** (1 / 3), (a * b / n) ** (1 / 2), a / n)
            if sample_spacing == 0:
                msg = (
                    'The sample spacing cannot be estimated because all points are '
                    'coincident.\nSet `sample_spacing` to a positive value.'
                )
                raise ValueError(msg)
        alg = _vtk.vtkSurfaceReconstructionFilter()
        alg.SetInputDataObject(self)
        if nbr_sz is not None:
            alg.SetNeighborhoodSize(nbr_sz)
        if sample_spacing is not None:
            alg.SetSampleSpacing(sample_spacing)

        # connect using ports as this will be slightly faster
        mc = _vtk.vtkMarchingCubes()
        mc.SetComputeNormals(False)
        mc.SetComputeScalars(False)
        mc.SetComputeGradients(False)
        mc.SetInputConnection(alg.GetOutputPort())
        mc.SetValue(0, 0.0)
        _update_alg(mc, progress_bar=progress_bar, message='Reconstructing surface')
        return _get_output(mc, output_type=pv.PolyData)

    def triangulate_contours(  # type: ignore[misc]
        self: _PolyDataType,
        *,
        display_errors: bool = False,
        progress_bar: bool = False,
    ) -> _PolyDataType:
        """Triangulate and fill all 2D contours to create polygons.

        .. versionadded:: 0.44.0

        This filter will generate triangles to fill all of the 2D contours
        in its input. The input to the filter is a set of lines (not polylines)
        which when joined form loops. The contours may be concave, and may even
        contain holes that is, a contour may contain an internal contour that is
        wound in the opposite direction (as compared to the outer polygon
        normal) to indicate that it is a hole.

        .. note::

            This filter will assume that the input polygons lie in the same
            plane and will not perform any projection or transformation of the
            input data. You may need to project your data to a plane before
            using this filter.

        .. warning::

            The triangulation of is done in O(n) time for simple convex inputs,
            but for non-convex inputs the worst-case time is O(n^2*m^2) where n
            is the number of points and m is the number of holes. The best
            triangulation algorithms, in contrast, are O(n log n). The
            resulting triangles may be quite narrow, the algorithm does not
            attempt to produce high-quality triangles.

        Parameters
        ----------
        display_errors : bool, default: False
            Generate errors when the triangulation fails. Note that
            triangulation failures are often minor, because they involve tiny
            triangles that are too small to see.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Raises
        ------
        RuntimeError
            If the mesh does not contain lines.

        Returns
        -------
        pyvista.PolyData
            Triangulated mesh with the filled contours.

        Examples
        --------
        Create banded contour and fill.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> image = examples.download_st_helens()
        >>> contours = image.contour([1302.3334, 1922.6666])
        >>> filled = contours.triangulate_contours()

        >>> pl = pv.Plotter(shape=(1, 2))
        >>> _ = pl.add_mesh(image, show_scalar_bar=False)
        >>> _ = pl.add_mesh(contours, color='black')
        >>> pl.subplot(0, 1)
        >>> _ = pl.add_mesh(contours, color='black')
        >>> _ = pl.add_mesh(filled, color='red')
        >>> pl.link_views()
        >>> pl.view_xy()
        >>> pl.show()

        """
        if self.n_lines == 0:
            msg = '`triangulate_contours` requires the input PolyData to have lines.'
            raise RuntimeError(msg)

        alg = _vtk.vtkContourTriangulator()
        alg.SetInputDataObject(self)
        alg.SetTriangulationErrorDisplay(display_errors)
        _update_alg(alg, progress_bar=progress_bar, message='Triangulating Contours')
        return _get_output(alg, output_type=type(self))

    def protein_ribbon(self: PolyData, *, progress_bar: bool = False) -> PolyData:  # type: ignore[misc]
        """Generate protein ribbon.

        Parameters
        ----------
        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Generated protein ribbon.

        Examples
        --------
        Generate protein ribbon.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> tgqp = examples.download_3gqp()
        >>> ribbon = tgqp.protein_ribbon()
        >>> ribbon.plot()

        """
        alg = _vtk.vtkRibbonFilter()
        alg.SetInputData(self)
        _update_alg(alg, progress_bar=progress_bar, message='Generating Protein Ribbons')
        return _get_output(alg, output_type=pv.PolyData)

    def ruled_surface(  # type: ignore[misc]
        self: PolyData, *, resolution: VectorLikeInt | None = None, progress_bar: bool = False
    ) -> PolyData:
        """Create a ruled surface from a polyline.

        .. versionadded:: 0.45.0

        This filter is a filter that generates a surface from
        a set of lines. The lines are assumed to be "parallel"
        in the sense that they do not intersect and remain
        somewhat close to one another. A surface is generated
        by connecting the points defining each pair of lines
        with straight lines. This creates a strip for each pair
        of lines (that is, a triangulation is created from two
        generating lines). The filter can handle an arbitrary
        number of lines, with lines ``i`` and ``i + 1`` assumed
        connected. Note that there are several different
        approaches for creating the ruled surface, the method
        for creating the surface can either use the input points
        or resample from the polylines (using a user-specified
        resolution).

        This filter implements :vtk:`vtkRuledSurfaceFilter`.

        Parameters
        ----------
        resolution : VectorLikeInt, default: (1, 1)
            Set the number of points in the output polyline.

        progress_bar : bool, default: False
            Display a progress bar to indicate progress.

        Returns
        -------
        pyvista.PolyData
            Ruled surface.

        Examples
        --------
        Create a ruled surface from a polyline.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> poly = pv.PolyData(
        ...     [[0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 1, 1]],
        ...     lines=[[2, 0, 1], [2, 2, 3]],
        ...     force_float=False,
        ... )
        >>> surface = poly.ruled_surface(resolution=(21, 21))
        >>> _ = pl.add_mesh(surface, show_edges=True)
        >>> pl.show()

        """
        alg = _vtk.vtkRuledSurfaceFilter()
        alg.SetInputData(self)
        if resolution is not None:
            _validation.validate_array(resolution, must_have_shape=2, must_have_dtype=int)
            alg.SetResolution(resolution)  # type: ignore[arg-type, ty:invalid-argument-type]
        _update_alg(alg, progress_bar=progress_bar, message='Generating ruled surface')
        return _get_output(alg, output_type=pv.PolyData)

    def remove_unused_points(  # type: ignore[misc]
        self: _PolyDataType,
        *,
        inplace: bool = False,
    ) -> _PolyDataType:
        """Remove points which are not used by any cells.

        This filter is similar to :meth:`clean` but does `not` merge points or convert cells.
        The point order is also unchanged by this filter.

        .. versionadded:: 0.46

        Parameters
        ----------
        inplace : bool, default: False
            If ``True`` the mesh is updated in-place, otherwise a copy is returned.

        See Also
        --------
        pyvista.UnstructuredGridFilters.remove_unused_points

        Returns
        -------
        PolyData
            Mesh with unused points removed.

        Examples
        --------
        Create :class:`~pyvista.PolyData` with three points. The first two points are coincident
        and associated with :attr:`~pyvista.CellType.VERTEX` cells, and the third point is
        "unused" and not associated with any cells.

        >>> import pyvista as pv
        >>> points = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
        >>> faces = [1, 0, 1, 1]
        >>> poly = pv.PolyData(points, faces)
        >>> poly
        PolyData (...)
          N Cells:    2
          N Points:   3
          N Strips:   0
          X Bounds:   0.000e+00, 1.000e+00
          Y Bounds:   0.000e+00, 1.000e+00
          Z Bounds:   0.000e+00, 1.000e+00
          N Arrays:   0

        Since the third point is unused, we can remove it. Note that coincident points are `not`
        merged by this filter, so the two vertex points are kept as-is.

        >>> poly = poly.remove_unused_points()
        >>> poly
        PolyData (...)
          N Cells:    2
          N Points:   2
          N Strips:   0
          X Bounds:   0.000e+00, 0.000e+00
          Y Bounds:   0.000e+00, 0.000e+00
          Z Bounds:   0.000e+00, 0.000e+00
          N Arrays:   0

        """
        removed = (
            self.cast_to_unstructured_grid()
            .remove_unused_points(inplace=True)
            .extract_surface(algorithm=None, pass_pointid=False, pass_cellid=False)
        )
        out = self if inplace else type(self)()
        out.copy_from(removed, deep=not inplace)
        return out


def _resolve_dash_pattern(
    style: LineStyle | None, pattern: VectorLikeFloat | None
) -> tuple[list[tuple[float, float]] | None, float]:
    """Return the drawn intervals and the repeat length of a named style or a pattern.

    Intervals of ``None`` mean the lines are drawn whole.
    """
    if pattern is not None:
        if style is not None:
            msg = 'Cannot set both `style` and `pattern`. A named style is itself a pattern.'
            raise ValueError(msg)
        lengths = _validation.validate_arrayN(
            pattern, must_be_finite=True, must_have_min_length=2, name='pattern'
        )
        _validation.check_greater_than(lengths, 0, name='pattern')
        if lengths.size % 2:
            msg = f'Pattern must hold an even number of lengths, got {lengths.size}.'
            raise ValueError(msg)
        # the lengths alternate drawn and undrawn, so every even edge opens a drawn run
        edges = np.concatenate([[0.0], np.cumsum(lengths)])
        runs = [(float(edges[i]), float(edges[i + 1])) for i in range(0, lengths.size, 2)]
        return runs, float(edges[-1])
    # a named style is sixteen stipple bits, so it repeats every sixteen intervals
    bits = _resolve_line_style('--' if style is None else style)
    if bits == _LINE_STYLE_PATTERNS['-']:
        return None, 16.0
    return [(float(start), float(stop)) for start, stop in _pattern_runs(bits)], 16.0


def _pattern_runs(pattern: int) -> list[tuple[int, int]]:
    """Return the start and stop bit indices of each run of set bits in a pattern."""
    runs = []
    start = None
    # step one past the last bit so a run reaching bit 15 is still closed
    for index in range(17):
        drawn = index < 16 and bool(pattern >> index & 1)
        if drawn and start is None:
            start = index
        elif not drawn and start is not None:
            runs.append((start, index))
            start = None
    return runs


def _locate(
    ids: NDArray[np.signedinteger], cumulative: NDArray[np.floating], value: float
) -> tuple[int, int, float]:
    """Return the point ids bracketing a distance along a polyline and the blend weight."""
    # clamp so the pair stays inside the polyline at either end of it
    upper = min(max(int(np.searchsorted(cumulative, value, side='left')), 1), len(ids) - 1)
    span = cumulative[upper] - cumulative[upper - 1]
    # repeated points leave a segment of no length, which has nothing to blend along
    weight = 0.0 if span == 0 else (value - cumulative[upper - 1]) / span
    return int(ids[upper - 1]), int(ids[upper]), float(weight)


def _drawn_intervals(
    runs: list[tuple[float, float]] | None, *, total: float, cycle: float, scale: float
) -> list[tuple[float, float]]:
    """Return the drawn intervals along a polyline of the given length."""
    if runs is None:
        # a solid style draws each cell whole rather than repeating along it
        return [(0.0, total)]
    intervals = []
    for base in np.arange(0.0, total, cycle):
        for first, last in runs:
            start = float(base + first * scale)
            # the last cycle runs off the end of the line, so cut it there
            stop = float(min(base + last * scale, total))
            if stop > start:
                intervals.append((start, stop))
    return intervals


def _join_lines(
    mesh: PolyData, *, progress_bar: bool
) -> tuple[PolyData, NDArray[np.int64] | None]:
    """Return the lines of a mesh joined by :func:`strip`, and the input cell of each segment.

    The cells are traced only when the mesh has cell data to carry.
    """
    # strip the lines on their own so the polygons are not traced for nothing
    lines = pv.PolyData(mesh.points, lines=mesh.lines)
    ghosts = _vtk.vtkDataSetAttributes.GhostArrayName()
    if ghosts in mesh.cell_data:
        lines.cell_data[ghosts] = np.asarray(mesh.cell_data[ghosts])[
            mesh.n_verts : mesh.n_verts + mesh.n_lines
        ]
    traced = bool(mesh.cell_data)
    joined = lines.strip(join=True, pass_cell_ids=traced, progress_bar=progress_bar)
    if not traced:
        return joined, None
    return joined, np.asarray(joined.field_data['vtkOriginalCellIds']) + mesh.n_verts


def _line_cell_data_labels(mesh: PolyData) -> NDArray[np.intp]:
    """Return one label per line cell, equal for lines whose cell data rows all match."""
    lines = slice(mesh.n_verts, mesh.n_verts + mesh.n_lines)
    labels = []
    for array in mesh.cell_data.values():
        rows = np.ascontiguousarray(np.asarray(array).reshape(mesh.n_cells, -1)[lines])
        if np.issubdtype(rows.dtype, np.floating):
            # adding zero turns -0.0 into 0.0, so the two compare equal
            rows = rows + 0.0
        # compare the raw bytes so that NaN rows match one another
        raw = rows.view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1]))).ravel()
        labels.append(np.unique(raw, return_inverse=True)[1].ravel())
    return np.unique(np.column_stack(labels), axis=0, return_inverse=True)[1].ravel()


def _build_dashes(
    source: PolyData,
    original: PolyData,
    runs: list[tuple[float, float]] | None,
    *,
    period: float,
    scale: float,
    segment_cells: NDArray[np.int64] | None,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
]:
    """Return blend indices, weights, line connectivity and original cell ids for the dashes."""
    # a joined source has its own cells, so each segment carries the cell it came from
    labels = None if segment_cells is None else _line_cell_data_labels(original)
    consumed = 0
    points = source.points
    cycle = period * scale
    index_a: list[int] = []
    index_b: list[int] = []
    weight: list[float] = []
    lines: list[int] = []
    cells: list[int] = []

    flat = source.lines
    position = 0
    # cell ids run verts first, then lines, so the first line follows the verts
    cell = source.n_verts
    while position < flat.size:
        size = int(flat[position])
        ids = flat[position + 1 : position + 1 + size]
        position += 1 + size
        parent = cell
        cell += 1
        first_segment = consumed
        consumed += max(size - 1, 0)
        if size < 2:
            continue
        distance = np.linalg.norm(np.diff(points[ids], axis=0), axis=1)
        cumulative = np.concatenate([[0.0], np.cumsum(distance)])
        total = float(cumulative[-1])
        if total == 0.0:
            continue
        owners = np.full(size - 1, parent)
        breaks = np.zeros(0)
        if segment_cells is not None and labels is not None:
            owners = segment_cells[first_segment:consumed]
            # repeated points leave segments of no length, which no dash can lie on
            drawn = np.flatnonzero(distance > 0)
            label = labels[owners[drawn] - original.n_verts]
            # a dash is cut where the cell data changes from one segment to the next
            breaks = cumulative[drawn[1:][label[1:] != label[:-1]]]
        for start, stop in _drawn_intervals(runs, total=total, cycle=cycle, scale=scale):
            bounds = [start, *breaks[(breaks > start) & (breaks < stop)].tolist(), stop]
            for low, high in itertools.pairwise(bounds):
                # keep the polyline's own points so the dash still follows its bends
                inner = np.flatnonzero((cumulative > low) & (cumulative < high))
                blend = [
                    _locate(ids, cumulative, low),
                    *((int(ids[k]), int(ids[k]), 0.0) for k in inner),
                    _locate(ids, cumulative, high),
                ]
                lines.append(len(blend))
                for left, right, fraction in blend:
                    # the points are appended in order, so each id is the count so far
                    lines.append(len(index_a))
                    index_a.append(left)
                    index_b.append(right)
                    weight.append(fraction)
                segment = int(np.searchsorted(cumulative, (low + high) / 2.0)) - 1
                cells.append(int(owners[segment]))
    return (
        np.asarray(index_a, dtype=np.int64),
        np.asarray(index_b, dtype=np.int64),
        np.asarray(weight, dtype=float),
        np.asarray(lines, dtype=np.int64),
        np.asarray(cells, dtype=np.int64),
    )


def _dashed_polydata(
    source: PolyData,
    original: PolyData,
    runs: list[tuple[float, float]] | None,
    *,
    period: float,
    scale: float | None,
    segment_cells: NDArray[np.int64] | None = None,
) -> PolyData:
    """Return a dataset holding only the drawn parts of a source's line cells.

    The source is the original mesh, or its lines joined into polylines over the same
    points with the original cell of each segment. Point and cell data come from the
    original either way.
    """
    output = pv.PolyData()
    if source.n_lines == 0:
        return output
    # a two hundredth of the bounding box diagonal gives a readable default
    interval = source.length / 200.0 if scale is None else float(scale)
    index_a, index_b, weight, lines, cells = _build_dashes(
        source, original, runs, period=period, scale=interval, segment_cells=segment_cells
    )
    if lines.size == 0:
        return output
    output.points = _interpolate_rows(
        source.points, index_a=index_a, index_b=index_b, weight=weight
    )
    output.lines = lines
    for name, array in original.point_data.items():
        # set_array rather than an item assignment, which would activate the first array
        output.point_data.set_array(
            _interpolate_rows(np.asarray(array), index_a=index_a, index_b=index_b, weight=weight),
            name,
        )
    for name, array in original.cell_data.items():
        output.cell_data.set_array(np.asarray(array)[cells], name)
    return output


def _copy_active_names(source: DataSetAttributes, output: DataSetAttributes) -> None:
    """Mirror the active array names of the source onto the arrays the output holds."""
    # the builders add arrays without activating any, so the input decides what is active
    for attribute in ('scalars', 'vectors', 'normals', 'texture_coordinates'):
        name = getattr(source, f'active_{attribute}_name')
        # the output only holds the arrays the dashes kept, so skip any it lost
        if name is not None and name in output:
            setattr(output, f'active_{attribute}_name', name)


def _interpolate_rows(
    array: NDArray[Any],
    *,
    index_a: NDArray[np.signedinteger],
    index_b: NDArray[np.signedinteger],
    weight: NDArray[np.floating],
) -> NDArray[Any]:
    """Blend array rows between two index sets, snapping to the nearest for non-float data."""
    if not np.issubdtype(array.dtype, np.floating):
        # ids and labels cannot be averaged, so take whichever end is nearer
        return array[np.where(weight < 0.5, index_a, index_b)]
    # line the weights up against however many components each row holds
    shape = (-1,) + (1,) * (array.ndim - 1)
    fraction = weight.reshape(shape)
    return array[index_a] * (1.0 - fraction) + array[index_b] * fraction


def _with_64_bit_faces(mesh: PolyData) -> PolyData:
    """Return the mesh with 64-bit faces, which the subdivision filters of vtk<9.4 require."""
    if pv.vtk_version_info >= (9, 4, 0) or mesh.GetPolys().IsStorage64Bit():
        return mesh
    faces = _vtk.vtkCellArray()
    faces.DeepCopy(mesh.GetPolys())
    faces.ConvertTo64BitStorage()
    # a shallow copy, so the input keeps its own faces and their storage
    converted = mesh.copy(deep=False)
    converted.SetPolys(faces)
    return converted
