"""Module dedicated to widgets."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import cast
from typing import get_args
from typing import overload
import weakref

import numpy as np
import pyvista_validation as _validation

import pyvista as pv
from pyvista import _vtk
from pyvista.core.filters import _get_output
from pyvista.core.filters import _update_alg
from pyvista.core.filters.data_set import _set_threshold_limit
from pyvista.core.utilities.arrays import get_array
from pyvista.core.utilities.arrays import get_array_association
from pyvista.core.utilities.helpers import _NORMALS
from pyvista.core.utilities.helpers import generate_plane
from pyvista.core.utilities.misc import _NoNewAttrMixin
from pyvista.core.utilities.misc import assert_empty_kwargs
from pyvista.core.utilities.misc import try_callback

from .affine_widget import AffineWidget3D
from .colors import Color
from .colors import _validate_color_sequence
from .opts import PickerType
from .utilities.algorithms import add_ids_algorithm
from .utilities.algorithms import algorithm_to_mesh_handler
from .utilities.algorithms import crinkle_algorithm
from .utilities.algorithms import outline_algorithm
from .utilities.algorithms import pointset_to_polydata_algorithm
from .utilities.algorithms import set_algorithm_input

# vtkRenderWindow.h; vtkCommonCore only exports these on VTK >= 9.7.
_VTK_CURSOR_DEFAULT = 0
_VTK_CURSOR_HAND = 9

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence
    from typing import TypeAlias

    from numpy.typing import NDArray

    from pyvista import DataSet
    from pyvista import ImageData
    from pyvista import MultiBlock
    from pyvista import PolyData
    from pyvista import RectilinearGrid
    from pyvista.core._typing_core import InteractionEventType
    from pyvista.core._typing_core import MatrixLikeFloat
    from pyvista.core._typing_core import VectorLikeFloat
    from pyvista.core._typing_core import _VectorSequence
    from pyvista.core.utilities.arrays import CellLiteral
    from pyvista.core.utilities.arrays import PointLiteral
    from pyvista.core.utilities.helpers import _NormalsLiteral

    from ._typing import ColorLike
    from .actor import Actor
    from .plotter import BasePlotter
    from .text import Text
    from .volume import Volume

    _PlaneWidget: TypeAlias = _vtk.vtkImplicitPlaneWidget | _vtk.vtkPlaneWidget

_CLOSED_PLOTTER_MSG = 'Cannot add a widget to a closed plotter.'
_SliderStyleOptions = Literal['classic', 'modern']
_SphereStyleOptions = Literal['surface', 'wireframe']


def _float_list(values: VectorLikeFloat) -> list[float]:
    """Return the values as a plain list of floats."""
    return [float(value) for value in values]


def _parse_interaction_event(
    interaction_event: InteractionEventType,
) -> _vtk.vtkCommand.EventIds:
    """Parse the interaction event.

    Parameters
    ----------
    interaction_event : InteractionEventType
        The VTK interaction event to use for triggering the callback. Accepts
        either the strings ``'start'``, ``'end'``, ``'always'`` or a
        :vtk:`vtkCommand.EventIds`.

    Returns
    -------
    :vtk:`vtkCommand.EventIds`
        VTK Event type.

    """
    if not isinstance(interaction_event, (_vtk.vtkCommand.EventIds, str)):
        msg = (  # type: ignore[unreachable]
            'Expected type for `interaction_event` is either a str '
            'or an instance of `vtk.vtkCommand.EventIds`.'
            f' ({type(interaction_event)}) was given.'
        )
        raise TypeError(msg)

    if isinstance(interaction_event, _vtk.vtkCommand.EventIds):
        return interaction_event

    event_map = {
        'start': _vtk.vtkCommand.StartInteractionEvent,
        'end': _vtk.vtkCommand.EndInteractionEvent,
        'always': _vtk.vtkCommand.InteractionEvent,
    }
    if interaction_event not in event_map:
        expected = ', '.join(f'`{e}`' for e in event_map)
        msg = (
            f'Expected value for `interaction_event` is {expected}. {interaction_event} was given.'
        )
        raise ValueError(msg)

    return event_map[interaction_event]


class WidgetComponent(_NoNewAttrMixin):
    """Plotter widget component.

    Owns every interactive widget (box, plane, line, slider, sphere,
    spline, button, radio button, measurement, logo, camera, camera3d)
    that has been attached to the owning plotter, along with the
    derived meshes some widgets generate. Constructed lazily on first
    access of ``plotter.widgets`` and registered for close-time
    teardown via ``__plotter_close__``.

    The plotter exposes the public widget surface (``add_*_widget``,
    ``clear_*_widgets``, ``add_mesh_clip_box``, etc.) as forwarding
    shims that delegate here.

    Parameters
    ----------
    plotter : pyvista.BasePlotter
        Owning plotter. Stored as a strong reference; the component's
        lifetime is bounded by the plotter's lifetime.

    Attributes
    ----------
    box_widgets : list
        :vtk:`vtkBoxWidget` instances added via :meth:`add_box_widget`.
    box_clipped_meshes : list
        Meshes produced by box-widget clipping in :meth:`add_mesh_clip_box`.
    plane_widgets : list
        :vtk:`vtkImplicitPlaneWidget` instances added via
        :meth:`add_plane_widget`.
    plane_clipped_meshes : list
        Meshes produced by plane-widget clipping in
        :meth:`add_mesh_clip_plane`.
    plane_sliced_meshes : list
        Meshes produced by plane-widget slicing in :meth:`add_mesh_slice`.
    line_widgets : list
        :vtk:`vtkLineWidget` instances added via :meth:`add_line_widget`.
    slider_widgets : list
        :vtk:`vtkSliderWidget` instances added via
        :meth:`add_slider_widget`.
    threshold_meshes : list
        Meshes produced by threshold sliders in :meth:`add_mesh_threshold`.
    isovalue_meshes : list
        Meshes produced by isovalue sliders in :meth:`add_mesh_isovalue`.
    spline_widgets : list
        :vtk:`vtkSplineWidget` instances added via
        :meth:`add_spline_widget`.
    spline_sliced_meshes : list
        Meshes produced by spline slicing in :meth:`add_mesh_slice_spline`.
    sphere_widgets : list
        :vtk:`vtkSphereWidget` instances added via
        :meth:`add_sphere_widget`.
    button_widgets : list
        Checkbox / radio button widgets.
    radio_button_widget_dict : dict
        Mapping of group name to the radio buttons in that group.
    radio_button_title_dict : dict
        Mapping of group name to title actors for that group.
    distance_widgets : list
        Measurement widgets added via :meth:`add_measurement_widget`.
    logo_widgets : list
        Logo widgets added via :meth:`add_logo_widget`.
    camera_widgets : list
        Camera-orientation widgets added via
        :meth:`add_camera_orientation_widget`.
    camera3d_widgets : list
        3D camera widgets added via :meth:`add_camera3d_widget`.

    .. versionadded:: 0.48.0

    """

    def __init__(self, plotter: BasePlotter) -> None:
        """Initialize the widget component."""
        self._plotter = plotter
        self.camera_widgets: list[_vtk.vtkCameraOrientationWidget] = []
        self._camera_widget_observers: list[tuple[_vtk.vtkRenderer, int]] = []
        self.box_widgets: list[_vtk.vtkBoxWidget] = []
        self.box_clipped_meshes: list[DataSet] = []
        self.plane_widgets: list[_PlaneWidget] = []
        self.plane_clipped_meshes: list[DataSet] = []
        self.plane_sliced_meshes: list[DataSet] = []
        self.line_widgets: list[_vtk.vtkLineWidget] = []
        self.slider_widgets: list[_vtk.vtkSliderWidget] = []
        self.threshold_meshes: list[DataSet] = []
        self.isovalue_meshes: list[DataSet] = []
        self.spline_widgets: list[_vtk.vtkSplineWidget] = []
        self.spline_sliced_meshes: list[DataSet] = []
        self.sphere_widgets: list[_vtk.vtkSphereWidget] = []
        self.button_widgets: list[_vtk.vtkButtonWidget] = []
        self.radio_button_widget_dict: dict[str, list[_vtk.vtkButtonWidget]] = {}
        self.radio_button_title_dict: dict[str, list[Text]] = {}
        self.distance_widgets: list[_vtk.vtkDistanceWidget] = []
        self.logo_widgets: list[_vtk.vtkLogoWidget] = []
        self.camera3d_widgets: list[_vtk.vtkCamera3DWidget] = []
        self._retired_widgets: list[_vtk.vtkInteractorObserver] = []
        self._in_widget_callback = 0

    def _clear_retired_widgets(self) -> None:
        """Release disabled widgets only after VTK has finished dispatching their events."""
        if self._in_widget_callback == 0:
            self._retired_widgets.clear()

    def _retire_widgets(self, widgets: Sequence[_vtk.vtkInteractorObserver]) -> None:
        """Keep widgets alive while VTK is still handling a callback."""
        if self._in_widget_callback > 0:
            self._retired_widgets.extend(widgets)
        else:
            self._retired_widgets.clear()

    def _invoke_widget_callback(self, callback: Callable[..., object] | None, *args: Any) -> None:
        """Protect widgets across nested callbacks."""
        self._clear_retired_widgets()
        if not callable(callback):
            return
        self._in_widget_callback += 1
        try:
            try_callback(callback, *args)
        finally:
            self._in_widget_callback -= 1

    def add_box_widget(
        self,
        callback: Callable[..., object] | None,
        *,
        bounds: VectorLikeFloat | None = None,
        factor: float = 1.25,
        rotation_enabled: bool = True,
        color: ColorLike | None = None,
        use_planes: bool = False,
        outline_translation: bool = True,
        pass_widget: bool = False,
        interaction_event: InteractionEventType = 'end',
    ) -> _vtk.vtkBoxWidget:
        """Add a box widget to the scene.

        This is useless without a callback function. You can pass a
        callable function that takes a single argument, the PolyData
        box output from this widget, and performs a task with that
        box.

        Parameters
        ----------
        callback : callable
            The method called every time the box is updated. This has
            two options: Take a single argument, the ``PolyData`` box
            (default) or if ``use_planes=True``, then it takes a
            single argument of the plane collection as a :vtk:`vtkPlanes`
            object.

        bounds : VectorLikeFloat
            Length 6 tuple of the bounding box where the widget is
            placed.

        factor : float, optional
            An inflation factor to expand on the bounds when placing.

        rotation_enabled : bool, optional
            If ``False``, the box widget cannot be rotated and is
            strictly orthogonal to the Cartesian axes.

        color : ColorLike, optional
            Either a string, rgb sequence, or hex color string.
            Defaults to :attr:`pyvista.global_theme.font.color
            <pyvista.plotting.themes._Font.color>`.

        use_planes : bool, optional
            Changes the arguments passed to the callback to the planes
            that make up the box.

        outline_translation : bool, optional
            If ``False``, the box widget cannot be translated and is
            strictly placed at the given bounds.

        pass_widget : bool, optional
            If ``True``, the widget will be passed as the last
            argument of the callback.

        interaction_event : InteractionEventType, optional
            The VTK interaction event to use for triggering the
            callback. Accepts either the strings ``'start'``, ``'end'``,
            ``'always'`` or a :vtk:`vtkCommand.EventIds`.

            .. versionchanged:: 0.38.0
               Now accepts either strings or :vtk:`vtkCommand.EventIds`.

        Returns
        -------
        :vtk:`vtkBoxWidget`
            Box widget.

        Examples
        --------
        Shows an interactive box that is used to resize and relocate a sphere.

        >>> import pyvista as pv
        >>> import numpy as np
        >>> pl = pv.Plotter()
        >>> def simulate(widget):
        ...     bounds = widget.bounds
        ...     new_center = np.array(
        ...         [
        ...             (bounds[0] + bounds[1]) / 2,
        ...             (bounds[2] + bounds[3]) / 2,
        ...             (bounds[4] + bounds[5]) / 2,
        ...         ]
        ...     )
        ...     new_radius = (
        ...         min(
        ...             (bounds[1] - bounds[0]) / 2,
        ...             (bounds[3] - bounds[2]) / 2,
        ...             (bounds[5] - bounds[4]) / 2,
        ...         )
        ...         - 0.3
        ...     )
        ...     sphere = pv.Sphere(radius=new_radius, center=new_center)
        ...     _ = pl.add_mesh(sphere, name='Sphere')
        >>> _ = pl.add_box_widget(callback=simulate)
        >>> pl.show()

        """
        widget_bounds = _float_list(self._plotter.bounds if bounds is None else bounds)

        def _the_callback(box_widget: _vtk.vtkBoxWidget, _event: str | None) -> None:
            the_box = pv.PolyData()
            box_widget.GetPolyData(the_box)
            planes = _vtk.vtkPlanes()
            box_widget.GetPlanes(planes)
            if callable(callback):
                args: list[Any] = [planes] if use_planes else [the_box]
                if pass_widget:
                    args.append(box_widget)
                self._invoke_widget_callback(callback, *args)

        self._clear_retired_widgets()
        box_widget = _vtk.vtkBoxWidget()
        box_widget.GetOutlineProperty().SetColor(
            Color(color, default_color=pv.global_theme.font.color).float_rgb,
        )
        box_widget.SetInteractor(self._plotter._get_iren_not_none(_CLOSED_PLOTTER_MSG).interactor)
        box_widget.SetCurrentRenderer(self._plotter.renderer)
        box_widget.SetPlaceFactor(factor)
        box_widget.SetRotationEnabled(rotation_enabled)
        box_widget.SetTranslationEnabled(outline_translation)
        box_widget.PlaceWidget(widget_bounds)
        box_widget.On()
        box_widget.AddObserver(
            _parse_interaction_event(interaction_event),
            _the_callback,
        )
        _the_callback(box_widget, None)

        self.box_widgets.append(box_widget)
        return box_widget

    def clear_box_widgets(self) -> None:
        """Remove all of the box widgets."""
        for box_widget in self.box_widgets:
            box_widget.Off()
        self._retire_widgets(self.box_widgets)
        self.box_widgets.clear()

    def add_mesh_clip_box(
        self,
        /,
        mesh: DataSet | _vtk.vtkDataSet | _vtk.vtkAlgorithm,
        *,
        invert: bool = False,
        rotation_enabled: bool = True,
        widget_color: ColorLike | None = None,
        outline_translation: bool = True,
        merge_points: bool = True,
        crinkle: bool = False,
        interaction_event: InteractionEventType = 'end',
        factor: float = 1.25,
        **kwargs: Any,
    ) -> Actor:
        """Clip a mesh using a box widget.

        Add a mesh to the scene with a box widget that is used to clip
        the mesh interactively.

        The clipped mesh is saved to the ``.box_clipped_meshes`` attribute on
        the plotter.

        Parameters
        ----------
        mesh : DataSet | :vtk:`vtkDataSet` | :vtk:`vtkAlgorithm`
            The input dataset to add to the scene and clip or algorithm that
            produces said mesh.

        invert : bool, optional
            Flag on whether to flip/invert the clip.

        factor : float, optional
            An inflation factor to expand on the bounds when placing.

        rotation_enabled : bool, optional
            If ``False``, the box widget cannot be rotated and is strictly
            orthogonal to the Cartesian axes.

        widget_color : ColorLike, optional
            Color of the widget. Either a string, RGB sequence, or
            hex color string. For example:

            * ``color='white'``
            * ``color='w'``
            * ``color=[1.0, 1.0, 1.0]``
            * ``color='#FFFFFF'``

        outline_translation : bool, optional
            If ``False``, the plane widget cannot be translated and is
            strictly placed at the given bounds.

        merge_points : bool, optional
            If ``True`` (default), coinciding points of independently
            defined mesh elements will be merged.

        crinkle : bool, optional
            Crinkle the clip by extracting the entire cells along the clip.

        interaction_event : InteractionEventType, optional
            The VTK interaction event to use for triggering the
            callback. Accepts either the strings ``'start'``, ``'end'``,
            ``'always'`` or a :vtk:`vtkCommand.EventIds`.

            .. versionchanged:: 0.38.0
               Changed from ``event_type`` to ``interaction_event`` and now
               accepts either strings and :vtk:`vtkCommand.EventIds`.

        **kwargs : dict, optional
            All additional keyword arguments are passed to
            :func:`pyvista.Plotter.add_mesh` to control how the mesh is
            displayed.

        Returns
        -------
        pyvista.Actor
            Actor of the mesh.

        Examples
        --------
        Shows an interactive clip box.

        >>> import pyvista as pv
        >>> mesh = pv.ParametricConicSpiral()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh_clip_box(mesh, color='white')
        >>> pl.show()

        """
        mesh, algo = algorithm_to_mesh_handler(
            add_ids_algorithm(mesh, point_ids=False, cell_ids=True),
        )

        name = kwargs.get('name', mesh.memory_address)
        rng = mesh.get_data_range(kwargs.get('scalars'))
        kwargs.setdefault('clim', kwargs.pop('rng', rng))
        mesh.set_active_scalars(kwargs.get('scalars', mesh.active_scalars_name))

        self._plotter.add_mesh(outline_algorithm(algo), name=f'{name}-outline', opacity=0.0)

        port = 1 if invert else 0

        clipper = _vtk.vtkBoxClipDataSet()
        if not merge_points:
            # vtkBoxClipDataSet uses vtkMergePoints by default
            clipper.SetLocator(_vtk.vtkNonMergingPointLocator())
        set_algorithm_input(clipper, algo)
        clipper.GenerateClippedOutputOn()

        if crinkle:
            crinkler = crinkle_algorithm(clipper.GetOutputPort(port), algo)
            box_clipped_mesh = _get_output(crinkler, output_type=pv.UnstructuredGrid)
        else:
            box_clipped_mesh = _get_output(clipper, output_type=pv.UnstructuredGrid, oport=port)

        self.box_clipped_meshes.append(box_clipped_mesh)

        def callback(planes: _vtk.vtkPlanes) -> None:
            bounds: list[Any] = []
            for i in range(planes.GetNumberOfPlanes()):
                plane = planes.GetPlane(i)
                bounds.append(plane.GetNormal())
                bounds.append(plane.GetOrigin())

            clipper.SetBoxClip(*bounds)
            clipper.Update()
            clipped: DataSet
            if crinkle:
                clipped = pv.wrap(crinkler.GetOutputDataObject(0))
            else:
                clipped = _get_output(clipper, output_type=pv.UnstructuredGrid, oport=port)
            box_clipped_mesh.shallow_copy(clipped)

        self.add_box_widget(
            callback=callback,
            bounds=mesh.bounds,
            factor=factor,
            rotation_enabled=rotation_enabled,
            use_planes=True,
            color=widget_color,
            outline_translation=outline_translation,
            interaction_event=interaction_event,
        )

        if crinkle:
            return self._plotter.add_mesh(crinkler, reset_camera=False, **kwargs)
        return self._plotter.add_mesh(clipper.GetOutputPort(port), reset_camera=False, **kwargs)

    # fmt: off
    # ruff: disable[E501]
    @overload
    def add_plane_widget(self: Any, callback: Callable[..., object] | None, *, normal: VectorLikeFloat | _NormalsLiteral = ..., origin: VectorLikeFloat | None = ..., bounds: VectorLikeFloat | None = ..., factor: float = ..., color: ColorLike | None = ..., assign_to_axis: str | int | None = ..., tubing: bool = ..., outline_translation: bool = ..., origin_translation: bool = ..., implicit: Literal[True] = ..., pass_widget: bool = ..., test_callback: bool = ..., normal_rotation: bool = ..., interaction_event: InteractionEventType = ..., outline_opacity: bool | float | None = ...) -> _vtk.vtkImplicitPlaneWidget: ...
    @overload
    def add_plane_widget(self: Any, callback: Callable[..., object] | None, *, normal: VectorLikeFloat | _NormalsLiteral = ..., origin: VectorLikeFloat | None = ..., bounds: VectorLikeFloat | None = ..., factor: float = ..., color: ColorLike | None = ..., assign_to_axis: str | int | None = ..., tubing: bool = ..., outline_translation: bool = ..., origin_translation: bool = ..., implicit: Literal[False], pass_widget: bool = ..., test_callback: bool = ..., normal_rotation: bool = ..., interaction_event: InteractionEventType = ..., outline_opacity: bool | float | None = ...) -> _vtk.vtkPlaneWidget: ...
    @overload
    def add_plane_widget(self: Any, callback: Callable[..., object] | None, *, normal: VectorLikeFloat | _NormalsLiteral = ..., origin: VectorLikeFloat | None = ..., bounds: VectorLikeFloat | None = ..., factor: float = ..., color: ColorLike | None = ..., assign_to_axis: str | int | None = ..., tubing: bool = ..., outline_translation: bool = ..., origin_translation: bool = ..., implicit: bool = ..., pass_widget: bool = ..., test_callback: bool = ..., normal_rotation: bool = ..., interaction_event: InteractionEventType = ..., outline_opacity: bool | float | None = ...) -> _vtk.vtkImplicitPlaneWidget | _vtk.vtkPlaneWidget: ...
    # ruff: enable[E501]
    # fmt: on
    def add_plane_widget(
        self,
        callback: Callable[..., object] | None,
        *,
        normal: VectorLikeFloat | _NormalsLiteral = 'x',
        origin: VectorLikeFloat | None = None,
        bounds: VectorLikeFloat | None = None,
        factor: float = 1.25,
        color: ColorLike | None = None,
        assign_to_axis: str | int | None = None,
        tubing: bool = False,
        outline_translation: bool = False,
        origin_translation: bool = True,
        implicit: bool = True,
        pass_widget: bool = False,
        test_callback: bool = True,
        normal_rotation: bool = True,
        interaction_event: InteractionEventType = 'end',
        outline_opacity: bool | float | None = None,
    ) -> _vtk.vtkImplicitPlaneWidget | _vtk.vtkPlaneWidget:
        """Add a plane widget to the scene.

        This is useless without a callback function. You can pass a
        callable function that takes two arguments, the normal and
        origin of the plane in that order output from this widget, and
        performs a task with that plane.

        Parameters
        ----------
        callback : callable
            The method called every time the plane is updated. Takes
            two arguments, the normal and origin of the plane in that
            order.

        normal : str | VectorLikeFloat
            The starting normal vector of the plane. A string must be
            one of ``'x'``, ``'y'``, ``'z'``, ``'-x'``, ``'-y'`` or ``'-z'``.

        origin : VectorLikeFloat
            The starting coordinate of the center of the plane.

        bounds : VectorLikeFloat
            Length 6 tuple of the bounding box where the widget is placed.

        color : ColorLike, optional
            Either a string, rgb list, or hex color string.

        factor : float, optional
            An inflation factor to expand on the bounds when placing.

        assign_to_axis : str or int, optional
            Assign the normal of the plane to be parallel with a given
            axis: options are ``(0, 'x')``, ``(1, 'y')``, or ``(2,
            'z')``.

        tubing : bool, optional
            When using an implicit plane widget, this controls whether
            or not tubing is shown around the plane's boundaries.

        outline_translation : bool, optional
            If ``False``, the plane widget cannot be translated and is
            strictly placed at the given bounds. Only valid when using
            an implicit plane.

        origin_translation : bool, optional
            If ``False``, the plane widget cannot be translated by its
            origin and is strictly placed at the given origin. Only
            valid when using an implicit plane.

        implicit : bool, optional
            When ``True``, a :vtk:`vtkImplicitPlaneWidget` is used and
            when ``False``, a :vtk:`vtkPlaneWidget` is used.

        pass_widget : bool, optional
            If ``True``, the widget will be passed as the last
            argument of the callback.

        test_callback : bool, optional
            If ``True``, run the callback function after the widget is
            created.

        normal_rotation : bool, optional
            Set the opacity of the normal vector arrow to 0 such that
            it is effectively disabled. This prevents the user from
            rotating the normal. This is forced to ``False`` when
            ``assign_to_axis`` is set.

        interaction_event : InteractionEventType, optional
            The VTK interaction event to use for triggering the
            callback. Accepts either the strings ``'start'``, ``'end'``,
            ``'always'`` or a :vtk:`vtkCommand.EventIds`.

            .. versionchanged:: 0.38.0
               Now accepts either strings and :vtk:`vtkCommand.EventIds`.

        outline_opacity : bool or float, optional
            Set the visible of outline. Only valid when using
            an implicit plane. Either a ``bool`` or float.

            .. versionadded:: 0.44.0

        Returns
        -------
        output : :vtk:`vtkImplicitPlaneWidget` | :vtk:`vtkPlaneWidget`
            Plane widget.

        Examples
        --------
        Shows an interactive plane moving along the x-axis in the random-hill example,
        which is used to mark the max altitude at a particular distance x.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> mesh = examples.load_random_hills()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh)
        >>> def callback(normal, origin):
        ...     slc = mesh.slice(normal=normal, origin=origin)
        ...     origin = list(origin)
        ...     origin[2] = slc.bounds.z_max
        ...     peak_plane = pv.Plane(
        ...         center=origin,
        ...         direction=[0, 0, 1],
        ...         i_size=20,
        ...         j_size=20,
        ...     )
        ...     _ = pl.add_mesh(peak_plane, name='Peak', color='red', opacity=0.4)
        >>> _ = pl.add_plane_widget(callback, normal_rotation=False)
        >>> pl.show()

        """
        widget_origin = _float_list(self._plotter.center if origin is None else origin)
        widget_bounds = _float_list(self._plotter.bounds if bounds is None else bounds)

        normal_vector = _float_list(
            _NORMALS[normal.lower()] if isinstance(normal, str) else normal
        )

        widget_color_ = Color(color, default_color=pv.global_theme.font.color)

        if assign_to_axis:
            normal_rotation = False

        def _the_callback(widget: _PlaneWidget, _event: str | None) -> None:
            the_plane = _vtk.vtkPlane()
            widget.GetPlane(the_plane)
            plane_normal = the_plane.GetNormal()
            plane_origin = the_plane.GetOrigin()
            if pass_widget:
                self._invoke_widget_callback(callback, plane_normal, plane_origin, widget)
            else:
                self._invoke_widget_callback(callback, plane_normal, plane_origin)

        self._clear_retired_widgets()
        plane_widget: _PlaneWidget
        if implicit:
            implicit_widget = _vtk.vtkImplicitPlaneWidget()
            implicit_widget.GetNormalProperty().SetColor(widget_color_.float_rgb)
            implicit_widget.GetOutlineProperty().SetColor(widget_color_.float_rgb)
            implicit_widget.GetOutlineProperty().SetOpacity(widget_color_.opacity)
            implicit_widget.SetTubing(tubing)
            implicit_widget.SetOutlineTranslation(outline_translation)
            implicit_widget.SetOriginTranslation(origin_translation)

            _start_interact = lambda plane_widget, event: plane_widget.SetDrawPlane(True)  # noqa: ARG005
            _stop_interact = lambda plane_widget, event: plane_widget.SetDrawPlane(False)  # noqa: ARG005

            implicit_widget.SetDrawPlane(False)
            implicit_widget.AddObserver(_vtk.vtkCommand.StartInteractionEvent, _start_interact)
            implicit_widget.AddObserver(_vtk.vtkCommand.EndInteractionEvent, _stop_interact)
            implicit_widget.SetPlaceFactor(factor)
            implicit_widget.PlaceWidget(widget_bounds)
            implicit_widget.SetOrigin(widget_origin)

            if not normal_rotation:
                implicit_widget.GetNormalProperty().SetOpacity(0)

            if outline_opacity is not None:
                implicit_widget.GetOutlineProperty().SetOpacity(float(outline_opacity))

            plane_widget = implicit_widget
        else:
            # Position of the small plane
            source = _vtk.vtkPlaneSource()
            source.SetNormal(*normal_vector)
            source.SetCenter(*widget_origin)
            source.SetPoint1(
                widget_origin[0] + (widget_bounds[1] - widget_bounds[0]) * 0.01,
                widget_origin[1] - (widget_bounds[3] - widget_bounds[2]) * 0.01,
                widget_origin[2],
            )
            source.SetPoint2(
                widget_origin[0] - (widget_bounds[1] - widget_bounds[0]) * 0.01,
                widget_origin[1] + (widget_bounds[3] - widget_bounds[2]) * 0.01,
                widget_origin[2],
            )
            source.Update()
            poly_widget = _vtk.vtkPlaneWidget()
            poly_widget.SetHandleSize(0.01)
            # Position of the widget
            poly_widget.SetInputData(source.GetOutput())
            poly_widget.SetRepresentationToOutline()
            poly_widget.SetPlaceFactor(factor)
            poly_widget.PlaceWidget(widget_bounds)
            poly_widget.SetCenter(*widget_origin)  # Necessary
            poly_widget.GetPlaneProperty().SetColor(widget_color_.float_rgb)  # self.C_LOT[fn])
            poly_widget.GetHandleProperty().SetColor(widget_color_.float_rgb)

            if not normal_rotation:
                poly_widget.GetHandleProperty().SetOpacity(0)

            plane_widget = poly_widget

        plane_widget.GetPlaneProperty().SetOpacity(0.5)
        plane_widget.SetInteractor(
            self._plotter._get_iren_not_none(_CLOSED_PLOTTER_MSG).interactor
        )
        plane_widget.SetCurrentRenderer(self._plotter.renderer)

        if assign_to_axis:
            # Note that normal_rotation was forced to False
            if assign_to_axis in [0, 'x', 'X']:
                plane_widget.NormalToXAxisOn()
                plane_widget.SetNormal(*_NORMALS['x'])
            elif assign_to_axis in [1, 'y', 'Y']:
                plane_widget.NormalToYAxisOn()
                plane_widget.SetNormal(*_NORMALS['y'])
            elif assign_to_axis in [2, 'z', 'Z']:
                plane_widget.NormalToZAxisOn()
                plane_widget.SetNormal(*_NORMALS['z'])
            else:
                msg = 'assign_to_axis not understood'
                raise RuntimeError(msg)
        else:
            plane_widget.SetNormal(*normal_vector)

        plane_widget.Modified()
        plane_widget.UpdatePlacement()
        plane_widget.On()
        plane_widget.AddObserver(
            _parse_interaction_event(interaction_event),
            _the_callback,
        )
        if test_callback:
            _the_callback(plane_widget, None)  # Trigger immediate update

        self.plane_widgets.append(plane_widget)
        return plane_widget

    def clear_plane_widgets(self) -> None:
        """Remove all of the plane widgets."""
        for plane_widget in self.plane_widgets:
            plane_widget.Off()
        self._retire_widgets(self.plane_widgets)
        self.plane_widgets.clear()

    def add_mesh_clip_plane(
        self,
        /,
        mesh: DataSet | _vtk.vtkDataSet | _vtk.vtkAlgorithm,
        *,
        normal: VectorLikeFloat | _NormalsLiteral = 'x',
        invert: bool = False,
        widget_color: ColorLike | None = None,
        value: float = 0.0,
        factor: float = 1.25,
        assign_to_axis: str | int | None = None,
        tubing: bool = False,
        origin_translation: bool = True,
        outline_translation: bool = False,
        implicit: bool = True,
        normal_rotation: bool = True,
        crinkle: bool = False,
        interaction_event: InteractionEventType = 'end',
        origin: VectorLikeFloat | None = None,
        outline_opacity: bool | float | None = None,
        **kwargs: Any,
    ) -> Actor:
        """Clip a mesh using a plane widget.

        Add a mesh to the scene with a plane widget that is used to clip
        the mesh interactively.

        The clipped mesh is saved to the ``.plane_clipped_meshes``
        attribute on the plotter.

        Parameters
        ----------
        mesh : DataSet | :vtk:`vtkDataSet` | :vtk:`vtkAlgorithm`
            The input dataset to add to the scene and clip or algorithm that
            produces said mesh.

        normal : str | VectorLikeFloat, optional
            The starting normal vector of the plane. A string must be
            one of ``'x'``, ``'y'``, ``'z'``, ``'-x'``, ``'-y'`` or ``'-z'``.

        invert : bool, optional
            Flag on whether to flip/invert the clip.

        widget_color : ColorLike, optional
            Either a string, RGB list, or hex color string.

        value : float, optional
            Set the clipping value along the normal direction.
            The default value is 0.0.

        factor : float, optional
            An inflation factor to expand on the bounds when placing.

        assign_to_axis : str or int, optional
            Assign the normal of the plane to be parallel with a given
            axis. Options are ``(0, 'x')``, ``(1, 'y')``, or ``(2,
            'z')``.

        tubing : bool, optional
            When using an implicit plane widget, this controls whether
            or not tubing is shown around the plane's boundaries.

        origin_translation : bool, optional
            If ``False``, the plane widget cannot be translated by its
            origin and is strictly placed at the given origin. Only
            valid when using an implicit plane.

        outline_translation : bool, optional
            If ``False``, the box widget cannot be translated and is
            strictly placed at the given bounds.

        implicit : bool, optional
            When ``True``, a :vtk:`vtkImplicitPlaneWidget` is used and
            when ``False``, a :vtk:`vtkPlaneWidget` is used.

        normal_rotation : bool, optional
            Set the opacity of the normal vector arrow to 0 such that
            it is effectively disabled. This prevents the user from
            rotating the normal. This is forced to ``False`` when
            ``assign_to_axis`` is set.

        crinkle : bool, optional
            Crinkle the clip by extracting the entire cells along the clip.

        interaction_event : InteractionEventType, optional
            The VTK interaction event to use for triggering the
            callback. Accepts either the strings ``'start'``, ``'end'``,
            ``'always'`` or a :vtk:`vtkCommand.EventIds`.

            .. versionchanged:: 0.38.0
               Now accepts either strings or :vtk:`vtkCommand.EventIds`.

        origin : VectorLikeFloat, optional
            The starting coordinate of the center of the plane.

        outline_opacity : bool or float, optional
            Set the visible of outline. Only valid when using
            an implicit plane. Either a ``bool`` or float.

            .. versionadded:: 0.44.0

        **kwargs : dict, optional
            All additional keyword arguments are passed to
            :func:`pyvista.Plotter.add_mesh` to control how the mesh is
            displayed.

        Returns
        -------
        pyvista.Actor
            Actor of the mesh.

        Examples
        --------
        Shows an interactive plane used to clip the mesh and store it.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> vol = examples.load_airplane()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh_clip_plane(vol, normal=[0, -1, 0])
        >>> pl.show(cpos=[-2.1, 0.6, 1.5])
        >>> pl.widgets.plane_clipped_meshes  # doctest:+SKIP

        """
        mesh, algo = algorithm_to_mesh_handler(
            add_ids_algorithm(mesh, point_ids=False, cell_ids=True),
        )

        name = kwargs.get('name', mesh.memory_address)
        rng = mesh.get_data_range(kwargs.get('scalars'))
        kwargs.setdefault('clim', kwargs.pop('rng', rng))
        mesh.set_active_scalars(kwargs.get('scalars', mesh.active_scalars_name))
        if origin is None:
            origin = mesh.center

        self._plotter.add_mesh(outline_algorithm(algo), name=f'{name}-outline', opacity=0.0)

        if isinstance(mesh, _vtk.vtkPolyData):
            clipper = _vtk.vtkClipPolyData()
        # elif isinstance(mesh, vtk.vtkImageData):
        #     clipper = vtk.vtkClipVolume()
        #     clipper.SetMixed3DCellGeneration(True)
        else:
            clipper = _vtk.vtkTableBasedClipDataSet()  # type: ignore[assignment]
        set_algorithm_input(clipper, algo)
        clipper.SetValue(value)
        clipper.SetInsideOut(invert)  # invert the clip if needed

        plane_clipped_mesh: DataSet
        if crinkle:
            crinkler = crinkle_algorithm(clipper, algo)
            plane_clipped_mesh = _get_output(crinkler, output_type=pv.UnstructuredGrid)
        else:
            plane_clipped_mesh = _get_output(
                clipper, output_type=(pv.PolyData, pv.UnstructuredGrid)
            )
        self.plane_clipped_meshes.append(plane_clipped_mesh)

        def callback(plane_normal: VectorLikeFloat, loc: VectorLikeFloat) -> None:
            function = generate_plane(plane_normal, loc)
            clipper.SetClipFunction(function)  # the implicit function
            clipper.Update()  # Perform the Cut
            if crinkle:
                clipped = pv.wrap(crinkler.GetOutputDataObject(0))
            else:
                clipped = pv.wrap(clipper.GetOutput())
            plane_clipped_mesh.shallow_copy(clipped)

        self.add_plane_widget(
            callback=callback,
            bounds=mesh.bounds,
            factor=factor,
            normal=normal,
            color=widget_color,
            tubing=tubing,
            assign_to_axis=assign_to_axis,
            origin_translation=origin_translation,
            outline_translation=outline_translation,
            implicit=implicit,
            origin=origin,
            normal_rotation=normal_rotation,
            interaction_event=interaction_event,
            outline_opacity=outline_opacity,
        )

        if crinkle:
            return self._plotter.add_mesh(crinkler, **kwargs)
        return self._plotter.add_mesh(clipper, **kwargs)

    # fmt: off
    # ruff: disable[E501]
    @overload
    def add_volume_clip_plane(self: Any, /, volume: Volume | ImageData | RectilinearGrid, *, normal: VectorLikeFloat | _NormalsLiteral = ..., invert: bool = ..., widget_color: ColorLike | None = ..., value: float = ..., factor: float = ..., assign_to_axis: str | int | None = ..., tubing: bool = ..., origin_translation: bool = ..., outline_translation: bool = ..., implicit: Literal[True] = ..., normal_rotation: bool = ..., interaction_event: InteractionEventType = ..., origin: VectorLikeFloat | None = ..., outline_opacity: bool | float | None = ..., **kwargs: Any) -> _vtk.vtkImplicitPlaneWidget: ...
    @overload
    def add_volume_clip_plane(self: Any, /, volume: Volume | ImageData | RectilinearGrid, *, normal: VectorLikeFloat | _NormalsLiteral = ..., invert: bool = ..., widget_color: ColorLike | None = ..., value: float = ..., factor: float = ..., assign_to_axis: str | int | None = ..., tubing: bool = ..., origin_translation: bool = ..., outline_translation: bool = ..., implicit: Literal[False], normal_rotation: bool = ..., interaction_event: InteractionEventType = ..., origin: VectorLikeFloat | None = ..., outline_opacity: bool | float | None = ..., **kwargs: Any) -> _vtk.vtkPlaneWidget: ...
    @overload
    def add_volume_clip_plane(self: Any, /, volume: Volume | ImageData | RectilinearGrid, *, normal: VectorLikeFloat | _NormalsLiteral = ..., invert: bool = ..., widget_color: ColorLike | None = ..., value: float = ..., factor: float = ..., assign_to_axis: str | int | None = ..., tubing: bool = ..., origin_translation: bool = ..., outline_translation: bool = ..., implicit: bool = ..., normal_rotation: bool = ..., interaction_event: InteractionEventType = ..., origin: VectorLikeFloat | None = ..., outline_opacity: bool | float | None = ..., **kwargs: Any) -> _vtk.vtkImplicitPlaneWidget | _vtk.vtkPlaneWidget: ...
    # ruff: enable[E501]
    # fmt: on
    def add_volume_clip_plane(
        self,
        /,
        volume: Volume | ImageData | RectilinearGrid,
        *,
        normal: VectorLikeFloat | _NormalsLiteral = 'x',
        invert: bool = False,  # noqa: ARG002
        widget_color: ColorLike | None = None,
        value: float = 0.0,  # noqa: ARG002
        factor: float = 1.25,
        assign_to_axis: str | int | None = None,
        tubing: bool = False,
        origin_translation: bool = True,
        outline_translation: bool = False,
        implicit: bool = True,
        normal_rotation: bool = True,
        interaction_event: InteractionEventType = 'end',
        origin: VectorLikeFloat | None = None,
        outline_opacity: bool | float | None = None,
        **kwargs: Any,
    ) -> _vtk.vtkImplicitPlaneWidget | _vtk.vtkPlaneWidget:
        """Clip a volume using a plane widget.

        Parameters
        ----------
        volume : pyvista.plotting.volume.Volume or pyvista.ImageData or pyvista.RectilinearGrid
            New dataset of type :class:`pyvista.ImageData` or
            :class:`pyvista.RectilinearGrid`, or the return value from
            :class:`pyvista.plotting.volume.Volume` from :func:`pyvista.Plotter.add_volume`.

        normal : str | VectorLikeFloat, optional
            The starting normal vector of the plane. A string must be
            one of ``'x'``, ``'y'``, ``'z'``, ``'-x'``, ``'-y'`` or ``'-z'``.

        invert : bool, optional
            Flag on whether to flip/invert the clip.

        widget_color : ColorLike, optional
            Either a string, RGB list, or hex color string.

        value : float, optional
            Set the clipping value along the normal direction.
            The default value is 0.0.

        factor : float, optional
            An inflation factor to expand on the bounds when placing.

        assign_to_axis : str or int, optional
            Assign the normal of the plane to be parallel with a given
            axis. Options are ``(0, 'x')``, ``(1, 'y')``, or ``(2,
            'z')``.

        tubing : bool, optional
            When using an implicit plane widget, this controls whether
            or not tubing is shown around the plane's boundaries.

        origin_translation : bool, optional
            If ``False``, the plane widget cannot be translated by its
            origin and is strictly placed at the given origin. Only
            valid when using an implicit plane.

        outline_translation : bool, optional
            If ``False``, the box widget cannot be translated and is
            strictly placed at the given bounds.

        implicit : bool, optional
            When ``True``, a :vtk:`vtkImplicitPlaneWidget` is used and
            when ``False``, a :vtk:`vtkPlaneWidget` is used.

        normal_rotation : bool, optional
            Set the opacity of the normal vector arrow to 0 such that
            it is effectively disabled. This prevents the user from
            rotating the normal. This is forced to ``False`` when
            ``assign_to_axis`` is set.

        interaction_event : InteractionEventType, optional
            The VTK interaction event to use for triggering the
            callback. Accepts either the strings ``'start'``, ``'end'``,
            ``'always'`` or a :vtk:`vtkCommand.EventIds`.

        origin : VectorLikeFloat, optional
            The starting coordinate of the center of the plane.

        outline_opacity : bool or float, optional
            Set the visible of outline. Only valid when using
            an implicit plane. Either a ``bool`` or float.

            .. versionadded:: 0.44.0

        **kwargs : dict, optional
            All additional keyword arguments are passed to
            :func:`pyvista.Plotter.add_volume` to control how the volume is
            displayed. Only applicable if ``volume`` is either a
            :class:`pyvista.ImageData` and :class:`pyvista.RectilinearGrid`.

        Returns
        -------
        output : :vtk:`vtkPlaneWidget` | :vtk:`vtkImplicitPlaneWidget`
            The VTK plane widget depending on the value of ``implicit``.

        """
        if isinstance(volume, (pv.ImageData, pv.RectilinearGrid)):
            volume_actor = self._plotter.add_volume(volume, **kwargs)
        elif not isinstance(volume, pv.plotting.volume.Volume):
            msg = (  # type: ignore[unreachable]
                'The `volume` parameter type must be either pyvista.ImageData, '
                'pyvista.RectilinearGrid, or a pyvista.plotting.volume.Volume '
                'from `Plotter.add_volume`.'
            )
            raise TypeError(msg)
        else:
            assert_empty_kwargs(**kwargs)
            volume_actor = volume

        plane = _vtk.vtkPlane()

        def callback(
            plane_normal: VectorLikeFloat, plane_origin: VectorLikeFloat
        ) -> None:  # numpydoc ignore=PR01
            """Update the plane used to clip the volume."""
            plane.SetNormal(*plane_normal)  # type: ignore[ty:no-matching-overload]
            plane.SetOrigin(*plane_origin)  # type: ignore[ty:no-matching-overload]

        widget = self.add_plane_widget(
            callback=callback,
            bounds=volume_actor.bounds,
            factor=factor,
            normal=normal,
            color=widget_color,
            tubing=tubing,
            assign_to_axis=assign_to_axis,
            origin_translation=origin_translation,
            outline_translation=outline_translation,
            implicit=implicit,
            origin=origin,
            normal_rotation=normal_rotation,
            interaction_event=interaction_event,
            outline_opacity=outline_opacity,
        )
        widget.GetPlane(plane)
        volume_actor.mapper.AddClippingPlane(plane)

        return widget

    def add_mesh_slice(
        self,
        /,
        mesh: DataSet | _vtk.vtkAlgorithm,
        *,
        normal: VectorLikeFloat | _NormalsLiteral = 'x',
        generate_triangles: bool = False,
        widget_color: ColorLike | None = None,
        assign_to_axis: str | int | None = None,
        tubing: bool = False,
        factor: float = 1.25,
        origin_translation: bool = True,
        outline_translation: bool = False,
        implicit: bool = True,
        normal_rotation: bool = True,
        interaction_event: InteractionEventType = 'end',
        origin: VectorLikeFloat | None = None,
        outline_opacity: bool | float | None = None,
        **kwargs: Any,
    ) -> Actor:
        """Slice a mesh using a plane widget.

        Add a mesh to the scene with a plane widget that is used to slice
        the mesh interactively.

        The sliced mesh is saved to the ``.plane_sliced_meshes`` attribute on
        the plotter.

        Parameters
        ----------
        mesh : DataSet | :vtk:`vtkAlgorithm`
            The input dataset to add to the scene and slice or algorithm that
            produces said mesh.

        normal : str | VectorLikeFloat, optional
            The starting normal vector of the plane. A string must be
            one of ``'x'``, ``'y'``, ``'z'``, ``'-x'``, ``'-y'`` or ``'-z'``.

        generate_triangles : bool, optional
            If this is enabled (``False`` by default), the output will be
            triangles otherwise, the output will be the intersection polygons.

        widget_color : ColorLike, optional
            Either a string, RGB sequence, or hex color string. Defaults
            to ``'white'``.

        assign_to_axis : str or int, optional
            Assign the normal of the plane to be parallel with a given axis:
            options are (0, 'x'), (1, 'y'), or (2, 'z').

        factor : float, optional
            Expands the plane bounds. 1.0 means the plane bounds are exactly
            the bounds of the mesh.

        tubing : bool, optional
            When using an implicit plane widget, this controls whether or not
            tubing is shown around the plane's boundaries.

        origin_translation : bool, optional
            If ``False``, the plane widget cannot be translated by its origin
            and is strictly placed at the given origin. Only valid when using
            an implicit plane.

        outline_translation : bool, optional
            If ``False``, the box widget cannot be translated and is strictly
            placed at the given bounds.

        implicit : bool, optional
            When ``True``, a :vtk:`vtkImplicitPlaneWidget` is used and when
            ``False``, a :vtk:`vtkPlaneWidget` is used.

        normal_rotation : bool, optional
            Set the opacity of the normal vector arrow to 0 such that it is
            effectively disabled. This prevents the user from rotating the
            normal. This is forced to ``False`` when ``assign_to_axis`` is set.

        interaction_event : InteractionEventType, optional
            The VTK interaction event to use for triggering the
            callback. Accepts either the strings ``'start'``, ``'end'``,
            ``'always'`` or a :vtk:`vtkCommand.EventIds`.

        origin : VectorLikeFloat, optional
            The starting coordinate of the center of the plane.

        outline_opacity : bool or float, optional
            Set the visible of outline. Only valid when using
            an implicit plane. Either a ``bool`` or float.

            .. versionadded:: 0.44.0

        **kwargs : dict, optional
            All additional keyword arguments are passed to
            :func:`pyvista.Plotter.add_mesh` to control how the mesh is
            displayed.

        Returns
        -------
        pyvista.Actor
            Actor of the mesh.

        Examples
        --------
        Shows an interactive plane used specifically for slicing.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> pl = pv.Plotter()
        >>> mesh = examples.load_channels()
        >>> _ = pl.add_mesh(mesh.outline())
        >>> _ = pl.add_mesh_slice(mesh, normal=[1, 0, 0.3])
        >>> pl.show()

        """
        mesh, algo = algorithm_to_mesh_handler(mesh)

        name = kwargs.get('name', mesh.memory_address)
        rng = mesh.get_data_range(kwargs.get('scalars'))
        kwargs.setdefault('clim', kwargs.pop('rng', rng))
        mesh.set_active_scalars(kwargs.get('scalars', mesh.active_scalars_name))
        if origin is None:
            origin = mesh.center

        self._plotter.add_mesh(
            outline_algorithm(algo or mesh), name=f'{name}-outline', opacity=0.0
        )

        alg = _vtk.vtkCutter()  # Construct the cutter object
        set_algorithm_input(alg, algo or mesh)
        if not generate_triangles:
            alg.GenerateTrianglesOff()

        plane_sliced_mesh = pv.wrap(alg.GetOutput())
        self.plane_sliced_meshes.append(plane_sliced_mesh)

        def callback(plane_normal: VectorLikeFloat, plane_origin: VectorLikeFloat) -> None:
            # create the plane for clipping
            plane = generate_plane(plane_normal, plane_origin)
            alg.SetCutFunction(plane)  # the cutter to use the plane we made
            alg.Update()  # Perform the Cut
            plane_sliced_mesh.shallow_copy(alg.GetOutput())

        self.add_plane_widget(
            callback=callback,
            bounds=mesh.bounds,
            factor=factor,
            normal=normal,
            color=widget_color,
            tubing=tubing,
            assign_to_axis=assign_to_axis,
            origin_translation=origin_translation,
            outline_translation=outline_translation,
            implicit=implicit,
            origin=origin,
            normal_rotation=normal_rotation,
            interaction_event=_parse_interaction_event(interaction_event),
            outline_opacity=outline_opacity,
        )

        return self._plotter.add_mesh(alg, **kwargs)

    def add_mesh_slice_orthogonal(
        self,
        /,
        mesh: DataSet | _vtk.vtkAlgorithm,
        *,
        generate_triangles: bool = False,
        widget_color: ColorLike | None = None,
        tubing: bool = False,
        interaction_event: InteractionEventType = 'end',
        **kwargs: Any,
    ) -> list[Actor]:
        """Slice a mesh with three interactive planes.

        Adds three interactive plane slicing widgets for orthogonal slicing
        along each Cartesian axis.

        Parameters
        ----------
        mesh : DataSet or :vtk:`vtkAlgorithm`
            The input dataset to add to the scene and threshold or algorithm
            that produces said mesh.

        generate_triangles : bool, optional
            If this is enabled (``False`` by default), the output will be
            triangles otherwise, the output will be the intersection polygons.

        widget_color : ColorLike, optional
            Color of the widget. Either a string, RGB sequence, or
            hex color string. For example:

            * ``color='white'``
            * ``color='w'``
            * ``color=[1.0, 1.0, 1.0]``
            * ``color='#FFFFFF'``

        tubing : bool, optional
            When using an implicit plane widget, this controls whether or not
            tubing is shown around the plane's boundaries.

        interaction_event : InteractionEventType, optional
            The VTK interaction event to use for triggering the
            callback. Accepts either the strings ``'start'``, ``'end'``,
            ``'always'`` or a :vtk:`vtkCommand.EventIds`.

        **kwargs : dict, optional
            All additional keyword arguments are passed to
            :func:`pyvista.Plotter.add_mesh` to control how the mesh is
            displayed.

        Returns
        -------
        list
            List of :vtk:`vtkActor`.

        Examples
        --------
        Shows an interactive plane sliced along each Cartesian axis of the mesh.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> mesh = pv.Wavelet()
        >>> _ = pl.add_mesh(mesh.outline())
        >>> _ = pl.add_mesh_slice_orthogonal(mesh)
        >>> pl.show()

        """
        actors: list[Actor] = []
        name = kwargs.pop('name', None)
        for ax in ['x', 'y', 'z']:
            axkwargs = kwargs.copy()
            if name:
                axkwargs['name'] = f'{name}-{ax}'
            a = self.add_mesh_slice(
                mesh,
                assign_to_axis=ax,
                origin_translation=False,
                outline_translation=False,
                generate_triangles=generate_triangles,
                widget_color=widget_color,
                tubing=tubing,
                interaction_event=_parse_interaction_event(interaction_event),
                **axkwargs,
            )
            actors.append(a)

        return actors

    def add_line_widget(
        self,
        callback: Callable[..., object] | None,
        *,
        bounds: VectorLikeFloat | None = None,
        factor: float = 1.25,
        resolution: int = 100,
        color: ColorLike | None = None,
        use_vertices: bool = False,
        pass_widget: bool = False,
        interaction_event: InteractionEventType = 'end',
    ) -> _vtk.vtkLineWidget:
        """Add a line widget to the scene.

        This is useless without a callback function. You can pass a
        callable function that takes a single argument, the PolyData
        line output from this widget, and performs a task with that
        line.

        Parameters
        ----------
        callback : callable
            The method called every time the line is updated. This has
            two options: Take a single argument, the ``PolyData`` line
            (default) or if ``use_vertices=True``, then it can take
            two arguments of the coordinates of the line's end points.

        bounds : VectorLikeFloat, optional
            Length 6 tuple of the bounding box where the widget is
            placed.

        factor : float, optional
            An inflation factor to expand on the bounds when placing.

        resolution : int, optional
            The number of points in the line created.

        color : ColorLike, optional
            Either a string, rgb sequence, or hex color string.

        use_vertices : bool, optional
            Changes the arguments of the callback method to take the end
            points of the line instead of a PolyData object.

        pass_widget : bool, default: False
            If ``True``, the widget will be passed as the last
            argument of the callback.

        interaction_event : InteractionEventType, optional
            The VTK interaction event to use for triggering the
            callback. Accepts either the strings ``'start'``, ``'end'``,
            ``'always'`` or a :vtk:`vtkCommand.EventIds`.

        Returns
        -------
        :vtk:`vtkLineWidget`
            Created line widget.

        Examples
        --------
        Shows an interactive line widget to move the sliced object
        like in ``add_mesh_slice`` function.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> import numpy as np
        >>> model = examples.load_channels()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(model, opacity=0.4)
        >>> def move_center(pointa, pointb):
        ...     center = (np.array(pointa) + np.array(pointb)) / 2
        ...     normal = np.array(pointa) - np.array(pointb)
        ...     single_slc = model.slice(normal=normal, origin=center)
        ...
        ...     _ = pl.add_mesh(single_slc, name='slc')
        >>> _ = pl.add_line_widget(callback=move_center, use_vertices=True)
        >>> pl.show()

        """
        widget_bounds = _float_list(self._plotter.bounds if bounds is None else bounds)

        line_color = Color(color, default_color=pv.global_theme.font.color)

        def _the_callback(widget: _vtk.vtkLineWidget, _event: str | None) -> None:
            pointa = widget.GetPoint1()
            pointb = widget.GetPoint2()
            if callable(callback):
                args: list[Any]
                if use_vertices:
                    args = [pointa, pointb]
                else:
                    the_line = pv.Line(pointa, pointb, resolution=resolution)
                    args = [the_line]
                if pass_widget:
                    args.append(widget)
                self._invoke_widget_callback(callback, *args)

        self._clear_retired_widgets()
        line_widget = _vtk.vtkLineWidget()
        line_widget.GetLineProperty().SetColor(line_color.float_rgb)
        line_widget.SetInteractor(self._plotter._get_iren_not_none(_CLOSED_PLOTTER_MSG).interactor)
        line_widget.SetCurrentRenderer(self._plotter.renderer)
        line_widget.SetPlaceFactor(factor)
        line_widget.PlaceWidget(widget_bounds)
        line_widget.SetResolution(resolution)
        line_widget.Modified()
        line_widget.On()
        line_widget.AddObserver(
            _parse_interaction_event(interaction_event),
            _the_callback,
        )
        _the_callback(line_widget, None)

        self.line_widgets.append(line_widget)
        return line_widget

    def clear_line_widgets(self) -> None:
        """Remove all of the line widgets."""
        for line_widget in self.line_widgets:
            line_widget.Off()
        self._retire_widgets(self.line_widgets)
        self.line_widgets.clear()

    def add_text_slider_widget(
        self,
        callback: Callable[..., object] | None,
        data: list[str],
        *,
        value: float | None = None,
        pointa: VectorLikeFloat = (0.4, 0.9),
        pointb: VectorLikeFloat = (0.9, 0.9),
        color: ColorLike | None = None,
        interaction_event: InteractionEventType = 'end',
        style: _SliderStyleOptions | None = None,
    ) -> _vtk.vtkSliderWidget:
        """Add a text slider bar widget.

        This is useless without a callback function. You can pass a callable
        function that takes a single argument, the value of this slider widget,
        and performs a task with that value.

        Parameters
        ----------
        callback : callable
            The method called every time the slider is updated. This should take
            a single parameter: the float value of the slider.

        data : list
            The list of possible values displayed on the slider bar.

        value : float, optional
            The starting value of the slider.

        pointa : VectorLikeFloat, optional
            The relative coordinates of the left point of the slider on the
            display port.

        pointb : VectorLikeFloat, optional
            The relative coordinates of the right point of the slider on the
            display port.

        color : ColorLike, optional
            Either a string, RGB list, or hex color string. Defaults
            to :attr:`pyvista.global_theme.font.color
            <pyvista.plotting.themes._Font.color>`.

        interaction_event : InteractionEventType, optional
            The VTK interaction event to use for triggering the
            callback. Accepts either the strings ``'start'``, ``'end'``,
            ``'always'`` or a :vtk:`vtkCommand.EventIds`.

            .. versionchanged:: 0.38.0
               Changed from ``event_type`` to ``interaction_event`` and now
               accepts either strings or :vtk:`vtkCommand.EventIds`.

        style : str, optional
            The name of the slider style, either ``'classic'`` or
            ``'modern'``. The styles are configured in
            ``pyvista.global_theme.slider_styles``. Defaults to ``None``.


        Returns
        -------
        :vtk:`vtkSliderWidget`
            The VTK slider widget configured to display text.

        """
        if not isinstance(data, list):
            msg = (  # type: ignore[unreachable]
                f'The `data` parameter must be a list but {type(data).__name__} was passed instead'
            )
            raise TypeError(msg)
        n_states = len(data)
        if n_states == 0:
            msg = 'The input list of values is empty'
            raise ValueError(msg)
        delta = (n_states - 1) / float(n_states)
        # avoid division by zero in case there is only one element
        delta = 1 if delta == 0 else delta

        def _the_callback(slider_value: float) -> None:
            if isinstance(slider_value, float):
                idx = int(slider_value / delta)
                # handle limit index
                if idx == n_states:
                    idx = n_states - 1
                self._invoke_widget_callback(callback, data[idx])

        slider_widget = self.add_slider_widget(
            callback=_the_callback,
            rng=[0, n_states - 1],
            value=value,
            pointa=pointa,
            pointb=pointb,
            color=color,
            interaction_event=interaction_event,
            style=style,
        )
        slider_rep = cast('_vtk.vtkSliderRepresentation2D', slider_widget.GetRepresentation())
        slider_rep.ShowSliderLabelOff()

        def title_callback(widget: _vtk.vtkSliderWidget, _event: str | None) -> None:  # noqa: ARG001
            idx = int(slider_rep.GetValue() / delta)
            # handle limit index
            if idx == n_states:
                idx = n_states - 1
            slider_rep.SetTitleText(data[idx])

        slider_widget.AddObserver(_parse_interaction_event(interaction_event), title_callback)
        title_callback(slider_widget, None)
        return slider_widget

    def add_slider_widget(
        self,
        callback: Callable[..., object] | None,
        rng: VectorLikeFloat,
        *,
        value: float | None = None,
        title: str | None = None,
        pointa: VectorLikeFloat = (0.4, 0.9),
        pointb: VectorLikeFloat = (0.9, 0.9),
        color: ColorLike | None = None,
        pass_widget: bool = False,
        interaction_event: InteractionEventType = 'end',
        style: _SliderStyleOptions | None = None,
        title_height: float = 0.03,
        title_opacity: float = 1.0,
        title_color: ColorLike | None = None,
        fmt: str | None = None,
        slider_width: float | None = None,
        tube_width: float | None = None,
    ) -> _vtk.vtkSliderWidget:
        """Add a slider bar widget.

        This is useless without a callback function. You can pass a
        callable function that takes a single argument, the value of
        this slider widget, and performs a task with that value.

        Parameters
        ----------
        callback : callable
            Called every time the slider is updated. This should take a single
            parameter: the float value of the slider. If ``pass_widget=True``,
            callable should take two parameters: the float value of the slider
            and the widget itself.

        rng : VectorLikeFloat
            Length two tuple of the minimum and maximum ranges of the
            slider.

        value : float, optional
            The starting value of the slider.

        title : str, optional
            The string label of the slider widget.

        pointa : VectorLikeFloat, optional
            The relative coordinates of the left point of the slider
            on the display port.

        pointb : VectorLikeFloat, optional
            The relative coordinates of the right point of the slider
            on the display port.

        color : ColorLike, optional
            Either a string, RGB list, or hex color string. Defaults
            to :attr:`pyvista.global_theme.font.color
            <pyvista.plotting.themes._Font.color>`.

        pass_widget : bool, optional
            If ``True``, the widget will be passed as the last
            argument of the callback.

        interaction_event : InteractionEventType, optional
            The VTK interaction event to use for triggering the
            callback. Accepts either the strings ``'start'``, ``'end'``,
            ``'always'`` or a :vtk:`vtkCommand.EventIds`.

            .. versionchanged:: 0.38.0
               Changed from ``event_type`` to ``interaction_event`` and now accepts
               either strings or :vtk:`vtkCommand.EventIds`.

        style : str, optional
            The name of the slider style, either ``'classic'`` or
            ``'modern'``. The styles are configured in
            ``pyvista.global_theme.slider_styles``. Defaults to ``None``.

        title_height : float, optional
            Relative height of the title as compared to the length of
            the slider.

        title_opacity : float, optional
            Opacity of title. Defaults to 1.0.

        title_color : ColorLike, optional
            Either a string, RGB sequence, or hex color string. Defaults
            to the value given in ``color``.

        fmt : str, optional
            String formatter used to format numerical data. Defaults
            to ``None``.

        slider_width : float, optional
            Normalized width of the slider. Defaults to the theme's slider width.

        tube_width : float, optional
            Normalized width of the tube. Defaults to the theme's tube width.

        Returns
        -------
        :vtk:`vtkSliderWidget`
            Slider widget.

        Examples
        --------
        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> def create_mesh(value):
        ...     res = int(value)
        ...     sphere = pv.Sphere(phi_resolution=res, theta_resolution=res)
        ...     pl.add_mesh(sphere, name='sphere', show_edges=True)
        >>> slider = pl.add_slider_widget(
        ...     create_mesh,
        ...     [5, 100],
        ...     title='Resolution',
        ...     title_opacity=0.5,
        ...     title_color='red',
        ...     fmt='%0.9f',
        ...     title_height=0.08,
        ... )
        >>> pl.show()

        """
        iren = self._plotter._get_iren_not_none(_CLOSED_PLOTTER_MSG)

        rng_ = _float_list(rng)
        slider_value = ((rng_[1] - rng_[0]) / 2) + rng_[0] if value is None else float(value)

        slider_color = Color(color, default_color=pv.global_theme.font.color)
        slider_title_color = Color(title_color, default_color=slider_color)

        if fmt is None:
            fmt = pv.global_theme.font.fmt

        def normalize(
            point: VectorLikeFloat, viewport: tuple[float, float, float, float]
        ) -> tuple[float, float]:
            point_ = _float_list(point)
            return (
                point_[0] * (viewport[2] - viewport[0]),
                point_[1] * (viewport[3] - viewport[1]),
            )

        pointa_ = normalize(pointa, self._plotter.renderer.GetViewport())
        pointb_ = normalize(pointb, self._plotter.renderer.GetViewport())

        slider_rep = _vtk.vtkSliderRepresentation2D()
        slider_rep.SetPickable(False)
        slider_rep.SetMinimumValue(rng_[0])
        slider_rep.SetMaximumValue(rng_[1])
        slider_rep.SetValue(slider_value)
        slider_rep.SetTitleText(title)  # type: ignore[arg-type, ty:invalid-argument-type] # VTK accepts a null title
        slider_rep.GetTitleProperty().SetColor(slider_color.float_rgb)
        slider_rep.GetSliderProperty().SetColor(slider_color.float_rgb)
        slider_rep.GetCapProperty().SetColor(slider_color.float_rgb)
        slider_rep.GetLabelProperty().SetColor(slider_color.float_rgb)
        slider_rep.GetTubeProperty().SetColor(slider_color.float_rgb)
        slider_rep.GetPoint1Coordinate().SetCoordinateSystemToNormalizedDisplay()
        slider_rep.GetPoint1Coordinate().SetValue(pointa_[0], pointa_[1])
        slider_rep.GetPoint2Coordinate().SetCoordinateSystemToNormalizedDisplay()
        slider_rep.GetPoint2Coordinate().SetValue(pointb_[0], pointb_[1])
        slider_rep.SetSliderLength(0.05)
        slider_rep.SetSliderWidth(0.05)
        slider_rep.SetEndCapLength(0.01)

        if style is not None:
            if not isinstance(style, str):
                msg = f'Expected type for ``style`` is str but {type(style).__name__} was given.'  # type: ignore[unreachable]
                raise TypeError(msg)
            slider_style = getattr(pv.global_theme.slider_styles, style)
            slider_rep.SetSliderLength(slider_style.slider_length)
            slider_rep.SetSliderWidth(slider_style.slider_width)
            slider_rep.GetSliderProperty().SetColor(slider_style.slider_color.float_rgb)
            slider_rep.SetTubeWidth(slider_style.tube_width)
            slider_rep.GetTubeProperty().SetColor(slider_style.tube_color.float_rgb)
            slider_rep.GetCapProperty().SetOpacity(slider_style.cap_opacity)
            slider_rep.SetEndCapLength(slider_style.cap_length)
            slider_rep.SetEndCapWidth(slider_style.cap_width)

        if slider_width is not None:
            slider_rep.SetSliderWidth(slider_width)
        if tube_width is not None:
            slider_rep.SetTubeWidth(tube_width)

        def _the_callback(widget: _vtk.vtkSliderWidget, _event: str | None) -> None:
            current = slider_rep.GetValue()
            if pass_widget:
                self._invoke_widget_callback(callback, current, widget)
            else:
                self._invoke_widget_callback(callback, current)

        self._clear_retired_widgets()
        slider_widget = _vtk.vtkSliderWidget()
        slider_widget.SetInteractor(iren.interactor)
        slider_widget.SetCurrentRenderer(self._plotter.renderer)
        slider_widget.SetRepresentation(slider_rep)
        slider_rep.SetTitleHeight(title_height)
        slider_rep.GetTitleProperty().SetOpacity(title_opacity)
        slider_rep.GetTitleProperty().SetColor(slider_title_color.float_rgb)
        if fmt is not None:
            slider_rep.SetLabelFormat(fmt)
        slider_widget.On()
        slider_widget.AddObserver(_parse_interaction_event(interaction_event), _the_callback)
        _the_callback(slider_widget, None)

        self.slider_widgets.append(slider_widget)
        return slider_widget

    def clear_slider_widgets(self) -> None:
        """Remove all of the slider widgets.

        Examples
        --------
        Add a slider that controls a mesh's opacity, then clear it.

        >>> import pyvista as pv
        >>> pl = pv.Plotter(off_screen=True)
        >>> actor = pl.add_mesh(pv.Sphere())
        >>> def set_opacity(value):
        ...     actor.prop.opacity = value
        >>> _ = pl.add_slider_widget(set_opacity, [0, 1], title='Opacity')
        >>> len(pl.widgets.slider_widgets)
        1
        >>> pl.clear_slider_widgets()
        >>> len(pl.widgets.slider_widgets)
        0
        >>> pl.close()

        """
        for slider_widget in self.slider_widgets:
            slider_widget.Off()
        self._retire_widgets(self.slider_widgets)
        self.slider_widgets.clear()

    def add_mesh_threshold(
        self,
        /,
        mesh: DataSet | _vtk.vtkAlgorithm,
        *,
        scalars: str | None = None,
        invert: bool = False,
        widget_color: ColorLike | None = None,
        preference: PointLiteral | CellLiteral = 'cell',
        title: str | None = None,
        pointa: VectorLikeFloat = (0.4, 0.9),
        pointb: VectorLikeFloat = (0.9, 0.9),
        continuous: bool = False,
        all_scalars: bool = False,
        method: Literal['upper', 'lower'] = 'upper',
        **kwargs: Any,
    ) -> Actor:
        """Apply a threshold on a mesh with a slider.

        Add a mesh to the scene with a slider widget that is used to
        threshold the mesh interactively.

        The threshold mesh is saved to the ``.threshold_meshes`` attribute on
        the plotter.

        Parameters
        ----------
        mesh : DataSet or :vtk:`vtkAlgorithm`
            The input dataset to add to the scene and threshold or algorithm
            that produces said mesh.

        scalars : str, optional
            The string name of the scalars on the mesh to threshold and display.

        invert : bool, default: False
            Invert the threshold results. That is, cells that would have been
            in the output with this option off are excluded, while cells that
            would have been excluded from the output are included.

        widget_color : ColorLike, optional
            Color of the widget. Either a string, RGB sequence, or
            hex color string. For example:

            * ``color='white'``
            * ``color='w'``
            * ``color=[1.0, 1.0, 1.0]``
            * ``color='#FFFFFF'``

        preference : str, default: 'cell'
            When ``mesh.n_points == mesh.n_cells`` and setting
            scalars, this parameter sets how the scalars will be
            mapped to the mesh. Default ``'cell'``, causes the
            scalars to be associated with the mesh cells. Can be
            either ``'point'`` or ``'cell'``.

        title : str, optional
            The string label of the slider widget.

        pointa : VectorLikeFloat, default: (0.4, 0.9)
            The relative coordinates of the left point of the slider
            on the display port.

        pointb : VectorLikeFloat, default: (0.9, 0.9)
            The relative coordinates of the right point of the slider
            on the display port.

        continuous : bool, default: False
            If this is enabled (default is ``False``), use the continuous
            interval ``[minimum cell scalar, maximum cell scalar]``
            to intersect the threshold bound, rather than the set of
            discrete scalar values from the vertices.

        all_scalars : bool, default: False
            If using scalars from point data, all
            points in a cell must satisfy the threshold when this
            value is ``True``. When ``False``, any point of the cell
            with a scalar value satisfying the threshold criterion
            will extract the cell. Has no effect when using cell data.

        method : str, default: 'upper'
            Set the threshold method for single-values, defining which
            threshold bounds to use. If the ``value`` is a range, this
            parameter will be ignored, extracting data between the two
            values. For single values, ``'lower'`` will extract data
            lower than the  ``value``. ``'upper'`` will extract data
            larger than the ``value``.

        **kwargs : dict, optional
            All additional keyword arguments are passed to ``add_mesh`` to
            control how the mesh is displayed.

        Returns
        -------
        pyvista.Actor
            Actor of the mesh.

        Examples
        --------
        Shows an interactive slider controlling the range of the threshold.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> pl = pv.Plotter()
        >>> mesh = examples.load_random_hills()
        >>> _ = pl.add_mesh(mesh.outline())
        >>> _ = pl.add_mesh_threshold(mesh)
        >>> pl.show()

        """
        mesh, algo = algorithm_to_mesh_handler(mesh)

        if isinstance(mesh, pv.PointSet):
            # vtkThreshold is CELL-wise and PointSets have no cells
            algo = pointset_to_polydata_algorithm(algo or mesh)
            mesh, algo = algorithm_to_mesh_handler(algo)

        # The handler is declared to return a dataset, but an algorithm may output a composite
        if isinstance(cast('DataSet | MultiBlock', mesh), pv.MultiBlock):
            msg = 'MultiBlock datasets are not supported for threshold widget.'
            raise TypeError(msg)
        name = kwargs.get('name', mesh.memory_address)
        if scalars is None:
            field, scalars = mesh.active_scalars_info
        if scalars is None:
            msg = 'No arrays present to threshold.'
            raise ValueError(msg)
        arr = get_array(mesh, scalars, preference=preference)
        if arr is None:
            msg = 'No arrays present to threshold.'
            raise ValueError(msg)
        field = get_array_association(mesh, scalars, preference=preference)

        rng = mesh.get_data_range(scalars)
        kwargs.setdefault('clim', kwargs.pop('rng', rng))
        if title is None:
            title = scalars
        mesh.set_active_scalars(scalars)

        self._plotter.add_mesh(
            outline_algorithm(algo or mesh), name=f'{name}-outline', opacity=0.0
        )

        alg = _vtk.vtkThreshold()
        set_algorithm_input(alg, algo or mesh)
        alg.SetInputArrayToProcess(
            0,
            0,
            0,
            field.value,
            scalars,
        )  # args: (idx, port, connection, field, name)
        alg.SetUseContinuousCellRange(continuous)
        alg.SetAllScalars(all_scalars)

        threshold_mesh = pv.wrap(alg.GetOutput())
        self.threshold_meshes.append(threshold_mesh)

        def callback(value: float) -> None:
            _set_threshold_limit(alg, value=value, method=method, invert=invert)
            alg.Update()
            threshold_mesh.shallow_copy(alg.GetOutput())

        self.add_slider_widget(
            callback=callback,
            rng=rng,
            title=title,
            color=widget_color,
            pointa=pointa,
            pointb=pointb,
        )

        kwargs.setdefault('reset_camera', False)
        return self._plotter.add_mesh(alg, scalars=scalars, **kwargs)

    def add_mesh_isovalue(
        self,
        /,
        mesh: DataSet | _vtk.vtkAlgorithm,
        *,
        scalars: str | None = None,
        compute_normals: bool = False,
        compute_gradients: bool = False,
        compute_scalars: bool = True,
        preference: PointLiteral | CellLiteral = 'point',
        title: str | None = None,
        pointa: VectorLikeFloat = (0.4, 0.9),
        pointb: VectorLikeFloat = (0.9, 0.9),
        widget_color: ColorLike | None = None,
        **kwargs: Any,
    ) -> Actor:
        """Create a contour of a mesh with a slider.

        Add a mesh to the scene with a slider widget that is used to
        contour at an isovalue of the *point* data on the mesh
        interactively.

        The isovalue mesh is saved to the ``.isovalue_meshes``
        attribute on the plotter.

        .. warning::
            This will not work with :class:`pyvista.PointSet` as
            creating an isovalue is a dimension reducing operation
            on the geometry and point clouds are zero dimensional.
            This will similarly fail for point clouds in
            :class:`pyvista.PolyData`.

        Parameters
        ----------
        mesh : DataSet or :vtk:`vtkAlgorithm`
            The input dataset to add to the scene and contour or algorithm
            that produces said mesh.

        scalars : str, optional
            The string name of the scalars on the mesh to contour and display.

        compute_normals : bool, optional
            Enable or disable the computation of normals. If the
            output data will be processed by filters that modify
            topology or geometry, it may be wise to disable computing
            normals.

        compute_gradients : bool, optional
            Enable or disable the computation of gradients. If the
            output data will be processed by filters that modify
            topology or geometry, it may be wise to disable computing
            gradients.

        compute_scalars : bool, optional
            Enable or disable the computation of scalars.

        preference : str, optional
            When ``mesh.n_points == mesh.n_cells`` and setting
            scalars, this parameter sets how the scalars will be
            mapped to the mesh. Default ``'point'``, causes the
            scalars will be associated with the mesh points. Can be
            either ``'point'`` or ``'cell'``.

        title : str, optional
            The string label of the slider widget.

        pointa : VectorLikeFloat, optional
            The relative coordinates of the left point of the slider
            on the display port.

        pointb : VectorLikeFloat
            The relative coordinates of the right point of the slider
            on the display port.

        widget_color : ColorLike, optional
            Color of the widget. Either a string, RGB sequence, or
            hex color string. For example:

            * ``color='white'``
            * ``color='w'``
            * ``color=[1.0, 1.0, 1.0]``
            * ``color='#FFFFFF'``

        **kwargs : dict, optional
            All additional keyword arguments are passed to
            :func:`pyvista.Plotter.add_mesh` to control how the mesh is
            displayed.

        Returns
        -------
        pyvista.Actor
            Actor of the mesh.

        Examples
        --------
        Shows an interactive slider controlling the altitude of the contours.

        >>> import pyvista as pv
        >>> from pyvista import examples
        >>> pl = pv.Plotter()
        >>> mesh = examples.load_random_hills()
        >>> _ = pl.add_mesh(mesh, opacity=0.4)
        >>> _ = pl.add_mesh_isovalue(mesh)
        >>> pl.show()

        """
        mesh, algo = algorithm_to_mesh_handler(mesh)
        if isinstance(mesh, pv.PointSet):
            msg = 'PointSets are 0-dimensional and thus cannot produce contours.'
            raise TypeError(msg)
        # The handler is declared to return a dataset, but an algorithm may output a composite
        if isinstance(cast('DataSet | MultiBlock', mesh), pv.MultiBlock):
            msg = 'MultiBlock datasets are not supported for this widget.'
            raise TypeError(msg)
        name = kwargs.get('name', mesh.memory_address)
        # set the array to contour on
        if mesh.n_arrays < 1:
            msg = 'Input dataset for the contour filter must have data arrays.'
            raise ValueError(msg)
        if scalars is None:
            field, scalars = mesh.active_scalars_info
        else:
            field = get_array_association(mesh, scalars, preference=preference)
        if scalars is None:
            msg = 'No active scalars to contour. Set `scalars` explicitly.'
            raise ValueError(msg)
        # NOTE: only point data is allowed? well cells works but seems buggy?
        if field != pv.FieldAssociation.POINT:
            msg = (
                f'Contour filter only works on Point data. Array ({scalars}) is in the Cell data.'
            )
            raise TypeError(msg)

        rng = mesh.get_data_range(scalars)
        kwargs.setdefault('clim', kwargs.pop('rng', rng))
        if title is None:
            title = scalars
        mesh.set_active_scalars(scalars)

        alg = _vtk.vtkContourFilter()
        set_algorithm_input(alg, algo or mesh)
        alg.SetComputeNormals(compute_normals)
        alg.SetComputeGradients(compute_gradients)
        alg.SetComputeScalars(compute_scalars)
        alg.SetInputArrayToProcess(0, 0, 0, field.value, scalars)
        alg.SetNumberOfContours(1)  # Only one contour level

        self._plotter.add_mesh(
            outline_algorithm(algo or mesh), name=f'{name}-outline', opacity=0.0
        )

        isovalue_mesh = pv.wrap(alg.GetOutput())
        self.isovalue_meshes.append(isovalue_mesh)

        def callback(value: float) -> None:
            alg.SetValue(0, value)
            alg.Update()
            isovalue_mesh.shallow_copy(alg.GetOutput())

        self.add_slider_widget(
            callback=callback,
            rng=rng,
            title=title,
            color=widget_color,
            pointa=pointa,
            pointb=pointb,
        )

        kwargs.setdefault('reset_camera', False)
        return self._plotter.add_mesh(alg, scalars=scalars, **kwargs)

    def add_spline_widget(
        self,
        callback: Callable[..., object] | None,
        *,
        bounds: VectorLikeFloat | None = None,
        factor: float = 1.25,
        n_handles: int = 5,
        resolution: int = 25,
        color: ColorLike | None = 'yellow',
        show_ribbon: bool = False,
        ribbon_color: ColorLike | None = 'pink',
        ribbon_opacity: float = 0.5,
        pass_widget: bool = False,
        closed: bool = False,
        initial_points: MatrixLikeFloat | None = None,
        interaction_event: InteractionEventType = 'end',
    ) -> _vtk.vtkSplineWidget:
        """Create and add a spline widget to the scene.

        Use the bounds argument to place this widget. Several "handles" are
        used to control a parametric function for building this spline. Click
        directly on the line to translate the widget.

        Parameters
        ----------
        callback : callable
            The method called every time the spline is updated. This passes a
            :class:`pyvista.PolyData` object to the callback function of the
            generated spline.

        bounds : VectorLikeFloat, optional
            Length 6 sequence of the bounding box where the widget is placed.

        factor : float, optional
            An inflation factor to expand on the bounds when placing.

        n_handles : int, optional
            The number of interactive spheres to control the spline's
            parametric function.

        resolution : int, optional
            The number of points in the spline created between all the handles.

        color : ColorLike, optional
            Either a string, RGB sequence, or hex color string.

        show_ribbon : bool, optional
            If ``True``, the poly plane used for slicing will also be shown.

        ribbon_color : ColorLike, optional
            Color of the ribbon. Either a string, RGB sequence, or
            hex color string.

        ribbon_opacity : float, optional
            Opacity of ribbon. Defaults to 1.0 and must be between
            ``[0, 1]``.

        pass_widget : bool, optional
            If ``True``, the widget will be passed as the last argument of the
            callback.

        closed : bool, optional
            Make the spline a closed loop.

        initial_points : MatrixLikeFloat, optional
            The points to initialize the widget placement. Must have
            same number of elements as ``n_handles``. If the first and
            last point are the same, this will be a closed loop
            spline.

        interaction_event : InteractionEventType, optional
            The VTK interaction event to use for triggering the
            callback. Accepts either the strings ``'start'``, ``'end'``,
            ``'always'`` or a :vtk:`vtkCommand.EventIds`.

        Returns
        -------
        :vtk:`vtkSplineWidget`
            The newly created spline widget.

        See Also
        --------
        :ref:`spline_widget_example`

        Notes
        -----
        This widget has trouble displaying certain colors. Use only simple
        colors (white, black, yellow).

        """
        if initial_points is not None and len(initial_points) != n_handles:
            msg = '`initial_points` must be length `n_handles`.'
            raise ValueError(msg)

        spline_color = Color(color, default_color=pv.global_theme.color)

        widget_bounds = _float_list(self._plotter.bounds if bounds is None else bounds)

        ribbon = pv.PolyData()

        def _the_callback(widget: _vtk.vtkSplineWidget, _event: str | None) -> None:
            para_source = _vtk.vtkParametricFunctionSource()
            para_source.SetParametricFunction(widget.GetParametricSpline())
            _update_alg(para_source)
            polyline = pv.wrap(para_source.GetOutput())
            ribbon.shallow_copy(polyline.ribbon(normal=(0, 0, 1), angle=90.0))
            if pass_widget:
                self._invoke_widget_callback(callback, polyline, widget)
            else:
                self._invoke_widget_callback(callback, polyline)

        self._clear_retired_widgets()
        spline_widget = _vtk.vtkSplineWidget()
        spline_widget.GetLineProperty().SetColor(spline_color.float_rgb)
        spline_widget.SetNumberOfHandles(n_handles)
        spline_widget.SetInteractor(
            self._plotter._get_iren_not_none(_CLOSED_PLOTTER_MSG).interactor
        )
        spline_widget.SetCurrentRenderer(self._plotter.renderer)
        spline_widget.SetPlaceFactor(factor)
        spline_widget.PlaceWidget(widget_bounds)
        spline_widget.SetResolution(resolution)
        if initial_points is not None:
            spline_widget.InitializeHandles(pv.vtk_points(initial_points))
        else:
            spline_widget.SetClosed(closed)
        spline_widget.Modified()
        spline_widget.On()
        spline_widget.AddObserver(
            _parse_interaction_event(interaction_event),
            _the_callback,
        )
        _the_callback(spline_widget, None)

        if show_ribbon:
            self._plotter.add_mesh(ribbon, color=ribbon_color, opacity=ribbon_opacity)

        self.spline_widgets.append(spline_widget)
        return spline_widget

    def clear_spline_widgets(self) -> None:
        """Remove all of the spline widgets."""
        for spline_widget in self.spline_widgets:
            spline_widget.Off()
        self._retire_widgets(self.spline_widgets)
        self.spline_widgets.clear()

    def add_mesh_slice_spline(
        self,
        /,
        mesh: DataSet | _vtk.vtkAlgorithm,
        *,
        generate_triangles: bool = False,
        factor: float = 1.25,
        n_handles: int = 5,
        resolution: int = 25,
        widget_color: ColorLike | None = None,
        show_ribbon: bool = False,
        ribbon_color: ColorLike | None = 'pink',
        ribbon_opacity: float = 0.5,
        initial_points: MatrixLikeFloat | None = None,
        closed: bool = False,
        interaction_event: InteractionEventType = 'end',
        **kwargs: Any,
    ) -> Actor:
        """Slice a mesh with a spline widget.

        Add a mesh to the scene with a spline widget that is used to slice
        the mesh interactively.

        The sliced mesh is saved to the ``.spline_sliced_meshes`` attribute on
        the plotter.

        Parameters
        ----------
        mesh : DataSet or :vtk:`vtkAlgorithm`
            The input dataset to add to the scene and slice along the spline
            or algorithm that produces said mesh.

        generate_triangles : bool, optional
            If this is enabled (``False`` by default), the output will be
            triangles otherwise, the output will be the intersection polygons.

        factor : float, optional
            An inflation factor to expand on the bounds when placing.

        n_handles : int, optional
            The number of interactive spheres to control the spline's
            parametric function.

        resolution : int, optional
            The number of points to generate on the spline.

        widget_color : ColorLike, optional
            Color of the widget. Either a string, RGB sequence, or
            hex color string. For example:

            * ``color='white'``
            * ``color='w'``
            * ``color=[1.0, 1.0, 1.0]``
            * ``color='#FFFFFF'``

        show_ribbon : bool, optional
            If ``True``, the poly plane used for slicing will also be shown.

        ribbon_color : ColorLike, optional
            Color of the ribbon. Either a string, RGB sequence, or
            hex color string.

        ribbon_opacity : float, optional
            Opacity of ribbon. Defaults to 1.0 and must be between
            ``[0, 1]``.

        initial_points : MatrixLikeFloat, optional
            The points to initialize the widget placement. Must have same
            number of elements as ``n_handles``. If the first and last point
            are the same, this will be a closed loop spline.

        closed : bool, optional
            Make the spline a closed loop.

        interaction_event : InteractionEventType, optional
            The VTK interaction event to use for triggering the
            callback. Accepts either the strings ``'start'``, ``'end'``,
            ``'always'`` or a :vtk:`vtkCommand.EventIds`.

        **kwargs : dict, optional
            All additional keyword arguments are passed to
            :func:`pyvista.Plotter.add_mesh` to control how the mesh is
            displayed.

        Returns
        -------
        pyvista.Actor
            Actor of the mesh.

        """
        mesh, algo = algorithm_to_mesh_handler(mesh)
        name = kwargs.get('name')
        if name is None:
            name = mesh.memory_address
        rng = mesh.get_data_range(kwargs.get('scalars'))
        kwargs.setdefault('clim', kwargs.pop('rng', rng))
        mesh.set_active_scalars(kwargs.get('scalars', mesh.active_scalars_name))

        self._plotter.add_mesh(
            outline_algorithm(algo or mesh), name=f'{name}-outline', opacity=0.0
        )

        alg = _vtk.vtkCutter()  # Construct the cutter object
        # Use the grid as the data we desire to cut
        set_algorithm_input(alg, algo or mesh)
        if not generate_triangles:
            alg.GenerateTrianglesOff()

        spline_sliced_mesh = pv.wrap(alg.GetOutput())
        self.spline_sliced_meshes.append(spline_sliced_mesh)

        def callback(spline: PolyData) -> None:
            polyline = cast('_vtk.vtkPolyLine', spline.GetCell(0))
            # create the plane for clipping
            polyplane = _vtk.vtkPolyPlane()
            polyplane.SetPolyLine(polyline)
            alg.SetCutFunction(polyplane)  # the cutter to use the poly planes
            alg.Update()  # Perform the Cut
            spline_sliced_mesh.shallow_copy(alg.GetOutput())

        self.add_spline_widget(
            callback=callback,
            bounds=mesh.bounds,
            factor=factor,
            color=widget_color,
            n_handles=n_handles,
            resolution=resolution,
            show_ribbon=show_ribbon,
            ribbon_color=ribbon_color,
            ribbon_opacity=ribbon_opacity,
            initial_points=initial_points,
            closed=closed,
            interaction_event=_parse_interaction_event(interaction_event),
        )

        return self._plotter.add_mesh(alg, **kwargs)

    def add_measurement_widget(
        self,
        callback: Callable[[tuple[float, float, float], tuple[float, float, float], float], object]
        | None = None,
        color: ColorLike | None = None,
    ) -> _vtk.vtkDistanceWidget:
        """Interactively measure distance with a distance widget.

        Creates an overlay documenting the selected line and total
        distance between two mouse left-click interactions.

        The measurement overlay stays on the rendering until the
        widget is deleted. Only one measurement can be added by each
        widget instance.

        Parameters
        ----------
        callback : Callable[[VectorLikeFloat, VectorLikeFloat, float], object], optional
            The method called every time the widget calculates a
            distance measurement. This callback receives the start
            point and end point as Cartesian coordinate tuples
            and the calculated distance between the two points.

        color : ColorLike, optional
            The color of the measurement widget.

        Returns
        -------
        :vtk:`vtkDistanceWidget`
            The newly created distance widget.

        """
        iren = self._plotter._get_iren_not_none(_CLOSED_PLOTTER_MSG)

        measure_color = Color(color, default_color=pv.global_theme.font.color.float_rgb)

        compute = lambda a, b: np.sqrt(np.sum((np.array(b) - np.array(a)) ** 2))

        handle = _vtk.vtkPointHandleRepresentation3D()
        representation = _vtk.vtkDistanceRepresentation3D()
        representation.SetHandleRepresentation(handle)
        self._clear_retired_widgets()
        widget = _vtk.vtkDistanceWidget()
        widget.SetInteractor(iren.interactor)
        widget.SetRepresentation(representation)

        handle.GetProperty().SetColor(*measure_color.float_rgb)
        representation.GetLabelProperty().SetColor(*measure_color.float_rgb)
        representation.GetLineProperty().SetColor(*measure_color.float_rgb)

        iren.picker = PickerType.POINT

        def place_point(*_: Any) -> None:
            p1 = [0.0, 0.0, 0.0]
            p2 = [0.0, 0.0, 0.0]
            representation.GetPoint1DisplayPosition(p1)
            representation.GetPoint2DisplayPosition(p2)
            if iren.picker.Pick(p1, self._plotter.renderer):
                pos1 = list(iren.picker.GetPickPosition())
                representation.GetPoint1Representation().SetWorldPosition(pos1)
            if iren.picker.Pick(p2, self._plotter.renderer):
                pos2 = list(iren.picker.GetPickPosition())
                representation.GetPoint2Representation().SetWorldPosition(pos2)
            representation.BuildRepresentation()

            a = representation.GetPoint1Representation().GetWorldPosition()
            b = representation.GetPoint2Representation().GetWorldPosition()
            if callable(callback):
                self._invoke_widget_callback(callback, a, b, compute(a, b))

        widget.AddObserver(_vtk.vtkCommand.EndInteractionEvent, place_point)

        widget.On()
        self.distance_widgets.append(widget)
        return widget

    def clear_measure_widgets(self) -> None:
        """Remove all of the measurement widgets."""
        window = self._plotter.render_window
        for distance_widget in self.distance_widgets:
            # The two handle widgets manage the hand cursor independently of their parent.
            if (
                window is not None
                and window.GetCurrentCursor() == _VTK_CURSOR_HAND
                and distance_widget.GetEnabled()
            ):
                rep = distance_widget.GetDistanceRepresentation()
                if rep is not None:
                    handles: tuple[Any, ...] = (
                        rep.GetPoint1Representation(),
                        rep.GetPoint2Representation(),
                    )
                    if any(
                        handle is not None and handle.GetInteractionState() != handle.Outside
                        for handle in handles
                    ):
                        window.SetCurrentCursor(_VTK_CURSOR_DEFAULT)
            distance_widget.Off()
        self._retire_widgets(self.distance_widgets)
        self.distance_widgets.clear()

    # fmt: off
    # ruff: disable[E501]
    @overload
    def add_sphere_widget(self: Any, callback: Callable[..., object] | None, *, center: Sequence[float] | _VectorSequence = ..., radius: float = ..., theta_resolution: int = ..., phi_resolution: int = ..., color: ColorLike | Sequence[ColorLike] | None = ..., style: _SphereStyleOptions = ..., selected_color: ColorLike = ..., indices: Sequence[int] | None = ..., pass_widget: bool = ..., test_callback: bool = ..., interaction_event: InteractionEventType = ...) -> _vtk.vtkSphereWidget: ...
    @overload
    def add_sphere_widget(self: Any, callback: Callable[..., object] | None, *, center: VectorLikeFloat | MatrixLikeFloat = ..., radius: float = ..., theta_resolution: int = ..., phi_resolution: int = ..., color: ColorLike | Sequence[ColorLike] | None = ..., style: _SphereStyleOptions = ..., selected_color: ColorLike = ..., indices: Sequence[int] | None = ..., pass_widget: bool = ..., test_callback: bool = ..., interaction_event: InteractionEventType = ...) -> _vtk.vtkSphereWidget | list[_vtk.vtkSphereWidget]: ...
    # ruff: enable[E501]
    # fmt: on
    def add_sphere_widget(
        self,
        callback: Callable[..., object] | None,
        *,
        center: VectorLikeFloat | MatrixLikeFloat = (0, 0, 0),
        radius: float = 0.5,
        theta_resolution: int = 30,
        phi_resolution: int = 30,
        color: ColorLike | Sequence[ColorLike] | None = None,
        style: _SphereStyleOptions = 'surface',
        selected_color: ColorLike = 'pink',
        indices: Sequence[int] | None = None,
        pass_widget: bool = False,
        test_callback: bool = True,
        interaction_event: InteractionEventType = 'end',
    ) -> _vtk.vtkSphereWidget | list[_vtk.vtkSphereWidget]:
        """Add one or many sphere widgets to a scene.

        Use a sphere widget to control a vertex location.

        Parameters
        ----------
        callback : callable
            The function to call back when the widget is modified. It takes a
            single argument: the center of the sphere as an XYZ coordinate (a
            3-length sequence), unless ``pass_widget=True``, in which case the
            callback must accept the widget object as the second parameter. If
            multiple centers are passed in the ``center`` parameter, the
            callback must also accept an index of that widget.

        center : VectorLikeFloat | MatrixLikeFloat, optional
            The Cartesian coordinate of the sphere's center when placing it in
            the scene. If more than one location is passed, then that many
            widgets will be added and the callback will also be passed the
            integer index of that widget.

        radius : float, optional
            The radius of the sphere.

        theta_resolution : int, optional
            Set the number of points in the longitude direction.

        phi_resolution : int, optional
            Set the number of points in the latitude direction.

        color : ColorLike, optional
            The color of the sphere's surface. If multiple centers
            are passed, then this must be a list of colors. Each
            color is either a string, rgb list, or hex color string.
            For example:

            * ``color='white'``
            * ``color='w'``
            * ``color=[1.0, 1.0, 1.0]``
            * ``color='#FFFFFF'``

        style : 'surface' | 'wireframe', optional
            Representation style of the sphere.

        selected_color : ColorLike, optional
            Color of the widget when selected during interaction.

        indices : sequence[int], optional
            Indices to assign the sphere widgets.

        pass_widget : bool, optional
            If ``True``, the widget will be passed as the last
            argument of the callback.

        test_callback : bool, optional
            If ``True``, run the callback function after the widget is
            created.

        interaction_event : InteractionEventType, optional
            The VTK interaction event to use for triggering the
            callback. Accepts either the strings ``'start'``, ``'end'``,
            ``'always'`` or a :vtk:`vtkCommand.EventIds`.

        Returns
        -------
        :vtk:`vtkSphereWidget` | list[:vtk:`vtkSphereWidget`]
            The sphere widget, or the list of widgets when ``center`` holds more than
            one point.

        """
        sphere_color = pv.global_theme.color.float_rgb if color is None else color
        _validation.check_contains(
            list(get_args(_SphereStyleOptions)), must_contain=style, name='style'
        )
        selected = Color(selected_color)

        centers = np.array(center)
        num = 1
        if centers.ndim > 1:
            num = len(centers)

        colors = _validate_color_sequence(sphere_color, num)

        def _the_callback(widget: _vtk.vtkSphereWidget, _event: str | None) -> None:
            point = widget.GetCenter()
            index = widget.WIDGET_INDEX  # type: ignore[attr-defined, ty:missing-attribute]
            if callable(callback):
                args: list[Any] = [point, index] if num > 1 else [point]
                if pass_widget:
                    args.append(widget)
                self._invoke_widget_callback(callback, *args)

        if indices is None:
            indices = list(range(num))

        iren = self._plotter._get_iren_not_none(_CLOSED_PLOTTER_MSG)
        self._clear_retired_widgets()
        new_widgets = []
        for i in range(num):
            loc = centers[i] if centers.ndim > 1 else centers
            sphere_widget = _vtk.vtkSphereWidget()
            sphere_widget.WIDGET_INDEX = indices[i]  # type: ignore[attr-defined, ty:missing-attribute] # Monkey patch the index
            if style == 'wireframe':
                sphere_widget.SetRepresentationToWireframe()
            else:
                sphere_widget.SetRepresentationToSurface()
            sphere_widget.GetSphereProperty().SetColor(colors[i].float_rgb)
            sphere_widget.GetSelectedSphereProperty().SetColor(selected.float_rgb)
            sphere_widget.SetInteractor(iren.interactor)
            sphere_widget.SetCurrentRenderer(self._plotter.renderer)
            sphere_widget.SetRadius(radius)
            sphere_widget.SetCenter(*_float_list(loc))
            sphere_widget.SetThetaResolution(theta_resolution)
            sphere_widget.SetPhiResolution(phi_resolution)
            sphere_widget.Modified()
            sphere_widget.On()
            sphere_widget.AddObserver(
                _parse_interaction_event(interaction_event),
                _the_callback,
            )
            new_widgets.append(sphere_widget)
            self.sphere_widgets.append(sphere_widget)

        if test_callback is True:
            # Test call back in the last
            _the_callback(sphere_widget, None)
        if num > 1:
            return new_widgets

        return sphere_widget

    def clear_sphere_widgets(self) -> None:
        """Remove all of the sphere widgets."""
        for sphere_widget in self.sphere_widgets:
            sphere_widget.Off()
        self._retire_widgets(self.sphere_widgets)
        self.sphere_widgets.clear()

    def add_affine_transform_widget(
        self,
        actor: Actor,
        *,
        origin: VectorLikeFloat | None = None,
        start: bool = True,
        scale: float = 0.15,
        line_radius: float = 0.02,
        always_visible: bool = True,
        axes_colors: Sequence[ColorLike] | None = None,
        axes: MatrixLikeFloat | None = None,
        release_callback: Callable[[NDArray[np.float64]], None] | None = None,
        interact_callback: Callable[[NDArray[np.float64]], None] | None = None,
    ) -> AffineWidget3D:
        """Add a 3D affine transform widget.

        This widget allows interactive transformations including translation and
        rotation using the left mouse button.

        Parameters
        ----------
        actor : pyvista.Actor
            The actor to which the widget is attached to.
        origin : VectorLikeFloat, optional
            Origin of the widget. Default is the origin of the main actor.
        start : bool, default: True
            If True, start the widget immediately.
        scale : float, default: 0.15
            Scale factor for the widget relative to the length of the actor.
        line_radius : float, default: 0.02
            Relative radius of the lines composing the widget.
        always_visible : bool, default: True
            Make the widget always visible. Setting this to ``False`` will cause
            the widget geometry to be hidden by other actors in the plotter.
        axes_colors : tuple[ColorLike], optional
            Uses the theme by default. Configure the individual axis colors by
            modifying either the theme with ``pyvista.global_theme.axes.x_color =
            <COLOR>`` or setting this with a ``tuple`` as in ``('r', 'g', 'b')``.
        axes : MatrixLikeFloat, optional
            ``(3, 3)`` array defining the X, Y, and Z axes. The axes must be
            orthogonal and right-handed. By default this matches the default
            coordinate system.
        release_callback : callable, optional
            Call this method when releasing the left mouse button. It is passed
            the ``user_matrix`` of the actor.
        interact_callback : callable, optional
            Call this method when moving the mouse with the left mouse button
            pressed down and a valid movement actor selected. It is passed the
            ``user_matrix`` of the actor.

        Returns
        -------
        pyvista.plotting.widgets.AffineWidget3D
            The affine widget.

        Notes
        -----
        After interacting with the actor, the transform will be stored within
        :attr:`pyvista.Prop3D.user_matrix` but will not be applied to the
        dataset. Use this matrix in conjunction with
        :func:`pyvista.DataObjectFilters.transform` to transform the dataset.

        Examples
        --------
        Add the 3d affine widget.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(pv.Sphere())
        >>> widget = pl.add_affine_transform_widget(actor)
        >>> pl.show()

        Access the transform from the actor.

        >>> actor.user_matrix
        array([[1., 0., 0., 0.],
               [0., 1., 0., 0.],
               [0., 0., 1., 0.],
               [0., 0., 0., 1.]])

        """
        return AffineWidget3D(
            self._plotter,
            actor,
            origin=origin,
            start=start,
            scale=scale,
            line_radius=line_radius,
            always_visible=always_visible,
            axes_colors=axes_colors,
            axes=axes,
            release_callback=release_callback,
            interact_callback=interact_callback,
        )

    def add_checkbox_button_widget(
        self,
        callback: Callable[[bool], object] | None,
        *,
        value: bool = False,
        position: VectorLikeFloat = (10.0, 10.0),
        size: int = 50,
        border_size: int = 5,
        color_on: ColorLike = 'blue',
        color_off: ColorLike = 'grey',
        background_color: ColorLike = 'white',
    ) -> _vtk.vtkButtonWidget:
        """Add a checkbox button widget to the scene.

        This is useless without a callback function. You can pass a callable
        function that takes a single argument, the state of this button widget
        and performs a task with that value.

        Parameters
        ----------
        callback : callable
            The method called every time the button is clicked. This should take
            a single parameter: the ``bool`` value of the button.

        value : bool, default: False
            The default state of the button.

        position : VectorLikeFloat, default: (10.0, 10.0)
            The absolute coordinates of the bottom left point of the button.

        size : int, default: 50
            The size of the button in number of pixels.

        border_size : int, default: 5
            The size of the borders of the button in pixels.

        color_on : ColorLike, optional
            The color used when the button is checked. Default is ``'blue'``.

        color_off : ColorLike, optional
            The color used when the button is not checked. Default is ``'grey'``.

        background_color : ColorLike, optional
            The background color of the button. Default is ``'white'``.

        Returns
        -------
        :vtk:`vtkButtonWidget`
            The VTK button widget configured as a checkbox button.

        Examples
        --------
        The following example generates a static image of the widget.

        >>> import pyvista as pv
        >>> mesh = pv.Sphere()
        >>> pl = pv.Plotter()
        >>> actor = pl.add_mesh(mesh)
        >>> def toggle_vis(flag):
        ...     actor.SetVisibility(flag)
        >>> _ = pl.add_checkbox_button_widget(toggle_vis, value=True)
        >>> pl.show()

        """
        iren = self._plotter._get_iren_not_none(_CLOSED_PLOTTER_MSG)

        def create_button(
            color1: ColorLike,
            color2: ColorLike,
            color3: ColorLike,
            *,
            dims: tuple[int, int, int] = (size, size, 1),
        ) -> ImageData:
            rgb1 = np.array(Color(color1).int_rgb)
            rgb2 = np.array(Color(color2).int_rgb)
            rgb3 = np.array(Color(color3).int_rgb)

            n_points = dims[0] * dims[1]
            button = pv.ImageData(dimensions=dims)
            arr = np.array([rgb1] * n_points).reshape(dims[0], dims[1], 3)  # fill with color1
            arr[1 : dims[0] - 1, 1 : dims[1] - 1] = rgb2  # apply color2
            arr[border_size : dims[0] - border_size, border_size : dims[1] - border_size] = (
                rgb3  # apply color3
            )
            button.point_data['texture'] = arr.reshape(n_points, 3).astype(np.uint8)
            return button

        button_on = create_button(color_on, background_color, color_on)
        button_off = create_button(color_on, background_color, color_off)

        origin_x, origin_y = _float_list(position)
        bounds = [origin_x, origin_x + size, origin_y, origin_y + size, 0.0, 0.0]

        button_rep = _vtk.vtkTexturedButtonRepresentation2D()
        button_rep.SetNumberOfStates(2)
        button_rep.SetState(value)
        button_rep.SetButtonTexture(0, button_off)
        button_rep.SetButtonTexture(1, button_on)
        button_rep.SetPlaceFactor(1)
        button_rep.PlaceWidget(bounds)

        button_widget = _vtk.vtkButtonWidget()
        button_widget.SetInteractor(iren.interactor)
        button_widget.SetRepresentation(button_rep)
        button_widget.SetCurrentRenderer(self._plotter.renderer)
        button_widget.On()

        def _the_callback(widget: _vtk.vtkButtonWidget, _event: str | None) -> None:  # noqa: ARG001
            self._invoke_widget_callback(callback, bool(button_rep.GetState()))

        self._clear_retired_widgets()
        button_widget.AddObserver(_vtk.vtkCommand.StateChangedEvent, _the_callback)
        self.button_widgets.append(button_widget)
        return button_widget

    def add_radio_button_widget(
        self,
        callback: Callable[[], object] | None,
        radio_button_group: str,
        *,
        value: bool = False,
        title: str | None = None,
        position: VectorLikeFloat = (10.0, 10.0),
        size: int = 50,
        border_size: int = 8,
        color_on: ColorLike = 'blue',
        color_off: ColorLike = 'grey',
        background_color: ColorLike | None = None,
    ) -> _vtk.vtkButtonWidget:
        """Add a radio button widget to the scene.

        Radio buttons work in groups. Only one button in a group can be on
        at the same time. Typically you should add two or more buttons belonging
        to a same radio button group. Each button should be passed a callback
        function. This function will be called when a radio button in a group
        is switched on, assuming it was not already on.

        Parameters
        ----------
        callback : callable
            The method called when a radio button's state changes from off to
            on.

        radio_button_group : str
            Name of the group for the radio button.

        value : bool, default: False
            The default state of the button. If multiple buttons in the same
            group are initialized with to True state, only the last initialized
            button will remain on.

        title : str, optional
            String title to be displayed next to the radio button.

        position : VectorLikeFloat, default: (10.0, 10.0)
            The absolute coordinates of the bottom left point of the button.

        size : int, default: 50
            The diameter of the button in number of pixels.

        border_size : int, default: 8
            The size of the borders of the button in pixels.

        color_on : ColorLike, default: ``'blue'``
            The color used when the button is checked.

        color_off : ColorLike, default: ``'grey'``
            The color used when the button is not checked.

        background_color : ColorLike, optional
            The background color of the button. If not set, default  will be set
            as ``self._plotter.background_color``.

        Returns
        -------
        :vtk:`vtkButtonWidget`
            The VTK button widget configured as a radio button.

        Examples
        --------
        .. pyvista-plot::
            :force_static:

            The following example creates a background color switcher.

            >>> import pyvista as pv
            >>> pl = pv.Plotter()
            >>> def set_bg(color):
            ...     def wrapped_callback():
            ...         pl.background_color = color
            ...
            ...     return wrapped_callback
            >>> _ = pl.add_radio_button_widget(
            ...     set_bg('white'),
            ...     'bgcolor',
            ...     position=(10.0, 200.0),
            ...     title='White',
            ...     value=True,
            ... )
            >>> _ = pl.add_radio_button_widget(
            ...     set_bg('lightblue'),
            ...     'bgcolor',
            ...     position=(10.0, 140.0),
            ...     title='Light Blue',
            ... )
            >>> _ = pl.add_radio_button_widget(
            ...     set_bg('pink'),
            ...     'bgcolor',
            ...     position=(10.0, 80.0),
            ...     title='Pink',
            ... )
            >>> pl.show()

        """
        iren = self._plotter._get_iren_not_none(_CLOSED_PLOTTER_MSG)

        origin_x, origin_y = _float_list(position)

        if radio_button_group not in self.radio_button_widget_dict:
            self.radio_button_widget_dict[radio_button_group] = []
        if title is not None:
            if radio_button_group not in self.radio_button_title_dict:
                self.radio_button_title_dict[radio_button_group] = []
            button_title = self._plotter.add_text(
                title,
                position=(origin_x + size + 10.0, origin_y + 7.5),
                font_size=15,
            )
            self.radio_button_title_dict[radio_button_group].append(button_title)

        on_color = Color(color_on)
        off_color = Color(color_off)
        bg = Color(background_color, default_color=self._plotter.background_color)

        def create_radio_button(  # noqa: PLR0917
            fg_color: Color, bg_color: Color, size: int = size, smooth: int = 2
        ) -> ImageData:
            fg_rgb = np.array(fg_color.int_rgb)
            bg_rgb = np.array(bg_color.int_rgb)

            n_points = size**2
            button = pv.ImageData(dimensions=(size, size, 1))
            arr = np.array([bg_rgb] * n_points).reshape(size, size, 3)  # fill background

            centre = size / 2
            rad_outer = centre
            rad_inner = centre - border_size
            # Paint radio button with simple anti-aliasing
            for i, j in itertools.product(range(size), range(size)):
                distance = np.sqrt((i - size / 2) ** 2 + (j - size / 2) ** 2)
                if distance < rad_inner:
                    arr[i, j] = fg_rgb
                elif rad_inner <= distance <= rad_inner + smooth:
                    blend = (distance - rad_inner) / smooth
                    arr[i, j] = (1 - blend) * fg_rgb + blend * bg_rgb
                elif rad_outer - 2 * smooth <= distance <= rad_outer:
                    blend = abs(distance - rad_outer + smooth) / smooth
                    arr[i, j] = (1 - blend) * fg_rgb + blend * bg_rgb

            button.point_data['texture'] = arr.reshape(n_points, 3).astype(np.uint8)
            return button

        button_on = create_radio_button(on_color, bg)
        button_off = create_radio_button(off_color, bg)

        bounds = [origin_x, origin_x + size, origin_y, origin_y + size, 0.0, 0.0]

        button_rep = _vtk.vtkTexturedButtonRepresentation2D()
        button_rep.SetNumberOfStates(2)
        button_rep.SetState(value)
        button_rep.SetButtonTexture(0, button_off)
        button_rep.SetButtonTexture(1, button_on)
        button_rep.SetPlaceFactor(1)
        button_rep.PlaceWidget(bounds)
        button_rep.GetProperty().SetColor((1, 1, 1))

        button_widget = _vtk.vtkButtonWidget()
        button_widget.SetInteractor(iren.interactor)
        button_widget.SetRepresentation(button_rep)
        button_widget.SetCurrentRenderer(self._plotter.renderer)
        button_widget.On()

        def toggle_other_buttons_off(widget: _vtk.vtkButtonWidget) -> None:
            other_buttons = [
                w for w in self.radio_button_widget_dict[radio_button_group] if w is not widget
            ]
            for w in other_buttons:
                cast('_vtk.vtkTexturedButtonRepresentation2D', w.GetRepresentation()).SetState(0)

        def _the_callback(widget: _vtk.vtkButtonWidget, _event: str | None) -> None:
            # Toggle back on, if button was already on, and was clicked off
            if not button_rep.GetState():
                button_rep.SetState(1)
            else:
                toggle_other_buttons_off(widget)
            self._invoke_widget_callback(callback)

        self._clear_retired_widgets()
        button_widget.AddObserver(_vtk.vtkCommand.StateChangedEvent, _the_callback)
        self.radio_button_widget_dict[radio_button_group].append(button_widget)
        if value:
            toggle_other_buttons_off(button_widget)
        return button_widget

    def _disable_button_widgets(self, widgets: list[_vtk.vtkButtonWidget]) -> bool:
        """Turn off button widgets, deferring release while a callback is active."""
        reset_cursor = False
        for widget in widgets:
            rep = widget.GetRepresentation()
            if (
                isinstance(rep, _vtk.vtkButtonRepresentation)
                and widget.GetEnabled()
                and widget.GetManagesCursor()
                and rep.GetHighlightState() != rep.HighlightNormal
            ):
                reset_cursor = True
            widget.Off()
            # vtkButtonWidget.Off() leaves its representation attached to the renderer.
            for renderer in self._plotter.renderers:
                renderer.RemoveViewProp(rep)

        self._retire_widgets(widgets)

        if reset_cursor and self._plotter.render_window is not None:
            self._plotter.render_window.SetCurrentCursor(_VTK_CURSOR_DEFAULT)

        return bool(widgets)

    def _clear_radio_button_widgets(self, *, render: bool = True) -> None:
        """Remove all radio button widgets and optionally re-render."""
        widgets = [
            widget
            for group_widgets in self.radio_button_widget_dict.values()
            for widget in group_widgets
        ]
        self.radio_button_widget_dict.clear()
        had_widgets = self._disable_button_widgets(widgets)
        had_titles = any(self.radio_button_title_dict.values())
        for titles in self.radio_button_title_dict.values():
            for title in titles:
                title.VisibilityOff()
        self.radio_button_title_dict.clear()
        if (had_widgets or had_titles) and render and self._plotter._rendered:
            self._plotter.render()

    def clear_radio_button_widgets(self) -> None:
        """Remove all of the radio button widgets."""
        self._clear_radio_button_widgets(render=True)

    def add_camera_orientation_widget(
        self, *, animate: bool = True, n_frames: int = 20
    ) -> _vtk.vtkCameraOrientationWidget:
        """Add a camera orientation widget to the active renderer.

        Parameters
        ----------
        animate : bool, default: True
            Enable or disable jump-to-axis-view animation.

        n_frames : int, default: 20
            The number of frames to animate the jump-to-axis-viewpoint feature.

        Returns
        -------
        :vtk:`vtkCameraOrientationWidget`
            Camera orientation widget.

        See Also
        --------
        :meth:`~pyvista.Plotter.add_axes`
            Add arrow-style axes as an orientation widget.

        :meth:`~pyvista.Plotter.add_box_axes`
            Add an axes box as an orientation widget.

        Examples
        --------
        Add a camera orientation widget to the scene.

        >>> import pyvista as pv
        >>> mesh = pv.Cube()
        >>> pl = pv.Plotter()
        >>> _ = pl.add_mesh(mesh, scalars=range(6), show_scalar_bar=False)
        >>> _ = pl.add_camera_orientation_widget()
        >>> pl.show()

        """
        self._plotter._get_iren_not_none(_CLOSED_PLOTTER_MSG)
        self._clear_retired_widgets()
        widget = _vtk.vtkCameraOrientationWidget()
        widget.SetParentRenderer(self._plotter.renderer)
        widget.SetAnimate(animate)
        widget.SetAnimatorTotalFrames(n_frames)
        widget.On()
        widget_ref = weakref.ref(widget)

        def _update_viewport(renderer: _vtk.vtkRenderer, _event: str) -> None:
            """Anchor the widget's pixel size and padding to its parent viewport."""
            camera_widget = widget_ref()
            if camera_widget is None or camera_widget.GetParentRenderer() is None:
                return
            parent = camera_widget.GetParentRenderer().GetViewport()
            representation = cast(
                '_vtk.vtkCameraOrientationRepresentation', camera_widget.GetRepresentation()
            )
            width, height = renderer.GetRenderWindow().GetActualSize()
            if width == 0 or height == 0:
                return
            size = max(representation.GetSize())
            pad_x, pad_y = representation.GetPadding()
            anchor = representation.GetAnchorPosition()
            corners = representation.AnchorType
            xmin = (
                parent[0] + pad_x / width
                if anchor in (corners.LowerLeft, corners.UpperLeft)
                else parent[2] - (pad_x + size) / width
            )
            ymin = (
                parent[1] + pad_y / height
                if anchor in (corners.LowerLeft, corners.LowerRight)
                else parent[3] - (pad_y + size) / height
            )
            renderer.SetViewport(xmin, ymin, xmin + size / width, ymin + size / height)

        renderer = widget.GetCurrentRenderer()
        observer = renderer.AddObserver(_vtk.vtkCommand.StartEvent, _update_viewport)
        self._camera_widget_observers.append((renderer, observer))
        self.camera_widgets.append(widget)
        return widget

    def clear_camera_widgets(self) -> None:
        """Remove all of the camera widgets."""
        for renderer, observer in self._camera_widget_observers:
            renderer.RemoveObserver(observer)
        self._camera_widget_observers.clear()
        for camera_widget in self.camera_widgets:
            camera_widget.Off()
        self._retire_widgets(self.camera_widgets)
        self.camera_widgets.clear()

    def _clear_button_widgets(self, *, render: bool = True) -> None:
        """Remove all button widgets and optionally re-render."""
        widgets = list(self.button_widgets)
        self.button_widgets.clear()
        had_widgets = self._disable_button_widgets(widgets)
        if had_widgets and render and self._plotter._rendered:
            self._plotter.render()

    def clear_button_widgets(self) -> None:
        """Remove all of the button widgets."""
        self._clear_button_widgets(render=True)

    def add_logo_widget(
        self,
        logo: ImageData | str | Path | None = None,
        *,
        position: VectorLikeFloat = (0.75, 0.8),
        size: VectorLikeFloat = (0.2, 0.2),
        opacity: float = 1.0,
    ) -> _vtk.vtkLogoWidget:
        """Add a logo widget to the top of the viewport.

        If no logo is passed, the PyVista logo will be used.

        Parameters
        ----------
        logo : pyvista.ImageData or pathlib.Path, optional
            The logo to display. If a pathlike is passed, it is assumed to be a
            file path to an image.

        position : VectorLikeFloat, optional
            The position of the logo in the viewport. The first value is the
            horizontal position and the second value is the vertical position.
            Both values must be between 0 and 1.

        size : VectorLikeFloat, optional
            The size of the logo in the viewport. The first value is the
            horizontal size and the second value is the vertical size. Both
            values must be between 0 and 1.

        opacity : float, optional
            The opacity of the logo. Must be between 0 and 1.

        Returns
        -------
        :vtk:`vtkLogoWidget`
            The logo widget.

        Examples
        --------
        Add a logo widget to the scene.

        >>> import pyvista as pv
        >>> pl = pv.Plotter()
        >>> _ = pl.add_logo_widget()
        >>> _ = pl.add_mesh(pv.Sphere(), show_edges=True)
        >>> pl.show()

        """
        if logo is None:
            logo = pv.global_theme.logo_file
        if logo is None:
            # Fallback to PyVista logo
            from pyvista import examples  # noqa: PLC0415

            logo = examples.logofile

        if isinstance(logo, (str, Path)):
            logo = pv.read(logo, cls=pv.ImageData)
        elif not isinstance(logo, pv.ImageData):
            # Defensive runtime check: Python does not enforce type hints,
            # so a caller may still pass something unexpected.
            msg = 'Logo must be a pyvista.ImageData or a file path to an image.'  # type: ignore[unreachable]
            raise TypeError(msg)

        representation = _vtk.vtkLogoRepresentation()
        representation.SetImage(logo)
        representation.SetPosition(*position)  # type: ignore[ty:no-matching-overload]
        representation.SetPosition2(*size)  # type: ignore[ty:no-matching-overload]
        representation.GetImageProperty().SetOpacity(opacity)
        self._clear_retired_widgets()
        widget = _vtk.vtkLogoWidget()
        widget.SetInteractor(self._plotter._get_iren_not_none(_CLOSED_PLOTTER_MSG).interactor)
        widget.SetRepresentation(representation)
        widget.On()
        self.logo_widgets.append(widget)
        return widget

    def clear_logo_widgets(self) -> None:
        """Remove all of the logo widgets."""
        for logo_widget in self.logo_widgets:
            logo_widget.Off()
        self._retire_widgets(self.logo_widgets)
        self.logo_widgets.clear()

    def add_camera3d_widget(self) -> _vtk.vtkCamera3DWidget:
        """Add a camera3d widget allow to move the camera.

        .. note::
           This widget requires ``vtk>=9.3.0``.

        Returns
        -------
        :vtk:`vtkCamera3DWidget`
            The camera3d widget.

        Examples
        --------
        Add a camera3d widget to the scene.

        >>> import pyvista as pv
        >>> sphere = pv.Sphere()
        >>> pl = pv.Plotter(shape=(1, 2))
        >>> _ = pl.add_mesh(sphere, show_edges=True)
        >>> pl.subplot(0, 1)
        >>> _ = pl.add_mesh(sphere, show_edges=True)
        >>> _ = pl.add_camera3d_widget()
        >>> pl.show(cpos=pl.camera_position)

        """
        representation = _vtk.vtkCamera3DRepresentation()
        representation.SetCamera(self._plotter.renderer.GetActiveCamera())
        self._clear_retired_widgets()
        widget = _vtk.vtkCamera3DWidget()
        widget.SetInteractor(self._plotter._get_iren_not_none(_CLOSED_PLOTTER_MSG).interactor)
        widget.SetRepresentation(representation)
        widget.On()
        self.camera3d_widgets.append(widget)
        return widget

    def clear_camera3d_widgets(self) -> None:
        """Remove all of the camera3d widgets."""
        for camera3d_widget in self.camera3d_widgets:
            camera3d_widget.Off()
        self._retire_widgets(self.camera3d_widgets)
        self.camera3d_widgets.clear()

    def __plotter_close__(self) -> None:
        """Release widget state when the owning plotter closes."""
        self.clear_box_widgets()
        self.clear_plane_widgets()
        self.clear_line_widgets()
        self.clear_slider_widgets()
        self.clear_sphere_widgets()
        self.clear_spline_widgets()
        self._clear_button_widgets(render=False)
        self._clear_radio_button_widgets(render=False)
        self.clear_camera_widgets()
        self.clear_measure_widgets()
        self.clear_logo_widgets()
        self.clear_camera3d_widgets()
