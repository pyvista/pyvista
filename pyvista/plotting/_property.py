"""Wrapper for :vtk:`vtkProperty`."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import numpy as np
import pyvista_validation as _validation

import pyvista as pv
from pyvista import _vtk
from pyvista.core._vtk_utilities import DisableVtkSnakeCase
from pyvista.core.errors import VTKVersionError
from pyvista.core.formatting_html import _TextReprHTMLMixin
from pyvista.core.utilities.misc import _NoNewAttrMixin

from .colors import Color
from .opts import InterpolationType
from .opts import PointSpriteShape
from .opts import RepresentationType

if TYPE_CHECKING:
    from collections.abc import Callable

    from pyvista.core._typing_core import VectorLikeFloat

    from ._typing import ColorLike
    from ._typing import PropertyCullingOptions
    from .themes import Theme

_HAS_NATIVE_POINT_SHAPES = hasattr(getattr(_vtk.vtkProperty, 'Point2DShapeType', None), 'Star')


def _checker(name: str, rng: VectorLikeFloat) -> Callable[[float], None]:
    """Return a range check for one named value, excluding an infinite upper bound."""
    return functools.partial(
        _validation.check_range, rng=rng, strict_upper=bool(np.isinf(rng[1])), name=name
    )


_check_ambient = _checker('ambient', [0.0, 1.0])
_check_anisotropy = _checker('anisotropy', [0.0, 1.0])
_check_anisotropy_rotation = _checker('anisotropy_rotation', [0.0, 1.0])
_check_diffuse = _checker('diffuse', [0.0, 1.0])
_check_edge_opacity = _checker('edge_opacity', [0.0, 1.0])
_check_index_of_refraction = _checker('index_of_refraction', [1.0, np.inf])
_check_line_width = _checker('line_width', [0.0, np.inf])
_check_metallic = _checker('metallic', [0.0, 1.0])
_check_opacity = _checker('opacity', [0.0, 1.0])
_check_point_size = _checker('point_size', [0.0, np.inf])
_check_roughness = _checker('roughness', [0.0, 1.0])
_check_specular = _checker('specular', [0.0, 1.0])
_check_specular_power = _checker('specular_power', [0.0, 128.0])


class Property(_TextReprHTMLMixin, _NoNewAttrMixin, DisableVtkSnakeCase, _vtk.vtkProperty):
    """Wrap :vtk:`vtkProperty` and expose it pythonically.

    This class is used to set the property of actors.

    Parameters
    ----------
    theme : pyvista.plotting.themes.Theme, optional
        Plot-specific theme.

    interpolation : str, default: :attr:`pyvista.plotting.themes._LightingConfig.interpolation`
        Set the method of shading. One of the following:

        * ``'Physically based rendering'`` - Physically based rendering.
        * ``'pbr'`` - Alias for Physically based rendering.
        * ``'Phong'`` - Phong shading.
        * ``'Gouraud'`` - Gouraud shading.
        * ``'Flat'`` - Flat Shading.

        This parameter is case insensitive.

    color : ColorLike, default: :attr:`pyvista.plotting.themes.Theme.color`
        Used to make the entire mesh have a single solid color.
        Either a string, RGB list, or hex color string. For example:
        ``color='white'``, ``color='w'``, ``color=[1.0, 1.0, 1.0]``, or
        ``color='#FFFFFF'``. Color will be overridden if scalars are
        specified.

    style : str, default: 'surface'
        Visualization style of the mesh. One of the following:
        ``style='surface'``, ``style='wireframe'``, ``style='points'``.
        Note that ``'wireframe'`` only shows a wireframe of the outer
        geometry.

    metallic : float, default: :attr:`pyvista.plotting.themes._LightingConfig.metallic`
        This parameter is only used by PBR :attr:`interpolation`. Must be in
        the range ``[0.0, 1.0]``. A value of ``0.0`` is a non-metal such as
        plastic and ``1.0`` is a bare metal; values in between are valid but
        uncommon for a real material.

    roughness : float, default: :attr:`pyvista.plotting.themes._LightingConfig.roughness`
        A glossy material has reflections and a high specular part. This
        parameter is only used by PBR :attr:`interpolation`. Must be in the
        range ``[0.0, 1.0]``. A value of ``0.0`` is glossy and ``1.0`` is
        rough.

    point_size : float, default: :attr:`pyvista.plotting.themes.Theme.point_size`
        Size of the points represented by this property, expressed in screen
        units. Must be in the range ``[0.0, inf)``.

    opacity : float, default: :attr:`pyvista.plotting.themes.Theme.opacity`
        Opacity of the mesh. A single float value that will be applied globally
        opacity of the mesh and uniformly applied everywhere. Must be in the
        range ``[0.0, 1.0]``. A value of ``1.0`` is totally opaque and ``0.0``
        is completely transparent.

    ambient : float, default: :attr:`pyvista.plotting.themes._LightingConfig.ambient`
        When lighting is enabled, this is the amount of light that reaches the
        actor when not directed at the light source emitted from the viewer.
        Must be in the range ``[0.0, 1.0]``. A value of ``0.0`` adds no ambient
        light and ``1.0`` lights every surface fully, regardless of where the
        light is.

    diffuse : float, default: :attr:`pyvista.plotting.themes._LightingConfig.diffuse`
        The diffuse lighting coefficient. Must be in the range ``[0.0, 1.0]``.
        A value of ``0.0`` reflects no light from the light source and ``1.0``
        reflects the full amount.

    specular : float, default: :attr:`pyvista.plotting.themes._LightingConfig.specular`
        The specular lighting coefficient. Must be in the range ``[0.0, 1.0]``.
        A value of ``0.0`` has no highlight and ``1.0`` has a full-intensity
        one.

    specular_power : float, default: :attr:`pyvista.plotting.themes._LightingConfig.specular_power`
        The specular power. Must be in the range ``[0.0, 128.0]``. A value of
        ``0.0`` spreads the highlight over the whole surface and ``128.0``
        concentrates it into a small, sharp spot.

    show_edges : bool, default: :attr:`pyvista.plotting.themes.Theme.show_edges`
        Shows the edges. Does not apply to a wireframe representation.

    edge_color : ColorLike, default: :attr:`pyvista.plotting.themes.Theme.edge_color`
        The solid color to give the edges when ``show_edges=True``.
        Either a string, RGB list, or hex color string.

    render_points_as_spheres : bool, \
        default: :attr:`pyvista.plotting.themes.Theme.render_points_as_spheres`

        Render points as spheres rather than dots.

    render_lines_as_tubes : bool, \
        default: :attr:`pyvista.plotting.themes.Theme.render_lines_as_tubes`

        Show lines as thick tubes rather than flat lines. Control
        the width with ``line_width``.

    lighting : bool, default: :attr:`pyvista.plotting.themes.Theme.lighting`
        Enable or disable view direction lighting.

    line_width : float, default: :attr:`pyvista.plotting.themes.Theme.line_width`
        Thickness of lines. Only valid for wireframe and surface
        representations, expressed in screen units. Must be in the range
        ``[0.0, inf)``.

    culling : str | bool, optional
        Does not render faces that are culled. This can be helpful for
        dense surface meshes, especially when edges are visible, but can
        cause flat meshes to be partially displayed. Defaults to
        ``'none'``. One of the following:

        * ``True``, ``'b'``, ``'back'``, ``'backface'`` - Enable backface culling
        * ``'f'``, ``'front'``, ``'frontface'`` - Enable frontface culling
        * ``False``, ``'none'`` - Disable both backface and frontface culling

    edge_opacity : float, default: :attr:`pyvista.plotting.themes.Theme.edge_opacity`
        Edge opacity of the mesh. A single float value that will be applied globally
        edge opacity of the mesh and uniformly applied everywhere. Must be in the
        range ``[0.0, 1.0]``. A value of ``1.0`` is totally opaque and ``0.0``
        is completely transparent.

        .. note::
            ``edge_opacity`` uses ``SetEdgeOpacity`` as the underlying method which
            requires VTK version 9.3 or higher. If ``SetEdgeOpacity`` is not
            available, ``edge_opacity`` is set to 1.

    Examples
    --------
    Create a :class:`pyvista.Actor` and assign properties to it.

    >>> import pyvista as pv
    >>> actor = pv.Actor()
    >>> actor.prop = pv.Property(
    ...     color='r',
    ...     show_edges=True,
    ...     interpolation='Physically based rendering',
    ...     metallic=0.5,
    ...     roughness=0.1,
    ... )

    Visualize how the property would look when applied to a mesh.

    >>> actor.prop.plot()

    Set custom properties not directly available in
    :func:`pyvista.Plotter.add_mesh`. Here, we set diffuse, ambient, and
    specular power and colors.

    >>> pl = pv.Plotter()
    >>> actor = pl.add_mesh(pv.Sphere())
    >>> prop = actor.prop
    >>> prop.diffuse = 0.6
    >>> prop.diffuse_color = 'w'
    >>> prop.ambient = 0.3
    >>> prop.ambient_color = 'r'
    >>> prop.specular = 0.5
    >>> prop.specular_color = 'b'
    >>> pl.show()

    """

    _theme = None
    _color_set = None

    def __init__(
        self,
        theme: Theme | None = None,
        *,
        interpolation: str | int | InterpolationType | None = None,
        color: ColorLike | None = None,
        style: str | int | RepresentationType | None = 'surface',
        metallic: float | None = None,
        roughness: float | None = None,
        point_size: float | None = None,
        opacity: float | None = None,
        ambient: float | None = None,
        diffuse: float | None = None,
        specular: float | None = None,
        specular_power: float | None = None,
        show_edges: bool | None = None,
        edge_color: ColorLike | None = None,
        render_points_as_spheres: bool | None = None,
        render_lines_as_tubes: bool | None = None,
        lighting: bool | None = None,
        line_width: float | None = None,
        culling: PropertyCullingOptions | None = None,
        edge_opacity: float | None = None,
    ) -> None:
        """Initialize this property."""
        # snapshot the theme so later edits to the source theme do not reach this property
        self._theme = pv.themes.Theme._from_theme(pv.global_theme if theme is None else theme)

        if interpolation is None:
            interpolation = self._theme.lighting_params.interpolation
        self.interpolation = interpolation

        self.color = color

        if style is not None:
            self.style = style

        if self.interpolation == InterpolationType.PBR:
            if metallic is None:
                metallic = self._theme.lighting_params.metallic
            self.metallic = metallic
            if roughness is None:
                roughness = self._theme.lighting_params.roughness
            self.roughness = roughness

        if point_size is None:
            point_size = self._theme.point_size
        self.point_size = point_size
        if _HAS_NATIVE_POINT_SHAPES:
            self.point_shape = self._theme.point_shape or 'square'
        if opacity is None:
            opacity = self._theme.opacity
        self.opacity = opacity
        if ambient is None:
            ambient = self._theme.lighting_params.ambient
        self.ambient = ambient
        if diffuse is None:
            diffuse = self._theme.lighting_params.diffuse
        self.diffuse = diffuse
        if specular is None:
            specular = self._theme.lighting_params.specular
        self.specular = specular
        if specular_power is None:
            specular_power = self._theme.lighting_params.specular_power
        self.specular_power = specular_power

        if show_edges is None:
            self.show_edges = self._theme.show_edges
        else:
            self.show_edges = show_edges

        self.edge_color = edge_color
        if render_points_as_spheres is None:
            render_points_as_spheres = self._theme.render_points_as_spheres
        self.render_points_as_spheres = render_points_as_spheres
        if render_lines_as_tubes is None:
            render_lines_as_tubes = self._theme.render_lines_as_tubes
        self.render_lines_as_tubes = render_lines_as_tubes
        self.lighting = lighting
        if line_width is None:
            line_width = self._theme.line_width
        self.line_width = line_width
        if culling is not None:
            self.culling = culling
        if edge_opacity is None:
            edge_opacity = self._theme.edge_opacity
        self.edge_opacity = edge_opacity

    @property
    def point_shape(self) -> str:  # numpydoc ignore=RT01
        """Return or set the shape of flat point primitives.

        Shapes are ``'square'``, ``'circle'``, ``'triangle'``, ``'hexagon'``,
        ``'diamond'``, ``'asterisk'``, and ``'star'``. The shape applies to
        vertex cells in surface and wireframe representations as well as
        points representation. Sphere rendering takes precedence while enabled.

        .. versionadded:: 0.49

        .. note::
            Setting this property requires a graphics backend with native
            point-shape support. :meth:`pyvista.Actor.set_point_sprite_shape`
            also supports older backends in points representation.

        Examples
        --------
        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.point_shape
        'square'

        """
        if not _HAS_NATIVE_POINT_SHAPES:
            return 'square'
        shape = self.GetPoint2DShape()
        for name in ('square', *(item.value for item in PointSpriteShape)):
            native_name = 'Round' if name == 'circle' else name.capitalize()
            if shape == getattr(self.Point2DShapeType, native_name, None):
                return name
        msg = f'Unknown native point shape {shape!r}.'
        raise ValueError(msg)

    @point_shape.setter
    def point_shape(self, shape: PointSpriteShape | str) -> None:
        if shape not in ('square', *PointSpriteShape):
            msg = f'Invalid point sprite shape {shape!r}.'
            raise ValueError(msg)
        if not _HAS_NATIVE_POINT_SHAPES:
            msg = 'This graphics backend does not support native point shapes.'
            raise VTKVersionError(msg)
        name = shape.value if isinstance(shape, PointSpriteShape) else shape
        native_name = 'Round' if name == 'circle' else name.capitalize()
        self.SetPoint2DShape(getattr(self.Point2DShapeType, native_name))

    @property
    def style(self) -> str:  # numpydoc ignore=RT01
        """Return or set the visualization style of the mesh.

        One of the following (case insensitive):

        * ``'surface'``
        * ``'wireframe'``
        * ``'points'``

        The setter also accepts an integer or a
        :class:`~pyvista.plotting.opts.RepresentationType` enum member.

        See Also
        --------
        representation
            Equivalent property which returns a
            :class:`~pyvista.plotting.opts.RepresentationType` enum member.

        Examples
        --------
        Get the default style and visualize it.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.style
        'Surface'

        >>> prop.plot()

        Visualize the wireframe style.

        >>> prop.style = 'wireframe'
        >>> prop.plot()

        Visualize the points style.

        >>> prop.style = 'points'
        >>> prop.point_size = 5.0
        >>> prop.plot()

        """
        return self.GetRepresentationAsString()

    @style.setter
    def style(self, new_style: str | int | RepresentationType) -> None:
        self.representation = new_style

    @property
    def representation(self) -> RepresentationType:  # numpydoc ignore=RT01
        """Return or set the visualization representation of the mesh.

        The setter accepts a string (case insensitive), an integer, or a
        :class:`~pyvista.plotting.opts.RepresentationType` enum member. One of:

        * ``'points'`` / :attr:`~pyvista.plotting.opts.RepresentationType.POINTS`
        * ``'wireframe'`` / :attr:`~pyvista.plotting.opts.RepresentationType.WIREFRAME`
        * ``'surface'`` / :attr:`~pyvista.plotting.opts.RepresentationType.SURFACE`

        See Also
        --------
        style
            Equivalent property which returns the representation as a string.

        Examples
        --------
        Get the default representation.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.representation
        <RepresentationType.SURFACE: 2>

        Set the representation using the enum.

        >>> from pyvista.plotting.opts import RepresentationType
        >>> prop.representation = RepresentationType.WIREFRAME
        >>> prop.representation
        <RepresentationType.WIREFRAME: 1>

        """
        return RepresentationType.from_any(self.GetRepresentation())

    @representation.setter
    def representation(self, value: str | int | RepresentationType) -> None:
        value = RepresentationType.from_any(value)
        self.SetRepresentation(value.value)
        if value == RepresentationType.WIREFRAME and not self._color_set:
            self.color = self._theme.outline_color  # type: ignore[mypy:union-attr, ty:missing-union-attribute]

    @property
    def color(self) -> Color:  # numpydoc ignore=RT01
        """Return or set the color of this property.

        Either a string, RGB list, or hex color string. For example:
        ``color='white'``, ``color='w'``, ``color=[1.0, 1.0, 1.0]``, or
        ``color='#FFFFFF'``. Color will be overridden if scalars are
        specified.

        Examples
        --------
        Get the default color and visualize it.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.color
        Color(name='light_blue', hex='#add8e6ff', opacity=255)

        >>> prop.plot()

        Visualize a red color.

        >>> prop.color = 'red'
        >>> prop.plot()

        Visualize an RGB color.

        >>> prop.color = (0.5, 0.5, 0.1)
        >>> prop.plot()

        """
        return Color(self.GetColor())

    @color.setter
    def color(self, value: ColorLike | None) -> None:
        self._color_set = value is not None
        rgb_color = Color(value, default_color=self._theme.color)  # type: ignore[mypy:union-attr, ty:missing-union-attribute]
        self.SetColor(rgb_color.float_rgb)  # type: ignore[mypy:call-overload, ty:invalid-argument-type]

    @property
    def edge_color(self) -> Color:  # numpydoc ignore=RT01
        """Return or set the edge color of this property.

        The solid color to give the edges when ``show_edges=True``.
        Either a string, RGB list, or hex color string.

        Examples
        --------
        Get the default edge color and visualize it. Set the edge's visibility
        to ``True`` so we can see them.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.edge_color
        Color(name='black', hex='#000000ff', opacity=255)

        >>> prop.show_edges = True
        >>> prop.plot()

        Visualize red edges.

        >>> prop.edge_color = 'red'
        >>> prop.plot()

        """
        return Color(self.GetEdgeColor())

    @edge_color.setter
    def edge_color(self, value: ColorLike | None) -> None:
        rgb_color = Color(value, default_color=self._theme.edge_color)  # type: ignore[mypy:union-attr, ty:missing-union-attribute]
        self.SetEdgeColor(rgb_color.float_rgb)

    @property
    def opacity(self) -> float:  # numpydoc ignore=RT01
        """Return or set the opacity of this property.

        Default :attr:`pyvista.plotting.themes.Theme.opacity`.

        The opacity is applied to the surface uniformly.

        Property has range ``[0.0, 1.0]``. A value of ``1.0`` is totally opaque
        and ``0.0`` is completely transparent.

        Examples
        --------
        Get the default opacity and visualize it.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.opacity
        1.0

        >>> prop.plot()

        Visualize an opacity value of ``0.75``.

        >>> prop.opacity = 0.75
        >>> prop.plot()

        Visualize an opacity of ``0.25``.

        >>> prop.opacity = 0.25
        >>> prop.plot()

        """
        return self.GetOpacity()

    @opacity.setter
    def opacity(self, value: float) -> None:
        _check_opacity(value)
        self.SetOpacity(value)

    @property
    def edge_opacity(self) -> float:  # numpydoc ignore=RT01
        """Return or set the edge opacity of this property.

        Default :attr:`pyvista.plotting.themes.Theme.edge_opacity`.

        Edge opacity of the mesh. A single float value that will be applied globally
        edge opacity of the mesh and uniformly applied everywhere.

        Property has range ``[0.0, 1.0]``. A value of ``1.0`` is totally opaque
        and ``0.0`` is completely transparent.

        .. note::
            ``edge_opacity`` uses ``SetEdgeOpacity`` as the underlying method which
            requires VTK version 9.3 or higher. If ``SetEdgeOpacity`` is not
            available, ``edge_opacity`` is set to 1.

        Examples
        --------
        Get the default edge opacity and visualize it.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.edge_opacity
        1.0
        >>> prop.show_edges = True
        >>> prop.plot()

        Visualize an edge opacity of ``0.75``.

        >>> prop.edge_opacity = 0.75
        >>> prop.plot()

        Visualize an edge opacity of ``0.25``.

        >>> prop.edge_opacity = 0.25
        >>> prop.plot()

        """
        return self.GetEdgeOpacity()

    @edge_opacity.setter
    def edge_opacity(self, value: float) -> None:
        _check_edge_opacity(value)
        self.SetEdgeOpacity(value)

    @property
    def show_edges(self) -> bool:  # numpydoc ignore=RT01
        """Return or set the visibility of edges.

        Shows or hides the edges. Does not apply to a wireframe
        :attr:`style`.

        Examples
        --------
        Get the default edge visibility and visualize it.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.show_edges
        False
        >>> prop.plot()

        Visualize setting the visibility to ``True``.

        >>> prop.show_edges = True
        >>> prop.plot()

        """
        return bool(self.GetEdgeVisibility())

    @show_edges.setter
    def show_edges(self, value: bool) -> None:
        self.SetEdgeVisibility(value)

    @property
    def lighting(self) -> bool:  # numpydoc ignore=RT01
        """Return or set view direction lighting.

        Examples
        --------
        Get the default lighting and visualize it

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.lighting
        True
        >>> prop.plot()

        Visualize disabled lighting.

        >>> prop.lighting = False
        >>> prop.plot()

        """
        return self.GetLighting()

    @lighting.setter
    def lighting(self, value: bool | None) -> None:
        if value is None:
            value = self._theme.lighting  # type: ignore[mypy:union-attr, ty:missing-union-attribute]
        self.SetLighting(value)

    @property
    def ambient(self) -> float:  # numpydoc ignore=RT01
        """Return or set ambient.

        Default :attr:`pyvista.plotting.themes._LightingConfig.ambient`.

        When lighting is enabled, this is the amount of light that reaches
        the actor when not directed at the light source emitted from the
        viewer.

        Property has range ``[0.0, 1.0]``. A value of ``0.0`` adds no ambient
        light and ``1.0`` lights every surface fully, regardless of where the
        light is.

        Examples
        --------
        Get the default ambient value and visualize it.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.ambient
        0.0

        >>> prop.plot()

        Visualize ambient at ``0.25``.

        >>> prop.ambient = 0.25
        >>> prop.plot()

        Visualize ambient at ``0.75``.

        >>> prop.ambient = 0.75
        >>> prop.plot()

        """
        return self.GetAmbient()

    @ambient.setter
    def ambient(self, value: float) -> None:
        _check_ambient(value)
        self.SetAmbient(value)

    @property
    def diffuse(self) -> float:  # numpydoc ignore=RT01
        """Return or set the diffuse lighting coefficient.

        Default :attr:`pyvista.plotting.themes._LightingConfig.diffuse`.

        This is the scattering of light by reflection or
        transmission. Diffuse reflection results when light strikes an
        irregular surface such as a frosted window or the surface of a
        frosted or coated light bulb.

        Property has range ``[0.0, 1.0]``. A value of ``0.0`` reflects no light
        from the light source and ``1.0`` reflects the full amount.

        Examples
        --------
        Get the default diffuse value and visualize it.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.diffuse
        1.0
        >>> prop.plot()

        Visualize diffuse at ``0.5``.

        >>> prop.diffuse = 0.5
        >>> prop.plot()

        Visualize diffuse at ``0.0``.

        >>> prop.diffuse = 0.0
        >>> prop.plot()

        """
        return self.GetDiffuse()

    @diffuse.setter
    def diffuse(self, value: float) -> None:
        _check_diffuse(value)
        self.SetDiffuse(value)

    @property
    def specular(self) -> float:  # numpydoc ignore=RT01
        """Return or set specular.

        Default :attr:`pyvista.plotting.themes._LightingConfig.specular`.

        Specular lighting simulates the bright spot of a light that appears
        on shiny objects.

        Property has range ``[0.0, 1.0]``. A value of ``0.0`` has no highlight
        and ``1.0`` has a full-intensity one.

        Examples
        --------
        Get the default specular value and visualize it with Phong shading.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.specular
        0.0
        >>> prop.interpolation = 'phong'
        >>> prop.plot()

        Visualize specular at ``0.5``.

        >>> prop.specular = 0.5
        >>> prop.plot()

        Visualize specular at ``1.0``.

        >>> prop.specular = 1.0
        >>> prop.plot()

        """
        return self.GetSpecular()

    @specular.setter
    def specular(self, value: float) -> None:
        _check_specular(value)
        self.SetSpecular(value)

    @property
    def specular_power(self) -> float:  # numpydoc ignore=RT01
        """Return or set specular power.

        Default :attr:`pyvista.plotting.themes._LightingConfig.specular_power`.

        Property has range ``[0.0, 128.0]``. A value of ``0.0`` spreads the
        highlight over the whole surface and ``128.0`` concentrates it into a
        small, sharp spot.

        Examples
        --------
        Get the default specular power value and visualize it with ``specular = 1.0``
        and Phong shading.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.specular_power
        100.0
        >>> prop.specular = 1.0
        >>> prop.interpolation = 'phong'
        >>> prop.plot()

        Visualize specular power at ``50.0``.

        >>> prop.specular_power = 50.0
        >>> prop.plot()

        Visualize specular power at ``10.0``.

        >>> prop.specular_power = 10.0
        >>> prop.plot()

        """
        return self.GetSpecularPower()

    @specular_power.setter
    def specular_power(self, value: float) -> None:
        _check_specular_power(value)
        self.SetSpecularPower(value)

    @property
    def metallic(self) -> float:  # numpydoc ignore=RT01
        """Return or set metallic.

        Default :attr:`pyvista.plotting.themes._LightingConfig.metallic`.

        This requires that the :attr:`interpolation` be set to ``'Physically based
        rendering'``.

        Property has range ``[0.0, 1.0]``. A value of ``0.0`` is a non-metal
        such as plastic and ``1.0`` is a bare metal.

        Examples
        --------
        Get the default metallic value.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.metallic
        0.0

        Visualize metallic at ``0.0``, ``0.5``, and ``1.0`` from left to right
        with physically based rendering.

        >>> from pyvista import examples
        >>> mesh = examples.download_bunny_coarse()
        >>> pl = pv.Plotter()
        >>> for i, metallic in enumerate([0.0, 0.5, 1.0]):
        ...     actor = pl.add_mesh(mesh.translate((0.35 * i, 0, 0)))
        ...     actor.prop.interpolation = 'pbr'  # required
        ...     actor.prop.metallic = metallic
        >>> pl.set_environment_texture(examples.download_sky_box_cube_map())
        >>> pl.camera_position = 'xy'
        >>> pl.camera.zoom('tight')
        >>> pl.show()

        """
        return self.GetMetallic()

    @metallic.setter
    def metallic(self, value: float) -> None:
        _check_metallic(value)
        self.SetMetallic(value)

    @property
    def roughness(self) -> float:  # numpydoc ignore=RT01
        """Return or set roughness.

        Default :attr:`pyvista.plotting.themes._LightingConfig.roughness`.

        This requires that the :attr:`interpolation` be set to ``'Physically based
        rendering'``.

        Property has range ``[0.0, 1.0]``. A value of ``0.0`` is glossy and
        ``1.0`` is rough.

        Examples
        --------
        Get the default roughness value.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.roughness
        0.5

        Visualize roughness at ``0.0``, ``0.5``, and ``1.0`` from left to right
        with metallic of ``0.5`` and physically based rendering.

        >>> from pyvista import examples
        >>> mesh = examples.download_bunny_coarse()
        >>> pl = pv.Plotter()
        >>> for i, roughness in enumerate([0.0, 0.5, 1.0]):
        ...     actor = pl.add_mesh(mesh.translate((0.35 * i, 0, 0)))
        ...     actor.prop.interpolation = 'pbr'
        ...     actor.prop.metallic = 0.5
        ...     actor.prop.roughness = roughness
        >>> pl.set_environment_texture(examples.download_sky_box_cube_map())
        >>> pl.camera_position = 'xy'
        >>> pl.camera.zoom('tight')
        >>> pl.show()

        """
        return self.GetRoughness()

    @roughness.setter
    def roughness(self, value: float) -> None:
        _check_roughness(value)
        self.SetRoughness(value)

    @property
    def interpolation(self) -> InterpolationType:  # numpydoc ignore=RT01
        """Return or set the method of shading.

        Defaults to :attr:`pyvista.plotting.themes._LightingConfig.interpolation`.

        One of the following options.

        * ``'Physically based rendering'`` - Physically based rendering.
        * ``'pbr'`` - Alias for Physically based rendering.
        * ``'Phong'`` - Phong shading.
        * ``'Gouraud'`` - Gouraud shading.
        * ``'Flat'`` - Flat Shading.

        This parameter is case insensitive.

        Examples
        --------
        Get the default interpolation and visualize it.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.interpolation
        <InterpolationType.FLAT: 0>
        >>> prop.plot()

        Visualize gouraud shading.

        >>> prop.interpolation = 'gouraud'
        >>> prop.plot()

        Visualize phong shading.

        >>> prop.interpolation = 'phong'
        >>> prop.plot()

        Visualize physically based rendering.

        >>> prop.interpolation = 'pbr'
        >>> prop.plot()

        """
        return InterpolationType.from_any(self.GetInterpolation())

    @interpolation.setter
    def interpolation(self, value: str | int | InterpolationType) -> None:
        value = InterpolationType.from_any(value).value
        if value == InterpolationType.PBR:
            self.SetInterpolationToPBR()
        else:
            self.SetInterpolation(value)

    @property
    def render_points_as_spheres(self) -> bool:  # numpydoc ignore=RT01
        """Return or set rendering points as spheres.

        Defaults to :attr:`pyvista.plotting.themes.Theme.render_points_as_spheres`.

        Requires representation style be set to ``'points'``.

        Examples
        --------
        Get the default point rendering and visualize it.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.render_points_as_spheres
        False
        >>> prop.style = 'points'
        >>> prop.point_size = 20
        >>> prop.plot()

        Visualize rendering points as spheres.

        >>> prop.render_points_as_spheres = True
        >>> prop.plot()

        """
        return self.GetRenderPointsAsSpheres()

    @render_points_as_spheres.setter
    def render_points_as_spheres(self, value: bool) -> None:
        self.SetRenderPointsAsSpheres(value)

    @property
    def render_lines_as_tubes(self) -> bool:  # numpydoc ignore=RT01
        """Return or set rendering lines as tubes.

        Defaults to :attr:`pyvista.plotting.themes.Theme.render_lines_as_tubes`.

        Requires lines in the scene, for example, with :attr:`style` set to ``'wireframe'`` or
        :attr:`show_edges` set to ``True``.

        See Also
        --------
        :ref:`create_truss_example`
            Example that uses ``render_lines_as_tubes``.

        Examples
        --------
        Get the default line rendering and visualize it.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.render_lines_as_tubes
        False
        >>> prop.show_edges = True
        >>> prop.line_width = 10
        >>> prop.edge_color = 'yellow'
        >>> prop.plot()

        Visualize rendering lines as tubes.

        >>> prop.render_lines_as_tubes = True
        >>> prop.plot()

        """
        return self.GetRenderLinesAsTubes()

    @render_lines_as_tubes.setter
    def render_lines_as_tubes(self, value: bool) -> None:
        self.SetRenderLinesAsTubes(value)

    @property
    def line_width(self) -> float:  # numpydoc ignore=RT01
        """Return or set the line width.

        Defaults to :attr:`pyvista.plotting.themes.Theme.line_width`.

        Property has range ``[0.0, inf)``. The width is expressed in screen
        units, so larger values draw thicker lines.

        Examples
        --------
        Get the default line width and visualize it.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.line_width
        1.0

        >>> prop.show_edges = True
        >>> prop.plot()

        Visualize a line width of ``5.0``.

        >>> prop.line_width = 5.0
        >>> prop.plot()

        Visualize a line width of ``10.0``.

        >>> prop.line_width = 10.0
        >>> prop.plot()

        """
        return self.GetLineWidth()

    @line_width.setter
    def line_width(self, value: float) -> None:
        _check_line_width(value)
        self.SetLineWidth(value)

    @property
    def point_size(self) -> float:  # numpydoc ignore=RT01
        """Return or set the point size.

        Defaults to :attr:`pyvista.plotting.themes.Theme.point_size`.

        This requires that the :attr:`style` be set to ``'points'``.

        Property has range ``[0.0, inf)``. The size is expressed in screen
        units, so larger values draw larger points.

        Examples
        --------
        .. autoopengraph_thumbnail:: 3

        Get the default point size and visualize it.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.point_size
        5.0
        >>> prop.style = 'points'
        >>> prop.plot()

        Visualize a point size of ``10.0``.

        >>> prop.point_size = 10.0
        >>> prop.plot()

        Visualize a point size of ``50.0``.

        >>> prop.point_size = 50.0
        >>> prop.plot()

        """
        return self.GetPointSize()

    @point_size.setter
    def point_size(self, new_size: float) -> None:
        _check_point_size(new_size)
        self.SetPointSize(new_size)

    @property
    def culling(self) -> str:  # numpydoc ignore=RT01
        """Return or set face culling.

        Does not render faces that are culled. This can be helpful for dense
        surface meshes, especially when edges are visible, but can cause flat
        meshes to be partially displayed. Defaults to ``'none'``.

        The setter accepts any of the following, and the getter returns
        ``'back'``, ``'front'`` or ``'none'``:

        * ``True``, ``'b'``, ``'back'``, ``'backface'`` - Enable backface culling
        * ``'f'``, ``'front'``, ``'frontface'`` - Enable frontface culling
        * ``False``, ``'none'`` - Disable both backface and frontface culling

        Examples
        --------
        Get the default culling value and visualize it.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.culling
        'none'


        >>> prop.plot()

        Visualize backface culling. This looks the same as the default culling
        ``'none'`` because the forward facing faces are already obscuring the
        back faces.

        >>> prop.culling = 'back'
        >>> prop.plot()

        Plot frontface culling. Here, the forward facing faces are hidden
        entirely.

        >>> prop.culling = 'front'
        >>> prop.plot()

        """
        if self.GetBackfaceCulling():
            return 'back'
        elif self.GetFrontfaceCulling():
            return 'front'
        return 'none'

    @culling.setter
    def culling(self, value: PropertyCullingOptions) -> None:
        if isinstance(value, str):
            value = value.lower()  # type: ignore[mypy:assignment, ty:invalid-assignment]

        if value in (True, 'b', 'back', 'backface'):
            try:
                self.BackfaceCullingOn()
                self.FrontfaceCullingOff()
            except AttributeError:  # pragma: no cover
                pass
        elif value in ('f', 'front', 'frontface'):
            try:
                self.FrontfaceCullingOn()
                self.BackfaceCullingOff()
            except AttributeError:  # pragma: no cover
                pass
        elif value in (False, 'none'):
            self.FrontfaceCullingOff()
            self.BackfaceCullingOff()
        else:
            msg = (  # type: ignore[mypy:unreachable]
                f'Invalid culling "{value}". Should be one of:\n'
                'True, "b", "back", "backface", "f", "front", "frontface", False, or "none"'
            )
            raise ValueError(msg)

    @property
    def ambient_color(self) -> Color:  # numpydoc ignore=RT01
        """Return or set the ambient color of this property.

        Either a string, RGB list, or hex color string. For example:
        ``color='white'``, ``color='w'``, ``color=[1.0, 1.0, 1.0]``, or
        ``color='#FFFFFF'``. Color will be overridden if scalars are
        specified.

        Examples
        --------
        Get the default ambient color and visualize it with ``ambient = 0.5``.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.ambient_color
        Color(name='light_blue', hex='#add8e6ff', opacity=255)

        >>> prop.ambient = 0.5
        >>> prop.plot()

        Visualize red ambient color.

        >>> prop.ambient_color = 'red'
        >>> prop.plot()

        """
        return Color(self.GetAmbientColor())

    @ambient_color.setter
    def ambient_color(self, value: ColorLike) -> None:
        self.SetAmbientColor(Color(value).float_rgb)

    @property
    def specular_color(self) -> Color:  # numpydoc ignore=RT01
        """Return or set the specular color of this property.

        Either a string, RGB list, or hex color string. For example:
        ``color='white'``, ``color='w'``, ``color=[1.0, 1.0, 1.0]``, or
        ``color='#FFFFFF'``.

        Examples
        --------
        Get the default specular color and visualize it with ``specular = 0.5`` and
        Phong shading.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.specular_color
        Color(name='light_blue', hex='#add8e6ff', opacity=255)

        >>> prop.specular = 0.5
        >>> prop.interpolation = 'phong'
        >>> prop.plot()

        Visualize red specular color.

        >>> prop.specular_color = 'red'
        >>> prop.plot()

        Visualize white specular color.

        >>> prop.specular_color = 'white'
        >>> prop.plot()

        """
        return Color(self.GetSpecularColor())

    @specular_color.setter
    def specular_color(self, value: ColorLike) -> None:
        self.SetSpecularColor(Color(value).float_rgb)

    @property
    def diffuse_color(self) -> Color:  # numpydoc ignore=RT01
        """Return or set the diffuse color of this property.

        Either a string, RGB list, or hex color string. For example:
        ``color='white'``, ``color='w'``, ``color=[1.0, 1.0, 1.0]``, or
        ``color='#FFFFFF'``.

        Examples
        --------
        Get the default diffuse color and visualize it with ``diffuse = 0.5``.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.ambient_color
        Color(name='light_blue', hex='#add8e6ff', opacity=255)

        >>> prop.diffuse = 0.5
        >>> prop.plot()

        Visualize red diffuse color.

        >>> prop.diffuse_color = 'red'
        >>> prop.plot()

        Visualize white diffuse color.

        >>> prop.diffuse_color = 'white'
        >>> prop.plot()

        """
        return Color(self.GetDiffuseColor())

    @diffuse_color.setter
    def diffuse_color(self, value: ColorLike) -> None:
        self.SetDiffuseColor(Color(value).float_rgb)

    @property
    def anisotropy(self) -> float:  # numpydoc ignore=RT01
        """Return or set the anisotropy coefficient.

        This value controls the anisotropy of the material (0.0 means
        isotropic). This requires that the :attr:`interpolation` be set
        to ``'Physically based rendering'``.

        For further details see `PBR Journey Part 2 : Anisotropy model with VTK
        <https://www.kitware.com/pbr-journey-part-2-anisotropy-model-with-vtk/>`_

        Property has range ``[0.0, 1.0]``. A value of ``0.0`` is isotropic and
        larger values stretch the highlight further along the anisotropy
        direction.

        Notes
        -----
        This attribute requires VTK v9.1.0 or newer.

        Examples
        --------
        Get the default anisotropy and visualize it with physically based rendering.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.anisotropy
        0.0

        >>> prop.interpolation = 'pbr'  # required
        >>> prop.plot()

        """
        if not hasattr(self, 'GetAnisotropy'):  # pragma: no cover
            msg = 'Anisotropy requires VTK v9.1.0 or newer.'
            raise VTKVersionError(msg)
        return self.GetAnisotropy()

    @anisotropy.setter
    def anisotropy(self, value: float) -> None:
        if not hasattr(self, 'SetAnisotropy'):  # pragma: no cover
            msg = 'Anisotropy requires VTK v9.1.0 or newer.'
            raise VTKVersionError(msg)
        _check_anisotropy(value)
        self.SetAnisotropy(value)

    @property
    def anisotropy_rotation(self) -> float:  # numpydoc ignore=RT01
        """Return or set the anisotropy rotation coefficient.

        This value controls the rotation of the direction of the anisotropy.
        This requires that the :attr:`interpolation` be set to
        ``'Physically based rendering'``.

        For further details see `PBR Journey Part 2 : Anisotropy model with VTK
        <https://www.kitware.com/pbr-journey-part-2-anisotropy-model-with-vtk/>`_

        Property has range ``[0.0, 1.0]``. A value of ``0.0`` applies no
        rotation and ``1.0`` turns the direction a full circle.

        .. versionadded:: 0.49

        Examples
        --------
        Get the default anisotropy rotation.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.anisotropy_rotation
        0.0

        Set the anisotropy rotation.

        >>> prop.anisotropy_rotation = 0.25
        >>> prop.anisotropy_rotation
        0.25

        """
        return self.GetAnisotropyRotation()

    @anisotropy_rotation.setter
    def anisotropy_rotation(self, value: float) -> None:
        _check_anisotropy_rotation(value)
        self.SetAnisotropyRotation(value)

    @property
    def index_of_refraction(self) -> float:  # numpydoc ignore=RT01
        """Return or set the index of refraction of the base layer.

        This value controls the amount of light reflected at normal incidence.
        This requires that the :attr:`interpolation` be set to
        ``'Physically based rendering'``.

        For further details see `PBR Journey Part 3 : Clear Coat Model with VTK
        <https://www.kitware.com/pbr-journey-part-3-clear-coat-model-with-vtk/>`_

        Property has range ``[1.0, inf)``. A value of ``1.0`` reflects no light
        at normal incidence and larger values reflect more.

        .. versionadded:: 0.49

        Examples
        --------
        Get the default index of refraction.

        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop.index_of_refraction
        1.5

        Set the index of refraction.

        >>> prop.index_of_refraction = 2.0
        >>> prop.index_of_refraction
        2.0

        """
        return self.GetBaseIOR()

    @index_of_refraction.setter
    def index_of_refraction(self, value: float) -> None:
        _check_index_of_refraction(value)
        self.SetBaseIOR(value)

    def plot(self, **kwargs) -> None:
        """Plot this property on the Stanford Bunny.

        This is useful for visualizing how this property would be applied to an
        actor.

        Parameters
        ----------
        **kwargs : dict, optional
            Keyword arguments for :class:`pyvista.Plotter`.

        Examples
        --------
        >>> import pyvista as pv
        >>> prop = pv.Property(
        ...     show_edges=True,
        ...     color='brown',
        ...     edge_color='blue',
        ...     line_width=4,
        ...     specular=1.0,
        ... )
        >>> prop.plot()

        """
        from pyvista import examples  # avoid circular import  # noqa: PLC0415

        before_close_callback = kwargs.pop('before_close_callback', None)

        pl = pv.Plotter(**kwargs)
        actor = pl.add_mesh(examples.download_bunny_coarse())
        actor.SetProperty(self)

        if self.interpolation == InterpolationType.PBR:
            cubemap = examples.download_sky_box_cube_map()
            pl.set_environment_texture(cubemap)

        pl.camera_position = 'xy'
        pl.show(before_close_callback=before_close_callback)

    def copy(self) -> Property:
        """Create a deep copy of this property.

        Returns
        -------
        pyvista.Property
            Deep copy of this property.

        Examples
        --------
        >>> import pyvista as pv
        >>> prop = pv.Property()
        >>> prop_copy = prop.copy()

        """
        new_prop = Property()
        new_prop.DeepCopy(self)
        return new_prop

    def __repr__(self) -> str:
        """Representation of this property."""
        props = [
            f'{type(self).__name__} ({hex(id(self))})',
        ]

        for attr in dir(self):
            if not attr.startswith('_') and attr[0].islower():
                name = ' '.join(attr.split('_')).capitalize() + ':'
                try:
                    value = getattr(self, attr)
                except (VTKVersionError, AttributeError):  # pragma:no cover
                    continue
                if callable(value):
                    continue
                if isinstance(value, str):
                    value = f'"{value}"'
                props.append(f'  {name:28s} {value}')

        return '\n'.join(props)
