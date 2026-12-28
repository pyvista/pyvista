"""Deprecated shim—use :mod:`trame_pyvista.widgets` instead."""

from __future__ import annotations

from trame_pyvista.widgets import CLOSED_PLOTTER_ERROR  # type: ignore[ty:import-not-found]
from trame_pyvista.widgets import PyVistaLocalView  # type: ignore[ty:import-not-found]
from trame_pyvista.widgets import PyVistaRemoteLocalView  # type: ignore[ty:import-not-found]
from trame_pyvista.widgets import PyVistaRemoteView  # type: ignore[ty:import-not-found]
from trame_pyvista.widgets import _BasePyVistaView  # type: ignore[ty:import-not-found]
from trame_pyvista.widgets import get_server  # type: ignore[ty:import-not-found]

from pyvista._warn_external import warn_external
from pyvista.core.errors import PyVistaDeprecationWarning

warn_external(
    'pyvista.trame.views is deprecated; import from trame_pyvista.widgets instead.',
    PyVistaDeprecationWarning,
)

__all__ = [
    'CLOSED_PLOTTER_ERROR',
    'PyVistaLocalView',
    'PyVistaRemoteLocalView',
    'PyVistaRemoteView',
    '_BasePyVistaView',
    'get_server',
]
