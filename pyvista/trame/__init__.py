"""Deprecated shim—use :mod:`trame_pyvista` instead.

The Trame integration moved to the standalone ``trame-pyvista`` package
in PyVista 0.49. Importing from ``pyvista.trame`` is deprecated and
will be removed in a future release.
"""

from __future__ import annotations

from trame_pyvista import PyVistaLocalView  # type: ignore[ty:import-not-found]
from trame_pyvista import PyVistaRemoteLocalView  # type: ignore[ty:import-not-found]
from trame_pyvista import PyVistaRemoteView  # type: ignore[ty:import-not-found]
from trame_pyvista import elegantly_launch  # type: ignore[ty:import-not-found]
from trame_pyvista import launch_server  # type: ignore[ty:import-not-found]
from trame_pyvista import show_trame  # type: ignore[ty:import-not-found]
from trame_pyvista.ui import get_viewer  # type: ignore[ty:import-not-found]
from trame_pyvista.ui import plotter_ui  # type: ignore[ty:import-not-found]

from pyvista._warn_external import warn_external
from pyvista.core.errors import PyVistaDeprecationWarning

warn_external(
    'pyvista.trame is deprecated; import from trame_pyvista instead. '
    'Install via `pip install trame-pyvista`.',
    PyVistaDeprecationWarning,
)

__all__ = [
    'PyVistaLocalView',
    'PyVistaRemoteLocalView',
    'PyVistaRemoteView',
    'elegantly_launch',
    'get_viewer',
    'launch_server',
    'plotter_ui',
    'show_trame',
]
