"""Deprecated shim—use :mod:`trame_pyvista.jupyter` instead."""

from __future__ import annotations

from trame_pyvista.jupyter import EmbeddableWidget  # type: ignore[ty:import-not-found]
from trame_pyvista.jupyter import TrameJupyterServerDownError  # type: ignore[ty:import-not-found]
from trame_pyvista.jupyter import TrameServerDownError  # type: ignore[ty:import-not-found]
from trame_pyvista.jupyter import Widget  # type: ignore[ty:import-not-found]
from trame_pyvista.jupyter import build_url  # type: ignore[ty:import-not-found]
from trame_pyvista.jupyter import elegantly_launch  # type: ignore[ty:import-not-found]
from trame_pyvista.jupyter import initialize  # type: ignore[ty:import-not-found]
from trame_pyvista.jupyter import launch_server  # type: ignore[ty:import-not-found]
from trame_pyvista.jupyter import show_trame  # type: ignore[ty:import-not-found]

from pyvista._warn_external import warn_external
from pyvista.core.errors import PyVistaDeprecationWarning

warn_external(
    'pyvista.trame.jupyter is deprecated; import from trame_pyvista.jupyter instead.',
    PyVistaDeprecationWarning,
)

__all__ = [
    'EmbeddableWidget',
    'TrameJupyterServerDownError',
    'TrameServerDownError',
    'Widget',
    'build_url',
    'elegantly_launch',
    'initialize',
    'launch_server',
    'show_trame',
]
