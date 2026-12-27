"""Deprecated PyVista plugin for static type-checking with mypy."""

from __future__ import annotations

__all__: list[str] = ['promote_type']

import importlib.util
from typing import TYPE_CHECKING
from typing import TypeVar

from pyvista._version import _is_deprecation_due
from pyvista._warn_external import warn_external
from pyvista.core.errors import PyVistaDeprecationWarning

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable
    from typing import Any


_T = TypeVar('_T', bound=type)


def promote_type(*types: type[Any]) -> Callable[[_T], _T]:  # noqa: ARG001
    """Return a decorator that passes a class through unchanged.

    .. deprecated:: 0.50.0
        This decorator has no effect.

    Parameters
    ----------
    *types : type
        Unused.

    Returns
    -------
    Callable
        Decorated class.

    """
    # deprecated 0.50.0, convert to error in 0.53.0, remove 0.54.0
    if _is_deprecation_due((0, 53)):  # pragma: no cover
        msg = 'Convert this deprecation warning into an error.'
        raise RuntimeError(msg)
    if _is_deprecation_due((0, 54)):  # pragma: no cover
        msg = 'Remove the `pyvista.typing.mypy_plugin` module.'
        raise RuntimeError(msg)
    msg = (
        '`promote_type` and the `pyvista.typing.mypy_plugin` mypy plugin are deprecated '
        'and have no effect. Remove the plugin from the mypy configuration.'
    )
    warn_external(msg, PyVistaDeprecationWarning)
    return lambda obj: obj


if importlib.util.find_spec('mypy'):  # pragma: no cover
    from mypy.plugin import Plugin

    class _PyVistaPlugin(Plugin):
        """Mypy plugin with no hooks."""

    def plugin(version: str) -> type[_PyVistaPlugin]:  # noqa: ARG001
        """Entry-point for mypy."""
        return _PyVistaPlugin
