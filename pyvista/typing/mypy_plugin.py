"""PyVista plugin for static type-checking with mypy."""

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
    from typing import Self

    from mypy.plugin import ClassDefContext
    from mypy.types import Instance


_T = TypeVar('_T', bound=type)


def _warn_deprecated() -> None:
    """Warn that the mypy plugin is deprecated."""
    # deprecated 0.50.0, convert to error in 0.53.0, remove 0.54.0
    if _is_deprecation_due((0, 53)):  # pragma: no cover
        msg = 'Convert this deprecation warning into an error.'
        raise RuntimeError(msg)
    if _is_deprecation_due((0, 54)):  # pragma: no cover
        msg = 'Remove the `pyvista.typing.mypy_plugin` module.'
        raise RuntimeError(msg)
    msg = (
        '`promote_type` and the `pyvista.typing.mypy_plugin` mypy plugin are deprecated. '
        'PyVista is type-checker agnostic and no longer requires mypy.'
    )
    warn_external(msg, PyVistaDeprecationWarning)


def promote_type(*types: type[Any]) -> Callable[[_T], _T]:  # noqa: ARG001
    """Duck-type type-promotion decorator used by the mypy plugin.

    Apply this decorator to a class to promote its type statically.
    This tells ``mypy`` to treat the decorated class as though it's
    equivalent to another class.

    .. note::
        This decorator does nothing at runtime and merely passes the object through.

    .. deprecated:: 0.50.0
        This decorator and the mypy plugin are deprecated. PyVista is type-checker
        agnostic and no longer requires mypy.

    Parameters
    ----------
    *types : type
        Types to promote the class to. The types are only used statically by mypy.

    Returns
    -------
    Callable
        Decorated class.

    """
    _warn_deprecated()
    return lambda obj: obj


if importlib.util.find_spec('mypy'):  # pragma: no cover
    from mypy.nodes import CallExpr
    from mypy.nodes import NameExpr
    from mypy.nodes import RefExpr
    from mypy.plugin import Plugin

    def _promote_type_callback(ctx: ClassDefContext) -> None:
        """Apply the ``promote_type`` decorator.

        The decorated class is captured and promoted to the types provided
        by the decorator's arguments.
        """
        for decorator in ctx.cls.decorators:
            if isinstance(decorator, CallExpr):
                callee = decorator.callee
                if isinstance(callee, NameExpr):
                    name = callee.name
                    if name == promote_type.__name__:
                        decorated_type: Instance = ctx.api.named_type(ctx.cls.fullname)
                        args = decorator.args
                        for arg in args:
                            if isinstance(arg, RefExpr):
                                named_type: Instance = ctx.api.named_type(arg.fullname)
                                decorated_type.type._promote.append(named_type)

    class _PyVistaPlugin(Plugin):
        """Mypy plugin to enable static type promotions."""

        def get_class_decorator_hook(
            self: Self, fullname: str
        ) -> Callable[[ClassDefContext], None] | None:
            def _get_type_fullname(typ: Any) -> str:
                return f'{typ.__module__}.{typ.__qualname__}'

            if fullname == _get_type_fullname(promote_type):
                return _promote_type_callback
            return None

    def plugin(version: str) -> type[_PyVistaPlugin]:  # noqa: ARG001
        """Entry-point for mypy."""
        _warn_deprecated()
        return _PyVistaPlugin
