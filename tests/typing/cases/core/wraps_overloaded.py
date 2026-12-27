"""Typing cases for :func:`pyvista.core.utilities.misc._wraps_overloaded`."""

from __future__ import annotations

from typing import Literal
from typing import TypeVar
from typing import overload

from type_assert import assert_types

from pyvista.core.utilities.misc import _wraps_overloaded

_ItemT = TypeVar('_ItemT', bound='Item')


@overload
def _describe(item: _ItemT, *, as_text: Literal[False] = ...) -> _ItemT: ...
@overload
def _describe(item: _ItemT, *, as_text: Literal[True]) -> str: ...
def _describe(item: _ItemT, *, as_text: bool = False) -> _ItemT | str:
    """Return the item, or the name of its class as text."""
    return type(item).__name__ if as_text else item


class Item:
    """A class that forwards a method to an overloaded function."""

    @_wraps_overloaded(_describe)
    def describe(self, *args, **kwargs):
        """Wrap ``_describe``."""
        return _describe(self, *args, **kwargs)


class SubItem(Item):
    """A subclass that inherits the forwarding method."""


# The return type follows the overload and the class the method is called on
assert_types(Item().describe(), Item)
assert_types(SubItem().describe(), SubItem)
assert_types(SubItem().describe(as_text=False), SubItem)
assert_types(SubItem().describe(as_text=True), str)


# Never called; an ignore is reported as unused if its call ever type checks
def invalid_calls() -> None:  # pragma: no cover
    """Call the forwarding method with arguments that ``_describe`` rejects."""
    Item().describe(bogus=1)  # type: ignore[mypy:call-overload, ty:no-matching-overload]
    Item().describe(as_text='yes')  # type: ignore[mypy:call-overload, ty:no-matching-overload]
    Item().describe(1)  # type: ignore[mypy:call-overload, ty:no-matching-overload]
