"""Module responsible to build the cyclopts App object."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cyclopts import App
from cyclopts.help import ColumnSpec
from cyclopts.help import DefaultFormatter
from cyclopts.help import HelpEntry
from cyclopts.help import TableSpec
from rich.console import Console
from rich.text import Text

import pyvista as pv

if TYPE_CHECKING:
    from rich.console import ConsoleOptions

CLI_APP = App(
    name=pv.__name__,
    help_format='md',
    version=f'{pv.__name__} {pv.__version__}',
    help_on_error=True,
    console=Console(),
    result_action='return_value',
    help_formatter='default',
)


def default(entry: HelpEntry):  # noqa: ANN202
    """Return the entry's default value, or ``'-'`` when it has none.

    Parameters
    ----------
    entry : HelpEntry
        Help entry to read.

    Returns
    -------
    str
        Default value, or ``'-'`` when the entry has none.


    """
    return d if (d := entry.default) is not None else '-'


def names(entry: HelpEntry):  # noqa: ANN202
    """Return the styled option names, marked when the option is required.

    Parameters
    ----------
    entry : HelpEntry
        Help entry to read.

    Returns
    -------
    rich.text.Text
        Styled option names.


    """
    strings = (*entry.names, *entry.shorts)
    names = Text(' '.join(strings), style='cyan')
    return (Text('* ', style='red') + names) if entry.required else names


def description(entry: HelpEntry):  # noqa: ANN202
    """Return the entry's description.

    Parameters
    ----------
    entry : HelpEntry
        Help entry to read.

    Returns
    -------
    str
        Description of the entry.


    """
    return entry.description


class _PyvistaHelpFormatter(DefaultFormatter):
    """Help formatter which renders the usage line as plain text."""

    def render_usage(self, console: Console, options: ConsoleOptions, usage: str) -> None:  # noqa: ARG002
        """Render the usage line.

        Parameters
        ----------
        console : rich.console.Console
            Console to render to.

        options : rich.console.ConsoleOptions
            Console render options.

        usage : str
            Usage line to print.

        """
        if usage:  # pragma: no branch
            console.print(usage)


HELP_FORMATTER = _PyvistaHelpFormatter(
    table_spec=TableSpec(show_header=True),
    column_specs=(
        ColumnSpec(
            renderer=names,
            header='Option',
            header_style='bold purple',
            style='cyan',
        ),
        ColumnSpec(
            renderer=default,
            header='Default',
            style='bold',
            header_style='bold purple',
        ),
        ColumnSpec(
            renderer=description,
            header='Description',
            header_style='bold purple',
        ),
    ),
)
