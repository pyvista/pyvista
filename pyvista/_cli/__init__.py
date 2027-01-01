"""Command line initialization."""

from __future__ import annotations

from dataclasses import dataclass
import inspect

from .app import CLI_APP as CLI_APP
from .utils import HELP_FORMATTER


@dataclass(frozen=True, kw_only=True)
class _Command:
    """A subcommand, implemented by the function ``_<name>`` in the module ``<name>``."""

    name: str
    usage: str
    help: str


# cyclopts shows the help defined here in place of the command function's docstring.
# Subcommands are listed in this order in the help and error messages.
_COMMANDS = (
    _Command(
        name='plot',
        usage='PATH... [OPTIONS]',
        help='Plot one or more mesh files in an interactive window.',
    ),
    _Command(
        name='compare',
        usage='PATH... [OPTIONS]',
        help='Compare two or more mesh files side-by-side.',
    ),
    _Command(
        name='convert',
        usage='PATH-IN [PATH-IN...] PATH-OUT',
        help="""
        Convert one or more mesh files to another format.

        One or more inputs may be supplied, and glob patterns are expanded. When multiple
        inputs are given, the output must be an extension-only spec (``.xyz`` or
        ``dir/.xyz``) so each input's stem is reused. A bare ``.xyz`` writes the output
        adjacent to each input; ``dir/.xyz`` writes into the given ``dir``.

        MultiBlock files (``.vtm``/``.vtmb``) are paired on disk with a sibling sidecar
        directory (for example, ``parent.vtm`` -> ``parent/parent_0.vtp``). Pass the parent
        ``.vtm`` directly to convert a MultiBlock as a single output; a recursive glob
        like ``**/*`` may also pick up the sidecar children. When both a parent and its
        sidecar children appear in the input list the children are dropped automatically
        to preserve the 1:1 input/output mapping.
        """,
    ),
    _Command(
        name='validate',
        usage='PATH... [--fields FIELD...] [--exclude FIELD...]',
        help='Validate data, points, and cells for one or more mesh files.',
    ),
    _Command(
        name='report',
        usage='[ARGS]',
        help='Generate a PyVista software environment report.',
    ),
)

# Registering by import path defers importing a subcommand's module until cyclopts needs it.
for _sort_key, _command in enumerate(_COMMANDS):
    CLI_APP.command(
        f'{__name__}.{_command.name}:_{_command.name}',
        name=_command.name,
        sort_key=_sort_key,
        usage=f'Usage: [bold]{CLI_APP.name[0]} {_command.name} {_command.usage}',
        help_formatter=HELP_FORMATTER,
        help=inspect.cleandoc(_command.help),
    )
