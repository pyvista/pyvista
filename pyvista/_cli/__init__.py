"""Command line initialization."""

from __future__ import annotations

from .app import CLI_APP as CLI_APP
from .utils import HELP_FORMATTER

_CONVERT_HELP = """Convert one or more mesh files to another format.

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
"""

# Each subcommand is registered by import path, so its module is imported when it first runs.
# cyclopts shows the help registered here in place of the command function's docstring.
# The order sets each ``sort_key``, which orders the subcommands in the help and error messages.
_COMMANDS = {
    'plot': ('PATH... [OPTIONS]', 'Plot one or more mesh files in an interactive window.'),
    'compare': ('PATH... [OPTIONS]', 'Compare two or more mesh files side-by-side.'),
    'convert': ('PATH-IN [PATH-IN...] PATH-OUT', _CONVERT_HELP),
    'validate': (
        'PATH... [--fields FIELD...] [--exclude FIELD...]',
        'Validate data, points, and cells for one or more mesh files.',
    ),
    'report': ('[ARGS]', 'Generate a PyVista software environment report.'),
}
for _sort_key, (_name, (_usage, _help)) in enumerate(_COMMANDS.items()):
    CLI_APP.command(
        f'{__name__}.{_name}:_{_name}',
        name=_name,
        sort_key=_sort_key,
        usage=f'Usage: [bold]{CLI_APP.name[0]} {_name} {_usage}',
        help_formatter=HELP_FORMATTER,
        help=_help,
    )
