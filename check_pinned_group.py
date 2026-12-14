"""Fail unless every package in the `pinned` dependency group is installed within its cap.

Standalone for the same reason as check_vtk_version.py: it runs as a commands_pre step.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_version
from pathlib import Path
import tomllib

from packaging.requirements import Requirement


def violations(pinned: list[str]) -> list[str]:
    """Return one message per entry of the group that is missing or installed outside its cap."""
    found = []
    for entry in pinned:
        req = Requirement(entry)
        if req.marker is not None and not req.marker.evaluate():
            continue
        try:
            installed = installed_version(req.name)
        except PackageNotFoundError:
            found.append(f'{req.name} is not installed, but the pinned group requires it')
            continue
        if not req.specifier.contains(installed, prereleases=True):
            found.append(
                f'{req.name} {installed} is installed, outside the pinned {req.specifier}'
            )
    return found


def main() -> None:
    """Check the `pinned` group of the pyproject.toml next to this file."""
    pyproject = Path(__file__).parent / 'pyproject.toml'
    pinned = tomllib.loads(pyproject.read_text(encoding='utf-8'))['dependency-groups']['pinned']
    if found := violations(pinned):
        raise SystemExit('\n'.join(found))


if __name__ == '__main__':
    main()
