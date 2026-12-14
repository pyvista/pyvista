"""Fail unless every installed package satisfies its cap in the `pinned` dependency group.

Standalone for the same reason as check_vtk_version.py: it runs as a commands_pre step.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_version
from pathlib import Path
import tomllib

from packaging.requirements import Requirement


def main() -> None:
    """Compare each installed package with its entry in the `pinned` group."""
    pyproject = Path(__file__).parent / 'pyproject.toml'
    pinned = tomllib.loads(pyproject.read_text(encoding='utf-8'))['dependency-groups']['pinned']
    failures = []
    for entry in pinned:
        req = Requirement(entry)
        if req.marker is not None and not req.marker.evaluate():
            continue
        try:
            installed = installed_version(req.name)
        except PackageNotFoundError:
            continue
        if not req.specifier.contains(installed, prereleases=True):
            failures.append(
                f'{req.name} {installed} is installed, outside the pinned {req.specifier}'
            )
    if failures:
        raise SystemExit('\n'.join(failures))


if __name__ == '__main__':
    main()
