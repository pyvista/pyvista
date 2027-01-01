"""Write and check the minimum versions that `pyproject.toml` declares.

`write` runs from toxfile.py before a `deps_min` env is installed, and `check` runs inside
the env afterwards, so a minimum that was not installed fails the run.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_version
from pathlib import Path
import sys
import tomllib

from packaging.requirements import Requirement
from packaging.version import Version

PYPROJECT = Path(__file__).parent / 'pyproject.toml'

# Newer releases reject the lowest numpy or warn under the lowest matplotlib
CAPS = ('pyarrow<26', 'pyparsing<3.3')


def declared_requirements(project: dict) -> list[Requirement]:
    """Return the core requirements and those of every extra that `all` includes."""
    extras = project['optional-dependencies']
    requirements = list(project['dependencies'])
    for included in extras['all']:
        for extra in sorted(Requirement(included).extras):
            requirements += extras[extra]
    return [Requirement(requirement) for requirement in requirements]


def minimum_versions(project: dict) -> dict[str, str]:
    """Return the minimum version of each dependency that has no environment marker."""
    minimums: dict[str, str | None] = {}
    for requirement in declared_requirements(project):
        if requirement.marker is not None:
            continue
        minimums.setdefault(requirement.name, None)
        for specifier in requirement.specifier:
            if specifier.operator in ('>=', '=='):
                minimums[requirement.name] = specifier.version
    if missing := [name for name, version in minimums.items() if version is None]:
        msg = f'No minimum version declared in pyproject.toml for: {", ".join(missing)}'
        raise SystemExit(msg)
    return {name: version for name, version in minimums.items() if version is not None}


def write(minimums: dict[str, str], path: Path) -> None:
    """Write a constraints file that pins each dependency to its minimum and adds ``CAPS``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pins = [f'{name}=={version}' for name, version in minimums.items()]
    path.write_text('\n'.join([*pins, *CAPS]) + '\n')


def check(minimums: dict[str, str]) -> None:
    """Require every dependency to be installed at exactly its minimum."""
    wrong = []
    for name, minimum in minimums.items():
        try:
            installed = installed_version(name)
        except PackageNotFoundError:
            installed = None
        sys.stdout.write(f'{name}: minimum {minimum}, installed {installed}\n')
        if installed is None or Version(installed) != Version(minimum):
            wrong.append(name)
    if wrong:
        msg = f'Not installed at the declared minimum version: {", ".join(wrong)}'
        raise SystemExit(msg)


def main() -> None:
    """Run the mode named by the first argument."""
    minimums = minimum_versions(tomllib.loads(PYPROJECT.read_text(encoding='utf-8'))['project'])
    if sys.argv[1] == 'write':
        write(minimums, Path(sys.argv[2]))
    else:
        check(minimums)


if __name__ == '__main__':
    main()
