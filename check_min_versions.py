"""Write and check the minimum versions that `pyproject.toml` declares.

A `deps_min` env installs two kinds of packages:

- each core dependency, and each one in the `all` extra, at exactly its minimum version, except
  those with an environment marker, such as the macOS-only `pyobjc-framework-Cocoa`
- everything else, such as test tools and indirect dependencies, at the newest version allowed

A new release of the second kind can therefore break the env without any change to PyVista.
If the release declares that it needs a newer version of the first kind, an older release is
installed instead. If it does not declare it, the tests fail and it needs an entry in
`UPPER_BOUNDS`.

`write` runs from toxfile.py before a `deps_min` env is installed, and `check` runs inside
the env afterwards, so a minimum that was not installed fails the run. `python` prints the
minimum Python version.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_version
from pathlib import Path
import sys
import tomllib

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

PYPROJECT = Path(__file__).parent / 'pyproject.toml'

# Packages whose newest releases do not work with one of the minimum versions, but do not say so.
# Each key is the bound to apply, and each value is the minimum version that needs it.
# They only apply to `deps_min` envs. To add one, find the newest release that still works.
# Once a minimum changes, update its entries, or remove them if the bound is not needed.
UPPER_BOUNDS = {
    'pyarrow<26': 'numpy==1.24.0',  # newer releases fail to import with NumPy 1
    'pyparsing<3.3': 'matplotlib==3.6.1',  # newer releases emit deprecation warnings
    'pytest<9.2': 'typing-extensions==4.11',  # newer releases need anyio>=4.15 to load its plugin
}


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


def minimum_python(project: dict) -> str:
    """Return the minimum Python version that ``requires-python`` declares."""
    for specifier in SpecifierSet(project['requires-python']):
        if specifier.operator == '>=':
            return specifier.version
    msg = 'No minimum version declared in pyproject.toml for: requires-python'
    raise SystemExit(msg)


def write(minimums: dict[str, str], path: Path) -> None:
    """Write a constraints file with each minimum version and the ``UPPER_BOUNDS``."""
    pins = [f'{name}=={version}' for name, version in minimums.items()]
    if outdated := sorted(set(UPPER_BOUNDS.values()) - set(pins)):
        msg = (
            f'UPPER_BOUNDS in {Path(__file__).name} has entries for old minimum versions: '
            f'{", ".join(outdated)}. Update each one, or remove it if the bound is not needed.'
        )
        raise SystemExit(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join([*pins, *UPPER_BOUNDS]) + '\n')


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
    project = tomllib.loads(PYPROJECT.read_text(encoding='utf-8'))['project']
    if sys.argv[1] == 'python':
        sys.stdout.write(f'{minimum_python(project)}\n')
    elif sys.argv[1] == 'write':
        write(minimum_versions(project), Path(sys.argv[2]))
    else:
        check(minimum_versions(project))


if __name__ == '__main__':
    main()
