from __future__ import annotations  # noqa: D100

from importlib.metadata import version as installed_version
import os
import re
import tomllib
from typing import TYPE_CHECKING

from packaging.requirements import Requirement
from packaging.version import Version
from tox.plugin import impl

if TYPE_CHECKING:
    from tox.config.sets import CoreConfigSet
    from tox.config.sets import EnvConfigSet
    from tox.session.state import State


def _vtk_requirement(env_name: str) -> str | None:
    """Return the vtk requirement that a `vtk_<version>` factor of the env asks for."""
    for factor in env_name.split('-'):
        if m := re.fullmatch(r'vtk_(\d+\.\d+)(\.\d+)?', factor):
            return f'vtk=={m.group(1)}{m.group(2) or ".*"}'
    return None


def _get_ci_xdist_auto_workers() -> str:
    """Return a resource-aware worker count for heavy CI xdist jobs."""
    cpu_count = os.cpu_count() or 1
    return str(max(1, cpu_count // 2))


@impl
def tox_add_core_config(core_conf: CoreConfigSet, state: State) -> None:  # noqa: ARG001
    """Require the tox toolchain pinned in the `tox` dependency group on CI."""
    if os.environ.get('CI', 'false').lower() != 'true':
        return

    pyproject = core_conf['tox_root'] / 'pyproject.toml'
    pinned = tomllib.loads(pyproject.read_text(encoding='utf-8'))['dependency-groups']['tox']
    for entry in pinned:
        req = Requirement(entry)
        if (installed := installed_version(req.name)) not in req.specifier:
            msg = (
                f'{req.name} {installed} is installed, but CI must run {req}.'
                ' Install the toolchain with `pip install --group tox`.'
            )
            raise SystemExit(msg)


@impl
def tox_add_env_config(env_conf: EnvConfigSet, state: State) -> None:  # noqa: ARG001, D103
    if requirement := _vtk_requirement(env_conf.env_name):
        env_conf['set_env'].update({'TOX_VTK_REQUIREMENT': requirement})

    if os.environ.get('CI', 'false').lower() != 'true':
        return

    if env_conf.env_name == 'docs-build':
        env_conf['set_env'].update({'VTK_DEFAULT_OPENGL_WINDOW': 'vtkEGLRenderWindow'})
        return

    if env_conf.env_name == 'doctest-modules':
        if os.environ['RUNNER_OS'] == 'Linux':
            env_conf['set_env'].update(
                {'PYTEST_XDIST_AUTO_NUM_WORKERS': _get_ci_xdist_auto_workers()},
            )
        return

    # For plotting tests on Linux with vtk < 9.4, some segfaults have been spotted
    # See https://github.com/pyvista/pyvista/pull/7885#issuecomment-3263323390
    # Therefore, the "PARALLEL" env variable is updated
    if ('plotting' in env_conf.name) and os.environ['RUNNER_OS'] == 'Linux':
        # Test the vtk version from TOX_FACTOR env variable
        reg = re.compile('.*-vtk_(.*)$')
        if not (factor := os.environ.get('TOX_FACTOR')):
            return

        if not (m := re.match(reg, factor)):
            msg = 'The `TOX_FACTOR` env variable is malformed. Could not get the vtk version.'
            raise ValueError(msg)

        vtk_version = m.group(1)
        val = '-n4' if vtk_version == 'latest' or Version(vtk_version) >= Version('9.4.0') else ''

        updated = {'PARALLEL': val}
        env_conf['set_env'].update(updated)
