from __future__ import annotations  # noqa: D100

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_version
import os
import re
import tomllib
from typing import TYPE_CHECKING

from packaging.requirements import Requirement
from tox.plugin import impl

if TYPE_CHECKING:
    from tox.config.sets import CoreConfigSet
    from tox.config.sets import EnvConfigSet
    from tox.session.state import State


def _vtk_requirement(env_name: str) -> str | None:
    """Return the vtk requirement that a `vtk_<major>.<minor>` factor of the env asks for."""
    for factor in env_name.split('-'):
        if m := re.fullmatch(r'vtk_(\d+\.\d+)', factor):
            return f'vtk=={m.group(1)}.*'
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
        try:
            installed = installed_version(req.name)
        except PackageNotFoundError:
            installed = None
        if installed is None or installed not in req.specifier:
            found = (
                f'{req.name} {installed} is installed' if installed else f'{req.name} is missing'
            )
            msg = f'{found}, but CI must run {req}. Install it with `pip install --group tox`.'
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
