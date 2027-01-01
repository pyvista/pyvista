from __future__ import annotations  # noqa: D100

import os
from pathlib import Path
import subprocess
from typing import TYPE_CHECKING

from tox.plugin import impl

if TYPE_CHECKING:
    from tox.config.sets import EnvConfigSet
    from tox.session.state import State
    from tox.tox_env.api import ToxEnv


def _get_ci_xdist_auto_workers() -> str:
    """Return a resource-aware worker count for heavy CI xdist jobs."""
    cpu_count = os.cpu_count() or 1
    return str(max(1, cpu_count // 2))


@impl
def tox_add_env_config(env_conf: EnvConfigSet, state: State) -> None:  # noqa: ARG001, D103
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


@impl
def tox_on_install(tox_env: ToxEnv) -> None:
    """Pin the lowest supported version of every dependency for a `deps_min` env."""
    if 'deps_min' not in tox_env.name.split('-'):
        return
    constraints = Path(tox_env.conf['env_dir']) / 'min-constraints.txt'
    cmd = [tox_env.uv, 'pip', 'compile', 'pyproject.toml', '--extra', 'all', '--no-deps']  # type: ignore[attr-defined]
    cmd += ['--resolution', 'lowest-direct', '--python', str(tox_env.conf['env_python'])]
    subprocess.run(
        [*cmd, '--quiet', '-o', str(constraints)], cwd=tox_env.core['tox_root'], check=True
    )
