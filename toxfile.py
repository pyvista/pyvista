from __future__ import annotations  # noqa: D100

import os
from pathlib import Path
import subprocess
import sys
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
    """Write the constraints that pin a `deps_min` env to the declared minimum versions."""
    if 'deps_min' not in tox_env.name.split('-'):
        return
    script = Path(__file__).parent / 'check_min_versions.py'
    constraints = Path(tox_env.conf['env_dir']) / 'min-constraints.txt'
    subprocess.run([sys.executable, str(script), 'write', str(constraints)], check=True)
