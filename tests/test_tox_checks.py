"""Test :mod:`check_vtk_version`, which tox runs before the tests."""

from __future__ import annotations

from io import BytesIO
import sys

from packaging.version import Version
import pytest

import check_vtk_version


@pytest.mark.parametrize(
    ('env_name', 'expected'),
    [
        pytest.param('a-vtk_1.2.3-b', (1, 2, 3), id='patch'),
        pytest.param('a-vtk_1.2', (1, 2), id='series'),
        pytest.param('vtk_10.20', (10, 20), id='two-digits'),
        pytest.param('a-b', None, id='no-vtk-factor'),
        pytest.param('a-vtk_word', None, id='not-a-version'),
        pytest.param('a-notvtk_1.2', None, id='other-factor'),
    ],
)
def test_pinned_release(env_name, expected):
    """Only a ``vtk_<version>`` factor names a release."""
    assert check_vtk_version.pinned_release(env_name) == expected


@pytest.fixture
def run_check(monkeypatch):
    """Run the script as tox does, with a given VTK version installed."""

    def run(mode, installed, *args):
        version = None if installed is None else Version(installed)
        monkeypatch.setattr(check_vtk_version, '_installed', lambda: version)
        monkeypatch.setattr(sys, 'argv', ['check_vtk_version.py', mode, *args])
        check_vtk_version.main()

    return run


@pytest.mark.parametrize(
    ('env_name', 'installed'),
    [
        pytest.param('a-vtk_1.2.3', '1.2.3', id='patch'),
        pytest.param('a-vtk_1.2', '1.2.3', id='series'),
        pytest.param('a-vtk_1.2', '1.2.0rc1', id='series-prerelease'),
        pytest.param('a-vtk_word', '1.2.3', id='names-no-version'),
        pytest.param('a', None, id='names-no-version-not-installed'),
    ],
)
def test_check_pinned_passes(run_check, env_name, installed):
    """The check accepts the named version, and anything when the env names none."""
    run_check('pinned', installed, env_name)


@pytest.mark.parametrize(
    ('env_name', 'installed'),
    [
        pytest.param('a-vtk_1.2.3', '1.2.4', id='other-patch'),
        pytest.param('a-vtk_1.2', '1.3.0', id='other-series'),
        pytest.param('a-vtk_1.2', '1.20.0', id='prefix-of-other-series'),
        pytest.param('a-vtk_1.2', None, id='not-installed'),
    ],
)
def test_check_pinned_fails(run_check, env_name, installed):
    """The check fails when the installed VTK is not the one the env names."""
    match = rf'Expected VTK 1\.2.* the env name {env_name!r} .* but found {installed} instead'
    with pytest.raises(SystemExit, match=match):
        run_check('pinned', installed, env_name)


@pytest.fixture
def wheel_dir(tmp_path, monkeypatch):
    """Point ``VTK_WHEEL_DIR`` at a directory holding a wheel built by an earlier job."""
    (tmp_path / 'vtk-1.2.3.dev0-cp39-abi3-any.whl').touch()
    monkeypatch.setenv('VTK_WHEEL_DIR', str(tmp_path))
    return tmp_path


@pytest.mark.usefixtures('wheel_dir')
def test_check_local_passes(run_check):
    """The check accepts the version of the wheel in ``VTK_WHEEL_DIR``."""
    run_check('local', '1.2.3.dev0')


@pytest.mark.usefixtures('wheel_dir')
@pytest.mark.parametrize(
    'installed', ['1.2.3', '1.2.2', None], ids=['release', 'older', 'missing']
)
def test_check_local_fails(run_check, installed):
    """The check fails when the installed VTK is not the wheel in ``VTK_WHEEL_DIR``."""
    with pytest.raises(SystemExit, match=r'Expected the local VTK wheel \(1\.2\.3\.dev0\)'):
        run_check('local', installed)


def test_check_local_no_wheel(run_check, wheel_dir):
    """The check fails when ``VTK_WHEEL_DIR`` holds no VTK wheel."""
    next(wheel_dir.iterdir()).unlink()
    with pytest.raises(SystemExit, match='No VTK wheel found'):
        run_check('local', '1.2.3.dev0')


def test_check_dev_passes(run_check):
    """The check accepts a development build."""
    run_check('dev', '1.2.3.dev0')


@pytest.mark.parametrize(
    'installed', ['1.2.3', '1.2.3rc1', None], ids=['release', 'rc', 'missing']
)
def test_check_dev_fails(run_check, installed):
    """The check fails when the installed VTK is not a development build."""
    with pytest.raises(SystemExit, match='Expected a VTK development wheel'):
        run_check('dev', installed)


@pytest.fixture
def latest_release(monkeypatch):
    """Make PyPI report 1.2.3 as the newest VTK release."""
    response = b'{"info": {"version": "1.2.3"}}'
    monkeypatch.setattr(check_vtk_version, 'urlopen', lambda *_, **__: BytesIO(response))


@pytest.mark.usefixtures('latest_release')
@pytest.mark.parametrize('installed', ['1.2.3', '1.3.0.dev0'], ids=['latest', 'newer'])
def test_check_latest_passes(run_check, installed):
    """The check accepts the newest release on PyPI, or anything newer."""
    run_check('latest', installed)


@pytest.mark.usefixtures('latest_release')
@pytest.mark.parametrize('installed', ['1.2.2', None], ids=['older', 'missing'])
def test_check_latest_fails(run_check, installed):
    """The check fails when the installed VTK is older than the newest release on PyPI."""
    with pytest.raises(SystemExit, match=r'Expected the latest VTK release \(1\.2\.3\)'):
        run_check('latest', installed)
