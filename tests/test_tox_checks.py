"""Test the installed version checks that tox runs before the tests."""

from __future__ import annotations

import sys
import tomllib

from packaging.version import Version
import pytest

import check_min_versions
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


def _project(*dependencies, **extras):
    """Return a `[project]` table whose `all` extra includes every given extra."""
    included = f'self[{",".join(extras)}]' if extras else 'self'
    return {
        'dependencies': list(dependencies),
        'optional-dependencies': {**extras, 'all': [included]},
    }


def test_minimum_versions():
    """Core and `all` minimums are read, but not other extras or platform-specific ones."""
    project = _project(
        'a<3', 'a>=1.2', 'a!=1.5', 'b==4.0', 'c; sys_platform == "darwin"', x=['d[y]>=5']
    )
    project['optional-dependencies']['not-in-all'] = ['e>=6']
    assert check_min_versions.minimum_versions(project) == {'a': '1.2', 'b': '4.0', 'd': '5'}


def test_minimum_versions_declared():
    """Every dependency that is tested at its minimum declares one in ``pyproject.toml``."""
    text = check_min_versions.PYPROJECT.read_text(encoding='utf-8')
    assert check_min_versions.minimum_versions(tomllib.loads(text)['project'])


def test_minimum_versions_missing():
    """A dependency that declares no minimum is an error."""
    with pytest.raises(SystemExit, match=r'No minimum version declared .* for: b, d$'):
        check_min_versions.minimum_versions(_project('a>=1', 'b', x=['d<2']))


def test_minimum_python():
    """The lower bound of ``requires-python`` is read, wherever it is in the specifier."""
    assert check_min_versions.minimum_python({'requires-python': '<4,!=3.13.0,>=3.12'}) == '3.12'


def test_minimum_python_missing():
    """A ``requires-python`` with no lower bound is an error."""
    with pytest.raises(SystemExit, match=r'No minimum version declared .* requires-python$'):
        check_min_versions.minimum_python({'requires-python': '<4'})


def test_write_minimum_versions(tmp_path, monkeypatch):
    """The constraints file has each minimum version and the upper bounds."""
    monkeypatch.setattr(check_min_versions, 'UPPER_BOUNDS', {'e<2': 'a==1.2'})
    path = tmp_path / 'env' / 'constraints.txt'
    check_min_versions.write({'a': '1.2', 'b': '4.0'}, path)
    assert path.read_text() == 'a==1.2\nb==4.0\ne<2\n'


def test_write_outdated_upper_bound(tmp_path, monkeypatch):
    """An upper bound for a minimum version that has changed is an error."""
    monkeypatch.setattr(check_min_versions, 'UPPER_BOUNDS', {'e<2': 'a==1.2', 'f<3': 'b==4.0'})
    with pytest.raises(SystemExit, match=r'old minimum versions: a==1\.2\. Update'):
        check_min_versions.write({'a': '1.3', 'b': '4.0'}, tmp_path / 'constraints.txt')


def test_check_minimum_versions_passes(monkeypatch):
    """The check accepts a minimum written with fewer digits than the installed version."""
    monkeypatch.setattr(check_min_versions, 'installed_version', lambda _: '1.2.0')
    check_min_versions.check({'a': '1.2'})


def test_check_minimum_versions_fails(monkeypatch):
    """The check names each dependency that is newer than its minimum or not installed."""

    def installed_version(name):
        if name == 'missing':
            raise check_min_versions.PackageNotFoundError
        return '1.2'

    monkeypatch.setattr(check_min_versions, 'installed_version', installed_version)
    with pytest.raises(SystemExit, match=r'minimum version: newer, missing$'):
        check_min_versions.check({'a': '1.2', 'newer': '1.1', 'missing': '1.0'})
