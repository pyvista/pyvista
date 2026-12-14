"""Test the tox ``commands_pre`` checks :mod:`check_vtk_version` and :mod:`check_pinned_group`."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
import sys

from packaging.version import Version
import pytest

import check_pinned_group
import check_vtk_version


@pytest.mark.parametrize(
    ('env_name', 'env_var', 'expected'),
    [
        pytest.param('py3.11-numpy_latest-vtk_9.3-cov-core', None, 'vtk==9.3.*', id='factor'),
        pytest.param('py3.14-vtk_10.12', None, 'vtk==10.12.*', id='factor-two-digits'),
        pytest.param('py3.12-vtk_9.5', 'vtk==9.4.2', 'vtk==9.5.*', id='factor-beats-variable'),
        pytest.param('py3.11-core', 'vtk==9.4.2', 'vtk==9.4.2', id='variable'),
        pytest.param('py3.11-core', '', None, id='empty-variable'),
        pytest.param('py3.11-core', None, None, id='unpinned'),
        pytest.param('py3.15-vtk_latest', None, None, id='latest-factor'),
        pytest.param('py3.13-vtk_dev-cov', None, None, id='dev-factor'),
        pytest.param('py3.13-vtk_cvista', None, None, id='cvista-factor'),
    ],
)
def test_pinned_requirement(monkeypatch, env_name, env_var, expected):
    """A ``vtk_<major>.<minor>`` factor wins, then ``TOX_VTK_REQUIREMENT``, else nothing."""
    if env_var is None:
        monkeypatch.delenv('TOX_VTK_REQUIREMENT', raising=False)
    else:
        monkeypatch.setenv('TOX_VTK_REQUIREMENT', env_var)
    assert check_vtk_version.pinned_requirement(env_name) == expected


@pytest.mark.parametrize(
    ('env_name', 'installed'),
    [
        pytest.param('py3.11-vtk_9.3', '9.3.1', id='series'),
        pytest.param('py3.14-vtk_9.7', '9.7.0rc1', id='series-prerelease'),
        pytest.param('py3.15-vtk_latest', '9.7.2', id='no-requirement'),
        pytest.param('py3.15', None, id='no-requirement-not-installed'),
    ],
)
def test_check_pinned_passes(monkeypatch, env_name, installed):
    """The check accepts any version in the requested series, or anything when none is asked."""
    monkeypatch.delenv('TOX_VTK_REQUIREMENT', raising=False)
    monkeypatch.setattr(sys, 'argv', ['check_vtk_version.py', 'pinned', env_name])
    check_vtk_version.check_pinned(None if installed is None else Version(installed))


@pytest.mark.parametrize(
    ('env_name', 'env_var', 'installed'),
    [
        pytest.param('py3.11-vtk_9.3', None, '9.7.2', id='newer-series'),
        pytest.param('py3.11-vtk_9.3', None, '9.30.0', id='prefix-of-other-series'),
        pytest.param('py3.11-vtk_9.3', None, None, id='not-installed'),
        pytest.param('py3.11', 'vtk==9.4.2', '9.4.1', id='variable-other-patch'),
    ],
)
def test_check_pinned_fails(monkeypatch, env_name, env_var, installed):
    """The check fails when the installed VTK is not the one the env asked for."""
    if env_var is None:
        monkeypatch.delenv('TOX_VTK_REQUIREMENT', raising=False)
    else:
        monkeypatch.setenv('TOX_VTK_REQUIREMENT', env_var)
    monkeypatch.setattr(sys, 'argv', ['check_vtk_version.py', 'pinned', env_name])
    with pytest.raises(SystemExit, match=r'Expected VTK ==9\.'):
        check_vtk_version.check_pinned(None if installed is None else Version(installed))


@pytest.fixture
def installed(monkeypatch):
    """Replace the installed distributions that :mod:`check_pinned_group` sees."""
    versions = {'inside': '1.4.9', 'outside': '2.0.0', 'pre': '1.5.0rc1', 'unmarked': '9.0'}

    def fake_version(name):
        try:
            return versions[name]
        except KeyError:
            raise PackageNotFoundError(name) from None

    monkeypatch.setattr(check_pinned_group, 'installed_version', fake_version)


@pytest.mark.usefixtures('installed')
@pytest.mark.parametrize(
    ('entry', 'expected'),
    [
        pytest.param('inside<1.5.0', [], id='inside-cap'),
        pytest.param('pre<2.0.0', [], id='prerelease-inside-cap'),
        pytest.param(
            'outside>=1.0,<1.5.0',
            ['outside 2.0.0 is installed, outside the pinned <1.5.0,>=1.0'],
            id='outside-cap',
        ),
        pytest.param(
            'absent<1.0',
            ['absent is not installed, but the pinned group requires it'],
            id='not-installed',
        ),
        pytest.param('unmarked<1.0; python_version < "3"', [], id='marker-false'),
        pytest.param(
            'unmarked<1.0; python_version >= "3"',
            ['unmarked 9.0 is installed, outside the pinned <1.0'],
            id='marker-true',
        ),
    ],
)
def test_pinned_group_violations(entry, expected):
    """Each entry is reported only when it applies here and is missing or outside its cap."""
    assert check_pinned_group.violations([entry]) == expected


@pytest.mark.usefixtures('installed')
def test_pinned_group_violations_reports_every_entry():
    """All violations are collected, not only the first."""
    assert len(check_pinned_group.violations(['outside<1.0', 'inside<2', 'absent'])) == 2
