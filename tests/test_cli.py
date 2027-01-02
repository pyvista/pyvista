from __future__ import annotations

import functools
from importlib.metadata import version
import importlib.util
import inspect
import itertools
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import textwrap
from typing import TYPE_CHECKING
from typing import Any
from typing import get_args
import warnings

import numpy as np
from packaging.version import Version
import pytest
from pytest_cases import case
from pytest_cases import filters
from pytest_cases import fixture
from pytest_cases import get_case_tags
from pytest_cases import parametrize
from pytest_cases import parametrize_with_cases
from rich.console import Console

import pyvista as pv
from pyvista import examples
from pyvista.__main__ import CLI_APP
from pyvista.__main__ import main
from pyvista._cli.compare import _compare as cli_compare
from pyvista._cli.plot import _plot as cli_plot
from pyvista.core.filters.data_object import _LiteralMeshValidationFields
from tests.core.test_dataobject_filters import _add_vtk_array

if TYPE_CHECKING:
    from collections.abc import Callable
    from unittest.mock import MagicMock

    from pytest_cases.case_parametrizer_new import Case
    from pytest_mock import MockerFixture

needs_pyvista_zstd = pytest.mark.skipif(
    importlib.util.find_spec('pyvista_zstd') is None,
    reason='pyvista-zstd is not installed (registers the .pv extension)',
)

CYCLOPTS_5 = Version(version('cyclopts')) >= Version('5.0.0')
USAGE_ERROR_CODE = 2 if CYCLOPTS_5 else 1
needs_cyclopts_5 = pytest.mark.skipif(
    not CYCLOPTS_5, reason='cyclopts 4 words and wraps its messages differently'
)

COMMANDS_WITH_PATHS = [  # Commands that accept positional-only path or paths
    'convert',
    'validate',
    'plot',
]
COMMANDS_WITHOUT_KWARGS = [  # Commands which do not have generic **kwargs in signature
    'report',
    'convert',
    'validate',
]


def capture_out_err(capsys: pytest.CaptureFixture):
    read = capsys.readouterr()
    return read.out, read.err


@pytest.fixture
def patch_app_console(monkeypatch: pytest.MonkeyPatch):
    Console_ = functools.partial(
        Console,
        width=70,
        force_terminal=False,
        highlight=False,
        color_system=None,
        legacy_windows=False,
    )
    monkeypatch.setattr(CLI_APP, 'console', Console_(stderr=False))
    monkeypatch.setattr(CLI_APP, 'error_console', Console_(stderr=True))
    monkeypatch.setattr(CLI_APP, 'help_format', 'plaintext')


@pytest.fixture
def patch_app_console_color(monkeypatch: pytest.MonkeyPatch):
    Console_ = functools.partial(
        Console,
        width=70,
        highlight=True,
        force_terminal=True,
        color_system='standard',
        legacy_windows=False,
    )
    monkeypatch.setattr(CLI_APP, 'console', Console_(stderr=False))
    monkeypatch.setattr(CLI_APP, 'error_console', Console_(stderr=True))
    monkeypatch.setattr(CLI_APP, 'help_format', 'plaintext')


@pytest.mark.parametrize('args', [[], ''])
@pytest.mark.usefixtures('patch_app_console')
def test_no_input(args, capsys: pytest.CaptureFixture):
    main(args)

    expected = textwrap.dedent(
        """\
        Usage: pyvista COMMAND

        ╭─ Commands ─────────────────────────────────────────────────────────╮
        │ plot         Plot one or more mesh files in an interactive window. │
        │ compare      Compare two or more mesh files side-by-side.          │
        │ convert      Convert one or more mesh files to another format.     │
        │ validate     Validate data, points, and cells for one or more mesh │
        │              files.                                                │
        │ report       Generate a PyVista software environment report.       │
        │ --help (-h)  Display this message and exit.                        │
        │ --version    Display application version.                          │
        ╰────────────────────────────────────────────────────────────────────╯
        """
    )
    out, err = capture_out_err(capsys)
    assert out == expected
    assert err == ''


@pytest.mark.usefixtures('patch_app_console')
def test_invalid_command(capsys: pytest.CaptureFixture):
    expected = textwrap.dedent(
        """\
    Usage: pyvista COMMAND

    ╭─ Commands ─────────────────────────────────────────────────────────╮
    │ plot         Plot one or more mesh files in an interactive window. │
    │ compare      Compare two or more mesh files side-by-side.          │
    │ convert      Convert one or more mesh files to another format.     │
    │ validate     Validate data, points, and cells for one or more mesh │
    │              files.                                                │
    │ report       Generate a PyVista software environment report.       │
    │ --help (-h)  Display this message and exit.                        │
    │ --version    Display application version.                          │
    ╰────────────────────────────────────────────────────────────────────╯
    ╭─ Error ────────────────────────────────────────────────────────────╮
    │ Unknown command "foo". Available commands: plot, compare, convert, │
    │ validate, report.                                                  │
    ╰────────────────────────────────────────────────────────────────────╯
    """
    )
    with pytest.raises(SystemExit) as e:
        main('foo')
    assert e.value.code == USAGE_ERROR_CODE
    out, err = capture_out_err(capsys)
    assert out == ''
    assert err == expected


@needs_cyclopts_5
@pytest.mark.usefixtures('patch_app_console')
@pytest.mark.parametrize('command', COMMANDS_WITHOUT_KWARGS)
def test_command_bad_kwarg(capsys: pytest.CaptureFixture, command: str):
    expected = textwrap.dedent(
        """\
    ╭─ Error ────────────────────────────────────────────────────────────╮
    │ Unknown option: --foo=1.                                           │
    ╰────────────────────────────────────────────────────────────────────╯
    """
    )
    with pytest.raises(SystemExit) as e:
        main(f'{command} --foo=1')
    assert e.value.code == 2
    out, err = capture_out_err(capsys)
    assert out == ''
    actual = '\n'.join(err.split('\n')[-4:])
    assert actual == expected


@needs_cyclopts_5
@pytest.mark.usefixtures('patch_app_console')
@pytest.mark.parametrize('command', COMMANDS_WITH_PATHS)
def test_command_paths_required(capsys: pytest.CaptureFixture, command):
    with pytest.raises(SystemExit) as e:
        main(f'{command}')
    assert e.value.code == 2
    out, err = capture_out_err(capsys)
    expected = f'Command "{command}" parameter PATHS requires an argument'
    actual = '\n'.join(err.split('\n')[-3:])
    assert expected in actual
    assert out == ''


@pytest.fixture
def mock_report(mocker: MockerFixture):
    return mocker.patch('pyvista._cli.report.Report')


class CasesReport:
    def case_empty(self):
        return '', (), {}

    @parametrize(downloads=['True', 'yes', 'y', 'true'])
    @parametrize(sort=['True', 'yes', 'y', 'true'])
    def case_kw_bool(self, downloads, sort):
        return f'--downloads={downloads} --sort={sort}', (), dict(downloads=True, sort=True)

    @parametrize(downloads=['False', 'no', 'n', 'false'])
    @parametrize(sort=['False', 'no', 'n', 'false'])
    def case_kw_bool_no(self, downloads, sort):
        return f'--downloads={downloads} --sort={sort}', (), dict(downloads=False, sort=False)

    def case_bool(self):
        return '--downloads --sort', (), dict(downloads=True, sort=True)

    def case_no_bool(self):
        return '--no-downloads --no-sort', (), dict(downloads=False, sort=False)

    def case_env_vars(self):
        return '--env-vars', (), dict(env_vars=True)

    def case_additional(self):
        return '--additional "foo"', (['foo'],), {}

    def case_additional_multiple_kw(self):
        return '--additional "foo" --additional "bar"', (['foo', 'bar'],), {}

    def case_additional_multiple_args(self):
        return '"foo" "bar"', (['foo', 'bar'],), {}

    def case_additional_ncol(self):
        return '"foo" --ncol 2', (['foo'],), dict(ncol=2)

    def case_additional_textwidth(self):
        # `textwidth` is keyword whereas `additional` is positional since inspect.BoundArguments
        # enforces it
        return '"foo" --text-width 100', (['foo'],), dict(text_width=100)


@parametrize_with_cases('tokens, expected_args, expected_kwargs', cases=CasesReport)
def test_report_called(
    tokens: str,
    expected_args: tuple,
    expected_kwargs: dict,
    mock_report: MagicMock,
):
    """Test that the Report class is called with the expected arguments."""
    main(f'report {tokens}')
    mock_report.assert_called_once_with(*expected_args, **expected_kwargs)


class CasesConvert:
    """CLI argument parsing cases for ``convert``."""

    def case_new_ext(self):
        return 'ant.ply new.vtp', 'new.vtp'

    def case_same_ext(self):
        return 'ant.ply ant.ply', 'ant.ply'

    def case_dir(self):
        return 'ant.ply foo/new.vtp', 'foo/new.vtp'

    def case_nested_dir(self):
        return 'ant.ply foo/bar/new.vtp', 'foo/bar/new.vtp'

    def case_wildcard_ext(self):
        return 'ant.ply .vtp', 'ant.vtp'

    def case_wildcard_dir(self):
        return 'ant.ply bar/.vtp', 'bar/ant.vtp'


@pytest.fixture
def tmp_example_dir(tmp_path):
    """Change cwd to tmp_path for the duration of the test."""
    old_cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        yield tmp_path
    finally:
        os.chdir(old_cwd)


@pytest.fixture
def tmp_ant_file(tmp_example_dir):
    src = Path(examples.antfile)
    dst = tmp_example_dir / src.name
    shutil.copy(src, dst)
    return dst


@pytest.fixture
def tmp_cow_file_invalid(tmp_example_dir):
    src = Path(examples.download_cow(load=False))
    # Need to save as vtk, not vtp, since XML reader doesn't like invalid arrays
    dst = tmp_example_dir / Path(src.name).with_suffix('.vtk')

    # Modify mesh
    cow = pv.read(src).cast_to_unstructured_grid()
    # Add invalid points
    # Make sure we have a single invalid point (nan) and multiple invalid points (unused)
    # since the messages differ for singular vs plural
    cow.points = np.append(cow.points, [[np.nan, 0, 0], [0, 0, 0]], axis=0)

    # Add invalid arrays, singular point array but multiple cell arrays
    _add_vtk_array(cow, 'foo', range(cow.n_points + 1), association='point')
    _add_vtk_array(cow, 'bar', range(cow.n_cells + 1), association='cell')
    _add_vtk_array(cow, 'baz', range(cow.n_cells - 1), association='cell')

    cow.save(dst)
    return dst


@pytest.fixture
def tmp_ant_file_invalid_multiblock(tmp_ant_file):
    out = tmp_ant_file.with_suffix('.vtm')
    mesh = pv.read(tmp_ant_file)
    mesh.points = np.append(mesh.points, [[np.nan, 0, 0], [0, 0, 0]], axis=0)
    mesh.cast_to_multiblock().save(out)
    return out


@parametrize_with_cases('tokens, expected_file', cases=CasesConvert)
def test_convert_called(tokens, expected_file, tmp_ant_file):  # noqa: ARG001
    main(shlex.split(f'convert {tokens}', posix=True))
    assert Path(expected_file).is_file()


@pytest.mark.usefixtures('patch_app_console')
def test_convert_dir_only_error(tmp_ant_file: Path, capsys: pytest.CaptureFixture):
    with pytest.raises(SystemExit) as e:
        main(f'convert {str(tmp_ant_file)!r} {str(tmp_ant_file.parent)!r}')

    out, err = capture_out_err(capsys)
    assert out == ''
    assert '╭─ PyVista Error ─' in err, err
    assert 'Output file must have a file extension.' in err, err
    assert e.value.code == 1


@pytest.mark.usefixtures('patch_app_console')
def test_convert_file_not_found(capsys: pytest.CaptureFixture):
    file_in = 'missing.vtp'
    with pytest.raises(SystemExit) as e:
        main(f'convert {file_in} .ply')
    out, err = capture_out_err(capsys)
    assert out == ''
    assert '╭─ PyVista Error ─' in err, err
    assert f'1 file not found: {file_in}' in err, err
    assert e.value.code == 1


@pytest.mark.skip_vtk_output_check(
    reason='the empty file is handed to whichever reader its suffix selects'
)
@pytest.mark.usefixtures('patch_app_console')
def test_convert_read_error(tmp_path: Path, capsys: pytest.CaptureFixture):
    # Create a dummy .vtp file with empty contents
    name = 'dummy.vtp'
    file_in = tmp_path / name
    file_in.write_text('')
    assert file_in.is_file()

    with pytest.raises(SystemExit) as e:
        main(f'convert {str(file_in)!r} .ply')

    out, err = capture_out_err(capsys)
    assert out == ''
    assert '╭─ PyVista Error ─' in err, err
    assert 'Path is not readable by PyVista:' in err, err
    assert name in err, err
    assert e.value.code == 1


@pytest.mark.usefixtures('patch_app_console')
def test_convert_read_error_keeps_install_hint(
    tmp_path: Path, capsys: pytest.CaptureFixture, mocker: MockerFixture
):
    """An ImportError names the package to install, so it must reach the console intact."""
    file_in = tmp_path / 'dummy.pv'
    file_in.write_text('')
    message = 'Needs `pyvista-zstd`.\npip install pyvista[io]'
    mocker.patch.object(pv, 'read', side_effect=ImportError(message))

    with pytest.raises(SystemExit) as e:
        main(f'convert {str(file_in)!r} .ply')

    out, err = capture_out_err(capsys)
    assert out == ''
    assert 'Path is not readable by PyVista:' not in err, err
    assert 'Needs `pyvista-zstd`.' in err, err
    # Square brackets are rich markup, so an unescaped extra would vanish from the panel.
    assert 'pip install pyvista[io]' in err, err
    assert e.value.code == 1


@pytest.mark.usefixtures('patch_app_console')
def test_convert_multiple_inputs(tmp_example_dir, tmp_ant_file: Path):
    second = tmp_example_dir / 'ant2.ply'
    shutil.copy(tmp_ant_file, second)
    main(shlex.split(f'convert {tmp_ant_file.name} {second.name} .vtp'))
    assert (tmp_example_dir / 'ant.vtp').is_file()
    assert (tmp_example_dir / 'ant2.vtp').is_file()


@pytest.mark.usefixtures('patch_app_console')
def test_convert_multiple_inputs_subdir(tmp_example_dir, tmp_ant_file: Path):
    second = tmp_example_dir / 'ant2.ply'
    shutil.copy(tmp_ant_file, second)
    main(shlex.split(f'convert {tmp_ant_file.name} {second.name} out/.vtp'))
    assert (tmp_example_dir / 'out' / 'ant.vtp').is_file()
    assert (tmp_example_dir / 'out' / 'ant2.vtp').is_file()


@pytest.mark.usefixtures('patch_app_console')
def test_convert_glob(tmp_example_dir, tmp_ant_file: Path):
    second = tmp_example_dir / 'ant2.ply'
    shutil.copy(tmp_ant_file, second)
    main(shlex.split("convert '*.ply' .vtp"))
    assert (tmp_example_dir / 'ant.vtp').is_file()
    assert (tmp_example_dir / 'ant2.vtp').is_file()


@pytest.mark.usefixtures('patch_app_console')
@pytest.mark.parametrize('command', COMMANDS_WITH_PATHS)
@pytest.mark.parametrize('glob_style', ['shell', 'python'])
@pytest.mark.needs_vtk_version(9, 4, reason='shell convert crashes parallel workers')
def test_command_glob(
    tmp_example_dir,
    tmp_ant_file: Path,
    capsys: pytest.CaptureFixture,
    command: str,
    glob_style: str,
):
    """Globbing should work with both shell expansion and Python expansion."""
    second = tmp_example_dir / 'ant2.ply'
    shutil.copy(tmp_ant_file, second)
    pattern = '*.ply'
    if glob_style == 'python':
        # Encapsulate in a string so the shell does not expand it
        # Instead, the CLI code will glob the string
        pattern = f'{pattern!r}'
    command_str = f'{command} {pattern}'
    if command == 'convert':
        command_str += ' .vtp'
    if glob_style == 'shell':
        # No string -> shell does the globbing
        assert "'" not in command_str
        assert '"' not in command_str
    else:
        # As a string -> Python does the globbing
        assert "'" in command_str or '"' in command_str

    main(shlex.split(command_str))
    out, err = capture_out_err(capsys)
    assert out == ''
    assert 'Error' not in err


@pytest.mark.usefixtures('patch_app_console')
def test_convert_glob_subdir_writes_adjacent(tmp_example_dir, tmp_ant_file: Path):
    """Bare ``.ext`` output places each converted file next to its input."""
    sub = tmp_example_dir / 'sub'
    sub.mkdir()
    first = sub / 'a.ply'
    second = sub / 'b.ply'
    shutil.copy(tmp_ant_file, first)
    shutil.copy(tmp_ant_file, second)
    main(shlex.split("convert 'sub/*.ply' .vtp"))
    assert (sub / 'a.vtp').is_file()
    assert (sub / 'b.vtp').is_file()
    assert not (tmp_example_dir / 'a.vtp').exists()
    assert not (tmp_example_dir / 'b.vtp').exists()


@pytest.mark.usefixtures('patch_app_console', 'tmp_example_dir')
def test_convert_glob_no_match(capsys: pytest.CaptureFixture):
    with pytest.raises(SystemExit) as e:
        main(shlex.split("convert '*.nosuchext' .vtp"))
    out, err = capture_out_err(capsys)
    assert out == ''
    assert '╭─ PyVista Error ─' in err, err
    assert '1 file not found: *.nosuchext' in err, err
    assert e.value.code == 1


@needs_pyvista_zstd
@pytest.mark.usefixtures('patch_app_console')
@pytest.mark.parametrize('command', ['convert', 'plot', 'validate'])
@pytest.mark.parametrize('n_children', [2, 6])
@pytest.mark.needs_vtk_version(9, 4, reason='crashes parallel workers')
def test_multiblock_drops_sidecar_children(
    tmp_example_dir: Path, capsys: pytest.CaptureFixture, command: str, n_children: int
):
    """A parent ``.vtm`` paired with its sidecar children must be converted 1:1.

    Saving a ``MultiBlock`` writes ``parent.vtm`` plus a ``parent/`` sidecar directory
    holding each child block. A recursive glob would pick up the children and convert
    them individually; the converter should drop them and convert only the parent.
    """
    blocks = [pv.Sphere(), pv.Cube()]
    if n_children == 6:
        blocks.extend([pv.Cone(), pv.Arrow(), pv.Disc(), pv.Icosphere()])

    inner = pv.MultiBlock(blocks)
    assert inner.n_blocks == n_children
    inner.save(tmp_example_dir / 'm.vtm')
    sidecar = tmp_example_dir / 'm'
    assert sidecar.is_dir()
    children = sorted(sidecar.glob('*.vtp'))
    assert len(children) == n_children

    output_token = '.pv' if command == 'convert' else ''
    child_tokens = ' '.join(
        f'{child.relative_to(tmp_example_dir).as_posix()!r}' for child in children
    )
    main(shlex.split(f'{command} m.vtm {child_tokens} {output_token}'))

    out, err = capture_out_err(capsys)
    assert out == ''
    assert f'Skipping {n_children} files inside MultiBlock sidecar directories: ' in err, err
    assert 'm/m_0.vtp,' in err, err
    if n_children == 2:
        assert 'm/m_1.vtp\n' in err, err
    else:
        assert 'm/m_1.vtp, m/m_2.vtp, m/m_3.vtp, m/m_4.vtp, ... (1 more)' in err, err
    if output_token:
        # Only the parent is converted — children stay untouched
        assert (tmp_example_dir / 'm.pv').is_file()
        assert not (sidecar / 'm_0.pv').exists()
        assert not (sidecar / 'm_1.pv').exists()


@needs_pyvista_zstd
@pytest.mark.usefixtures('patch_app_console')
def test_convert_multiblock_keeps_orphan_children(tmp_example_dir: Path):
    """Children inside an unrelated directory are not filtered when no parent is present."""
    sub = tmp_example_dir / 'm'
    sub.mkdir()
    pv.Sphere().save(sub / 'm_0.vtp')
    pv.Cube().save(sub / 'm_1.vtp')
    main(shlex.split("convert 'm/*.vtp' .pv"))
    assert (sub / 'm_0.pv').is_file()
    assert (sub / 'm_1.pv').is_file()


@pytest.mark.usefixtures('patch_app_console')
def test_convert_multiple_inputs_named_output_error(
    tmp_example_dir,
    tmp_ant_file: Path,
    capsys: pytest.CaptureFixture,
):
    second = tmp_example_dir / 'ant2.ply'
    shutil.copy(tmp_ant_file, second)
    with pytest.raises(SystemExit) as e:
        main(shlex.split(f'convert {tmp_ant_file.name} {second.name} out.vtp'))
    out, err = capture_out_err(capsys)
    assert out == ''
    assert '╭─ PyVista Error ─' in err, err
    assert 'Cannot write 2 inputs to a single named output' in err, err
    assert e.value.code == 1


@pytest.mark.usefixtures('patch_app_console')
def test_convert_too_few_args(capsys: pytest.CaptureFixture):
    with pytest.raises(SystemExit) as e:
        main('convert only-one.ply')
    out, err = capture_out_err(capsys)
    assert out == ''
    assert '╭─ PyVista Error ─' in err, err
    assert 'convert requires at least one input file and an output spec.' in err, err
    assert e.value.code == 1


@pytest.mark.usefixtures('patch_app_console')
def test_convert_save_error(tmp_ant_file: Path, capsys: pytest.CaptureFixture):
    invalid_suffix = '.foo'
    output_path = tmp_ant_file.with_suffix(invalid_suffix)
    with pytest.raises(SystemExit) as e:
        main(f'convert {str(tmp_ant_file)!r} {str(output_path)!r}')

    out, err = capture_out_err(capsys)
    assert out == ''
    assert '╭─ PyVista Error ─' in err, err
    assert 'Failed to save output file: ' in err, err
    # Rich's 70-col box may wrap a long pytest-xdist tmp path mid-name,
    # inserting whitespace and ``│`` column separators inside the name. Flatten
    # both before the substring check so the assertion is wrap-agnostic.
    flat = ''.join(err.split()).replace('│', '')
    assert output_path.name in flat, err
    assert 'Invalid file extension' in err, err
    assert e.value.code == 1


@pytest.mark.usefixtures('patch_app_console')
def test_convert_help(capsys: pytest.CaptureFixture):
    main('convert --help')

    out, err = capture_out_err(capsys)
    assert err == ''
    assert 'Usage: pyvista convert PATH-IN [PATH-IN...] PATH-OUT' in out, out
    assert 'Convert one or more mesh files to another format.' in out, out
    assert 'glob patterns are expanded' in out, out
    assert 'MultiBlock files' in out, out
    assert 'sidecar' in out, out


@pytest.mark.usefixtures('patch_app_console')
@pytest.mark.parametrize(
    ('download', 'in_ext', 'out_ext'),
    [
        (examples.download_brain_atlas_with_sides, '.nii.gz', '.vti'),
        pytest.param(
            examples.download_parallel_exodus,
            '.e.4.0',
            '.vtm',
        ),
    ],
)
@pytest.mark.skipif(sys.version_info < (3, 12), reason='Flaky issue with dataset loader')
def test_convert_compound_extension(
    tmp_example_dir: Path, download: Callable, in_ext: str, out_ext: str
):
    """Compound extensions like .nii.gz are correctly stripped from the input stem
    and replaced with the target extension."""

    src = Path(download(load=False))
    dst = tmp_example_dir / src.name
    shutil.copy(src, dst)
    main(shlex.split(f'convert {str(dst)!r} {out_ext}'))
    # stem should be bare, extension replaced
    assert (tmp_example_dir / f'{dst.name[: -len(in_ext)]}{out_ext}').is_file()


@pytest.mark.usefixtures('patch_app_console')
def test_convert_compound_extension_collision(tmp_example_dir: Path):
    """Collision renaming with .nii.gz inputs produces foo_1.vti, not foo.nii_1.vti."""
    src = Path(examples.download_brain_atlas_with_sides(load=False))
    bare = src.name[: -len('.nii.gz')]
    # Two different input filenames that share the same bare stem -> collision on output
    dst_gz = tmp_example_dir / f'{bare}.nii.gz'
    dst_nii = tmp_example_dir / f'{bare}.nii'
    shutil.copy(src, dst_gz)
    shutil.copy(src, dst_nii)
    main(shlex.split(f'convert {str(dst_gz)!r} {str(dst_nii)!r} out/.vti --resolve-collisions'))
    assert (tmp_example_dir / 'out' / f'{bare}.vti').is_file()
    assert (tmp_example_dir / 'out' / f'{bare}_1.vti').is_file()
    assert not (tmp_example_dir / 'out' / f'{bare}.nii_1.vti').exists()


@pytest.mark.usefixtures('patch_app_console')
def test_validate(tmp_ant_file: Path, capsys: pytest.CaptureFixture):
    main(f'validate {str(tmp_ant_file)!r}')
    out, err = capture_out_err(capsys)
    assert out == ''
    expected = "PolyData mesh 'ant.ply' is valid!\n"
    assert err == expected

    # Test multiple files
    tmp_ant_file2 = tmp_ant_file.with_stem(tmp_ant_file.stem + '2')
    shutil.copy2(tmp_ant_file, tmp_ant_file2)
    main(f'validate {str(tmp_ant_file)!r} {str(tmp_ant_file2)!r}')
    out, err = capture_out_err(capsys)
    assert out == ''
    expected = (
        'Validating ant2.ply ━━━━━━━━━━━━━━━━━━━━━━━━━━ 2/2 • 0:00:00 < 0:00:00\n'
        'All 2 meshes are valid.\n'
    )
    assert err == expected

    main(f'validate {str(tmp_ant_file)!r} --report')
    out, err = capture_out_err(capsys)
    assert err == ''
    expected = (
        'Mesh Validation Report\n'
        '━━━━━━━━━━━━━━━━━━━━━━\n'
        'Mesh info:\n'
        "    Name           : 'ant.ply'\n"
        '    Type           : PolyData\n'
        '    N Points       : 486\n'
        '    N Cells        : 912\n'
        '    Cell types     : {TRIANGLE}\n'
        'Report summary:\n'
        '    Is valid       : True\n'
        '    Invalid fields : ()\n'
    )
    assert out == expected

    main(f'validate {str(tmp_ant_file)!r} --report message')
    out, err = capture_out_err(capsys)
    assert err == ''
    assert out == expected

    main(f'validate {str(tmp_ant_file)!r} --report fields')
    out, err = capture_out_err(capsys)
    assert err == ''
    expected = (
        'Mesh Validation Report\n'
        '━━━━━━━━━━━━━━━━━━━━━━\n'
        'Mesh info:\n'
        "    Name                     : 'ant.ply'\n"
        '    Type                     : PolyData\n'
        '    N Points                 : 486\n'
        '    N Cells                  : 912\n'
        '    Cell types               : {TRIANGLE}\n'
        'Report summary:\n'
        '    Is valid                 : True\n'
        '    Invalid fields           : ()\n'
        'Invalid data arrays:\n'
        '    Cell data wrong length   : []\n'
        '    Point data wrong length  : []\n'
        'Invalid point ids:\n'
        '    Non-finite points        : []\n'
        '    Unused points            : []\n'
        'Invalid cell ids:\n'
        '    Coincident points        : []\n'
        '    Degenerate faces         : []\n'
        '    Intersecting edges       : []\n'
        '    Intersecting faces       : []\n'
        '    Invalid point references : []\n'
        '    Inverted faces           : []\n'
        '    Negative size            : []\n'
        '    Non-contiguous edges     : []\n'
        '    Non-convex               : []\n'
        '    Non-planar faces         : []\n'
        '    Wrong number of points   : []\n'
        '    Zero size                : []\n'
    )
    assert out == expected


@pytest.mark.needs_vtk_version(9, 6, 0, reason='planarity tol is new to 9.6')
@pytest.mark.usefixtures('patch_app_console')
def test_validate_tolerance(tmp_ant_file: Path, capsys: pytest.CaptureFixture):
    main(
        f'validate {str(tmp_ant_file)!r} '
        f'--tolerance 1e-4 '
        f'--size-tolerance 1e-4 '
        f'--planarity-tolerance 0.2'
    )
    out, err = capture_out_err(capsys)
    assert err == ''
    expected = (
        "PolyData mesh 'ant.ply' is not valid:\n"
        ' ▪ Mesh has 20 TRIANGLE cells with zero area. Invalid cell ids: [423, \n'
        '424, 426, 427, 428, 513, ...]\n'
    )
    assert out == expected


@pytest.mark.usefixtures('patch_app_console')
def test_validate_invalid_mesh(
    tmp_cow_file_invalid: Path,
    tmp_ant_file_invalid_multiblock: Path,
    capsys: pytest.CaptureFixture,
):
    main(f'validate {str(tmp_cow_file_invalid)!r}')
    out, err = capture_out_err(capsys)
    assert err == ''
    expected = (
        "UnstructuredGrid mesh 'cow.vtk' is not valid:\n"
        ' ▪ Mesh has 1 point array with incorrect length (length must be 2905).\n'
        "Invalid array: 'foo' (2906)\n"
        ' ▪ Mesh has 2 cell arrays with incorrect length (length must be 3263).\n'
        "Invalid arrays: 'bar' (3264), 'baz' (3262)\n"
        ' ▪ Mesh has 2 unused points not referenced by any cell. Invalid point \n'
        'ids: [2903, 2904]\n'
        ' ▪ Mesh has 1 non-finite point. Invalid point id: [2903]\n'
        ' ▪ Mesh has 3 non-convex QUAD cells. Invalid cell ids: [1013, 1532, \n'
        '3250]\n'
    )
    assert out == expected

    main(f'validate {str(tmp_ant_file_invalid_multiblock)!r}')
    out, err = capture_out_err(capsys)
    assert err == ''
    expected = (
        "MultiBlock mesh 'ant.vtm' is not valid:\n"
        " ▸ Block id 0 'Block-00' PolyData mesh is not valid:\n"
        '   ▪ Mesh has 2 unused points not referenced by any cell. Invalid \n'
        'point ids: [486, 487]\n'
        '   ▪ Mesh has 1 non-finite point. Invalid point id: [486]\n'
    )
    assert out == expected

    main(f'validate {str(tmp_ant_file_invalid_multiblock)!r} --report')
    out, err = capture_out_err(capsys)
    assert err == ''
    expected = (
        'Mesh Validation Report\n'
        '━━━━━━━━━━━━━━━━━━━━━━\n'
        'Mesh info:\n'
        "    Name               : 'ant.vtm'\n"
        '    Type               : MultiBlock\n'
        '    N Blocks           : 1\n'
        'Report summary:\n'
        '    Is valid           : False\n'
        "    Invalid fields (2) : ('non_finite_points', 'unused_points')\n"
        'Error message:\n'
        "    MultiBlock mesh 'ant.vtm' is not valid:\n"
        "     ▸ Block id 0 'Block-00' PolyData mesh is not valid:\n"
        '       ▪ Mesh has 2 unused points not referenced by any cell. Invalid \n'
        'point ids: [486, 487]\n'
        '       ▪ Mesh has 1 non-finite point. Invalid point id: [486]\n'
    )
    assert out == expected


@pytest.mark.usefixtures('patch_app_console_color')
def test_validate_color(tmp_cow_file_invalid: Path, capsys: pytest.CaptureFixture):
    b = '\x1b[1m'  # bold
    _ = '\x1b[0m'  # reset
    m = '\x1b[35m'  # magenta
    cb = '\x1b[1;36m'  # cyan bold
    y = '\x1b[33m'  # yellow
    g = '\x1b[32m'  # green
    r = '\x1b[31m'  # red
    rib = '\x1b[3;91m'  # red italic bright

    main(f'validate {str(tmp_cow_file_invalid)!r}')
    out, err = capture_out_err(capsys)
    assert err == ''
    expected = (
        f"{m}UnstructuredGrid{_} mesh {g}'cow.vtk'{_} is not valid:\n"
        f' ▪ Mesh has {cb}1{_} point array with {r}incorrect length{_} '
        f'{b}({_}length must be {cb}2905{_}{b}){_}.\n'
        f"Invalid array: {g}'foo'{_} {b}({_}{cb}2906{_}{b}){_}\n"
        f' ▪ Mesh has {cb}2{_} cell arrays with {r}incorrect length{_} '
        f'{b}({_}length must be {cb}3263{_}{b}){_}.\n'
        f"Invalid arrays: {g}'bar'{_} "
        f"{b}({_}{cb}3264{_}{b}){_}, {g}'baz'{_} "
        f'{b}({_}{cb}3262{_}{b}){_}\n'
        f' ▪ Mesh has {cb}2{_} {r}unused point{_}{r}s{_} not referenced by any cell. '
        f'Invalid point \nids: {b}[{_}{cb}2903{_}, {cb}2904{_}{b}]{_}\n'
        f' ▪ Mesh has {cb}1{_} {r}non-finite point{_}. '
        f'Invalid point id: {b}[{_}{cb}2903{_}{b}]{_}\n'
        f' ▪ Mesh has {cb}3{_} {r}non-convex{_} {y}QUAD{_} cells. '
        f'Invalid cell ids: {b}[{_}{cb}1013{_}, {cb}1532{_}, \n{cb}3250{_}{b}]{_}\n'
    )
    assert out == expected

    main(f'validate {str(tmp_cow_file_invalid)!r} --report message')
    out, err = capture_out_err(capsys)
    assert err == ''

    expected = (
        f'{b}Mesh Validation Report{_}\n'
        '━━━━━━━━━━━━━━━━━━━━━━\n'
        f'{b}Mesh info:{_}\n'
        f"    Name               : {g}'cow.vtk'{_}\n"
        f'    Type               : {m}UnstructuredGrid{_}\n'
        f'    N Points           : {cb}2905{_}\n'
        f'    N Cells            : {cb}3263{_}\n'
        f'    Cell types         : {b}{{{_}{y}TRIANGLE{_}, {y}POLYGON{_}, {y}QUAD{_}{b}}}{_}\n'
        f'{b}Report summary:{_}\n'
        f'    Is valid           : {rib}False{_}\n'
        f'    Invalid fields {b}({_}{cb}5{_}{b}){_} : '
        f"{b}({_}{g}'cell_data_wrong_length'{_}, \n"
        f"{g}'point_data_wrong_length'{_}, {g}'non_finite_points'{_}, "
        f"{g}'unused_points'{_}, \n"
        f"{g}'non_convex'{_}{b}){_}\n"
        f'{b}Error message:{_}\n'
        f"    {m}UnstructuredGrid{_} mesh {g}'cow.vtk'{_} is not valid:\n"
        f'     ▪ Mesh has {cb}1{_} point array with {r}incorrect length{_} '
        f'{b}({_}length must be \n'
        f"{cb}2905{_}{b}){_}. Invalid array: {g}'foo'{_} "
        f'{b}({_}{cb}2906{_}{b}){_}\n'
        f'     ▪ Mesh has {cb}2{_} cell arrays with {r}incorrect length{_} '
        f'{b}({_}length must be \n'
        f"{cb}3263{_}{b}){_}. Invalid arrays: {g}'bar'{_} "
        f"{b}({_}{cb}3264{_}{b}){_}, {g}'baz'{_} "
        f'{b}({_}{cb}3262{_}{b}){_}\n'
        f'     ▪ Mesh has {cb}2{_} {r}unused point{_}{r}s{_} not referenced by any cell. '
        f'Invalid \npoint ids: {b}[{_}{cb}2903{_}, {cb}2904{_}{b}]{_}\n'
        f'     ▪ Mesh has {cb}1{_} {r}non-finite point{_}. '
        f'Invalid point id: {b}[{_}{cb}2903{_}{b}]{_}\n'
        f'     ▪ Mesh has {cb}3{_} {r}non-convex{_} {y}QUAD{_} cells. '
        f'Invalid cell ids: {b}[{_}{cb}1013{_}, \n'
        f'{cb}1532{_}, {cb}3250{_}{b}]{_}\n'
    )
    assert out == expected

    main(f'validate {str(tmp_cow_file_invalid)!r} --report fields')
    out, err = capture_out_err(capsys)
    assert err == ''

    expected = (
        f'{b}Mesh Validation Report{_}\n'
        '━━━━━━━━━━━━━━━━━━━━━━\n'
        f'{b}Mesh info:{_}\n'
        f"    Name                        : {g}'cow.vtk'{_}\n"
        f'    Type                        : {m}UnstructuredGrid{_}\n'
        f'    N Points                    : {cb}2905{_}\n'
        f'    N Cells                     : {cb}3263{_}\n'
        f'    Cell types                  : '
        f'{b}{{{_}{y}TRIANGLE{_}, {y}POLYGON{_}, {y}QUAD{_}{b}}}{_}\n'
        f'{b}Report summary:{_}\n'
        f'    Is valid                    : {rib}False{_}\n'
        f'    Invalid fields {b}({_}{cb}5{_}{b}){_}          : '
        f"{b}({_}{g}'cell_data_wrong_length'{_}, \n"
        f"{g}'point_data_wrong_length'{_}, {g}'non_finite_points'{_}, "
        f"{g}'unused_points'{_}, \n"
        f"{g}'non_convex'{_}{b}){_}\n"
        f'{b}Invalid data arrays:{_}\n'
        f'    {r}Cell data wrong length{_} '
        f'{b}({_}{cb}2{_}{b}){_}  : '
        f"{b}[{_}{g}'bar'{_}, {g}'baz'{_}{b}]{_}\n"
        f'    {r}Point data wrong length{_} '
        f'{b}({_}{cb}1{_}{b}){_} : '
        f"{b}[{_}{g}'foo'{_}{b}]{_}\n"
        f'{b}Invalid point ids:{_}\n'
        f'    {r}Non-finite points{_} '
        f'{b}({_}{cb}1{_}{b}){_}       : '
        f'{b}[{_}{cb}2903{_}{b}]{_}\n'
        f'    {r}Unused points{_} '
        f'{b}({_}{cb}2{_}{b}){_}           : '
        f'{b}[{_}{cb}2903{_}, {cb}2904{_}{b}]{_}\n'
        f'{b}Invalid cell ids:{_}\n'
        f'    Coincident points           : {b}[{_}{b}]{_}\n'
        f'    Degenerate faces            : {b}[{_}{b}]{_}\n'
        f'    Intersecting edges          : {b}[{_}{b}]{_}\n'
        f'    Intersecting faces          : {b}[{_}{b}]{_}\n'
        f'    Invalid point references    : {b}[{_}{b}]{_}\n'
        f'    Inverted faces              : {b}[{_}{b}]{_}\n'
        f'    Negative size               : {b}[{_}{b}]{_}\n'
        f'    Non-contiguous edges        : {b}[{_}{b}]{_}\n'
        f'    {r}Non-convex{_} '
        f'{b}({_}{cb}3{_}{b}){_}              : '
        f'{b}[{_}{cb}1013{_}, {cb}1532{_}, {cb}3250{_}{b}]{_}\n'
        f'    Non-planar faces            : {b}[{_}{b}]{_}\n'
        f'    Wrong number of points      : {b}[{_}{b}]{_}\n'
        f'    Zero size                   : {b}[{_}{b}]{_}\n'
    )
    assert out == expected


@pytest.mark.usefixtures('patch_app_console')
def test_validate_invalid_args(tmp_ant_file: Path, capsys: pytest.CaptureFixture):
    command = f'validate {str(tmp_ant_file)!r} --report foo'
    with pytest.raises(SystemExit) as e:
        main(command)
    out, err = capture_out_err(capsys)
    assert out == ''
    message = (
        '╭─ Error ────────────────────────────────────────────────────────────╮\n'
        "│ Invalid value for --report: expected one of 'fields', 'message' or │\n"
        "│ no value. Got 'foo'.                                               │\n"
        '╰────────────────────────────────────────────────────────────────────╯\n'
    )
    assert message in err
    assert e.value.code == USAGE_ERROR_CODE

    with pytest.raises(SystemExit) as e:
        main(command + ' bar')
    out, err = capture_out_err(capsys)
    assert out == ''
    message = (
        '╭─ Error ────────────────────────────────────────────────────────────╮\n'
        '│ Invalid value for --report: accepts 0 or 1 arguments. Got 2.       │\n'
        '╰────────────────────────────────────────────────────────────────────╯\n'
    )
    assert message in err
    assert e.value.code == USAGE_ERROR_CODE


@needs_cyclopts_5
@pytest.mark.usefixtures('patch_app_console')
def test_validate_help(capsys: pytest.CaptureFixture):
    main('validate --help')
    out, err = capture_out_err(capsys)
    assert err == ''
    usage = (
        'Usage: pyvista validate PATH... [--fields FIELD...] [--exclude \n'
        'FIELD...]\n'
        '\n'
        'Validate data, points, and cells for one or more mesh files.\n'
    )
    assert usage in out, out

    assert '│ *       -' in out, out
    assert 'Mesh(es) to validate.' in out, out

    assert '│ --fields -f            -' in out, out
    assert 'Fields to validate.' in out, out

    assert '│ --exclude -e           -' in out, out
    assert 'Fields to exclude' in out, out

    assert '│ --tolerance            -' in out, out
    assert 'Fields to exclude' in out, out

    assert '│ --planarity-tolerance  -' in out, out
    assert 'Allowed relative distance' in out, out

    assert '│ --size-tolerance       -' in out, out
    assert 'Value used for evaluating' in out, out

    assert '│ --report               -' in out, out
    assert 'Show report.' in out, out


@needs_cyclopts_5
@pytest.mark.usefixtures('patch_app_console')
def test_validate_invalid_field(tmp_ant_file: Path, capsys: pytest.CaptureFixture):
    with pytest.raises(SystemExit) as e:
        main(f'validate {str(tmp_ant_file)!r} --fields foo')

    out, err = capture_out_err(capsys)
    assert out == ''
    expected = (
        '╭─ Error ────────────────────────────────────────────────────────────╮\n'
        '│ Invalid value for --fields: unable to convert "foo" into           │\n'
        '│ Literal[cell_data_wrong_length,                                    │\n'
        '│ point_data_wrong_length]|Literal[non_finite_points,                │\n'
        '│ unused_points]|Literal[coincident_points, degenerate_faces,        │\n'
        '│ intersecting_edges, intersecting_faces, invalid_point_references,  │\n'
        '│ inverted_faces, negative_size, non_contiguous_edges, non_convex,   │\n'
        '│ non_planar_faces, wrong_number_of_points, zero_size]|Literal[data, │\n'
        '│ points, cells]|Literal[memory_safe].                               │\n'
        '╰────────────────────────────────────────────────────────────────────╯\n'
    )
    assert expected in err, err
    assert e.value.code == 2


@pytest.mark.usefixtures('patch_app_console')
def test_validate_pyvista_error(tmp_ant_file: Path, capsys: pytest.CaptureFixture):
    with pytest.raises(SystemExit) as e:
        main(f'validate {str(tmp_ant_file)!r} -f points -e cells')

    out, err = capture_out_err(capsys)
    assert out == ''
    assert '╭─ PyVista Error ─' in err, err
    assert '│ Failed to validate PolyData mesh read from path' in err, err
    assert "│ Excluded field 'cells' must be a subset of the validation fields." in err, err
    assert e.value.code == 1


@pytest.mark.skip_windows  # file path issues
@pytest.mark.parametrize(
    'field',
    itertools.chain.from_iterable(get_args(arg) for arg in get_args(_LiteralMeshValidationFields)),
)
def test_validate_fields(tmp_ant_file, field, capsys: pytest.CaptureFixture):
    # Test that all fields specified in the annotations work
    main(f'validate {tmp_ant_file!s} -f {field}')

    out, err = capture_out_err(capsys)
    assert out == ''
    assert 'is valid' in err

    # Test that all fields are documented
    main(f'validate {tmp_ant_file!s} --help')
    out, err = capture_out_err(capsys)
    assert err == ''
    if f'• {field}:' not in out:  # pragma: no cover -- failure path
        pytest.fail(f'Field {field} is missing from the validate CLI help documentation.')

    # Discard captured output to clean up test output
    _, _ = capture_out_err(capsys)


@pytest.fixture
def mock_plotter(mocker: MockerFixture):
    return mocker.patch.object(pv, 'Plotter')


@pytest.fixture
def mock_plot(mocker: MockerFixture):
    return mocker.patch.object(pv, 'plot')


@pytest.fixture
def mock_pv_read(mocker: MockerFixture):
    return mocker.patch.object(pv, 'read')


@pytest.fixture
def mock_add_mesh(mock_plotter: MagicMock):
    return mock_plotter().add_mesh


@pytest.fixture
def mock_add_volume(mock_plotter: MagicMock):
    return mock_plotter().add_volume


# CLI-only parameters that have no explicit counterpart in pv.plot
_CLI_ONLY_PARAMS = {'skip_unreadable', 'paths', 'static'}


@fixture
def missing_plot_arguments():
    """Argument names in the ``pyvista.plot`` signature which are intentionally
    removed from the ``pv.cli.plot._plot`` function.
    """
    return {
        'jupyter_backend',
        'return_viewer',
        'return_img',
        'jupyter_kwargs',
        'notebook',
        'before_close_callback',  # a callable, which the command line cannot pass
        'var_item',  # intentionally renamed to 'paths' in the CLI
    }


@fixture
def default_plot_kwargs(missing_plot_arguments: set[str]) -> dict[str, Any]:
    """Default arguments of ``pyvista.plot``."""
    params = inspect.signature(pv.plot).parameters
    return {
        p: v.default
        for p, v in params.items()
        if (p not in missing_plot_arguments)
        and (v.kind != v.VAR_KEYWORD)
        and v.default is not v.empty
    }


def test_plot_cli_synced(missing_plot_arguments: set[str]):
    """
    Since the ``pyvista plot`` CLI exposes a subset of the original ``pyvista.plot`` arguments,
    any changes made in the signature of ``pyvista.plot`` must be synced (or not) in the
    ``pyvista plot`` CLI.

    This test will fail if any:
    - argument names
    - default values
    - type annotations

    are different between those functions.
    """
    plot_sig = inspect.signature(pv.plot)
    plot_params = set(plot_sig.parameters.keys())
    cli_sig = inspect.signature(cli_plot)
    cli_params = set(cli_sig.parameters.keys())

    diff = plot_params - cli_params - missing_plot_arguments
    assert diff == set(), (
        f'Found unexpected differences {diff} in the CLI plot signature arguments'
    )

    # 'var_item' is intentionally renamed to 'paths' in the CLI
    assert 'paths' in cli_params
    assert 'var_item' in plot_params

    # Test the parameters defaults
    cli_defaults = {
        name: p.default for name, p in cli_sig.parameters.items() if name not in _CLI_ONLY_PARAMS
    }
    plot_defaults = {name: plot_sig.parameters[name].default for name in cli_defaults}
    assert cli_defaults == plot_defaults

    # Test the parameters annotations

    # Need to import some types such that inspect eval them using locals()
    from collections.abc import Callable  # noqa: F401
    from typing import Literal  # noqa: F401

    from pyvista import Plotter  # noqa: F401
    from pyvista.jupyter import JupyterBackendOptions  # noqa: F401
    from pyvista.plotting._typing import CameraPositionOptions  # noqa: F401
    from pyvista.plotting._typing import ColorLike  # noqa: F401
    from pyvista.plotting._typing import PlottableType  # noqa: F401
    from pyvista.plotting._typing import ThemeOptions  # noqa: F401
    from pyvista.plotting._typing import _AntiAliasingOptions  # noqa: F401
    from pyvista.plotting.themes import Theme  # noqa: F401

    plot_annotations = inspect.get_annotations(pv.plot, eval_str=True, locals=locals())
    cli_annotations = inspect.get_annotations(cli_plot, eval_str=True)

    for param in _CLI_ONLY_PARAMS:
        cli_annotations.pop(param, None)

    cli_annotations = {
        k: v.__origin__ for k, v in cli_annotations.items() if k not in ['return', 'kwargs']
    }  # get __origin__ since Annotated type
    plot_annotations = {k: v for k, v in plot_annotations.items() if k != 'return'}

    # Filter only the ones from cli
    plot_annotations = {name: plot_annotations[name] for name in cli_annotations}

    # Filter the ones which have intentionally different annotations
    excludes = {
        'anti_aliasing',
        'background',
        'border_color',
        'var_item',
        'screenshot',
        'cpos',  # The CLI takes the named camera positions only, not a full one
        'theme',  # The CLI takes a theme by name only, not a `Theme` instance
    }
    plot_annotations = {k: v for k, v in plot_annotations.items() if k not in excludes}
    cli_annotations = {k: v for k, v in cli_annotations.items() if k not in excludes}

    assert plot_annotations == cli_annotations


# CLI-only parameters that have no explicit counterpart in pv.plot_compare
_CLI_ONLY_COMPARE_PARAMS = {'skip_unreadable', 'paths', 'static', 'outline'}


@fixture
def missing_compare_arguments():
    """Argument names in the ``pyvista.plot_compare`` signature which are intentionally removed
    from the ``pv.cli.compare._compare`` function."""
    return {
        'jupyter_backend',
        'jupyter_kwargs',
        'notebook',
        'return_img',
        'return_viewer',
        'before_close_callback',  # a callable, which the command line cannot pass
        'label_kwargs',  # an arbitrary `add_text` kwargs dict, with no CLI equivalent
        'reference_kwargs',  # an arbitrary `add_mesh` kwargs dict, with no CLI equivalent
        'reference_mesh',  # given as `--outline` instead, which builds one from the paths
        'datasets',  # intentionally renamed to 'paths' in the CLI
    }


def test_compare_cli_synced(missing_compare_arguments: set[str]):
    """
    Since the ``pyvista compare`` CLI exposes a subset of the original ``pyvista.plot_compare``
    arguments, any changes made in the signature of ``pyvista.plot_compare`` must be synced (or
    not) in the ``pyvista compare`` CLI.

    This test will fail if any:
    - argument names
    - default values
    - type annotations

    are different between those functions.
    """
    compare_sig = inspect.signature(pv.plot_compare)
    compare_params = set(compare_sig.parameters.keys())
    cli_sig = inspect.signature(cli_compare)
    cli_params = set(cli_sig.parameters.keys())

    diff = compare_params - cli_params - missing_compare_arguments
    assert diff == set(), (
        f'Found unexpected differences {diff} in the CLI compare signature arguments'
    )

    # 'datasets' is intentionally renamed to 'paths' in the CLI
    assert 'paths' in cli_params
    assert 'datasets' in compare_params

    # Test the parameters defaults

    # `labels` defaults to a sentinel in `pv.plot_compare`, which generates a label per
    # dataset. The CLI defaults to `None` instead and does its own labeling from the
    # paths when it is not given, which `None` means for `pv.plot_compare` too, so
    # forwarding the CLI's own default as given would disable labels entirely.
    default_excludes = {'labels'}
    cli_defaults = {
        name: p.default
        for name, p in cli_sig.parameters.items()
        if name not in _CLI_ONLY_COMPARE_PARAMS and name not in default_excludes
    }
    compare_defaults = {name: compare_sig.parameters[name].default for name in cli_defaults}
    assert cli_defaults == compare_defaults

    # Test the parameters annotations

    # Need to import some types such that inspect eval them using locals()
    from collections.abc import Callable  # noqa: F401
    from collections.abc import Sequence  # noqa: F401
    from typing import Literal  # noqa: F401

    from pyvista import DataSet  # noqa: F401
    from pyvista import MultiBlock  # noqa: F401
    from pyvista import PartitionedDataSet  # noqa: F401
    from pyvista import Plotter  # noqa: F401
    from pyvista.jupyter import JupyterBackendOptions  # noqa: F401
    from pyvista.plotting._typing import BorderOptions  # noqa: F401
    from pyvista.plotting._typing import CameraPositionOptions  # noqa: F401
    from pyvista.plotting._typing import ColorLike  # noqa: F401
    from pyvista.plotting._typing import PlottableType  # noqa: F401
    from pyvista.plotting._typing import ThemeOptions  # noqa: F401
    from pyvista.plotting._typing import _AntiAliasingOptions  # noqa: F401
    from pyvista.plotting.plot_compare import _LabelSizeOptions  # noqa: F401
    from pyvista.plotting.text import TextPositionOptions  # noqa: F401
    from pyvista.plotting.themes import Theme  # noqa: F401

    compare_annotations = inspect.get_annotations(pv.plot_compare, eval_str=True, locals=locals())
    cli_annotations = inspect.get_annotations(cli_compare, eval_str=True)

    for param in _CLI_ONLY_COMPARE_PARAMS:
        cli_annotations.pop(param, None)

    cli_annotations = {
        k: v.__origin__ for k, v in cli_annotations.items() if k not in ['return', 'kwargs']
    }  # get __origin__ since Annotated type
    compare_annotations = {k: v for k, v in compare_annotations.items() if k != 'return'}

    # Filter only the ones from cli
    compare_annotations = {name: compare_annotations[name] for name in cli_annotations}

    # Filter the ones which have intentionally different annotations
    excludes = {
        'anti_aliasing',
        'background',
        'border_color',
        'datasets',
        'screenshot',
        'cpos',  # The CLI takes the named camera positions only, not a full one
        'theme',  # The CLI takes a theme by name only, not a `Theme` instance
        'shape',  # The CLI takes a string it parses itself, not a sequence or descriptor
        'labels',  # The CLI takes a concrete `list`, one token per label, not any sequence
        'border',  # The CLI takes 0-1 raw string tokens; see `_converter_border` in compare.py
    }
    compare_annotations = {k: v for k, v in compare_annotations.items() if k not in excludes}
    cli_annotations = {k: v for k, v in cli_annotations.items() if k not in excludes}

    assert compare_annotations == cli_annotations


class CasesPlot:
    @parametrize(cpos=['xy', 'iso'])
    def case_cpos(self, default_plot_kwargs: dict, cpos: str):
        kwargs = default_plot_kwargs
        tokens = f'--cpos={cpos}'
        kwargs.update(cpos=cpos)
        return tokens, kwargs

    @parametrize(offscreen=['True', 'yes', 'y', 'true'])
    def case_kw_bool(self, default_plot_kwargs: dict, offscreen: str):
        kwargs = default_plot_kwargs
        tokens = f'--off-screen={offscreen}'
        kwargs.update(off_screen=True)
        return tokens, kwargs

    @parametrize(offscreen=['False', 'no', 'n', 'false'])
    def case_kw_no_bool(self, default_plot_kwargs: dict, offscreen: str):
        kwargs = default_plot_kwargs
        tokens = f'--off-screen={offscreen}'
        kwargs.update(off_screen=False)
        return tokens, kwargs

    @parametrize(off_screen=[True, False])
    def case_kw_no_bool_no_value(
        self,
        default_plot_kwargs: dict,
        off_screen: bool,
    ):
        kwargs = default_plot_kwargs
        tokens = '--off-screen' if off_screen else '--no-off-screen'
        kwargs.update(off_screen=off_screen)
        return tokens, kwargs

    def case_window_size(
        self,
        default_plot_kwargs: dict,
    ):
        kwargs = default_plot_kwargs
        tokens = '--window-size=[100,100]'
        kwargs.update(window_size=[100, 100])
        return tokens, kwargs

    def case_window_size_multiple(
        self,
        default_plot_kwargs: dict,
    ):
        kwargs = default_plot_kwargs
        tokens = '--window-size 100 100'
        kwargs.update(window_size=[100, 100])
        return tokens, kwargs

    def case_window_size_rounding(
        self,
        default_plot_kwargs: dict,
    ):
        """Test when window size is given as float, it is rounded to int."""
        kwargs = default_plot_kwargs
        tokens = '--window-size=[100.4,100.6]'
        kwargs.update(window_size=[100, 101])
        return tokens, kwargs

    @parametrize(anti_aliasing=['ssaa', 'msaa', 'fxaa'])
    def case_anti_aliasing(
        self,
        default_plot_kwargs: dict,
        anti_aliasing: str,
    ):
        kwargs = default_plot_kwargs
        tokens = f'--anti-aliasing={anti_aliasing}'
        kwargs.update(anti_aliasing=anti_aliasing)
        return tokens, kwargs

    # region kwargs cases
    @parametrize(
        tokens_kwargs=[
            ('--color=red', dict(color='red')),
            ('--color=(0,1,0)', dict(color=(0, 1, 0))),
            ('--color="(0, 1, 0)"', dict(color=(0, 1, 0))),
            ('--color="[0, 1, 0]"', dict(color=[0, 1, 0])),
            ('--color=[0,1,0]', dict(color=[0, 1, 0])),
            ('--color=[0.1,1,0]', dict(color=[0.1, 1, 0])),
            ('--clim [0.1,1]', dict(clim=[0.1, 1])),
            ('--clim [0.1,1] --color red', dict(clim=[0.1, 1], color='red')),
            ('--static', dict(static=True)),
        ]
    )
    @case(tags=['kwargs', 'add_mesh'])
    def case_kwargs_add_mesh(
        self,
        tokens_kwargs: tuple[str, dict],
    ):
        """Test when kwargs are provided to Plotter.add_mesh"""
        tokens, kwargs = tokens_kwargs
        return tokens, kwargs

    @parametrize(
        tokens_kwargs=[
            ('--mapper smart', dict(mapper='smart')),
            ('--mapper smart --blending additive', dict(mapper='smart', blending='additive')),
        ]
    )
    @case(tags=['kwargs', 'add_volume'])
    def case_kwargs_add_volume(
        self,
        tokens_kwargs: tuple[str, dict],
    ):
        """Test when kwargs are provided to Plotter.add_volume"""
        tokens, kwargs = tokens_kwargs
        tokens += ' --volume'
        return tokens, kwargs

    # endregion kwargs cases

    # region raises cases

    @needs_cyclopts_5
    @case(tags='raises')
    def case_anti_aliasing_raises(self):
        return '--anti-aliasing=foo', [
            'Invalid value "foo" for --anti-aliasing. Choose from: "ssaa",',
            '"fxaa", "msaa".',
        ]

    @needs_cyclopts_5
    @case(tags='raises')
    @parametrize(window_size=['100', '100 200 300', '[100,200,300]'])
    def case_window_size_wrong_length(self, window_size: str):
        """Test when the window size does not have exactly two elements."""
        if window_size == '100':
            errors = [
                'Invalid value "[100]" for --window-size. Window size must be a',
                'list of two integers.',
            ]
        elif window_size in {'100 200 300', '[100,200,300]'}:
            errors = [
                'Invalid value "[100, 200, 300]" for --window-size. Window size ',
                'must be a list of two integers.',
            ]

        return f' --window-size {window_size}', errors

    @needs_cyclopts_5
    @case(tags='raises')
    @parametrize(window_size=['100 a', 'b a'])
    def case_window_size_wrong_type(self, window_size: str):
        """Test when the window size does not have the correct type."""
        obj = 'a' if window_size == '100 a' else 'b'
        return f'--window-size {window_size}', [
            f'Invalid value for --window-size: unable to convert "{obj}" into int.',
        ]

    @case(tags='raises')
    def case_kw_unknown(self):
        """Test when a supplementary keyword argument does not exists"""
        return '--foo_bar bar', [
            '⚠ The following exception has been raised when calling pv.plot: ',
            '"foo_bar" is an invalid keyword argument for  ',
            '`_common_arg_parser`  ',
            'Please check the provided arguments.',
        ]

    @case(tags='raises')
    def case_wrong_argument(self):
        """Test when an argument raises an error"""
        return ' --opacity=foo', [
            '⚠ The following exception has been raised when calling pv.plot: ',
            'Opacity transfer function (foo) unknown. Valid options:',
            "'sigmoid_10', 'sigmoid_15', 'sigmoid_20', 'foreground',",
        ]

    # endregion raises cases


@parametrize_with_cases(
    'tokens, expected_kwargs',
    cases=CasesPlot,
    filter=~(filters.has_tag('raises') | filters.has_tag('kwargs')),
)
@pytest.mark.usefixtures('mock_pv_read')
def test_plot_called(
    tokens: str,
    expected_kwargs: dict,
    mock_plot: MagicMock,
):
    """Test that the pv.plot function is called with the expected arguments."""
    file = Path(examples.antfile).as_posix()
    main(f'plot {file} {tokens}')
    mock_plot.assert_called_once_with(var_item=[pv.read(file)], **expected_kwargs)


@parametrize_with_cases(
    'tokens, expected_kwargs',
    cases=CasesPlot,
    has_tag='kwargs',
)
def test_plot_called_kwargs(
    tokens,
    expected_kwargs,
    mock_add_mesh: MagicMock,
    mock_add_volume: MagicMock,
    current_cases: dict[str, Case],
):
    """
    Test that the pl.add_mesh or pl.add_volume function is called with the expected arguments
    when supplementary kw arguments are added to the command line.
    """

    file = Path(examples.antfile).as_posix()
    main(f'plot {file} {tokens}')

    case = current_cases['tokens']
    tags = get_case_tags(case_func=case.func)

    mock = mock_add_mesh if 'add_mesh' in tags else mock_add_volume
    mock.assert_called_once_with(pv.read(file), **expected_kwargs)


@parametrize_with_cases('tokens, errors', cases=CasesPlot, has_tag='raises')
@pytest.mark.usefixtures('patch_app_console')
def test_plot_called_raises(
    tokens: str, errors: list[str], capsys: pytest.CaptureFixture, current_cases
):
    """Test that the plot CLI is raising expected exit errors."""

    file = Path(examples.antfile).as_posix()
    with pytest.raises(SystemExit) as e:
        main(f'plot {file} {tokens}')

    # Cyclopts exits with 2 (usage error) for invalid option values that fail
    # during parsing; exceptions raised while calling the command exit with 1.
    case_name = current_cases['tokens'].func.__name__
    usage_error = not {'case_kw_unknown', 'case_wrong_argument'} & {case_name}
    assert e.value.code == (2 if usage_error else 1)

    out, err = capture_out_err(capsys)
    assert out == ''
    for error in errors:
        assert error in err, err


class CasesPlotFiles:
    """Cases used to test the --files argument of the plot CLI"""

    @pytest.mark.usefixtures('mock_pv_read')
    def case_single_args(self, default_plot_kwargs: dict):
        """Test when only a single positional argument is given for files."""
        kwargs = default_plot_kwargs
        f = Path(examples.antfile).as_posix()
        kwargs['var_item'] = [pv.read(f)]
        return f, kwargs

    @pytest.mark.usefixtures('mock_pv_read')
    def case_multiple_args(self, default_plot_kwargs: dict):
        """Test when multiple positional arguments are given for files."""
        kwargs = default_plot_kwargs
        files = [Path(examples.antfile).as_posix()] * 2
        kwargs['var_item'] = [pv.read(f) for f in files]
        return ' '.join(files), kwargs

    @pytest.mark.usefixtures('mock_pv_read')
    def case_multiple_kargs(self, default_plot_kwargs: dict):
        """Test when multiple positional arguments are given for files."""
        kwargs = default_plot_kwargs

        files = [Path(examples.antfile).as_posix()] * 2
        kwargs['var_item'] = [pv.read(f) for f in files]
        return ' '.join(files), kwargs

    @case(tags='raises')
    def case_not_exists(self, tmp_path: Path):
        """Test when the file does not exists."""
        return str((tmp_path / 'file.vtp').as_posix()), ['1 file not found']

    @case(tags='raises')
    def case_not_exists2(self, tmp_path: Path):
        """Test when the filed do not exists."""
        files = [str((tmp_path / f'file_{i}.vtp').as_posix()) for i in range(4)]
        return ' '.join(files), ['4 files not found']

    @case(tags='raises')
    def case_not_exists_kw(self, tmp_path: Path):
        """Test when the file does not exists as keyword."""
        return f'{(tmp_path / "file.vtp").as_posix()}', ['1 file not found']

    @needs_cyclopts_5
    @case(tags='raises')
    def case_empty(self):
        """Test when no files are passed"""
        return '', ['Command "plot" parameter PATHS requires an argument.']

    @case(tags='raises')
    def case_one_exists(self, tmp_path: Path):
        """Test when one file does not exists."""
        (f1 := (tmp_path / 'f1.vtp')).touch()
        return f'{f1.as_posix()} {(tmp_path / "f2.vtp").as_posix()}', ['1 file not found']

    @case(tags='raises')
    def case_not_readable(self, tmp_path: Path, mocker: MockerFixture):
        """Test when a file is not readable by pyvista"""
        (f1 := (tmp_path / 'f1.vtp')).touch()
        m = mocker.patch.object(pv, 'read')
        m.side_effect = Exception('Not readable')

        return f'{f1.as_posix()}', ['Path is not readable by PyVista:']


@parametrize_with_cases(
    'tokens, expected_kwargs', cases=CasesPlotFiles, filter=~filters.has_tag('raises')
)
def test_plot_called_files(
    tokens: str,
    expected_kwargs: dict,
    mock_plot: MagicMock,
):
    """Test that the pv.plot function is called with the expected arguments
    for the --files argument"""
    main(f'plot {tokens}')
    mock_plot.assert_called_once_with(**expected_kwargs)


@parametrize_with_cases('tokens, errors', cases=CasesPlotFiles, filter=filters.has_tag('raises'))
@pytest.mark.usefixtures('patch_app_console')
def test_plot_files_raises(
    tokens: str, errors: list[str], capsys: pytest.CaptureFixture, current_cases
):
    """Test that errors are correctly raised for the paths argument"""
    with pytest.raises(SystemExit) as e:
        main(f'plot {tokens}')

    # Cyclopts exits with 2 (usage error) for missing required arguments;
    # exceptions raised while reading files exit with 1.
    case_name = current_cases['tokens'].func.__name__
    usage_error = case_name == 'case_empty'
    assert e.value.code == (2 if usage_error else 1)

    out, err = capture_out_err(capsys)
    assert out == ''
    for error in errors:
        assert error in err, err


@pytest.mark.skip_vtk_output_check(
    reason='the empty file is handed to whichever reader its suffix selects'
)
@pytest.mark.needs_vtk_version(9, 4, reason='workers crash older vtk')
@pytest.mark.usefixtures('patch_app_console')
def test_plot_skip_unreadable_hint(
    tmp_ant_file, tmp_example_dir: Path, capsys: pytest.CaptureFixture
):
    """Test that --skip-unreadable hint is given for multiple args, but not for one arg."""
    bad = tmp_example_dir / 'bad.vtp'
    bad.write_text('')
    assert len(list(tmp_example_dir.iterdir())) == 2
    with pytest.raises(SystemExit) as e:
        main('plot *.*')
    assert e.value.code == 1

    out, err = capture_out_err(capsys)
    not_readable_msg = 'Path is not readable by PyVista:'
    use_skip_unreadable_msg = 'Use --skip-unreadable to skip this file.'
    assert out == ''
    assert not_readable_msg in err, err
    assert use_skip_unreadable_msg in err, err

    # Using --skip-unreadable command should succeed
    main('plot *.* --skip-unreadable')

    # Repeat the same test, but this time there is only one file
    # It still fails, but the hint to use --skip-unreadable is omitted
    tmp_ant_file.unlink()
    assert len(list(tmp_example_dir.iterdir())) == 1

    with pytest.raises(SystemExit) as e:
        main('plot *.*')
    assert e.value.code == 1

    out, err = capture_out_err(capsys)
    assert out == ''
    assert not_readable_msg in err, err
    assert use_skip_unreadable_msg not in err, err

    # Using --skip-unreadable command should succeed
    main('plot *.* --skip-unreadable')


@parametrize(
    tokens_ncalls_args=[
        ('file1.ply file2.ply', 2, ['file1.ply', 'file2.ply']),
        ('file1.ply file2.ply file3.ply', 3, ['file1.ply', 'file2.ply', 'file3.ply']),
    ],
    idgen=lambda **args: args['tokens_ncalls_args'][0],
)
@parametrize(func=['add_mesh', 'add_volume'])
@pytest.mark.usefixtures('mock_pv_read')
def test_add_mesh_volume_called(
    tokens_ncalls_args: tuple[str, int, list[str]],
    mock_add_mesh: MagicMock,
    mock_add_volume: MagicMock,
    mocker: MockerFixture,
    func: str,
    tmp_path: Path,
):
    """Test that the pv.Plotter.add_mesh and add_volume methods are called
    a number of expected times with the correct arguments.
    """
    tokens, ncalls, args = tokens_ncalls_args
    tokens += ' --volume' if (add_volume := (func == 'add_volume')) else ''

    for a in args:
        shutil.copy(examples.antfile, tmp_path / a)

    os.chdir(tmp_path)
    main(f'plot {tokens}')

    mock = mock_add_volume if add_volume else mock_add_mesh
    assert mock.call_count == ncalls
    assert mock.mock_calls == [mocker.call(pv.read(a)) for a in args]


@pytest.mark.usefixtures('mock_pv_read')
def test_plot_glob_expands_files(mock_add_mesh: MagicMock, tmp_example_dir: Path):
    """Plot's paths argument should accept glob patterns (same path as convert)."""
    for name in ('a.ply', 'b.ply'):
        shutil.copy(examples.antfile, tmp_example_dir / name)
    main(shlex.split("plot '*.ply'"))
    assert mock_add_mesh.call_count == 2


@pytest.mark.usefixtures('patch_app_console')
def test_validate_glob_expands_files(
    tmp_example_dir: Path, tmp_ant_file: Path, capsys: pytest.CaptureFixture
):
    """Validate's mesh-path argument expands globs and validates every match."""
    second = tmp_example_dir / 'ant2.ply'
    shutil.copy(tmp_ant_file, second)
    main(shlex.split("validate '*.ply'"))
    out, err = capture_out_err(capsys)
    assert out == ''
    assert (
        'Validating ant2.ply ━━━━━━━━━━━━━━━━━━━━━━━━━━ 2/2 • 0:00:00 < 0:00:00\n'
        'All 2 meshes are valid.'
    ) in err, err


@pytest.mark.usefixtures('patch_app_console')
@pytest.mark.parametrize(
    ('command', 'usage', 'summary'),
    [
        (
            'report',
            'Usage: pyvista report [ARGS]',
            'Generate a PyVista software environment report.',
        ),
        (
            'plot',
            'Usage: pyvista plot PATH... [OPTIONS]',
            'Plot one or more mesh files in an interactive window.',
        ),
        (
            'compare',
            'Usage: pyvista compare PATH... [OPTIONS]',
            'Compare two or more mesh files side-by-side.',
        ),
    ],
    ids=['report', 'plot', 'compare'],
)
def test_command_help(command, usage, summary, capsys: pytest.CaptureFixture):
    """Each command's help opens with its usage line and its one-line summary."""
    main(f'{command} --help')

    out, err = capture_out_err(capsys)
    assert err == ''
    assert '\n'.join(out.split('\n')[:4]) == f'{usage}\n\n{summary}\n'


def test_version(capsys: pytest.CaptureFixture):
    main('--version')
    out, err = capture_out_err(capsys)
    assert err == ''
    assert out == f'pyvista {pv.__version__}\n'


@pytest.mark.usefixtures('patch_app_console')
def test_help(capsys: pytest.CaptureFixture):
    main('--help')

    expected = textwrap.dedent(
        """\
        Usage: pyvista COMMAND

        ╭─ Commands ─────────────────────────────────────────────────────────╮
        │ plot         Plot one or more mesh files in an interactive window. │
        │ compare      Compare two or more mesh files side-by-side.          │
        │ convert      Convert one or more mesh files to another format.     │
        │ validate     Validate data, points, and cells for one or more mesh │
        │              files.                                                │
        │ report       Generate a PyVista software environment report.       │
        │ --help (-h)  Display this message and exit.                        │
        │ --version    Display application version.                          │
        ╰────────────────────────────────────────────────────────────────────╯
        """
    )
    out, err = capture_out_err(capsys)
    assert err == ''
    assert out == expected


@pytest.mark.usefixtures('patch_app_console', 'tmp_ant_file')
def test_convert_collision_error(ant, tmp_example_dir: Path, capsys: pytest.CaptureFixture):
    """Two inputs with the same stem colliding on the same output raises an error by default."""
    second = tmp_example_dir / 'ant.vtp'
    ant.save(second)
    with pytest.raises(SystemExit) as e:
        main(shlex.split('convert ant.ply ant.vtp .pv'))
    out, err = capture_out_err(capsys)
    assert out == ''
    assert '╭─ PyVista Error ─' in err, err
    assert '1 output collision detected' in err, err
    assert 'ant.ply + ant.vtp' in err, err
    assert '--resolve-collisions' in err, err
    assert e.value.code == 1


@pytest.mark.usefixtures('patch_app_console', 'tmp_ant_file')
def test_convert_resolve_collisions(ant, tmp_example_dir: Path, capsys: pytest.CaptureFixture):
    """--resolve-collisions renames colliding outputs with _1/_2 suffixes, works with an
    explicit output directory, and reports all renames after the saved summary."""
    second = tmp_example_dir / 'ant.vtp'
    third = tmp_example_dir / 'ant.obj'
    ant.save(second)
    ant.save(third)
    main(shlex.split('convert ant.ply ant.vtp ant.obj out/.pv --resolve-collisions'))
    out, err = capture_out_err(capsys)
    assert out == ''

    assert (tmp_example_dir / 'out' / 'ant.pv').is_file()
    assert (tmp_example_dir / 'out' / 'ant_1.pv').is_file()
    assert (tmp_example_dir / 'out' / 'ant_2.pv').is_file()

    saved_pos = err.index('Saved 3 files')
    renamed_pos = err.index('collisions resolved by renaming')
    assert saved_pos < renamed_pos, err
    assert '2 collisions resolved by renaming' in err, err
    assert 'ant.vtp → ant_1.pv' in err, err
    assert 'ant.obj → ant_2.pv' in err, err


@pytest.mark.usefixtures('patch_app_console', 'tmp_ant_file')
def test_convert_resolve_collisions_counter_increment(
    ant, tmp_example_dir: Path, capsys: pytest.CaptureFixture
):
    """The rename counter increments past _1 when _1 is itself already claimed."""
    # ant.ply -> ant.pv  (first, claims the base)
    # ant.vtp -> ant.pv  (collision, tries ant_1.pv, claims it)
    # ant_1.ply exists as a real input, so it also claims ant_1.pv before the
    # collision renamer gets there -- forcing the while loop to increment to _2
    ant_1 = tmp_example_dir / 'ant_1.ply'
    ant.save(ant_1)
    second = tmp_example_dir / 'ant.vtp'
    ant.save(second)

    main(shlex.split('convert ant.ply ant_1.ply ant.vtp .pv --resolve-collisions'))
    out, err = capture_out_err(capsys)
    assert out == ''

    assert (tmp_example_dir / 'ant.pv').is_file()  # ant.ply
    assert (tmp_example_dir / 'ant_1.pv').is_file()  # ant_1.ply
    assert (tmp_example_dir / 'ant_2.pv').is_file()  # ant.vtp, bumped past _1
    assert 'ant.vtp → ant_2.pv' in err, err


@pytest.mark.skip_vtk_output_check(
    reason='the empty file is handed to whichever reader its suffix selects'
)
@pytest.mark.usefixtures('patch_app_console')
def test_convert_skip_unreadable_single(tmp_example_dir: Path, capsys: pytest.CaptureFixture):
    """A single unreadable file with --skip-unreadable announces the skip and does not save."""
    bad = tmp_example_dir / 'bad.vtp'
    bad.write_text('')
    main(f'convert {str(bad)!r} .pv --skip-unreadable')
    out, err = capture_out_err(capsys)
    assert out == ''
    assert 'Skipping unreadable file' in err, err
    assert not (tmp_example_dir / 'bad.pv').exists()


@pytest.mark.skip_vtk_output_check(
    reason='the empty file is handed to whichever reader its suffix selects'
)
@pytest.mark.usefixtures('patch_app_console', 'tmp_ant_file')
def test_convert_skip_unreadable_many(tmp_example_dir: Path, capsys: pytest.CaptureFixture):
    """Unreadable files are skipped and reported after the summary; all-skipped -> 0 saved."""
    bad = tmp_example_dir / 'bad.vtp'
    bad.write_text('')
    main(shlex.split('convert ant.ply bad.vtp .pv --skip-unreadable'))
    out, err = capture_out_err(capsys)
    assert out == ''

    assert (tmp_example_dir / 'ant.pv').is_file()
    assert not (tmp_example_dir / 'bad.pv').exists()
    assert err.index('Saved 1 file') < err.index('1 file skipped (unreadable)'), err
    assert '1 file skipped (unreadable)' in err, err
    assert 'bad.vtp' in err, err

    # All skipped -> saved count is 0
    bad2 = tmp_example_dir / 'bad2.vtp'
    bad2.write_text('')
    main(shlex.split('convert bad.vtp bad2.vtp .pv --skip-unreadable'))
    out, err = capture_out_err(capsys)
    assert out == ''
    assert 'Saved 0 files' in err, err
    assert '2 files skipped (unreadable)' in err, err


@pytest.mark.usefixtures('patch_app_console')
def test_validate_many_invalid(
    tmp_ant_file: Path,
    tmp_cow_file_invalid: Path,
    tmp_ant_file_invalid_multiblock: Path,
    capsys: pytest.CaptureFixture,
):
    """Invalid messages are deferred after the summary; all-invalid case works;
    ordering holds across multiple invalid files; no per-file 'is valid!' noise."""
    # One valid, one invalid -- message deferred after summary
    main(f'validate {str(tmp_ant_file)!r} {str(tmp_cow_file_invalid)!r}')
    out, err = capture_out_err(capsys)
    assert out == ''
    assert '1 invalid mesh out of 2 meshes validated.' in err, err
    assert err.index('invalid mesh') < err.index("'cow.vtk' is not valid"), err
    assert 'is valid!' not in err, err

    # All invalid -- both messages deferred after summary
    main(f'validate {str(tmp_cow_file_invalid)!r} {str(tmp_ant_file_invalid_multiblock)!r}')
    out, err = capture_out_err(capsys)
    assert out == ''
    assert '2 invalid meshes out of 2 meshes validated.' in err, err
    assert "UnstructuredGrid mesh 'cow.vtk' is not valid:" in err, err
    assert "MultiBlock mesh 'ant.vtm' is not valid:" in err, err
    summary_pos = err.index('invalid meshes')
    assert err.index("'cow.vtk' is not valid") > summary_pos, err
    assert err.index("'ant.vtm' is not valid") > summary_pos, err
    assert 'is valid!' not in err, err


@pytest.mark.skip_windows('file path issues')
@pytest.mark.usefixtures('patch_app_console')
def test_validate_multiple_files_single_mesh_invalid(
    tmp_cow_file_invalid: Path,
    capsys: pytest.CaptureFixture,
):
    # Add a second unreadable file
    dirname = tmp_cow_file_invalid.parent
    (dirname / 'file.txt').touch()
    main(f'validate {dirname}{os.sep}*.* --skip-unreadable')
    out, err = capture_out_err(capsys)
    assert out == ''
    assert '1 invalid mesh out of 1 mesh validated.' in err, err


@pytest.mark.skip_vtk_output_check(
    reason='the empty file is handed to whichever reader its suffix selects'
)
@pytest.mark.usefixtures('patch_app_console', 'tmp_ant_file')
def test_validate_skip_unreadable(
    tmp_example_dir: Path,
    capsys: pytest.CaptureFixture,
):
    """Single unreadable -> empty output; mixed -> skip report after summary; all
    skipped -> no summary line, just the skip report."""
    # Single unreadable file exits cleanly with no output
    bad = tmp_example_dir / 'bad.foo'
    bad.write_text('')
    main(f'validate {str(bad)!r} --skip-unreadable')
    out, err = capture_out_err(capsys)
    assert out == ''
    assert err == ''

    # One readable, one unreadable -- skip report after summary
    bad_vtp = tmp_example_dir / 'bad.vtp'
    bad_vtp.write_text('')
    main(shlex.split('validate ant.ply bad.vtp --skip-unreadable'))
    out, err = capture_out_err(capsys)
    assert out == ''
    expected = (
        'Validating bad.vtp ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2/2 • 0:00:00 < 0:00:00\n'
        '1 mesh is valid.\n'
        '\n'
        '1 file skipped (unreadable):\n'
        '  bad.vtp\n'
    )
    assert err == expected, err

    # All skipped -- no summary, just skip report
    bad2 = tmp_example_dir / 'bad2.vtp'
    bad2.write_text('')
    main(shlex.split('validate bad.vtp bad2.vtp --skip-unreadable'))
    out, err = capture_out_err(capsys)
    assert out == ''
    expected = (
        'Validating bad2.vtp ━━━━━━━━━━━━━━━━━━━━━━━━━━ 2/2 • 0:00:00 < 0:00:00\n\n'
        '2 files skipped (unreadable):\n  bad.vtp\n  bad2.vtp\n'
    )
    assert err == expected, err


@pytest.mark.usefixtures('patch_app_console')
@pytest.mark.needs_vtk_version(9, 5, reason='needs vtkhdf read support')
@pytest.mark.skip_windows(reason='path in error is wrapped differently by rich')
def test_validate_unsupported_mesh_type(capsys: pytest.CaptureFixture):
    """A mesh type that is not a DataSet or MultiBlock exits with a clear error."""
    path = Path(examples.download_warping_spheres(load=False))
    with pytest.raises(SystemExit) as e:
        main(f'validate {str(path)!r}')
    out, err = capture_out_err(capsys)
    assert out == ''
    assert '╭─ PyVista Error ─' in err, err
    # Where the panel wraps the message depends on the length of the cache path
    flattened = ' '.join(err.replace('│', ' ').split())
    assert 'Cannot validate PartitionedDataSet' in flattened, err
    assert 'only DataSet and MultiBlock meshes are supported' in flattened, err
    assert e.value.code == 1


@parametrize(
    tokens_err_codes=[
        ('--foo', USAGE_ERROR_CODE),
        ('report --foo', USAGE_ERROR_CODE),
        ('plot --foo', USAGE_ERROR_CODE),
        ('', 0),
        ('report --help', 0),
        ('plot --help', 0),
        ('--help', 0),
    ],
)
def test_cli_exit_code(tokens_err_codes: tuple[str, int]):
    """An unknown command or option exits non-zero; help and a bare call exit clean."""
    argv, exit_code_expected = tokens_err_codes

    if exit_code_expected:
        with pytest.raises(SystemExit) as e:
            main(shlex.split(argv))
        assert e.value.code == exit_code_expected
    else:
        assert main(shlex.split(argv)) is None


@parametrize(as_script=[True, False])
def test_cli_entry_point(as_script: bool):
    """Both `pyvista` and `python -m pyvista` reach the same application."""
    args = ['pyvista'] if as_script else [sys.executable, '-m', 'pyvista']

    process = subprocess.run(
        [*args, '--help'],
        check=False,
        capture_output=True,
        encoding='utf-8',
    )

    assert process.returncode == 0
    assert 'Usage: pyvista COMMAND' in process.stdout


def test_plotting_not_imported(tmp_path: Path):
    mesh_in, mesh_out = str(tmp_path / 'in.vtp'), str(tmp_path / 'out.ply')
    pv.Sphere().save(mesh_in)
    commands = [
        ['--help'],
        ['--version'],
        ['report', '--help'],
        ['convert', mesh_in, mesh_out],
        ['validate', mesh_in],
    ]
    # One interpreter runs every command, since each fresh start costs a full import.
    code = (
        'import sys\n'
        'from pyvista.__main__ import main\n'
        f'for tokens in {commands!r}:\n'
        '    try:\n'
        '        main(tokens)\n'
        '    except SystemExit as exc:\n'
        '        assert not exc.code, tokens\n'
        "    assert 'pyvista.plotting' not in sys.modules, tokens"
    )
    process = subprocess.run([sys.executable, '-c', code], check=False, capture_output=True)
    assert process.returncode == 0, process.stderr.decode()
    assert Path(mesh_out).is_file()


@parametrize(func=['plot', 'report'])
@parametrize(ret=['foo', None])
def test_print(
    mock_plot: MagicMock,
    mock_report: MagicMock,
    func: str,
    capsys: pytest.CaptureFixture,
    ret: str | None,
):
    """Test that the output of the functions are sent to stdout."""
    mock = mock_plot if func == 'plot' else mock_report
    mock.return_value = ret
    tokens = func if func == 'report' else f'{func} {Path(examples.antfile).as_posix()}'
    main(tokens)

    expected = f'{ret}\n' if ret is not None else ''
    out, err = capture_out_err(capsys)
    assert err == ''
    assert out == expected


@pytest.fixture
def mock_plot_compare(mocker: MockerFixture):
    return mocker.patch.object(pv, 'plot_compare')


@pytest.fixture
def tmp_compare_files(tmp_example_dir: Path) -> list[Path]:
    """Write two readable meshes to compare, in a directory which is the cwd."""
    paths = []
    for name, mesh in [('sphere', pv.Sphere()), ('cube', pv.Cube())]:
        mesh.save(path := tmp_example_dir / f'{name}.vtp')
        paths.append(path)
    return paths


def test_compare_called(tmp_compare_files: list[Path], mock_plot_compare: MagicMock):
    """Test that pv.plot_compare is called with the expected arguments."""
    main(f'compare {tmp_compare_files[0].name} {tmp_compare_files[1].name}')

    mock_plot_compare.assert_called_once()
    kwargs = mock_plot_compare.call_args.kwargs
    assert len(kwargs['datasets']) == 2
    # The file names are used as the labels by default
    assert kwargs['labels'] == ['sphere', 'cube']
    assert kwargs['link'] is None
    assert kwargs['shape'] is None
    assert kwargs['off_screen'] is None
    assert kwargs['full_screen'] is None
    assert kwargs['interactive'] is True


@pytest.mark.parametrize(
    ('tokens', 'argument', 'expected'),
    [
        ('', 'link', None),
        ('--link', 'link', True),
        ('--no-link', 'link', False),
        ('--shape 3,1', 'shape', [3, 1]),
        ('--shape "2 1"', 'shape', [2, 1]),
        ('--shape 3|1', 'shape', '3|1'),
        ('--cpos=xy', 'cpos', 'xy'),
        ('', 'normalize', False),
        ('--normalize', 'normalize', True),
        ('', 'label_size', None),
        ('--label-size 8', 'label_size', 8.0),
        ('--label-size best_fit', 'label_size', 'best_fit'),
        ('', 'label_position', None),
        ('--label-position lower_right', 'label_position', 'lower_right'),
        ('', 'border', None),
        ('--border', 'border', True),
        ('--border=true', 'border', True),
        ('--border=false', 'border', False),
        ('--border interior', 'border', 'interior'),
        ('--border=exterior', 'border', 'exterior'),
        ("--color=\"['red','blue']\"", 'color', ['red', 'blue']),
    ],
    ids=[
        'link_default',
        'link',
        'no_link',
        'shape_comma',
        'shape_space',
        'shape_descriptor',
        'cpos',
        'normalize_default',
        'normalize',
        'label_size_default',
        'label_size_font',
        'label_size_mode',
        'label_position_default',
        'label_position',
        'border_default',
        'border_bare',
        'border_true',
        'border_false',
        'border_interior',
        'border_exterior',
        'color_per_subplot',
    ],
)
def test_compare_forwards_arguments(
    tmp_compare_files: list[Path],
    mock_plot_compare: MagicMock,
    tokens: str,
    argument: str,
    expected: Any,
):
    """Test that each argument of the command reaches ``pyvista.plot_compare`` as
    it is spelled there.
    """
    names = ' '.join(path.name for path in tmp_compare_files)
    main(shlex.split(f'compare {names} {tokens}'))

    assert mock_plot_compare.call_args.kwargs[argument] == expected


def test_compare_draws_a_value_for_each_subplot(
    tmp_compare_files: list[Path], monkeypatch: pytest.MonkeyPatch
):
    """A keyword given one value per file draws each subplot with its own value."""
    drawn: list[Any] = []
    add_mesh = pv.Plotter.add_mesh

    def record(self, mesh, **kwargs):
        """Draw the mesh, recording the color it is drawn with."""
        drawn.append(kwargs.get('color'))
        return add_mesh(self, mesh, **kwargs)

    monkeypatch.setattr(pv.Plotter, 'add_mesh', record)
    names = ' '.join(path.name for path in tmp_compare_files)
    main(shlex.split(f"""compare {names} --color="['red','blue']" --off_screen=True"""))

    assert drawn == ['red', 'blue']


@pytest.mark.usefixtures('patch_app_console')
def test_compare_border_invalid_args(tmp_compare_files: list[Path], capsys: pytest.CaptureFixture):
    """``--border`` takes 0 or 1 tokens, and only from its fixed set of values."""
    names = ' '.join(path.name for path in tmp_compare_files)
    command = f'compare {names} --border foo'
    with pytest.raises(SystemExit) as e:
        main(command)
    out, err = capture_out_err(capsys)
    assert out == ''
    message = (
        '╭─ Error ────────────────────────────────────────────────────────────╮\n'
        "│ Invalid value for --border: expected one of 'true', 'false',       │\n"
        "│ 'interior', 'exterior' or no value. Got 'foo'.                     │\n"
        '╰────────────────────────────────────────────────────────────────────╯\n'
    )
    assert message in err
    assert e.value.code == USAGE_ERROR_CODE

    with pytest.raises(SystemExit) as e:
        main(command + ' bar')
    out, err = capture_out_err(capsys)
    assert out == ''
    message = (
        '╭─ Error ────────────────────────────────────────────────────────────╮\n'
        '│ Invalid value for --border: accepts 0 or 1 arguments. Got 2.       │\n'
        '╰────────────────────────────────────────────────────────────────────╯\n'
    )
    assert message in err
    assert e.value.code == USAGE_ERROR_CODE


@pytest.mark.parametrize(
    ('files', 'expected'),
    [
        # The extension and the directory are noise when they are all the same
        (['a.vtk', 'b.vtk'], ['a', 'b']),
        # Neither the stem nor the file name alone tells these apart
        (['file.vtk', 'file.vtp'], ['file.vtk', 'file.vtp']),
        (['run1/out.vtk', 'run2/out.vtk'], ['run1/out.vtk', 'run2/out.vtk']),
        # Nothing tells apart the same path given more than once
        (['a.vtk', 'a.vtk'], ['a.vtk', 'a.vtk']),
    ],
    ids=['stem', 'extension', 'directory', 'duplicate'],
)
def test_compare_labels_are_unique(
    tmp_example_dir: Path, mock_plot_compare: MagicMock, files: list[str], expected: list[str]
):
    """Test that each subplot is labelled with enough of its path to tell them apart."""
    for name in files:
        (path := tmp_example_dir / name).parent.mkdir(exist_ok=True)
        pv.Sphere().save(path)

    main(f'compare {" ".join(files)}')

    # A label which needs the directory to tell it apart is spelled the way the
    # platform spells a path, e.g. `run1\out.vtk` on Windows
    assert mock_plot_compare.call_args.kwargs['labels'] == [str(Path(name)) for name in expected]


def test_compare_called_labels(tmp_compare_files: list[Path], mock_plot_compare: MagicMock):
    """Test that explicit labels are used instead of the file names."""
    names = ' '.join(path.name for path in tmp_compare_files)
    main(f'compare {names} --labels one two')

    assert mock_plot_compare.call_args.kwargs['labels'] == ['one', 'two']


def test_compare_called_kwargs(tmp_compare_files: list[Path], mock_plot_compare: MagicMock):
    """Test that supplementary keyword arguments are forwarded to add_mesh."""
    names = ' '.join(path.name for path in tmp_compare_files)
    main(f'compare {names} --show_edges=True --color=red --static')

    kwargs = mock_plot_compare.call_args.kwargs
    assert kwargs['show_edges'] is True
    assert kwargs['color'] == 'red'
    # `--static` is forwarded the same way, from its own flag rather than a `--key=value`
    assert kwargs['static'] is True


@pytest.mark.usefixtures('patch_app_console')
def test_compare_kwargs_hyphen_warns(
    tmp_compare_files: list[Path], mock_plot_compare: MagicMock, capsys: pytest.CaptureFixture
):
    """Test that a hyphen in a supplementary keyword argument is pointed out."""
    names = ' '.join(path.name for path in tmp_compare_files)
    main(f'compare {names} --show-edges=True')

    _, err = capture_out_err(capsys)
    assert 'A hyphen `-` has been used as supplementary keyword' in err
    assert '--show_edges=True' in err.replace('\n', '').replace('│', '')
    # The argument is still forwarded, with the hyphenated name
    assert mock_plot_compare.call_args.kwargs['show-edges'] is True


def test_compare_called_outline(tmp_compare_files: list[Path], mock_plot_compare: MagicMock):
    """Test that the outline drawn in each subplot encloses every mesh."""
    names = ' '.join(path.name for path in tmp_compare_files)
    main(f'compare {names}')
    assert mock_plot_compare.call_args.kwargs['reference_mesh'] is None

    main(f'compare {names} --outline')
    outline = mock_plot_compare.call_args.kwargs['reference_mesh']
    meshes = pv.MultiBlock([pv.read(path) for path in tmp_compare_files])
    assert outline.bounds == meshes.bounds


def test_compare_called_outline_partitioned(tmp_example_dir: Path, mock_plot_compare: MagicMock):
    """Test that the outline encloses a partitioned dataset, which cannot be a block."""
    partitioned = pv.PartitionedDataSet([pv.Sphere(radius=5.0)])
    partitioned.save(tmp_example_dir / 'part.vtpd')
    # Wider than the sphere in x, narrower in y and z, so every bound needs both meshes
    cube = pv.Cube(x_length=20.0, y_length=1.0, z_length=1.0)
    cube.save(tmp_example_dir / 'cube.vtp')

    main('compare part.vtpd cube.vtp --outline')

    outline = mock_plot_compare.call_args.kwargs['reference_mesh']
    assert outline.bounds == pv.MultiBlock([pv.Sphere(radius=5.0), cube]).bounds


def test_compare_label_positions_are_the_ones_which_can_be_drawn():
    """Test that the positions offered are the ones a label can be drawn in."""
    from pyvista.plotting.text import _TEXT_POSITIONS
    from pyvista.plotting.text import TextPositionOptions

    assert set(get_args(TextPositionOptions)) == set(_TEXT_POSITIONS)


@pytest.mark.usefixtures('patch_app_console')
@pytest.mark.parametrize(
    ('tokens', 'remedy'),
    [
        ('--outline', 'Omit `--outline`'),
        # Normalizing is the way to keep the shared camera which was asked for
        ('--link', 'Use `--no-link` to fit each subplot to its own mesh, or `--normalize`'),
    ],
)
def test_compare_too_small_warning_advises_the_command(
    tmp_example_dir: Path,
    capsys: pytest.CaptureFixture,
    mocker: MockerFixture,
    tokens: str,
    remedy: str,
):
    """Test that the advice for a barely visible mesh names the options of this command.

    ``pyvista.plot_compare`` suggests its own arguments, which are not the ones a command line
    user has to hand: the outline is drawn by this command rather than given to it.
    """
    for name, mesh in [('tiny', pv.Sphere(radius=0.02)), ('huge', pv.Cone(height=5.0))]:
        mesh.save(tmp_example_dir / f'{name}.vtp')

    # The comparison itself is drawn for real, warnings and all, but not shown: these
    # tests are run by a job which does no plotting, as every other one here mocks
    mocker.patch.object(pv.Plotter, 'show')
    main(f'compare tiny.vtp huge.vtp {tokens} --off-screen')

    _, err = capture_out_err(capsys)
    # The message is wrapped and padded to the width of the panel it is printed in
    flattened = ' '.join(err.replace('│', ' ').split())
    assert 'too small to make out' in flattened
    assert remedy in flattened
    # The arguments of `plot_compare` are not mentioned, since they cannot be given here
    assert 'reference_mesh' not in flattened
    assert 'link=False' not in flattened


# Pinned so the panel below is not rendered at a width or style of the environment's choosing
@pytest.mark.usefixtures('patch_app_console')
def test_compare_too_small_warning_is_printed_before_the_plot_is_shown(
    tmp_example_dir: Path, capsys: pytest.CaptureFixture, mocker: MockerFixture
):
    """Test that the advice is printed before the window opens, not after it closes.

    ``pyvista.plot_compare`` raises every one of its warnings well before it shows the window,
    but the interactive window blocks until it is closed, and warnings only caught
    with ``warnings.catch_warnings(record=True)`` are not printed until whoever caught
    them chooses to. Printing them only after ``show`` returns would leave a command
    line user staring at a plot with no idea anything was wrong until they closed it.
    """
    for name, mesh in [('tiny', pv.Sphere(radius=0.02)), ('huge', pv.Cone(height=5.0))]:
        mesh.save(tmp_example_dir / f'{name}.vtp')

    printed_before_shown = []

    def fake_show(*args, **kwargs):  # noqa: ARG001
        _, err = capsys.readouterr()
        # Flatten the wrapping and padding of the panel, as the tests above do
        printed_before_shown.append(' '.join(err.replace('│', ' ').split()))

    mocker.patch.object(pv.Plotter, 'show', fake_show)
    main('compare tiny.vtp huge.vtp --link --off-screen')

    assert len(printed_before_shown) == 1
    assert 'too small to make out' in printed_before_shown[0]


def test_compare_forwards_other_warnings(tmp_compare_files: list[Path], mocker: MockerFixture):
    """Test that a warning this command has nothing to add to is still raised."""

    def warn(**kwargs):  # noqa: ARG001
        warnings.warn('something else entirely', UserWarning, stacklevel=2)

    mocker.patch.object(pv, 'plot_compare', side_effect=warn)

    names = ' '.join(path.name for path in tmp_compare_files)
    with pytest.warns(UserWarning, match='something else entirely'):
        main(f'compare {names}')


def test_compare_glob_expands_files(tmp_compare_files: list[Path], mock_plot_compare: MagicMock):
    """Test that glob patterns are expanded, as they are for the plot command."""
    main('compare *.vtp')

    assert len(mock_plot_compare.call_args.kwargs['datasets']) == len(tmp_compare_files)


@pytest.mark.usefixtures('patch_app_console')
def test_compare_one_file_raises(tmp_compare_files: list[Path], capsys: pytest.CaptureFixture):
    """Test that comparing a single file points at the plot command instead."""
    with pytest.raises(SystemExit) as e:
        main(f'compare {tmp_compare_files[0].name}')

    assert e.value.code == 1
    out, err = capture_out_err(capsys)
    assert out == ''
    assert 'At least two readable paths are needed to compare, got 1.' in err
    assert 'pyvista plot' in err


@pytest.mark.usefixtures('patch_app_console')
def test_compare_raises(tmp_compare_files: list[Path], capsys: pytest.CaptureFixture):
    """Test that the compare CLI reports exceptions raised by pv.plot_compare."""
    names = ' '.join(path.name for path in tmp_compare_files)
    with pytest.raises(SystemExit) as e:
        main(f'compare {names} --labels only-one')

    assert e.value.code == 1
    out, err = capture_out_err(capsys)
    assert out == ''
    assert 'The following exception has been raised when calling  ' in err
    assert 'pv.plot_compare' in err
    assert 'Number of labels (1) must match the number of datasets (2).' in err
