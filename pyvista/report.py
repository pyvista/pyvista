"""Module managing errors."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from types import ModuleType  # noqa: TC003

import scooby

from pyvista._vtk import _VTK_ROOT
from pyvista.core.formatting_html import _key_value_section
from pyvista.core.formatting_html import build_repr_html

# ``{pkg}`` is filled with the selected VTK backend (vtkmodules or cvista) in `_run`.
_cmd_render_window_info = """
from {pkg}.vtkRenderingCore import vtkRenderer, vtkRenderWindow
import {pkg}.vtkRenderingOpenGL2
ren = vtkRenderer()
win = vtkRenderWindow()
win.OffScreenRenderingOn()
if hasattr(win, 'SetConnectContextToNSView'):
    win.SetConnectContextToNSView(False)
win.AddRenderer(ren)
win.Render()
print(win.ReportCapabilities())
print('vtkRenderWindow class name: ', win.GetClassName())
"""

_cmd_math_text = """
import {pkg}.vtkRenderingFreeType
import {pkg}.vtkRenderingMatplotlib
print({pkg}.vtkRenderingFreeType.vtkMathTextFreeTypeTextRenderer().MathTextIsSupported())
"""

# Printed between the output of the two commands when they share a subprocess.
_SEPARATOR = '--- MathText ---'


def _run(cmd: str) -> subprocess.CompletedProcess[bytes]:
    """Run ``cmd`` with the interpreter that is running PyVista."""
    return subprocess.run(
        [sys.executable, '-c', cmd.format(pkg=_VTK_ROOT)], check=False, capture_output=True
    )


def _get_cached_render_window_info(attr_name: str = '') -> str:
    """Return the render window report, or one attribute parsed out of it."""
    if not (info := getattr(_get_cached_render_window_info, 'info', '')):
        # an OpenGL context MUST be opened before trying to do this.
        proc = _run(_cmd_render_window_info)
        info = '' if proc.returncode else proc.stdout.decode()
        # Cache the value for the next call
        _get_cached_render_window_info.info = info  # type: ignore[attr-defined, ty:missing-attribute]
    if attr_name:
        regex = re.compile(f'{attr_name}:(.+)\n')
        try:
            value = regex.findall(info)[0]
        except IndexError:
            msg = f'Unable to parse rendering information for the {attr_name}.'
            raise RuntimeError(msg) from None
        return value.strip()
    return info


def get_gpu_info() -> str:  # numpydoc ignore=RT01
    """Get all information about the GPU."""
    return _get_cached_render_window_info()


def _get_render_window_class() -> str:  # numpydoc ignore=RT01
    """Get the render window class."""
    return _get_cached_render_window_info('vtkRenderWindow class name')


def check_matplotlib_vtk_compatibility() -> bool:
    """Check if VTK and Matplotlib versions are compatible for MathText rendering.

    MathText rendering is only supported with Matplotlib >= 3.6

    Other versions of Matplotlib will work without errors, but some features
    (like MathText/LaTeX rendering) may silently fail.

    Returns
    -------
    bool
        True if the versions of VTK and Matplotlib are compatible for MathText
        rendering, False otherwise.

    Raises
    ------
    RuntimeError
        If the versions of VTK and Matplotlib cannot be checked.

    """
    import matplotlib as mpl  # noqa: PLC0415

    mpl_vers = tuple(map(int, mpl.__version__.split('.')[:2]))
    return mpl_vers >= (3, 6)


def check_math_text_support() -> bool:
    """Check if MathText and LaTeX symbols are supported.

    Returns
    -------
    bool
        ``True`` if both MathText and LaTeX symbols are supported, ``False``
        otherwise.

    """
    # Something seriously sketchy is happening with this VTK code
    # It seems to hijack stdout and stderr?
    # See https://github.com/pyvista/pyvista/issues/4732
    # This is a hack to get around that by executing the code in a subprocess
    # and capturing the output:
    # _vtk.vtkMathTextFreeTypeTextRenderer().MathTextIsSupported()
    if (is_supported := getattr(check_math_text_support, 'is_supported', None)) is None:
        proc = _run(_cmd_math_text)
        is_supported = _cache_math_text_support('' if proc.returncode else proc.stdout.decode())
    return is_supported


def _cache_math_text_support(output: str) -> bool:
    """Cache and return the MathText support given the output of ``_cmd_math_text``."""
    is_supported = output.strip() == 'True' and check_matplotlib_vtk_compatibility()
    check_math_text_support.is_supported = is_supported  # type: ignore[attr-defined, ty:missing-attribute]
    return is_supported


def _cache_report_info() -> None:
    """Cache the render window info and MathText support using one subprocess."""
    if (
        getattr(_get_cached_render_window_info, 'info', '')
        or getattr(check_math_text_support, 'is_supported', None) is not None
    ):
        return
    separate = f'print({_SEPARATOR!r}, flush=True)'
    proc = _run(_cmd_render_window_info + separate + _cmd_math_text)
    info, separator, math_text = proc.stdout.decode().partition(_SEPARATOR)
    # The separator is only reached when the render window query succeeds.
    if separator:
        _get_cached_render_window_info.info = info  # type: ignore[attr-defined, ty:missing-attribute]
        # Any other result is left for ``check_math_text_support`` to query on its own.
        if not proc.returncode and math_text.strip() == 'True':
            _cache_math_text_support(math_text)


class GPUInfo:
    """A class to hold GPU details."""

    def __init__(self) -> None:
        """Instantiate a container for the GPU information."""
        self._gpu_info = get_gpu_info()

    @property
    def renderer(self) -> str:  # numpydoc ignore=RT01
        """GPU renderer name."""
        return _get_cached_render_window_info('OpenGL renderer string')

    @property
    def version(self) -> str:  # numpydoc ignore=RT01
        """GPU renderer version."""
        return _get_cached_render_window_info('OpenGL version string')

    @property
    def vendor(self) -> str:  # numpydoc ignore=RT01
        """GPU renderer vendor."""
        return _get_cached_render_window_info('OpenGL vendor string')

    def get_info(self) -> list[tuple[str, str]]:
        """All GPU information as tuple pairs.

        Returns
        -------
        list[tuple[str, str]]
            Tuples of ``(key, info)``.

        """
        return [
            ('GPU Vendor', self.vendor),
            ('GPU Renderer', self.renderer),
            ('GPU Version', self.version),
        ]

    def _repr_html_(self) -> str:
        """HTML representation for Jupyter notebooks."""
        return build_repr_html(
            type(self).__name__,
            'GPUInfo',
            sections=[_key_value_section('GPU', self.get_info())],
            text_repr=str(self),
        )

    def __repr__(self) -> str:
        """Representation method."""
        return f'<{type(self).__name__} object at {hex(id(self))}>'

    def __str__(self) -> str:
        """Return a human-readable string representation."""
        content = '\n'
        for k, v in self.get_info():
            content += f'{k:>18} : {v}\n'
        content += '\n'
        return content


class Report(scooby.Report):
    """Generate a PyVista software environment report.

    .. note::
        This class is also available via command-line interface. See
        :ref:`pyvista report <cli_report>` for details.

    See :ref:`configuration` for every setting PyVista reads from the
    environment.

    Parameters
    ----------
    additional : sequence[types.ModuleType], sequence[str]
        List of packages or package names to add to output information.

    ncol : int, default: 3
        Maximum number of columns in the HTML representation.

    text_width : int, default: 80
        The text width for non-HTML display modes.

    sort : bool, default: False
        Alphabetically sort the packages.

    gpu : bool, default: True
        Gather information about the GPU. Defaults to ``True`` but if
        experiencing rendering issues, pass ``False`` to safely generate a
        report.

    downloads : bool, default: False
        Gather information about downloads. If ``True``, includes:
        - The local user data path (where downloads are saved)
        - The data source (where files are downloaded from)
        - Whether local file caching is enabled for the data source

        These are the resolved values in use, derived from the
        :envvar:`PYVISTA_USERDATA_PATH` and :envvar:`PYVISTA_DATA`
        environment variables. Pass ``env_vars=True`` to also list the
        raw variables as set.

        .. versionadded:: 0.47

    env_vars : bool, default: False
        List any set ``PYVISTA_*`` environment variables. These are the
        raw inputs read from the environment, not the settings derived
        from them; for the derived download settings, see
        ``downloads``. Values may include local file paths (such as a
        user name), so only enable this when sharing the report is
        acceptable.

        .. versionadded:: 0.49

    Examples
    --------
    >>> import pyvista as pv
    >>> pv.Report()  # doctest:+SKIP
      Date: Fri Oct 28 15:54:11 2022 MDT
    <BLANKLINE>
                    OS : Linux
                CPU(s) : 6
               Machine : x86_64
          Architecture : 64bit
                   RAM : 62.6 GiB
           Environment : IPython
           File system : ext4
            GPU Vendor : NVIDIA Corporation
          GPU Renderer : Quadro P2000/PCIe/SSE2
           GPU Version : 4.5.0 NVIDIA 470.141.03
    <BLANKLINE>
      Python 3.8.10 (default, Jun 22 2022, 20:18:18)  [GCC 9.4.0]
    <BLANKLINE>
               pyvista : 0.37.dev0
                   vtk : 9.1.0
                 numpy : 1.23.3
               imageio : 2.22.0
                scooby : 0.7.1.dev1+gf097dad
                 pooch : v1.6.0
            matplotlib : 3.6.0
               IPython : 7.31.0
              colorcet : 3.0.1
               cmocean : 2.0
                 scipy : 1.9.1
                  tqdm : 4.64.1
                meshio : 5.3.4
            jupyterlab : 3.4.7

    """

    def __init__(
        self,
        additional: list[str | ModuleType] | None = None,
        *,
        ncol: int = 3,
        text_width: int = 80,
        sort: bool = False,
        gpu: bool = True,
        downloads: bool = False,
        env_vars: bool = False,
    ) -> None:
        """Generate a :class:`scooby.Report` instance."""
        # Mandatory packages
        core: list[str | ModuleType] = [
            'pyvista',
            'vtk',
            'numpy',
            'matplotlib',
            'scooby',
            'pooch',
            'pillow',
            'typing-extensions',
            'cyclopts',
            'pyvista-validation',
        ]

        # Optional packages.
        optional: list[str | ModuleType] = [
            # cvista extra (alternative VTK backend)
            'cvista',
            # Misc.
            'pyobjc-framework-Cocoa',
            'pytest-pyvista',
            'pyvistaqt',
            'PyQt5',
            'IPython',
            'scipy',
            'tqdm',
            # io extras
            'fsspec',
            'imageio',
            'meshio',
            'pyvista-frd-reader',
            'pyvista-miniply',
            'pyvista-stl',
            'pyvista-zstd',
            # colormaps extras
            'cmcrameri',
            'cmocean',
            'colorcet',
            # jupyter extras (and related)
            'trame-pyvista',
            'ipywidgets',
            'jupyterlab',
            'playwright',
            'nest-asyncio2',
        ]

        # Information about the GPU - catch all Exception in case there is a rendering
        # bug that the user is trying to report.
        if gpu:
            try:
                _cache_report_info()
                extra_meta = GPUInfo().get_info()
            except Exception:  # noqa: BLE001 - the report must not fail
                extra_meta = [
                    ('GPU Details', 'error'),
                ]
        else:
            extra_meta = [
                ('GPU Details', 'None'),
            ]

        if gpu:
            try:
                render_window = _get_render_window_class()
            except Exception:  # noqa: BLE001 - the report must not fail
                render_window = 'error'
        else:
            render_window = 'None'
        extra_meta.append(('Render Window', render_window))

        extra_meta.append(('MathText Support', str(check_math_text_support())))
        if downloads:
            user_data_path, vtk_data_source, file_cache = _get_downloads_info()
            extra_meta.extend(
                [
                    ('User Data Path', user_data_path),
                    ('Data Source', vtk_data_source),
                    ('File Cache', str(file_cache)),
                ]
            )

        if env_vars:
            extra_meta.extend(_get_set_env_vars())

        scooby.Report.__init__(
            self,
            additional=additional,
            core=core,
            optional=optional,
            ncol=ncol,
            text_width=text_width,
            sort=sort,
            extra_meta=extra_meta,
        )

    def _repr_html_(self) -> str:
        """HTML representation for Jupyter notebooks."""
        info = self.to_dict()
        system_keys = (
            'OS',
            'CPU(s)',
            'Machine',
            'Architecture',
            'RAM',
            'Environment',
            'File system',
        )
        system = [(key, str(info[key])) for key in system_keys if key in info]
        system += [(str(key), str(value)) for key, value in self._extra_meta]  # type: ignore[ty:not-iterable]
        text = str(self)
        metadata = [('Python', [('', self.sys_version)], '')]
        if self.mkl_info:
            metadata.append(('MKL', [('', self.mkl_info)], ''))
        sections = [
            _key_value_section('System', system, max_columns=self.ncol),
            _key_value_section(
                'Packages',
                [(name, str(version)) for name, version in self.packages.items()],
                muted_values=('Module not found', 'Version unknown'),
                max_columns=self.ncol,
            ),
        ]
        return build_repr_html(
            'Report',
            'Report',
            header_badges=[self.date],
            metadata=metadata,
            sections=sections,
            text_repr=text,
            header_copy=text,
        )


def _get_set_env_vars() -> list[tuple[str, str]]:
    """Return name-value pairs for all set ``PYVISTA_*`` environment variables."""
    return [
        (name, value) for name, value in sorted(os.environ.items()) if name.startswith('PYVISTA_')
    ]


def _get_downloads_info() -> tuple[str, str, bool]:
    """Return the user data path, the data source and whether files are cached."""
    from pyvista.examples.downloads import _FILE_CACHE  # noqa: PLC0415
    from pyvista.examples.downloads import SOURCE  # noqa: PLC0415
    from pyvista.examples.downloads import USER_DATA_PATH  # noqa: PLC0415

    return USER_DATA_PATH, SOURCE, _FILE_CACHE
