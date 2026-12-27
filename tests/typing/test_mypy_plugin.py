from __future__ import annotations

import pytest

import pyvista as pv
from pyvista import _vtk
from pyvista._version import _is_deprecation_due
from pyvista.core.errors import PyVistaDeprecationWarning
from pyvista.typing import mypy_plugin


def test_promote_type_deprecated():
    if _is_deprecation_due((0, 53)):  # pragma: no cover
        msg = 'Convert this deprecation warning into an error.'
        raise RuntimeError(msg)

    class Foo:
        pass

    with pytest.warns(PyVistaDeprecationWarning, match='have no effect'):
        decorator = mypy_plugin.promote_type(float)
    assert decorator(Foo) is Foo


def test_plugin_has_no_hooks():
    from mypy.plugin import Plugin

    plugin = mypy_plugin.plugin('1.0')
    assert issubclass(plugin, Plugin)
    assert plugin.get_class_decorator_hook is Plugin.get_class_decorator_hook


@pytest.mark.parametrize(
    ('klass', 'vtk_class'),
    [(pv.DataObject, _vtk.vtkDataObject), (pv.DataSet, _vtk.vtkDataSet)],
)
def test_vtk_base_is_static_only(klass, vtk_class):
    assert vtk_class not in klass.__mro__
