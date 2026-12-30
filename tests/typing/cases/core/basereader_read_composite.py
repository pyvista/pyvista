"""Typing cases for :meth:`pyvista.BaseReader.read` of a composite format."""

from __future__ import annotations

from type_assert import assert_types
from type_assert import skip_runtime

import pyvista as pv
from pyvista.core.utilities.reader import _GLTFBlock

with skip_runtime(reason='these readers need a file which is not built in'):
    # A reader of a composite format binds the type of its blocks
    assert_types(pv.FluentReader('mesh.cas').read(), pv.MultiBlock[pv.UnstructuredGrid | None])
    assert_types(
        pv.ExodusIIReader('mesh.e').read(),
        pv.MultiBlock[pv.MultiBlock[pv.UnstructuredGrid | None]],
    )
    assert_types(pv.VRMLReader('mesh.wrl').read(), pv.MultiBlock[pv.PolyData])

    # Blocks nested to a depth which depends on the file are a recursive type
    assert_types(pv.GLTFReader('mesh.glb').read(), pv.MultiBlock[_GLTFBlock])
