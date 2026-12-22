.. _fixed_mesh_playback:

Reuse a Surface During Time-Series Playback
===========================================

Drawing an :class:`~pyvista.UnstructuredGrid` with
:meth:`~pyvista.Plotter.add_mesh` extracts its boundary surface. Updating the
grid's values can repeat that extraction. For a mesh whose points and cells
stay fixed, extract the surface once and update its values instead.

This example writes small VTKHDF snapshots and a file-series index, then reads
them with :class:`~pyvista.SeriesReader`. It requires VTK 9.4 or newer for
writing VTKHDF. The same surface update applies to frames returned by
:class:`~pyvista.HDFReader` from a single temporal VTKHDF file.

.. pyvista-plot::

    >>> import json
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> import numpy as np
    >>> import pyvista as pv

    >>> temporary = TemporaryDirectory()
    >>> directory = Path(temporary.name)
    >>> grid = pv.ImageData(
    ...     dimensions=(14, 11, 9), spacing=(0.1, 0.1, 0.1)
    ... ).cast_to_unstructured_grid()
    >>> grid = grid.clip(normal=(1, 0.4, 0.2), origin=(0.4, 0.3, 0.2))
    >>> files = []
    >>> for time in (0.0, 0.25, 0.5, 0.75):
    ...     x, y, z = grid.points.T
    ...     grid['temperature'] = np.sin(2 * np.pi * (x + time)) + 0.2 * y
    ...     name = f'frame-{len(files)}.vtkhdf'
    ...     grid.save(directory / name)
    ...     files.append({'name': name, 'time': time})
    ...
    >>> series = directory / 'frames.vtkhdf.series'
    >>> _ = series.write_text(
    ...     json.dumps({'file-series-version': '1.0', 'files': files})
    ... )
    >>> reader = pv.get_reader(series)

    >>> first = reader.read()
    >>> surface = first.extract_surface(algorithm='geometry')
    >>> point_ids = surface.point_data['vtkOriginalPointIds']
    >>> temperature = surface.point_data['temperature']
    >>> pl = pv.Plotter()
    >>> _ = pl.add_mesh(
    ...     surface,
    ...     scalars='temperature',
    ...     cmap='coolwarm',
    ...     clim=(-1.2, 1.2),
    ...     lighting=False,
    ...     show_edges=True,
    ...     scalar_bar_args={'title': 'Temperature'},
    ... )
    >>> pl.view_isometric()
    >>> pl.open_gif(directory / 'playback.gif', fps=2)

    >>> for index in (0, 2, 1, 3, 0, 3):
    ...     reader.set_active_time_point(index)
    ...     frame = reader.read()
    ...     temperature[:] = frame.point_data['temperature'][point_ids]
    ...     x, y, z = surface.points.T
    ...     expected = (
    ...         np.sin(2 * np.pi * (x + reader.active_time_value))
    ...         + 0.2 * y
    ...     )
    ...     assert np.allclose(temperature, expected)
    ...     x, y, z = frame.points.T
    ...     expected_volume = (
    ...         np.sin(2 * np.pi * (x + reader.active_time_value))
    ...         + 0.2 * y
    ...     )
    ...     assert np.allclose(frame['temperature'], expected_volume)
    ...     pl.write_frame()
    ...
    >>> pl.show()

    The final field on the reused surface:

    >>> surface.plot(
    ...     scalars='temperature',
    ...     cmap='coolwarm',
    ...     clim=(-1.2, 1.2),
    ...     lighting=False,
    ...     show_edges=True,
    ...     scalar_bar_args={'title': 'Temperature'},
    ...     cpos='iso',
    ... )

    >>> del reader
    >>> temporary.cleanup()

``vtkOriginalPointIds`` maps each surface point to its volume point. The slice
assignment changes the surface's existing array, keeping the mesh and actor.
The assertions check the displayed values and that the volume data remain
unchanged, including after backward steps and revisits. Fixed color limits
keep the colors comparable between frames.

This mapping assumes linear cells and constant point coordinates, connectivity,
point ordering, array shape, and array type. Extract a new surface when those
change. Nonlinear cells can introduce interpolated surface points, so they need
additional handling. For cell fields, map through
``surface.cell_data['vtkOriginalCellIds']`` instead.

The surface contains no interior values. Volume rendering with
:meth:`~pyvista.Plotter.add_volume` and filters such as slices still need the
full volume. Surface reuse reduces repeated boundary extraction; each
:meth:`~pyvista.BaseReader.read` still returns a complete frame, and rendering
and data loading remain part of each update.
