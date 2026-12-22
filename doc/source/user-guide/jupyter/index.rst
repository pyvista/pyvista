.. _jupyter_plotting:

Jupyter Notebook Plotting
=========================
Plot with ``pyvista`` interactively within a `Jupyter
<https://jupyter.org/>`_ notebook.

.. note::
   We recommend using the Trame-based backend. See :ref:`trame_jupyter`.


Supported Modules
~~~~~~~~~~~~~~~~~
The PyVista module supports a variety of backends when plotting within
a Jupyter notebook:

* Server and client-side rendering with PyVista streaming to the notebook through
  `trame-pyvista <https://github.com/pyvista/trame-pyvista>`_, built on
  `trame <https://github.com/Kitware/trame/>`_
* Static images.


.. toctree::
   :maxdepth: 1

   trame


Marimo Notebooks
~~~~~~~~~~~~~~~~
PyVista also plots inline in `marimo <https://marimo.io/>`_ notebooks.
marimo is a separate notebook, not part of Jupyter and not a Jupyter backend.
PyVista shows plots in it through the same backends it uses in Jupyter, so the
backend settings below apply to both, even though their names say Jupyter.
Install marimo and the ``marimo`` extra:

.. code-block:: bash

    pip install marimo 'pyvista[marimo]'

:func:`Plotter.show() <pyvista.Plotter.show>` then shows an interactive plot
in the cell output, as it does in Jupyter. Without the extra, plots are static
images.
Every example in this documentation also downloads as a marimo notebook.
Each download lists its dependencies and the ``uv`` command that runs it.


Usage With PyVista
~~~~~~~~~~~~~~~~~~
There are two ways to set the jupyter plotting backend. First, it can
be done on a plot by plot basis by setting the ``jupyter_backend`` parameter in
either :func:`Plotter.show() <pyvista.Plotter.show>` or :func:`dataset.plot()
<pyvista.DataSet.plot>`. You can also set it globally with the
:func:`pyvista.set_jupyter_backend` or the
:envvar:`PYVISTA_JUPYTER_BACKEND` environment variable (see
:ref:`configuration`). Custom backends are also supported with
:func:`pyvista.register_jupyter_backend`. For further details:


.. code-block:: python

    import pyvista as pv

    pv.set_jupyter_backend('trame')

.. autosummary::

   ~pyvista.register_jupyter_backend
   ~pyvista.registered_jupyter_backends
   ~pyvista.set_jupyter_backend
