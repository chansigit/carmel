Installation
============

carmel compiles a small C extension (a C compiler with OpenMP, Cython and numpy); the eca engines come from PyPI.

.. code-block:: bash

   pip install git+https://github.com/chansigit/carmel

``carmel.ml`` (deprecated) needs the ``ml`` extra (torch, h5py, safetensors):

.. code-block:: bash

   pip install "carmel[ml] @ git+https://github.com/chansigit/carmel"

For development:

.. code-block:: bash

   git clone https://github.com/chansigit/carmel.git
   cd carmel
   pip install -e ".[dev]"

carmel needs Python >= 3.11.
