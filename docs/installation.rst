Installation
============

carmel (`PyPI <https://pypi.org/project/carmel/>`_) and the eca engines are on PyPI as manylinux2014 wheels for Linux x86_64, Python 3.12 (glibc 2.17 and newer).

.. code-block:: bash

   pip install carmel

Elsewhere pip builds carmel's small C extension from source (a C compiler with OpenMP); eca-doublet ships cp312 wheels only.

``carmel.ml`` (deprecated) needs the ``ml`` extra (torch, h5py, safetensors):

.. code-block:: bash

   pip install "carmel[ml]"

For development:

.. code-block:: bash

   git clone https://github.com/chansigit/carmel.git
   cd carmel
   pip install -e ".[dev]"

carmel needs Python >= 3.11.
