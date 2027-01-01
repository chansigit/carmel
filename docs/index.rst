carmel
======

**C-Accelerated RNA Matrix Engine and Library**

A scanpy-like single-cell toolkit on `AnnData <https://anndata.readthedocs.io/>`_: the core steps run on the eca
engines and preprocessing on carmel's own C kernels, with the results of
`Scanpy <https://scanpy.readthedocs.io/>`_. carmel was sjanpy until 2026-12; these pages document the modules it
took over from sjanpy (the README covers the rest):

- **carmel.pl** -- Plotting: embeddings, dotplots, bar plots, volcano plots, Nebulosa density
- **carmel.tl** -- Tools: differential expression (eca-deg), Pearson residuals normalization
- **carmel.pp** -- Preprocessing: gene filtering, stratified splitting, HVG selection
- **carmel.ml** -- (deprecated) Machine Learning: h5ad I/O, standardization, dataset building (safetensors/pt), GPU/streaming datasets

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   installation

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   tutorials/index

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/index
