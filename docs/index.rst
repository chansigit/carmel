carmel
======

**C-Accelerated RNA Matrix Engine and Library**

A scanpy-like single-cell toolkit on `AnnData <https://anndata.readthedocs.io/>`_: the core steps run on the eca
engines and preprocessing on carmel's own C kernels, with the results of
`Scanpy <https://scanpy.readthedocs.io/>`_. The :doc:`pbmc3k tutorial <tutorials/pbmc3k>` walks through a whole
analysis, and the :doc:`API reference <api/index>` documents every function.
Install it from `PyPI <https://pypi.org/project/carmel/>`_ with ``pip install carmel``; the source is on
`GitHub <https://github.com/chansigit/carmel>`_.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - carmel
     - computed by
   * - ``read_h5ad``, ``read_zarr``
     - carmel.io: whole or partial reads (cells, genes, slots) or only the description; chunks decoded in parallel
   * - ``pp.filter_cells``, ``filter_genes``, ``calculate_qc_metrics``, ``normalize_total``, ``log1p``
     - carmel's C kernels, multithreaded: scanpy's results bit for bit
   * - ``pp.highly_variable_genes`` (seurat, cell_ranger, with or without ``batch_key``)
     - carmel's C kernel: scanpy's method and slots, statistics equal to about 1e-7
   * - ``pp.scrublet``
     - `eca-doublet <https://github.com/chansigit/eca-doublet>`_ (scanpy's defaults; exact neighbours)
   * - ``pp.pca``
     - `eca-pca <https://github.com/chansigit/eca-pca>`_ (scales the HVGs itself: no ``pp.scale``)
   * - ``pp.neighbors``
     - `eca-neighbors <https://github.com/chansigit/eca-neighbors>`_ exact kNN + eca-umap's fuzzy graph
   * - ``tl.umap``
     - `eca-umap <https://github.com/chansigit/eca-umap>`_
   * - ``tl.leiden``
     - `eca-leiden <https://github.com/chansigit/eca-leiden>`_ (same labels for any thread count)
   * - ``tl.rank_genes_groups``
     - `eca-deg <https://github.com/chansigit/eca-deg>`_ (Wilcoxon)

``device="gpu"`` runs ``pp.pca``, ``pp.neighbors`` (the fuzzy graph; the kNN search stays exact on the CPU),
``tl.umap``, ``tl.leiden``, ``tl.rank_genes_groups`` and ``tl.fast_two_group_deg`` on the eca engines' CUDA code.

Benchmarks against scanpy are in the `README <https://github.com/chansigit/carmel#readme>`_.

carmel was sjanpy until 2026-12; it kept sjanpy's modules:

- **carmel.pl** -- embeddings, dotplots, bar plots, volcano plots, Nebulosa density (next to scanpy's ``sc.pl``)
- **carmel.tl** -- two-group and within-cluster differential expression (on eca-deg), Pearson residuals
- **carmel.pp** -- artifact-gene filters, stratified splitting, HVGs of a subsample of an h5ad file
- **carmel.ml** -- (deprecated) machine learning: h5ad I/O, standardization, dataset building (safetensors/pt), GPU/streaming datasets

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
