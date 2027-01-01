"""carmel: a minimal scanpy-like single-cell toolkit on AnnData, built on the eca-* engines.

    pp.pca                eca-pca         (scales the HVGs itself: no pp.scale step, X stays log-normalised)
    pp.neighbors          eca-neighbors (exact kNN) + eca-umap's fuzzy graph
    tl.umap               eca-umap layout of that graph
    tl.leiden             eca-leiden
    tl.rank_genes_groups  eca-deg (Wilcoxon)
    pp.scrublet           eca-doublet (Scrublet at scanpy's defaults, exact neighbours)
    read_h5ad, read_zarr  carmel.io: whole or partial reads (cells, genes, slots) or only the description,
                          chunks decoded in parallel
    pp.filter_cells, pp.filter_genes, pp.calculate_qc_metrics, pp.normalize_total, pp.log1p
                          carmel's C kernels (_pp.h), multithreaded, scanpy's results bit for bit
    pp.highly_variable_genes ("seurat", "cell_ranger")
                          carmel's C kernel, multithreaded: scanpy's method, statistics equal to about 1e-7

Datasets and plotting are scanpy's (pl is scanpy.pl): every slot carmel writes is the one scanpy writes, so
sc.pl / sc.get read it unchanged.
"""

from scanpy import datasets, pl, settings  # noqa: F401

from . import io, pp, tl  # noqa: F401
from .io import read_h5ad, read_zarr  # noqa: F401

__version__ = "0.0.1"
