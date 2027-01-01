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

Datasets are scanpy's, and pl is scanpy.pl plus sjanpy's plots: every slot carmel writes is the one scanpy
writes, so sc.pl / sc.get read it unchanged.

From sjanpy (carmel's predecessor; its history is in this repository):
    pl     embeddings, stacked bars, Nebulosa densities, dot plots, volcano plots
    pp     gene filters (genecraft), stratified_split, prepare_hvg_sample / compute_hvg (on carmel's HVG)
    tl     fast_two_group_deg / compute_nested_deg_df (eca-deg), PearsonResidualsScaler
           (sjanpy's gpuleiden is gone: tl.leiden(device="gpu"))
    ml     deprecated; not imported by default (import carmel.ml)
"""

from scanpy import datasets, settings  # noqa: F401

from . import io, pl, pp, tl  # noqa: F401
from .io import read_h5ad, read_zarr  # noqa: F401

__version__ = "0.1.0"
