"""carmel: a minimal scanpy-like single-cell toolkit on AnnData, built on the eca-* engines.

    pp.pca                eca-pca         (scales the HVGs itself: no pp.scale step, X stays log-normalised)
    pp.neighbors          eca-neighbors (exact kNN) + eca-umap's fuzzy graph
    tl.umap               eca-umap layout of that graph
    tl.leiden             eca-leiden
    tl.rank_genes_groups  eca-deg (Wilcoxon)

QC, normalisation, HVG selection, datasets and plotting are scanpy's (pp re-exports them, pl is scanpy.pl):
every slot carmel writes is the one scanpy writes, so sc.pl / sc.get read it unchanged.
"""

from scanpy import datasets, pl, read_h5ad, settings  # noqa: F401

from . import pp, tl  # noqa: F401

__version__ = "0.0.1"
