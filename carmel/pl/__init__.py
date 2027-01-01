"""Plotting: scanpy's ``sc.pl`` (every name not defined here is scanpy's), plus the plots carmel took over
from sjanpy: embeddings, stacked bars, Nebulosa densities, dot plots and volcano plots.
"""

from ._embedding import fancy_embedding_pro
from ._barplot import plot_stacked_bar_repel
from ._nebulosa import (
    silverman_bandwidth,
    wkde2d,
    wkde3d,
    nebulosa_density,
)
from ._dotplot import (
    complex_dotplot,
    get_dotplot_df,
    fan_dotplot,
)
from ._volcano import (
    plot_volcano,
    plot_cluster_deg_jitter_highlight,
)


def __getattr__(name):
    import scanpy.pl

    return getattr(scanpy.pl, name)
