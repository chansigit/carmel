import os


def threads(n):
    """Number of threads for an eca engine call.

    Parameters
    ----------
    n : int or None
        Explicit thread count, or None for every CPU of the process's affinity mask
        (``len(os.sched_getaffinity(0))``: the CPUs Slurm granted, not the node's total).

    Returns
    -------
    int
        The thread count to pass on.
    """
    return len(os.sched_getaffinity(0)) if n is None else int(n)


def canonical(m):
    """Sort a sparse matrix's indices and merge duplicates in place (eca-deg needs them sorted; scipy and scanpy
    accept either). Same matrix, no copy; anything else passes through."""
    if hasattr(m, "has_canonical_format") and not m.has_canonical_format:
        m.sum_duplicates()
    return m


def device_arg(device, what):
    """Check a ``device`` argument ("cpu" or "gpu"); for "gpu", raise unless a CUDA device is visible."""
    if device not in ("cpu", "gpu"):
        raise ValueError(f"{what}: device must be 'cpu' or 'gpu', not {device!r}")
    if device == "gpu":
        import eca_umap

        if eca_umap.gpu_count() == 0:
            raise RuntimeError(f"{what}(device='gpu'): no CUDA GPU visible to this process")
    return device
