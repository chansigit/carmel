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
