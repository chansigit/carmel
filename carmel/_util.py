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
