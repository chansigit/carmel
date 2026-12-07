import os


def threads(n):
    return len(os.sched_getaffinity(0)) if n is None else int(n)
