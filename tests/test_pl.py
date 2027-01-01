"""carmel.pl is scanpy.pl plus carmel's own plots: no module of carmel's may hide a scanpy.pl name."""

import scanpy.pl

import carmel as cm


def test_scanpy_names():
    hidden = [n for n in dir(scanpy.pl) if not n.startswith("_") and getattr(cm.pl, n) is not getattr(scanpy.pl, n)]
    assert not hidden, hidden
