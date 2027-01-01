import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup

# No FMA contraction and no -ffast-math: the kernels reproduce scanpy's sums operation for operation.
args = ["-O3", "-fopenmp", "-ffp-contract=off", "-fno-math-errno"]
ext = Extension("carmel._core", ["carmel/_core.pyx"], include_dirs=[np.get_include(), "carmel"],
                depends=["carmel/_pp.h"], define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_17_API_VERSION")],
                extra_compile_args=args, extra_link_args=["-fopenmp"], libraries=["m"])
setup(ext_modules=cythonize([ext], compiler_directives={"language_level": "3", "boundscheck": False,
                                                        "wraparound": False}))
