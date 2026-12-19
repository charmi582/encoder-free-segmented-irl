"""Load CALVIN's pickled .npy annotation files with a restricted unpickler.

Only numpy array reconstruction and plain builtins are allowed, so no arbitrary code runs.
"""
import io
import pickle
import numpy as np

_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"), ("builtins", "dict"), ("builtins", "list"),
    ("builtins", "tuple"), ("builtins", "str"), ("builtins", "int"), ("builtins", "float"),
    ("_codecs", "encode"), ("collections", "OrderedDict"),
}


class _U(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load_pickled_npy(path):
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        assert dtype.hasobject
        obj = _U(f).load()
    return obj
