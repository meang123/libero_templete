"""Reads LIBERO start-state files (`.init`, `.pruned_init`) without running arbitrary pickle code.

The files are torch zip archives holding one pickled numpy array (research R1). The unpickler only allows the four globals
a numpy array needs; anything else (a downloaded file that tries to call `os.system`, a torch tensor) is refused.
Python 3.8 syntax: this module also runs in the LIBERO client venv.
"""

import io
import pickle
import zipfile

import numpy as np

ALLOWED_GLOBALS = frozenset({
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("_codecs", "encode"),  # bytes in protocol-2 pickles of numpy arrays
})


class _NumpyOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED_GLOBALS:
            raise pickle.UnpicklingError("refused global {}.{}".format(module, name))
        return super().find_class(module, name)


def load_init_states(path: str) -> np.ndarray:
    """(n_states, state_dim) float64 array from a torch-zip start-state file."""
    if not zipfile.is_zipfile(path):
        raise ValueError("{} is not a torch zip archive".format(path))
    with zipfile.ZipFile(path) as z:
        pkls = [n for n in z.namelist() if n == "data.pkl" or n.endswith("/data.pkl")]
        if len(pkls) != 1:
            raise ValueError("{}: expected one data.pkl, found {}".format(path, pkls))
        payload = z.read(pkls[0])
    obj = _NumpyOnlyUnpickler(io.BytesIO(payload)).load()
    if not isinstance(obj, np.ndarray) or obj.ndim != 2:
        raise ValueError("{}: expected a 2-D numpy array, got {}".format(path, type(obj).__name__))
    return np.asarray(obj, dtype=np.float64)
