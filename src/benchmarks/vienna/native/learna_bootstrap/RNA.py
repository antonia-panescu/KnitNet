"""Tiny ctypes binding for LEARNA's sole ViennaRNA API dependency."""

import ctypes
import os


__version__ = "2.6.4"


class _CVar:
    temperature = 37.0
    dangles = 2


cvar = _CVar()
_path = os.environ.get("H131_VIENNA_SHIM")
if not _path:
    raise RuntimeError("H131_VIENNA_SHIM is required")
_library = ctypes.CDLL(_path)
_library.h131_vienna_version.restype = ctypes.c_char_p
_library.h131_vienna_fold.argtypes = (ctypes.c_char_p, ctypes.c_char_p)
_library.h131_vienna_fold.restype = ctypes.c_float
if _library.h131_vienna_version().decode("ascii") != __version__:
    raise RuntimeError("Loaded the wrong ViennaRNA shim")


def params_load_RNA_Turner2004():
    """Do nothing. The C bridge reloads Turner 2004 parameters on every fold."""
    return 1


def fold(sequence):
    """Fold a sequence with the linked Vienna shim and return structure and energy."""
    encoded = sequence.encode("ascii")
    structure = ctypes.create_string_buffer(len(encoded) + 1)
    energy = float(_library.h131_vienna_fold(encoded, structure))
    return structure.value.decode("ascii"), energy
