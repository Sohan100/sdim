"""Calls one function of the canary library, built with sanitizers, from the uninstrumented python.

Usage: python -P run.py <library.so> <function>
"""
import ctypes
import sys

lib = ctypes.CDLL(sys.argv[1])
name = sys.argv[2]
if name == "pointer_wrap":
    lib.pointer_wrap.argtypes = [ctypes.c_void_p, ctypes.c_long]
    lib.pointer_wrap.restype = ctypes.c_void_p
    lib.pointer_wrap(4, -8)
else:
    getattr(lib, name)(*{"heap_oob": (7,), "signed_overflow": (1,), "misaligned": (1,), "vector_capacity": (7,), "race": ()}[name])
