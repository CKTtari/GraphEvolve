"""Monotonic elapsed time excluding Windows sleep and hibernation."""
from __future__ import annotations

import sys
import time

if sys.platform == "win32":
    import ctypes

    _query = ctypes.WinDLL("kernel32", use_last_error=True).QueryUnbiasedInterruptTime
    _query.argtypes = [ctypes.POINTER(ctypes.c_ulonglong)]
    _query.restype = ctypes.c_int

    def _unbiased_seconds() -> float:
        value = ctypes.c_ulonglong()
        if not _query(ctypes.byref(value)):
            raise ctypes.WinError(ctypes.get_last_error())
        return value.value / 10_000_000

    # Align the initial epoch with Python's monotonic clock, so existing callers
    # can continue supplying monotonic deadlines before a sleep transition.
    _offset = time.monotonic() - _unbiased_seconds()

    def active_monotonic() -> float:
        return _unbiased_seconds() + _offset
else:
    active_monotonic = time.monotonic
