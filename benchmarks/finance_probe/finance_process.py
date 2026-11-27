"""Optional process-local workaround for Windows WMI metadata stalls."""
from __future__ import annotations

import gc
import json
import os
import platform
import time


class MemoryRecoveryBudgetExceeded(RuntimeError):
    pass


def run_prediction_guarded(call, *, remaining_seconds, status_path):
    """Retry an allocation failure with the same model/inputs before committing.

    Catch only MemoryError; schema and implementation errors still propagate.
    All recovery/waiting consumes local budget. No forecast or recipe changes.
    """
    attempt = 0
    while True:
        attempt += 1
        try:
            return call()
        except MemoryError as exc:
            # Leave the exception scope before collecting, so the traceback
            # does not retain the failed feature computation's large frames.
            message = str(exc)
        gc.collect()
        remaining = remaining_seconds()
        event = {'event': 'prediction_allocation_failure', 'attempt': attempt,
                 'headroom_bytes': available_memory_bytes(), 'error': message[:1000],
                 'remaining_seconds': remaining, 'model_and_inputs_unchanged': True}
        status_path.parent.mkdir(parents=True, exist_ok=True)
        with status_path.open('a', encoding='utf8') as handle:
            handle.write(json.dumps(event) + '\n')
        if remaining <= 0:
            raise MemoryRecoveryBudgetExceeded('Prediction allocation recovery exhausted local allowance')
        time.sleep(min(2.0, remaining))


def run_memory_guarded(call, *, remaining_seconds, status_path, minimum_bytes=2 * 1024**3):
    """Retry only allocation failures, with identical inputs and local-budgeted waits.

    The callback returns Executor's private-evaluation tuple. Protocol/code
    errors return unchanged. Each attempt invokes a fresh evaluator process.
    """
    attempt = 0
    while True:
        remaining = remaining_seconds()
        if remaining <= 0:
            raise MemoryRecoveryBudgetExceeded('Local evaluation recovery exhausted its allowance')
        headroom = available_memory_bytes()
        if headroom < minimum_bytes:
            event = {'event': 'waiting_for_memory', 'headroom_bytes': headroom,
                     'minimum_bytes': minimum_bytes, 'remaining_seconds': remaining}
        else:
            attempt += 1
            result = call()
            code, timed_out, _, error, _ = result
            allocation_failure = bool(code) and not timed_out and any(text in error.lower() for text in (
                'unable to allocate', 'bad allocation', 'bad_alloc', 'memoryerror',
                'paging file is too small', 'not enough memory'))
            if not allocation_failure:
                return result
            event = {'event': 'evaluator_allocation_failure', 'attempt': attempt,
                     'headroom_bytes': headroom, 'error': error[-2000:],
                     'remaining_seconds': remaining_seconds()}
            gc.collect()
        status_path.parent.mkdir(parents=True, exist_ok=True)
        with status_path.open('a', encoding='utf8') as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + '\n')
        # Unlike API wait this remains on the local activity clock.
        time.sleep(min(2.0, max(0.0, remaining_seconds())))


def available_memory_bytes():
    """Physical and commit headroom; Windows allocation is limited by both."""
    if os.name == 'nt':
        import ctypes
        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong), *[
                (name, ctypes.c_ulonglong) for name in ('total_phys', 'avail_phys',
                'total_page', 'avail_page', 'total_virtual', 'avail_virtual', 'avail_extended')]]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError('Cannot obtain Windows memory headroom')
        return min(status.avail_phys, status.avail_page)
    import psutil
    return psutil.virtual_memory().available


def configure_platform():
    """Use stdlib's Windows API fallback; never alter services or system settings."""
    if (os.name == 'nt' and os.environ.get('GRAPHEVOLVE_WINDOWS_NO_WMI') == '1'
            and hasattr(platform, '_wmi_query')):
        def unavailable_wmi(*args, **kwargs):
            raise OSError('Process opted out of blocked WMI; use stdlib Windows API fallback')
        platform._wmi_query = unavailable_wmi
