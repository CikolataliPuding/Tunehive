"""Keep the computer working while a long job runs.

A laptop that idles into sleep in the middle of training stops the run (and, for a
training server, makes the Hub give up on it). Job subprocesses call
:func:`stay_awake` once at start; the requests end with the process.

On Windows this asks for two things: no idle sleep (``SetThreadExecutionState``), and
on Modern Standby laptops, which go to standby when the screen turns off, permission
to keep running in standby (a ``PowerRequestExecutionRequired`` power request).
Closing the lid or choosing Sleep still works. Elsewhere it does nothing for now.
"""

import sys
from typing import Any

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_POWER_REQUEST_CONTEXT_VERSION = 0
_POWER_REQUEST_CONTEXT_SIMPLE_STRING = 0x1
_POWER_REQUEST_SYSTEM_REQUIRED = 1
_POWER_REQUEST_EXECUTION_REQUIRED = 3

_request: Any = None
"""The power request handle; kept for the life of the process."""


def stay_awake(reason: str = "Tunehive is training a model") -> bool:
    """Ask the OS to keep this process working until it exits. True if it was asked."""
    global _request
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class _Reason(ctypes.Structure):
        _fields_ = [
            ("Version", wintypes.ULONG),
            ("Flags", wintypes.DWORD),
            ("SimpleReasonString", wintypes.LPWSTR),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)
    kernel32.PowerCreateRequest.restype = wintypes.HANDLE
    context = _Reason(_POWER_REQUEST_CONTEXT_VERSION, _POWER_REQUEST_CONTEXT_SIMPLE_STRING, reason)
    handle = kernel32.PowerCreateRequest(ctypes.byref(context))
    if not handle or handle == wintypes.HANDLE(-1).value:
        return False
    kernel32.PowerSetRequest(handle, _POWER_REQUEST_SYSTEM_REQUIRED)
    kernel32.PowerSetRequest(handle, _POWER_REQUEST_EXECUTION_REQUIRED)
    _request = handle
    return True
